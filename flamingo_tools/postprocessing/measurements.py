"""Functionality for measuring morphology and fluorescence intensities of segmented cells.
"""

import itertools
import os
import threading
import warnings
from collections import OrderedDict
from concurrent import futures
from functools import lru_cache, partial
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import trimesh
from elf.io import open_file
from elf.wrapper.resized_volume import ResizedVolume
from elf.wrapper.base import WrapperBase
from elf.util import normalize_index, squeeze_singletons
from bioimage_cpp.utils import Blocking
from skimage.measure import marching_cubes, regionprops_table
from skimage.transform import downscale_local_mean
from scipy.ndimage import binary_dilation
from tqdm import tqdm

from flamingo_tools.cpu_utils import available_cpus
from flamingo_tools.file_utils import read_image_data
from flamingo_tools.postprocessing.label_components import compute_table_on_the_fly
import flamingo_tools.s3_utils as s3_utils
from flamingo_tools.json_utils import load_processing_params
from flamingo_tools.s3_utils import default_image_path, default_table_path, MOBIE_FOLDER
from flamingo_tools.voxel_utils import normalize_voxel_size


def _measure_volume_and_surface(
    mask: np.typing.ArrayLike,
    voxel_size: Tuple[float, float, float],
) -> Tuple[float, float]:
    # Use marching_cubes for 3D data. The mask is in ZYX order, so the spacing has to be reversed.
    verts, faces, normals, _ = marching_cubes(mask, spacing=tuple(voxel_size)[::-1])

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals)
    surface = mesh.area
    if mesh.is_watertight:
        volume = np.abs(mesh.volume)
    else:
        volume = np.nan

    return volume, surface


def _get_bounding_box_and_center(
    table: pd.DataFrame,
    seg_id: int,
    voxel_size: Tuple[float, float, float],
    shape: Tuple[int],
    dilation: int,
) -> Tuple[Tuple[int], Tuple[int]]:
    row = table[table.label_id == seg_id]

    if dilation is not None and dilation > 0:
        bb_extension = dilation + 1
    else:
        bb_extension = 2

    # The table stores physical coordinates in (x, y, z) order, the output is in ZYX pixel order.
    bb_min = np.array([
        row.bb_min_z.item() / voxel_size[2], row.bb_min_y.item() / voxel_size[1], row.bb_min_x.item() / voxel_size[0]
    ]).astype("float32")
    bb_min = np.round(bb_min, 0).astype("int32")

    bb_max = np.array([
        row.bb_max_z.item() / voxel_size[2], row.bb_max_y.item() / voxel_size[1], row.bb_max_x.item() / voxel_size[0]
    ]).astype("float32")
    bb_max = np.round(bb_max, 0).astype("int32")

    bb = tuple(
        slice(max(bmin - bb_extension, 0), min(bmax + bb_extension, sh))
        for bmin, bmax, sh in zip(bb_min, bb_max, shape)
    )

    center = (
        int(row.anchor_z.item() / voxel_size[2]),
        int(row.anchor_y.item() / voxel_size[1]),
        int(row.anchor_x.item() / voxel_size[0]),
    )

    return bb, center


# Most objects of a volume share the shape of the background box and the center in it, so the mask is
# computed once. The mask is read-only, because every caller gets the same array.
@lru_cache(maxsize=2)
def _spherical_mask(
    shape: Tuple[int, ...],
    radius: Tuple[float, ...],
    center: Tuple[int, ...],
) -> np.ndarray:
    """The radius is in voxels for each axis, so the mask is a sphere in micrometer also for voxels that are
    not cubes.
    """
    if not len(shape) == len(radius) == len(center):
        raise ValueError("`shape`, `radius` and `center` must have the same length.")

    # The distances are scaled to the largest radius. For equal radii, every factor is exactly 1, so the
    # squared distances stay exact integers and a voxel on the sphere does not move in or out by rounding.
    max_radius = max(radius)
    grids = np.ogrid[tuple(slice(0, s) for s in shape)]
    dist2 = sum((g - c) ** 2 * (max_radius / r) ** 2 for g, c, r in zip(grids, center, radius))
    mask = dist2 <= max_radius ** 2
    mask.flags.writeable = False
    return mask


# Measures that are normalized against the local background level. "stdev" is left out, because a
# constant offset does not change a spread, and "label_id", "volume" and "surface" are not intensities.
BACKGROUND_NORMALIZED_MEASURES = (
    "median", "mean", "min", "max",
    "percentile-5", "percentile-10", "percentile-25", "percentile-75", "percentile-90", "percentile-95",
)


def _normalize_background(
    measures: dict,
    image: np.typing.ArrayLike,
    mask: np.typing.ArrayLike,
    center: Tuple[int],
    radius: Tuple[float, float, float],
    norm=np.divide,
) -> dict:
    # Compute the bounding box of the sphere and get the local image data. The radius is in voxels for each
    # axis, in ZYX order.
    bb = tuple(
        slice(max(0, int(np.ceil(ce - r))), min(int(np.floor(ce + r)) + 1, sh))
        for ce, r, sh in zip(center, radius, image.shape)
    )
    local_image = image[bb]

    # Create a mask with radius around the center. The center is given relative to the box, because a
    # box at the border of the volume is clipped.
    local_center = tuple(int(ce - b.start) for ce, b in zip(center, bb))
    radius_mask = _spherical_mask(local_image.shape, radius, local_center)

    # Intersect the radius mask with the foreground mask (if given).
    if mask is not None:
        assert mask.shape == image.shape, f"{mask.shape}, {image.shape}"
        local_mask = mask[bb]
        radius_mask = np.logical_and(radius_mask, local_mask)

        # For debugging.
        # import napari
        # v = napari.Viewer()
        # v.add_image(local_image)
        # v.add_labels(local_mask)
        # v.add_labels(radius_mask)
        # napari.run()

    # Compute the features over the mask.
    masked_intensity = local_image[radius_mask]

    # Standardize every intensity measure against a single background level, the median of the
    # background mask. Normalizing each statistic against its own background counterpart instead
    # would make the percentiles non-monotonic and the result hard to interpret.
    # The values are cast to float, so that an object darker than its background gives a negative
    # value instead of an unsigned wraparound.
    background_level = float(np.median(masked_intensity))
    for measure in BACKGROUND_NORMALIZED_MEASURES:
        if measure in measures:
            measures[measure] = norm(float(measures[measure]), background_level)

    return measures


def _default_object_features(
    seg_id: int,
    table: pd.DataFrame,
    image: np.typing.ArrayLike,
    segmentation: np.typing.ArrayLike,
    voxel_size: Tuple[float, float, float] = (0.38, 0.38, 0.38),
    background_mask: Optional[np.typing.ArrayLike] = None,
    background_radius: Optional[float] = None,
    norm=np.divide,
    median_only: bool = False,
    dilation: Optional[int] = None,
) -> dict:
    bb, center = _get_bounding_box_and_center(table, seg_id, voxel_size, image.shape, dilation)

    local_image = image[bb]
    object_mask = segmentation[bb] == seg_id
    assert object_mask.sum() > 0, f"Segmentation ID {seg_id} is empty."
    mask = object_mask
    if dilation is not None and dilation > 0:
        mask = binary_dilation(mask, iterations=dilation)
    masked_intensity = local_image[mask]

    # Do the base intensity measurements.
    measures = {"label_id": seg_id, "median": np.median(masked_intensity)}
    if not median_only:
        measures.update({
            "mean": np.mean(masked_intensity),
            "stdev": np.std(masked_intensity),
            "min": np.min(masked_intensity),
            "max": np.max(masked_intensity),
        })
        for percentile in (5, 10, 25, 75, 90, 95):
            measures[f"percentile-{percentile}"] = np.percentile(masked_intensity, percentile)

    if background_radius is not None:
        # The radius is in micrometer. Voxels that are not cubes have a different radius in voxels on each axis.
        radius = tuple(background_radius / size for size in voxel_size[::-1])
        measures = _normalize_background(measures, image, background_mask, center, radius, norm)

    # Do the volume and surface measurement on the object itself. The dilated mask reaches the faces
    # of the bounding box, so its mesh is open and has no volume.
    if not median_only:
        volume, surface = _measure_volume_and_surface(object_mask, voxel_size)
        measures["volume"] = volume
        measures["surface"] = surface
    return measures


def _morphology_features(seg_id, table, image, segmentation, voxel_size, **kwargs):
    measures = {"label_id": seg_id}

    bb, center = _get_bounding_box_and_center(table, seg_id, voxel_size, image.shape, dilation=0)
    mask = segmentation[bb] == seg_id

    volume, surface = _measure_volume_and_surface(mask, voxel_size)
    measures["volume"] = volume
    measures["surface"] = surface
    return measures


def _ellipsoid_features(seg_id, table, image, segmentation, voxel_size, **kwargs):
    """Fit the ellipsoid with the same second moments as the object.

    The semi-axes a >= b >= c are in micrometer: a solid ellipsoid has the variance a^2 / 5 along an axis.
    The main axis is the unit direction of a in (x, y, z) order. Its sign is arbitrary.
    """
    bb, _ = _get_bounding_box_and_center(table, seg_id, voxel_size, segmentation.shape, dilation=0)
    coords = np.argwhere(segmentation[bb] == seg_id)[:, ::-1] * np.array(voxel_size)
    measures = {"label_id": seg_id}
    if len(coords) < 4:
        return {**measures, **dict.fromkeys(["a", "b", "c", "axis_x", "axis_y", "axis_z"], np.nan)}
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(coords.T))
    measures.update(zip(["a", "b", "c"], np.sqrt(5 * np.clip(eigenvalues[::-1], 0, None))))
    measures.update(zip(["axis_x", "axis_y", "axis_z"], eigenvectors[:, -1]))
    return measures


def _regionprops_features(
    seg_id: int,
    table: pd.DataFrame,
    image: np.typing.ArrayLike,
    segmentation: np.typing.ArrayLike,
    voxel_size: Tuple[float, float, float] = (0.38, 0.38, 0.38),
    background_mask: Optional[np.typing.ArrayLike] = None,
    dilation: int = None,
) -> dict:
    bb, _ = _get_bounding_box_and_center(table, seg_id, voxel_size, image.shape, dilation)

    local_image = image[bb]
    local_segmentation = segmentation[bb]
    mask = local_segmentation == seg_id
    assert mask.sum() > 0, f"Segmentation ID {seg_id} is empty."
    if dilation is not None and dilation > 0:
        mask = binary_dilation(mask, iterations=dilation)
    local_segmentation[~mask] = 0

    features = regionprops_table(
        local_segmentation, local_image, properties=[
            "label", "area", "axis_major_length", "axis_minor_length",
            "equivalent_diameter_area", "euler_number", "extent",
            "feret_diameter_max", "inertia_tensor_eigvals",
            "intensity_max", "intensity_mean", "intensity_min",
            "intensity_std", "moments_central",
            "moments_weighted", "solidity",
        ]
    )

    features["label_id"] = features.pop("label")
    return features


def get_object_measures_from_table(
    arr_seg: np.typing.ArrayLike,
    table: pd.DataFrame,
    keyword: str,
) -> pd.DataFrame:
    """Return object measurements for label IDs wthin array.
    """
    # iterate through segmentation ids in reference mask
    ref_ids = list(np.unique(arr_seg)[1:])
    measure_ids = list(table["label_id"])
    object_ids = [id for id in ref_ids if id in measure_ids]
    if len(object_ids) < len(ref_ids):
        warnings.warn(f"Not all IDs were found in measurement table. Using {len(object_ids)}/{len(ref_ids)}.")

    keyword_values = [table.at[table.index[table["label_id"] == label_id][0], keyword] for label_id in object_ids]

    measures = pd.DataFrame({
        "label_id": object_ids,
        keyword: keyword_values,
    })
    return measures


# Maybe also support:
# - spherical harmonics
# - line profiles
FEATURE_FUNCTIONS = {
    "default": _default_object_features,
    "skimage": _regionprops_features,
    "default_background_norm": partial(_default_object_features, background_radius=75, norm=np.divide),
    "default_background_subtract": partial(_default_object_features, background_radius=75, norm=np.subtract),
    "morphology": _morphology_features,
    "ellipsoid": _ellipsoid_features,
}
"""The different feature functions that are supported in `compute_object_measures` and
that can be selected via the feature_set argument. Currently this supports:
- 'default': The default features which compute standard intensity statistics and volume + surface.
- 'skimage': The scikit image regionprops features.
- 'default_background_norm': The default features with background normalization.
- 'default_background_subtract': The default features with background subtraction.
- 'ellipsoid': The semi-axes and the main axis of the moment ellipsoid. It does not read the image, so the
  segmentation can be passed as the image.

For the background normalized measures, we compute the background intensity in a sphere with radius of 75 micrometer
around each object.
"""


def compute_object_measures_impl(
    image: np.typing.ArrayLike,
    segmentation: np.typing.ArrayLike,
    n_threads: Optional[int] = None,
    voxel_size: Tuple[float, float, float] = (0.38, 0.38, 0.38),
    table: Optional[pd.DataFrame] = None,
    feature_set: str = "default",
    background_mask: Optional[np.typing.ArrayLike] = None,
    median_only: bool = False,
    dilation: Optional[int] = None,
) -> pd.DataFrame:
    """Compute simple intensity and morphology measures for each segmented cell in a segmentation.

    See `compute_object_measures` for details.

    Args:
        image: The image data.
        segmentation: The segmentation.
        n_threads: The number of threads to use for computation.
        voxel_size: The voxel size of the data.
        table: The segmentation table. Will be computed on the fly if it is not given.
        feature_set: The features to compute for each object. Refer to `FEATURE_FUNCTIONS` for details.
        background_mask: An optional mask indicating the area to use for computing background correction values.
        median_only: Whether to only compute the median intensity.
        dilation: Value for dilating the segmentation before computing measurements.
            By default no dilation is applied.

    Returns:
        The table with per object measurements.
    """
    if table is None:
        table = compute_table_on_the_fly(segmentation, voxel_size=voxel_size)

    if feature_set not in FEATURE_FUNCTIONS:
        raise ValueError

    # Neighbouring objects read mostly the same chunks of the image, above all for the background
    # sphere of 75 micrometer. With the cache and the spatial order below, each chunk is read and
    # decompressed about once. The object boxes in the segmentation are small, so a smaller cache is
    # sufficient for it.
    image_volume = image
    if _is_chunked(image):
        image = ChunkCachedVolume(image)
    if segmentation is image_volume:
        segmentation = image
    elif _is_chunked(segmentation):
        segmentation = ChunkCachedVolume(segmentation, max_bytes=2**29)

    measure_function = partial(
        FEATURE_FUNCTIONS[feature_set],
        table=table,
        image=image,
        segmentation=segmentation,
        voxel_size=voxel_size,
        background_mask=background_mask,
        median_only=median_only,
        dilation=dilation,
    )

    seg_ids = table.label_id.values
    assert len(seg_ids) > 0, "The segmentation table is empty."
    n_threads = available_cpus() if n_threads is None else n_threads

    order = _spatial_order(table, voxel_size)
    with futures.ThreadPoolExecutor(n_threads) as pool:
        measures = list(tqdm(
            pool.map(measure_function, seg_ids[order]), total=len(seg_ids), desc="Compute intensity measures"
        ))
    measures = [measures[i] for i in np.argsort(order)]

    # Create the result table and save it.
    keys = measures[0].keys()
    measures = pd.DataFrame({k: [measure[k] for measure in measures] for k in keys})
    return measures


# Could also support s3 directly?
def compute_object_measures(
    image_path: str,
    segmentation_path: str,
    segmentation_table_path: Optional[str],
    output_table_path: str,
    image_key: Optional[str] = None,
    segmentation_key: Optional[str] = None,
    n_threads: Optional[int] = None,
    voxel_size: Tuple[float, float, float] = (0.38, 0.38, 0.38),
    force: bool = False,
    feature_set: str = "default",
    component_list: List[int] = [],
    dilation: Optional[int] = None,
    median_only: bool = False,
    background_mask: Optional[np.typing.ArrayLike] = None,
    s3: Optional[bool] = False,
    s3_credentials: Optional[str] = None,
    s3_bucket_name: Optional[str] = None,
    s3_service_endpoint: Optional[str] = None,
) -> None:
    """Compute simple intensity and morphology measures for each segmented cell in a segmentation.

    By default, this computes the mean, standard deviation, minimum, maximum, median and
    5th, 10th, 25th, 75th, 90th and 95th percentile of the intensity image
    per cell, as well as the volume and surface.
    Other measurements can be computed by changing the feature_set argument.

    Args:
        image_path: The filepath to the image data. Either a tif or hdf5/zarr/n5 file.
        segmentation_path: The filepath to the segmentation data. Either a tif or hdf5/zarr/n5 file.
        segmentation_table_path: The path to the segmentation table in MoBIE format.
        output_table_path: The path for saving the segmentation with intensity measures.
        image_key: The key (= internal path) for the image data. Not needed fir tif.
        segmentation_key: The key (= internal path) for the segmentation data. Not needed for tif.
        n_threads: The number of threads to use for computation.
        voxel_size: The voxel size of the data.
        force: Whether to overwrite an existing output table.
        feature_set: The features to compute for each object. Refer to `FEATURE_FUNCTIONS` for details.
        component_list:
        median_only: Whether to only compute the median intensity.
        dilation: Value for dilating the segmentation before computing measurements.
            By default no dilation is applied.
        background_mask: An optional mask indicating the area to use for computing background correction values.
        s3: Flag for accessing data stored on S3 bucket.
        s3_credentials: File path to credentials for S3 bucket.
        s3_bucket_name: S3 bucket name.
        s3_service_endpoint: S3 service endpoint.
    """
    if os.path.exists(output_table_path) and not force:
        print(f"Skipping {output_table_path}. Table already exists.")
        return

    # First, we load the pre-computed segmentation table from MoBIE.
    if segmentation_table_path is None:
        table = None
    else:
        table = s3_utils.read_table(
            segmentation_table_path, s3, bucket_name=s3_bucket_name,
            service_endpoint=s3_service_endpoint, credential_file=s3_credentials,
        )

    # filter table with largest component
    if len(component_list) != 0 and "component_labels" in table.columns:
        table = table[table["component_labels"].isin(component_list)]

    # Then, open the volumes.
    image = read_image_data(image_path, image_key, from_s3=s3)
    segmentation = read_image_data(segmentation_path, segmentation_key, from_s3=s3)

    measures = compute_object_measures_impl(
        image, segmentation, n_threads, voxel_size, table=table, feature_set=feature_set,
        median_only=median_only, dilation=dilation, background_mask=background_mask,
    )
    measures.to_csv(output_table_path, sep="\t", index=False)


def _spatial_order(
    table: pd.DataFrame,
    voxel_size: Tuple[float, float, float],
    cell_size: int = 128,
) -> np.ndarray:
    """Return the order of the table rows along a Z-order curve of their anchors.

    Args:
        table: The segmentation table, with the columns anchor_x, anchor_y and anchor_z in micrometer.
        voxel_size: The voxel size in (x, y, z) order.
        cell_size: The edge length in voxels of the cells of the curve. Objects in one cell keep the
            order of the table.

    Returns:
        The row indices in the order of the curve.
    """
    cells = np.stack([
        np.clip(table[f"anchor_{axis}"].values / voxel_size[i] // cell_size, 0, None).astype("int64")
        for i, axis in ((2, "z"), (1, "y"), (0, "x"))
    ], axis=1)
    keys = np.zeros(len(table), dtype="int64")
    for bit in range(16):
        for dim in range(3):
            keys |= ((cells[:, dim] >> bit) & 1) << (3 * bit + 2 - dim)
    return np.argsort(keys, kind="stable")


def _is_chunked(volume: np.typing.ArrayLike) -> bool:
    return not isinstance(volume, np.ndarray) and getattr(volume, "chunks", None) is not None


class ChunkCachedVolume(WrapperBase):
    """Read a chunked volume through a cache of decompressed chunks.

    The cache keeps the chunks which were used last. A request reads its missing chunks in parallel,
    so the cache does not slow down the reads from S3. If parallel requests need the same missing chunk,
    only one of them reads it.

    Args:
        volume: The chunked volume, e.g. a zarr array.
        max_bytes: The size of the cache in bytes. The chunks of a running request stay in memory
            also when the cache evicts them, so the memory can exceed this size.
        n_workers: The number of threads which read the missing chunks of one request. This number can be
            larger than the CPU allocation, because a read from S3 waits mostly for the network.
    """
    def __init__(self, volume: np.typing.ArrayLike, max_bytes: int = 2**30, n_workers: int = 16):
        super().__init__(volume)
        chunk_bytes = int(np.prod(self.chunks)) * np.dtype(self.dtype).itemsize
        self._max_chunks = max(1, max_bytes // chunk_bytes)
        self._n_workers = n_workers
        self._cache = OrderedDict()
        self._pending = {}
        self._lock = threading.Lock()

    def _chunk_box(self, chunk_id):
        return tuple(
            slice(c * ch, min((c + 1) * ch, sh)) for c, ch, sh in zip(chunk_id, self.chunks, self.shape)
        )

    def _read_chunk(self, chunk_id):
        return self.volume[self._chunk_box(chunk_id)]

    def _read_chunks(self, chunk_ids):
        if len(chunk_ids) == 1:
            return [self._read_chunk(chunk_ids[0])]
        with futures.ThreadPoolExecutor(min(self._n_workers, len(chunk_ids))) as pool:
            return list(pool.map(self._read_chunk, chunk_ids))

    def __getitem__(self, key):
        index, to_squeeze = normalize_index(key, self.shape)
        index = tuple(slice(s.start or 0, max(s.stop, s.start or 0)) for s in index)
        out = np.empty(tuple(s.stop - s.start for s in index), dtype=self.dtype)
        if out.size == 0:
            return squeeze_singletons(out, to_squeeze)

        chunk_ids = list(itertools.product(*(
            range(s.start // ch, (s.stop - 1) // ch + 1) for s, ch in zip(index, self.chunks)
        )))

        # The chunks of this request stay in a local dictionary, so a parallel request cannot evict them.
        # A missing chunk is either read by this request or by the parallel request that claimed it first.
        chunks, claimed, waits = {}, {}, {}
        with self._lock:
            for chunk_id in chunk_ids:
                if chunk_id in self._cache:
                    self._cache.move_to_end(chunk_id)
                    chunks[chunk_id] = self._cache[chunk_id]
                elif chunk_id in self._pending:
                    waits[chunk_id] = self._pending[chunk_id]
                else:
                    claimed[chunk_id] = self._pending[chunk_id] = futures.Future()

        # A request waits for other requests only after it has resolved its own claims, so two requests
        # cannot wait for each other.
        if claimed:
            claimed_ids = list(claimed)
            try:
                loaded = self._read_chunks(claimed_ids)
            except BaseException as error:
                with self._lock:
                    for chunk_id in claimed_ids:
                        del self._pending[chunk_id]
                for future in claimed.values():
                    future.set_exception(error)
                raise
            with self._lock:
                for chunk_id, data in zip(claimed_ids, loaded):
                    chunks[chunk_id] = data
                    self._cache[chunk_id] = data
                    self._cache.move_to_end(chunk_id)
                    del self._pending[chunk_id]
                while len(self._cache) > self._max_chunks:
                    self._cache.popitem(last=False)
            for chunk_id, data in zip(claimed_ids, loaded):
                claimed[chunk_id].set_result(data)

        for chunk_id, future in waits.items():
            chunks[chunk_id] = future.result()

        for chunk_id, data in chunks.items():
            box = self._chunk_box(chunk_id)
            source = tuple(slice(max(s.start, b.start) - b.start, min(s.stop, b.stop) - b.start)
                           for s, b in zip(index, box))
            target = tuple(slice(max(s.start, b.start) - s.start, min(s.stop, b.stop) - s.start)
                           for s, b in zip(index, box))
            out[target] = data[source]
        return squeeze_singletons(out, to_squeeze)


class UpsampledMask(WrapperBase):
    """Read a low-resolution mask at full resolution.

    The low-resolution voxel i covers the full-resolution voxels from i * scale_factor to
    (i + 1) * scale_factor - 1, as in `ResizedVolumeLocalMean`.

    Args:
        mask: The low-resolution mask, with the shape ceil(shape / scale_factor).
        shape: The full-resolution shape.
        scale_factor: The integer scale factor for each axis.
    """
    def __init__(self, mask: np.ndarray, shape: Tuple[int, ...], scale_factor: Tuple[int, ...]):
        expected_shape = tuple(int(np.ceil(sh / sf)) for sh, sf in zip(shape, scale_factor))
        if mask.shape != expected_shape:
            raise ValueError(
                f"A mask for the shape {tuple(shape)} with the scale factor {tuple(scale_factor)} must have "
                f"the shape {expected_shape}, got {mask.shape}."
            )
        super().__init__(mask, shape=tuple(shape))
        self._scale_factor = tuple(scale_factor)

    @property
    def scale_factor(self):
        return self._scale_factor

    def __getitem__(self, key):
        index, to_squeeze = normalize_index(key, self.shape)
        if any(s.stop <= s.start for s in index):
            out = np.zeros(tuple(max(s.stop - s.start, 0) for s in index), dtype=self.dtype)
            return squeeze_singletons(out, to_squeeze)

        cells = [np.arange(s.start, s.stop) // f for s, f in zip(index, self._scale_factor)]
        out = self.volume[tuple(slice(c[0], c[-1] + 1) for c in cells)]
        for axis, c in enumerate(cells):
            out = np.repeat(out, np.bincount(c - c[0]), axis=axis)
        return squeeze_singletons(out, to_squeeze)


# Refactor to elf?
class ResizedVolumeLocalMean(WrapperBase):
    def __init__(self, volume, factors):
        super().__init__(volume)
        self._scale = factors
        self._shape = tuple(int(np.ceil(s / f)) for s, f in zip(volume.shape, self._scale))

    @property
    def shape(self):
        return self._shape

    @property
    def scale(self):
        return self._scale

    def __getitem__(self, key):
        index, to_squeeze = normalize_index(key, self.shape)
        index = tuple(slice(s.start * f, s.stop * f) for s, f in zip(index, self._scale))
        out = self.volume[index]
        out = downscale_local_mean(out, self._scale)
        return squeeze_singletons(out, to_squeeze)


def compute_sgn_background_mask(
    image_path: str,
    segmentation_path: str,
    image_key: Optional[str] = None,
    segmentation_key: Optional[str] = None,
    threshold_percentile: int = 35,
    scale_factor: Tuple[int, int, int] = (16, 16, 16),
    n_threads: Optional[int] = None,
    cache_path: Optional[str] = None,
) -> np.typing.ArrayLike:
    """Compute the background mask for intensity measurements in the SGN segmentation.

    This function computes a mask for determining the background signal in the rosenthal canal.
    It is computed by downsampling the image (PV) and segmentation (SGNs) internally,
    by thresholding the downsampled image, and by then intersecting this mask with the segmentation.
    This results in a mask that is positive for the background signal within the rosenthal canal.

    Args:
        image_path: The path to the image data with the PV channel.
        segmentation_path: The path to the SGN segmentation.
        image_key: Internal path for the image data, for zarr or similar file formats.
        segmentation_key: Internal path for the segmentation data, for zarr or similar file formats.
        threshold_percentile: The percentile threshold for separating foreground and background in the PV signal.
        scale_factor: The scale factor for internally downsampling the mask.
        n_threads: The number of threads for parallelizing the computation.
        cache_path: Optional path to save the downscaled background mask to zarr.

    Returns:
        The mask for determining the background values.
    """
    image = read_image_data(image_path, image_key)
    segmentation = read_image_data(segmentation_path, segmentation_key)
    assert image.shape == segmentation.shape

    if cache_path is not None and os.path.exists(cache_path):
        print(f"Using background mask {cache_path} from cache.")
        with open_file(cache_path, "r") as f:
            if "mask" in f:
                return UpsampledMask(f["mask"][:], image.shape, scale_factor)

    original_shape = image.shape
    downsampled_shape = tuple(int(np.ceil(sh / sf)) for sh, sf in zip(original_shape, scale_factor))

    low_res_mask = np.zeros(downsampled_shape, dtype="bool")

    # This corresponds to a block shape of 128 x 512 x 512 in the original voxel_size,
    # which roughly corresponds to the size of the blocks we use for the GFP annotation.
    chunk_shape = (8, 32, 32)

    blocks = Blocking((0, 0, 0), downsampled_shape, chunk_shape)
    n_blocks = blocks.number_of_blocks

    img_resized = ResizedVolumeLocalMean(image, scale_factor)
    seg_resized = ResizedVolume(segmentation, downsampled_shape, order=0)

    def _compute_block(block_id):
        block = blocks.get_block(block_id)
        bb = tuple(slice(beg, end) for beg, end in zip(block.begin, block.end))

        img = img_resized[bb]
        threshold = np.percentile(img, threshold_percentile)

        this_mask = img > threshold
        this_seg = seg_resized[bb] != 0
        this_seg = binary_dilation(this_seg)
        this_mask[this_seg] = 0

        low_res_mask[bb] = this_mask

    n_threads = available_cpus() if n_threads is None else n_threads
    randomized_blocks = np.arange(0, n_blocks)
    np.random.shuffle(randomized_blocks)
    with futures.ThreadPoolExecutor(n_threads) as tp:
        list(tqdm(
            tp.map(_compute_block, randomized_blocks), total=n_blocks, desc="Compute background mask"
        ))

    if cache_path is not None:
        with open_file(cache_path, "a") as f:
            f.create_dataset("mask", data=low_res_mask, chunks=(64, 64, 64))

    return UpsampledMask(low_res_mask, original_shape, scale_factor)


def object_measures_single(
    table_path: str,
    seg_path: str,
    image_paths: List[str],
    out_paths: List[str],
    force_overwrite: bool = False,
    component_list: List[int] = [1],
    use_bg_mask: bool = False,
    bg_cache_paths: Optional[List[str]] = None,
    voxel_size: Tuple[float, float, float] = (0.38, 0.38, 0.38),
    s3: bool = False,
    s3_credentials: Optional[str] = None,
    s3_bucket_name: Optional[str] = None,
    s3_service_endpoint: Optional[str] = None,
    **_,
):
    """Compute object measures for a single or multiple image channels in respect to a single segmentation channel.

    Args:
        table_path: File path to segmentation table.
        seg_path: Path to segmentation channel in ome.zarr format.
        image_paths: Path(s) to image channel(s) in ome.zarr format.
        out_paths: Paths(s) for calculated object measures.
        force_overwrite: Forcefully overwrite existing files.
        component_list: Only calculate object measures for specific components.
        use_bg_mask: Use background mask for calculating object measures.
        bg_cache_paths: Cache path(s) for background mask in zarr format. Either directory or specific file(s).
        voxel_size: Voxel size of input in micrometer.
        s3: Use S3 file paths.
        s3_credentials:
        s3_bucket_name:
        s3_service_endpoint:
    """
    input_key = "s0"
    out_paths = [os.path.realpath(o) for o in out_paths]
    if len(out_paths) != len(image_paths):
        raise ValueError(
            f"Give one output path for each image path: got {len(out_paths)} output path(s) "
            f"for {len(image_paths)} image path(s)."
        )

    voxel_size = normalize_voxel_size(voxel_size)

    if bg_cache_paths is None:
        bg_cache_paths = [None for _ in range(len(image_paths))]
    elif len(bg_cache_paths) != len(image_paths):
        raise ValueError(
            f"Give one background mask path for each image path: got {len(bg_cache_paths)} "
            f"background mask path(s) for {len(image_paths)} image path(s)."
        )

    n_threads = available_cpus()
    for (img_path, out_path, bg_cache_path) in zip(image_paths, out_paths, bg_cache_paths):
        # overwrite input file
        if os.path.realpath(out_path) == os.path.realpath(table_path) and not s3:
            force_overwrite = True

        if os.path.isfile(out_path) and not force_overwrite:
            print(f"Skipping {out_path}. Table already exists.")

        else:
            if use_bg_mask:
                print("Using background mask for calculating object measures.")
                feature_set = "default_background_subtract"
                dilation = 4
                median_only = False

                if s3:
                    img_path_bg_mask, fs = s3_utils.get_s3_path(img_path, bucket_name=s3_bucket_name,
                                                                service_endpoint=s3_service_endpoint,
                                                                credential_file=s3_credentials)
                    seg_path_bg_mask, fs = s3_utils.get_s3_path(seg_path, bucket_name=s3_bucket_name,
                                                                service_endpoint=s3_service_endpoint,
                                                                credential_file=s3_credentials)
                else:
                    img_path_bg_mask = img_path
                    seg_path_bg_mask = seg_path

                background_mask = compute_sgn_background_mask(
                    image_path=img_path_bg_mask,
                    segmentation_path=seg_path_bg_mask,
                    image_key=input_key,
                    segmentation_key=input_key,
                    n_threads=n_threads,
                    cache_path=bg_cache_path,
                )
            else:
                feature_set = "default"
                dilation = None
                median_only = False
                background_mask = None
                print("Calculating object measures without background mask.")

            compute_object_measures(
                image_path=img_path,
                segmentation_path=seg_path,
                segmentation_table_path=table_path,
                output_table_path=out_path,
                image_key=input_key,
                segmentation_key=input_key,
                feature_set=feature_set,
                force=force_overwrite,
                component_list=component_list,
                dilation=dilation,
                median_only=median_only,
                background_mask=background_mask,
                n_threads=n_threads,
                voxel_size=voxel_size,
                s3=s3,
                s3_credentials=s3_credentials,
                s3_bucket_name=s3_bucket_name,
                s3_service_endpoint=s3_service_endpoint,
            )


def _object_measures_from_params(
    params: dict,
    out_paths: List[str],
    mobie_dir: str,
    use_bg_mask: bool,
    bg_cache_paths: List[str],
    s3: bool,
    image_paths: Optional[List[str]] = None,
    table_path: Optional[str] = None,
    seg_path: Optional[str] = None,
    **kwargs,
):
    """Compute the object measures for one parameter dictionary of a JSON file.

    The image, segmentation and table paths are derived per entry, so that one JSON file can
    hold several entries for one cochlea.

    Args:
        params: Parameter dictionary of a single cochlea and segmentation.
        out_paths: Output path(s) to table containing object measures.
        mobie_dir: Local MoBIE directory used for creating data paths.
        use_bg_mask: Use background mask for calculating object measures.
        bg_cache_paths: Cache path(s) for background mask in zarr format.
        s3: Flag for accessing data stored on S3 bucket.
        image_paths: Optional image paths.
        table_path: Optional path to segmentation table.
        seg_path: Optional segmentation path.
    """
    cochlea = params["dataset_name"]
    if isinstance(params["image_channel"], list):
        image_channels = params["image_channel"]
    else:
        image_channels = [params["image_channel"]]

    seg_channel = params["segmentation_channel"]
    if len(seg_channel) == 0:
        raise ValueError("Provide a segmentation channel.")

    image_channels = [i for i in image_channels if i != seg_channel]
    print(f"Calculating object measures for image channels: {image_channels}.")

    c_str = cochlea.replace('_', '-')
    s_str = seg_channel.replace('_', '-')

    if "use_bg_mask" in params:
        # Read rather than pop: the entry may be reused, and losing the key would silently
        # drop the background mask together with the "-bg-mask" suffix of the output name.
        recorded = params["use_bg_mask"]
        if isinstance(recorded, bool):
            use_bg_mask = recorded
        elif isinstance(recorded, str):
            use_bg_mask = recorded.strip().lower() in ("yes", "true")
        else:
            raise ValueError(f"use_bg_mask must be a boolean or a string, got {recorded!r}.")

    if use_bg_mask:
        suffix = "-bg-mask"
    else:
        suffix = ""

    out_paths_tmp = []
    # create output path in local MoBIE project
    if len(out_paths) == 0:
        if s3:
            raise ValueError("The automatic copying to the S3 bucket is not supported yet. "
                             "Make sure to specify an output directory.")
        for img_channel in image_channels:
            i_str = img_channel.replace('_', '-')
            meas_table_name = f"{i_str}_{s_str}_object-measures{suffix}.tsv"
            out_paths_tmp.append(
                default_table_path(cochlea, seg_channel, mobie_dir=mobie_dir, table_name=meas_table_name)
            )

    # create distinct output names in output folder
    elif len(out_paths) == 1 and ".tsv" not in out_paths[0]:
        os.makedirs(out_paths[0], exist_ok=True)
        for img_channel in image_channels:
            i_str = img_channel.replace('_', '-')
            prefix = f"{c_str}_{i_str}_{s_str}"
            out_paths_tmp.append(os.path.join(out_paths[0], f"{prefix}_object-measures{suffix}.tsv"))

    # use pre-set output paths given as arguments in CLI
    else:
        if len(out_paths) != len(image_channels):
            raise ValueError(
                f"{cochlea}: {len(out_paths)} output path(s) were given for the "
                f"{len(image_channels)} channel(s) {image_channels} of the parameter file. "
                "Pass one path per channel, or a single directory."
            )
        out_paths_tmp = out_paths.copy()

    bg_cache_paths_tmp = None
    if use_bg_mask:
        # create output path in local MoBIE project
        if len(bg_cache_paths) == 0:
            bg_cache_paths_tmp = [None for _ in range(len(image_channels))]

        # create distinct output names in output folder
        elif len(bg_cache_paths) == 1 and ".zarr" not in bg_cache_paths[0]:
            os.makedirs(bg_cache_paths[0], exist_ok=True)
            bg_cache_paths_tmp = []
            for img_channel in image_channels:
                i_str = img_channel.replace('_', '-')
                bg_cache_name = f"{c_str}_{i_str}_{s_str}_bg-mask.zarr"
                bg_cache_paths_tmp.append(os.path.join(bg_cache_paths[0], bg_cache_name))

        # use pre-set output paths given as arguments in CLI
        else:
            if len(bg_cache_paths) != len(image_channels):
                raise ValueError(
                    f"{cochlea}: {len(bg_cache_paths)} background mask path(s) were given for "
                    f"the {len(image_channels)} channel(s) {image_channels} of the parameter "
                    "file. Pass one path per channel, or a single directory."
                )
            bg_cache_paths_tmp = bg_cache_paths.copy()

    if image_paths is not None and len(image_paths) != len(image_channels):
        raise ValueError(
            f"{cochlea}: {len(image_paths)} image path(s) were given for the "
            f"{len(image_channels)} channel(s) {image_channels} of the parameter file. "
            "Pass one path per channel, or none to derive them from the channel names."
        )

    # create paths based on JSON parameters
    if table_path is None:
        table_path = default_table_path(cochlea, seg_channel, s3=s3, mobie_dir=mobie_dir)
    if image_paths is None:
        image_paths = [default_image_path(cochlea, ch, s3=s3, mobie_dir=mobie_dir) for ch in image_channels]
    if seg_path is None:
        seg_path = default_image_path(cochlea, seg_channel, s3=s3, mobie_dir=mobie_dir)

    # use_bg_mask is passed explicitly, so it must not also arrive through the entry.
    kwargs = {**kwargs, **{k: v for k, v in params.items() if k != "use_bg_mask"}}
    object_measures_single(
        table_path=table_path,
        seg_path=seg_path,
        image_paths=image_paths,
        out_paths=out_paths_tmp,
        s3=s3,
        use_bg_mask=use_bg_mask,
        bg_cache_paths=bg_cache_paths_tmp,
        **kwargs,
    )


def object_measures_json_wrapper(
    out_paths: List[str],
    json_file: Optional[str] = None,
    mobie_dir: str = MOBIE_FOLDER,
    use_bg_mask: bool = False,
    bg_cache_paths: List[str] = [],
    s3: Optional[bool] = False,
    image_paths: Optional[List[str]] = None,
    table_path: Optional[str] = None,
    seg_path: Optional[str] = None,
    **kwargs,
):
    """Wrapper function for calculating object measures based on a dictionary in a JSON file.

    Args:
        output_paths: Directory for storing object measures or individual output files.
            If no directory is given, files are stored in the MoBIE project.
        json_file: JSON file containing parameter dictionary.
        mobie_dir: Local MoBIE directory used for creating data paths.
        use_bg_mask: Use background mask for calculating object measures.
        bg_cache_paths: Cache path(s) for background mask in zarr format. Either directory or specific file(s).
        s3: Flag for accessing data stored on S3 bucket.
        image_paths: Optional image paths.
        table_path: Optional path to segmentation table.
        seg_path: Optional segmentation path.
    """
    if json_file is not None:
        param_dicts = load_processing_params(json_file, "object_measures")
        if not param_dicts:
            print(f"{json_file} has no 'object_measures' section. Nothing to do.")
            return
        shared = {"--output": [p for p in out_paths if ".tsv" in p],
                  "--bg_cache_paths": [p for p in bg_cache_paths if ".zarr" in p]}
        for flag, explicit in shared.items():
            if len(param_dicts) > 1 and explicit:
                raise ValueError(
                    f"{json_file} holds {len(param_dicts)} entries, which cannot share the "
                    f"explicit files given with {flag}. Pass a directory instead."
                )
        for entry in param_dicts:
            _object_measures_from_params(
                entry,
                out_paths=out_paths,
                mobie_dir=mobie_dir,
                use_bg_mask=use_bg_mask,
                bg_cache_paths=bg_cache_paths,
                s3=s3,
                image_paths=image_paths,
                table_path=table_path,
                seg_path=seg_path,
                **kwargs,
            )
    else:
        object_measures_single(
            out_paths=out_paths,
            use_bg_mask=use_bg_mask,
            bg_cache_paths=bg_cache_paths or None,
            s3=s3,
            image_paths=image_paths,
            table_path=table_path,
            seg_path=seg_path,
            **kwargs,
        )
