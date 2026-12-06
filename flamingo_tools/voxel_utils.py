"""Geometry on the voxel grid: voxel sizes, axis order, boxes, borders and extents.

Positions in tables are in micrometer and in (x, y, z) order. Arrays are in (z, y, x) order. A voxel size is
always given in (x, y, z) order. This module depends only on numpy, so every subpackage can use it.
"""
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

# The two axes of the projection plane of each slice axis.
AXIS_PROJECTION = {
    "z": ("x", "y"),
    "y": ("x", "z"),
    "x": ("y", "z"),
}

# The dimension of each axis name in a (z, y, x) array.
AXIS_ZYX_DIM = {"z": 0, "y": 1, "x": 2}

Box = Tuple[slice, ...]


def normalize_voxel_size(voxel_size: Union[float, Sequence[float]]) -> Tuple[float, float, float]:
    """Normalize a voxel size to a (x, y, z) tuple of three floats.

    Args:
        voxel_size: Voxel size in micrometer: a scalar for isotropic data, a sequence with one value, or a
            sequence of three values in (x, y, z) order.

    Returns:
        The voxel size in (x, y, z) order.
    """
    if np.ndim(voxel_size) == 0:
        return (float(voxel_size),) * 3
    values = tuple(float(v) for v in voxel_size)
    if len(values) == 1:
        values = values * 3
    if len(values) != 3:
        raise ValueError(f"voxel_size must have 1 or 3 values, got {len(values)}.")
    return values


def position_to_voxel(
    position: Sequence[float], voxel_size: Union[float, Sequence[float]], scale: int = 0,
) -> np.ndarray:
    """Get the (z, y, x) voxel of a position in micrometer, in (x, y, z) order, at a scale level.

    Each scale level doubles the voxel size.
    """
    voxel_size_zyx = np.asarray(normalize_voxel_size(voxel_size))[::-1]
    return np.round(np.asarray(position, dtype="float64")[::-1] / (voxel_size_zyx * 2 ** scale)).astype(int)


def downscaled_centroids(
    centroids: np.ndarray,
    scale_factor: Union[int, Sequence[int]],
    ref_dimensions: Optional[Tuple[float, float, float]] = None,
    component_labels: Optional[List[int]] = None,
    downsample_mode: str = "accumulated",
) -> np.typing.NDArray:
    """Downscale centroids in dataframe.

    Args:
        centroids: Centroids of SGN segmentation, ndarray of shape (N, 3)
        scale_factor: Factor for downscaling coordinates, either a single value or one value per
            axis, in the same axis order as the centroids.
        ref_dimensions: Reference dimensions for downscaling. Taken from centroids if not supplied.
        component_labels: List of component labels, which has to be supplied for the downsampling mode 'components'
        downsample_mode: Flag for downsampling, either 'accumulated', 'capped', or 'components'.

    Returns:
        The downscaled array
    """
    factors = np.broadcast_to(np.asarray(scale_factor), (3,))
    centroids_scaled = [(c[0] / factors[0], c[1] / factors[1], c[2] / factors[2]) for c in centroids]

    if ref_dimensions is None:
        ref_dimensions = (max([c[0] for c in centroids]),
                          max([c[1] for c in centroids]),
                          max([c[2] for c in centroids]))

    bounding_dimensions_scaled = tuple(round(b // f + 1) for b, f in zip(ref_dimensions, factors))
    new_array = np.zeros(bounding_dimensions_scaled)

    if downsample_mode == "accumulated":
        for c in centroids_scaled:
            new_array[int(c[0]), int(c[1]), int(c[2])] += 1

    elif downsample_mode == "capped":
        for c in centroids_scaled:
            new_array[int(c[0]), int(c[1]), int(c[2])] = 1

    elif downsample_mode == "components":
        if component_labels is None:
            raise KeyError("Component labels must be supplied for downsampling with mode 'components'.")
        for comp, centr in zip(component_labels, centroids_scaled):
            if comp != 0:
                new_array[int(centr[0]), int(centr[1]), int(centr[2])] = comp

    else:
        raise ValueError("Choose one of the downsampling modes 'accumulated', 'capped', or 'components'.")

    new_array = np.round(new_array).astype(int)

    return new_array


def voxel_box(voxels: np.ndarray, shape: Sequence[int], pad: int = 0) -> Box:
    """Get the bounding box of voxels, (n x ndim), with `pad` voxels on each side, clipped to the shape."""
    low, high = voxels.min(axis=0) - pad, voxels.max(axis=0) + pad + 1
    return tuple(slice(max(0, int(lo)), min(int(size), int(hi))) for lo, hi, size in zip(low, high, shape))


def padded_box(box: Box, shape: Sequence[int], pad: int = 1) -> Box:
    """Get a box with `pad` voxels on each side, clipped to the shape."""
    return tuple(slice(max(sl.start - pad, 0), min(sl.stop + pad, size)) for sl, size in zip(box, shape))


def union_box(boxes: Sequence[Box], shape: Sequence[int], pad: int = 0) -> Box:
    """Get the box that holds all boxes, with `pad` voxels on each side, clipped to the shape."""
    return tuple(
        slice(max(0, min(b[d].start for b in boxes) - pad), min(shape[d], max(b[d].stop for b in boxes) + pad))
        for d in range(len(shape))
    )


def box_at_border(box: Box, shape: Sequence[int]) -> bool:
    """Whether a box touches the border of an array with the given shape."""
    return any(sl.start == 0 or sl.stop == size for sl, size in zip(box, shape))


def voxels_at_border(voxels: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    """Whether each voxel, (n x ndim), lies on the border of an array with the given shape."""
    return ((voxels == 0) | (voxels == np.array(shape) - 1)).any(axis=1)


def projected_extent(voxels: np.ndarray, direction: np.ndarray, voxel_size: float = 1.0) -> float:
    """Get the 2-98 percentile span of the voxels along a direction, in units of `voxel_size`."""
    projection = voxels @ direction
    return float(np.percentile(projection, 98) - np.percentile(projection, 2)) * voxel_size
