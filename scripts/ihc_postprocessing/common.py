"""Shared code of the IHC count analysis: the frozen crops, the IHC rows, the S3 windows and the windowed row
correction."""
import importlib.util
import os
import sys
from functools import lru_cache

import numpy as np
import pandas as pd
import tifffile
import zarr
from scipy.spatial import cKDTree
from skimage.measure import label as label_pieces
from skimage.segmentation import relabel_sequential

from flamingo_tools.json_utils import STEP_KEYS, load_processing_params
from flamingo_tools.postprocessing.ihc_morphology import correct_ihc_row, ihc_row_reference
from flamingo_tools.postprocessing.label_components import label_components_table, linked_row_path, refine_ihc_row
from flamingo_tools.s3_utils import default_table_path, get_s3_path, read_table

SCRIPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for folder in ("training", "validation", "figures"):
    sys.path.append(os.path.join(SCRIPTS, folder))


def _load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# validation/SGNs and validation/synapses also have a run_evaluation.py, so an import by module name is ambiguous.
COMPONENT_DICT = _load_script(
    "ihc_run_evaluation", os.path.join(SCRIPTS, "validation", "IHCs", "run_evaluation.py")
).COMPONENT_DICT

REPOSITORY = os.path.join(SCRIPTS, "..")
PROCESSING = os.path.join(REPOSITORY, "reproducibility", "processing")
CROP_ROOT = os.path.expanduser("~/Documents/lightsheet-cochlea/IHC_v12_training_data")
# The frozen crop split of the IHC count post-processing (freeze_data.py).
SPLIT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "crop_split.tsv")
VOXEL_SIZE = 0.38
COLUMNS = ["anchor_x", "anchor_y", "anchor_z"]
# Smaller annotations are partial cells at the crop border or annotation debris. The count rule applies the same
# limit to the output instances.
MIN_IHC_SIZE = 5000
# The max_path_deviation of the refined IHC rows, in um.
MAX_PATH_DEVIATION = 15.0
# The cochleae of the IHC test data in scripts/validation/IHCs/run_evaluation.py.
TEST_COCHLEAE = {cochlea for components in COMPONENT_DICT.values() for cochlea in components}
N_BOOTSTRAP = 2000
# Annotations that replace the IHC_v12 training-data file of a crop in this analysis. The training data stay
# unchanged. M_AMD_000112_L 0572 (V): Martin re-annotated the crop on 2026-12-08, because the old annotation held
# many partial cells (README section 15).
REFERENCE_OVERRIDES = {
    "M-AMD-000112-L_crop_0572-0367-0357_Vglut3": os.path.expanduser(
        "~/Documents/lightsheet-cochlea/ihc_annotations/M_AMD_000112_L/"
        "M-AMD-000112-L_crop_0572-0367-0357_Vglut3_annotations_edit.tif"),
}
# The median spacing of neighbouring annotated IHCs in um (results/standard_ihc.tsv). The count interval of a
# crop ends half a spacing inside the crop.
SPACING = {"gerbil": 10.50, "mouse": 8.77}

# The windowed correction of a region (an evaluation plane or a crop), in um along the row path:
# - a larger gap between the row objects of the region starts a new crossing of the row;
# - a crossing is split after MAX_CROSSING, so that the windows stay small;
# - the window holds the row objects within CONTEXT of the crossing, for the reference IHC and the local axis;
# - the path reaches PATH_MARGIN beyond the crossing, and the window HALO beyond the objects.
CROSSING_GAP = 50.0
# ponytail: a merge of two region objects across a split of a long crossing gives two labels. Upgrade: split at
# the largest gap of a long crossing.
MAX_CROSSING = 150.0
CONTEXT = 40.0
PATH_MARGIN = 60.0
HALO = 5.0


def species_of(cochlea):
    return "gerbil" if cochlea.startswith("G") else "mouse"


def gt_crops(sets=("D", "V")):
    """The annotated crops of the given sets of the frozen split (SPLIT_FILE, written by freeze_data.py).

    'start' is the verified crop start in pixels, in (z, y, x) order; 'center' is the crop center in um, in
    (x, y, z) order. A crop of REFERENCE_OVERRIDES takes its annotation from there.
    """
    split = pd.read_csv(SPLIT_FILE, sep="\t")
    crops = []
    for row in split[split["set"].isin(sets)].itertuples():
        folder = os.path.join(CROP_ROOT, row.folder_split)
        start = np.array([row.start_z, row.start_y, row.start_x], dtype=int)
        shape = np.array([row.shape_z, row.shape_y, row.shape_x], dtype=int)
        crops.append({
            "name": row.crop,
            "path": REFERENCE_OVERRIDES.get(row.crop, os.path.join(folder, f"{row.crop}_annotations.tif")),
            "image_path": os.path.join(folder, f"{row.crop}.tif"), "cochlea": row.cochlea, "animal": row.animal,
            "species": row.species, "set": row.set, "origin": row.origin, "model_version": row.model_version,
            "in_sample": bool(row.in_sample), "start": start, "shape": shape,
            "center": list((start + shape / 2)[::-1] * VOXEL_SIZE),
        })
    return crops


def crop_info(crop):
    keys = ("set", "origin", "model_version", "in_sample", "animal", "species")
    return {"crop": crop["name"], **{key: crop[key] for key in keys}}


def crop_start(crop, shape):
    """The verified start of a crop in the volume in pixels, in (z, y, x) order."""
    if tuple(shape) != tuple(crop["shape"]):
        raise ValueError(f"{crop['name']}: shape {tuple(shape)} is not the frozen shape {tuple(crop['shape'])}.")
    return np.asarray(crop["start"])


def annotation_cells(crop):
    """The annotated IHCs of a crop with MIN_IHC_SIZE pixels or more, one label per connected component.

    Like the training transform, a label id that marks two separate cells gives two cells.
    """
    annotation = tifffile.imread(crop["path"])
    pieces = label_pieces(annotation, background=0)
    ids, counts = np.unique(pieces, return_counts=True)
    keep = ids[(ids > 0) & (counts >= MIN_IHC_SIZE)]
    owner = np.zeros(pieces.max() + 1, dtype=annotation.dtype)
    owner[pieces.ravel()] = annotation.ravel()
    owners, n_pieces = np.unique(owner[keep], return_counts=True)
    if (n_pieces > 1).any():
        print(f"{crop['name']}: the annotation ids {owners[n_pieces > 1].tolist()} hold several cells.")
    return relabel_sequential(np.where(np.isin(pieces, keep), pieces, 0))[0].astype("uint32")


def processing_entries(cochlea):
    """The 'label_components' entries of the processing file of a cochlea, in file order."""
    path = os.path.join(PROCESSING, f"{cochlea}_IHC.json")
    return load_processing_params(path, "label_components") if os.path.exists(path) else []


def model_version(cochlea):
    """The IHC segmentation of a cochlea: its IHC_v11b entry, else the last entry of its processing file."""
    versions = [entry["segmentation_channel"] for entry in processing_entries(cochlea)]
    if not versions:
        return None
    return "IHC_v11b" if "IHC_v11b" in versions else versions[-1]


# The replay check of `production_row` per (cochlea, segmentation): instances only in the S3 row and only in the
# replayed row.
ROW_REPLAY = {}


@lru_cache(maxsize=None)
def _production_row(cochlea, segmentation):
    segmentation = segmentation or model_version(cochlea)
    entries = [e for e in processing_entries(cochlea) if e["segmentation_channel"] == segmentation]
    if len(entries) != 1:
        raise ValueError(f"{cochlea}: {len(entries)} processing entries for {segmentation}.")
    entry = entries[0]
    table = read_table(default_table_path(cochlea, segmentation, s3=True), s3=True)
    keys = STEP_KEYS["label_components"] | {"cell_type", "component_list"}
    labeling = label_components_table(table, **{key: value for key, value in entry.items() if key in keys})
    components = entry.get("component_list", [1])

    def row_ids(labeled):
        return np.sort(labeled["label_id"].values[labeled["component_labels"].isin(components)].astype("int64"))

    replayed, replay_ids = labeling.table, row_ids(labeling.table)
    s3_ids = row_ids(table) if "component_labels" in table else replay_ids
    ROW_REPLAY[(cochlea, segmentation)] = (np.setdiff1d(s3_ids, replay_ids).tolist(),
                                           np.setdiff1d(replay_ids, s3_ids).tolist())
    if not np.array_equal(replay_ids, s3_ids):
        print(f"{cochlea} {segmentation}: the replay ({len(replay_ids)} instances) differs from the S3 row "
              f"({len(s3_ids)} instances). The S3 row is used.")
        return (table, s3_ids, *linked_row_path(table, components, return_components=True))
    if entry.get("refine_row"):
        path_components = entry.get("component_list_path") or components
        return (replayed, replay_ids, *linked_row_path(labeling.seed, path_components, return_components=True))
    return (replayed, replay_ids, *linked_row_path(replayed, components, return_components=True))


def production_row(cochlea, segmentation=None):
    """The IHC row of a cochlea: the S3 row, checked by a replay of its processing file.

    The replay uses `label_components_table`. If the S3 table has no 'component_labels', the replayed row is the
    row. If the replay differs from the S3 row, the S3 row is the row, because the published tables use it;
    ROW_REPLAY records the difference. (G_LR_000234_R: `filter_ihc_by_path_deviation` changed since the S3 row.)

    Returns:
        The table with the component labels of the row, the label ids of the row (int64) and the row path in um,
        in (x, y, z) order, sampled at 1 um. The path is `linked_row_path` of the path components: of the seed
        components for a refined row (as `refine_ihc_row`), else of the row components.
    """
    return _production_row(cochlea, segmentation)[:3]


def production_path_components(cochlea, segmentation=None):
    """The component of each point of the `production_row` path, 0 on the links between components.

    For a refined row, these are the seed components, also if `refine_ihc_row` merged them into one row
    component. A gap between two components is a break of the row, not a gap of missed cells.
    """
    return _production_row(cochlea, segmentation)[3]


def path_interval(path, start, shape, species):
    """The count interval of a crop: the runs of path indices inside the crop box, shortened at both ends.

    Args:
        path: The row path in um, in (x, y, z) order, sampled at 1 um.
        start, shape: The crop box in pixels, in (z, y, x) order.
        species: 'mouse' or 'gerbil'. Each run loses half the median IHC spacing at both ends.

    Returns:
        A boolean mask over the path indices.
    """
    low = np.asarray(start)[::-1] * VOXEL_SIZE
    high = (np.asarray(start) + np.asarray(shape))[::-1] * VOXEL_SIZE
    inside = np.all((path >= low) & (path < high), axis=1)
    trim = int(round(SPACING[species] / 2))
    interval = np.zeros(len(path), dtype=bool)
    for run in np.split(np.arange(len(path)), np.flatnonzero(np.diff(inside.astype(int))) + 1):
        if inside[run[0]] and len(run) > 2 * trim:
            interval[run[trim:len(run) - trim]] = True
    return interval


def path_cut(path, start, shape, centers, min_length=50, max_distance=15.0):
    """The part of the row path in a crop, in pixels of the crop in (z, y, x) order, or None.

    The part is the longest run of path points within 20 um of the crop. It is None if the run is shorter than
    `min_length` um, or if the cell centers (pixels of the crop, (z, y, x) order) are more than `max_distance` um
    from it (median).
    """
    path = path[:, ::-1] / VOXEL_SIZE - np.asarray(start)
    margin = 20.0 / VOXEL_SIZE
    inside = np.all((path >= -margin) & (path <= np.array(shape) + margin), axis=1)
    runs = np.split(np.arange(len(path)), np.flatnonzero(np.diff(inside.astype(int))) + 1)
    run = max((run for run in runs if inside[run[0]]), key=len, default=[])
    # The row path is sampled at 1 um.
    if len(run) < min_length or np.median(cKDTree(path[run]).query(centers)[0]) * VOXEL_SIZE > max_distance:
        return None
    return path[run]


def animal_ci(values, animals, rng, denominator=None):
    """The 95% CI of the mean of per-crop values, from resampling the animals.

    With a per-crop `denominator`, the CI of the pooled ratio sum(values) / sum(denominator).
    """
    values = np.asarray(values, dtype="float64")
    denominator = np.ones_like(values) if denominator is None else np.asarray(denominator, dtype="float64")
    groups = [np.flatnonzero(animals == animal) for animal in np.unique(animals)]
    estimates = []
    for _ in range(N_BOOTSTRAP):
        index = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        estimates.append(values[index].sum() / denominator[index].sum())
    return np.percentile(estimates, [2.5, 97.5])


def read_volume(cochlea, segmentation_name, roi, cache_path):
    """Read a region of the S3 segmentation at s0 and cache it as a TIF."""
    if os.path.exists(cache_path):
        return tifffile.imread(cache_path)
    store, _ = get_s3_path(f"{cochlea}/images/ome-zarr/{segmentation_name}.ome.zarr")
    data = zarr.open(store, mode="r")["s0"][roi]
    assert data.max() < 2 ** 32
    data = data.astype("uint32")
    tifffile.imwrite(cache_path, data, compression="zlib")
    return data


def volume_shape(cochlea, segmentation_name):
    store, _ = get_s3_path(f"{cochlea}/images/ome-zarr/{segmentation_name}.ome.zarr")
    return zarr.open(store, mode="r")["s0"].shape


def row_path(table, components):
    """The central path of an IHC row in um, in (x, y, z) order, sampled at 1 um.

    It is the path of `refine_ihc_row` (`linked_row_path`): one path per component, linked in the order of the
    list. One path through all components can miss a part of a row with gaps (M_AMD_N142_R: by 435 um at one crop).
    """
    return linked_row_path(table, components)


def row_variants(table, components, min_sizes):
    """The label ids and the path (`row_path`) of the IHC row for each variant.

    - 'components': the instances of the listed components;
    - 'refined_<min_size>': `refine_ihc_row`, seeded with the same components, with MAX_PATH_DEVIATION and the
      row merged into one component.
    """
    label_ids = table["label_id"].values.astype("int64")
    row = table["component_labels"].isin(components).values
    variants = {}
    for min_size in min_sizes:
        refined, path, _ = refine_ihc_row(table.copy(), components, min_size, MAX_PATH_DEVIATION,
                                          merge_components=True)
        variants[f"refined_{min_size}"] = (label_ids[refined["component_labels"].values == 1], path)
    return {"components": (label_ids[row], path), **variants}


def crossings(region_ids, position):
    """Group the region objects into runs along the path. `position` maps the row ids to the path index (um)."""
    order = position.loc[region_ids].sort_values()
    groups, start, last = [], None, None
    for label_id, index in order.items():
        if start is None or index - last > CROSSING_GAP or index - start > MAX_CROSSING:
            groups.append([])
            start = index
        groups[-1].append(label_id)
        last = index
    return groups


def window_box(table, ids, shape, halo=HALO):
    """The bounding box of the objects plus `halo` um, in pixels, (z, y, x) order, clipped to the volume."""
    rows = table[table["label_id"].isin(ids)]
    low = np.floor(rows[["bb_min_z", "bb_min_y", "bb_min_x"]].values.min(axis=0) / VOXEL_SIZE - halo / VOXEL_SIZE)
    high = np.ceil(rows[["bb_max_z", "bb_max_y", "bb_max_x"]].values.max(axis=0) / VOXEL_SIZE + halo / VOXEL_SIZE)
    low = np.maximum(low.astype(int), 0)
    high = np.minimum(high.astype(int) + 1, shape)
    return low, high


def correct_region(region, start, table, row_ids, path, cochlea, segmentation_name, cache_folder, shape):
    """`correct_ihc_row` in a 3D window around each row crossing of a region.

    Args:
        region: The S3 segmentation in the region, in (z, y, x) order, for example one plane as (1, y, x).
        start: The start of the region in the volume in pixels, in (z, y, x) order.
        table: The segmentation table of the cochlea.
        row_ids: The label ids of the IHC row.
        path: The row path in um, in (x, y, z) order, sampled at 1 um.
        cochlea, segmentation_name: The S3 segmentation, for the windows.
        cache_folder: The folder of the cached windows.
        shape: The volume shape.

    Returns:
        The corrected region. Only the voxels of the row objects of the region take the corrected labels; one id
        per output cell. The counts of the actions of `correct_ihc_row` for these objects, and 'failed' windows.
    """
    region_ids = np.intersect1d(np.unique(region), row_ids)
    rows = table[table["label_id"].isin(row_ids)]
    position = pd.Series(cKDTree(path).query(rows[COLUMNS].values)[1], index=rows["label_id"].values.astype("int64"))
    start = np.asarray(start)
    corrected = np.zeros(region.shape, dtype="uint32")
    actions, offset = {"failed": 0}, 0
    for group in crossings(region_ids, position):
        low_index, high_index = position.loc[group].min(), position.loc[group].max()
        context = position.index[(position >= low_index - CONTEXT) & (position <= high_index + CONTEXT)]
        low, high = window_box(table, context, shape)
        key = "_".join(f"{a}-{b}" for a, b in zip(low, high))
        window = read_volume(cochlea, segmentation_name, tuple(slice(a, b) for a, b in zip(low, high)),
                             os.path.join(cache_folder, f"{cochlea}_{segmentation_name}_{key}.tif"))
        window, forward, _ = relabel_sequential(np.where(np.isin(window, row_ids), window, 0))
        window = window.astype("uint32")
        local_path = path[max(low_index - int(PATH_MARGIN), 0):high_index + int(PATH_MARGIN) + 1]
        local_path = local_path[:, ::-1] / VOXEL_SIZE - low
        group_ids = forward[np.array(group)]
        overlap_low = np.maximum(low, start)
        overlap_high = np.minimum(high, start + np.array(region.shape))
        in_window = tuple(slice(a - w, b - w) for a, b, w in zip(overlap_low, overlap_high, low))
        in_region = tuple(slice(a - s, b - s) for a, b, s in zip(overlap_low, overlap_high, start))
        mask = np.isin(window[in_window], group_ids)
        try:
            reference = ihc_row_reference([window], local_path, VOXEL_SIZE)
            labels, report, _ = correct_ihc_row(window, local_path, reference, VOXEL_SIZE)
        except Exception as error:
            # One failed window keeps its input, so the other crossings of the region are still scored.
            print(f"  correct_ihc_row failed for {len(group)} region objects, window {key}: {error!r}")
            actions["failed"] += 1
            labels, report = window, None
        output = labels[in_window]
        target = corrected[in_region]
        target[mask] = np.where(output[mask] > 0, output[mask] + offset, 0)
        offset += int(labels.max()) + 1
        if report is not None:
            for action, count in report[report["label_id"].isin(group_ids)]["action"].value_counts().items():
                actions[action] = actions.get(action, 0) + int(count)
        print(f"  crossing of {len(group)} region objects, window {high - low} px")
    return corrected, actions
