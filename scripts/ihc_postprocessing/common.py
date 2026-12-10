"""Shared code of the IHC count post-processing: the method file, the frozen crops, the IHC rows and the S3 reads."""
import importlib.util
import json
import os
import sys
from functools import lru_cache

import numpy as np
import pandas as pd
import tifffile
from skimage.measure import label as label_pieces
from skimage.segmentation import relabel_sequential

from flamingo_tools.annotation.crop_reference import open_source
from flamingo_tools.json_utils import STEP_KEYS, load_processing_params
from flamingo_tools.postprocessing.cochlea_mapping import tonotopic_mapping
from flamingo_tools.postprocessing.label_components import label_components_table, linked_row_path
from flamingo_tools.s3_utils import default_table_path, read_table

SCRIPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for folder in ("validation", "figures"):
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
RECORDS = os.path.join(REPOSITORY, "reproducibility", "postprocessing")
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
CROP_ROOT = os.path.expanduser("~/Documents/lightsheet-cochlea/IHC_v12_training_data")
# The frozen crop split of the IHC count post-processing (step 0).
SPLIT_FILE = os.path.join(RESULTS, "crop_split.tsv")
# The method of a post-processed version <base>_<SUFFIX>. A new method or new settings get a new suffix and a new
# method file; a name is never reused.
SUFFIX = "pp1"
METHOD_FILE = os.path.join(RECORDS, f"{SUFFIX}_method.json")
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
# many partial cells (step 1).
REFERENCE_OVERRIDES = {
    "M-AMD-000112-L_crop_0572-0367-0357_Vglut3": os.path.expanduser(
        "~/Documents/lightsheet-cochlea/ihc_annotations/M_AMD_000112_L/"
        "M-AMD-000112-L_crop_0572-0367-0357_Vglut3_annotations_edit.tif"),
}
# The median spacing of neighbouring annotated IHCs in um (results/standard_ihc.tsv). The count interval of a
# crop ends half a spacing inside the crop.
SPACING = {"gerbil": 10.50, "mouse": 8.77}


def load_method():
    """The settings of the method SUFFIX: 'windows' (`plan_windows`), 'correction' (`correct_ihc_row`), 'tips' (the
    tip detection) and 'screen' (the ranges of `ihc_row_quality` for the row counts)."""
    with open(METHOD_FILE) as f:
        method = json.load(f)
    method["correction"]["elongation"] = tuple(method["correction"]["elongation"])
    method["tips"]["tip_distance"] = tuple(method["tips"]["tip_distance"])
    for key in ("size_range", "axis_range"):
        method["screen"][key] = tuple(method["screen"][key])
    return method


def version_name(base):
    """The post-processed version of a base segmentation, for example IHC_v12 -> IHC_v12_pp1."""
    return f"{base}_{SUFFIX}"


def write_results(name, table, output=None, update=False):
    """Write a table to RESULTS/<name> and, if given, to <output>/<name>.

    With `update`, only the rows of the cochleae of `table` are replaced; the rows of the other cochleae stay.
    """
    path = os.path.join(RESULTS, name)
    if update and os.path.exists(path):
        saved = pd.read_csv(path, sep="\t")
        table = pd.concat([saved[~saved["cochlea"].isin(table["cochlea"])], table], ignore_index=True)
    for folder in (RESULTS, output):
        if folder is not None:
            table.to_csv(os.path.join(folder, name), sep="\t", index=False)
    return table


def gt_crops(sets=("D", "V")):
    """The annotated crops of the given sets of the frozen split (SPLIT_FILE).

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
    """The IHC segmentation of IHC_v11b_pp1 and of the shape files: the IHC_v11b entry of the processing file of a
    cochlea, else its last entry. The post-processing of another base takes the base as an argument."""
    versions = [entry["segmentation_channel"] for entry in processing_entries(cochlea)]
    if not versions:
        return None
    return "IHC_v11b" if "IHC_v11b" in versions else versions[-1]


@lru_cache(maxsize=None)
def _production_row(cochlea, segmentation):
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
    row. If the replay differs from the S3 row, the S3 row is the row, because the published tables use it.
    (G_LR_000234_R: `filter_ihc_by_path_deviation` changed since the S3 row.)

    Returns:
        The table with the component labels of the row, the label ids of the row (int64) and the row path in um,
        in (x, y, z) order, sampled at 1 um. The path is `linked_row_path` of the path components: of the seed
        components for a refined row (as `refine_ihc_row`), else of the row components.
    """
    return _production_row(cochlea, segmentation or model_version(cochlea))[:3]


def production_path_components(cochlea, segmentation=None):
    """The component of each point of the `production_row` path, 0 on the links between components.

    For a refined row, these are the seed components, also if `refine_ihc_row` merged them into one row
    component. A gap between two components is a break of the row, not a gap of missed cells.
    """
    return _production_row(cochlea, segmentation or model_version(cochlea))[3]


def tonotopic_path(cochlea, segmentation=None):
    """The central path of the tonotopic mapping of the production row, densified to 1 um.

    Args:
        segmentation: The IHC segmentation. Default: `common.model_version`.

    Returns:
        The path points in um, (x, y, z) order, and the distance from the apex in um, the length fraction and
        the frequency at each point. OTOF cochleae use the OTOF map.
    """
    segmentation = segmentation or model_version(cochlea)
    table, _, _ = production_row(cochlea, segmentation)
    entry = next(e for e in processing_entries(cochlea) if e["segmentation_channel"] == segmentation)
    _, path = tonotopic_mapping(table, component_label=entry.get("component_list", [1]), cell_type="ihc",
                                animal="gerbil" if cochlea.startswith("G") else "mouse", otof="OTOF" in cochlea)
    path = path.sort_values("length[µm]")
    points = path[["x", "y", "z"]].values.astype(float)
    values = path[["length[µm]", "length_fraction", "frequency[kHz]"]].values
    steps = np.maximum(np.ceil(np.linalg.norm(np.diff(points, axis=0), axis=1)).astype(int), 1)
    fractions = np.concatenate([np.arange(n) / n for n in steps] + [np.zeros(1)])
    index = np.concatenate([np.full(n, i) for i, n in enumerate(steps)] + [np.array([len(points) - 1])])
    after = np.minimum(index + 1, len(points) - 1)
    dense_points = points[index] + fractions[:, None] * (points[after] - points[index])
    dense_values = values[index] + fractions[:, None] * (values[after] - values[index])
    return dense_points, dense_values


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


def read_volume(cochlea, segmentation_name, roi, cache_path):
    """Read a region of the S3 segmentation at s0 and cache it as a TIF."""
    if os.path.exists(cache_path):
        return tifffile.imread(cache_path)
    data = open_source(cochlea, segmentation_name)[roi]
    assert data.max() < 2 ** 32
    data = data.astype("uint32")
    tifffile.imwrite(cache_path, data, compression="zlib")
    return data


def volume_shape(cochlea, segmentation_name):
    return open_source(cochlea, segmentation_name).shape


def window_box(table, ids, shape, halo):
    """The bounding box of the objects plus `halo` um, in pixels, (z, y, x) order, clipped to the volume."""
    rows = table[table["label_id"].isin(ids)]
    low = np.floor(rows[["bb_min_z", "bb_min_y", "bb_min_x"]].values.min(axis=0) / VOXEL_SIZE - halo / VOXEL_SIZE)
    high = np.ceil(rows[["bb_max_z", "bb_max_y", "bb_max_x"]].values.max(axis=0) / VOXEL_SIZE + halo / VOXEL_SIZE)
    low = np.maximum(low.astype(int), 0)
    high = np.minimum(high.astype(int) + 1, shape)
    return low, high
