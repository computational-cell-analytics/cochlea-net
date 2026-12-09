"""Step 2 of the IHC count post-processing: the screened 3D correction of a whole cochlea (README section 16).

The correction is `flamingo_tools.postprocessing.ihc_cochlea_correction`: windows along the row path,
`correct_ihc_row` per window, and one writer per voxel. This script derives its settings per fold, screens the
rows, scores the variants on the GT crops through the production path, and runs the whole rows.

Steps:
- settings: the settings of `correct_ihc_row`, of the tip detection and of the screen per fold (one animal of D
  left out) and for all D animals (for V). The tip grid runs on the D crops (cached in tip_grid.tsv).
- screen: the ellipsoid tables of the rows and the screen (`ihc_row_quality` flags and the collapse flag).
- develop: the variants C0 (no correction), C1 (full row) and C2 (screened) on D, and the decision of the rule.
  The adopted variant is ADOPTED (Martin's decision).
- whole, cases, identity, validate, summaries: see their functions.
- reference_develop, reference_whole, reference_cases: the variant C1r (C1 with `check_references`, review of
  2026-12-08) on D against C0 and C1, on the whole rows and on the cases. Its tables have the prefix step2r.
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
import tifffile
import zarr
from scipy.spatial import cKDTree

from flamingo_tools.annotation.crop_reference import open_source, read_padded
from flamingo_tools.postprocessing.ihc_cochlea_correction import (
    REFERENCE_KEYS, CochleaCorrection, apply_patches, check_references, correct_window, corrected_row, plan_windows,
    stitch_windows, window_reference,
)
from flamingo_tools.postprocessing.label_components import compute_table_on_the_fly
from flamingo_tools.postprocessing.ihc_morphology import TIP_DISTANCE, row_frame
from flamingo_tools.postprocessing.ihc_quality import ihc_row_quality
from flamingo_tools.postprocessing.measurements import compute_object_measures_impl
from flamingo_tools.s3_utils import get_s3_path

import endpoints as ep
from common import (
    COLUMNS, MAX_PATH_DEVIATION, MIN_IHC_SIZE, SPLIT_FILE, VOXEL_SIZE, annotation_cells, crop_info, crop_start,
    gt_crops, model_version, path_interval, processing_entries, production_path_components, production_row,
    read_volume, volume_shape, window_box,
)
from estimate_count import cochlea_row, estimate, wide_reference
from evaluate_crops import SYNAPSE_HALO, read_box, synapse_detections
from freeze_data import located
from shape_analysis import correction_settings, find_tips, gt_row, tip_counts
from shape_files import cochlea_table, tonotopic_path

RESULTS = os.path.dirname(SPLIT_FILE)
DEFAULT_OUTPUT = os.path.expanduser("~/Documents/lightsheet-cochlea/ihc_postprocessing/step2_2026-12")
REFERENCE_CELLS = os.path.expanduser("~/Documents/lightsheet-cochlea/ihc_shape_tonotopy/reference_cells.tsv")
# The grid of the path tip detector, in um (the grid of shape_analysis.py), and the default of the module.
TIP_PROMINENCES = [0.5, 1.0, 1.5, 2.0, 3.0]
TIP_SPACINGS = [3.0, 4.5, 6.0]
DEFAULT_TIPS = (1.0, 4.5)
# Fixed and declared: the upper limit of the tip distance has a margin for row paths off the cell centers (MWfLS).
TIP_DISTANCE_HIGH = TIP_DISTANCE[1]
N_WORKERS = 3
ALL_D = "all_D"
CHOICE_FILE = os.path.join(RESULTS, "step2_choice.json")
CROP_CACHE = os.path.join(DEFAULT_OUTPUT, "cache")
BASELINE = os.path.expanduser("~/Documents/lightsheet-cochlea/ihc_postprocessing/step0_2026-12/baseline_crops.tsv")


def grid_crop(crop):
    """The tip counts of the path detector for the grid of prominence and spacing in one annotated crop."""
    loaded = gt_row(crop)
    if loaded is None:
        return []
    gt, path, reference = loaded
    frame = row_frame(gt, path, reference)
    rows = []
    for prominence in TIP_PROMINENCES:
        for spacing in TIP_SPACINGS:
            tips = find_tips("path", gt, frame, reference, min_prominence=prominence, min_spacing=spacing)
            rows.append({"crop": crop["name"], "animal": crop["animal"], "set": crop["set"],
                         "prominence": prominence, "spacing": spacing, **tip_counts(tips, frame[0])})
    print(f"{crop['name']}: grid done")
    return rows


def tip_grid(output):
    path = os.path.join(output, "tip_grid.tsv")
    if os.path.exists(path):
        return pd.read_csv(path, sep="\t")
    crops = gt_crops(sets=("D",))
    with ProcessPoolExecutor(N_WORKERS) as executor:
        grid = pd.DataFrame(sum(executor.map(grid_crop, crops), []))
    grid.to_csv(path, sep="\t", index=False)
    return grid


def reference_cells():
    """The complete annotated cells of the D crops with the path-frame columns (shape files of step 0)."""
    cells = pd.read_csv(REFERENCE_CELLS, sep="\t")
    cells = cells[(cells["set"] == "D") & ~cells["border"]]
    return cells.dropna(subset=["n_rel_reference"])


def fold_settings(cells, grid, animal=None):
    """The settings of one fold: from the D cells and crops of the other animals (all D for animal None)."""
    other = cells[cells["animal"] != animal]
    correction = correction_settings(other.rename(columns={"n_rel": "n_rel_crop", "n_rel_reference": "n_rel"}))
    totals = grid[grid["animal"] != animal].groupby(["prominence", "spacing"])[["one", "n_gt"]].sum()
    fraction = (totals["one"] / totals["n_gt"]).rename("fraction").reset_index()
    # Ties go to the module default, then to the smaller prominence and spacing.
    fraction["default"] = [(p, s) == DEFAULT_TIPS for p, s in zip(fraction["prominence"], fraction["spacing"])]
    best = fraction.sort_values(["fraction", "default", "prominence", "spacing"],
                                ascending=[False, False, True, True]).iloc[0]
    distances = np.concatenate([other["top_distance_rel"].dropna(), other["bottom_distance_rel"].dropna()])
    tips = {"min_prominence": float(best["prominence"]), "min_spacing": float(best["spacing"]),
            "tip_distance": (float(np.percentile(distances, 1)), TIP_DISTANCE_HIGH)}
    # The screen ranges (`ihc_row_quality`): size relative to the crop median, the main axis relative to the
    # crop median of the complete cells, and the elongation.
    a_rel = other["a"] / other.groupby("crop")["a"].transform("median")
    screen = {"size_range": (float(other["n_rel"].quantile(0.01)), float(other["n_rel"].quantile(0.99))),
              "axis_range": (float(a_rel.quantile(0.01)), float(a_rel.quantile(0.99))),
              "min_elongation": float(other["elongation"].quantile(0.01))}
    return {"correction": correction, "tips": tips, "screen": screen, "tip_fraction": float(best["fraction"])}


def settings_step(output):
    grid = tip_grid(output)
    cells = reference_cells()
    folds = {ALL_D: fold_settings(cells, grid)}
    for animal in sorted(cells["animal"].unique()):
        folds[animal] = fold_settings(cells, grid, animal)
    rows = []
    for fold, settings in folds.items():
        row = {"fold": fold, "tip_fraction": settings["tip_fraction"]}
        for group in ("correction", "tips", "screen"):
            for key, value in settings[group].items():
                row[f"{group}.{key}"] = json.dumps(value)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(RESULTS, "step2_settings.tsv"), sep="\t", index=False)
    with open(os.path.join(output, "settings.json"), "w") as f:
        json.dump(folds, f, indent=2)
    print(table.to_string(index=False))
    return folds


def load_settings(output):
    with open(os.path.join(output, "settings.json")) as f:
        folds = json.load(f)
    for settings in folds.values():
        settings["tips"]["tip_distance"] = tuple(settings["tips"]["tip_distance"])
        settings["correction"]["elongation"] = tuple(settings["correction"]["elongation"])
        for key in ("size_range", "axis_range"):
            settings["screen"][key] = tuple(settings["screen"][key])
    return folds


# The MWfLS cochleae (set C is in M_AMD_000126_R): whole rows and cases, no GT crops.
MWFLS = ["M_AMD_000126_L", "M_AMD_000126_R", "M_AMD_000127_L", "M_AMD_000127_R", "M_AMD_000137_L",
         "M_AMD_000137_R"]
# The screen: the flagged classes of `ihc_row_quality`, and the collapse flag of step 1 (the local reference below
# COLLAPSE times the reference within 500 um).
SCREEN_CLASSES = ["merged", "fragment", "shape", "off_row"]
COLLAPSE = 0.8
# The windows (declared, not tuned): core length, halo (one cell length, to-do), core margin around a flag.
WINDOW_SETTINGS = {"block": 120.0, "halo": 30.0, "pad": 15.0}
# A window is run for a crop if its box meets the crop box grown by this margin in um (the synapse window).
CROP_MARGIN = SYNAPSE_HALO + 5.0
VARIANTS = ["C0", "C1", "C2"]
# C1 with the check of the window references (`check_references`). Not adopted before Martin's decision.
REFERENCE_VARIANT = "C1r"
REFERENCE_PREFIX = "step2r"


class Segmentation:
    """The S3 segmentation of a cochlea at s0, opened in each process. Reads of a window can be cached."""

    def __init__(self, cochlea, name, cache=None):
        self.cochlea, self.name, self.cache = cochlea, name, cache
        self._array = None

    def __getstate__(self):
        return {"cochlea": self.cochlea, "name": self.name, "cache": self.cache, "_array": None}

    @property
    def array(self):
        if self._array is None:
            store, _ = get_s3_path(f"{self.cochlea}/images/ome-zarr/{self.name}.ome.zarr")
            self._array = zarr.open(store, mode="r")["s0"]
        return self._array

    @property
    def shape(self):
        return self.array.shape

    @property
    def chunks(self):
        return self.array.chunks

    def __getitem__(self, key):
        if self.cache is None:
            return self.array[key]
        name = "_".join(f"{k.start}-{k.stop}" for k in key)
        path = os.path.join(self.cache, f"{self.cochlea}_{self.name}_{name}.tif")
        return read_volume(self.cochlea, self.name, key, path)


def row_components(cochlea):
    """The component list of the processing entry of the model version of a cochlea."""
    version = model_version(cochlea)
    entry = next(e for e in processing_entries(cochlea) if e["segmentation_channel"] == version)
    return list(entry.get("component_list", [1]))


def cochleae(sets=("D", "V")):
    split = pd.read_csv(SPLIT_FILE, sep="\t")
    return sorted(split.loc[split["set"].isin(sets), "cochlea"].unique())


def ellipsoid_table(output, cochlea):
    """The ellipsoid measures of the row instances (feature set 'ellipsoid'), cached in ellipsoid/."""
    version = model_version(cochlea)
    path = os.path.join(output, "ellipsoid", f"{cochlea}_{version}.tsv")
    if os.path.exists(path):
        return pd.read_csv(path, sep="\t")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    table, row_ids, _ = production_row(cochlea)
    segmentation = Segmentation(cochlea, version).array
    start = time.time()
    rows = table[table["label_id"].astype("int64").isin(row_ids)]
    ellipsoids = compute_object_measures_impl(segmentation, segmentation, voxel_size=(VOXEL_SIZE,) * 3, table=rows,
                                              feature_set="ellipsoid")
    ellipsoids.to_csv(path, sep="\t", index=False)
    print(f"{cochlea} {version}: ellipsoids of {len(rows)} row instances in {time.time() - start:.0f} s")
    return ellipsoids


def screen_row(output, cochlea, settings):
    """The screen of the row of a cochlea: one row per row instance with its class and the flags.

    'flagged' is a class of SCREEN_CLASSES or the collapse flag. The classes come from `ihc_row_quality` with
    the ellipsoids, the production path and its components, and the screen ranges of the fold.
    """
    table, row_ids, path = production_row(cochlea)
    objects, _ = ihc_row_quality(table, row_components(cochlea), ellipsoid_table(output, cochlea),
                                 max_path_distance=MAX_PATH_DEVIATION, path=path,
                                 path_components=production_path_components(cochlea), **settings["screen"])
    row = objects[objects["class"] != "extra"].copy()
    row["label_id"] = row["label_id"].astype("int64")
    assert set(row["label_id"]) == set(row_ids.tolist())
    instances, row_path = cochlea_row(cochlea)
    state = estimate(instances, row_path, settings["screen"]["size_range"])
    measured = state["row"]
    ratio = pd.Series(measured["reference_size"].values / wide_reference(measured, settings["screen"]["size_range"]),
                      index=measured["label_id"].values.astype("int64"))
    row["collapse_ratio"] = ratio.reindex(row["label_id"]).values
    row["collapse"] = row["collapse_ratio"] < COLLAPSE
    row["flagged"] = row["class"].isin(SCREEN_CLASSES) | row["collapse"]
    return row


@lru_cache(maxsize=None)
def cochlea_screen(output, cochlea, fold):
    return screen_row(output, cochlea, load_settings(output)[fold])


def fold_of(cochlea, sets):
    """The fold of the settings: the animal of the cochlea for D, all D animals for V."""
    if sets == ("V",) or cochlea in MWFLS:
        return ALL_D
    split = pd.read_csv(SPLIT_FILE, sep="\t")
    return split.loc[split["cochlea"] == cochlea, "animal"].iloc[0]


def crop_boxes(crops):
    margin = int(np.ceil(CROP_MARGIN / VOXEL_SIZE))
    return [(np.asarray(c["start"]) - margin, np.asarray(c["start"]) + np.asarray(c["shape"]) + margin) for c in crops]


def meets(window, boxes):
    return any(np.all(window.start < high) and np.all(window.stop > low) for low, high in boxes)


def plan_variant(output, cochlea, variant, fold, window_settings=None):
    """The windows of a variant over the whole row (none for C0) and the screen of the fold."""
    table, row_ids, path = production_row(cochlea)
    screen = cochlea_screen(output, cochlea, fold)
    if variant == "C0":
        return [], screen
    flagged = screen.loc[screen["flagged"], "label_id"].values if variant.startswith("C2") else None
    shape = Segmentation(cochlea, model_version(cochlea)).shape
    windows = plan_windows(table, row_ids, path, shape, VOXEL_SIZE, flagged, **(window_settings or WINDOW_SETTINGS))
    return windows, screen


def run_cochlea(output, cochlea, variant, fold, crops=None, cache=None, n_workers=N_WORKERS, window_settings=None,
                reference_check=False):
    """Correct the row of a cochlea with a variant: all windows, or the windows that meet the crop boxes.

    The window placement is that of the whole row, so the crop output equals that of a whole-row run. With
    `reference_check`, the references of all windows of the row are checked (`check_references`) also if only
    some windows run.

    Without `reference_check`, a run of all windows reports the check of the references that the windows used
    (`check_references`); the correction does not change.

    Returns:
        A dict with 'correction' (None for C0), 'windows' (all planned windows), 'run' (the windows that ran),
        'results' (of `correct_window`), 'screen', 'seconds', 'references' (the table of `check_references`, or
        empty) and 'reference_seconds' (the summed time of the reference pass over the windows, from its first
        run if cached).
    """
    table, row_ids, path = production_row(cochlea)
    windows, screen = plan_variant(output, cochlea, variant, fold, window_settings)
    run = {"correction": None, "windows": windows, "run": [], "results": [], "screen": screen, "seconds": 0.0,
           "stitch_seconds": 0.0, "references": pd.DataFrame(), "reference_seconds": 0.0}
    if variant == "C0":
        return run
    selected = windows if crops is None else [w for w in windows if meets(w, crop_boxes(crops))]
    settings = load_settings(output)[fold]
    segmentation = Segmentation(cochlea, model_version(cochlea), cache)
    references = [None] * len(selected)
    if reference_check:
        own = window_references(output, cochlea, fold, windows, segmentation, path, settings, n_workers)
        checked, run["references"] = check_references(windows, own)
        run["reference_seconds"] = float(sum(reference["seconds"] for reference in own))
        references = [checked[w.index] for w in selected]
    start = time.time()
    with ProcessPoolExecutor(n_workers) as executor:
        results = list(executor.map(_correct, [segmentation] * len(selected), selected, [path] * len(selected),
                                    [settings] * len(selected), references))
    if not reference_check and crops is None and len(results):
        _, run["references"] = check_references(windows, [result.reference for result in results])
    stitch_start = time.time()
    correction = stitch_windows(results, table, VOXEL_SIZE)
    correction.references = run["references"]
    run.update(correction=correction, run=selected, results=results, seconds=time.time() - start,
               stitch_seconds=time.time() - stitch_start)
    name = f"{variant} with the reference check" if reference_check else variant
    print(f"{cochlea} {name} ({fold}): {len(selected)} of {len(windows)} windows, "
          f"{len(correction.patches)} changed voxels, {run['seconds']:.0f} s")
    return run


def _correct(segmentation, window, path, settings, reference=None):
    return correct_window(segmentation, window, path, VOXEL_SIZE, tip_settings=settings["tips"], reference=reference,
                          **settings["correction"])


def _reference(segmentation, window, path, settings):
    start = time.time()
    reference = window_reference(segmentation, window, path, VOXEL_SIZE, tip_settings=settings["tips"])
    return {**reference, "seconds": time.time() - start}


def window_references(output, cochlea, fold, windows, segmentation, path, settings, n_workers=N_WORKERS):
    """The reference of each window of the row (`window_reference`), cached in references/<cochlea>_<fold>.tsv.

    The cache also holds the run time of each window ('seconds').
    """
    cache_path = os.path.join(output, "references", f"{cochlea}_{fold}.tsv")
    if os.path.exists(cache_path):
        table = pd.read_csv(cache_path, sep="\t")
        if table["window"].tolist() != [w.index for w in windows]:
            raise RuntimeError(f"{cache_path} does not match the windows of {cochlea}.")
    else:
        with ProcessPoolExecutor(n_workers) as executor:
            references = list(executor.map(_reference, [segmentation] * len(windows), windows,
                                           [path] * len(windows), [settings] * len(windows)))
        table = pd.DataFrame([{"window": w.index, **{key: r[key] for key in REFERENCE_KEYS}, "support": r["support"],
                               **dict(zip(["axis_z", "axis_y", "axis_x"], r["axis"])), "seconds": r["seconds"]}
                              for w, r in zip(windows, references)])
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        table.to_csv(cache_path, sep="\t", index=False)
    return [{**{key: float(row[key]) for key in REFERENCE_KEYS}, "support": int(row["support"]),
             "axis": row[["axis_z", "axis_y", "axis_x"]].values.astype(float), "seconds": float(row["seconds"])}
            for _, row in table.iterrows()]


def screen_step(output):
    """The ellipsoid tables and the screen of the D/V and MWfLS rows, with the settings of all D animals."""
    rows = []
    for cochlea in cochleae() + MWFLS:
        start = time.time()
        screen = cochlea_screen(output, cochlea, ALL_D)
        counts = screen["class"].value_counts()
        rows.append({"cochlea": cochlea, "segmentation": model_version(cochlea), "row": len(screen),
                     "screen_seconds": time.time() - start,
                     **{name: int(counts.get(name, 0)) for name in ["normal"] + SCREEN_CLASSES},
                     "collapse": int(screen["collapse"].sum()), "flagged": int(screen["flagged"].sum()),
                     "flagged_fraction": float(screen["flagged"].mean()),
                     "missed_in_components": int(screen["missed"].sum())})
        print(rows[-1])
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(output, "screen_all_D.tsv"), sep="\t", index=False)
    table.to_csv(os.path.join(RESULTS, "step2_screen.tsv"), sep="\t", index=False)
    print(table.round(3).to_string(index=False))


def row_box_ids(table, correction, labels):
    """The base label ids whose bounding boxes hold the output labels."""
    if correction is None or len(correction.labels) == 0:
        return np.asarray(labels, dtype="int64")
    base_ids = correction.labels.set_index("label_id")["base_ids"]
    ids = set()
    for label_id in labels:
        if label_id in base_ids.index:
            ids.update(int(i) for i in base_ids[label_id].split(","))
        else:
            ids.add(int(label_id))
    return np.array(sorted(ids), dtype="int64")


def synapse_scores(crop, gt, row_labels, start, table, row_ids, correction, volume, cache):
    """The synapse endpoint of step 0 (`evaluate_crops.synapse_endpoint`) on the corrected row."""
    detections = synapse_detections(crop["cochlea"])
    if detections is None:
        return {}
    eligible = ep.eligible_cells(gt)
    reference_counts = ep.assign_synapses(gt, detections, start)
    owners = ep.owner_labels(row_labels, gt, eligible)
    output_counts = pd.Series(dtype="int64")
    if len(owners):
        low, high = window_box(table, row_box_ids(table, correction, owners), volume, halo=SYNAPSE_HALO)
        base = read_box(crop["cochlea"], crop["model_version"], low, high - low, volume, cache)
        window = base if correction is None else apply_patches(base, low, correction.patches)
        window = np.where(np.isin(base, row_ids), window, 0)
        output_counts = ep.assign_synapses(window, detections, low)
    return ep.synapse_scores(reference_counts, output_counts, eligible, owners)


def score_crop(crop, correction, cache):
    """The frozen endpoints of a crop for the base row (correction None) or the corrected row."""
    cochlea = crop["cochlea"]
    table, row_ids, path = production_row(cochlea)
    tree = cKDTree(path)
    volume = volume_shape(cochlea, crop["model_version"])
    gt = annotation_cells(crop)
    start = crop_start(crop, gt.shape)
    region = read_box(cochlea, crop["model_version"], start, gt.shape, volume, cache)
    objects = region if correction is None else apply_patches(region, start, correction.patches)
    row_labels = np.where(np.isin(region, row_ids), objects, 0)
    interval = path_interval(path, start, gt.shape, crop["species"])
    reference_points, _ = ep.centroids(gt, start)
    if correction is None:
        anchors = table.loc[table["label_id"].astype("int64").isin(row_ids), COLUMNS].values
    else:
        anchors = corrected_row(table, row_ids, correction)[COLUMNS].values
    counts = ep.count_scores(reference_points, anchors, tree, interval, start, gt.shape)
    instances, cells = ep.instance_scores(row_labels, gt, objects)
    synapses = synapse_scores(crop, gt, row_labels, start, table, row_ids, correction, volume, cache)
    return {**crop_info(crop), "cochlea": cochlea, **counts, **instances, **synapses}, cells


def screen_instances(crop, screen, windows, cache):
    """The base row instances of a crop interval: wrong (best IoU <= 0.5 with every annotated cell), flagged by
    the screen, and owned by a screened window."""
    table, row_ids, path = production_row(crop["cochlea"])
    volume = volume_shape(crop["cochlea"], crop["model_version"])
    gt = annotation_cells(crop)
    start = crop_start(crop, gt.shape)
    region = read_box(crop["cochlea"], crop["model_version"], start, gt.shape, volume, cache)
    row_labels = np.where(np.isin(region, row_ids), region, 0)
    interval = path_interval(path, start, gt.shape, crop["species"])
    ids, sizes = np.unique(row_labels[row_labels > 0], return_counts=True)
    ids = ids[sizes >= MIN_IHC_SIZE].astype("int64")
    anchors = table.set_index(table["label_id"].astype("int64")).loc[ids, COLUMNS].values
    inside, _ = ep.in_interval(anchors, cKDTree(path), interval)
    overlaps = ep.overlap_table(row_labels, gt)
    best = overlaps.groupby("label")["iou"].max()
    owned = set(np.concatenate([w.owned for w in windows])) if windows else set()
    flagged = set(screen.loc[screen["flagged"], "label_id"])
    classes = screen.set_index("label_id")["class"]
    return [{**crop_info(crop), "label_id": int(i), "wrong": float(best.get(i, 0.0)) <= 0.5,
             "flagged": int(i) in flagged, "screened": int(i) in owned, "class": classes.get(int(i))}
            for i in ids[inside]]


def save_correction(output, name, run):
    folder = os.path.join(output, "corrections")
    os.makedirs(folder, exist_ok=True)
    correction = run["correction"]
    if correction is None:
        return
    patches = correction.patches
    np.savez_compressed(os.path.join(folder, f"{name}_patches.npz"),
                        **{column: patches[column].values for column in patches.columns})
    for key in ("changes", "labels", "reports", "tips"):
        getattr(correction, key).to_csv(os.path.join(folder, f"{name}_{key}.tsv"), sep="\t", index=False)
    windows = pd.DataFrame([{
        "window": w.index, "core_low": w.core[0], "core_high": w.core[1], "owned": len(w.owned),
        "context": len(w.context), "flagged": len(w.flagged), "ran": w.index in {r.window for r in run["results"]},
        **{f"start_{a}": v for a, v in zip("zyx", w.start)}, **{f"stop_{a}": v for a, v in zip("zyx", w.stop)},
    } for w in run["windows"]])
    timing = pd.DataFrame([{"window": r.window, **r.timing, "reference_n_pixels": r.reference["n_pixels"],
                            "reference_length_axis": r.reference["length_axis"],
                            "reference_length_path": r.reference["length_path"],
                            "reference_support": r.reference.get("support")} for r in run["results"]])
    if len(timing):
        windows = windows.merge(timing, on="window", how="left")
    windows.to_csv(os.path.join(folder, f"{name}_windows.tsv"), sep="\t", index=False)
    if len(run["references"]):
        run["references"].to_csv(os.path.join(folder, f"{name}_references.tsv"), sep="\t", index=False)


ENDPOINTS = ("local_count", "abs_bias", "f1", "abs_synapse_error")


def evaluate_set(output, set_name, variants, cache, folds=None, prefix="step2"):
    """Run the variants on the cochleae of a set (windows that meet its crops) and score its crops.

    The corrections of a prefix other than step2 are saved as <prefix>_<set>_<cochlea>_<variant>.
    Returns the per-crop scores, the cells and the screen instances of the IHC_v11-origin crops.
    """
    crops = gt_crops(sets=(set_name,))
    scores, cells, instances, efficiency = [], [], [], []
    for cochlea in sorted({c["cochlea"] for c in crops}):
        cochlea_crops = [c for c in crops if c["cochlea"] == cochlea]
        fold = fold_of(cochlea, (set_name,)) if folds is None else folds
        for variant in variants:
            run = run_variant(output, cochlea, variant, fold, cochlea_crops, window_cache(output))
            name = f"{set_name}_{cochlea}_{variant}"
            save_correction(output, name if prefix == "step2" else f"{prefix}_{name}", run)
            efficiency.append({"set": set_name, "cochlea": cochlea, "variant": variant, "fold": fold,
                               "windows": len(run["windows"]), "windows_run": len(run["run"]),
                               "seconds": run["seconds"]})
            for crop in cochlea_crops:
                row, crop_cells = score_crop(crop, run["correction"], cache)
                scores.append({**row, "variant": variant, "fold": fold})
                cells.append(crop_cells.assign(crop=crop["name"], variant=variant))
                if variant.startswith("C2") and crop["origin"].startswith("v11"):
                    instances += [{**item, "variant": variant}
                                  for item in screen_instances(crop, run["screen"], run["windows"], cache)]
            print(pd.DataFrame([r for r in scores if r["cochlea"] == cochlea and r["variant"] == variant])[
                ["crop", "n_ref", "n_out_interval", "f1", "merges", "splits"]].to_string(index=False))
    return pd.DataFrame(scores), pd.concat(cells), pd.DataFrame(instances), pd.DataFrame(efficiency)


def window_cache(output):
    folder = os.path.join(output, "cache_windows")
    os.makedirs(folder, exist_ok=True)
    return folder


# Martin, 2026-12-08: the frozen rule picks C2b on D (rule 2 passes by 0.00006 under the margin). C2b saves no run
# time against C1 once the screen is counted, and the rule picked C1 before the last stitch fix (README section 16).
# The adopted variant is C1.
ADOPTED = "C1"


def _c2b_settings():
    # C2b: the screened cores padded to the block length, so that each window has the context of a full block.
    return {**WINDOW_SETTINGS, "pad": WINDOW_SETTINGS["block"] / 2}


def adoption(variant, comparator):
    """Rule 1 against the comparator: the F1 CI excludes 0 upwards and no stratum exceeds the margin."""
    delta = ep.paired_delta(variant, comparator, "f1")
    strata = ep.stratum_deltas(variant, comparator, endpoints=ENDPOINTS)
    overall = strata[strata["stratum"] == "all"].iloc[0]
    return {"f1_delta": delta["delta"], "f1_low": delta["delta_low"], "f1_high": delta["delta_high"],
            "animals": delta["animals"], "positive": delta["positive"], "negative": delta["negative"],
            "sign_test_p": delta["sign_test_p"], "strata_exceeding": int(strata["exceeds"].sum()),
            "bias_delta": overall["bias_delta"], "synapse_error_delta": overall.get("synapse_error_delta", np.nan),
            "passes": bool(delta["delta_low"] > 0 and not strata["exceeds"].any())}, strata


def compare(scores, pairs):
    """`adoption` for each (variant, comparator) pair with both variants in the scores.

    Against C1, only the margin counts ("no accuracy loss").
    """
    by_variant = {variant: group for variant, group in scores.groupby("variant")}
    rows, strata_tables = [], []
    for variant, comparator in pairs:
        if variant not in by_variant or comparator not in by_variant:
            continue
        result, strata = adoption(by_variant[variant], by_variant[comparator])
        if comparator == "C1":
            result["passes"] = result["strata_exceeding"] == 0
        rows.append({"variant": variant, "comparator": comparator, **result})
        strata_tables.append(strata.assign(variant=variant, comparator=comparator))
    return pd.DataFrame(rows), pd.concat(strata_tables, ignore_index=True)


def decide(scores):
    """The frozen decision of step 2 (to-do, 2026-12-08) on D."""
    decision, strata = compare(scores, (("C1", "C0"), ("C2", "C0"), ("C2", "C1"), ("C2b", "C0"), ("C2b", "C1")))
    passes = {(r.variant, r.comparator): r.passes for r in decision.itertuples()}
    choice = "none"
    for screened in ("C2", "C2b"):
        if passes.get((screened, "C0")) and passes.get((screened, "C1")):
            choice = screened
            break
    else:
        if passes.get(("C1", "C0")):
            choice = "C1"
    return decision, strata, choice


def develop_decision(output, scores):
    """The summary and the frozen decision of the D crop scores; writes their tables."""
    summary = ep.summarize(scores)
    decision, strata, choice = decide(scores)
    write(output, {"step2_summary.tsv": summary, "step2_decision.tsv": decision, "step2_strata.tsv": strata},
          results=("step2_summary.tsv", "step2_decision.tsv", "step2_strata.tsv"))
    return summary, decision, strata, choice


def validation_decision(output, scores, choice):
    """The summary and the V decision of the adopted variant against C0; writes their tables."""
    summary = ep.summarize(scores)
    result, strata = adoption(scores[scores["variant"] == choice], scores[scores["variant"] == "C0"])
    result["passes"] = bool(result["f1_delta"] > 0 and result["strata_exceeding"] == 0)
    write(output, {"step2_validation_summary.tsv": summary,
                   "step2_validation_decision.tsv": pd.DataFrame([{"variant": choice, **result}]),
                   "step2_validation_strata.tsv": strata},
          results=("step2_validation_summary.tsv", "step2_validation_decision.tsv", "step2_validation_strata.tsv"))
    return summary, result, strata


def summaries(output):
    """The summary and decision tables of develop and validate again, from their saved crop scores.

    For new report columns. The decisions must not change.
    """
    _, _, _, choice = develop_decision(output, pd.read_csv(os.path.join(output, "step2_crops.tsv"), sep="\t"))
    recorded = load_choice()
    if choice != recorded["rule_choice"]:
        raise RuntimeError(f"The rule choice changed: {recorded['rule_choice']} -> {choice}.")
    path = os.path.join(output, "step2_validation_crops.tsv")
    if os.path.exists(path):
        _, result, _ = validation_decision(output, pd.read_csv(path, sep="\t"), recorded["choice"])
        print(result)


def screen_recall(instances):
    """The screen recall: the fraction of the wrong row instances that are flagged, and that a window owns."""
    rows = []
    for (variant, set_name), group in instances.groupby(["variant", "set"]):
        wrong = group[group["wrong"]]
        rows.append({"variant": variant, "set": set_name, "crops": group["crop"].nunique(), "instances": len(group),
                     "wrong": len(wrong), "flagged": int(group["flagged"].sum()),
                     "flag_recall": wrong["flagged"].mean(),
                     "flag_precision": group.loc[group["flagged"], "wrong"].mean(),
                     "window_recall": wrong["screened"].mean(), "screened_fraction": group["screened"].mean()})
    return pd.DataFrame(rows)


def write(output, tables, results=()):
    for name, table in tables.items():
        if len(table.columns) == 0:
            continue
        table.to_csv(os.path.join(output, name), sep="\t", index=False)
        if name in results:
            table.to_csv(os.path.join(RESULTS, name), sep="\t", index=False)


def develop(output, variants, cache):
    """The variants on D and the frozen decision. C2b runs only if C2 fails rule 1 or rule 2."""
    scores, cells, instances, efficiency = evaluate_set(output, "D", variants, cache)
    _, _, choice = decide(scores)
    if "C2" in variants and "C2b" not in variants and choice != "C2":
        print(f"C2 fails (choice without C2b: {choice}); run C2b.")
        more = evaluate_set(output, "D", ["C2b"], cache)
        scores, cells, instances, efficiency = [pd.concat([a, b], ignore_index=True) for a, b in
                                                zip((scores, cells, instances, efficiency), more)]
    baseline = pd.read_csv(BASELINE, sep="\t")
    baseline = baseline[(baseline["variant"] == "row") & (baseline["set"] == "D")].set_index("crop")
    c0 = scores[scores["variant"] == "C0"].set_index("crop")
    columns = ["n_ref", "n_out_interval", "tp", "fp", "fn", "merges", "splits", "syn_out_mean"]
    mismatch = [crop for crop in c0.index if not np.allclose(
        c0.loc[crop, columns].astype(float).values, baseline.loc[crop, columns].astype(float).values, equal_nan=True)]
    print(f"C0 against the step 0 baseline: {len(c0) - len(mismatch)} of {len(c0)} crops equal; {mismatch}")
    recall = screen_recall(instances) if len(instances) else pd.DataFrame()
    write(output, {"step2_crops.tsv": scores, "step2_cells.tsv": cells, "step2_instances.tsv": instances,
                   "step2_screen_recall.tsv": recall, "step2_develop_runs.tsv": efficiency},
          results=("step2_screen_recall.tsv",))
    summary, decision, strata, choice = develop_decision(output, scores)
    with open(CHOICE_FILE, "w") as f:
        json.dump({"rule_choice": choice, "choice": ADOPTED, "c0_regression_mismatch": mismatch,
                   "window_settings": WINDOW_SETTINGS}, f, indent=2)
    columns = ["set", "variant", "stratum", "value", "crops", "animals", "bias", "local_count", "f1", "f1_low",
               "f1_high", "merges", "splits", "synapse_error"]
    print(summary[summary["stratum"] == "all"][columns].round(3).to_string(index=False))
    print(decision.round(3).to_string(index=False))
    print(strata[strata["exceeds"]].round(3).to_string(index=False))
    if len(recall):
        print(recall.round(3).to_string(index=False))
    print(f"Choice of the rule: {choice}; adopted: {ADOPTED}")


REGRESSION_COLUMNS = ["n_ref", "n_out_interval", "tp", "fp", "fn", "merges", "splits", "syn_out_mean"]


def regression(scores, saved, variant):
    """The crops whose scores of a variant differ from the saved scores of the same variant."""
    new = scores[scores["variant"] == variant].set_index("crop")
    old = saved[saved["variant"] == variant].set_index("crop")
    return [crop for crop in new.index if not np.allclose(new.loc[crop, REGRESSION_COLUMNS].astype(float).values,
                                                          old.loc[crop, REGRESSION_COLUMNS].astype(float).values,
                                                          equal_nan=True)]


def cell_changes(cells, variant, comparator):
    """The complete cells matched by one of two variants only, per crop."""
    pair = cells[cells["variant"].isin([variant, comparator])].pivot_table(
        index=["crop", "cell"], columns="variant", values="matched", aggfunc="first").dropna().astype(bool)
    pair["fixed"] = pair[variant] & ~pair[comparator]
    pair["broken"] = ~pair[variant] & pair[comparator]
    return pair.groupby("crop")[["fixed", "broken"]].sum().reset_index().query("fixed > 0 or broken > 0")


def reference_develop(output, cache):
    """C1r on D against C0 (rule 1) and against C1 (only the margin); tables with the prefix step2r.

    C1 runs again with the current code: its scores must equal those of develop (the stitch fix of the review
    changes no D crop). The C0 scores come from develop.
    """
    prefix = REFERENCE_PREFIX
    scores, cells, _, runs = evaluate_set(output, "D", ["C1", REFERENCE_VARIANT], cache, prefix=prefix)
    saved = pd.read_csv(os.path.join(output, "step2_crops.tsv"), sep="\t")
    mismatch = regression(scores, saved, "C1")
    print(f"C1 against develop: {len(saved[saved['variant'] == 'C1']) - len(mismatch)} crops equal; {mismatch}")
    saved_cells = pd.read_csv(os.path.join(output, "step2_cells.tsv"), sep="\t")
    scores = pd.concat([saved[saved["variant"] == "C0"], scores], ignore_index=True)
    cells = pd.concat([saved_cells[saved_cells["variant"] == "C0"], cells], ignore_index=True)
    summary = ep.summarize(scores)
    decision, strata = compare(scores, ((REFERENCE_VARIANT, "C0"), (REFERENCE_VARIANT, "C1")))
    changes = pd.concat([cell_changes(cells, REFERENCE_VARIANT, comparator).assign(comparator=comparator)
                         for comparator in ("C0", "C1")], ignore_index=True)
    reported = {"summary": summary, "decision": decision, "strata": strata, "cell_changes": changes}
    tables = {"crops": scores, "cells": cells, "develop_runs": runs, **reported}
    write(output, {f"{prefix}_{name}.tsv": table for name, table in tables.items()},
          results=[f"{prefix}_{name}.tsv" for name in reported])
    columns = ["set", "variant", "stratum", "value", "crops", "animals", "bias", "bias_pooled", "local_count", "f1",
               "merges", "splits", "synapse_error"]
    print(summary[summary["stratum"] == "all"][columns].round(3).to_string(index=False))
    print(decision.round(3).to_string(index=False))
    print(strata[strata["exceeds"]].round(3).to_string(index=False))
    print(changes.to_string(index=False))


# The cases of Martin's comments on the MWfLS crops (comments.md and comments_tips.md in MWFLS_CROPS), copied
# from scripts/training/2026-10_ihc_mwfls_crops.py at tag ihc-segmentation-mwfls-record.
# The ids are IHC_v11 ids of the crop, or ids of the proposal of 2026-10-30 (PROPOSAL_FRAME). The IHC_v9 cases are
# dropped: IHC_v9 is not the input of step 2. Kinds: 'tips' (a tip within 3 um of each napari point), 'tip_cells'
# (each point in a different output cell), 'cells' / 'balanced' (the instances hold this number of cells, 80% of
# their voxels stay; 'balanced': each cell 0.6-1.4 of the reference), 'kept' / 'removed' (95% of the voxels keep
# the label of the IHC_v11b instance under them, or are removed), 'axis'.
COMMENT_CASES = [
    ("M-AMD-000126-R_crop_0448-1443-0611", "IHC_v11", "tips",
     [[220, 313, 120], [238, 321, 115], [258, 312, 121], [280, 306, 123], [306, 298, 130]], None),
    ("M-AMD-000126-R_crop_1086-0853-0293", "IHC_v11", "cells", [1132, 1134, 1135, 1136, 1137, 1138], 3),
    ("M-AMD-000126-R_crop_1086-0853-0293", "IHC_v11", "removed", [516, 520, 752, 944, 946, 1275, 1279], None),
    ("M-AMD-000127-L_crop_0826-1150-1139", "IHC_v11", "cells", [1385, 1541], 1),
    ("M-AMD-000127-L_crop_1136-1138-1082", "IHC_v11", "kept", [1361, 1362, 1371, 1374, 1375], None),
    # Good cells with a protrusion: the trim may remove the protrusion, but the cell stays one cell.
    ("M-AMD-000127-L_crop_1136-1138-1082", "IHC_v11", "cells", [1369], 1),
    ("M-AMD-000127-L_crop_1136-1138-1082", "IHC_v11", "cells", [1370], 1),
    ("M-AMD-000127-L_crop_1136-1138-1082", "IHC_v11", "cells", [1376], 1),
    ("M-AMD-000127-L_crop_1136-1138-1082", "IHC_v11", "removed", [1136, 1357, 1394], None),
    ("M-AMD-000126-L_crop_1216-0631-0806", "IHC_v11", "removed", [1276, 1280], None),
    ("M-AMD-000126-L_crop_0541-0868-0259", "IHC_v11", "removed", [377], None),
]
# The cases of comments_tips.md in MWFLS_CROPS, with the ids of the proposals of 2026-10-30 in
# PROPOSAL_FRAME. Other kinds:
# - balanced: a cells case where each output label has 0.6-1.4 of the reference size;
# - axis: the output cells of the first ids are within `expected` degree of the axis of the second ids;
# - tip_cells: each of these napari coordinates (z, y, x) lies in a different output cell.
# A tuple of cell counts allows each of them.
PROPOSAL_FRAME = "proposals_2026-10-30"
TIP_COMMENT_CASES = [
    ("M-AMD-000126-R_crop_0448-1443-0611", "IHC_v11", "tips",
     [[492, 220, 133], [469, 234, 131], [452, 240, 131], [428, 248, 128]], None),
    # The region of 1930, 1997 and 1998 holds 4 IHCs, one at each of these lower tips.
    ("M-AMD-000126-R_crop_0448-1443-0611", "IHC_v11", "tip_cells",
     [[492, 220, 133], [469, 234, 131], [452, 240, 131], [428, 248, 128]], None),
    ("M-AMD-000126-R_crop_0448-1443-0611", "IHC_v11", "balanced", [1750, 1992, 1993], 3),
    ("M-AMD-000126-R_crop_0448-1443-0611", "IHC_v11", "cells", [1748, 1751], 1),
    ("M-AMD-000126-R_crop_0448-1443-0611", "IHC_v11", "cells", [1630], 2),
    ("M-AMD-000126-R_crop_1086-0853-0293", "IHC_v11", "cells", [958, 1280], 3),
    ("M-AMD-000126-R_crop_1086-0853-0293", "IHC_v11", "cells", [1140], 2),
    ("M-AMD-000126-R_crop_1086-0853-0293", "IHC_v11", "kept", [1132], None),
    ("M-AMD-000126-R_crop_0751-0992-0091", "IHC_v11", "axis",
     ([324, 190, 314], [297, 299, 300, 301, 322, 188, 323, 195]), 20.0),
    ("M-AMD-000126-L_crop_0541-0868-0259", "IHC_v11", "balanced", [385, 393], 2),
    ("M-AMD-000126-L_crop_0541-0868-0259", "IHC_v11", "cells", [395, 396], 3),
    ("M-AMD-000126-L_crop_0541-0868-0259", "IHC_v11", "cells", [407], 2),
    ("M-AMD-000126-L_crop_0541-0868-0259", "IHC_v11", "cells", [410], 2),
    ("M-AMD-000126-L_crop_1084-0437-0642", "IHC_v11", "balanced", [1127, 1128], 2),
    ("M-AMD-000127-L_crop_0826-1150-1139", "IHC_v11", "cells", [1528], (4, 5)),
    ("M-AMD-000127-L_crop_0826-1150-1139", "IHC_v11", "cells", [1377], 4),
    ("M-AMD-000127-L_crop_0826-1150-1139", "IHC_v11", "cells", [1383, 1384], 3),
    ("M-AMD-000127-L_crop_0826-1150-1139", "IHC_v11", "cells", [1406, 1407], 3),
    ("M-AMD-000127-L_crop_0826-1150-1139", "IHC_v11", "cells", [1251, 1405], 1),
]

MWFLS_CROPS = os.path.expanduser("~/Documents/MWfLS/ihc_crops")
# A case is checked only if this fraction of its voxels are IHC_v11b row voxels.
MIN_CASE_COVERAGE = 0.8
ROW_CELLS = os.path.expanduser("~/Documents/lightsheet-cochlea/ihc_shape_tonotopy")


def load_choice():
    with open(CHOICE_FILE) as f:
        return json.load(f)


def compared_variants():
    """The adopted variant and the screened variant of the rule (C2 if the rule picks no screened variant)."""
    choice = load_choice()
    return [choice["choice"], choice["rule_choice"] if choice["rule_choice"] in ("C2", "C2b") else "C2"]


def run_variant(output, cochlea, variant, fold, crops=None, cache=None):
    """`run_cochlea` for the variant names C0, C1, C2, C2b and C1r."""
    if variant == REFERENCE_VARIANT:
        return run_cochlea(output, cochlea, "C1", fold, crops, cache, reference_check=True)
    return run_cochlea(output, cochlea, "C2" if variant == "C2b" else variant, fold, crops, cache,
                       window_settings=_c2b_settings() if variant == "C2b" else None)


# Whole rows.

def chunk_ids(start, stop, chunks):
    low = np.asarray(start) // np.asarray(chunks)
    high = (np.asarray(stop) - 1) // np.asarray(chunks) + 1
    return {(a, b, c) for a in range(low[0], high[0]) for b in range(low[1], high[1]) for c in range(low[2], high[2])}


@lru_cache(maxsize=None)
def stored_chunk_ids(cochlea):
    """The indices (z, y, x) of the stored s0 chunks. Empty chunks are not stored, so a read does not fetch them."""
    store, fs = get_s3_path(f"{cochlea}/images/ome-zarr/{model_version(cochlea)}.ome.zarr")
    root = store.path.rstrip("/") + "/s0/"
    ids = set()
    for key in fs.find(root):
        parts = key[len(root):].split("/")
        if len(parts) == 3 and all(p.isdigit() for p in parts):
            ids.add(tuple(int(p) for p in parts))
    return frozenset(ids)


def chunk_counts(cochlea, boxes):
    """The stored chunks that the window boxes read: summed over the windows (halo reads included), and unique."""
    chunks = Segmentation(cochlea, model_version(cochlea)).chunks
    stored = stored_chunk_ids(cochlea)
    touched = [chunk_ids(start, stop, chunks) & stored for start, stop in boxes]
    return {"chunks_read": sum(len(t) for t in touched), "chunks_unique": len(set().union(*touched)),
            "chunks_stored": len(stored)}


def efficiency(cochlea, variant, run, screen_seconds):
    """Run time, chunks and the processed fraction of the row of a whole-row run."""
    table, row_ids, path = production_row(cochlea)
    s = run["screen"].set_index("label_id")["s"]
    timing = pd.DataFrame([r.timing for r in run["results"]])
    row_length = s.max() - s.min()
    cores = sum(max(0.0, min(w.core[1], s.max()) - max(w.core[0], s.min())) for w in run["run"])
    owned = sum(len(w.owned) for w in run["run"])
    return {"cochlea": cochlea, "variant": variant, "row": len(row_ids), "row_length_um": row_length,
            "windows": len(run["run"]), "owned_fraction": owned / len(row_ids), "core_fraction": cores / row_length,
            "seconds_wall": run["seconds"], "seconds_stitch": run["stitch_seconds"],
            "seconds_read": timing["read"].sum() if len(timing) else 0.0,
            "seconds_correct": timing["correct"].sum() if len(timing) else 0.0,
            "voxels_read": int(timing["voxels"].sum()) if len(timing) else 0,
            **chunk_counts(cochlea, [(w.start, w.stop) for w in run["run"]]), "screen_seconds": screen_seconds}


def window_consistency(cochlea, variant, run):
    """Labels in the halo of a window against their owner window: the same action and number of outputs?"""
    reports = run["correction"].reports
    owner = reports[reports["owned"]].set_index("label_id")
    other = reports[~reports["owned"] & reports["label_id"].isin(owner.index)]
    rows = []
    for item in other.itertuples():
        own = owner.loc[item.label_id]
        rows.append({"cochlea": cochlea, "variant": variant, "label_id": item.label_id, "window": item.window,
                     "owner_window": own["window"], "action": item.action, "owner_action": own["action"],
                     "n_outputs": len(str(item.output_ids).split(",")) if item.output_ids else 0,
                     "owner_outputs": len(str(own["output_ids"]).split(",")) if own["output_ids"] else 0})
    table = pd.DataFrame(rows)
    if len(table):
        table["same"] = (table["action"] == table["owner_action"]) & (table["n_outputs"] == table["owner_outputs"])
    return table


class CorrectedSegmentation:
    """The base segmentation with the patches applied, for measures of the corrected labels."""

    def __init__(self, segmentation, patches):
        self.segmentation = segmentation
        order = np.argsort(patches["z"].values, kind="stable")
        self.patches = patches.iloc[order].reset_index(drop=True)
        self.z = self.patches["z"].values

    @property
    def shape(self):
        return self.segmentation.shape

    def __getitem__(self, key):
        start = [k.start for k in key]
        data = np.asarray(self.segmentation[key])
        low, high = np.searchsorted(self.z, [key[0].start, key[0].stop])
        return apply_patches(data, start, self.patches.iloc[low:high])


def corrected_table(table, row_ids, correction):
    """The corrected row with the bounding boxes of the base labels that hold each changed or new label."""
    row = corrected_row(table, row_ids, correction)
    boxes = table.set_index(table["label_id"].astype("int64"))
    base_ids = correction.labels.set_index("label_id")["base_ids"]
    for side, columns, reduce in (("min", ["bb_min_x", "bb_min_y", "bb_min_z"], np.min),
                                  ("max", ["bb_max_x", "bb_max_y", "bb_max_z"], np.max)):
        values = []
        for label_id in row["label_id"].astype("int64"):
            ids = [int(i) for i in base_ids[label_id].split(",")] if label_id in base_ids.index else [label_id]
            values.append(reduce(boxes.loc[ids, columns].values, axis=0))
        row[columns] = np.array(values)
    return row


def corrected_quality(output, cochlea, fold, correction):
    """`ihc_row_quality` of the corrected row; the ellipsoids of the changed labels come from the corrected boxes."""
    table, row_ids, path = production_row(cochlea)
    row = corrected_table(table, row_ids, correction)
    changed = row["label_id"].isin(correction.labels["label_id"])
    segmentation = CorrectedSegmentation(Segmentation(cochlea, model_version(cochlea)), correction.patches)
    base_ellipsoids = ellipsoid_table(output, cochlea)
    new = compute_object_measures_impl(segmentation, segmentation, voxel_size=(VOXEL_SIZE,) * 3,
                                       table=row[changed].reset_index(drop=True), feature_set="ellipsoid") \
        if changed.any() else base_ellipsoids.iloc[:0]
    ellipsoids = pd.concat([base_ellipsoids[base_ellipsoids["label_id"].isin(row.loc[~changed, "label_id"])], new],
                           ignore_index=True)
    settings = load_settings(output)[fold]
    objects, _ = ihc_row_quality(row, sorted(row["component_labels"].unique()), ellipsoids,
                                 max_path_distance=MAX_PATH_DEVIATION, path=path,
                                 path_components=production_path_components(cochlea), **settings["screen"])
    return objects[objects["class"] != "extra"], ellipsoids


def quality_counts(cochlea, variant, objects):
    counts = objects["class"].value_counts()
    return {"cochlea": cochlea, "variant": variant, "row": len(objects),
            **{name: int(counts.get(name, 0)) for name in ["normal"] + SCREEN_CLASSES},
            "flagged": int(objects["class"].isin(SCREEN_CLASSES).sum()), "gap_cells": int(objects["missed"].sum()),
            "count": len(objects) + int(objects["missed"].sum()),
            "small_labels": int((objects["n_pixels"] < MIN_IHC_SIZE).sum())}


def reference_counts(run):
    """The windows of a C1r run whose reference was replaced or is unreliable, and the row instances they own."""
    references = run["references"]
    if len(references) == 0:
        return {}
    owned = pd.Series({w.index: len(w.owned) for w in run["windows"]})
    replaced = references.set_index("window")["replaced"]
    unreliable = references.set_index("window")["unreliable"]
    return {"windows_replaced": int(replaced.sum()), "owned_replaced": int(owned[replaced[replaced].index].sum()),
            "windows_unreliable": int(unreliable.sum()),
            "owned_unreliable": int(owned[unreliable[unreliable].index].sum())}


def row_cells(output, cochlea, screen, run):
    """The shape file row_cells_<cochlea>_<version>.tsv of the base row (to-do, 'Prepared for a later analysis').

    One row per row instance: ellipsoid, class of `ihc_row_quality` (screen ranges of the fold), path position,
    length fraction and frequency, and from the full-row correction its class, action and tips. 'typical': the
    class 'normal' of `correct_ihc_row` and one top and one bottom tip.
    """
    version = model_version(cochlea)
    cells = screen.merge(ellipsoid_table(output, cochlea), on="label_id", how="left")
    points, values = tonotopic_path(cochlea)
    index = cKDTree(points).query(cells[COLUMNS].values)[1]
    cells["path_position"], cells["length_fraction"], cells["frequency"] = values[index].T
    cells["row_length"] = values[-1, 0]
    changes = run["correction"].changes.set_index("label_id")
    for column in ("class", "action", "n_rel", "tips", "output_ids"):
        cells[f"correction_{column}"] = changes[column].reindex(cells["label_id"]).values
    tips = run["correction"].tips
    for side in ("top", "bottom"):
        count = tips[tips["side"] == side].groupby("label_id").size() if len(tips) else pd.Series(dtype=int)
        cells[f"{side}_tips"] = count.reindex(cells["label_id"]).fillna(0).astype(int).values
    cells["typical"] = (cells["correction_class"] == "normal") & (cells["top_tips"] == 1) & (cells["bottom_tips"] == 1)
    cells.insert(0, "cochlea", cochlea)
    cells.insert(1, "version", version)
    os.makedirs(ROW_CELLS, exist_ok=True)
    cells.to_csv(os.path.join(ROW_CELLS, f"row_cells_{cochlea}_{version}.tsv"), sep="\t", index=False)
    return cells


SUBSET_COLUMNS = ["n_out_interval", "tp", "fp", "fn", "merges", "splits", "syn_out_mean"]


def subset_check(output, cochlea, variant, correction, cache, prefix="step2"):
    """The D crop scores of a whole-row run against those of the subset run of develop (<prefix>_crops.tsv)."""
    develop_scores = pd.read_csv(os.path.join(output, f"{prefix}_crops.tsv"), sep="\t")
    develop_scores = develop_scores[(develop_scores["cochlea"] == cochlea)
                                    & (develop_scores["variant"] == variant)].set_index("crop")
    rows = []
    for crop in gt_crops(sets=("D",)):
        if crop["cochlea"] != cochlea or crop["name"] not in develop_scores.index:
            continue
        scores, _ = score_crop(crop, correction, cache)
        whole_values = np.array([scores.get(c, np.nan) for c in SUBSET_COLUMNS], dtype=float)
        subset_values = develop_scores.loc[crop["name"], SUBSET_COLUMNS].values.astype(float)
        rows.append({"cochlea": cochlea, "variant": variant, "crop": crop["name"],
                     "equal": bool(np.allclose(whole_values, subset_values, equal_nan=True)),
                     **{f"whole_{c}": v for c, v in zip(SUBSET_COLUMNS, whole_values)},
                     **{f"subset_{c}": v for c, v in zip(SUBSET_COLUMNS, subset_values)}})
    return rows


WHOLE_TABLES = ["efficiency", "consistency", "row_quality", "subset_check", "references"]


def whole_folder(output, prefix):
    return os.path.join(output, "whole" if prefix == "step2" else f"whole_{prefix}")


def whole_name(cochlea, variant, prefix="step2"):
    """The name of the saved whole-row correction. Other prefixes do not overwrite those of step 2."""
    name = f"whole_{cochlea}_{variant}"
    return name if prefix == "step2" else f"{prefix}_{name}"


def whole_cochlea(output, cochlea, variants, cache, screen_seconds, prefix="step2"):
    """The whole-row runs of one cochlea; writes its tables to <whole folder>/<cochlea>_<prefix>_<table>.tsv.

    The runs of a prefix other than step2 read the window boxes through the window cache (C1r reads each box
    twice) and do not write the shape files.
    """
    fold = fold_of(cochlea, ("D",))
    base_objects = cochlea_screen(output, cochlea, fold)
    rows, consistency, quality, subset = [], [], [quality_counts(cochlea, "C0", base_objects)], []
    references = []
    for variant in variants:
        run = run_variant(output, cochlea, variant, fold, cache=None if prefix == "step2" else window_cache(output))
        save_correction(output, whole_name(cochlea, variant, prefix), run)
        rows.append(efficiency(cochlea, variant, run, screen_seconds))
        if len(run["references"]):
            rows[-1]["seconds_reference_sum"] = run["reference_seconds"]
            references.append(run["references"].assign(cochlea=cochlea, variant=variant))
        if cochlea in cochleae(("D",)):
            subset += subset_check(output, cochlea, variant, run["correction"], cache, prefix)
        consistency.append(window_consistency(cochlea, variant, run))
        start = time.time()
        objects, _ = corrected_quality(output, cochlea, fold, run["correction"])
        rows[-1]["seconds_quality"] = time.time() - start
        quality.append({**quality_counts(cochlea, variant, objects), **reference_counts(run)})
        if variant == "C1" and prefix == "step2":
            row_cells(output, cochlea, base_objects, run)
        print(rows[-1])
        print(quality[-1])
    folder = whole_folder(output, prefix)
    os.makedirs(folder, exist_ok=True)
    tables = [pd.DataFrame(rows), pd.concat(consistency, ignore_index=True), pd.DataFrame(quality),
              pd.DataFrame(subset), pd.concat(references, ignore_index=True) if references else pd.DataFrame()]
    for name, table in zip(WHOLE_TABLES, tables):
        if len(table):
            table.to_csv(os.path.join(folder, f"{cochlea}_{prefix}_{name}.tsv"), sep="\t", index=False)


def extend_cochleae():
    """cochleae.tsv of `shape_files.py`, extended to the cochleae of the shape files row_cells_*.tsv."""
    path = os.path.join(ROW_CELLS, "cochleae.tsv")
    cells = pd.read_csv(os.path.join(ROW_CELLS, "reference_cells.tsv"), sep="\t", usecols=["cochlea", "set"])
    names = sorted(set(pd.read_csv(path, sep="\t")["cochlea"]) | set(cochleae() + MWFLS))
    table = cochlea_table({cochlea: tonotopic_path(cochlea) for cochlea in names}, cells)
    table["row_cells"] = [os.path.exists(os.path.join(ROW_CELLS, f"row_cells_{c}_{model_version(c)}.tsv"))
                          for c in table["cochlea"]]
    table.to_csv(path, sep="\t", index=False)
    return table


def whole(output, cache, cochlea_list=None, variants=None, prefix="step2"):
    """The variants on the whole rows of the D/V cochleae (fold settings) and of MWfLS (all D).

    By default, the adopted and the screened variant (prefix step2). For the D cochleae, the crop scores of the
    whole-row run are compared with those of the subset run of develop. Each cochlea writes its own tables; the
    summary tables <prefix>_<table>.tsv combine all cochleae that are done.
    """
    variants = variants or compared_variants()
    screen_times = pd.read_csv(os.path.join(output, "screen_all_D.tsv"), sep="\t").set_index("cochlea")
    for cochlea in cochlea_list or (cochleae() + MWFLS):
        whole_cochlea(output, cochlea, variants, cache, screen_times.loc[cochlea, "screen_seconds"], prefix)
    folder = whole_folder(output, prefix)
    tables = {}
    for name in WHOLE_TABLES:
        paths = [os.path.join(folder, f"{c}_{prefix}_{name}.tsv") for c in cochleae() + MWFLS]
        parts = [pd.read_csv(path, sep="\t") for path in paths if os.path.exists(path)]
        tables[f"{prefix}_{name}.tsv"] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    consistency = tables[f"{prefix}_consistency.tsv"]
    tables[f"{prefix}_consistency_summary.tsv"] = consistency.groupby(["cochlea", "variant"])["same"].agg(
        ["size", "mean"]).reset_index() if "same" in consistency else pd.DataFrame()
    results = [f"{prefix}_{name}.tsv" for name in ("efficiency", "consistency_summary", "row_quality", "subset_check",
                                                   "references")]
    write(output, tables, results=results)
    subset = tables[f"{prefix}_subset_check.tsv"]
    if len(subset):
        print(f"Subset runs against whole-row runs: {int(subset['equal'].sum())} of {len(subset)} D crops equal")
    for name in results[:3]:
        print(tables[name].round(3).to_string(index=False))
    if prefix == "step2":
        print(extend_cochleae().round(2).to_string(index=False))


def reference_whole(output, cache, cochlea_list=None):
    """C1r and C1 (current code) on the whole rows; tables with the prefix step2r.

    C1r runs first: its reference pass fills the window cache, and the other runs read the cached boxes. The
    C1 row counts must equal those of whole (step2_row_quality.tsv).
    """
    prefix = REFERENCE_PREFIX
    whole(output, cache, cochlea_list, [REFERENCE_VARIANT, "C1"], prefix)
    new = pd.read_csv(os.path.join(output, f"{prefix}_row_quality.tsv"), sep="\t")
    old = pd.read_csv(os.path.join(output, "step2_row_quality.tsv"), sep="\t")
    columns = ["row", "normal", *SCREEN_CLASSES, "flagged", "gap_cells", "count"]
    pair = new[new["variant"] == "C1"].merge(old[old["variant"] == "C1"], on="cochlea", suffixes=("", "_step2"))
    differ = pair[(pair[columns].values != pair[[f"{c}_step2" for c in columns]].values).any(axis=1)]
    print(f"C1 against whole: {len(pair) - len(differ)} of {len(pair)} rows equal; {differ['cochlea'].tolist()}")


# Cases.

def load_correction(output, name):
    """A saved correction (`save_correction`): patches, changes, labels, reports, tips."""
    folder = os.path.join(output, "corrections")
    with np.load(os.path.join(folder, f"{name}_patches.npz")) as data:
        patches = pd.DataFrame({key: data[key] for key in data.files})
    tables = {key: pd.read_csv(os.path.join(folder, f"{name}_{key}.tsv"), sep="\t", keep_default_na=False,
                               na_values=[""]) for key in ("changes", "labels", "reports", "tips")}
    tables["changes"]["output_ids"] = tables["changes"]["output_ids"].fillna("").astype(str)
    windows = pd.read_csv(os.path.join(folder, f"{name}_windows.tsv"), sep="\t")
    return CochleaCorrection(tables["changes"], patches, tables["labels"], tables["reports"], tables["tips"]), windows


def instance_cases(output, variants, prefix="step2"):
    """The unannotated row instances (step 0) and the set C row instances: class and action of the correction."""
    unannotated = pd.read_csv(os.path.join(RESULTS, "unannotated_row_instances.tsv"), sep="\t")
    split = pd.read_csv(SPLIT_FILE, sep="\t").set_index("crop")
    items = [{"case": "unannotated", "crop": r.crop, "cochlea": split.loc[r.crop, "cochlea"], "label_id": r.label_id,
              "status": "not_ihc"} for r in unannotated.itertuples() if r.set in ("D", "V")]
    set_c = pd.read_csv(os.path.join(RESULTS, "set_c.tsv"), sep="\t")
    set_c = set_c[set_c["kind"] == "row_instance"].drop_duplicates("v11b_id")
    items += [{"case": "set_c", "crop": r.crop, "cochlea": "M_AMD_000126_R", "label_id": int(r.v11b_id),
               "status": r.status} for r in set_c.itertuples()]
    rows = []
    for item in items:
        fold = fold_of(item["cochlea"], ("D",))
        screen = cochlea_screen(output, item["cochlea"], fold).set_index("label_id")
        row = {**item, "screen_class": screen.loc[item["label_id"], "class"],
               "flagged": bool(screen.loc[item["label_id"], "flagged"]),
               "n_rel_table": screen.loc[item["label_id"], "n_rel"]}
        for variant in variants:
            correction, _ = load_correction(output, whole_name(item["cochlea"], variant, prefix))
            changes = correction.changes.set_index("label_id")
            owned = item["label_id"] in changes.index
            for column in ("class", "action", "n_rel", "tips", "output_ids", "distance"):
                row[f"{variant}_{column}"] = changes.loc[item["label_id"], column] if owned else None
        rows.append(row)
    return pd.DataFrame(rows)


def comment_cases(output, variants, prefix="step2"):
    """Martin's MWfLS comment cases on the corrected IHC_v11b rows."""
    rows = []
    for name in sorted({case[0] for case in COMMENT_CASES + TIP_COMMENT_CASES}):
        cochlea = name.split("_crop")[0].replace("-", "_")
        folder = os.path.join(MWFLS_CROPS, cochlea)
        image = tifffile.imread(os.path.join(folder, f"{name}_Vglut3.tif"))
        start, _, _ = located(f"{name}_Vglut3", image)
        v11 = tifffile.imread(os.path.join(folder, f"{name}_IHC-v11.tif")).astype("int64")
        proposal_path = os.path.join(MWFLS_CROPS, PROPOSAL_FRAME, cochlea, f"{name}_IHC-v11-proposal.tif")
        proposal = tifffile.imread(proposal_path).astype("int64") if os.path.exists(proposal_path) else None
        base = read_padded(open_source(cochlea, "IHC_v11b"), start, v11.shape).astype("int64")
        _, row_ids, _ = production_row(cochlea)
        in_row = np.isin(base, row_ids)
        for variant in variants:
            correction, windows = load_correction(output, whole_name(cochlea, variant, prefix))
            labels = np.where(in_row, apply_patches(base, start, correction.patches), 0)
            tips = correction.tips
            tips = tips[["z", "y", "x"]].values - start if len(tips) else np.zeros((0, 3))
            reference = windows["reference_n_pixels"].median()
            cases = [(case, v11) for case in COMMENT_CASES if case[0] == name]
            cases += [(case, proposal) for case in TIP_COMMENT_CASES if case[0] == name and proposal is not None]
            for (_, _, kind, items, expected), frame in cases:
                rows.append({"crop": name, "variant": variant, "case": kind, "ids": str(items),
                             "expected": str(expected),
                             **check_case(kind, items, expected, frame, base, labels, in_row, tips, reference)})
    return pd.DataFrame(rows)


def _principal_axis(voxels):
    return np.linalg.eigh(np.cov(voxels.T))[1][:, -1]


def check_case(kind, items, expected, frame, base, labels, in_row, tips, reference):
    """One comment case on the corrected crop (the check of the record script, with IHC_v11b as the input)."""
    if kind in ("tips", "tip_cells"):
        points = np.array(items)
        coverage = float(np.mean(in_row[tuple(points.T)]))
        if kind == "tips":
            distances = cKDTree(tips).query(points)[0] * VOXEL_SIZE if len(tips) else np.full(len(points), np.inf)
            return {"coverage": coverage, "result": str(np.round(distances, 1).tolist()),
                    "pass": bool((distances <= 3.0).all())}
        result = [int(labels[tuple(point)]) for point in points]
        passed = 0 not in result and len(set(result)) == len(result)
        return {"coverage": coverage, "result": str(result), "pass": passed}
    ids = items[0] if kind == "axis" else items
    mask = np.isin(frame, ids)
    coverage = float(in_row[mask].mean()) if mask.any() else 0.0
    if coverage < MIN_CASE_COVERAGE:
        return {"coverage": coverage, "result": "not translatable", "pass": None}
    if kind in ("cells", "balanced"):
        outputs = labels[mask]
        cells, counts = np.unique(outputs[outputs > 0], return_counts=True)
        cells = cells[counts >= 0.1 * len(outputs)]
        passed = len(cells) in np.atleast_1d(expected) and np.mean(outputs > 0) >= 0.8
        result = len(cells)
        if kind == "balanced":
            sizes = [np.sum(labels == cell) / reference for cell in cells]
            result = (result, np.round(sizes, 2).tolist())
            passed = passed and all(0.6 <= size <= 1.4 for size in sizes)
        return {"coverage": coverage, "result": str(result), "pass": bool(passed)}
    if kind == "axis":
        checked, good = items
        axes = [_principal_axis(np.argwhere(frame == i)) for i in good if np.any(frame == i)]
        axis = np.linalg.eigh(sum(np.outer(a, a) for a in axes))[1][:, -1]
        outputs = labels[mask]
        cells, counts = np.unique(outputs[outputs > 0], return_counts=True)
        angles = [np.degrees(np.arccos(min(1.0, abs(_principal_axis(np.argwhere(labels == cell)) @ axis))))
                  for cell in cells[counts >= 0.1 * len(outputs)]]
        return {"coverage": coverage, "result": str(np.round(angles).tolist()),
                "pass": bool(max(angles, default=0.0) <= expected)}
    fractions = []
    for i in items:
        under = base[frame == i]
        target = np.bincount(under[under > 0]).argmax() if (under > 0).any() else -1
        fractions.append(float(np.mean(labels[frame == i] == (target if kind == "kept" else 0))))
    return {"coverage": coverage, "result": str(np.round(fractions, 2).tolist()),
            "pass": all(f >= 0.95 for f in fractions)}


class SplicedSegmentation:
    """The base segmentation with the annotated cells of one crop in place of the row voxels in the crop box."""

    def __init__(self, segmentation, row_ids, cells, start, offset):
        self.segmentation, self.row_ids, self.cells = segmentation, row_ids, cells
        self.start, self.offset = np.asarray(start), offset

    @property
    def shape(self):
        return self.segmentation.shape

    def __getitem__(self, key):
        data = np.asarray(self.segmentation[key]).astype("int64")
        low = np.maximum([k.start for k in key], self.start)
        high = np.minimum([k.stop for k in key], self.start + np.array(self.cells.shape))
        if np.any(high <= low):
            return data
        in_data = tuple(slice(a - k.start, b - k.start) for a, b, k in zip(low, high, key))
        in_cells = tuple(slice(a - s, b - s) for a, b, s in zip(low, high, self.start))
        part = data[in_data]
        cells = self.cells[in_cells].astype("int64")
        part[np.isin(part, self.row_ids)] = 0
        part[cells > 0] = cells[cells > 0] + self.offset
        data[in_data] = part
        return data


def identity_crop(output, crop, cache):
    """`correct_ihc_row` through the production path with the annotated cells as the row in the crop (C1)."""
    cochlea = crop["cochlea"]
    table, row_ids, path = production_row(cochlea)
    gt = annotation_cells(crop)
    start = crop_start(crop, gt.shape)
    offset = int(table["label_id"].max()) + 1
    cells = compute_table_on_the_fly(gt, VOXEL_SIZE)
    shift = start[::-1] * VOXEL_SIZE
    for axis, value in zip("xyz", shift):
        for column in (f"anchor_{axis}", f"bb_min_{axis}", f"bb_max_{axis}"):
            cells[column] += value
    cells["label_id"] = cells["label_id"].astype("int64") + offset
    cells["component_labels"] = row_components(cochlea)[0]
    spliced_table = pd.concat([table, cells], ignore_index=True)
    spliced_ids = np.concatenate([row_ids, cells["label_id"].values])
    segmentation = SplicedSegmentation(Segmentation(cochlea, model_version(cochlea), window_cache(output)), row_ids,
                                       gt, start, offset)
    fold = fold_of(cochlea, ("D",))
    settings = load_settings(output)[fold]
    windows = plan_windows(spliced_table, spliced_ids, path, segmentation.shape, VOXEL_SIZE, None, **WINDOW_SETTINGS)
    box = [(start, start + np.array(gt.shape))]
    selected = [w for w in windows if meets(w, box)]
    results = [_correct(segmentation, window, path, settings) for window in selected]
    correction = stitch_windows(results, spliced_table, VOXEL_SIZE)
    region = segmentation[tuple(slice(a, a + n) for a, n in zip(start, gt.shape))]
    corrected = apply_patches(region, start, correction.patches)
    labels = np.where(region > offset, corrected, 0)
    complete = np.flatnonzero(~ep.border_cells(gt)[1:]) + 1
    ious = ep.best_ious(labels, gt, complete)
    actions = correction.changes[correction.changes["label_id"] >= offset]["action"].value_counts()
    return {**crop_info(crop), "n_complete": len(complete), "false_corrections": int((ious < ep.CORRECT_IOU).sum()),
            "windows": len(selected), **{f"action_{a}": int(n) for a, n in actions.items()}}


def identity(output, cache):
    crops = gt_crops(sets=("D",))
    with ProcessPoolExecutor(N_WORKERS) as executor:
        rows = list(executor.map(identity_crop, [output] * len(crops), crops, [cache] * len(crops)))
    table = pd.DataFrame(rows).fillna(0)
    summary = []
    for stratum in ["all", "origin", "species", "model_version", "in_sample"]:
        groups = [("all", table)] if stratum == "all" else list(table.groupby(stratum))
        for value, group in groups:
            summary.append({"stratum": stratum, "value": str(value), "crops": len(group),
                            "n_complete": int(group["n_complete"].sum()),
                            "false_corrections": int(group["false_corrections"].sum()),
                            "rate": group["false_corrections"].sum() / max(group["n_complete"].sum(), 1)})
    return table, pd.DataFrame(summary)


def cases(output, variants=None, prefix="step2"):
    variants = variants or compared_variants()
    instances = instance_cases(output, variants, prefix)
    comments = comment_cases(output, variants, prefix)
    names = [f"{prefix}_instance_cases.tsv", f"{prefix}_comment_cases.tsv"]
    write(output, dict(zip(names, (instances, comments))), results=names)
    print(instances.to_string(index=False))
    print(comments.groupby(["variant", "pass"], dropna=False).size().to_string())
    print(comments[comments["pass"] == False].to_string(index=False))  # noqa: E712


# The windows of review finding R1 (a reference far from those of the neighbour windows), and the V crop of
# M_AMD_000112_L window 27. The crop is a diagnostic: its failure on V motivated C1r, so it cannot confirm it.
REFERENCE_WINDOWS = {"M_AMD_000112_L": [27], "G_LR_000234_R": [50], "M_AMD_000126_R": [4, 5, 6, 7, 8, 9]}
REFERENCE_CROP = "M-AMD-000112-L_crop_0572-0367-0357_Vglut3"


def window_cases(output, variants, prefix):
    """The windows of REFERENCE_WINDOWS: reference, check, row instances and outputs per variant."""
    checks = pd.read_csv(os.path.join(output, f"{prefix}_references.tsv"), sep="\t")
    rows = []
    for cochlea, indices in REFERENCE_WINDOWS.items():
        table, _, _ = production_row(cochlea)
        sizes = table.set_index(table["label_id"].astype("int64"))["n_pixels"]
        check = checks[checks["cochlea"] == cochlea].set_index("window")
        for variant in variants:
            correction, windows = load_correction(output, whole_name(cochlea, variant, prefix))
            windows = windows.set_index("window")
            output_sizes = pd.concat([sizes, correction.labels.set_index("label_id")["n_pixels"]])
            output_sizes = output_sizes[~output_sizes.index.duplicated(keep="last")]
            for index in indices:
                owned = correction.changes[correction.changes["window"] == index]
                outputs = sorted({int(i) for ids in owned["output_ids"] for i in ids.split(",") if i})
                rows.append({
                    "cochlea": cochlea, "window": index, "variant": variant,
                    **check.loc[index, ["support", "n_pixels", "median_n_pixels", "length_axis",
                                        "median_length_axis", "replaced", "distance", "unreliable"]].to_dict(),
                    **{f"used_{key}": windows.loc[index, f"reference_{key}"] for key in REFERENCE_KEYS},
                    "owned": len(owned), "normal": int((owned["class"] == "normal").sum()),
                    "changed": int((owned["action"] != "keep").sum()), "outputs": len(outputs),
                    "small_outputs": int((output_sizes.reindex(outputs) < MIN_IHC_SIZE).sum()),
                })
    return pd.DataFrame(rows)


def reference_cases(output, cache):
    """The instance and comment cases, the R1 windows and the diagnostic crop for C1 and C1r (prefix step2r)."""
    prefix, variants = REFERENCE_PREFIX, ["C1", REFERENCE_VARIANT]
    cases(output, variants, prefix)
    windows = window_cases(output, variants, prefix)
    crop = next(c for c in gt_crops(sets=("V",)) if c["name"] == REFERENCE_CROP)
    crop_scores = []
    for variant in variants:
        correction, _ = load_correction(output, whole_name(crop["cochlea"], variant, prefix))
        row, _ = score_crop(crop, correction, cache)
        crop_scores.append({**row, "variant": variant, "fold": fold_of(crop["cochlea"], ("D",))})
    crop_scores = pd.DataFrame(crop_scores)
    names = [f"{prefix}_window_cases.tsv", f"{prefix}_diagnostic_crop.tsv"]
    write(output, dict(zip(names, (windows, crop_scores))), results=names)
    print(windows.round(2).to_string(index=False))
    print(crop_scores[["crop", "variant", "fold", "n_ref", "n_out_interval", "f1", "merges", "splits",
                       "synapse_error"]].round(3).to_string(index=False))


def identity_step(output, cache):
    """The identity control on D (C1 windows that meet each crop), against step 0 (D 4.1% false corrections)."""
    identity_crops, identity_summary = identity(output, cache)
    write(output, {"step2_identity_crops.tsv": identity_crops, "step2_identity_summary.tsv": identity_summary},
          results=("step2_identity_summary.tsv",))
    print(identity_summary.round(3).to_string(index=False))


def validate(output, cache):
    """The adopted variant on V, with the settings of all D animals."""
    choice = load_choice()["choice"]
    if choice == "none":
        raise RuntimeError("No variant passed on D; decide with Martin before V.")
    scores, cells, instances, runs = evaluate_set(output, "V", ["C0", choice], cache, folds=ALL_D)
    recall = screen_recall(instances) if len(instances) else pd.DataFrame()
    write(output, {"step2_validation_crops.tsv": scores, "step2_validation_cells.tsv": cells,
                   "step2_validation_screen_recall.tsv": recall, "step2_validation_runs.tsv": runs},
          results=("step2_validation_screen_recall.tsv",))
    summary, result, strata = validation_decision(output, scores, choice)
    columns = ["set", "variant", "stratum", "value", "crops", "animals", "bias", "local_count", "f1", "merges",
               "splits", "synapse_error"]
    print(summary[summary["stratum"] == "all"][columns].round(3).to_string(index=False))
    print(result)
    print(strata.round(3).to_string(index=False))


STEPS = ["settings", "screen", "develop", "whole", "cases", "identity", "validate", "summaries", "reference_develop",
         "reference_whole", "reference_cases"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=STEPS)
    parser.add_argument("-o", "--output", default=DEFAULT_OUTPUT, help="Output folder.")
    parser.add_argument("--variants", nargs="+", default=VARIANTS, help="The variants of develop.")
    parser.add_argument("--cochleae", nargs="+", default=None, help="Only these cochleae (whole, reference_whole).")
    parser.add_argument("--cache", default=CROP_CACHE,
                        help="Folder of the cached S3 crop boxes (a hard-linked copy of the step 0 cache).")
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    cache = args.cache
    os.makedirs(cache, exist_ok=True)
    if args.step == "settings":
        settings_step(args.output)
    elif args.step == "screen":
        screen_step(args.output)
    elif args.step == "develop":
        develop(args.output, args.variants, cache)
    elif args.step == "whole":
        whole(args.output, cache, args.cochleae)
    elif args.step == "cases":
        cases(args.output)
    elif args.step == "identity":
        identity_step(args.output, cache)
    elif args.step == "validate":
        validate(args.output, cache)
    elif args.step == "summaries":
        summaries(args.output)
    elif args.step == "reference_develop":
        reference_develop(args.output, cache)
    elif args.step == "reference_whole":
        reference_whole(args.output, cache, args.cochleae)
    elif args.step == "reference_cases":
        reference_cases(args.output, cache)


if __name__ == "__main__":
    main()
