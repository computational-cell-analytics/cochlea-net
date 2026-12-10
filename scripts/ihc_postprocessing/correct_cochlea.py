"""The C1 correction of an IHC row and its scores on the annotated crops (README, "Method" and "Step 6").

C1 is `flamingo_tools.postprocessing.ihc_cochlea_correction.correct_ihc_cochlea` with the settings of the method
file (`common.load_method`). `run_cochlea` corrects a whole row, or only the windows that meet the given crops.
The crop windows have the placement of the whole row, so a crop gets the output of a whole-row run.

Step `validate`: the base rows (C0) and C1 on the crops of the set V, scored with the frozen endpoints of
`endpoints.py`, and the V rule: the F1 delta of C1 against C0 is positive, and no stratum exceeds the margin.
Score V only with Martin's OK.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from flamingo_tools.annotation.crop_reference import open_source
from flamingo_tools.postprocessing.ihc_cochlea_correction import (
    CochleaCorrection, apply_patches, correct_ihc_cochlea, correct_window, corrected_row, plan_windows,
    stitch_windows,
)
from flamingo_tools.postprocessing.ihc_quality import ihc_row_quality
from flamingo_tools.postprocessing.measurements import compute_object_measures_impl
from flamingo_tools.s3_utils import default_table_path, read_table

import endpoints as ep
from common import (
    COLUMNS, MAX_PATH_DEVIATION, MIN_IHC_SIZE, SPLIT_FILE, VOXEL_SIZE, annotation_cells, crop_info, crop_start,
    gt_crops, load_method, path_interval, processing_entries, production_path_components, production_row,
    read_volume, volume_shape, window_box, write_results,
)

WORK = os.path.expanduser("~/Documents/lightsheet-cochlea/ihc_postprocessing")
# The cached S3 boxes of the annotated crops, and the ellipsoid tables of the rows (<cochlea>_<base>.tsv).
CROP_CACHE = os.path.join(WORK, "step2_2026-12", "cache")
ELLIPSOIDS = os.path.join(WORK, "step2_2026-12", "ellipsoid")
N_WORKERS = 3
# The flagged classes of `ihc_row_quality` in the row counts.
SCREEN_CLASSES = ["merged", "fragment", "shape", "off_row"]
# The halo of the synapse window around the output cells, in um: a closer neighbour of a detection within
# SYNAPSE_DISTANCE of a cell lies within twice that distance of the cell.
SYNAPSE_HALO = 2 * ep.SYNAPSE_DISTANCE + 1.0
# A window runs for a crop if its box meets the crop box grown by this margin in um (the synapse window).
CROP_MARGIN = SYNAPSE_HALO + 5.0
ENDPOINTS = ("local_count", "abs_bias", "f1", "abs_synapse_error")


class Segmentation:
    """The S3 segmentation of a cochlea at s0, opened in each worker process. Window reads can be cached."""

    def __init__(self, cochlea, name, cache=None):
        self.cochlea, self.name, self.cache = cochlea, name, cache
        self._array = None

    def __getstate__(self):
        return {"cochlea": self.cochlea, "name": self.name, "cache": self.cache, "_array": None}

    @property
    def array(self):
        if self._array is None:
            self._array = open_source(self.cochlea, self.name)
        return self._array

    @property
    def shape(self):
        return self.array.shape

    def __getitem__(self, key):
        if self.cache is None:
            return self.array[key]
        name = "_".join(f"{k.start}-{k.stop}" for k in key)
        path = os.path.join(self.cache, f"{self.cochlea}_{self.name}_{name}.tif")
        return read_volume(self.cochlea, self.name, key, path)


def row_components(cochlea, base):
    """The component list of the processing entry of the base segmentation of a cochlea."""
    entry = next(e for e in processing_entries(cochlea) if e["segmentation_channel"] == base)
    return list(entry.get("component_list", [1]))


def ellipsoid_table(cochlea, base):
    """The ellipsoid measures of the row instances (feature set 'ellipsoid'), cached in ELLIPSOIDS."""
    path = os.path.join(ELLIPSOIDS, f"{cochlea}_{base}.tsv")
    if os.path.exists(path):
        return pd.read_csv(path, sep="\t")
    os.makedirs(ELLIPSOIDS, exist_ok=True)
    table, row_ids, _ = production_row(cochlea, base)
    segmentation = Segmentation(cochlea, base).array
    start = time.time()
    rows = table[table["label_id"].astype("int64").isin(row_ids)]
    ellipsoids = compute_object_measures_impl(segmentation, segmentation, voxel_size=(VOXEL_SIZE,) * 3, table=rows,
                                              feature_set="ellipsoid")
    ellipsoids.to_csv(path, sep="\t", index=False)
    print(f"{cochlea} {base}: ellipsoids of {len(rows)} row instances in {time.time() - start:.0f} s")
    return ellipsoids


@lru_cache(maxsize=None)
def row_classes(cochlea, base):
    """The base row: one row per row instance with its class of `ihc_row_quality` and its gap cells ('missed').

    The classes use the ellipsoids, the production path and its components, and the screen ranges of the method.
    """
    table, row_ids, path = production_row(cochlea, base)
    objects, _ = ihc_row_quality(table, row_components(cochlea, base), ellipsoid_table(cochlea, base),
                                 max_path_distance=MAX_PATH_DEVIATION, path=path,
                                 path_components=production_path_components(cochlea, base), **load_method()["screen"])
    row = objects[objects["class"] != "extra"].copy()
    row["label_id"] = row["label_id"].astype("int64")
    assert set(row["label_id"]) == set(row_ids.tolist())
    return row


def crop_boxes(crops):
    margin = int(np.ceil(CROP_MARGIN / VOXEL_SIZE))
    return [(np.asarray(c["start"]) - margin, np.asarray(c["start"]) + np.asarray(c["shape"]) + margin) for c in crops]


def meets(window, boxes):
    return any(np.all(window.start < high) and np.all(window.stop > low) for low, high in boxes)


def run_cochlea(cochlea, base, crops=None, cache=None, n_workers=N_WORKERS):
    """C1 on the row of a cochlea: all windows, or only the windows that meet the crop boxes.

    Returns:
        A dict with 'correction', 'windows' (all planned windows), 'run' (the windows that ran) and 'seconds'.
        Only a run of all windows has the reference report (`correction.references`).
    """
    method = load_method()
    table, row_ids, path = production_row(cochlea, base)
    segmentation = Segmentation(cochlea, base, cache)
    settings = {"voxel_size": VOXEL_SIZE, "tip_settings": method["tips"], **method["correction"]}
    start = time.time()
    if crops is None:
        correction, windows = correct_ihc_cochlea(segmentation, table, row_ids, path,
                                                  window_settings=method["windows"], n_workers=n_workers, **settings)
        selected = windows
    else:
        windows = plan_windows(table, row_ids, path, segmentation.shape, VOXEL_SIZE, **method["windows"])
        selected = [w for w in windows if meets(w, crop_boxes(crops))]
        correct = partial(correct_window, path=path, **settings)
        with ProcessPoolExecutor(n_workers) as executor:
            results = list(executor.map(correct, [segmentation] * len(selected), selected))
        correction = stitch_windows(results, table, VOXEL_SIZE)
    seconds = time.time() - start
    print(f"{cochlea} C1 on {base}: {len(selected)} of {len(windows)} windows, {len(correction.patches)} changed "
          f"voxels, {seconds:.0f} s")
    return {"correction": correction, "windows": windows, "run": selected, "seconds": seconds}


def save_correction(output, name, run):
    """Write a correction to <output>/corrections/<name>_*: the patches, its tables and the windows."""
    folder = os.path.join(output, "corrections")
    os.makedirs(folder, exist_ok=True)
    correction = run["correction"]
    patches = correction.patches
    np.savez_compressed(os.path.join(folder, f"{name}_patches.npz"),
                        **{column: patches[column].values for column in patches.columns})
    for key in ("changes", "labels", "reports", "tips"):
        getattr(correction, key).to_csv(os.path.join(folder, f"{name}_{key}.tsv"), sep="\t", index=False)
    ran = {w.index for w in run["run"]}
    windows = pd.DataFrame([{
        "window": w.index, "core_low": w.core[0], "core_high": w.core[1], "owned": len(w.owned),
        "context": len(w.context), "ran": w.index in ran,
        **{f"start_{a}": v for a, v in zip("zyx", w.start)}, **{f"stop_{a}": v for a, v in zip("zyx", w.stop)},
    } for w in run["windows"]])
    if len(correction.references):
        windows = windows.merge(correction.references.drop(columns=["core_low", "core_high"]), on="window",
                                how="left")
    windows.to_csv(os.path.join(folder, f"{name}_windows.tsv"), sep="\t", index=False)


def load_correction(output, name):
    """A saved correction (`save_correction`) and its windows table."""
    folder = os.path.join(output, "corrections")
    with np.load(os.path.join(folder, f"{name}_patches.npz")) as data:
        patches = pd.DataFrame({key: data[key] for key in data.files})
    tables = {key: pd.read_csv(os.path.join(folder, f"{name}_{key}.tsv"), sep="\t", keep_default_na=False,
                               na_values=[""]) for key in ("changes", "labels", "reports", "tips")}
    tables["changes"]["output_ids"] = tables["changes"]["output_ids"].fillna("").astype(str)
    windows = pd.read_csv(os.path.join(folder, f"{name}_windows.tsv"), sep="\t")
    return CochleaCorrection(tables["changes"], patches, tables["labels"], tables["reports"], tables["tips"]), windows


# The corrected row.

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
    base_ids = correction.labels.set_index("label_id")["base_ids"]
    boxes = table.set_index(table["label_id"].astype("int64"))
    for columns, reduce in ((["bb_min_x", "bb_min_y", "bb_min_z"], np.min),
                            (["bb_max_x", "bb_max_y", "bb_max_z"], np.max)):
        values = []
        for label_id in row["label_id"].astype("int64"):
            ids = [int(i) for i in base_ids[label_id].split(",")] if label_id in base_ids.index else [label_id]
            values.append(reduce(boxes.loc[ids, columns].values, axis=0))
        row[columns] = np.array(values)
    return row


def corrected_quality(cochlea, base, correction):
    """`ihc_row_quality` of the corrected row; the ellipsoids of the changed labels come from the corrected boxes."""
    table, row_ids, path = production_row(cochlea, base)
    row = corrected_table(table, row_ids, correction)
    changed = row["label_id"].isin(correction.labels["label_id"])
    segmentation = CorrectedSegmentation(Segmentation(cochlea, base), correction.patches)
    base_ellipsoids = ellipsoid_table(cochlea, base)
    new = compute_object_measures_impl(segmentation, segmentation, voxel_size=(VOXEL_SIZE,) * 3,
                                       table=row[changed].reset_index(drop=True), feature_set="ellipsoid") \
        if changed.any() else base_ellipsoids.iloc[:0]
    ellipsoids = pd.concat([base_ellipsoids[base_ellipsoids["label_id"].isin(row.loc[~changed, "label_id"])], new],
                           ignore_index=True)
    objects, _ = ihc_row_quality(row, sorted(row["component_labels"].unique()), ellipsoids,
                                 max_path_distance=MAX_PATH_DEVIATION, path=path,
                                 path_components=production_path_components(cochlea, base), **load_method()["screen"])
    return objects[objects["class"] != "extra"], ellipsoids


def quality_counts(cochlea, variant, objects):
    """The row counts: row instances, classes, gap cells and the count (row + gap cells)."""
    counts = objects["class"].value_counts()
    return {"cochlea": cochlea, "variant": variant, "row": len(objects),
            **{name: int(counts.get(name, 0)) for name in ["normal"] + SCREEN_CLASSES},
            "flagged": int(objects["class"].isin(SCREEN_CLASSES).sum()), "gap_cells": int(objects["missed"].sum()),
            "count": len(objects) + int(objects["missed"].sum()),
            "small_labels": int((objects["n_pixels"] < MIN_IHC_SIZE).sum())}


# The crop scores.

def read_box(cochlea, segmentation, start, shape, volume, cache_folder):
    """The S3 segmentation in a box. The parts of the box outside the volume are 0."""
    start = np.asarray(start)
    low = np.maximum(start, 0)
    high = np.minimum(start + np.array(shape), volume)
    key = "_".join(f"{a}-{b}" for a, b in zip(low, high))
    data = read_volume(cochlea, segmentation, tuple(slice(a, b) for a, b in zip(low, high)),
                       os.path.join(cache_folder, f"{cochlea}_{segmentation}_{key}.tif"))
    box = np.zeros(tuple(shape), dtype="uint32")
    box[tuple(slice(a - s, b - s) for a, b, s in zip(low, high, start))] = data
    return box


@lru_cache(maxsize=None)
def synapse_detections(cochlea):
    """The unfiltered S3 synapse_v3 detections in um, or None if the cochlea has no aligned table (step 0)."""
    split = pd.read_csv(SPLIT_FILE, sep="\t")
    unit = split.loc[split["cochlea"] == cochlea, "synapse_units"].dropna()
    if unit.empty:
        return None
    detections = read_table(default_table_path(cochlea, "synapse_v3", s3=True), s3=True)
    if unit.iloc[0] == "pixel":
        detections[["x", "y", "z"]] *= VOXEL_SIZE
    return detections


def row_box_ids(correction, labels):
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


def synapse_scores(crop, base, gt, row_labels, start, table, row_ids, correction, volume, cache):
    """The synapse endpoint of a crop: the same detections assigned to the annotated cells and to the row."""
    detections = synapse_detections(crop["cochlea"])
    if detections is None:
        return {}
    eligible = ep.eligible_cells(gt)
    reference_counts = ep.assign_synapses(gt, detections, start)
    owners = ep.owner_labels(row_labels, gt, eligible)
    output_counts = pd.Series(dtype="int64")
    if len(owners):
        low, high = window_box(table, row_box_ids(correction, owners), volume, halo=SYNAPSE_HALO)
        box = read_box(crop["cochlea"], base, low, high - low, volume, cache)
        window = box if correction is None else apply_patches(box, low, correction.patches)
        window = np.where(np.isin(box, row_ids), window, 0)
        output_counts = ep.assign_synapses(window, detections, low)
    return ep.synapse_scores(reference_counts, output_counts, eligible, owners)


def score_crop(crop, base, correction, cache):
    """The frozen endpoints of a crop for the base row (correction None) or the corrected row."""
    cochlea = crop["cochlea"]
    table, row_ids, path = production_row(cochlea, base)
    tree = cKDTree(path)
    volume = volume_shape(cochlea, base)
    gt = annotation_cells(crop)
    start = crop_start(crop, gt.shape)
    region = read_box(cochlea, base, start, gt.shape, volume, cache)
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
    synapses = synapse_scores(crop, base, gt, row_labels, start, table, row_ids, correction, volume, cache)
    return {**crop_info(crop), "model_version": base, "cochlea": cochlea, **counts, **instances, **synapses}, cells


def evaluate_set(output, set_name, base, cache):
    """C0 and C1 on the crops of a set: the windows that meet the crops of each cochlea, then the crop scores.

    Cochleae without a processing entry for the base are skipped. Returns the crop scores and the cells.
    """
    crops = [c for c in gt_crops(sets=(set_name,))
             if any(e["segmentation_channel"] == base for e in processing_entries(c["cochlea"]))]
    window_cache = os.path.join(output, "cache_windows")
    os.makedirs(window_cache, exist_ok=True)
    scores, cells = [], []
    for cochlea in sorted({c["cochlea"] for c in crops}):
        cochlea_crops = [c for c in crops if c["cochlea"] == cochlea]
        run = run_cochlea(cochlea, base, cochlea_crops, window_cache)
        save_correction(output, f"{set_name}_{cochlea}_{base}_C1", run)
        for variant, correction in (("C0", None), ("C1", run["correction"])):
            for crop in cochlea_crops:
                row, crop_cells = score_crop(crop, base, correction, cache)
                scores.append({**row, "variant": variant})
                cells.append(crop_cells.assign(crop=crop["name"], variant=variant))
    return pd.DataFrame(scores), pd.concat(cells)


def adoption(variant, comparator):
    """The V rule: the F1 delta against the comparator is positive, and no stratum exceeds the margin.

    Returns the F1 delta with its CI, the overall bias and synapse deltas, 'passes', and the strata table.
    """
    delta = ep.paired_delta(variant, comparator, "f1")
    strata = ep.stratum_deltas(variant, comparator, endpoints=ENDPOINTS)
    overall = strata[strata["stratum"] == "all"].iloc[0]
    return {"f1_delta": delta["delta"], "f1_low": delta["delta_low"], "f1_high": delta["delta_high"],
            "animals": delta["animals"], "positive": delta["positive"], "negative": delta["negative"],
            "sign_test_p": delta["sign_test_p"], "strata_exceeding": int(strata["exceeds"].sum()),
            "bias_delta": overall["bias_delta"], "synapse_error_delta": overall.get("synapse_error_delta", np.nan),
            "passes": bool(delta["delta"] > 0 and not strata["exceeds"].any())}, strata


def validate(output, base, cache):
    """C0 and C1 on V, the summary and the V rule.

    The reference of IHC_v11b is results/step2_validation_summary.tsv. Step 2 scored the 2 V crops of G_LR_000234_R
    on IHC_v10; a run with the base IHC_v11b skips them.
    """
    scores, cells = evaluate_set(output, "V", base, cache)
    scores.to_csv(os.path.join(output, "validation_crops.tsv"), sep="\t", index=False)
    cells.to_csv(os.path.join(output, "validation_cells.tsv"), sep="\t", index=False)
    summary = ep.summarize(scores)
    result, strata = adoption(scores[scores["variant"] == "C1"], scores[scores["variant"] == "C0"])
    prefix = f"validation_{base}"
    write_results(f"{prefix}_summary.tsv", summary, output)
    write_results(f"{prefix}_decision.tsv", pd.DataFrame([{"variant": "C1", **result}]), output)
    write_results(f"{prefix}_strata.tsv", strata, output)
    columns = ["set", "variant", "stratum", "value", "crops", "animals", "bias", "local_count", "f1", "merges",
               "splits", "synapse_error"]
    print(summary[summary["stratum"] == "all"][columns].round(3).to_string(index=False))
    print(result)
    print(strata.round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["validate"])
    parser.add_argument("--base", required=True, help="The base segmentation, for example IHC_v12.")
    parser.add_argument("-o", "--output", required=True, help="Output folder.")
    parser.add_argument("--cache", default=CROP_CACHE, help="Folder of the cached S3 crop boxes.")
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    os.makedirs(args.cache, exist_ok=True)
    validate(args.output, args.base, args.cache)


if __name__ == "__main__":
    main()
