"""Score IHC rows on the annotated crops with the frozen endpoints (endpoints.py): the baseline of step 0.

The crops are the sets D and V of the frozen split (freeze_data.py). The output is the S3 segmentation of the
model version of each cochlea (IHC_v11b, IHC_v10 for G_LR_000234_R) in the box of the crop. Variants:
- 'objects': all instances of the segmentation, without the row filter (counted if their anchor is within
  MAX_PATH_DEVIATION of the row path);
- 'row': the production row (`common.production_row`), the comparator B0 of the decision rules.

Identity control, with the annotation as the input:
- 'count_identity': the annotated cells measured as an output table; the interval count error must be 0;
- 'false_corrections': the complete cells that `correct_ihc_row` (module defaults, production path cut to the
  crop) changes (best IoU below endpoints.CORRECT_IOU), and the change of the interval count.

Unannotated row instances: row instances in the count interval with MIN_IHC_SIZE voxels or more in the crop and
less than 10% of them on annotated cells, for the crops of D, V and T (the test crops only here). The checked
IHC_v12 annotations are a credible reference, so these are row instances that are not IHCs.

The synapse endpoint uses the unfiltered S3 synapse_v3 detections (no detection mask) where they are aligned to
the volume (crop_split.tsv).
"""
import argparse
import os
import shutil
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from flamingo_tools.postprocessing.ihc_morphology import correct_ihc_row, ihc_row_reference
from flamingo_tools.postprocessing.label_components import compute_table_on_the_fly
from flamingo_tools.s3_utils import default_table_path, read_table

import endpoints as ep
from common import (
    COLUMNS, MAX_PATH_DEVIATION, MIN_IHC_SIZE, SPLIT_FILE, VOXEL_SIZE, annotation_cells, crop_info, crop_start,
    gt_crops, path_cut, path_interval, production_row, read_volume, volume_shape, window_box,
)

RESULTS = os.path.dirname(SPLIT_FILE)
# A row instance with less than this fraction of its crop voxels on annotated cells is unannotated.
UNANNOTATED_FRACTION = 0.1
# The halo of the synapse window around the output cells, in um: a closer neighbour of a detection within
# SYNAPSE_DISTANCE of a cell lies within twice that distance of the cell.
SYNAPSE_HALO = 2 * ep.SYNAPSE_DISTANCE + 1.0
DEFECT_CROPS = ["M-AMD-N97-L_crop_0632", "M-AMD-N97-L_crop_0216", "M-AMD-N142-R_crop_0875",
                "M-AMD-OTOF1-L_crop_0580", "M-LR-000226-L_crop_0516"]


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
    """The unfiltered S3 synapse_v3 detections in um, or None if the cochlea has no aligned table."""
    split = pd.read_csv(SPLIT_FILE, sep="\t")
    unit = split.loc[split["cochlea"] == cochlea, "synapse_units"].dropna()
    if unit.empty:
        return None
    detections = read_table(default_table_path(cochlea, "synapse_v3", s3=True), s3=True)
    if unit.iloc[0] == "pixel":
        detections[["x", "y", "z"]] *= VOXEL_SIZE
    return detections


def synapse_endpoint(crop, gt, row_labels, start, table, row_ids, volume, cache_folder):
    detections = synapse_detections(crop["cochlea"])
    if detections is None:
        return {}
    eligible = ep.eligible_cells(gt)
    reference_counts = ep.assign_synapses(gt, detections, start)
    owners = ep.owner_labels(row_labels, gt, eligible)
    output_counts = pd.Series(dtype="int64")
    if len(owners):
        low, high = window_box(table, owners, volume, halo=SYNAPSE_HALO)
        window = read_box(crop["cochlea"], crop["model_version"], low, high - low, volume, cache_folder)
        window = np.where(np.isin(window, row_ids), window, 0)
        output_counts = ep.assign_synapses(window, detections, low)
    return ep.synapse_scores(reference_counts, output_counts, eligible, owners)


def unannotated_instances(crop, gt, row_labels, start, table, tree, interval):
    """Row instances in the interval with MIN_IHC_SIZE voxels in the crop and few of them on annotated cells."""
    ids, sizes = np.unique(row_labels[row_labels > 0], return_counts=True)
    ids = ids[sizes >= MIN_IHC_SIZE]
    rows = []
    indexed = table.set_index("label_id")
    for label_id in ids:
        mask = row_labels == label_id
        on_cells = float((gt[mask] > 0).mean())
        anchor = indexed.loc[label_id, COLUMNS].values.astype(float)
        inside, _ = ep.in_interval(anchor[None], tree, interval)
        if on_cells >= UNANNOTATED_FRACTION or not inside[0]:
            continue
        voxels = np.argwhere(mask)
        position = voxels[np.argmin(np.linalg.norm(voxels - voxels.mean(axis=0), axis=1))]
        rows.append({"crop": crop["name"], "set": crop["set"], "label_id": int(label_id),
                     "voxels_in_crop": int(mask.sum()), "fraction_on_cells": on_cells,
                     "anchor_x": anchor[0], "anchor_y": anchor[1], "anchor_z": anchor[2],
                     "napari_z": int(position[0]), "napari_y": int(position[1]), "napari_x": int(position[2])})
    return rows


def identity_control(crop, gt, start, path, tree, interval, reference_points):
    """The annotation as the input: the count convention check and the false corrections of `correct_ihc_row`."""
    table = compute_table_on_the_fly(gt, VOXEL_SIZE)
    anchors = table[COLUMNS].values + np.asarray(start)[::-1] * VOXEL_SIZE
    counts = ep.count_scores(reference_points, anchors, tree, interval, start, gt.shape)
    result = {**crop_info(crop), "count_identity_error": counts["count_error"], "n_ref": counts["n_ref"]}
    centers = reference_points[:, ::-1] / VOXEL_SIZE - np.asarray(start)
    cut = path_cut(path, start, gt.shape, centers)
    if cut is None:
        return {**result, "path_in_crop": False}
    labels, report, _ = correct_ihc_row(gt, cut, ihc_row_reference([gt], cut, VOXEL_SIZE), VOXEL_SIZE)
    complete = np.flatnonzero(~ep.border_cells(gt)[1:]) + 1
    ious = ep.best_ious(labels, gt, complete)
    corrected_points, _ = ep.centroids(labels, start)
    after = ep.count_scores(reference_points, corrected_points, tree, interval, start, gt.shape)
    return {**result, "path_in_crop": True, "n_complete": len(complete),
            "false_corrections": int((ious < ep.CORRECT_IOU).sum()),
            "count_error_corrected": after["count_error"],
            **{f"action_{action}": int(count) for action, count in report["action"].value_counts().items()}}


def evaluate_crop(crop, cache_folder):
    cochlea, version = crop["cochlea"], crop["model_version"]
    table, row_ids, path = production_row(cochlea)
    tree = cKDTree(path)
    volume = volume_shape(cochlea, version)
    gt = annotation_cells(crop)
    start = crop_start(crop, gt.shape)
    region = read_box(cochlea, version, start, gt.shape, volume, cache_folder)
    row_labels = np.where(np.isin(region, row_ids), region, 0)
    interval = path_interval(path, start, gt.shape, crop["species"])
    reference_points, _ = ep.centroids(gt, start)
    indexed = table.set_index("label_id")
    info = {**crop_info(crop), "cochlea": cochlea}
    near_path = indexed[COLUMNS].values[tree.query(indexed[COLUMNS].values)[0] <= MAX_PATH_DEVIATION]

    scores, cells = [], []
    for variant, labels, anchors in (("objects", region, near_path),
                                     ("row", row_labels, indexed.loc[row_ids, COLUMNS].values)):
        counts = ep.count_scores(reference_points, anchors, tree, interval, start, gt.shape)
        instances, cell_table = ep.instance_scores(labels, gt, region)
        row = {**info, "variant": variant, **counts, **instances}
        if variant == "row":
            synapses = synapse_endpoint(crop, gt, row_labels, start, table, row_ids, volume, cache_folder)
            row.update(synapses)
        scores.append(row)
        cells.append(cell_table.assign(crop=crop["name"], variant=variant))
    identity = identity_control(crop, gt, start, path, tree, interval, reference_points)
    unannotated = unannotated_instances(crop, gt, row_labels, start, table, tree, interval)
    return scores, pd.concat(cells), identity, unannotated


def test_crop_unannotated(cache_folder):
    """The unannotated row instances of the test crops (set T)."""
    rows = []
    for crop in gt_crops(sets=("T",)):
        table, row_ids, path = production_row(crop["cochlea"])
        volume = volume_shape(crop["cochlea"], crop["model_version"])
        gt = annotation_cells(crop)
        start = crop_start(crop, gt.shape)
        region = read_box(crop["cochlea"], crop["model_version"], start, gt.shape, volume, cache_folder)
        row_labels = np.where(np.isin(region, row_ids), region, 0)
        interval = path_interval(path, start, gt.shape, crop["species"])
        rows += unannotated_instances(crop, gt, row_labels, start, table, cKDTree(path), interval)
    return rows


def identity_summary(identity):
    rows = []
    for stratum in ["all", "origin", "species", "model_version", "in_sample"]:
        groups = [("all", identity)] if stratum == "all" else list(identity.groupby(stratum))
        for value, group in groups:
            for set_name, scores in group.groupby("set"):
                scored = scores[scores["path_in_crop"]]
                rows.append({"set": set_name, "stratum": stratum, "value": str(value), "crops": len(scores),
                             "crops_scored": len(scored), "count_identity_errors": int(
                                 (scores["count_identity_error"] != 0).sum()),
                             "n_complete": scored["n_complete"].sum(),
                             "false_corrections": scored["false_corrections"].sum(),
                             "false_correction_rate": scored["false_corrections"].sum()
                             / max(scored["n_complete"].sum(), 1),
                             "count_change_mae": scored["count_error_corrected"].abs().mean()})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-o", "--output", required=True, help="Output folder.")
    parser.add_argument("--cache", default=None, help="Folder of the cached S3 boxes. Default: <output>/cache.")
    parser.add_argument("--crops", nargs="+", default=None, help="Only these crops, for a pilot run.")
    args = parser.parse_args()

    cache_folder = args.cache or os.path.join(args.output, "cache")
    os.makedirs(args.output, exist_ok=True)
    os.makedirs(cache_folder, exist_ok=True)
    crops = gt_crops(sets=("D", "V"))
    if args.crops is not None:
        crops = [crop for crop in crops if crop["name"] in args.crops]
    scores, cells, identity, unannotated = [], [], [], []
    for crop in crops:
        print(f"{crop['name']}: {crop['set']}, {crop['cochlea']} {crop['model_version']}")
        crop_scores, crop_cells, crop_identity, crop_unannotated = evaluate_crop(crop, cache_folder)
        scores += crop_scores
        cells.append(crop_cells)
        identity.append(crop_identity)
        unannotated += crop_unannotated
        print(pd.DataFrame(crop_scores)[["variant", "n_ref", "n_out_interval", "count_error", "f1", "merges",
                                         "splits"]].to_string(index=False))
    if args.crops is None:
        unannotated += test_crop_unannotated(cache_folder)

    scores = pd.DataFrame(scores)
    summary = ep.summarize(scores)
    identity = pd.DataFrame(identity)
    unannotated = pd.DataFrame(unannotated)
    outputs = {"baseline_crops.tsv": scores, "baseline_cells.tsv": pd.concat(cells), "baseline_summary.tsv": summary,
               "identity_crops.tsv": identity, "identity_summary.tsv": identity_summary(identity),
               "unannotated_row_instances.tsv": unannotated}
    for name, table in outputs.items():
        table.to_csv(os.path.join(args.output, name), sep="\t", index=False)
    if args.crops is None:
        for name in ("baseline_summary.tsv", "identity_summary.tsv", "unannotated_row_instances.tsv"):
            shutil.copy(os.path.join(args.output, name), os.path.join(RESULTS, name))

    columns = ["set", "variant", "stratum", "value", "crops", "animals", "bias", "bias_low", "bias_high",
               "local_count", "f1", "merges", "splits"]
    print(summary[columns].round(3).to_string(index=False))
    print(outputs["identity_summary.tsv"].round(3).to_string(index=False))
    if len(unannotated):
        named = unannotated[unannotated["crop"].str.startswith(tuple(DEFECT_CROPS))]
        print(f"Unannotated row instances: {len(unannotated)} in {unannotated['crop'].nunique()} crops; in the known "
              f"defect crops:\n{named.to_string(index=False)}")


if __name__ == "__main__":
    main()
