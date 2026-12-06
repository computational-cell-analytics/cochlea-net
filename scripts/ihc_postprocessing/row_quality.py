"""Validate the IHC row quality from the tables on the training crops, and find crop candidates with it.

`ihc_row_quality` (flamingo_tools/postprocessing/ihc_quality.py) flags row instances whose size, main-axis length,
elongation or axis direction differs from their neighbours, gaps in the row, and extra instances next to the row.
The data are the refined annotations of the IHC_v11 training crops (common.CROP_ROOT). See README.md, section 12.

The ellipsoid tables of the row instances come from the S3 segmentations (30-70 s per cochlea). Each step computes
the missing tables in ellipsoid/<cochlea>_<segmentation>.tsv of the output folder.

Steps:
- validate: the flags against the annotations of the training crops, one animal out. The ranges of
  `ihc_row_quality` for the crops of one animal come from the annotated IHCs of the other animals
  (`quality_settings`). It needs gt_objects.tsv of `shape_analysis.py -s reference` in the output folder. It
  writes validation_objects.tsv and validation_crops.tsv.
- candidates: crops with a moderate fraction of flagged row instances (`find_crop_centers_quality`) in the rows of
  --cochleae, away from the crops of --exclude. The row components come from the processing file of the cochlea.
  It writes <cochlea>_objects.tsv, <cochlea>_windows.tsv and candidates.tsv.
- extract: the crops of candidates.tsv. It writes the block-extraction file
  reproducibility/block_extraction/<cochlea>_IHC_row_quality.json, and to --crop_root/<cochlea>: the image and
  segmentation crops, crops.tsv (the counts and the flagged label ids of each crop) and issues.tsv (the flagged
  instances of each crop, an --issues table for flamingo_tools.correct_annotation). If the block-extraction file
  of a cochlea holds other crops, the step stops before it writes anything; --overwrite replaces them.

The test data of scripts/validation/IHCs/run_evaluation.py are not used: their cochleae are excluded.
"""
import argparse
import glob
import json
import os
import time
from functools import lru_cache

import numpy as np
import pandas as pd
import tifffile
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from flamingo_tools.annotation.crop_reference import open_source
from flamingo_tools.postprocessing.extract_block_utils import _crop_bounds, _crop_file_name, extract_block_json_wrapper
from flamingo_tools.postprocessing.measurements import compute_object_measures
from flamingo_tools.postprocessing.ihc_quality import find_crop_centers_quality, ihc_row_quality
from flamingo_tools.s3_utils import default_table_path

from common import COLUMNS, REPOSITORY, VOXEL_SIZE, gt_crops
from shape_analysis import ROWS, TRAINING_CROP_JSONS, load_gt, load_table, row_path_tree
from util import cohort_cochleae

ERROR_CLASSES = ["off_row", "merged", "fragment", "shape", "extra"]
ERROR_COLUMNS = ["missed", "merged", "fragment", "shape", "off_row", "extra"]
# An S3 object is correct if the nearest annotated IHC is within MATCH_DISTANCE um and has 0.75-1.33 of its size.
MATCH_DISTANCE = 3.0
# An annotated IHC is missed if no S3 object is within MISS_DISTANCE um.
MISS_DISTANCE = 5.0
# A crop is not on the S3 row if the median distance of its annotated IHCs to the row path is larger, in um.
MAX_ROW_DISTANCE = 15.0
PROCESSING = os.path.join(REPOSITORY, "reproducibility", "processing")
BLOCK_EXTRACTION = os.path.join(REPOSITORY, "reproducibility", "block_extraction")


def ellipsoid_path(out_dir, cochlea, segmentation):
    return os.path.join(out_dir, "ellipsoid", f"{cochlea}_{segmentation}.tsv")


def compute_ellipsoids(out_dir, rows):
    """`rows` holds (cochlea, segmentation, components) items."""
    os.makedirs(os.path.join(out_dir, "ellipsoid"), exist_ok=True)
    for cochlea, segmentation, components in rows:
        start = time.time()
        seg_path = f"{cochlea}/images/ome-zarr/{segmentation}.ome.zarr"
        compute_object_measures(
            seg_path, seg_path, default_table_path(cochlea, segmentation, s3=True),
            ellipsoid_path(out_dir, cochlea, segmentation), image_key="s0", segmentation_key="s0",
            feature_set="ellipsoid", component_list=list(components), s3=True,
        )
        print(f"{cochlea} {segmentation}: {time.time() - start:.0f} s")


@lru_cache(maxsize=None)
def row_quality(out_dir, cochlea, segmentation, components, with_shape=True, settings=()):
    """`ihc_row_quality` of a cochlea. `settings` is a tuple of keyword items, for example of a fold."""
    ellipsoids = None
    if with_shape:
        path = ellipsoid_path(out_dir, cochlea, segmentation)
        if not os.path.exists(path):
            compute_ellipsoids(out_dir, [(cochlea, segmentation, components)])
        ellipsoids = pd.read_csv(path, sep="\t")
    table = load_table(cochlea, segmentation)
    return ihc_row_quality(table, list(components), ellipsoids, **dict(settings))


def processing_components(cochlea, segmentation):
    """The IHC row components of a segmentation, from the processing file of the cochlea."""
    with open(os.path.join(PROCESSING, f"{cochlea}_IHC.json")) as f:
        entries = json.load(f)
    for entry in entries if isinstance(entries, list) else [entries]:
        if entry["segmentation_channel"] == segmentation:
            return entry["component_list"]
    raise ValueError(f"The processing file of {cochlea} has no entry for {segmentation}.")


def quality_settings(objects, animal=None):
    """The ranges of `ihc_row_quality`: 1st-99th percentile of the annotated IHCs of the other animals."""
    other = objects.loc[objects["animal"] != animal, ["n_rel", "a_rel", "elongation"]]
    low, high = other.quantile(0.01), other.quantile(0.99)
    return {
        "size_range": (float(low["n_rel"]), float(high["n_rel"])),
        "axis_range": (float(low["a_rel"]), float(high["a_rel"])),
        "min_elongation": float(low["elongation"]),
    }


def _match_s3_objects(crop, gt, box, table):
    """The S3 objects inside the crop with at least 1000 pixels, and if they match an annotated IHC."""
    lower, upper = box
    inside = ((table[["bb_min_x", "bb_min_y", "bb_min_z"]].values > lower + 1) &
              (table[["bb_max_x", "bb_max_y", "bb_max_z"]].values < upper - 1)).all(axis=1)
    objects = table.loc[inside & (table["n_pixels"] >= 1000).values, ["label_id", "n_pixels"] + COLUMNS].copy()
    distance, index = cKDTree(gt[COLUMNS].values).query(objects[COLUMNS].values)
    ratio = objects["n_pixels"].values / gt["n_pixels"].values[index]
    objects["correct"] = (distance < MATCH_DISTANCE) & (ratio > 0.75) & (ratio < 1.33)
    objects["crop"] = crop["name"]
    return objects


def validate_on_crops(out_dir, crops):
    """Compare the flags of `ihc_row_quality` with the errors that the annotations show."""
    gt_objects = pd.read_csv(os.path.join(out_dir, "gt_objects.tsv"), sep="\t")
    object_rows, crop_rows = [], []
    for crop in crops:
        if crop["cochlea"] not in ROWS:
            print(f"Skipping {crop['name']}: no IHC row for {crop['cochlea']}.")
            continue
        gt, (lower, upper) = load_gt(crop)
        median_distance = np.median(row_path_tree(crop["cochlea"]).query(gt[COLUMNS].values)[0])
        if median_distance > MAX_ROW_DISTANCE:
            print(f"Skipping {crop['name']}: the annotated IHCs are {median_distance:.0f} um from the IHC row.")
            continue

        segmentation, components = ROWS[crop["cochlea"]]
        table = load_table(crop["cochlea"], segmentation)
        objects = _match_s3_objects(crop, gt, (lower, upper), table)
        inner = gt[~gt["border"]]
        gt_missed = int((cKDTree(table[COLUMNS].values).query(inner[COLUMNS].values)[0] >= MISS_DISTANCE).sum())
        crop_row = {
            "crop": crop["name"], "cochlea": crop["cochlea"], "val": crop["val"], "n_gt": len(inner),
            "n_objects": len(objects), "true_errors": int((~objects["correct"]).sum()) + gt_missed,
            "gt_missed": gt_missed,
        }
        settings = tuple(quality_settings(gt_objects, crop["animal"]).items())
        for mode, with_shape in [("size", False), ("shape", True)]:
            quality = row_quality(out_dir, crop["cochlea"], segmentation, tuple(components), with_shape, settings)
            quality = quality[0].set_index("label_id")
            objects[f"class_{mode}"] = quality["class"].reindex(objects["label_id"]).fillna("none").values
            objects[f"flag_{mode}"] = objects[f"class_{mode}"].isin(ERROR_CLASSES)
            row = quality[quality["class"] != "extra"]
            anchors = table.set_index("label_id").loc[row.index, COLUMNS].values
            in_box = ((anchors >= lower) & (anchors < upper)).all(axis=1)
            crop_row[f"flagged_{mode}"] = int(objects[f"flag_{mode}"].sum())
            crop_row[f"gap_missed_{mode}"] = int(row.loc[in_box, "missed"].sum())
        object_rows.append(objects)
        crop_rows.append(crop_row)

    objects, crops = pd.concat(object_rows, ignore_index=True), pd.DataFrame(crop_rows)
    objects.to_csv(os.path.join(out_dir, "validation_objects.tsv"), sep="\t", index=False)
    crops.to_csv(os.path.join(out_dir, "validation_crops.tsv"), sep="\t", index=False)

    val_crops = set(crops.loc[crops["val"], "crop"])
    for subset, selection in [("all crops", objects["crop"]), ("IHC_v11 val crops", val_crops)]:
        part = objects[objects["crop"].isin(selection)]
        crop_part = crops[crops["crop"].isin(part["crop"])]
        wrong = ~part["correct"]
        print(f"{subset}: {crop_part.shape[0]} crops, {len(part)} S3 objects, {wrong.sum()} wrong, "
              f"{crop_part['gt_missed'].sum()} annotated IHCs missed")
        # The error counts grow with the number of objects of a crop, so the rates are compared too.
        n_crop = crop_part["n_objects"] + crop_part["gt_missed"]
        for mode in ["size", "shape"]:
            flag = part[f"flag_{mode}"]
            metric = crop_part[f"flagged_{mode}"] + crop_part[f"gap_missed_{mode}"]
            precision, recall = (flag & wrong).sum() / max(flag.sum(), 1), (flag & wrong).sum() / wrong.sum()
            print(f"  {'size + shape' if mode == 'shape' else 'size'}: flagged {flag.sum()}, "
                  f"precision {precision:.2f}, recall {recall:.2f}, "
                  f"per-crop Spearman {spearmanr(metric, crop_part['true_errors'])[0]:.2f} (counts), "
                  f"{spearmanr(metric / n_crop, crop_part['true_errors'] / n_crop)[0]:.2f} (rates)")
    print("Precision per class (size + shape, all crops):")
    for name, group in objects.groupby("class_shape"):
        print(f"  {name}: {len(group)} objects, {(~group['correct']).mean():.2f} wrong")


def read_crop_centers(json_paths):
    """The crop centers per cochlea in um, (x, y, z) order, from block-extraction JSON files."""
    centers = {}
    for path in json_paths:
        with open(path) as f:
            for params in json.load(f):
                centers.setdefault(params["dataset_name"], []).extend(params["crop_centers"])
    return centers


def volume_bounds(cochlea, stain):
    """The size of the image volume of the stain in um, in (x, y, z) order."""
    return np.asarray(open_source(cochlea, stain).shape[::-1]) * VOXEL_SIZE


def export_candidates(out_dir, rows, n_crops, crop_size, existing, stain, options):
    candidates = []
    for cochlea, (segmentation, components) in rows.items():
        objects, windows = row_quality(out_dir, cochlea, segmentation, tuple(components))
        objects.to_csv(os.path.join(out_dir, f"{cochlea}_objects.tsv"), sep="\t", index=False)
        windows.to_csv(os.path.join(out_dir, f"{cochlea}_windows.tsv"), sep="\t", index=False)
        totals = windows[["n_row", "expected", "errors"] + ERROR_COLUMNS].sum()
        print(f"{cochlea}: " + ", ".join(f"{name} {value:.0f}" for name, value in totals.items()))
        crops = find_crop_centers_quality(objects, n_crops, crop_size, exclude=existing.get(cochlea, []),
                                          bounds=volume_bounds(cochlea, stain), **options)
        if "length_fraction" in objects:
            crops = crops.merge(objects[["label_id", "length_fraction"]], on="label_id", how="left")
        print(f"{cochlea}: {len(crops)} crops.")
        candidates.append(crops.assign(cochlea=cochlea, segmentation=segmentation))
    candidates = pd.concat(candidates, ignore_index=True)
    first = ["cochlea", "segmentation"]
    candidates = candidates[first + [column for column in candidates if column not in first]]
    candidates.to_csv(os.path.join(out_dir, "candidates.tsv"), sep="\t", index=False)
    print(candidates.round(2).to_string(index=False))


ISSUE_MEASURES = ["n_rel", "a_rel", "elongation", "axis_angle", "distance"]


def _issue_rows(crop_name, objects, segmentation, start):
    """One --issues row per flagged instance of a crop, at the voxel of the instance next to its anchor."""
    rows = []
    for record in objects.to_dict("records"):
        voxels = np.argwhere(segmentation == record["label_id"])
        if len(voxels) == 0:
            print(f"{crop_name}: the flagged instance {record['label_id']} has no voxel in the crop.")
            continue
        anchor = np.round(np.array([record[axis] for axis in COLUMNS[::-1]]) / VOXEL_SIZE) - start
        z, y, x = voxels[np.argmin(np.linalg.norm(voxels - anchor, axis=1))]
        measures = [f"{name} {record[name]:.2f}" for name in ISSUE_MEASURES if not pd.isna(record.get(name))]
        rows.append({"crop": crop_name, "label_id": record["label_id"], "z": z, "y": y, "x": x,
                     "reason": f"quality_{record['class']}", "comment": ", ".join(measures)})
    return rows


def block_extraction_path(cochlea):
    return os.path.join(BLOCK_EXTRACTION, f"{cochlea}_IHC_row_quality.json")


def check_existing_crops(groups, overwrite):
    """Stop if the block-extraction file of a cochlea holds other crops, unless `overwrite` is set.

    The crop tables of these crops can belong to annotation sessions, so a new run must not replace them silently.
    """
    for (cochlea, _), crops in groups:
        path = block_extraction_path(cochlea)
        if overwrite or not os.path.exists(path):
            continue
        with open(path) as f:
            existing = [center for entry in json.load(f) for center in entry["crop_centers"]]
        if existing != crops[["center_x", "center_y", "center_z"]].values.tolist():
            raise ValueError(f"{path} holds other crops than candidates.tsv. Pass --overwrite to replace them and "
                             f"the crop and issue tables in <crop_root>/{cochlea}.")


def extract_crops(out_dir, crop_root, halo, stain, overwrite=False):
    """Extract the crops of candidates.tsv from S3, with their crop table and issue table."""
    candidates = pd.read_csv(os.path.join(out_dir, "candidates.tsv"), sep="\t")
    crop_size = np.array(halo) * 2 * VOXEL_SIZE
    groups = list(candidates.groupby(["cochlea", "segmentation"], sort=False))
    check_existing_crops(groups, overwrite)
    for (cochlea, segmentation), crops in groups:
        centers = crops[["center_x", "center_y", "center_z"]].values.tolist()
        entry = {
            "dataset_name": cochlea, "image_channel": [stain, segmentation], "segmentation_channel": segmentation,
            "cell_type": "ihc", "component_list": processing_components(cochlea, segmentation), "roi_halo": halo,
            "crop_centers": centers, "path_fraction": crops["path_fraction"].round(3).tolist(),
        }
        json_path = block_extraction_path(cochlea)
        with open(json_path, "w") as f:
            json.dump([entry], f, indent="\t", separators=(",", ": "))
        folder = os.path.join(crop_root, cochlea)
        extract_block_json_wrapper(folder, json_file=json_path, s3=True, input_key="s0")

        objects = pd.read_csv(os.path.join(out_dir, f"{cochlea}_objects.tsv"), sep="\t")
        flagged = objects[objects["class"].isin(ERROR_CLASSES)]
        crop_rows, issue_rows = [], []
        for crop, center in zip(crops.itertuples(index=False), centers):
            crop_name = _crop_file_name(center, cochlea, stain, "")
            inside = (np.abs(flagged[COLUMNS].values - center) < crop_size / 2).all(axis=1)
            in_crop = flagged[inside]
            seg_path = os.path.join(folder, _crop_file_name(center, cochlea, segmentation, ".tif"))
            start, _ = _crop_bounds(center, halo, VOXEL_SIZE)
            issue_rows += _issue_rows(crop_name, in_crop, tifffile.imread(seg_path), start)
            ids = {name: ",".join(str(i) for i in in_crop.loc[in_crop["class"] == name, "label_id"])
                   for name in ERROR_CLASSES}
            crop_rows.append({"crop": crop_name, **crop._asdict(), **{f"{name}_ids": ids[name] for name in ids}})
        pd.DataFrame(crop_rows).to_csv(os.path.join(folder, "crops.tsv"), sep="\t", index=False)
        pd.DataFrame(issue_rows).to_csv(os.path.join(folder, "issues.tsv"), sep="\t", index=False)
        print(f"{cochlea}: {len(crops)} crops and {len(issue_rows)} flagged instances in {folder}.")


STEPS = ["validate", "candidates", "extract"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-o", "--output", required=True, help="Output folder.")
    parser.add_argument("-s", "--steps", nargs="+", choices=STEPS, default=["validate", "candidates"],
                        help="Default: validate candidates.")
    parser.add_argument("--crops", nargs="+", default=None, help="Only these training crops, for a pilot run.")
    parser.add_argument("--cochleae", nargs="+", default=cohort_cochleae("mwfls"),
                        help="The cochleae of the candidates step. Default: the MWfLS cochleae.")
    parser.add_argument("--segmentation", default="IHC_v11",
                        help="The segmentation of the candidates step. The row components come from the processing "
                        "file of the cochlea in reproducibility/processing.")
    parser.add_argument("--stain", default="Vglut3", help="The image of the crops.")
    parser.add_argument("--n_crops", type=int, default=3, help="Maximal number of candidates per cochlea.")
    parser.add_argument("--halo", type=int, nargs=3, default=[128, 256, 256],
                        help="Halo of the candidate crops in pixels, in (x, y, z) order, as in export_crop_centers.")
    parser.add_argument("--flag_range", type=float, nargs=2, default=[0.15, 0.5], metavar=("LOW", "HIGH"),
                        help="Range of the fraction of flagged (merged, fragment, shape) row instances in a crop.")
    parser.add_argument("--max_missed", type=int, default=2, help="Maximal number of missed cells in a crop.")
    parser.add_argument("--min_row", type=int, default=15, help="Minimal number of row instances in a crop.")
    training_crops = sorted(glob.glob(os.path.join(TRAINING_CROP_JSONS, "*_ihc.json")))
    parser.add_argument("--exclude", nargs="+", default=training_crops,
                        help="Block-extraction JSON files of existing crops. The candidates do not overlap them. "
                        "Default: the IHC training crops in reproducibility/training_crops.")
    parser.add_argument("--crop_root", help="The extract step writes the crops of a cochlea to <crop_root>/<cochlea>.")
    parser.add_argument("--overwrite", action="store_true",
                        help="The extract step replaces the existing crops of a cochlea with other crops.")
    args = parser.parse_args()
    if "extract" in args.steps and args.crop_root is None:
        parser.error("The extract step needs --crop_root.")

    os.makedirs(args.output, exist_ok=True)
    if "validate" in args.steps:
        crops = gt_crops()
        if args.crops is not None:
            crops = [crop for crop in crops if crop["name"] in args.crops]
        validate_on_crops(args.output, crops)
    if "candidates" in args.steps:
        candidate_rows = {
            cochlea: (args.segmentation, processing_components(cochlea, args.segmentation)) for cochlea in args.cochleae
        }
        crop_size = [2 * halo * VOXEL_SIZE for halo in args.halo]
        options = {"flag_range": tuple(args.flag_range), "max_missed": args.max_missed, "min_row": args.min_row}
        export_candidates(args.output, candidate_rows, args.n_crops, crop_size, read_crop_centers(args.exclude),
                          args.stain, options)
    if "extract" in args.steps:
        extract_crops(args.output, args.crop_root, args.halo, args.stain, args.overwrite)


if __name__ == "__main__":
    main()
