"""Compare the corrected row-quality crops with their S3 base: feedback for the IHC row rules and the correction tool.

The data are the crops of `row_quality.py -s extract` in <root>/<cochlea>, after a correction with
flamingo_tools.correct_annotation (S3 base, --issues issues.tsv): crops.tsv, issues.tsv, the S3 base
<crop prefix>_<segmentation>.tif, the image <crop>.tif, the corrected <crop>_annotations.tif and the session folder
<crop>_session. The row quality tables are in <root>/row_quality. See README.md, section 13.

Steps:
- flags: each S3 object of a crop against the annotation (same, boundary, split, merged, removed), with its class
  of `ihc_row_quality`, and the merge and split groups with their summed relative size n_rel. It writes
  flags_objects.tsv, flags_groups.tsv and flags_summary.tsv.
- correction: `correct_ihc_row` on the S3 crop in the frame of the correction tool, against the annotation:
  object F1 (IoU >= 0.5) of the S3 crop and of the corrected crop, and the annotated cells that stay wrong. It
  writes correction_crops.tsv and correction_residuals.tsv.
- proposal: the row proposals of the correction tool (`issues.detect` on the S3 crop) against the annotation. A
  proposal matches if each of its cells has an IoU of 0.8 or more with an annotated cell. It writes
  proposal_items.tsv.
- borders: the image at the borders between cells: the median intensity at the border relative to the median of
  the cell cores, for true borders, annotated splits and false borders (inside one annotated cell). And a seeded
  watershed of each annotated split with the annotated cell cores as seeds, on the image, on the distance
  transform and without an elevation (nearest seed). It writes borders_interfaces.tsv and borders_watershed.tsv.
- artifacts: stray pieces, small labels and enclosed background islands of the annotations (--suffix selects
  the annotation file). It writes artifacts_pieces.tsv, artifacts_labels.tsv and artifacts_islands.tsv.
- log: the session logs: actions, visits without a change, revisits, the reasons with a real change (500 voxels
  or more) and the neighbours of the gap items. It writes log_sessions.tsv, log_reasons.tsv and log_gaps.tsv.
- clean: the cleanup of the export of the correction tool (`clean_changed_labels`) on the annotations. It writes
  <crop>_annotations_clean.tif next to the annotation and artifacts_fixed.tsv.

Usage:
    python annotation_feedback.py --root <crop root> -s flags correction proposal borders artifacts log clean
"""
import argparse
import glob
import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage
from skimage.segmentation import watershed

from flamingo_tools.annotation.dataset_cleanup import clean_changed_labels
from flamingo_tools.annotation.ids import compact
from flamingo_tools.annotation.issues import annotation_row_path, cell_voxels, detect
from flamingo_tools.postprocessing.ihc_morphology import correct_ihc_row, ihc_row_reference

STEPS = ["flags", "correction", "proposal", "borders", "artifacts", "log", "clean"]
VOXEL_SIZE = 0.38
FACES = ndimage.generate_binary_structure(3, 1)
# An object takes part in a split or a merge if the shared voxels are this fraction of it.
PART_FRACTION = 0.15
# A visit with this many changed voxels or more is a real change; fewer are brush or cleanup details.
REAL_CHANGE = 500
MIN_PIECE = 1000
MAX_ISLAND = 100


@dataclass
class Crop:
    cochlea: str
    name: str
    folder: str
    segmentation: str

    def path(self, suffix: str) -> str:
        return os.path.join(self.folder, f"{self.name}{suffix}")

    @property
    def base_path(self) -> str:
        prefix = self.name.rsplit("_", 1)[0]
        return os.path.join(self.folder, f"{prefix}_{self.segmentation.replace('_', '-')}.tif")

    @property
    def short(self) -> str:
        return self.name.split("_crop_")[-1].rsplit("_", 1)[0]


def find_crops(root: str) -> List[Crop]:
    crops = []
    for table in sorted(glob.glob(os.path.join(root, "*", "crops.tsv"))):
        folder = os.path.dirname(table)
        for row in pd.read_csv(table, sep="\t").itertuples():
            crop = Crop(row.cochlea, row.crop, folder, row.segmentation)
            if os.path.exists(crop.path("_annotations.tif")):
                crops.append(crop)
    return crops


def read_labels(path: str) -> np.ndarray:
    return tifffile.imread(path).astype("int64")


def border_ids(labels: np.ndarray) -> set:
    """The labels that touch the crop border."""
    ids = set()
    for axis, size in enumerate(labels.shape):
        for index in (0, size - 1):
            ids |= set(np.unique(np.take(labels, index, axis=axis)).tolist())
    return ids - {0}


def overlaps(a: np.ndarray, b: np.ndarray) -> pd.DataFrame:
    """The shared voxels of each pair of labels (a, b), with the background as 0."""
    foreground = (a > 0) | (b > 0)
    pairs, counts = np.unique(np.stack([a[foreground], b[foreground]]), axis=1, return_counts=True)
    return pd.DataFrame({"a": pairs[0], "b": pairs[1], "n": counts})


def match(prediction: np.ndarray, truth: np.ndarray) -> pd.DataFrame:
    """The best prediction label of each true label and its IoU (an IoU >= 0.5 match is one-to-one)."""
    table = overlaps(prediction, truth)
    n_pred, n_true = table.groupby("a").n.sum(), table.groupby("b").n.sum()
    both = table[(table.a > 0) & (table.b > 0)].copy()
    both["iou"] = both.n / (both.a.map(n_pred) + both.b.map(n_true) - both.n)
    best = both.sort_values("iou").groupby("b").last()
    out = pd.DataFrame({"label": n_true.index[n_true.index > 0]})
    out["iou"] = out.label.map(best.iou).fillna(0.0)
    out["prediction"] = out.label.map(best.a).fillna(0).astype(int)
    return out


# The step flags.

def flags_crop(crop: Crop, objects: pd.DataFrame, issues: pd.DataFrame):
    annotation, base = read_labels(crop.path("_annotations.tif")), read_labels(crop.base_path)
    table = overlaps(base, annotation)
    n_base, n_annotation = table.groupby("a").n.sum(), table.groupby("b").n.sum()
    both = table[(table.a > 0) & (table.b > 0)]
    on_border = border_ids(base)
    flagged = issues[issues.crop == crop.name].set_index("label_id")["reason"].str.replace("quality_", "")

    rows = []
    for label_id in n_base.index[n_base.index > 0]:
        own = both[both.a == label_id]
        parts = own[own.n >= PART_FRACTION * n_base[label_id]]
        background = table[(table.a == label_id) & (table.b == 0)].n.sum() / n_base[label_id]
        best = own.sort_values("n").iloc[-1] if len(own) else None
        iou = best.n / (n_base[label_id] + n_annotation[best.b] - best.n) if best is not None else 0.0
        partners = []
        if best is not None:
            cell = both[both.b == best.b]
            partners = cell[(cell.n >= PART_FRACTION * n_annotation[best.b]) & (cell.a != label_id)].a.tolist()
        if background > 0.5:
            change = "removed"
        elif len(parts) >= 2:
            change = "split"
        elif partners:
            change = "merged"
        elif iou >= 0.9:
            change = "same"
        elif iou >= 0.7:
            change = "boundary"
        else:
            change = "major"
        known = label_id in objects.index
        rows.append({
            "cochlea": crop.cochlea, "crop": crop.name, "label_id": int(label_id), "n_voxels": int(n_base[label_id]),
            "border": label_id in on_border, "class": objects.at[label_id, "class"] if known else "not_in_table",
            "n_rel": round(float(objects.at[label_id, "n_rel"]), 2) if known else np.nan,
            "flag": flagged.get(label_id, ""), "change": change, "n_parts": len(parts), "iou": round(iou, 3),
            "parts": ",".join(str(int(i)) for i in parts.b), "partners": ",".join(str(int(i)) for i in partners),
        })

    # Groups: base and annotated labels linked by a large shared part.
    links = both[(both.n >= PART_FRACTION * both.a.map(n_base)) | (both.n >= PART_FRACTION * both.b.map(n_annotation))]
    parent = {}

    def root(node):
        while parent.setdefault(node, node) != node:
            node = parent[node]
        return node

    for link in links.itertuples():
        parent[root(("base", link.a))] = root(("annotation", link.b))
    members = defaultdict(list)
    for node in list(parent):
        members[root(node)].append(node)
    groups = []
    for nodes in members.values():
        base_ids = sorted(int(i) for kind, i in nodes if kind == "base")
        annotation_ids = sorted(int(i) for kind, i in nodes if kind == "annotation")
        if len(base_ids) == 1 and len(annotation_ids) == 1:
            continue
        n_rel = [float(objects.at[i, "n_rel"]) if i in objects.index else np.nan for i in base_ids]
        kind = "merge" if len(annotation_ids) == 1 else ("split" if len(base_ids) == 1 else "repartition")
        groups.append({
            "cochlea": crop.cochlea, "crop": crop.name, "kind": kind, "base_ids": ",".join(map(str, base_ids)),
            "annotation_ids": ",".join(map(str, annotation_ids)), "n_base": len(base_ids),
            "n_annotation": len(annotation_ids),
            "classes": ",".join(objects.at[i, "class"] if i in objects.index else "-" for i in base_ids),
            "n_rel": ",".join(f"{v:.2f}" for v in n_rel), "sum_n_rel": round(float(np.nansum(n_rel)), 2),
            "border": any(i in on_border for i in base_ids),
        })
    return rows, groups


def step_flags(crops: List[Crop], root: str, out: str) -> None:
    rows, groups = [], []
    for crop in crops:
        objects = pd.read_csv(os.path.join(root, "row_quality", f"{crop.cochlea}_objects.tsv"), sep="\t")
        issues = pd.read_csv(os.path.join(crop.folder, "issues.tsv"), sep="\t")
        crop_rows, crop_groups = flags_crop(crop, objects.set_index("label_id"), issues)
        rows += crop_rows
        groups += crop_groups
        print(f"flags {crop.short}: {len(crop_rows)} objects, {len(crop_groups)} groups", flush=True)
    objects, groups = pd.DataFrame(rows), pd.DataFrame(groups)
    objects["changed"] = objects["change"].isin(["split", "merged", "removed", "major"])
    summary = objects.groupby(["border", "class"]).agg(n=("changed", "size"), changed=("changed", "sum"))
    summary["fraction"] = (summary.changed / summary.n).round(2)
    objects.to_csv(os.path.join(out, "flags_objects.tsv"), sep="\t", index=False)
    groups.to_csv(os.path.join(out, "flags_groups.tsv"), sep="\t", index=False)
    summary.to_csv(os.path.join(out, "flags_summary.tsv"), sep="\t")
    print(summary.to_string())
    print(pd.crosstab(objects["class"], objects["change"]).to_string())
    for kind, part in groups.groupby("kind"):
        print(f"{kind}: {len(part)} groups, summed n_rel {part.sum_n_rel.min():.2f}-{part.sum_n_rel.max():.2f}")
    splits = groups[groups.kind == "split"]
    if len(splits):
        count_ok = (splits.n_annotation == np.maximum(1, np.round(splits.sum_n_rel))).sum()
        print(f"splits with round(n_rel) parts: {count_ok} of {len(splits)}")


# The step correction.

def row_frame(base: np.ndarray):
    path = annotation_row_path(base, cell_voxels(base), VOXEL_SIZE)
    return path, ihc_row_reference([base], path, VOXEL_SIZE)


def corrected_crop(crop: Crop, out: str) -> np.ndarray:
    """The row correction of the S3 crop (compact ids), cached in <out>/cache."""
    path = os.path.join(out, "cache", f"{crop.name}_corrected.tif")
    if os.path.exists(path):
        return tifffile.imread(path)
    base, _ = compact(read_labels(crop.base_path))
    row_path, reference = row_frame(base)
    corrected = correct_ihc_row(base, row_path, reference, VOXEL_SIZE)[0].astype("uint32")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tifffile.imwrite(path, corrected, compression="zlib")
    return corrected


def f1_row(name: str, prediction: np.ndarray, truth: np.ndarray, truth_border: set) -> dict:
    matched = match(prediction, truth)
    tp = int((matched.iou >= 0.5).sum())
    inner = matched[~matched.label.isin(truth_border)]
    n_pred = len(np.unique(prediction)) - 1
    return {"segmentation": name, "tp": tp, "n_prediction": n_pred, "n_truth": len(matched),
            "f1": round(2 * tp / (n_pred + len(matched)), 3),
            "recall_inner": round(float((inner.iou >= 0.5).mean()), 3), "recall_border": round(
                float((matched[matched.label.isin(truth_border)].iou >= 0.5).mean()), 3)}


def step_correction(crops: List[Crop], out: str) -> None:
    rows, residuals = [], []
    for crop in crops:
        annotation = read_labels(crop.path("_annotations.tif"))
        base, base_ids = compact(read_labels(crop.base_path))
        corrected = corrected_crop(crop, out).astype("int64")
        truth_border = border_ids(annotation)
        for name, segmentation in (("s3", base.astype("int64")), ("corrected", corrected)):
            rows.append({"crop": crop.name, **f1_row(name, segmentation, annotation, truth_border)})
        matched = match(corrected, annotation)
        table = overlaps(corrected, annotation)
        n_corrected = table.groupby("a").n.sum()
        for row in matched[matched.iou < 0.5].itertuples():
            own = table[(table.b == row.label) & (table.a > 0)]
            n_cell = table[table.b == row.label].n.sum()
            parts = own[own.n >= PART_FRACTION * n_cell].a.tolist()
            cell = table[(table.a == row.prediction) & (table.b > 0)]
            shared = cell[(cell.n >= PART_FRACTION * n_corrected.get(row.prediction, 1)) & (cell.b != row.label)]
            if not len(own):
                error = "missing"
            elif len(parts) >= 2:
                error = "split_by_correction"
            elif len(shared):
                error = "merged_by_correction"
            else:
                error = "boundary"
            sources = pd.Series(base[annotation == row.label]).value_counts()
            sources = sources[(sources.index > 0) & (sources >= PART_FRACTION * n_cell)]
            residuals.append({
                "crop": crop.name, "label_id": int(row.label), "n_voxels": int(n_cell),
                "border": row.label in truth_border, "error": error, "iou": round(row.iou, 3),
                "s3_ids": ",".join(str(int(base_ids[i])) for i in sources.index),
            })
        print(f"correction {crop.short}: " + ", ".join(f"{r['segmentation']} F1 {r['f1']}" for r in rows[-2:]),
              flush=True)
    crops_table, residual_table = pd.DataFrame(rows), pd.DataFrame(residuals)
    crops_table.to_csv(os.path.join(out, "correction_crops.tsv"), sep="\t", index=False)
    residual_table.to_csv(os.path.join(out, "correction_residuals.tsv"), sep="\t", index=False)
    total = crops_table.groupby("segmentation")[["tp", "n_prediction", "n_truth"]].sum()
    total["f1"] = (2 * total.tp / (total.n_prediction + total.n_truth)).round(3)
    print(total.to_string())
    if len(residual_table):
        print(pd.crosstab(residual_table.error, residual_table.border).to_string())


# The step proposal.

def step_proposal(crops: List[Crop], out: str) -> None:
    rows = []
    for crop in crops:
        annotation = read_labels(crop.path("_annotations.tif"))
        base, base_ids = compact(read_labels(crop.base_path))
        items, _ = detect(base, VOXEL_SIZE, "ihc")
        n_annotation = np.bincount(annotation.ravel())
        for item in items:
            proposal = item.proposal
            if proposal is None or proposal.shape[1] != 5:
                continue
            voxels, parts, inputs = proposal[:, :3], proposal[:, 3], proposal[:, 4]
            region = annotation[tuple(voxels.T)]

            def cell_matches(labels_of_cells):
                scores = []
                for part in np.unique(labels_of_cells[labels_of_cells != 0]):
                    own = region[labels_of_cells == part]
                    values, counts = np.unique(own[own > 0], return_counts=True)
                    if not len(values):
                        scores.append(0.0)
                        continue
                    best, shared = values[np.argmax(counts)], counts.max()
                    scores.append(shared / ((labels_of_cells == part).sum() + n_annotation[best] - shared))
                return scores

            proposed, before = np.array(cell_matches(parts)), np.array(cell_matches(inputs))
            rows.append({
                "crop": crop.name, "label_id": int(base_ids[item.label_id]), "reasons": ",".join(item.reasons),
                "group": ",".join(str(int(base_ids[i])) for i in np.unique(inputs[inputs > 0])),
                "n_cells": len(proposed), "n_matched": int(np.sum(proposed >= 0.8)),
                "n_matched_50": int(np.sum(proposed >= 0.5)), "n_s3_cells": len(before),
                "n_s3_matched": int(np.sum(before >= 0.8)), "n_s3_matched_50": int(np.sum(before >= 0.5)),
                "proposal_match": bool(len(proposed)) and proposed.min() >= 0.8,
                "s3_match": bool(len(before)) and before.min() >= 0.8,
            })
        print(f"proposal {crop.short}: {sum(r['crop'] == crop.name for r in rows)} row proposals", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out, "proposal_items.tsv"), sep="\t", index=False)
    if len(table):
        per_crop = table.groupby("crop").agg(items=("proposal_match", "size"), proposal=("proposal_match", "sum"),
                                             s3=("s3_match", "sum"))
        print(per_crop.to_string())
        print(f"all: {table.proposal_match.sum()} of {len(table)} proposals match, "
              f"{table.s3_match.sum()} S3 groups match without a change")
        # Items of one group share the proposal, so the cells are counted once per group.
        groups = table.drop_duplicates(["crop", "group"])
        print(f"cells of the {len(groups)} groups: proposal IoU >= 0.8 {groups.n_matched.sum()} of "
              f"{groups.n_cells.sum()}, >= 0.5 {groups.n_matched_50.sum()}; S3 IoU >= 0.8 {groups.n_s3_matched.sum()} "
              f"of {groups.n_s3_cells.sum()}, >= 0.5 {groups.n_s3_matched_50.sum()}")


# The step borders.

def core_medians(labels: np.ndarray, image: np.ndarray, min_depth: int = 3) -> Dict[int, float]:
    """The median image value of the core of each label (distance to its surface >= `min_depth` voxels)."""
    medians = {}
    for label_id, box in enumerate(ndimage.find_objects(labels.astype("int32")), start=1):
        if box is None:
            continue
        box = tuple(slice(max(sl.start - 1, 0), sl.stop + 1) for sl in box)
        cell = labels[box] == label_id
        core = ndimage.distance_transform_edt(cell) >= min_depth
        values = image[box][core if core.any() else cell]
        medians[label_id] = float(np.median(values))
    return medians


def interfaces(labels: np.ndarray, image: np.ndarray) -> pd.DataFrame:
    """The median image value on the face contacts of each pair of touching labels."""
    tables = []
    for axis in range(3):
        low = [slice(None)] * 3
        high = [slice(None)] * 3
        low[axis], high[axis] = slice(None, -1), slice(1, None)
        a, b = labels[tuple(low)], labels[tuple(high)]
        touching = (a != b) & (a > 0) & (b > 0)
        values = (image[tuple(low)][touching] + image[tuple(high)][touching]) / 2
        tables.append(pd.DataFrame({"p": np.minimum(a[touching], b[touching]),
                                    "q": np.maximum(a[touching], b[touching]), "value": values}))
    return pd.concat(tables).groupby(["p", "q"]).value.agg(["median", "size"]).reset_index()


def step_borders(crops: List[Crop], out: str) -> None:
    records, watersheds = [], []
    for crop in crops:
        annotation = read_labels(crop.path("_annotations.tif"))
        base = read_labels(crop.base_path)
        image = ndimage.gaussian_filter(tifffile.imread(crop.path(".tif")).astype("float32"), 1.0)
        annotation_medians = core_medians(annotation, image)
        table = overlaps(base, annotation)
        n_base = table.groupby("a").n.sum()
        both = table[(table.a > 0) & (table.b > 0)]
        source = both.sort_values("n").groupby("b").last().a
        target = both.sort_values("n").groupby("a").last().b

        for row in interfaces(annotation, image).itertuples():
            split = source.get(row.p, -1) == source.get(row.q, -2)
            reference = min(annotation_medians[row.p], annotation_medians[row.q])
            records.append({"crop": crop.name, "kind": "split" if split else "true_border", "p": row.p, "q": row.q,
                            "area": row.size, "ratio": row.median / reference})
        for row in interfaces(base, image).itertuples():
            if target.get(row.p, -1) == target.get(row.q, -2):
                reference = annotation_medians[target[row.p]]
                records.append({"crop": crop.name, "kind": "false_border", "p": row.p, "q": row.q,
                                "area": row.size, "ratio": row.median / reference})

        boxes = ndimage.find_objects(base.astype("int32"))
        for label_id in n_base.index[n_base.index > 0]:
            parts = both[(both.a == label_id) & (both.n >= PART_FRACTION * n_base[label_id])].b.values
            if len(parts) < 2:
                continue
            box = tuple(slice(max(sl.start - 2, 0), sl.stop + 2) for sl in boxes[label_id - 1])
            region = annotation[box]
            mask = np.isin(region, parts)
            truth, seeds = np.zeros(region.shape, "int32"), np.zeros(region.shape, "int32")
            for k, part in enumerate(parts, start=1):
                cell = region == part
                truth[cell] = k
                depth = ndimage.distance_transform_edt(cell)
                seeds[depth >= 0.6 * depth.max()] = k
            elevations = {"image": -image[box], "distance": -ndimage.distance_transform_edt(mask),
                          "nearest_seed": np.zeros(region.shape, "float32")}
            accuracy = {name: float((watershed(elevation, seeds, mask=mask)[mask] == truth[mask]).mean())
                        for name, elevation in elevations.items()}
            watersheds.append({"crop": crop.name, "label_id": int(label_id), "n_parts": len(parts), **accuracy})
        print(f"borders {crop.short}: done", flush=True)
    borders = pd.DataFrame(records)
    borders = borders[borders.area >= 20]
    borders.to_csv(os.path.join(out, "borders_interfaces.tsv"), sep="\t", index=False)
    watershed_table = pd.DataFrame(watersheds)
    watershed_table.to_csv(os.path.join(out, "borders_watershed.tsv"), sep="\t", index=False)
    print(borders.groupby("kind").ratio.describe(percentiles=[0.1, 0.5, 0.9]).round(3).to_string())
    print(watershed_table[["image", "distance", "nearest_seed"]].describe().round(3).to_string())


# The step artifacts.

def step_artifacts(crops: List[Crop], out: str, suffix: str) -> None:
    pieces, small, islands = [], [], []
    structures = {"faces": FACES, "corners": np.ones((3, 3, 3), dtype=bool)}
    for crop in crops:
        labels = read_labels(crop.path(f"{suffix}.tif"))
        base_ids = set(np.unique(read_labels(crop.base_path)).tolist())
        compact_labels, original = compact(labels)
        sizes = np.bincount(compact_labels.ravel())
        for label_id, box in enumerate(ndimage.find_objects(compact_labels), start=1):
            if box is None:
                continue
            at_border = any(sl.start == 0 or sl.stop == n for sl, n in zip(box, labels.shape))
            if sizes[label_id] < MIN_PIECE:
                small.append({"crop": crop.name, "label_id": int(original[label_id]), "n_voxels": int(sizes[label_id]),
                              "border": at_border, "in_s3": int(original[label_id]) in base_ids})
            for name, structure in structures.items():
                piece_labels, n_pieces = ndimage.label(compact_labels[box] == label_id, structure)
                if n_pieces > 1:
                    piece_sizes = np.sort(np.bincount(piece_labels.ravel())[1:])[::-1]
                    pieces.append({"crop": crop.name, "label_id": int(original[label_id]), "connectivity": name,
                                   "n_pieces": n_pieces, "stray_sizes": ",".join(map(str, piece_sizes[1:].tolist()))})
        background, _ = ndimage.label(compact_labels == 0, FACES)
        background_sizes = np.bincount(background.ravel())
        n_islands, n_voxels, between = 0, 0, 0
        for island_id, box in enumerate(ndimage.find_objects(background), start=1):
            if box is None or background_sizes[island_id] > MAX_ISLAND:
                continue
            if any(sl.start == 0 or sl.stop == n for sl, n in zip(box, labels.shape)):
                continue
            padded = tuple(slice(max(sl.start - 1, 0), sl.stop + 1) for sl in box)
            island = background[padded] == island_id
            ring = compact_labels[padded][ndimage.binary_dilation(island, FACES) & ~island]
            n_islands += 1
            n_voxels += int(background_sizes[island_id])
            between += len(set(ring.tolist()) - {0}) >= 2
        islands.append({"crop": crop.name, "n_islands": n_islands, "n_voxels": n_voxels, "between_cells": between})
        print(f"artifacts {crop.short}: {n_islands} islands", flush=True)
    pd.DataFrame(pieces).to_csv(os.path.join(out, f"artifacts_pieces{suffix}.tsv"), sep="\t", index=False)
    pd.DataFrame(small).to_csv(os.path.join(out, f"artifacts_labels{suffix}.tsv"), sep="\t", index=False)
    pd.DataFrame(islands).to_csv(os.path.join(out, f"artifacts_islands{suffix}.tsv"), sep="\t", index=False)
    print(pd.DataFrame(pieces).to_string())
    print(pd.DataFrame(small).to_string())
    print(pd.DataFrame(islands).to_string())


# The step log.

def reason_key(reason: str) -> str:
    return reason if reason.startswith(("row_", "table_")) else reason.split("_")[0]


def step_log(crops: List[Crop], root: str, out: str) -> None:
    sessions, reasons, gaps = [], [], []
    for crop in crops:
        folder = crop.path("_session")
        with open(os.path.join(folder, "state.json")) as f:
            state = json.load(f)
        patches = {p["patch"]: p for p in state["patches"]}
        items = {item["item_id"]: item for item in state["items"]}
        changed_by_item = defaultdict(int)
        for patch in state["patches"]:
            changed_by_item[patch["item"]] += patch["n_changed"]

        counts = Counter()
        touched = set()
        for record in state["history"]:
            counts[record["action"]] += 1
            visit = record["visit"]
            if visit is None or record["action"] not in ("accept", "next"):
                continue
            n_changed = patches[record["patch"]]["n_changed"] if record["patch"] in patches else 0
            if n_changed == 0:
                counts["no_change"] += 1
                counts["no_change_touched_before"] += visit["label_id"] in touched
            if record["patch"] in patches:
                touched |= {int(i) for i in patches[record["patch"]]["delta"]}
        sessions.append({"crop": crop.name, "items": len(items), **counts,
                         "undone_patches": state["n_patches"] - len(state["patches"])})

        for item in items.values():
            n_changed = changed_by_item.get(item["item_id"], 0)
            keys = sorted({reason_key(r) for r in item["reasons"]})
            reasons.append({"crop": crop.name, "item": item["item_id"], "reasons": ",".join(keys),
                            "n_changed": n_changed,
                            "outcome": "none" if n_changed == 0 else "real" if n_changed >= REAL_CHANGE else "tiny"})

        gap_items = [item for item in items.values() if "gap" in item["reasons"]]
        if gap_items:
            cached = glob.glob(os.path.join(folder, f"{crop.name}_IHC*.tif"))
            base = read_labels(cached[0] if cached else crop.base_path)
            _, original = compact(base)
            objects = pd.read_csv(os.path.join(root, "row_quality", f"{crop.cochlea}_objects.tsv"), sep="\t")
            objects = objects.set_index("label_id")
            annotation = read_labels(crop.path("_annotations.tif"))
            for item in gap_items:
                words = item["comment"].split()
                neighbours = [int(original[int(words[-3])]), int(original[int(words[-1])])]
                anchor = tuple(item["anchor"])
                gaps.append({
                    "crop": crop.name, "comment": item["comment"],
                    "neighbours": ",".join(map(str, neighbours)),
                    "classes": ",".join(str(objects["class"].get(i, "-")) for i in neighbours),
                    "n_rel": ",".join(f"{objects['n_rel'].get(i, np.nan):.2f}" for i in neighbours),
                    "s3_at_anchor": int(base[anchor]), "annotation_at_anchor": int(annotation[anchor]),
                })
    sessions, reasons, gaps = pd.DataFrame(sessions).fillna(0), pd.DataFrame(reasons), pd.DataFrame(gaps)
    sessions.to_csv(os.path.join(out, "log_sessions.tsv"), sep="\t", index=False)
    reasons.to_csv(os.path.join(out, "log_reasons.tsv"), sep="\t", index=False)
    gaps.to_csv(os.path.join(out, "log_gaps.tsv"), sep="\t", index=False)
    print(sessions.to_string())
    print(sessions.drop(columns="crop").sum().to_string())
    keys = sorted({key for value in reasons.reasons for key in value.split(",")})
    summary = []
    for key in keys:
        has = reasons.reasons.str.split(",").apply(lambda value: key in value)
        alone = reasons.reasons == key
        summary.append({"reason": key, "items": int(has.sum()), "real": int((has & (reasons.outcome == "real")).sum()),
                        "alone": int(alone.sum()), "alone_real": int((alone & (reasons.outcome == "real")).sum())})
    print(pd.DataFrame(summary).to_string())
    print(gaps.to_string())


# The step clean.

def step_clean(crops: List[Crop], out: str) -> None:
    records = []
    for crop in crops:
        annotation = read_labels(crop.path("_annotations.tif"))
        base = read_labels(crop.base_path)
        changed = annotation != base
        changed_ids = np.union1d(np.unique(annotation[changed]), np.unique(base[changed]))
        new_ids = np.setdiff1d(np.unique(annotation), np.unique(base))
        cleaned, crop_records = clean_changed_labels(annotation, changed_ids[changed_ids > 0], new_ids,
                                                     min_size=MIN_PIECE)
        tifffile.imwrite(crop.path("_annotations_clean.tif"), cleaned.astype("uint32"), compression="zlib")
        for record in crop_records:
            records.append({"crop": crop.name, **record})
        counts = Counter(record["kind"] for record in crop_records)
        print(f"clean {crop.short}: {int((cleaned != annotation).sum())} voxels, {dict(counts)}", flush=True)
    pd.DataFrame(records).to_csv(os.path.join(out, "artifacts_fixed.tsv"), sep="\t", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="The crop root of `row_quality.py -s extract`.")
    parser.add_argument("-o", "--output", help="Output folder. Default: <root>/feedback.")
    parser.add_argument("-s", "--steps", nargs="+", choices=STEPS, default=STEPS)
    parser.add_argument("--suffix", default="_annotations",
                        help="The annotation file of the step artifacts: <crop><suffix>.tif.")
    args = parser.parse_args()
    out = args.output or os.path.join(args.root, "feedback")
    os.makedirs(out, exist_ok=True)
    crops = find_crops(args.root)
    print(f"{len(crops)} corrected crops.")
    for step in args.steps:
        if step == "flags":
            step_flags(crops, args.root, out)
        elif step == "correction":
            step_correction(crops, out)
        elif step == "proposal":
            step_proposal(crops, out)
        elif step == "borders":
            step_borders(crops, out)
        elif step == "artifacts":
            step_artifacts(crops, out, args.suffix)
        elif step == "log":
            step_log(crops, args.root, out)
        elif step == "clean":
            step_clean(crops, out)


if __name__ == "__main__":
    main()
