"""Find a shape rule for the border between merged IHCs, on the corrected PELCOfHC row-quality crops.

IHC_v11b often gets the outer surface of two touching cells right but gives them one label. Where the two cells
meet, the outer surface of the union has a concave crease (a groove). The script tests whether the true border
starts at this groove, and whether a border fitted to the groove beats the cut of `correct_ihc_row`.

Cases:
- real: a group of IHC_v11b labels and corrected cells that overlap by >= 15% of either, with >= 2 corrected
  cells and a changed partition. The mask is the union of the IHC_v11b labels; the truth is the corrected cells.
- synthetic: two touching IHC_v11b cells that the correction kept (IoU >= 0.95 both). The mask is their union;
  the truth is the border of the network.

The rule is found on the rule animals and tested on the test animals.

Usage (in this order; `test` reads `frozen.json`, the parameters chosen by hand from the grids):
    python split_borders.py --stage cases
    python split_borders.py --stage premise
    python split_borders.py --stage grid      # then grid2 and grid3
    python split_borders.py --stage test --set rule
    python split_borders.py --stage test --set test
    python split_borders.py --stage proposals
    python split_borders.py --stage pieces
    python split_borders.py --stage remnants
"""
import argparse
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage

from flamingo_tools.annotation import borders
from flamingo_tools.annotation.borders import interface, refine_partition
from flamingo_tools.annotation.ids import IdMap, compact
from flamingo_tools.annotation.issues import annotation_row_path, cell_voxels
from flamingo_tools.postprocessing.ihc_morphology import (
    correct_ihc_row, foot_points, ihc_row_reference, row_frame, extent_valley,
)

ROOT = os.path.expanduser("~/Documents/lightsheet-cochlea/ihc_annotations")
OUTPUT = os.path.join(ROOT, "split_borders")
VOXEL_SIZE = 0.38
# Martin revisits this crop.
EXCLUDE = {"M-AMD-N140-L_crop_0688-1227-0948"}
RULE_ANIMALS = ("N140", "N142")
TEST_ANIMALS = ("N75",)
# The reference of a crop: Martin's hand edits first, then the cleaned copy, then the tool output.
FINAL_SUFFIXES = ("_clean_final", "_edit", "_clean", "")
LINK_FRACTION = 0.15
MATCH_IOU = 0.95
MIN_CELL_SIZE = 5000
MIN_CONTACT = 100
PAD = 12
FACES = ndimage.generate_binary_structure(3, 1)


def crops():
    """(cochlea, crop, base path, reference path) of each corrected crop."""
    result = []
    for base_path in sorted(glob.glob(os.path.join(ROOT, "M_AMD_*", "*_IHC-v11b.tif"))):
        crop = os.path.basename(base_path)[:-len("_IHC-v11b.tif")]
        if crop in EXCLUDE:
            continue
        folder = os.path.dirname(base_path)
        for suffix in FINAL_SUFFIXES:
            path = os.path.join(folder, f"{crop}_Vglut3_annotations{suffix}.tif")
            if os.path.exists(path):
                result.append((os.path.basename(folder), crop, base_path, path))
                break
    return result


def animal_set(cochlea):
    animal = cochlea.split("_")[2]
    if animal in RULE_ANIMALS:
        return "rule"
    if animal in TEST_ANIMALS:
        return "test"
    raise ValueError(cochlea)


# Groups and pairs.


def overlaps(base, ref):
    """The overlap (voxels) of each pair of base and reference labels, and the label sizes."""
    both = (base > 0) & (ref > 0)
    key = base[both].astype("int64") * (int(ref.max()) + 1) + ref[both]
    keys, counts = np.unique(key, return_counts=True)
    pairs = np.stack([keys // (int(ref.max()) + 1), keys % (int(ref.max()) + 1)], axis=1)
    base_size = np.bincount(base.ravel())
    ref_size = np.bincount(ref.ravel())
    return pairs, counts, base_size, ref_size


def groups_of(pairs, counts, base_size, ref_size):
    """The groups of base and reference labels that overlap by >= LINK_FRACTION of either label."""
    parent = {}

    def root(node):
        while parent.setdefault(node, node) != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for (b, r), n in zip(pairs, counts):
        root(("b", int(b)))
        root(("r", int(r)))
        if n >= LINK_FRACTION * base_size[b] or n >= LINK_FRACTION * ref_size[r]:
            parent[root(("b", int(b)))] = root(("r", int(r)))
    groups = {}
    for node in list(parent):
        groups.setdefault(root(node), []).append(node)
    return [
        (sorted(i for kind, i in nodes if kind == "b"), sorted(i for kind, i in nodes if kind == "r"))
        for nodes in groups.values()
    ]


def touching_pairs(labels):
    """The touching label pairs (a < b) and the number of face contacts."""
    contacts = {}
    for axis in range(3):
        a = np.moveaxis(labels, axis, 0)
        first, second = a[:-1].ravel(), a[1:].ravel()
        touch = (first > 0) & (second > 0) & (first != second)
        pair = np.sort(np.stack([first[touch], second[touch]], axis=1), axis=1)
        keys, counts = np.unique(pair, axis=0, return_counts=True)
        for (i, j), n in zip(keys.tolist(), counts.tolist()):
            contacts[(i, j)] = contacts.get((i, j), 0) + n
    return contacts


def best_iou(pairs, counts, base_size, ref_size):
    """The best IoU and the matching reference label of each base label."""
    result = {}
    for (b, r), n in zip(pairs, counts):
        iou = n / (base_size[b] + ref_size[r] - n)
        if iou > result.get(int(b), (0.0, 0))[0]:
            result[int(b)] = (float(iou), int(r))
    return result


# The baseline cut along the path.


def path_cut(voxels, points, axes, k):
    """Split voxels into k cells along the row path, at the necks of the column length.

    The rule of `correct_ihc_row` for a cell without tips: the borders are at the valleys of the column length
    within a quarter cell of the equal-size positions, else at the window middle.
    """
    index, _, height = foot_points(voxels.astype(float), points, axes)
    start = index.min()
    index = index - start
    top, bottom = np.full(index.max() + 1, -np.inf), np.full(index.max() + 1, np.inf)
    np.maximum.at(top, index, height)
    np.minimum.at(bottom, index, height)
    extent = ndimage.gaussian_filter1d(np.where(np.isfinite(top), top - bottom, 0.0), 1.0)
    cumulative = np.cumsum(np.bincount(index, minlength=len(extent)))
    fractions = (np.arange(1, k)[:, None] + np.array([-0.25, 0.25])) / k
    windows = np.searchsorted(cumulative, cumulative[-1] * fractions)
    bounds = [v if (v := extent_valley(extent, lo, hi)) is not None else (lo + hi) // 2 for lo, hi in windows]
    return np.searchsorted(sorted(bounds), index, side="right") + 1


# Case extraction.


def _box(mask, shape, pad):
    voxels = np.argwhere(mask)
    low, high = voxels.min(axis=0) - pad, voxels.max(axis=0) + pad + 1
    box = tuple(slice(max(0, lo), min(size, hi)) for lo, hi, size in zip(low, high, shape))
    faces = [box[a].start == 0 for a in range(3)] + [box[a].stop == shape[a] for a in range(3)]
    return box, faces


def _parts(values, ids):
    """Part indices 1..n of the label values, in the order of `ids`; 0 for other values."""
    table = np.zeros(int(max(values.max(), max(ids))) + 1, dtype="uint8")
    table[list(ids)] = np.arange(1, len(ids) + 1)
    return table[values]


def extract_crop(args):
    cochlea, crop, base_path, ref_path = args
    base, base_ids = compact(tifffile.imread(base_path))
    ref, ref_ids = compact(tifffile.imread(ref_path))
    coords = cell_voxels(base)
    path = annotation_row_path(base, coords, VOXEL_SIZE)
    reference = ihc_row_reference([base], path, VOXEL_SIZE)
    _, _, points, axes = row_frame(base, path, reference, VOXEL_SIZE)
    corrected, _, _ = correct_ihc_row(base, path, reference, VOXEL_SIZE)

    pairs, counts, base_size, ref_size = overlaps(base, ref)
    matches = best_iou(pairs, counts, base_size, ref_size)
    cases, arrays = [], {}

    def add(kind, base_group, ref_group, gt_ids, gt_source):
        mask = np.isin(base, base_group)
        box, faces = _box(mask, base.shape, PAD)
        u = mask[box]
        gt = _parts(gt_source[box], gt_ids) * u
        voxels = np.argwhere(u) + np.array([sl.start for sl in box])
        b0k = np.zeros(u.shape, dtype="uint8")
        b0k[u] = path_cut(voxels, points, axes, len(gt_ids))
        local = corrected[box] * u
        ids, sizes = np.unique(local[u], return_counts=True)
        ids, sizes = ids[ids > 0], sizes[ids > 0]
        b0 = _parts(local, ids[np.argsort(-sizes)].tolist()) * u
        name = f"{crop}:{kind}:{'-'.join(str(int(base_ids[i])) for i in base_group)}"
        cases.append({
            "case": name, "cochlea": cochlea, "crop": crop, "set": animal_set(cochlea), "kind": kind,
            "base_ids": [int(base_ids[i]) for i in base_group], "ref_ids": [int(ref_ids[i]) for i in ref_group],
            "k": len(gt_ids), "k_b0": int(len(ids)), "n_voxels": int(u.sum()),
            "start": [int(sl.start) for sl in box], "crop_faces": [bool(f) for f in faces],
        })
        arrays[name] = {"u": u, "gt": gt, "b0k": b0k, "b0": b0}

    changed_base = set()
    for base_group, ref_group in groups_of(pairs, counts, base_size, ref_size):
        if not base_group or len(ref_group) < 2:
            continue
        same = len(base_group) == len(ref_group) and all(
            matches.get(b, (0, 0))[0] >= 0.9 for b in base_group)
        if same:
            continue
        changed_base |= set(base_group)
        # Only the reference cells with most of their voxels in the mask are parts.
        mask = np.isin(base, base_group)
        inside = ndimage.sum_labels(mask, ref, ref_group)
        parts = [r for r, n in zip(ref_group, inside) if n >= 0.5 * ref_size[r] and n >= 2000]
        if len(parts) >= 2:
            add("real", base_group, parts, parts, ref)

    good = {b for b, (iou, _) in matches.items() if iou >= MATCH_IOU and base_size[b] >= MIN_CELL_SIZE}
    for (a, b), n in sorted(touching_pairs(base).items()):
        if n >= MIN_CONTACT and a in good and b in good and not {a, b} & changed_base:
            add("synthetic", [a, b], [matches[a][1], matches[b][1]], [a, b], base)
    return cases, arrays


def stage_cases(workers):
    os.makedirs(os.path.join(OUTPUT, "cases"), exist_ok=True)
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for (cochlea, crop, _, ref_path), (cases, arrays) in zip(crops(), pool.map(extract_crop, crops())):
            np.savez_compressed(os.path.join(OUTPUT, "cases", f"{crop}.npz"),
                                **{f"{name}|{key}": value for name, data in arrays.items()
                                   for key, value in data.items()})
            for case in cases:
                case["reference"] = os.path.basename(ref_path)
            rows.extend(cases)
            print(crop, sum(c["kind"] == "real" for c in cases), sum(c["kind"] == "synthetic" for c in cases),
                  flush=True)
    with open(os.path.join(OUTPUT, "cases.json"), "w") as f:
        json.dump(rows, f, indent=1)
    table = pd.DataFrame(rows)
    print(table.groupby(["set", "kind"]).agg(n=("case", "size"), parts=("k", "sum")))


def load_cases(kind=None, subset=None, crop=None):
    with open(os.path.join(OUTPUT, "cases.json")) as f:
        cases = json.load(f)
    cases = [c for c in cases if (kind is None or c["kind"] == kind) and (subset is None or c["set"] == subset)
             and (crop is None or c["crop"] == crop)]
    by_crop = {}
    for case in cases:
        by_crop.setdefault(case["crop"], []).append(case)
    for crop, crop_cases in by_crop.items():
        with np.load(os.path.join(OUTPUT, "cases", f"{crop}.npz")) as data:
            for case in crop_cases:
                case.update({key: data[f"{case['case']}|{key}"] for key in ("u", "gt", "b0k", "b0")})
    return cases


# Shape cues and split methods: `flamingo_tools.annotation.borders`, with the parameter names of the grids.


def concavity(u, crop_faces, sigma):
    return borders.concavity(u, VOXEL_SIZE, sigma, crop_faces)


def groove_depth(u, crop_faces, radius, pad=12):
    """The depth in um of the groove next to each voxel; the groove is the closing (ball of `radius` um) minus u."""
    r = radius / VOXEL_SIZE
    padded = borders._padded(u, crop_faces, pad)
    dilated = ndimage.distance_transform_edt(~padded) <= r
    closed = (ndimage.distance_transform_edt(dilated) > r) | padded
    depth = np.where(closed & ~padded, ndimage.distance_transform_edt(closed), 0.0)
    return ndimage.maximum_filter(depth, footprint=FACES)[(slice(pad, -pad),) * 3] * VOXEL_SIZE


def premise_case(case):
    """How well the groove depth and the concavity separate the rim of the true border from the other surface."""
    from sklearn.metrics import roc_auc_score

    u, faces = case["u"], case["crop_faces"]
    surface = borders.surface(u)
    rim = surface & ndimage.binary_dilation(interface(case["gt"]), FACES)
    rest = surface & ~rim
    if rim.sum() < 10:
        return None
    truth = np.r_[np.ones(rim.sum()), np.zeros(rest.sum())]
    row = {"case": case["case"], "kind": case["kind"], "n_rim": int(rim.sum()), "n_surface": int(surface.sum())}
    for radius in (1.5, 2.0, 3.0):
        depth = groove_depth(u, faces, radius)
        row[f"auc_groove_{radius}"] = roc_auc_score(truth, np.r_[depth[rim], depth[rest]])
        row[f"rim_on_groove_{radius}"] = float((depth[rim] >= 0.3).mean())
        row[f"surface_on_groove_{radius}"] = float((depth[rest] >= 0.3).mean())
    for sigma in (1.0, 2.0):
        concave = concavity(u, faces, sigma)
        row[f"auc_concavity_{sigma}"] = roc_auc_score(truth, np.r_[concave[rim], concave[rest]])
    return row


def stage_premise(workers):
    """The premise on the rule set: the true border meets the surface in a crease (groove, concavity)."""
    cases = load_cases(subset="rule")
    with ProcessPoolExecutor(workers) as pool:
        rows = [row for row in pool.map(premise_case, cases, chunksize=4) if row is not None]
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUTPUT, "premise_rule.tsv"), sep="\t", index=False)
    print(table.groupby("kind").agg(n=("case", "size")).join(
        table.groupby("kind")[[c for c in table.columns if c.startswith(("auc", "rim", "surface_on"))]].median()
    ).round(2).T.to_string())


def crease_split(u, parts, concave, params):
    """`borders.crease_parts` with h = min_concavity, D = rim_distance, R = reach, lam = prior."""
    model = {"plane": "plane", "quad": "quadratic"}[params["model"]]
    return borders.crease_parts(u, parts, concave, VOXEL_SIZE, params["h"], params["D"], params["R"], params["lam"],
                                params["min_rim"], model)


def mixture_split(u, parts):
    return borders.mixture_parts(u, parts)


# Metrics.


def evaluate(pred, gt):
    """Compare a partition with the truth inside the voxels that have a true part.

    Returns: voxel accuracy, smallest part IoU, the mean and the 90th percentile of the symmetric distance (um)
    between the predicted and the true borders, and the errors on the edit slices (z planes 2 um apart).
    """
    from scipy.optimize import linear_sum_assignment

    valid = gt > 0
    k_gt, k_pred = int(gt.max()), int(pred.max())
    if k_pred == 0:
        return {"accuracy": 0.0, "min_iou": 0.0, "border": np.nan, "border_p90": np.nan,
                "slice_errors": int(valid.sum())}
    key = gt[valid].astype(int) * (k_pred + 1) + pred[valid]
    joint = np.bincount(key, minlength=(k_gt + 1) * (k_pred + 1)).reshape(k_gt + 1, k_pred + 1)
    inter = joint[1:, :]
    size_gt, size_pred = inter.sum(axis=1), np.bincount(pred[valid], minlength=k_pred + 1)
    iou = inter[:, 1:] / (size_gt[:, None] + size_pred[None, 1:] - inter[:, 1:])
    rows, cols = linear_sum_assignment(-iou)
    table = np.zeros(k_pred + 1, dtype="uint8")
    table[cols + 1] = rows + 1
    relabeled = np.where(valid, table[pred], 0)
    ious = np.zeros(k_gt)
    ious[rows] = iou[rows, cols]
    true_border, pred_border = interface(gt), interface(relabeled)
    record = {"accuracy": float((relabeled[valid] == gt[valid]).mean()), "min_iou": float(ious.min())}
    if pred_border.any():
        d_pred = ndimage.distance_transform_edt(~true_border)[pred_border]
        d_true = ndimage.distance_transform_edt(~pred_border)[true_border]
        record["border"] = float((d_pred.mean() + d_true.mean()) / 2 * VOXEL_SIZE)
        record["border_p90"] = float(np.percentile(np.concatenate([d_pred, d_true]), 90) * VOXEL_SIZE)
    else:
        record["border"], record["border_p90"] = np.nan, np.nan
    z = np.flatnonzero(valid.any(axis=(1, 2)))
    planes = np.arange(z[0] + 1, z[-1] + 1, round(2.0 / VOXEL_SIZE))
    record["slice_errors"] = int((relabeled[planes] != gt[planes])[valid[planes]].sum())
    return record


# Stages.

SIGMAS = (1.5, 2.0, 3.0)
GRID = [{"sigma": sigma, "h": h, "D": d, "model": model, "R": 6.0, "lam": 0.3, "min_rim": 20}
        for sigma in SIGMAS for h in (0.05, 0.1, 0.2) for d in (2.0, 3.0, 4.5) for model in ("plane", "quad")]


# The second grid at the best first-grid point (combined rank of the mean border distance over the real and the
# synthetic rule cases).
GRID2 = [{"sigma": 1.5, "h": 0.2, "D": 3.0, "model": "plane", "R": r, "lam": lam, "min_rim": 20}
         for r in (4.0, 6.0, 9.0) for lam in (0.1, 0.3, 1.0)]
# lam 0.1 was best at the edge of the second grid.
GRID3 = [{"sigma": 1.5, "h": 0.2, "D": 3.0, "model": "plane", "R": 4.0, "lam": lam, "min_rim": 20}
         for lam in (0.0, 0.01, 0.03, 0.1)]


def _name(params):
    return ",".join(f"{key}={params[key]}" for key in ("sigma", "h", "D", "model", "R", "lam"))


def run_case(case, grid, starts=("b0k", "m2")):
    """The metrics of the baselines and of the crease split with each parameter set, for one case."""
    u, gt = case["u"], case["gt"]
    base = {"case": case["case"], "kind": case["kind"], "set": case["set"], "k": case["k"], "k_b0": case["k_b0"]}
    rows = [{**base, "method": "b0k", **evaluate(case["b0k"], gt)}]
    if case["kind"] == "real":
        rows.append({**base, "method": "b0", **evaluate(case["b0"], gt)})
    start = {"b0k": case["b0k"], "m2": mixture_split(u, case["b0k"])}
    rows.append({**base, "method": "m2", **evaluate(start["m2"], gt)})
    concave = {}
    for params in grid:
        if params["sigma"] not in concave:
            concave[params["sigma"]] = concavity(u, case["crop_faces"], params["sigma"])
        for name in starts:
            pred = crease_split(u, start[name], concave[params["sigma"]], params)
            rows.append({**base, "method": f"m1_{name}", "params": _name(params), **evaluate(pred, gt)})
    return rows


def _run_cases(cases, grid, workers):
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(run_case, case, grid) for case in cases]
        for index, future in enumerate(futures):
            rows.extend(future.result())
            if index % 50 == 0:
                print(f"{index + 1}/{len(futures)}", flush=True)
    return pd.DataFrame(rows)


def summarize(table):
    table = table.assign(params=table["params"].fillna(""), iou08=table["min_iou"] >= 0.8)
    return table.groupby(["kind", "method", "params"]).agg(
        n=("case", "size"), border_mean=("border", "mean"), border_median=("border", "median"),
        p90_mean=("border_p90", "mean"), accuracy=("accuracy", "mean"), iou08=("iou08", "mean"),
        slice_errors=("slice_errors", "mean"),
    ).reset_index()


def stage_grid(workers, grid=GRID, name="grid"):
    table = _run_cases(load_cases(subset="rule"), grid, workers)
    table.to_csv(os.path.join(OUTPUT, f"{name}_rule.tsv"), sep="\t", index=False)
    summary = summarize(table)
    summary.to_csv(os.path.join(OUTPUT, f"{name}_rule_summary.tsv"), sep="\t", index=False)
    for kind in ("real", "synthetic"):
        part = summary[summary["kind"] == kind].sort_values("border_mean")
        print(kind)
        print(part.head(12).round(3).to_string(index=False))
        print(part[part["params"] == ""].round(3).to_string(index=False))


def _face_contact(box, shape):
    return any(sl.start == 0 for sl in box) or any(sl.stop == n for sl, n in zip(box, shape))


def label_pieces(labels, min_size=1):
    """One row per face-connected piece of a label besides its largest piece."""
    rows = []
    for label_id, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        pieces, n_pieces = ndimage.label(labels[box] == label_id, FACES)
        if n_pieces < 2:
            continue
        sizes = np.bincount(pieces.ravel())
        sizes[0] = 0
        for piece_id, piece_box in enumerate(ndimage.find_objects(pieces), start=1):
            if piece_id == np.argmax(sizes) or sizes[piece_id] < min_size:
                continue
            piece = pieces == piece_id
            shell = ndimage.binary_dilation(piece, FACES) & ~piece
            values, counts = np.unique(labels[box][shell], return_counts=True)
            contact = {int(v): int(c) for v, c in zip(values, counts) if v != label_id}
            global_box = tuple(slice(b.start + p.start, b.start + p.stop) for b, p in zip(box, piece_box))
            rows.append({"label_id": label_id, "n_voxels": int(sizes[piece_id]), "largest": int(sizes.max()),
                         "crop_face": _face_contact(global_box, labels.shape),
                         "cell_contact": sum(c for v, c in contact.items() if v > 0),
                         "background_contact": contact.get(0, 0)})
    return rows


def pieces_of_crop(args):
    cochlea, crop, base_path, ref_path = args
    rows = []
    for source, path in (("input", base_path), ("final", ref_path)):
        labels, original = compact(tifffile.imread(path))
        for row in label_pieces(labels):
            rows.append({"cochlea": cochlea, "crop": crop, "source": source, "file": os.path.basename(path),
                         **row, "label_id": int(original[row["label_id"]])})
    return rows


def stage_pieces(workers):
    """The isolated pieces of the labels, in the IHC_v11b input and in the final annotation of each crop."""
    with ProcessPoolExecutor(workers) as pool:
        rows = [row for crop_rows in pool.map(pieces_of_crop, crops()) for row in crop_rows]
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUTPUT, "pieces.tsv"), sep="\t", index=False)
    table["size_class"] = pd.cut(table["n_voxels"], [0, 10, 100, 1000, np.inf],
                                 labels=["<10", "10-99", "100-999", ">=1000"])
    print(table.groupby(["source", "size_class"], observed=False).agg(
        n=("n_voxels", "size"), crop_face=("crop_face", "sum")).to_string())
    print(table[table["n_voxels"] >= 100].to_string(index=False))


def visit_pieces(labels, roi, region, ids):
    """The separate pieces (26-connected, not the largest) in the crop of the labels `ids`, with `region` at `roi`."""
    labels = labels.copy()
    labels[roi] = region
    rows = []
    for label_id in ids:
        mask = labels == label_id
        if not mask.any():
            continue
        box = ndimage.find_objects(mask.astype("uint8"))[0]
        pieces, n_pieces = ndimage.label(mask[box], np.ones((3, 3, 3), dtype=bool))
        if n_pieces < 2:
            continue
        sizes = np.bincount(pieces.ravel())
        sizes[0] = 0
        for piece_id, piece_box in enumerate(ndimage.find_objects(pieces), start=1):
            if piece_id == np.argmax(sizes):
                continue
            global_box = tuple(slice(b.start + q.start, b.start + q.stop) for b, q in zip(box, piece_box))
            inside = all(q.start >= r.start and q.stop <= r.stop for q, r in zip(global_box, roi))
            rows.append({"label": int(label_id), "n_voxels": int(sizes[piece_id]), "in_region": inside,
                         "crop_face": _face_contact(global_box, labels.shape)})
    return rows


def replay_remnants(folder):
    """Replay a session with the current code and record each remnant piece that `clean_remnants` reassigns."""
    import replay_session

    with open(os.path.join(folder, "state.json")) as f:
        state = json.load(f)
    base = replay_session.session_base(folder, state)
    from flamingo_tools.annotation.session import Session, array_sha1

    session = Session.open(folder, array_sha1(base))
    visits = [entry for entry in state["patches"] if entry["action"] in ("next", "accept")]
    records, calls, visit_rows = [], [], []
    clean = replay_session.clean_remnants

    def recording(labels, roi, result, editable, split_size=1000, boxes=None):
        cleaned = clean(labels, roi, result, editable, split_size, boxes)
        entry = visits[len(calls)]
        calls.append(1)
        ids = [int(i) for i in np.unique(result[result != labels[roi]]) if i > 0]
        ids = sorted(set(ids) | {int(i) for i in np.unique(labels[roi][result != labels[roi]]) if i > 0})
        for stage, region in (("without", result), ("with", cleaned)):
            for row in visit_pieces(labels, roi, region, ids):
                visit_rows.append({"patch": entry["patch"], "item": entry["item"], "cleanup": stage, **row,
                                   "editable": row["label"] in set(editable)})
        changed = cleaned != result
        pieces, n_pieces = ndimage.label(changed, np.ones((3, 3, 3), dtype=bool))
        for piece_id, box in enumerate(ndimage.find_objects(pieces), start=1):
            piece = pieces[box] == piece_id
            global_box = tuple(slice(r.start + b.start, r.start + b.stop) for r, b in zip(roi, box))
            z = np.flatnonzero(piece.any(axis=(1, 2))) + global_box[0].start
            records.append({
                "patch": entry["patch"], "item": entry["item"], "n_voxels": int(piece.sum()),
                "old": int(np.bincount(result[box][piece]).argmax()),
                "new": int(np.bincount(cleaned[box][piece]).argmax()),
                "z_min": int(z.min()), "z_max": int(z.max()), "on_slice": bool(np.isin(z, entry["slices"]).any()),
                "crop_face": _face_contact(global_box, labels.shape),
            })
        return cleaned

    replay_session.clean_remnants = recording
    try:
        labels, stored, original = replay_session.replay(base, session)
    finally:
        replay_session.clean_remnants = clean
    id_map = IdMap(original)
    for record in records:
        record["old"], record["new"] = id_map.file_id(record["old"]), id_map.file_id(record["new"])
    for row in visit_rows:
        row["label"] = id_map.file_id(row["label"])
    return records, visit_rows, int((labels != stored).sum())


def _remnant_job(folder):
    crop = os.path.basename(folder)[:-len("_Vglut3_session")]
    records, visit_rows, n_diff = replay_remnants(folder)
    return crop, records, visit_rows, n_diff


def stage_remnants(workers):
    """Replay all sessions and list the remnant pieces that the current code gives to a neighbour."""
    folders = sorted(glob.glob(os.path.join(ROOT, "M_AMD_*", "*_session")))
    rows, summary, pieces = [], [], []
    with ProcessPoolExecutor(workers) as pool:
        for crop, records, visit_rows, n_diff in pool.map(_remnant_job, folders):
            rows.extend({"crop": crop, **record} for record in records)
            pieces.extend({"crop": crop, **row} for row in visit_rows)
            summary.append({"crop": crop, "remnants": len(records), "voxels": sum(r["n_voxels"] for r in records),
                            "replay_differs": n_diff})
            print(crop, len(records), n_diff, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUTPUT, "remnants.tsv"), sep="\t", index=False)
    pieces = pd.DataFrame(pieces)
    pieces.to_csv(os.path.join(OUTPUT, "visit_pieces.tsv"), sep="\t", index=False)
    pieces["size"] = pd.cut(pieces["n_voxels"], [0, 49, 999, np.inf], labels=["<50", "50-999", ">=1000"])
    print(pieces.groupby(["cleanup", "in_region", "size"], observed=True).size().unstack().to_string())
    pd.DataFrame(summary).to_csv(os.path.join(OUTPUT, "remnants_summary.tsv"), sep="\t", index=False)
    table = pd.DataFrame(rows)
    print(pd.DataFrame(summary).to_string(index=False))
    if len(table):
        print(table[table["n_voxels"] >= 100].to_string(index=False))


def bootstrap_gain(gain, n=10000, seed=0):
    """The mean of the per-case gains and its 95% bootstrap interval (cases resampled)."""
    gain = np.asarray(gain, dtype=float)
    gain = gain[np.isfinite(gain)]
    means = np.random.default_rng(seed).choice(gain, (n, len(gain))).mean(axis=1)
    return float(gain.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run_frozen(case, params):
    """The baselines and the frozen rule, from the path cut with the true count and from the row correction."""
    u, gt = case["u"], case["gt"]
    base = {"case": case["case"], "kind": case["kind"], "set": case["set"], "k": case["k"], "k_b0": case["k_b0"]}
    concave = concavity(u, case["crop_faces"], params["sigma"])
    starts = {"b0k": case["b0k"]}
    if case["kind"] == "real" and case["k_b0"] >= 2:
        starts["b0"] = case["b0"]
    rows = []
    for name, start in starts.items():
        mixed = mixture_split(u, start)
        rows += [
            {**base, "start": name, "method": "baseline", **evaluate(start, gt)},
            {**base, "start": name, "method": "mixture", **evaluate(mixed, gt)},
            {**base, "start": name, "method": "crease", **evaluate(crease_split(u, start, concave, params), gt)},
            {**base, "start": name, "method": "mixture+crease",
             **evaluate(crease_split(u, mixed, concave, params), gt)},
        ]
    return rows


def stage_test(workers, subset):
    with open(os.path.join(OUTPUT, "frozen.json")) as f:
        params = json.load(f)
    cases = load_cases(subset=subset)
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for case_rows in pool.map(run_frozen, cases, [params] * len(cases)):
            rows.extend(case_rows)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUTPUT, f"frozen_{subset}.tsv"), sep="\t", index=False)
    table["iou08"] = table["min_iou"] >= 0.8
    print(f"Frozen rule {params} on the {subset} set")
    print(table.groupby(["kind", "start", "method"]).agg(
        n=("case", "size"), border_mean=("border", "mean"), border_median=("border", "median"),
        p90=("border_p90", "mean"), accuracy=("accuracy", "mean"), iou08=("iou08", "mean"),
        slice_errors=("slice_errors", "mean")).round(3).to_string())
    for (kind, start), part in table.groupby(["kind", "start"]):
        wide = part.pivot(index="case", columns="method", values="border")
        for method in ("mixture", "crease", "mixture+crease"):
            mean, low, high = bootstrap_gain(wide["baseline"] - wide[method])
            better = float((wide[method] < wide["baseline"]).mean())
            print(f"{kind} {start} {method}: border gain {mean:.3f} um (95% CI {low:.3f}..{high:.3f}), "
                  f"better in {better:.0%} of {len(wide)}")


def proposals_of_crop(args):
    """The row correction of a crop as the tool proposes it, without and with the refined borders."""
    (cochlea, crop, base_path, _), cases = args
    base, _ = compact(tifffile.imread(base_path))
    coords = cell_voxels(base)
    path = annotation_row_path(base, coords, VOXEL_SIZE)
    reference = ihc_row_reference([base], path, VOXEL_SIZE)
    corrected, report, _ = correct_ihc_row(base, path, reference, VOXEL_SIZE)
    changed = report.loc[report["action"].isin(["split", "merge", "repartition", "remove"]), "label_id"]
    changed = [int(i) for i in changed if int(i) in coords]
    refined = refine_partition(base, corrected, changed, VOXEL_SIZE)
    rows = []
    for case in cases:
        box = tuple(slice(s, s + n) for s, n in zip(case["start"], case["u"].shape))
        for name, labels in (("row correction", corrected), ("refined", refined)):
            local = labels[box] * case["u"]
            ids, sizes = np.unique(local[case["u"]], return_counts=True)
            ids = ids[ids > 0]
            parts = _parts(local, ids.tolist()) * case["u"] if len(ids) else np.zeros_like(case["gt"])
            rows.append({"case": case["case"], "set": case["set"], "k": case["k"], "k_proposed": len(ids),
                         "proposal": name, **evaluate(parts, case["gt"])})
    return rows


def stage_proposals(workers):
    """The proposals of the tool code (`issues.ihc_findings`: correct_ihc_row, then refine_partition) per real case."""
    cases = load_cases(kind="real")
    by_crop = {}
    for case in cases:
        by_crop.setdefault(case["crop"], []).append(case)
    jobs = [(entry, by_crop[entry[1]]) for entry in crops() if entry[1] in by_crop]
    with ProcessPoolExecutor(workers) as pool:
        rows = [row for crop_rows in pool.map(proposals_of_crop, jobs) for row in crop_rows]
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUTPUT, "proposals.tsv"), sep="\t", index=False)
    table["iou08"] = table["min_iou"] >= 0.8
    print(table.groupby(["set", "proposal"]).agg(
        n=("case", "size"), border_mean=("border", "mean"), border_median=("border", "median"),
        accuracy=("accuracy", "mean"), iou08=("iou08", "mean"), slice_errors=("slice_errors", "mean")
    ).round(3).to_string())
    for subset, part in table.groupby("set"):
        wide = part.pivot(index="case", columns="proposal", values="border")
        gain = (wide["row correction"] - wide["refined"]).dropna()
        mean, low, high = bootstrap_gain(gain)
        print(f"{subset}: {len(gain)} cases with a border in both, row correction "
              f"{wide.loc[gain.index, 'row correction'].mean():.3f} um, refined "
              f"{wide.loc[gain.index, 'refined'].mean():.3f} um, gain {mean:.3f} um (95% CI {low:.3f}..{high:.3f}), "
              f"better / worse by > 0.05 um: {(gain > 0.05).sum()} / {(gain < -0.05).sum()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True,
                        choices=["cases", "premise", "grid", "grid2", "grid3", "test", "proposals", "pieces",
                                 "remnants"])
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--set", default="test", choices=["rule", "test"], help="The case set of the stage test.")
    args = parser.parse_args()
    if args.stage == "cases":
        stage_cases(args.workers)
    elif args.stage == "premise":
        stage_premise(args.workers)
    elif args.stage == "grid":
        stage_grid(args.workers)
    elif args.stage == "grid2":
        stage_grid(args.workers, GRID2, "grid2")
    elif args.stage == "grid3":
        stage_grid(args.workers, GRID3, "grid3")
    elif args.stage == "test":
        stage_test(args.workers, args.set)
    elif args.stage == "proposals":
        stage_proposals(args.workers)
    elif args.stage == "pieces":
        stage_pieces(args.workers)
    elif args.stage == "remnants":
        stage_remnants(args.workers)


if __name__ == "__main__":
    main()
