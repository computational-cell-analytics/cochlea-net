"""The frozen test T of C1 on the IHC evaluation planes (README, "Step 6").

The data are the 12 consensus planes of scripts/validation/IHCs/run_evaluation.py, in the test cochleae
M_LR_000226/227 (2 animals). The planes are scored like run_evaluation.py: all consensus rows, matching tolerance
MATCHING_TOLERANCE pixels. The variants are the base row (C0, `common.production_row`) and C1 (the local version
<base>_pp1 of `apply_version.py`).

The rule (`decide`, frozen 2026-12-09):
- unit: the plane; 2 animals, so no animal CI;
- primary: the pooled F1 at the plane points (summed TP/FP/FN), C1 - C0;
- model misses: points without a C0 row object within the matching tolerance; C1 cannot reach them;
- adjusted count bias: sum(n_objects - (n_points - misses_C0)) / sum(n_points - misses_C0);
- T passes if the F1 delta is > 0, |adjusted bias C1| <= |adjusted bias C0| + endpoints.MARGIN['abs_bias'], and the
  F1 of no cochlea (pooled over its planes) drops by more than -endpoints.MARGIN['f1'].
Amendment (Martin, 2026-12-09, after the first result): the rule decides on the 'amended' measure, in which an
unmatched object below ARTIFACT_SIZE pixels in the plane is an artifact. The 'frozen' measure stays in the record.

Steps:
- planes: C0 and C1 in the planes. Two gates stop the step: C0 must give the published key of the base in
  IHC_3D.json (--key), and the C1 planes from the patches must equal the planes of the local version.
- decide: the rule, and the description (plane bootstrap, sign test, overlap sensitivity).
- key: the C1 scores as the key <key>_pp1 of IHC_3D.json.
"""
import argparse
import json
import os
from glob import glob

import numpy as np
import pandas as pd
import tifffile
import zarr
from scipy.ndimage import center_of_mass, distance_transform_edt
from scipy.spatial import cKDTree
from scipy.stats import binomtest
from skimage.segmentation import relabel_sequential

from flamingo_tools.json_utils import check_new_key, update_json
from flamingo_tools.postprocessing.cochlea_mapping import arc_length
from flamingo_tools.postprocessing.ihc_cochlea_correction import apply_patches, pyramid_scales
from flamingo_tools.validation import (
    compute_matches_for_annotated_slice, compute_scores_from_counts, parse_annotation_path,
)

import version_source as vs
from common import (
    N_BOOTSTRAP, REPOSITORY, RESULTS, SPLIT_FILE, SUFFIX, TEST_COCHLEAE, VOXEL_SIZE, production_row, read_volume,
    version_name, write_results,
)
from correct_cochlea import load_correction, row_components
from endpoints import MARGIN
from export_evaluation_data import ALIASES

ANNOTATIONS = os.path.expanduser(
    "~/Documents/lightsheet-cochlea/final_submission/evaluation_data_standardized/IHC_evaluation/consensus")
ACCURACY = os.path.join(REPOSITORY, "reproducibility", "model_accuracy", "IHC_3D.json")
MATCHING_TOLERANCE = 5
COCHLEAE = sorted(TEST_COCHLEAE)
# Amendment (Martin, 2026-12-09, after the first T result): an object with fewer pixels in the plane that matches no
# point is an artifact, not an FP. The plane only cuts the end of such an object: labels 704 and 705 of
# M_LR_000227_R z1178 have 4 and 12 pixels in the plane and 19,480 and 26,043 voxels in 3D. The unmatched objects of
# T have 2-49 or 75 and more pixels (median object about 760 pixels). Matched small objects stay: 7 objects below 50
# pixels match a point.
ARTIFACT_SIZE = 50
MEASURES = ("frozen", "amended")


def results_name(base, name):
    return f"T_{version_name(base)}_{name}.tsv"


# Planes.

def evaluation_planes(folder=ANNOTATIONS):
    """The annotated planes, with the original name of run_evaluation.py, the cochlea and the plane index."""
    original = {alias: cochlea_id for cochlea_id, alias in ALIASES.items()}
    planes = []
    for path in sorted(glob(os.path.join(folder, "*.csv"))):
        stem = os.path.splitext(os.path.basename(path))[0]
        alias, rest = stem[:5], stem[6:]
        name = f"{original[alias]}_{rest}"
        cochlea, z = parse_annotation_path(f"{name}.csv")
        planes.append({"name": name, "path": path, "cochlea": cochlea, "z": z})
    return planes


def crop_boxes():
    """The boxes of the T crops in pixels, (z, y, x) order: the overlap with the training crops."""
    split = pd.read_csv(SPLIT_FILE, sep="\t")
    split = split[split["set"] == "T"]
    return [(row.cochlea, row.crop, np.array([row.start_z, row.start_y, row.start_x], dtype=int),
             np.array([row.start_z + row.shape_z, row.start_y + row.shape_y, row.start_x + row.shape_x], dtype=int))
            for row in split.itertuples()]


def overlap_mask(cochlea, z, labels, points):
    """The points in a T crop box, and the labels whose plane centroid lies in one, for the plane z."""
    drop_points = np.zeros(len(points), dtype=bool)
    ids = np.unique(labels[labels > 0])
    centroids = np.array(center_of_mass(labels > 0, labels, ids)).reshape(-1, 2)
    drop_labels = np.zeros(len(ids), dtype=bool)
    for crop_cochlea, _, low, high in crop_boxes():
        if crop_cochlea != cochlea or not low[0] <= z < high[0]:
            continue
        drop_points |= np.all((points >= low[1:]) & (points < high[1:]), axis=1)
        drop_labels |= np.all((centroids >= low[1:]) & (centroids < high[1:]), axis=1)
    return drop_points, ids[drop_labels]


def check_overlap(name, drop_points):
    """The dropped points must be the points of results/plane_overlap.tsv (step 0)."""
    overlap = pd.read_csv(os.path.join(RESULTS, "plane_overlap.tsv"), sep="\t")
    listed = [int(i) for value in overlap.loc[overlap["plane"] == name, "point_index"] for i in str(value).split()]
    if sorted(listed) != np.flatnonzero(drop_points).tolist():
        raise RuntimeError(f"{name}: the crop-box points differ from plane_overlap.tsv.")


def doubtful_points(versions, cochlea, base, points, z):
    """The number of points whose path position lies in the core of a doubtful window of the version."""
    _, _, path = production_row(cochlea, base)
    windows = pd.read_csv(os.path.join(vs.table_folder(versions, cochlea, base), "windows.tsv"), sep="\t")
    positions_um = np.column_stack([points[:, 1], points[:, 0], np.full(len(points), z)]) * VOXEL_SIZE
    s = arc_length(path)[cKDTree(path).query(positions_um)[1]]
    doubtful = windows[windows["doubtful"]]
    inside = (s[:, None] >= doubtful["core_low"].values) & (s[:, None] < doubtful["core_high"].values)
    return int(inside.any(axis=1).sum())


def version_plane(versions, cochlea, base, z):
    """The plane of the local version, masked to its row (the component list of the base)."""
    table = pd.read_csv(os.path.join(vs.table_folder(versions, cochlea, base), "default.tsv"), sep="\t")
    row_ids = table.loc[table["component_labels"].isin(row_components(cochlea, base)), "label_id"].values
    group = zarr.open_group(vs.version_folder(versions, cochlea, base), mode="r")
    plane = np.asarray(group[pyramid_scales(group)[0]][z])
    return np.where(np.isin(plane, row_ids.astype("int64")), plane, 0).astype("int64")


def plane_labels(versions, cochlea, base, z, cache):
    """The row labels of C0 and C1 in a plane, and the gate of C1 against the local version."""
    _, row_ids, _ = production_row(cochlea, base)
    plane = read_volume(cochlea, base, z, os.path.join(cache, f"{cochlea}_{base}_z{z}.tif"))
    correction, _ = load_correction(versions, vs.correction_name(cochlea))
    in_row = np.isin(plane, row_ids)
    c0 = np.where(in_row, plane, 0).astype("int64")
    c1 = np.where(in_row, apply_patches(plane[None], (z, 0, 0), correction.patches)[0], 0)
    if not np.array_equal(c1, version_plane(versions, cochlea, base, z)):
        raise RuntimeError(f"{cochlea} z{z}: the C1 plane from the patches differs from the local version.")
    return {"C0": c0, "C1": c1}


def score_plane(labels, annotations):
    """The scores of a plane like run_evaluation.py, the causes of the misses and the artifacts.

    A missed point (FN) is a model miss ('fn_miss') if no row object is within the matching tolerance. Else the
    nearest object matched another point, and the point is part of a merge ('fn_merge'). 'fp_artifact': the
    unmatched objects below ARTIFACT_SIZE pixels.
    """
    labels = relabel_sequential(labels)[0]
    matches = compute_matches_for_annotated_slice(labels, annotations, matching_tolerance=MATCHING_TOLERANCE)
    points = np.round(annotations[["axis-1", "axis-2"]].values[matches["fn"]]).astype(int)
    near = distance_transform_edt(labels == 0)[tuple(points.T)] <= MATCHING_TOLERANCE
    ids, sizes = np.unique(labels[labels > 0], return_counts=True)
    return {"tp": len(matches["tp_objects"]), "fp": len(matches["fp"]), "fn": len(matches["fn"]),
            "fn_miss": int((~near).sum()), "fn_merge": int(near.sum()), "n_objects": len(ids),
            "n_points": len(annotations), "fp_artifact": int(np.isin(matches["fp"], ids[sizes < ARTIFACT_SIZE]).sum())}


def planes(output, base, key):
    versions = vs.version_output(base)
    cache = os.path.join(output, "cache")
    tif_folder = os.path.join(output, f"planes_{version_name(base)}")
    os.makedirs(cache, exist_ok=True)
    os.makedirs(tif_folder, exist_ok=True)
    with open(ACCURACY) as f:
        published = json.load(f)[key]
    published = pd.DataFrame({name: published[name] for name in ("tp", "fp", "fn")}, index=published["crops"])
    rows = []
    for plane_info in evaluation_planes():
        name, cochlea, z = plane_info["name"], plane_info["cochlea"], plane_info["z"]
        annotations = pd.read_csv(plane_info["path"]).drop(columns=["index", "axis-0"], errors="ignore")
        points = annotations[["axis-1", "axis-2"]].values
        labels = plane_labels(versions, cochlea, base, z, cache)
        drop_points, _ = overlap_mask(cochlea, z, labels["C0"], points)
        check_overlap(name, drop_points)
        info = {"name": name, "cochlea": cochlea, "animal": cochlea[:-2], "z": z,
                "doubtful_points": doubtful_points(versions, cochlea, base, points, z)}
        for variant, plane in labels.items():
            tifffile.imwrite(os.path.join(tif_folder, f"{name}_{variant}.tif"), plane.astype("uint32"),
                             compression="zlib")
            rows.append({**info, "variant": variant, "subset": "all", **score_plane(plane, annotations)})
            if drop_points.any():
                _, drop_labels = overlap_mask(cochlea, z, plane, points)
                reduced = np.where(np.isin(plane, drop_labels), 0, plane)
                rows.append({**info, "variant": variant, "subset": "no_overlap",
                             **score_plane(reduced, annotations[~drop_points].reset_index(drop=True))})
        c0 = next(r for r in rows if r["name"] == name and r["variant"] == "C0" and r["subset"] == "all")
        expected = published.loc[name]
        if (c0["tp"], c0["fp"], c0["fn"]) != (expected["tp"], expected["fp"], expected["fn"]):
            raise RuntimeError(f"{name}: C0 gives {c0['tp']}/{c0['fp']}/{c0['fn']}, IHC_3D.json '{key}' "
                               f"{expected['tp']}/{expected['fp']}/{expected['fn']}.")
        print(pd.DataFrame([r for r in rows if r["name"] == name]).drop(columns=["name", "animal"]).to_string(
            index=False))
    table = pd.DataFrame(rows)
    # The subset 'no_overlap' of a plane without overlap is the whole plane.
    full = table[table["subset"] == "all"]
    missing = full[~full["name"].isin(table.loc[table["subset"] == "no_overlap", "name"])]
    table = pd.concat([table, missing.assign(subset="no_overlap")], ignore_index=True)
    misses = table[table["variant"] == "C0"].set_index(["name", "subset"])["fn_miss"].rename("misses_C0")
    table = table.join(misses, on=["name", "subset"])
    print(f"C0 gives the scores of IHC_3D.json '{key}' in all planes; C1 equals the local versions.")
    write_results(results_name(base, "planes"), table, output)


# Decide.

def pooled(table):
    tp, fp, fn = (int(table[column].sum()) for column in ("tp", "fp", "fn"))
    reachable = table["n_points"] - table["misses_C0"]
    return {"planes": len(table), "points": int(table["n_points"].sum()), "objects": int(table["n_objects"].sum()),
            "tp": tp, "fp": fp, "fn": fn, "f1": 2 * tp / (2 * tp + fp + fn),
            "precision": tp / (tp + fp), "recall": tp / (tp + fn),
            "fn_miss": int(table["fn_miss"].sum()), "fn_merge": int(table["fn_merge"].sum()),
            "misses_C0": int(table["misses_C0"].sum()),
            "bias": (table["n_objects"] - table["n_points"]).sum() / table["n_points"].sum(),
            "bias_adjusted": (table["n_objects"] - reachable).sum() / reachable.sum()}


def plane_f1(table):
    return 2 * table["tp"] / (2 * table["tp"] + table["fp"] + table["fn"])


def describe(table):
    """Pooled scores per variant, the F1 delta with a plane bootstrap CI, and a sign test over the planes."""
    c0 = table[table["variant"] == "C0"].set_index("name")
    c1 = table[table["variant"] == "C1"].set_index("name").loc[c0.index]
    rng = np.random.default_rng(0)
    deltas = []
    for _ in range(N_BOOTSTRAP):
        index = c0.index[rng.integers(len(c0), size=len(c0))]
        deltas.append(pooled(c1.loc[index])["f1"] - pooled(c0.loc[index])["f1"])
    per_plane = (plane_f1(c1) - plane_f1(c0)).values
    better, worse = int((per_plane > 0).sum()), int((per_plane < 0).sum())
    sign = binomtest(better, better + worse).pvalue if better + worse else np.nan
    return {"f1_delta": pooled(c1)["f1"] - pooled(c0)["f1"], "f1_delta_low": float(np.percentile(deltas, 2.5)),
            "f1_delta_high": float(np.percentile(deltas, 97.5)), "planes_better": better, "planes_worse": worse,
            "sign_test_p": sign}


def measured(table, measure):
    """The plane scores of a measure. 'amended': the artifacts are no FP and no objects."""
    if measure == "frozen":
        return table
    return table.assign(fp=table["fp"] - table["fp_artifact"], n_objects=table["n_objects"] - table["fp_artifact"])


def apply_rule(planes_table):
    """The summary per subset, stratum and variant, the rule table and the description of one measure."""
    rows = []
    for subset, part in planes_table.groupby("subset", sort=False):
        for stratum, group in [("all", part)] + list(part.groupby("cochlea")):
            for variant in ("C0", "C1"):
                rows.append({"subset": subset, "stratum": stratum, "variant": variant,
                             **pooled(group[group["variant"] == variant])})
    summary = pd.DataFrame(rows)

    def value(subset, stratum, variant, column):
        selected = summary[(summary["subset"] == subset) & (summary["stratum"] == stratum)
                           & (summary["variant"] == variant)]
        return float(selected[column].iloc[0])

    all_planes = planes_table[planes_table["subset"] == "all"]
    cochlea_drops = {cochlea: value("all", cochlea, "C1", "f1") - value("all", cochlea, "C0", "f1")
                     for cochlea in COCHLEAE}
    bias = {variant: value("all", "all", variant, "bias_adjusted") for variant in ("C0", "C1")}
    description = describe(all_planes)
    margin_bias, margin_f1 = MARGIN["abs_bias"], MARGIN["f1"]
    rules = [
        ("1 pooled F1 delta > 0", description["f1_delta"] > 0, description["f1_delta"]),
        (f"2 |adjusted bias C1| <= |adjusted bias C0| + {margin_bias}",
         abs(bias["C1"]) <= abs(bias["C0"]) + margin_bias, abs(bias["C1"]) - abs(bias["C0"])),
        (f"3 no cochlea loses more than {-margin_f1} F1", min(cochlea_drops.values()) >= margin_f1,
         min(cochlea_drops.values())),
    ]
    decision = pd.DataFrame([{"rule": rule, "pass": bool(passed), "value": float(number)}
                             for rule, passed, number in rules])
    details = {"passed": bool(decision["pass"].all()), "rules": decision.to_dict(orient="records"),
               "description": description,
               "description_no_overlap": describe(planes_table[planes_table["subset"] == "no_overlap"]),
               "bias_adjusted": bias, "cochlea_f1_delta": cochlea_drops}
    return summary, decision, details


def decide(output, base):
    planes_table = pd.read_csv(os.path.join(RESULTS, results_name(base, "planes")), sep="\t")
    summaries, decisions, details = [], [], {}
    for measure in MEASURES:
        summary, decision, details[measure] = apply_rule(measured(planes_table, measure))
        summaries.append(summary.assign(measure=measure))
        decisions.append(decision.assign(measure=measure))
    summary = pd.concat(summaries, ignore_index=True)
    decision = pd.concat(decisions, ignore_index=True)
    columns = ["measure"]
    write_results(results_name(base, "summary"), summary[columns + [c for c in summary if c not in columns]], output)
    write_results(results_name(base, "decision"), decision[columns + [c for c in decision if c not in columns]],
                  output)
    choice = {"passed": details["amended"]["passed"], "passed_frozen": details["frozen"]["passed"],
              "artifact_size": ARTIFACT_SIZE, **details}
    with open(os.path.join(output, f"T_{version_name(base)}_choice.json"), "w") as f:
        json.dump(choice, f, indent=2)
        f.write("\n")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary.round(3).to_string(index=False))
        print(decision.to_string(index=False))
    print(json.dumps({measure: {name: details[measure][name] for name in ("passed", "description")}
                      for measure in MEASURES}, indent=2))


# Key.

def add_key(base, key, overwrite):
    planes_table = pd.read_csv(os.path.join(RESULTS, results_name(base, "planes")), sep="\t")
    version_key = f"{key}_{SUFFIX}"
    check_new_key(ACCURACY, version_key, overwrite)
    with open(ACCURACY) as f:
        names = json.load(f)[key]["crops"]
    c1 = planes_table[(planes_table["variant"] == "C1") & (planes_table["subset"] == "all")].set_index("name")
    c1 = c1.loc[names]
    scores = compute_scores_from_counts(int(c1["tp"].sum()), int(c1["fp"].sum()), int(c1["fn"].sum()))
    counts = {column: [int(v) for v in c1[column]] for column in ("tp", "fp", "fn")}
    update_json({version_key: {"crops": names, **counts, **scores}}, ACCURACY)
    print(version_key, scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["planes", "decide", "key"])
    parser.add_argument("--base", required=True, help="The base segmentation, for example IHC_v12.")
    parser.add_argument("--key", required=True,
                        help="The key of the base in IHC_3D.json, for example v12 (the gate of C0).")
    parser.add_argument("-o", "--output", required=True, help="Output folder.")
    parser.add_argument("--overwrite", action="store_true", help="key: replace an existing key of IHC_3D.json.")
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    if args.step == "planes":
        planes(args.output, args.base, args.key)
    elif args.step == "decide":
        decide(args.output, args.base)
    else:
        add_key(args.base, args.key, args.overwrite)


if __name__ == "__main__":
    main()
