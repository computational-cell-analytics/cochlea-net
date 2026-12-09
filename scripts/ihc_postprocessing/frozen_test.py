"""Step 5 of the IHC count post-processing, part T: the frozen test of C1 on IHC_v11b (README section 20).

T runs once, with the code and the rule of the commit before the run. The rule (`decide`, frozen 2026-12-09):
- unit: the plane (12 consensus planes of `run_evaluation.py`, 2 animals, so no animal CI);
- primary: the pooled F1 at the plane points (summed TP/FP/FN), C1 - C0;
- model misses: points without a C0 row object within the matching tolerance; C1 cannot reach them;
- adjusted count bias: sum(n_objects - (n_points - misses_C0)) / sum(n_points - misses_C0);
- T passes if the F1 delta is > 0, |adjusted bias C1| <= |adjusted bias C0| + MARGIN_BIAS, and the F1 of no
  cochlea (pooled over its planes) drops by more than MARGIN_F1.
Amendment (Martin, 2026-12-09, after the first result): the rule decides on the 'amended' measure, in which an
unmatched object below ARTIFACT_SIZE pixels in the plane is an artifact. The 'frozen' measure stays in the record.

Steps:
- whole: C1 on the rows of the test cochleae, the local versions IHC_v11b_pp1 and their synapse tables, with the
  code and the checks of steps 3 and 4 (output folder of step 3). Local only, no upload.
- planes: C0 (the production row) and C1 in the planes. Two gates stop the step: C0 must give the published key
  'v11b' of IHC_3D.json, and the C1 planes from the patches must equal the planes of the local version.
- crops: the frozen crop endpoints of steps 0-2 in the 3 crops of set T (description only).
- synapses: synapses per IHC of the whole test rows, base against version (the step 4 analysis).
- decide: the frozen rule, and the description (plane bootstrap, sign test, overlap sensitivity).
- key: the C1 scores as the key 'v11b_pp1' of IHC_3D.json.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import tifffile
import zarr
from scipy.ndimage import center_of_mass
from scipy.spatial import cKDTree
from scipy.stats import binomtest
from skimage.segmentation import relabel_sequential

from flamingo_tools.json_utils import check_new_key, update_json
from flamingo_tools.postprocessing.cochlea_mapping import arc_length
from flamingo_tools.postprocessing.ihc_cochlea_correction import apply_patches
from flamingo_tools.validation import compute_matches_for_annotated_slice, compute_scores_from_counts

import synapse_version as sv
import version_source as vs
from common import N_BOOTSTRAP, SPLIT_FILE, TEST_COCHLEAE, VOXEL_SIZE, gt_crops, model_version, production_row, \
    read_volume
from correct_cochlea import load_correction, row_components, score_crop
from evaluate_planes import ACCURACY, ANNOTATIONS, MATCHING_TOLERANCE, evaluation_planes, score

RESULTS = os.path.dirname(SPLIT_FILE)
DEFAULT_OUTPUT = os.path.expanduser("~/Documents/lightsheet-cochlea/ihc_postprocessing/step5_2026-12")
PREFIX = "step5_T"
COCHLEAE = sorted(TEST_COCHLEAE)
BASE_KEY = "v11b"
VERSION_KEY = f"{BASE_KEY}_{vs.SUFFIX}"
# The frozen margins of the rule (endpoints.MARGIN: 'abs_bias' and 'f1').
MARGIN_BIAS = 0.02
MARGIN_F1 = 0.01
# Amendment (Martin, 2026-12-09, after the first T result): an object with fewer pixels in the plane that matches no
# point is an artifact, not an FP. The plane only cuts the end of such an object: labels 704 and 705 of
# M_LR_000227_R z1178 have 4 and 12 pixels in the plane and 19,480 and 26,043 voxels in 3D. The unmatched objects of
# T have 2-49 or 75 and more pixels (median object about 760 pixels). Matched small objects stay: 7 objects below 50
# pixels match a point.
ARTIFACT_SIZE = 50
MEASURES = ("frozen", "amended")


def write(output, name, table):
    for folder in (output, RESULTS):
        table.to_csv(os.path.join(folder, f"{PREFIX}_{name}.tsv"), sep="\t", index=False)


# Step whole.

def whole(output):
    step3 = vs.DEFAULT_OUTPUT
    tables = {"build": [], "check": [], "match": [], "synapse_check": [], "row_quality": [], "windows": []}
    for cochlea in COCHLEAE:
        vs.correct_row(step3, cochlea)
        tables["build"].append(vs.build_cochlea(step3, cochlea, overwrite=True))
        tables["check"] += vs.check_cochlea(step3, cochlea)
        tables["match"].append(sv.match_cochlea(step3, cochlea))
        tables["synapse_check"] += sv.check_cochlea(step3, cochlea)
        for name in ("row_quality", "windows"):
            file_name = "quality" if name == "row_quality" else name
            tables[name].append(pd.read_csv(os.path.join(step3, "correct", f"{cochlea}_{file_name}.tsv"), sep="\t"))
    tables = {name: pd.DataFrame(rows) if name in ("build", "check", "match", "synapse_check") else pd.concat(rows)
              for name, rows in tables.items()}
    tables["build"] = tables["build"].drop(columns="removed")
    tables["match"] = tables["match"].drop(columns=["commit", "uncommitted"])
    tables["doubtful"] = vs.doubtful_stretches(tables.pop("windows"))
    for name, table in tables.items():
        write(output, name, table)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        for name in ("row_quality", "doubtful", "build", "match"):
            print(tables[name].round(3).to_string(index=False))
    checks = pd.concat([tables["check"], tables["synapse_check"]])
    print(checks[["cochlea", "check", "pass"]].to_string(index=False))
    if not checks["pass"].all():
        raise RuntimeError("A check of step 3 or 4 failed; stop and report.")


# Step planes.

def crop_boxes():
    """The (y, x) boxes of the T crops per cochlea and plane z, in pixels: the overlap with the training crops."""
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


def doubtful_points(cochlea, points, z):
    """The number of points whose path position lies in the core of a doubtful window of the version."""
    _, _, path = production_row(cochlea)
    windows = pd.read_csv(os.path.join(vs.table_folder(vs.DEFAULT_OUTPUT, cochlea), "windows.tsv"), sep="\t")
    positions_um = np.column_stack([points[:, 1], points[:, 0], np.full(len(points), z)]) * VOXEL_SIZE
    s = arc_length(path)[cKDTree(path).query(positions_um)[1]]
    doubtful = windows[windows["doubtful"]]
    inside = (s[:, None] >= doubtful["core_low"].values) & (s[:, None] < doubtful["core_high"].values)
    return int(inside.any(axis=1).sum())


def version_plane(cochlea, z):
    """The plane of the local version, masked to its row (the component list of the base)."""
    table = pd.read_csv(os.path.join(vs.table_folder(vs.DEFAULT_OUTPUT, cochlea), "default.tsv"), sep="\t")
    row_ids = table.loc[table["component_labels"].isin(row_components(cochlea)), "label_id"].values.astype("int64")
    plane = np.asarray(zarr.open_group(vs.version_folder(vs.DEFAULT_OUTPUT, cochlea), mode="r")["s0"][z])
    return np.where(np.isin(plane, row_ids), plane, 0).astype("int64")


def plane_labels(cochlea, z, cache):
    """The row labels of C0 and C1 in a plane, and the gate of C1 against the local version."""
    base_name = model_version(cochlea)
    table, row_ids, _ = production_row(cochlea)
    plane = read_volume(cochlea, base_name, z, os.path.join(cache, f"{cochlea}_{base_name}_z{z}.tif"))
    correction, _ = load_correction(vs.DEFAULT_OUTPUT, vs.correction_name(cochlea))
    in_row = np.isin(plane, row_ids)
    c0 = np.where(in_row, plane, 0).astype("int64")
    c1 = np.where(in_row, apply_patches(plane[None], (z, 0, 0), correction.patches)[0], 0)
    if not np.array_equal(c1, version_plane(cochlea, z)):
        raise RuntimeError(f"{cochlea} z{z}: the C1 plane from the patches differs from the local version.")
    return {"C0": c0, "C1": c1}


def score_plane(labels, annotations):
    """`evaluate_planes.score`, and 'fp_artifact': the unmatched objects below ARTIFACT_SIZE pixels."""
    scores = score(labels, annotations)
    labels = relabel_sequential(labels)[0]
    ids, sizes = np.unique(labels[labels > 0], return_counts=True)
    matches = compute_matches_for_annotated_slice(labels, annotations, matching_tolerance=MATCHING_TOLERANCE)
    small = ids[sizes < ARTIFACT_SIZE]
    return {**scores, "fp_artifact": int(np.isin(matches["fp"], small).sum())}


def planes(output):
    cache = os.path.join(output, "cache")
    tif_folder = os.path.join(output, f"planes_{model_version(COCHLEAE[0])}_{vs.SUFFIX}")
    os.makedirs(cache, exist_ok=True)
    os.makedirs(tif_folder, exist_ok=True)
    with open(ACCURACY) as f:
        published = json.load(f)[BASE_KEY]
    published = pd.DataFrame({key: published[key] for key in ("tp", "fp", "fn")}, index=published["crops"])
    rows = []
    for plane_info in evaluation_planes(ANNOTATIONS):
        name, cochlea, z = plane_info["name"], plane_info["cochlea"], plane_info["z"]
        annotations = pd.read_csv(plane_info["path"]).drop(columns=["index", "axis-0"], errors="ignore")
        points = annotations[["axis-1", "axis-2"]].values
        labels = plane_labels(cochlea, z, cache)
        drop_points, _ = overlap_mask(cochlea, z, labels["C0"], points)
        check_overlap(name, drop_points)
        info = {"name": name, "cochlea": cochlea, "animal": cochlea[:-2], "z": z,
                "doubtful_points": doubtful_points(cochlea, points, z)}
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
            raise RuntimeError(f"{name}: C0 gives {c0['tp']}/{c0['fp']}/{c0['fn']}, IHC_3D.json '{BASE_KEY}' "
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
    print(f"C0 gives the scores of IHC_3D.json '{BASE_KEY}' in all planes; C1 equals the local versions.")
    write(output, "planes", table)


# Step decide.

def pooled(table):
    tp, fp, fn = (int(table[key].sum()) for key in ("tp", "fp", "fn"))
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
    rules = [
        ("1 pooled F1 delta > 0", description["f1_delta"] > 0, description["f1_delta"]),
        ("2 |adjusted bias C1| <= |adjusted bias C0| + 0.02", abs(bias["C1"]) <= abs(bias["C0"]) + MARGIN_BIAS,
         abs(bias["C1"]) - abs(bias["C0"])),
        ("3 no cochlea loses more than 0.01 F1", min(cochlea_drops.values()) >= -MARGIN_F1,
         min(cochlea_drops.values())),
    ]
    decision = pd.DataFrame([{"rule": rule, "pass": bool(passed), "value": float(number)}
                             for rule, passed, number in rules])
    details = {"passed": bool(decision["pass"].all()), "rules": decision.to_dict(orient="records"),
               "description": description,
               "description_no_overlap": describe(planes_table[planes_table["subset"] == "no_overlap"]),
               "bias_adjusted": bias, "cochlea_f1_delta": cochlea_drops}
    return summary, decision, details


def decide(output):
    planes_table = pd.read_csv(os.path.join(RESULTS, f"{PREFIX}_planes.tsv"), sep="\t")
    summaries, decisions, details = [], [], {}
    for measure in MEASURES:
        summary, decision, details[measure] = apply_rule(measured(planes_table, measure))
        summaries.append(summary.assign(measure=measure))
        decisions.append(decision.assign(measure=measure))
    summary = pd.concat(summaries, ignore_index=True)
    decision = pd.concat(decisions, ignore_index=True)
    columns = ["measure"]
    write(output, "summary", summary[columns + [c for c in summary if c not in columns]])
    write(output, "decision", decision[columns + [c for c in decision if c not in columns]])
    choice = {"passed": details["amended"]["passed"], "passed_frozen": details["frozen"]["passed"],
              "artifact_size": ARTIFACT_SIZE, **details}
    with open(os.path.join(RESULTS, f"{PREFIX}_choice.json"), "w") as f:
        json.dump(choice, f, indent=2)
        f.write("\n")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary.round(3).to_string(index=False))
        print(decision.to_string(index=False))
    print(json.dumps({measure: {key: details[measure][key] for key in ("passed", "description")}
                      for measure in MEASURES}, indent=2))


# Step crops.

def crops(output):
    cache = os.path.join(output, "cache_crops")
    os.makedirs(cache, exist_ok=True)
    rows = []
    for crop in gt_crops(sets=("T",)):
        correction, _ = load_correction(vs.DEFAULT_OUTPUT, vs.correction_name(crop["cochlea"]))
        for variant, patches in (("C0", None), ("C1", correction)):
            scores, _ = score_crop(crop, patches, cache)
            rows.append({**scores, "variant": variant})
    table = pd.DataFrame(rows)
    write(output, "crops", table)
    columns = ["crop", "variant", "n_ref", "n_out_interval", "count_error", "n_gt", "n_out", "tp", "fp", "fn", "f1",
               "merges", "splits", "n_eligible", "syn_ref_mean", "syn_out_mean", "synapse_error"]
    print(table[[c for c in columns if c in table]].round(3).to_string(index=False))


# Step key.

def key(overwrite):
    planes_table = pd.read_csv(os.path.join(RESULTS, f"{PREFIX}_planes.tsv"), sep="\t")
    check_new_key(ACCURACY, VERSION_KEY, overwrite)
    with open(ACCURACY) as f:
        names = json.load(f)[BASE_KEY]["crops"]
    c1 = planes_table[(planes_table["variant"] == "C1") & (planes_table["subset"] == "all")].set_index("name")
    c1 = c1.loc[names]
    scores = compute_scores_from_counts(int(c1["tp"].sum()), int(c1["fp"].sum()), int(c1["fn"].sum()))
    counts = {column: [int(v) for v in c1[column]] for column in ("tp", "fp", "fn")}
    update_json({VERSION_KEY: {"crops": names, **counts, **scores}}, ACCURACY)
    print(VERSION_KEY, scores)


STEPS = ["whole", "planes", "crops", "synapses", "decide", "key"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=STEPS)
    parser.add_argument("-o", "--output", default=DEFAULT_OUTPUT, help="Output folder.")
    parser.add_argument("--overwrite", action="store_true", help="key: replace an existing key of IHC_3D.json.")
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    if args.step == "whole":
        whole(args.output)
    elif args.step == "planes":
        planes(args.output)
    elif args.step == "crops":
        crops(args.output)
    elif args.step == "synapses":
        sv.analyse(vs.DEFAULT_OUTPUT, COCHLEAE, prefix=f"{PREFIX}_synapse")
    elif args.step == "decide":
        decide(args.output)
    elif args.step == "key":
        key(args.overwrite)


if __name__ == "__main__":
    main()
