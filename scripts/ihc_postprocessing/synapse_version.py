"""Step 4 of the IHC count post-processing: the synapses of IHC_v11b_pp1 (README section 19).

The version only relabels or removes voxels of its base, so its foreground is a subset of the base foreground. Thus
the base synapse table (`synapse_v12_ihc_v11b`) holds every detection within SYNAPSE_DISTANCE of a version voxel.
The synapses of the version (`synapse_v12_ihc_v11b_pp1`) are the base table, matched again to the version with the
production rule (`map_and_filter_detections`). No new detection is necessary.

Steps:
- match: the base synapse table matched to the local base (regression) and to the local version; writes the table
  of the version and its CTBP2 spot-intensity rows into <output>/mobie/<cochlea>/tables/<source>.
- check: the regression, the foreground subset and the consistency of the new matches.
- analyse: synapses per IHC of the base row and the version row (the MWfLS cochleae): tail, size correlation,
  tonotopic bins, doubtful windows, the matches that change; the synapse count of the typical base cells.
- upload: the table folder to the bucket and the spot source in the S3 dataset.json, only with --confirm
  (ask Martin).
- readers: the figure readers on the uploaded source give the counts of `analyse`.
- record: reproducibility/postprocessing/<cochlea>_<source>.json.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import zarr
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from flamingo_tools.postprocessing.ihc_cochlea_correction import version_patches
from flamingo_tools.postprocessing.ihc_quality import ihc_row_quality
from flamingo_tools.s3_utils import BUCKET_NAME, create_s3_target, get_s3_path, read_table
from flamingo_tools.segmentation.synapse_detection import map_and_filter_detections

from common import VOXEL_SIZE, model_version, production_path_components, production_row
from correct_cochlea import MWFLS, load_correction, row_components
from data import add_synapses_per_ihc, counted_synapses, get_mapped_table, get_synapse_table
from endpoints import MANY_SYNAPSES, SYNAPSE_DISTANCE
from shape_files import tonotopic_path
from version_source import (
    DEFAULT_OUTPUT, PILOT, RCLONE_REMOTE, RECORDS, RESULTS, base_folder, check_repair, chunk_files, code_commit,
    correction_name, preflight, repair_command, run_command, table_folder, update_results, version_folder,
    version_name,
)

SYNAPSE_MODEL = "synapse_v12"
STAIN = "CTBP2"
MATCH_COLUMNS = ["matched_ihc", "distance_to_ihc"]
# The tolerance of a distance comparison in um: the tables store 4 decimals.
DISTANCE_TOLERANCE = 1e-4
# The synapse limits of the tail report; MANY_SYNAPSES is the limit of the step 0 endpoint.
LIMITS = (15, 20, MANY_SYNAPSES)
# The relative tail: a cell with more than LOCAL_FACTOR times the median synapse count of the LOCAL_CELLS nearest row
# cells along the row (itself included). A merge of two cells doubles the count.
LOCAL_CELLS = 21
LOCAL_FACTOR = 2.0
N_BINS = 10
SHAPE_FILES = os.path.expanduser("~/Documents/lightsheet-cochlea/ihc_shape_tonotopy")


def synapse_name(ihc_source):
    return f"{SYNAPSE_MODEL}_{ihc_source.lower()}"


def intensity_name(source):
    """The spot-intensity file of a synapse source, by the rule of `data.get_synapse_table`."""
    return f"{STAIN}_{source.replace('_', '-')}_spot-intensity.tsv"


def base_source(cochlea):
    return synapse_name(model_version(cochlea))


def version_source(cochlea):
    return synapse_name(version_name(cochlea))


def synapse_folder(output, cochlea):
    return os.path.join(output, "mobie", cochlea, "tables", version_source(cochlea))


def work_file(output, cochlea, name):
    folder = os.path.join(output, "synapses")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"{cochlea}_{name}")


def read_tsv(path):
    return pd.read_csv(path, sep="\t")


# Step match.

def rematch(synapses, folder):
    """The synapses matched to the s0 labels of a local OME-Zarr folder; the columns and the order of the input."""
    segmentation = zarr.open_group(folder, mode="r")["s0"]
    spots = synapses.drop(columns=MATCH_COLUMNS).copy()
    matched = map_and_filter_detections(segmentation, spots, SYNAPSE_DISTANCE, voxel_size=(VOXEL_SIZE,) * 3,
                                        verbose=False)
    return matched[list(synapses.columns)].reset_index(drop=True)


def match_cochlea(output, cochlea):
    commit, uncommitted = code_commit()
    if uncommitted:
        print("Warning: the code has uncommitted changes; the step record refuses this match.")
    base_name, name = base_source(cochlea), version_source(cochlea)
    base = read_table(f"{cochlea}/tables/{base_name}/default.tsv", s3=True)
    base.to_csv(work_file(output, cochlea, "base.tsv"), sep="\t", index=False)
    start = time.time()
    regression = rematch(base, base_folder(output, cochlea))
    seconds_base = time.time() - start
    start = time.time()
    version = rematch(base, version_folder(output, cochlea))
    seconds_version = time.time() - start
    regression.to_csv(work_file(output, cochlea, "regression.tsv"), sep="\t", index=False, float_format="%.4f")

    folder = synapse_folder(output, cochlea)
    os.makedirs(folder, exist_ok=True)
    version.to_csv(os.path.join(folder, "default.tsv"), sep="\t", index=False, float_format="%.4f")
    intensity_path = f"{cochlea}/tables/{base_name}/{intensity_name(base_name)}"
    intensity_rows = None
    if create_s3_target().exists(f"{BUCKET_NAME}/{intensity_path}"):
        intensity = read_table(intensity_path, s3=True)
        intensity.to_csv(work_file(output, cochlea, "base_intensity.tsv"), sep="\t", index=False)
        intensity = intensity[intensity["spot_id"].isin(version["spot_id"])]
        intensity.to_csv(os.path.join(folder, intensity_name(name)), sep="\t", index=False)
        intensity_rows = len(intensity)

    compared = base.merge(version, on="spot_id", how="left", suffixes=("", "_version"))
    kept = compared["matched_ihc_version"].notna()
    info = {"cochlea": cochlea, "base_source": base_name, "source": name, "ihc_source": version_name(cochlea),
            "commit": commit, "uncommitted": uncommitted, "date": time.strftime("%Y-%m-%d"),
            "base_rows": len(base), "rows": len(version), "dropped": int((~kept).sum()),
            "id_changed": int((kept & (compared["matched_ihc"] != compared["matched_ihc_version"])).sum()),
            "distance_changed": int((kept & ((compared["distance_to_ihc"] - compared["distance_to_ihc_version"]).abs()
                                             > DISTANCE_TOLERANCE)).sum()),
            "intensity_rows": intensity_rows, "seconds_base": seconds_base, "seconds_version": seconds_version}
    with open(work_file(output, cochlea, "match.json"), "w") as f:
        json.dump(info, f)
    print(info)
    return info


def match(output, cochlea_list):
    rows = [match_cochlea(output, cochlea) for cochlea in cochlea_list]
    update_results("step4_match.tsv", pd.DataFrame(rows).drop(columns=["commit", "uncommitted"]))


# Step check.

def chunk_box(index, chunks, shape):
    return tuple(slice(i * c, min((i + 1) * c, n)) for i, c, n in zip(index, chunks, shape))


def foreground_added(output, cochlea):
    """The voxels that are foreground in the version and background in the base, on every written s0 chunk."""
    with open(os.path.join(output, f"build_{cochlea}.json")) as f:
        written = json.load(f)["written"]["s0"]
    base = zarr.open_group(base_folder(output, cochlea), mode="r")["s0"]
    version = zarr.open_group(version_folder(output, cochlea), mode="r")["s0"]
    added = 0
    for index in written:
        box = chunk_box(index, base.chunks, base.shape)
        added += int(((np.asarray(version[box]) > 0) & (np.asarray(base[box]) == 0)).sum())
    return added, len(written)


def check_cochlea(output, cochlea):
    rows = []

    def record(check, passed, **detail):
        rows.append({"cochlea": cochlea, "check": check, "pass": bool(passed), "detail": json.dumps(detail)})
        print(rows[-1])

    base = read_tsv(work_file(output, cochlea, "base.tsv"))
    regression = read_tsv(work_file(output, cochlea, "regression.tsv"))
    version = read_tsv(os.path.join(synapse_folder(output, cochlea), "default.tsv"))

    # 1. The re-match of the base table to the base volume gives the base table.
    same_spots = regression["spot_id"].equals(base["spot_id"])
    ids_equal = same_spots and (regression["matched_ihc"].values == base["matched_ihc"].values).all()
    difference = float((regression["distance_to_ihc"] - base["distance_to_ihc"]).abs().max()) if same_spots else None
    record("regression: base re-match equals the base table",
           ids_equal and difference <= DISTANCE_TOLERANCE, rows=len(regression), base_rows=len(base),
           max_distance_difference=difference)

    # 2. The version adds no foreground; the build wrote every changed chunk (step 3 check).
    added, chunks = foreground_added(output, cochlea)
    record("version foreground is a subset of the base foreground", added == 0, written_chunks=chunks,
           voxels_added=added)

    # 3. The spots of the version are base spots at the same position.
    compared = base.merge(version, on="spot_id", how="left", suffixes=("", "_version"))
    kept = compared["matched_ihc_version"].notna()
    positions = all((compared.loc[kept, axis] == compared.loc[kept, f"{axis}_version"]).all() for axis in "xyz")
    record("version spots are base spots at the same position",
           version["spot_id"].isin(base["spot_id"]).all() and version["spot_id"].is_unique and positions,
           rows=len(version), kept=int(kept.sum()))

    # 4. A distance can only grow; a spot drops out only near a label that lost voxels.
    patches = version_patches(load_correction(output, correction_name(cochlea))[0])
    lost = np.unique(patches["old"].values)
    touched = np.union1d(lost, np.unique(patches["new"].values))
    shrunk = (compared.loc[kept, "distance_to_ihc_version"] < compared.loc[kept, "distance_to_ihc"]
              - DISTANCE_TOLERANCE).sum()
    dropped = compared.loc[~kept, "matched_ihc"]
    record("distances do not shrink; dropped spots are near a changed label",
           shrunk == 0 and dropped.isin(lost).all(), shrunk=int(shrunk), dropped=len(dropped),
           dropped_unexplained=int((~dropped.isin(lost)).sum()))

    # 5. A spot of a label without a patch voxel keeps its match.
    untouched = kept & ~compared["matched_ihc"].isin(touched)
    same = (compared.loc[untouched, "matched_ihc"] == compared.loc[untouched, "matched_ihc_version"]) & (
        (compared.loc[untouched, "distance_to_ihc"] - compared.loc[untouched, "distance_to_ihc_version"]).abs()
        <= DISTANCE_TOLERANCE)
    record("spots of untouched labels keep their match", same.all(), spots=int(untouched.sum()),
           different=int((~same).sum()))

    # 6. Every match is a label of the version table.
    labels = read_tsv(os.path.join(table_folder(output, cochlea), "default.tsv"))["label_id"]
    record("matched ids are labels of the version", version["matched_ihc"].isin(labels).all(),
           unknown=int((~version["matched_ihc"].isin(labels)).sum()))

    # 7. The spot-intensity rows are the base rows of the kept spots.
    path = os.path.join(synapse_folder(output, cochlea), intensity_name(version_source(cochlea)))
    if os.path.exists(path):
        intensity = read_tsv(path).reset_index(drop=True)
        base_intensity = read_tsv(work_file(output, cochlea, "base_intensity.tsv"))
        expected = base_intensity[base_intensity["spot_id"].isin(version["spot_id"])].reset_index(drop=True)
        record("spot-intensity rows equal the base rows", intensity.equals(expected), rows=len(intensity),
               base_rows=len(base_intensity), spots_without_row=int((~version["spot_id"].isin(
                   intensity["spot_id"])).sum()))
    return rows


def check(output, cochlea_list):
    table = pd.DataFrame(sum((check_cochlea(output, cochlea) for cochlea in cochlea_list), []))
    update_results("step4_check.tsv", table)
    print(table[["cochlea", "check", "pass"]].to_string(index=False))
    if not table["pass"].all():
        raise RuntimeError("A check failed.")


# Step analyse.

def row_cells(output, cochlea, variant):
    """The row cells of the base ("C0") or of the version ("pp1"), with their counted synapses.

    Columns: label_id, n_pixels, n_rel (relative to the 21 nearest row cells, `ihc_row_quality` on the base path),
    length_fraction (tonotopic path of the base), window (owner window of the base label), doubtful, syn.
    """
    base_table, base_ids, path = production_row(cochlea)
    components = row_components(cochlea)
    if variant == "C0":
        table, row_ids = base_table, base_ids
        synapses = read_tsv(work_file(output, cochlea, "base.tsv"))
    else:
        table = read_tsv(os.path.join(table_folder(output, cochlea), "default.tsv"))
        row_ids = table.loc[table["component_labels"].isin(components), "label_id"].values.astype("int64")
        synapses = read_tsv(os.path.join(synapse_folder(output, cochlea), "default.tsv"))
    objects, _ = ihc_row_quality(table, components, path=path, path_components=production_path_components(cochlea))
    objects = objects[objects["class"] != "extra"].set_index("label_id")
    cells = table[table["label_id"].isin(row_ids)].copy()
    cells["label_id"] = cells["label_id"].astype("int64")
    cells = add_synapses_per_ihc(cells, counted_synapses(synapses, row_ids, SYNAPSE_DISTANCE))
    cells["n_rel"] = objects["n_rel"].reindex(cells["label_id"]).values
    points, values = tonotopic_path(cochlea)
    cells["length_fraction"] = values[cKDTree(points).query(cells[["anchor_x", "anchor_y", "anchor_z"]].values)[1], 1]

    changes = read_tsv(os.path.join(table_folder(output, cochlea), "changes.tsv"))
    windows = read_tsv(os.path.join(table_folder(output, cochlea), "windows.tsv")).set_index("window")
    if variant == "C0":
        window = changes.set_index("label_id")["window"]
    else:
        outputs = changes.assign(output_id=changes["output_ids"].fillna("").astype(str).str.split(",")).explode(
            "output_id")
        outputs = outputs[outputs["output_id"].str.isdigit()].astype({"output_id": "int64"})
        window = outputs.drop_duplicates("output_id").set_index("output_id")["window"]
    cells["window"] = window.reindex(cells["label_id"]).values
    cells["doubtful"] = windows["doubtful"].reindex(cells["window"]).fillna(False).values.astype(bool)
    cells = cells.rename(columns={"syn_per_IHC": "syn"})
    return cells.assign(cochlea=cochlea, variant=variant)[
        ["cochlea", "variant", "label_id", "n_pixels", "n_rel", "length_fraction", "window", "doubtful", "syn"]]


def local_ratio(cells):
    """The synapse count over the median of the LOCAL_CELLS nearest cells by length fraction; NaN for a median of 0."""
    order = cells["length_fraction"].sort_values(kind="stable").index
    median = cells.loc[order, "syn"].rolling(LOCAL_CELLS, center=True, min_periods=LOCAL_CELLS // 2 + 1).median()
    return (cells.loc[order, "syn"] / median.replace(0, np.nan)).reindex(cells.index)


def describe(cells):
    syn = cells["syn"]
    row = {"cells": len(cells), "synapses": int(syn.sum()), "mean": syn.mean(), "sd": syn.std(),
           "median": syn.median(), "p95": syn.quantile(0.95), "p99": syn.quantile(0.99), "max": int(syn.max()),
           "zero": int((syn == 0).sum())}
    row.update({f"above_{limit}": int((syn > limit).sum()) for limit in LIMITS})
    row["above_local"] = int((cells["syn_local"] > LOCAL_FACTOR).sum())
    for column in ("n_rel", "n_pixels"):
        valid = cells[column].notna()
        row[f"rho_{column}"] = spearmanr(syn[valid], cells.loc[valid, column]).statistic
    return row


def transitions(output, cochlea, cells):
    """Per detection: its state in the base and in the version (row cell, other label, absent)."""
    base = read_tsv(work_file(output, cochlea, "base.tsv"))
    version = read_tsv(os.path.join(synapse_folder(output, cochlea), "default.tsv"))
    compared = base.merge(version, on="spot_id", how="left", suffixes=("", "_version"))

    def state(ids, distances, variant):
        row = cells.loc[cells["variant"] == variant, "label_id"]
        return np.where(ids.isna(), "absent", np.where(ids.isin(row) & (distances <= SYNAPSE_DISTANCE), "row",
                                                       "other"))

    before = state(compared["matched_ihc"], compared["distance_to_ihc"], "C0")
    after = state(compared["matched_ihc_version"], compared["distance_to_ihc_version"], "pp1")
    moved = (before == "row") & (after == "row") & (compared["matched_ihc"] != compared["matched_ihc_version"])
    labels = pd.Series([f"{b} -> {a}" for b, a in zip(before, after)])
    labels[moved.values] = "row -> other row cell"
    labels[((before == "row") & (after == "row") & ~moved).values] = "row -> same row cell"
    return labels.value_counts().rename_axis("transition").reset_index(name="detections").assign(cochlea=cochlea)


def typical_limits(cells):
    """The synapse count of the typical base cells (normal class, one top and one bottom tip; shape file)."""
    rows = []
    parts = []
    for cochlea in cells["cochlea"].unique():
        shape = read_tsv(shape_file(cochlea))
        typical = shape.loc[shape["typical"], "label_id"].astype("int64")
        base = cells[(cells["cochlea"] == cochlea) & (cells["variant"] == "C0")]
        parts.append(base[base["label_id"].isin(typical)])
    typical = pd.concat(parts, ignore_index=True)
    thirds = pd.cut(typical["length_fraction"], [0, 1 / 3, 2 / 3, 1], include_lowest=True,
                    labels=["apex 0-0.33", "middle 0.33-0.67", "base 0.67-1"])
    groups = [("all", typical)] + [(c, typical[typical["cochlea"] == c]) for c in typical["cochlea"].unique()]
    groups += [(str(t), typical[thirds == t]) for t in thirds.cat.categories]
    for name, part in groups:
        syn = part["syn"]
        rows.append({"group": name, "cells": len(part), "mean": syn.mean(), "sd": syn.std(), "median": syn.median(),
                     "p90": syn.quantile(0.9), "p95": syn.quantile(0.95), "p99": syn.quantile(0.99),
                     "max": int(syn.max()), **{f"above_{limit}": float((syn > limit).mean()) for limit in LIMITS},
                     "above_local": float((part["syn_local"] > LOCAL_FACTOR).mean())})
    return pd.DataFrame(rows)


def shape_file(cochlea):
    return os.path.join(SHAPE_FILES, f"row_cells_{cochlea}_{model_version(cochlea)}.tsv")


def analyse(output, cochlea_list, prefix="step4"):
    """The tables <prefix>_{cells,summary,bins,transitions,typical}.tsv. 'typical' needs the shape files of all
    cochleae (`shape_file`); step 5 (the test cochleae) has none."""
    cells = pd.concat([row_cells(output, cochlea, variant) for cochlea in cochlea_list for variant in ("C0", "pp1")],
                      ignore_index=True)
    cells["syn_local"] = cells.groupby(["cochlea", "variant"], group_keys=False)[["syn", "length_fraction"]].apply(
        local_ratio)
    cells.to_csv(os.path.join(output, f"{prefix}_cells.tsv"), sep="\t", index=False)

    rows = []
    for (cochlea, variant), part in cells.groupby(["cochlea", "variant"], sort=False):
        row = {"cochlea": cochlea, "variant": variant, **describe(part)}
        for name, subset in (("doubtful", part[part["doubtful"]]), ("reliable", part[~part["doubtful"]])):
            row[f"cells_{name}"] = len(subset)
            row[f"mean_{name}"] = subset["syn"].mean() if len(subset) else np.nan
        rows.append(row)
    summary = pd.DataFrame(rows)

    bins = cells.assign(bin=pd.cut(cells["length_fraction"], np.linspace(0, 1, N_BINS + 1), include_lowest=True,
                                   labels=np.round(np.arange(N_BINS) / N_BINS + 0.5 / N_BINS, 2)))
    bins = bins.groupby(["cochlea", "variant", "bin"], observed=False)["syn"].agg(["size", "sum", "mean"])
    bins = bins.rename(columns={"size": "cells", "sum": "synapses"}).reset_index()
    wide = bins.pivot_table(index=["cochlea", "bin"], columns="variant", values=["cells", "synapses", "mean"],
                            observed=False)
    wide.columns = [f"{value}_{variant}" for value, variant in wide.columns]
    wide = wide.reset_index()
    wide["mean_delta"] = wide["mean_pp1"] - wide["mean_C0"]

    moves = pd.concat([transitions(output, cochlea, cells) for cochlea in cochlea_list], ignore_index=True)
    moves = moves.pivot_table(index="transition", columns="cochlea", values="detections", fill_value=0)
    moves["all"] = moves.sum(axis=1)
    tables = {"summary": summary, "bins": wide, "transitions": moves.reset_index()}
    if all(os.path.exists(shape_file(cochlea)) for cochlea in cochlea_list):
        tables["typical"] = typical_limits(cells)

    for name, table in tables.items():
        table.to_csv(os.path.join(RESULTS, f"{prefix}_{name}.tsv"), sep="\t", index=False)
        table.to_csv(os.path.join(output, f"{prefix}_{name}.tsv"), sep="\t", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(summary.round(3).to_string(index=False))
        print(wide.round(2).to_string(index=False))
        print(moves.to_string())
        if "typical" in tables:
            print(tables["typical"].round(2).to_string(index=False))


# Step upload.

def upload(output, cochlea_list, confirm):
    """The table folder to the bucket and the spot source in the S3 dataset.json; without --confirm, print only."""
    for cochlea in cochlea_list:
        name = version_source(cochlea)
        remote = f"{RCLONE_REMOTE}/{cochlea}"
        repair = repair_command(output, cochlea)
        preflight(output, cochlea, name, repair, confirm)
        run_command(["rclone", "copy", synapse_folder(output, cochlea), f"{remote}/tables/{name}"], confirm)
        preview = os.path.join(output, f"dataset_{cochlea}_{name}.json")
        run_command(repair + ["-o", preview], confirm)
        if not confirm:
            continue
        check_repair(f"{remote}/dataset.json", preview, name, "spots")
        run_command(repair, confirm)
        store, fs = get_s3_path(f"{cochlea}/tables/{name}")
        root = store.path.rstrip("/")
        remote_files = {os.path.relpath(key, root) for key in fs.find(root)}
        local_files = set(chunk_files(synapse_folder(output, cochlea)))
        same = read_table(f"{cochlea}/tables/{name}/default.tsv", s3=True).equals(
            read_tsv(os.path.join(synapse_folder(output, cochlea), "default.tsv")))
        print(f"{cochlea} {name}: {len(local_files)} local files, {len(remote_files)} in the bucket, equal: "
              f"{local_files == remote_files}; table equal: {same}")


# Step readers.

def readers(output, cochlea_list, cells="step4_cells.tsv", results="step4_readers.tsv"):
    """`get_mapped_table` and `get_synapse_table` on the uploaded sources give the counts of `analyse`.

    `cells` is the cell table of `analyse` in the output folder; `results` is the results table of this check.
    """
    cells = read_tsv(os.path.join(output, cells))
    s3 = create_s3_target()
    rows = []
    for cochlea in cochlea_list:
        mapped = get_mapped_table(s3, cochlea, "IHC", version_name(cochlea))
        synapses = get_synapse_table(s3, cochlea, version_source(cochlea), mapped["label_id"], stain=STAIN)
        mapped = add_synapses_per_ihc(mapped, synapses).set_index("label_id")
        local = cells[(cells["cochlea"] == cochlea) & (cells["variant"] == "pp1")].set_index("label_id")["syn"]
        common_ids = mapped.index.intersection(local.index)
        rows.append({"cochlea": cochlea, "mapped": len(mapped), "local": len(local), "common": len(common_ids),
                     "counts_equal": bool((mapped.loc[common_ids, "syn_per_IHC"] == local.loc[common_ids]).all()),
                     "synapses": len(synapses), "without_signal": int(synapses["signal"].isna().sum()),
                     "mean_mapped": mapped["syn_per_IHC"].mean(), "mean_local": local.mean()})
        print(rows[-1])
    table = update_results(results, pd.DataFrame(rows))
    if not (table["counts_equal"].all() and (table["without_signal"] == 0).all()):
        raise RuntimeError("The readers differ from the local counts.")


# Step record.

def record_cochlea(output, cochlea, checks="step4_check.tsv", summary="step4_summary.tsv"):
    """The record of a synapse version. `checks` and `summary` are the results tables of `check` and `analyse`."""
    with open(work_file(output, cochlea, "match.json")) as f:
        info = json.load(f)
    if info["uncommitted"]:
        raise RuntimeError(f"The match of {cochlea} ran with uncommitted code; commit and match again.")
    checks = read_tsv(os.path.join(RESULTS, checks))
    checks = checks[checks["cochlea"] == cochlea]
    if len(checks) == 0 or not checks["pass"].all():
        raise RuntimeError(f"The synapses of {cochlea} have no passed check.")
    summary = read_tsv(os.path.join(RESULTS, summary))
    summary = summary[summary["cochlea"] == cochlea].set_index("variant")
    name = info["source"]
    record = {
        "dataset_name": cochlea,
        "synapse_source": name,
        "base_synapse_source": info["base_source"],
        "ihc_source": info["ihc_source"],
        "ihc_record": f"reproducibility/postprocessing/{cochlea}_{info['ihc_source']}.json",
        "date": info["date"],
        "code_commit": info["commit"],
        "method": {
            "detection": "none: the detections of the base synapse source",
            "matching": "the base table matched again to the s0 labels of the IHC source",
            "function": "flamingo_tools.segmentation.synapse_detection.map_and_filter_detections",
            "script": "scripts/ihc_postprocessing/synapse_version.py (steps match, check)",
            "max_distance_um": SYNAPSE_DISTANCE,
            "voxel_size_um": VOXEL_SIZE,
            "exact": "The foreground of the IHC source is a subset of the base foreground, so the base table holds "
                     "every detection within max_distance of the IHC source.",
            "spot_intensity": "the rows of the base spot-intensity table for the kept spots; the shell of a spot "
                              "leaves out the cores of all base spots",
        },
        "result": {
            "base_rows": info["base_rows"],
            "rows": info["rows"],
            "dropped": info["dropped"],
            "id_changed": info["id_changed"],
            "row_cells_base": int(summary.loc["C0", "cells"]),
            "row_cells": int(summary.loc["pp1", "cells"]),
            "row_synapses_base": int(summary.loc["C0", "synapses"]),
            "row_synapses": int(summary.loc["pp1", "synapses"]),
            "synapses_per_ihc_base": round(float(summary.loc["C0", "mean"]), 3),
            "synapses_per_ihc": round(float(summary.loc["pp1", "mean"]), 3),
        },
    }
    os.makedirs(RECORDS, exist_ok=True)
    path = os.path.join(RECORDS, f"{cochlea}_{name}.json")
    with open(path, "w") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    print(path)


STEPS = ["match", "check", "analyse", "upload", "readers", "record"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=STEPS)
    parser.add_argument("-o", "--output", default=DEFAULT_OUTPUT, help="Output folder (the folder of step 3).")
    parser.add_argument("--cochleae", nargs="+", default=None,
                        help="The cochleae; match, check, analyse: the MWfLS cochleae; the other steps: the pilot.")
    parser.add_argument("--confirm", action="store_true",
                        help="upload: run the commands. Without it, the commands are only printed.")
    args = parser.parse_args()
    if args.step in ("match", "check", "analyse"):
        cochlea_list = args.cochleae or MWFLS
        {"match": match, "check": check, "analyse": analyse}[args.step](args.output, cochlea_list)
        return
    cochlea_list = args.cochleae or PILOT
    if args.step == "upload":
        upload(args.output, cochlea_list, args.confirm)
    elif args.step == "readers":
        readers(args.output, cochlea_list)
    elif args.step == "record":
        for cochlea in cochlea_list:
            record_cochlea(args.output, cochlea)


if __name__ == "__main__":
    main()
