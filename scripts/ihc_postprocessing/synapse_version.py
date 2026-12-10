"""The synapse table of a post-processed IHC version (README, "Method"); `apply_version.py` runs it.

The version only relabels or removes voxels of its base, so its foreground is a subset of the base foreground (check
2). Thus the base synapse table (for example `synapse_v12_ihc_v11b`) holds every detection within SYNAPSE_DISTANCE
of a version voxel. The synapse table of the version (`synapse_v12_ihc_v11b_pp1`) is the base table, matched again to
the version with the production rule (`map_and_filter_detections`). No new detection is necessary.

- match_cochlea: the base table matched to the local base (regression) and to the local version; writes the table of
  the version and its CTBP2 spot-intensity rows into <output>/mobie/<cochlea>/tables/<source>.
- check_cochlea: the regression, the foreground subset and the consistency of the new matches.
- summary: the synapses per IHC of the base row and of the version row.
- upload, readers, record_cochlea: the upload, the figure readers on the uploaded source, and the record.
"""
import json
import os
import time

import numpy as np
import pandas as pd
import zarr
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from flamingo_tools.postprocessing.ihc_cochlea_correction import chunk_slice, pyramid_scales, version_patches
from flamingo_tools.postprocessing.ihc_quality import ihc_row_quality
from flamingo_tools.s3_utils import BUCKET_NAME, create_s3_target, default_table_path, read_table
from flamingo_tools.segmentation.synapse_detection import map_and_filter_detections

from common import RECORDS, VOXEL_SIZE, production_path_components, production_row, tonotopic_path, version_name
from correct_cochlea import load_correction, row_components
from data import add_synapses_per_ihc, counted_synapses, get_mapped_table, get_synapse_table, spot_intensity_name
from endpoints import MANY_SYNAPSES, SYNAPSE_DISTANCE
from version_source import (
    base_folder, code_commit, correction_name, table_folder, upload_source, version_folder,
)

SYNAPSE_MODEL = "synapse_v12"
STAIN = "CTBP2"
MATCH_COLUMNS = ["matched_ihc", "distance_to_ihc"]
# The tolerance of a distance comparison in um: the tables store 4 decimals.
DISTANCE_TOLERANCE = 1e-4
# The synapse limits of the tail report; MANY_SYNAPSES is the limit of the crop endpoint.
LIMITS = (15, 20, MANY_SYNAPSES)
# The relative tail: a cell with more than LOCAL_FACTOR times the median synapse count of the LOCAL_CELLS nearest row
# cells along the row (itself included). A merge of two cells doubles the count.
LOCAL_CELLS = 21
LOCAL_FACTOR = 2.0


def synapse_name(ihc_source):
    return f"{SYNAPSE_MODEL}_{ihc_source.lower()}"


def base_source(base):
    return synapse_name(base)


def version_source(base):
    return synapse_name(version_name(base))


def synapse_folder(output, cochlea, base):
    return os.path.join(output, "mobie", cochlea, "tables", version_source(base))


def work_file(output, cochlea, name):
    folder = os.path.join(output, "synapses")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"{cochlea}_{name}")


def read_tsv(path):
    return pd.read_csv(path, sep="\t")


def has_base_table(cochlea, base):
    return create_s3_target().exists(f"{BUCKET_NAME}/{default_table_path(cochlea, base_source(base), s3=True)}")


# Match.

def rematch(synapses, folder):
    """The synapses matched to the finest labels of a local OME-Zarr folder; the columns and the order of the input."""
    group = zarr.open_group(folder, mode="r")
    segmentation = group[pyramid_scales(group)[0]]
    spots = synapses.drop(columns=MATCH_COLUMNS).copy()
    matched = map_and_filter_detections(segmentation, spots, SYNAPSE_DISTANCE, voxel_size=(VOXEL_SIZE,) * 3,
                                        verbose=False)
    return matched[list(synapses.columns)].reset_index(drop=True)


def match_cochlea(output, cochlea, base):
    commit, uncommitted = code_commit()
    if uncommitted:
        print("Warning: the code has uncommitted changes; the record refuses this match.")
    base_name, name = base_source(base), version_source(base)
    base_table = read_table(default_table_path(cochlea, base_name, s3=True), s3=True)
    base_table.to_csv(work_file(output, cochlea, "base.tsv"), sep="\t", index=False)
    start = time.time()
    regression = rematch(base_table, base_folder(output, cochlea, base))
    seconds_base = time.time() - start
    start = time.time()
    version = rematch(base_table, version_folder(output, cochlea, base))
    seconds_version = time.time() - start
    regression.to_csv(work_file(output, cochlea, "regression.tsv"), sep="\t", index=False, float_format="%.4f")

    folder = synapse_folder(output, cochlea, base)
    os.makedirs(folder, exist_ok=True)
    version.to_csv(os.path.join(folder, "default.tsv"), sep="\t", index=False, float_format="%.4f")
    intensity_path = f"{cochlea}/tables/{base_name}/{spot_intensity_name(STAIN, base_name)}"
    intensity_rows = None
    if create_s3_target().exists(f"{BUCKET_NAME}/{intensity_path}"):
        intensity = read_table(intensity_path, s3=True)
        intensity.to_csv(work_file(output, cochlea, "base_intensity.tsv"), sep="\t", index=False)
        intensity = intensity[intensity["spot_id"].isin(version["spot_id"])]
        intensity.to_csv(os.path.join(folder, spot_intensity_name(STAIN, name)), sep="\t", index=False)
        intensity_rows = len(intensity)

    compared = base_table.merge(version, on="spot_id", how="left", suffixes=("", "_version"))
    kept = compared["matched_ihc_version"].notna()
    info = {"cochlea": cochlea, "base_source": base_name, "source": name, "ihc_source": version_name(base),
            "commit": commit, "uncommitted": uncommitted, "date": time.strftime("%Y-%m-%d"),
            "base_rows": len(base_table), "rows": len(version), "dropped": int((~kept).sum()),
            "id_changed": int((kept & (compared["matched_ihc"] != compared["matched_ihc_version"])).sum()),
            "distance_changed": int((kept & ((compared["distance_to_ihc"] - compared["distance_to_ihc_version"]).abs()
                                             > DISTANCE_TOLERANCE)).sum()),
            "intensity_rows": intensity_rows, "seconds_base": seconds_base, "seconds_version": seconds_version}
    with open(work_file(output, cochlea, "match.json"), "w") as f:
        json.dump(info, f)
    print(info)
    return info


# Check.

def foreground_added(output, cochlea, base):
    """The voxels that are foreground in the version and background in the base, on every written chunk."""
    group = zarr.open_group(base_folder(output, cochlea, base), mode="r")
    scale = pyramid_scales(group)[0]
    with open(os.path.join(output, f"build_{cochlea}.json")) as f:
        written = json.load(f)["written"][scale]
    base_array = group[scale]
    version = zarr.open_group(version_folder(output, cochlea, base), mode="r")[scale]
    added = 0
    for index in written:
        box = chunk_slice(index, base_array.chunks, base_array.shape)
        added += int(((np.asarray(version[box]) > 0) & (np.asarray(base_array[box]) == 0)).sum())
    return added, len(written)


def check_cochlea(output, cochlea, base):
    """The 7 checks of a synapse version: one row per check with 'pass' and a JSON 'detail'."""
    rows = []

    def record(check, passed, **detail):
        rows.append({"cochlea": cochlea, "check": check, "pass": bool(passed), "detail": json.dumps(detail)})
        print(rows[-1])

    base_table = read_tsv(work_file(output, cochlea, "base.tsv"))
    regression = read_tsv(work_file(output, cochlea, "regression.tsv"))
    version = read_tsv(os.path.join(synapse_folder(output, cochlea, base), "default.tsv"))

    # 1. The re-match of the base table to the base volume gives the base table.
    same_spots = regression["spot_id"].equals(base_table["spot_id"])
    ids_equal = same_spots and (regression["matched_ihc"].values == base_table["matched_ihc"].values).all()
    difference = float((regression["distance_to_ihc"] - base_table["distance_to_ihc"]).abs().max()) \
        if same_spots else None
    record("regression: base re-match equals the base table",
           ids_equal and difference <= DISTANCE_TOLERANCE, rows=len(regression), base_rows=len(base_table),
           max_distance_difference=difference)

    # 2. The version adds no foreground; the build wrote every changed chunk (check 1 of the version).
    added, chunks = foreground_added(output, cochlea, base)
    record("version foreground is a subset of the base foreground", added == 0, written_chunks=chunks,
           voxels_added=added)

    # 3. The spots of the version are base spots at the same position.
    compared = base_table.merge(version, on="spot_id", how="left", suffixes=("", "_version"))
    kept = compared["matched_ihc_version"].notna()
    positions = all((compared.loc[kept, axis] == compared.loc[kept, f"{axis}_version"]).all() for axis in "xyz")
    record("version spots are base spots at the same position",
           version["spot_id"].isin(base_table["spot_id"]).all() and version["spot_id"].is_unique and positions,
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
    labels = read_tsv(os.path.join(table_folder(output, cochlea, base), "default.tsv"))["label_id"]
    record("matched ids are labels of the version", version["matched_ihc"].isin(labels).all(),
           unknown=int((~version["matched_ihc"].isin(labels)).sum()))

    # 7. The spot-intensity rows are the base rows of the kept spots.
    path = os.path.join(synapse_folder(output, cochlea, base), spot_intensity_name(STAIN, version_source(base)))
    if os.path.exists(path):
        intensity = read_tsv(path).reset_index(drop=True)
        base_intensity = read_tsv(work_file(output, cochlea, "base_intensity.tsv"))
        expected = base_intensity[base_intensity["spot_id"].isin(version["spot_id"])].reset_index(drop=True)
        record("spot-intensity rows equal the base rows", intensity.equals(expected), rows=len(intensity),
               base_rows=len(base_intensity), spots_without_row=int((~version["spot_id"].isin(
                   intensity["spot_id"])).sum()))
    return rows


# Summary.

def row_cells(output, cochlea, base, variant):
    """The row cells of the base ("C0") or of the version ("pp1"), with their counted synapses.

    Columns: label_id, n_pixels, n_rel (relative to the 21 nearest row cells, `ihc_row_quality` on the base path),
    length_fraction (tonotopic path of the base), window (owner window of the base label), doubtful, syn.
    """
    base_table, base_ids, path = production_row(cochlea, base)
    components = row_components(cochlea, base)
    tables = table_folder(output, cochlea, base)
    if variant == "C0":
        table, row_ids = base_table, base_ids
        synapses = read_tsv(work_file(output, cochlea, "base.tsv"))
    else:
        table = read_tsv(os.path.join(tables, "default.tsv"))
        row_ids = table.loc[table["component_labels"].isin(components), "label_id"].values.astype("int64")
        synapses = read_tsv(os.path.join(synapse_folder(output, cochlea, base), "default.tsv"))
    objects, _ = ihc_row_quality(table, components, path=path,
                                 path_components=production_path_components(cochlea, base))
    objects = objects[objects["class"] != "extra"].set_index("label_id")
    cells = table[table["label_id"].isin(row_ids)].copy()
    cells["label_id"] = cells["label_id"].astype("int64")
    cells = add_synapses_per_ihc(cells, counted_synapses(synapses, row_ids, SYNAPSE_DISTANCE))
    cells["n_rel"] = objects["n_rel"].reindex(cells["label_id"]).values
    points, values = tonotopic_path(cochlea, base)
    cells["length_fraction"] = values[cKDTree(points).query(cells[["anchor_x", "anchor_y", "anchor_z"]].values)[1], 1]

    changes = read_tsv(os.path.join(tables, "changes.tsv"))
    windows = read_tsv(os.path.join(tables, "windows.tsv")).set_index("window")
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


def summary(output, cochlea_list, base):
    """The row cells of the base and the version, and per row the synapses per IHC (all, doubtful, reliable)."""
    cells = pd.concat([row_cells(output, cochlea, base, variant) for cochlea in cochlea_list
                       for variant in ("C0", "pp1")], ignore_index=True)
    cells["syn_local"] = cells.groupby(["cochlea", "variant"], group_keys=False)[["syn", "length_fraction"]].apply(
        local_ratio)
    rows = []
    for (cochlea, variant), part in cells.groupby(["cochlea", "variant"], sort=False):
        row = {"cochlea": cochlea, "variant": variant, **describe(part)}
        for name, subset in (("doubtful", part[part["doubtful"]]), ("reliable", part[~part["doubtful"]])):
            row[f"cells_{name}"] = len(subset)
            row[f"mean_{name}"] = subset["syn"].mean() if len(subset) else np.nan
        rows.append(row)
    return cells, pd.DataFrame(rows)


# Upload, readers, record.

def upload(output, cochlea, base, confirm):
    name = version_source(base)
    return upload_source(output, cochlea, name, [(synapse_folder(output, cochlea, base), f"tables/{name}")], "spots",
                         confirm)


def readers(cochlea_list, base, cells):
    """`get_mapped_table` and `get_synapse_table` on the uploaded sources give the counts of `summary` (`cells`)."""
    s3 = create_s3_target()
    rows = []
    for cochlea in cochlea_list:
        mapped = get_mapped_table(s3, cochlea, "IHC", version_name(base))
        synapses = get_synapse_table(s3, cochlea, version_source(base), mapped["label_id"], stain=STAIN)
        mapped = add_synapses_per_ihc(mapped, synapses).set_index("label_id")
        local = cells[(cells["cochlea"] == cochlea) & (cells["variant"] == "pp1")].set_index("label_id")["syn"]
        common_ids = mapped.index.intersection(local.index)
        rows.append({"cochlea": cochlea, "mapped": len(mapped), "local": len(local), "common": len(common_ids),
                     "counts_equal": bool((mapped.loc[common_ids, "syn_per_IHC"] == local.loc[common_ids]).all()),
                     "synapses": len(synapses), "without_signal": int(synapses["signal"].isna().sum()),
                     "mean_mapped": mapped["syn_per_IHC"].mean(), "mean_local": local.mean()})
        print(rows[-1])
    return pd.DataFrame(rows)


def record_cochlea(output, cochlea, checks, summary_table):
    """The record of a synapse version. `checks` and `summary_table` are the tables of `check_cochlea` and
    `summary`."""
    with open(work_file(output, cochlea, "match.json")) as f:
        info = json.load(f)
    if info["uncommitted"]:
        raise RuntimeError(f"The match of {cochlea} ran with uncommitted code; commit and match again.")
    checks = checks[checks["cochlea"] == cochlea]
    if len(checks) == 0 or not checks["pass"].all():
        raise RuntimeError(f"The synapses of {cochlea} have no passed check.")
    counts = summary_table[summary_table["cochlea"] == cochlea].set_index("variant")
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
            "script": "scripts/ihc_postprocessing/apply_version.py (step synapses)",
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
            "row_cells_base": int(counts.loc["C0", "cells"]),
            "row_cells": int(counts.loc["pp1", "cells"]),
            "row_synapses_base": int(counts.loc["C0", "synapses"]),
            "row_synapses": int(counts.loc["pp1", "synapses"]),
            "synapses_per_ihc_base": round(float(counts.loc["C0", "mean"]), 3),
            "synapses_per_ihc": round(float(counts.loc["pp1", "mean"]), 3),
        },
    }
    path = os.path.join(RECORDS, f"{cochlea}_{name}.json")
    with open(path, "w") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    print(path)
