"""Step 3 of the IHC count post-processing: the versioned segmentation IHC_v11b_pp1 (README section 18).

The version is the base segmentation with the full-row correction C1 of step 2 and the settings of all D animals.
A row label that C1 removes keeps its voxels and its id, with component 0 (`version_patches`). The check of the
window references (`check_references`) is a report only: its doubtful windows mark row stretches with a doubtful
count. The correction does not change.

Steps:
- correct: C1 on the 23 rows; per row the correction, the reference report per window and the row counts. The
  MWfLS rows (all-D settings in step 2 too) must equal the C1 runs of step 2r.
- pyramid_rule: the order 0 rule of the label pyramid (`downscale_indices`) on all chunks of the base.
- build: the version of a cochlea in a local copy of the bucket layout (<output>/mobie/<cochlea>/...).
- check: the version against the base, the patches, the pyramid rule and its table.
- upload: the version to the bucket and its source in the S3 dataset.json, only with --confirm (ask Martin).
- record: the record of the version, reproducibility/postprocessing/<cochlea>_<version>.json.
"""
import argparse
import json
import os
import shutil
import subprocess
import time

import numpy as np
import pandas as pd
import zarr
from scipy.spatial import cKDTree

from flamingo_tools.postprocessing.ihc_cochlea_correction import (
    MIN_SUPPORT, N_NEIGHBOURS, REFERENCE_RANGE, TABLE_COLUMNS, UNRELIABLE_DISTANCE, apply_patches, coarse_chunks,
    corrected_row, downscale_chunk, measure_label, removed_labels, update_pyramid, version_patches, version_table,
    write_label_patches,
)
from flamingo_tools.s3_utils import BUCKET_NAME, SERVICE_ENDPOINT, get_s3_path, read_table

from common import COLUMNS, SPLIT_FILE, VOXEL_SIZE, model_version, production_row
from correct_cochlea import (
    ALL_D, MWFLS, REFERENCE_PREFIX, SCREEN_CLASSES, WINDOW_SETTINGS, cochlea_screen, cochleae, corrected_quality,
    load_correction, quality_counts, row_components, run_cochlea, save_correction, whole_name,
)
from correct_cochlea import DEFAULT_OUTPUT as STEP2_OUTPUT
from shape_files import tonotopic_path

RESULTS = os.path.dirname(SPLIT_FILE)
DEFAULT_OUTPUT = os.path.expanduser("~/Documents/lightsheet-cochlea/ihc_postprocessing/step3_2026-12")
# The name of the version: <base>_pp1. A new method version gets a new suffix; a name is never reused.
SUFFIX = "pp1"
SCALES = [f"s{i}" for i in range(7)]
PILOT = ["M_AMD_000126_R"]
VARIANT = "C1"
RCLONE_REMOTE = f"cochlea-lightsheet:{BUCKET_NAME}"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RECORDS = os.path.join(ROOT, "reproducibility", "postprocessing")


def version_name(cochlea):
    return f"{model_version(cochlea)}_{SUFFIX}"


def correction_name(cochlea):
    return f"step3_{cochlea}_{VARIANT}"


# Step correct.

def window_report(cochlea, run):
    """The reference report per window, with the owned row instances, their output labels and length fractions."""
    table, _, _ = production_row(cochlea)
    anchors = table.set_index(table["label_id"].astype("int64"))[COLUMNS]
    points, values = tonotopic_path(cochlea)
    tree = cKDTree(points)
    changes = run["correction"].changes
    report = run["references"].set_index("window")
    rows = []
    for window in run["windows"]:
        fractions = values[tree.query(anchors.loc[window.owned].values)[1], 1]
        owned = changes[changes["window"] == window.index]
        outputs = {i for ids in owned["output_ids"] for i in str(ids).split(",") if i and i != "?"}
        rows.append({"cochlea": cochlea, "window": window.index, **report.loc[window.index].to_dict(),
                     "owned": len(window.owned), "removed": int((owned["action"] == "remove").sum()),
                     "output_cells": len(outputs), "lf_min": float(fractions.min()),
                     "lf_max": float(fractions.max())})
    return pd.DataFrame(rows)


def doubtful_stretches(windows):
    """Per row: the doubtful windows, the row instances they own, and the stretches of consecutive ones."""
    rows = []
    for cochlea, group in windows.groupby("cochlea", sort=False):
        group = group.sort_values("window")
        doubtful = group[group["doubtful"]]
        runs = (group["doubtful"] != group["doubtful"].shift()).cumsum()[group["doubtful"]]
        stretches = [f"{part['lf_min'].min():.2f}-{part['lf_max'].max():.2f} ({len(part)} windows)"
                     for _, part in doubtful.groupby(runs)]
        rows.append({"cochlea": cochlea, "windows": len(group), "doubtful_windows": len(doubtful),
                     "unreliable_windows": int(doubtful["unreliable"].sum()),
                     "larger_windows": int((~doubtful["unreliable"]).sum()),
                     "replaced_windows": int(group["replaced"].sum()), "owned": int(group["owned"].sum()),
                     "owned_doubtful": int(doubtful["owned"].sum()),
                     "output_cells_doubtful": int(doubtful["output_cells"].sum()),
                     "fraction_doubtful": doubtful["owned"].sum() / group["owned"].sum(),
                     "stretches_length_fraction": "; ".join(stretches)})
    return pd.DataFrame(rows)


REFERENCE_COLUMNS = ["support", "n_pixels", "length_axis", "length_path", "replaced", "unreliable"]
PATCH_COLUMNS = ["z", "y", "x", "old", "new"]


def mwfls_regression(cochlea, run):
    """A MWfLS row against the C1 run of step 2r (all-D settings): the same patches and window references."""
    saved, _ = load_correction(STEP2_OUTPUT, whole_name(cochlea, VARIANT, REFERENCE_PREFIX))

    def ordered(patches):
        return patches[PATCH_COLUMNS].sort_values(PATCH_COLUMNS).values.astype("int64")

    new, old = ordered(run["correction"].patches), ordered(saved.patches)
    checks = pd.read_csv(os.path.join(STEP2_OUTPUT, f"{REFERENCE_PREFIX}_references.tsv"), sep="\t")
    checks = checks[(checks["cochlea"] == cochlea) & (checks["variant"] == "C1r")].set_index("window")
    report = run["references"].set_index("window")
    same_windows = checks.index.equals(report.index)
    return {"cochlea": cochlea, "patches_equal": bool(new.shape == old.shape and (new == old).all()),
            "references_equal": bool(same_windows and np.allclose(
                report[REFERENCE_COLUMNS].values.astype(float), checks[REFERENCE_COLUMNS].values.astype(float))),
            "patches": len(new), "patches_step2r": len(old)}


def correct_row(output, cochlea):
    """C1 on one row; writes the correction and the per-row tables to <output>/correct."""
    folder = os.path.join(output, "correct")
    os.makedirs(folder, exist_ok=True)
    paths = {name: os.path.join(folder, f"{cochlea}_{name}.tsv") for name in ("windows", "quality", "regression")}
    if all(os.path.exists(p) for name, p in paths.items() if name != "regression"):
        return
    start = time.time()
    run = run_cochlea(STEP2_OUTPUT, cochlea, VARIANT, ALL_D)
    seconds = time.time() - start
    save_correction(output, correction_name(cochlea), run)
    windows = window_report(cochlea, run)
    objects, _ = corrected_quality(STEP2_OUTPUT, cochlea, ALL_D, run["correction"])
    quality = pd.DataFrame([quality_counts(cochlea, "C0", cochlea_screen(STEP2_OUTPUT, cochlea, ALL_D)),
                            quality_counts(cochlea, VARIANT, objects)])
    quality["seconds"] = [0.0, seconds]
    quality["removed"] = [0, len(removed_labels(run["correction"]))]
    if cochlea in MWFLS:
        pd.DataFrame([mwfls_regression(cochlea, run)]).to_csv(paths["regression"], sep="\t", index=False)
    windows.to_csv(paths["windows"], sep="\t", index=False)
    quality.to_csv(paths["quality"], sep="\t", index=False)
    print(quality.to_string(index=False))


def correct(output, cochlea_list):
    for cochlea in cochlea_list:
        correct_row(output, cochlea)
    folder = os.path.join(output, "correct")
    tables = {}
    for name in ("windows", "quality", "regression"):
        parts = [os.path.join(folder, f"{c}_{name}.tsv") for c in cochleae() + MWFLS]
        parts = [pd.read_csv(p, sep="\t") for p in parts if os.path.exists(p)]
        tables[name] = pd.concat(parts, ignore_index=True)
    windows = tables["windows"]
    doubtful = doubtful_stretches(windows)
    quality = tables["quality"]
    step2 = pd.read_csv(os.path.join(STEP2_OUTPUT, "step2_row_quality.tsv"), sep="\t")
    step2 = step2[step2["variant"] == VARIANT].set_index("cochlea")
    quality = quality.merge(doubtful[["cochlea", "doubtful_windows", "owned_doubtful", "output_cells_doubtful"]],
                            on="cochlea", how="left")
    c1 = quality["variant"] == VARIANT
    for column in ("row", "gap_cells", "count"):
        quality.loc[c1, f"{column}_step2"] = step2[column].reindex(quality.loc[c1, "cochlea"]).values
    for name, table in (("references", windows), ("doubtful", doubtful), ("row_quality", quality),
                        ("regression", tables["regression"])):
        table.to_csv(os.path.join(output, f"step3_{name}.tsv"), sep="\t", index=False)
        table.to_csv(os.path.join(RESULTS, f"step3_{name}.tsv"), sep="\t", index=False)
    print(doubtful.round(3).to_string(index=False))
    columns = ["cochlea", "variant", "row", "normal", *SCREEN_CLASSES, "gap_cells", "count", "count_step2",
               "removed", "small_labels", "seconds"]
    print(quality[columns].to_string(index=False))
    print(tables["regression"].to_string(index=False))
    totals = quality.groupby("variant")[["row", "gap_cells", "count"]].sum()
    print(totals)


# Local copies of the base and the version, in the layout of the bucket.

def base_folder(output, cochlea):
    return os.path.join(output, "base", cochlea, "images", "ome-zarr", f"{model_version(cochlea)}.ome.zarr")


def version_folder(output, cochlea):
    return os.path.join(output, "mobie", cochlea, "images", "ome-zarr", f"{version_name(cochlea)}.ome.zarr")


def table_folder(output, cochlea):
    return os.path.join(output, "mobie", cochlea, "tables", version_name(cochlea))


def chunk_files(folder):
    """The files of a zarr v2 folder by their relative path; the metadata files start with a dot."""
    files = {}
    for root, _, names in os.walk(folder):
        for name in names:
            path = os.path.join(root, name)
            files[os.path.relpath(path, folder)] = path
    return files


def stored_chunks(folder, scale):
    """The stored chunks of a level of a local zarr v2 folder ('/' separator)."""
    return {tuple(int(p) for p in key.split("/")[1:]) for key in chunk_files(folder)
            if key.startswith(scale + "/") and not os.path.basename(key).startswith(".")}


def download_base(output, cochlea):
    """The base source from the bucket, copied once; the number of files must equal that in the bucket."""
    folder = base_folder(output, cochlea)
    store, fs = get_s3_path(f"{cochlea}/images/ome-zarr/{model_version(cochlea)}.ome.zarr")
    remote = store.path.rstrip("/")
    remote_files = [key for key in fs.find(remote) if not key.endswith("/")]
    if not os.path.exists(folder):
        os.makedirs(os.path.dirname(folder), exist_ok=True)
        start = time.time()
        fs.get(remote + "/", folder + "/", recursive=True)
        print(f"{cochlea}: downloaded {len(remote_files)} files in {time.time() - start:.0f} s")
    if len(chunk_files(folder)) != len(remote_files):
        raise RuntimeError(f"{folder} has {len(chunk_files(folder))} files, the bucket {len(remote_files)}.")
    return folder


# Step pyramid_rule (also used by check).

def pyramid_mismatches(folder):
    """Each level against the rule applied to the previous level, on every chunk that holds or samples data."""
    group = zarr.open_group(folder, mode="r")
    rows = []
    for fine_name, coarse_name in zip(SCALES[:-1], SCALES[1:]):
        fine, coarse = group[fine_name], group[coarse_name]
        chunks = stored_chunks(folder, coarse_name) | coarse_chunks(fine, coarse, stored_chunks(folder, fine_name))
        different, voxels, chunks_different = 0, 0, 0
        for index in sorted(chunks):
            expected = downscale_chunk(fine, coarse, index)
            stored = np.asarray(coarse[tuple(slice(i * c, min((i + 1) * c, n))
                                             for i, c, n in zip(index, coarse.chunks, coarse.shape))])
            n = int((expected != stored).sum())
            different += n
            chunks_different += n > 0
            voxels += int(((expected > 0) | (stored > 0)).sum())
        rows.append({"level": coarse_name, "chunks": len(chunks), "chunks_different": chunks_different,
                     "voxels_foreground": voxels, "voxels_different": different})
    return pd.DataFrame(rows)


def pyramid_rule(output, cochlea_list):
    tables = []
    for cochlea in cochlea_list:
        start = time.time()
        table = pyramid_mismatches(download_base(output, cochlea)).assign(
            cochlea=cochlea, source=model_version(cochlea))
        print(table.to_string(index=False), f"{time.time() - start:.0f} s")
        tables.append(table)
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(os.path.join(RESULTS, "step3_pyramid_rule.tsv"), sep="\t", index=False)
    if table["voxels_different"].any():
        raise RuntimeError("The pyramid rule does not reproduce the base; stop and report.")


# Step build.

def base_table(cochlea):
    return read_table(f"{cochlea}/tables/{model_version(cochlea)}/default.tsv", s3=True)


def edit_attributes(path, edit):
    with open(path) as f:
        attributes = json.load(f)
    edit(attributes)
    with open(path, "w") as f:
        json.dump(attributes, f, indent=4)


def code_commit():
    """The commit of the repository and whether the package or this folder has uncommitted changes."""
    def git(*arguments):
        return subprocess.run(["git", "-C", ROOT, *arguments], capture_output=True, text=True, check=True).stdout

    changed = git("status", "--porcelain", "--untracked-files=no", "--", "flamingo_tools", "scripts/ihc_postprocessing")
    return git("rev-parse", "HEAD").strip(), bool(changed.strip())


def build_cochlea(output, cochlea, overwrite=False):
    commit, uncommitted = code_commit()
    if uncommitted:
        print("Warning: the code has uncommitted changes; the step record refuses this build.")
    base = download_base(output, cochlea)
    folder = version_folder(output, cochlea)
    if os.path.exists(folder):
        if not overwrite:
            raise FileExistsError(f"{folder} exists; use --overwrite.")
        shutil.rmtree(folder)
    shutil.copytree(base, folder)
    correction, _ = load_correction(output, correction_name(cochlea))
    patches = version_patches(correction)
    group = zarr.open_group(folder, mode="r+")
    start = time.time()
    written = write_label_patches(group["s0"], patches)
    changed = update_pyramid(group, written, SCALES)
    write_seconds = time.time() - start
    base_rows = base_table(cochlea)
    start = time.time()
    table = version_table(base_rows, correction, patches, group["s0"], VOXEL_SIZE)
    table_seconds = time.time() - start

    name = version_name(cochlea)
    edit_attributes(os.path.join(folder, ".zattrs"),
                    lambda attributes: attributes["multiscales"][0].update(name=name))
    max_id = int(table["label_id"].max())
    edit_attributes(os.path.join(folder, "s0", ".zattrs"),
                    lambda attributes: attributes.update(maxId=max(int(attributes.get("maxId", 0)), max_id)))

    tables = table_folder(output, cochlea)
    os.makedirs(tables, exist_ok=True)
    table[TABLE_COLUMNS].to_csv(os.path.join(tables, "default.tsv"), sep="\t", index=False)
    correction.changes.to_csv(os.path.join(tables, "changes.tsv"), sep="\t", index=False)
    windows = pd.read_csv(os.path.join(output, "correct", f"{cochlea}_windows.tsv"), sep="\t")
    windows.drop(columns="cochlea").to_csv(os.path.join(tables, "windows.tsv"), sep="\t", index=False)

    info = {"cochlea": cochlea, "base": model_version(cochlea), "version": name, "commit": commit,
            "uncommitted": uncommitted, "date": time.strftime("%Y-%m-%d"),
            "patches_correction": len(correction.patches), "patches_version": len(patches),
            "removed": removed_labels(correction).tolist(), "max_id": max_id,
            "write_seconds": write_seconds, "table_seconds": table_seconds,
            "written": {scale: sorted(list(index) for index in changed[scale]) for scale in SCALES}}
    with open(os.path.join(output, f"build_{cochlea}.json"), "w") as f:
        json.dump(info, f)
    summary = build_summary(output, info)
    print(summary)
    return summary


def build_summary(output, info):
    """The row of a build in the results table: the build record without the chunk lists, with the chunk counts."""
    summary = {key: value for key, value in info.items() if key not in ("written", "commit", "uncommitted")}
    summary.update({f"written_{scale}": len(info["written"][scale]) for scale in SCALES})
    base = base_folder(output, info["cochlea"])
    summary.update({f"stored_{scale}": len(stored_chunks(base, scale)) for scale in SCALES})
    return summary


def update_results(name, table):
    """Write the rows of the cochleae of `table` into results/<name>; the rows of the other cochleae stay."""
    path = os.path.join(RESULTS, name)
    if os.path.exists(path):
        saved = pd.read_csv(path, sep="\t")
        table = pd.concat([saved[~saved["cochlea"].isin(table["cochlea"])], table], ignore_index=True)
    table.to_csv(path, sep="\t", index=False)
    return table


def build(output, cochlea_list, overwrite):
    rows = [build_cochlea(output, cochlea, overwrite) for cochlea in cochlea_list]
    update_results("step3_build.tsv", pd.DataFrame(rows).drop(columns="removed"))


# Step check.

def scan_table(folder):
    """Size, centroid and inclusive bounding box of every label, from all stored chunks of s0."""
    array = zarr.open_group(folder, mode="r")["s0"]
    parts = []
    for index in sorted(stored_chunks(folder, "s0")):
        start = np.asarray(index) * np.asarray(array.chunks)
        data = np.asarray(array[tuple(slice(a, a + c) for a, c in zip(start, array.chunks))])
        coords = np.argwhere(data > 0)
        if len(coords) == 0:
            continue
        voxels = pd.DataFrame(coords + start, columns=["z", "y", "x"])
        voxels["label_id"] = data[tuple(coords.T)].astype("int64")
        parts.append(voxels.groupby("label_id").agg(
            n=("z", "size"), sum_z=("z", "sum"), sum_y=("y", "sum"), sum_x=("x", "sum"), min_z=("z", "min"),
            min_y=("y", "min"), min_x=("x", "min"), max_z=("z", "max"), max_y=("y", "max"), max_x=("x", "max")))
    parts = pd.concat(parts).groupby(level=0)
    sums = parts[["n", "sum_z", "sum_y", "sum_x"]].sum()
    lows, highs = parts[["min_z", "min_y", "min_x"]].min(), parts[["max_z", "max_y", "max_x"]].max()
    table = pd.DataFrame({"label_id": sums.index.values, "n_pixels": sums["n"].values})
    for axis in "xyz":
        table[f"anchor_{axis}"] = sums[f"sum_{axis}"].values / sums["n"].values * VOXEL_SIZE
        table[f"bb_min_{axis}"] = lows[f"min_{axis}"].values * VOXEL_SIZE
        table[f"bb_max_{axis}"] = highs[f"max_{axis}"].values * VOXEL_SIZE
    return table


def measure_all(folder, scan):
    """`measure_label` of every label of the scan, in its scanned bounding box: the MoBIE anchors."""
    array = zarr.open_group(folder, mode="r")["s0"]
    rows = []
    for row in scan.itertuples():
        low = np.round(np.array([row.bb_min_z, row.bb_min_y, row.bb_min_x]) / VOXEL_SIZE).astype(int)
        high = np.round(np.array([row.bb_max_z, row.bb_max_y, row.bb_max_x]) / VOXEL_SIZE).astype(int)
        rows.append(measure_label(array, row.label_id, np.maximum(low - 1, 0), np.minimum(high + 2, array.shape),
                                  VOXEL_SIZE))
    return pd.DataFrame(rows)


def compare_tables(table, scan, measured, labels):
    """The labels whose size or box differ from the scan of the volume, or whose anchor differs from the MoBIE
    anchor measured in the volume (`measure_label`)."""
    table, scan, measured = (t.set_index("label_id").loc[labels] for t in (table, scan, measured))
    boxes = [f"bb_{side}_{axis}" for side in ("min", "max") for axis in "xyz"]
    anchors = [f"anchor_{axis}" for axis in "xyz"]
    moved = (~np.isclose(measured[anchors], scan[anchors], atol=1e-3)).any(axis=1)
    return {"labels": len(labels), "n_pixels_different": int((table["n_pixels"] != scan["n_pixels"]).sum()),
            "box_different": int((~np.isclose(table[boxes], scan[boxes], atol=1e-3)).any(axis=1).sum()),
            "anchor_different": int((~np.isclose(table[anchors], measured[anchors], atol=1e-3)).any(axis=1).sum()),
            "anchor_moved_from_centroid": int(moved.sum()),
            "anchor_max_difference": float(np.abs(table[anchors].values - measured[anchors].values).max())}


def check_cochlea(output, cochlea):
    base, folder = base_folder(output, cochlea), version_folder(output, cochlea)
    with open(os.path.join(output, f"build_{cochlea}.json")) as f:
        info = json.load(f)
    rows = []

    def record(check, passed, **detail):
        rows.append({"cochlea": cochlea, "check": check, "pass": bool(passed), "detail": json.dumps(detail)})
        print(rows[-1])

    # 1. Byte identity: a chunk file differs from the base only if the build wrote that chunk.
    base_files, version_files = chunk_files(base), chunk_files(folder)
    for scale in SCALES:
        written = {"/".join([scale] + [str(i) for i in index]) for index in info["written"][scale]}
        keys = {k for k in set(base_files) | set(version_files) if k.startswith(scale + "/")
                and not os.path.basename(k).startswith(".")}
        different = set()
        for key in keys:
            if key not in base_files or key not in version_files:
                different.add(key)
                continue
            with open(base_files[key], "rb") as f, open(version_files[key], "rb") as g:
                if f.read() != g.read():
                    different.add(key)
        record(f"untouched chunks byte-identical ({scale})", different <= written, chunks=len(keys),
               written=len(written), different=len(different), not_written=len(different - written))

    # 2. Every chunk with a patch voxel is the base chunk with the version patches.
    correction, _ = load_correction(output, correction_name(cochlea))
    patches = version_patches(correction)
    base_s0, version_s0 = zarr.open_group(base, mode="r")["s0"], zarr.open_group(folder, mode="r")["s0"]
    chunks = np.asarray(base_s0.chunks)
    keys = patches[["z", "y", "x"]].values // chunks
    wrong = 0
    unique_keys = np.unique(keys, axis=0)
    for index in unique_keys:
        start = index * chunks
        box = tuple(slice(a, min(a + c, n)) for a, c, n in zip(start, chunks, base_s0.shape))
        inside = np.all(keys == index, axis=1)
        expected = apply_patches(np.asarray(base_s0[box]), start, patches[inside])
        wrong += not np.array_equal(expected, np.asarray(version_s0[box]))
    record("patched chunks equal base + version patches", wrong == 0, chunks=len(unique_keys), wrong=int(wrong))

    # 3. The pyramid of the version follows the rule on every chunk.
    pyramid = pyramid_mismatches(folder)
    record("pyramid rule on the version", pyramid["voxels_different"].sum() == 0,
           different=pyramid.set_index("level")["voxels_different"].to_dict())

    # 4. The metadata.
    group = zarr.open_group(folder, mode="r")
    name = group.attrs["multiscales"][0]["name"]
    max_id = group["s0"].attrs.get("maxId")
    record("metadata", name == version_name(cochlea) and max_id >= info["max_id"], name=name, max_id=max_id)

    # 5. The table against the volume.
    table = pd.read_csv(os.path.join(table_folder(output, cochlea), "default.tsv"), sep="\t")
    scan = scan_table(folder)
    same_labels = set(table["label_id"]) == set(scan["label_id"])
    record("table labels equal the volume labels", same_labels, table=len(table), volume=len(scan),
           only_table=len(set(table["label_id"]) - set(scan["label_id"])),
           only_volume=len(set(scan["label_id"]) - set(table["label_id"])))
    if same_labels:
        rows_base = base_table(cochlea)
        changed = np.setdiff1d(table["label_id"], rows_base["label_id"])
        affected = np.union1d(np.union1d(patches["old"], patches["new"][patches["new"] > 0]),
                              removed_labels(correction))
        affected = np.intersect1d(np.union1d(affected, changed), table["label_id"])
        unaffected = np.setdiff1d(table["label_id"], affected)
        anchors = measure_all(folder, scan)
        measured = compare_tables(table, scan, anchors, affected)
        record("affected rows equal the volume", measured["n_pixels_different"] + measured["box_different"]
               + measured["anchor_different"] == 0, **measured)
        kept = compare_tables(table, scan, anchors, unaffected)
        record("unaffected (base) rows equal the volume", kept["n_pixels_different"] + kept["box_different"]
               + kept["anchor_different"] == 0, **kept)

    # 6. The row of the version is the C1 row; removed labels have component 0.
    rows_base, row_ids, _ = production_row(cochlea)
    expected = corrected_row(rows_base, row_ids, correction).set_index("label_id")["n_pixels"]
    components = row_components(cochlea)
    row = table[table["component_labels"].isin(components)].set_index("label_id")["n_pixels"]
    same = set(row.index) == set(expected.index) and (row.loc[expected.index].values == expected.values).all()
    removed = removed_labels(correction)
    removed_components = table.set_index("label_id")["component_labels"].reindex(removed)
    quality = pd.read_csv(os.path.join(output, "correct", f"{cochlea}_quality.tsv"), sep="\t").set_index("variant")
    record("row equals the C1 row", same and len(row) == quality.loc[VARIANT, "row"], row=len(row),
           c1_row=len(expected), row_quality=int(quality.loc[VARIANT, "row"]))
    record("removed labels have component 0", (removed_components == 0).all(), removed=removed.tolist())
    return rows


def check(output, cochlea_list):
    rows = sum((check_cochlea(output, cochlea) for cochlea in cochlea_list), [])
    table = pd.DataFrame(rows)
    update_results("step3_check.tsv", table)
    print(table[["cochlea", "check", "pass"]].to_string(index=False))
    if not table["pass"].all():
        raise RuntimeError("A check failed.")


# Step upload.

def run_command(command, confirm):
    print(" ".join(command))
    if confirm:
        subprocess.run(command, check=True)


def upload(output, cochlea_list, confirm):
    """The version to the bucket and its source in the S3 dataset.json; without --confirm, print the commands."""
    for cochlea in cochlea_list:
        name = version_name(cochlea)
        remote = f"{RCLONE_REMOTE}/{cochlea}"
        repair = repair_command(output, cochlea)
        preflight(output, cochlea, name, repair, confirm)
        rclone = ["rclone", "--transfers=16", "--checkers=16"]
        run_command(rclone + ["copy", version_folder(output, cochlea), f"{remote}/images/ome-zarr/{name}.ome.zarr"],
                    confirm)
        run_command(rclone + ["copy", table_folder(output, cochlea), f"{remote}/tables/{name}"], confirm)
        preview = os.path.join(output, f"dataset_{cochlea}.json")
        run_command(repair + ["-o", preview], confirm)
        if not confirm:
            continue
        check_repair(f"{remote}/dataset.json", preview, name)
        run_command(repair, confirm)
        for relative, local in ((f"images/ome-zarr/{name}.ome.zarr", version_folder(output, cochlea)),
                                (f"tables/{name}", table_folder(output, cochlea))):
            store, fs = get_s3_path(f"{cochlea}/{relative}")
            root = store.path.rstrip("/")
            remote_files = {os.path.relpath(key, root) for key in fs.find(root)}
            local_files = set(chunk_files(local))
            print(f"{cochlea} {relative}: {len(local_files)} local files, {len(remote_files)} in the bucket, "
                  f"equal: {local_files == remote_files}")


def repair_command(output, cochlea):
    """The command that registers the unlisted data of a cochlea in the S3 dataset.json (add -o for a preview)."""
    return ["slurm_wf.add_s3_dataset", "-p", os.path.join(output, "mobie"), "-r", RCLONE_REMOTE, "-d", cochlea,
            "--repair", "-e", SERVICE_ENDPOINT.rstrip("/")]


def repair_changes(remote_file, preview):
    """The sources that the repaired dataset.json `preview` adds to the S3 file, whether it keeps every entry and
    view of the S3 file, and the repaired content."""
    before = json.loads(subprocess.run(["rclone", "cat", remote_file], capture_output=True, text=True,
                                       check=True).stdout)
    with open(preview) as f:
        after = json.load(f)
    added = set(after["sources"]) - set(before["sources"])
    kept = all(after["sources"].get(key) == value for key, value in before["sources"].items())
    kept = kept and all(after["views"].get(key) == value for key, value in before["views"].items())
    return added, kept, after


def preflight(output, cochlea, name, repair, confirm):
    """Before the copy: a repair of the bucket as it is may register no source but `name`.

    Other unlisted data would make `check_repair` refuse the registration after the copy. `name` itself is allowed,
    so that an interrupted upload can resume.
    """
    preview = os.path.join(output, f"dataset_{cochlea}_{name}_before.json")
    run_command(repair + ["-o", preview], confirm)
    if not confirm:
        return
    added, kept, _ = repair_changes(f"{RCLONE_REMOTE}/{cochlea}/dataset.json", preview)
    if not added <= {name} or not kept:
        raise RuntimeError(f"{cochlea}: the repair of the bucket would register {sorted(added - {name})} or change "
                           f"an entry. Nothing was copied.")


def check_repair(remote_file, preview, name, source_type="segmentation"):
    """The repaired dataset.json adds only `name` and changes no entry.

    A segmentation needs its image data (local and S3) and a table; a spot source needs its table, its unit and its
    bounding box.
    """
    added, kept, after = repair_changes(remote_file, preview)
    entry = after["sources"].get(name, {})
    print(json.dumps(entry, indent=1))
    data = entry.get(source_type, {})
    if source_type == "segmentation":
        complete = "tableData" in data and {"ome.zarr", "ome.zarr.s3"} <= set(data.get("imageData", {}))
    elif source_type == "spots":
        complete = {"tableData", "unit", "boundingBoxMin", "boundingBoxMax"} <= set(data)
    else:
        raise ValueError(f"Unknown source type {source_type}.")
    if added != {name} or not kept or not complete:
        raise RuntimeError(f"The repair adds {sorted(added)} or changes an entry; {name} must be the only new "
                           f"source, a complete {source_type} entry. Nothing was registered.")


# Step record.

def record_cochlea(output, cochlea, checks="step3_check.tsv"):
    """The record of a version: base, method, settings, code commit and the counts.

    `checks` is the results table with the checks of the build.
    """
    with open(os.path.join(output, f"build_{cochlea}.json")) as f:
        info = json.load(f)
    if info["uncommitted"]:
        raise RuntimeError(f"The build of {cochlea} ran with uncommitted code; commit and build again.")
    checks = pd.read_csv(os.path.join(RESULTS, checks), sep="\t")
    checks = checks[checks["cochlea"] == cochlea]
    if len(checks) == 0 or not checks["pass"].all():
        raise RuntimeError(f"The version of {cochlea} has no passed check.")
    with open(os.path.join(STEP2_OUTPUT, "settings.json")) as f:
        settings = json.load(f)[ALL_D]
    quality = pd.read_csv(os.path.join(output, "correct", f"{cochlea}_quality.tsv"), sep="\t").set_index("variant")
    windows = pd.read_csv(os.path.join(output, "correct", f"{cochlea}_windows.tsv"), sep="\t")
    doubtful = doubtful_stretches(windows).iloc[0]
    name = info["version"]
    record = {
        "dataset_name": cochlea,
        "segmentation_channel": name,
        "base_segmentation": info["base"],
        "cell_type": "ihc",
        "component_list": row_components(cochlea),
        "date": info["date"],
        "code_commit": info["commit"],
        "method": {
            "name": "C1, the full-row 3D correction of the IHC row",
            "function": "flamingo_tools.postprocessing.ihc_cochlea_correction.correct_ihc_cochlea",
            "script": "scripts/ihc_postprocessing/version_source.py (steps correct, build)",
            "windows_um": WINDOW_SETTINGS,
            "settings_fold": ALL_D,
            "settings": settings,
            "removed_labels": "A row label that the correction removes keeps its voxels and its id, with "
                              "component 0. The trimmed voxels of kept cells become background.",
            "pyramid": "Only the changed s0 chunks are written. The levels s1-s6 are recomputed where they sample a "
                       "changed chunk, with the order 0 rule of mobie.add_segmentation (downscale_indices).",
        },
        "reference_report": {
            "function": "flamingo_tools.postprocessing.ihc_cochlea_correction.check_references",
            "use": "report only; the correction does not use it",
            "min_support": MIN_SUPPORT,
            "ratio_range": list(REFERENCE_RANGE),
            "n_neighbours": N_NEIGHBOURS,
            "unreliable_distance_um": UNRELIABLE_DISTANCE,
            "doubtful": "unreliable, or the own n_pixels above ratio_range[1] times the neighbour median",
        },
        "tables": {
            "default.tsv": "the MoBIE table of the version, with the columns of the base table",
            "changes.tsv": "one row per row label of the base: window, class, action and output label ids",
            "windows.tsv": "one row per window: core, reference report (doubtful), owned instances, length fractions",
        },
        "result": {
            "row_base": int(quality.loc["C0", "row"]),
            "gap_cells_base": int(quality.loc["C0", "gap_cells"]),
            "count_base": int(quality.loc["C0", "count"]),
            "row": int(quality.loc[VARIANT, "row"]),
            "gap_cells": int(quality.loc[VARIANT, "gap_cells"]),
            "count": int(quality.loc[VARIANT, "count"]),
            "removed_labels": len(info["removed"]),
            "windows": int(doubtful["windows"]),
            "doubtful_windows": int(doubtful["doubtful_windows"]),
            "row_instances_in_doubtful_windows": int(doubtful["owned_doubtful"]),
            "doubtful_stretches_length_fraction": doubtful["stretches_length_fraction"],
        },
    }
    os.makedirs(RECORDS, exist_ok=True)
    path = os.path.join(RECORDS, f"{cochlea}_{name}.json")
    with open(path, "w") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    print(path)


STEPS = ["correct", "pyramid_rule", "build", "check", "upload", "record"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=STEPS)
    parser.add_argument("-o", "--output", default=DEFAULT_OUTPUT, help="Output folder.")
    parser.add_argument("--cochleae", nargs="+", default=None,
                        help="The cochleae; correct: all 23 rows, the other steps: the pilot M_AMD_000126_R.")
    parser.add_argument("--overwrite", action="store_true", help="build: replace an existing local version.")
    parser.add_argument("--confirm", action="store_true",
                        help="upload: run the commands. Without it, the commands are only printed.")
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    if args.step == "correct":
        correct(args.output, args.cochleae or cochleae() + MWFLS)
        return
    cochlea_list = args.cochleae or PILOT
    if args.step == "pyramid_rule":
        pyramid_rule(args.output, cochlea_list)
    elif args.step == "build":
        build(args.output, cochlea_list, args.overwrite)
    elif args.step == "check":
        check(args.output, cochlea_list)
    elif args.step == "upload":
        upload(args.output, cochlea_list, args.confirm)
    elif args.step == "record":
        for cochlea in cochlea_list:
            record_cochlea(args.output, cochlea)


if __name__ == "__main__":
    main()
