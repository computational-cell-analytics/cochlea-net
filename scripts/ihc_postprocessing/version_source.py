"""The post-processed version <base>_pp1 of an IHC segmentation (README, "Method"); `apply_version.py` runs it.

The version is the base segmentation with the C1 correction of its row (`correct_cochlea.run_cochlea`). A row label
that C1 removes keeps its voxels and its id, with component 0 (`version_patches`). The reference report
(`check_references`) marks the windows with a doubtful count; the correction does not use it.

- correct_row: C1 on one row, the window report and the row counts before and after.
- build_cochlea: the version in a local copy of the bucket layout (<output>/mobie/<cochlea>/...).
- check_cochlea: the version against the base, the patches, the pyramid rule and its table.
- upload: the version to the bucket and its source in the S3 dataset.json (only with confirm).
- record_cochlea: the record reproducibility/postprocessing/<cochlea>_<version>.json.
"""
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
    MIN_SUPPORT, N_NEIGHBOURS, REFERENCE_RANGE, TABLE_COLUMNS, UNRELIABLE_DISTANCE, apply_patches, chunk_slice,
    coarse_chunks, corrected_row, downscale_chunk, measure_label, pyramid_scales, removed_labels, update_pyramid,
    version_patches, version_table, write_label_patches,
)
from flamingo_tools.s3_utils import BUCKET_NAME, SERVICE_ENDPOINT, default_image_path, default_table_path, \
    get_s3_path, read_table

from common import (
    COLUMNS, METHOD_FILE, RECORDS, REPOSITORY, VOXEL_SIZE, load_method, production_row, tonotopic_path, version_name,
)
from correct_cochlea import (
    corrected_quality, quality_counts, row_classes, row_components, run_cochlea, save_correction, load_correction,
)

VARIANT = "C1"
RCLONE_REMOTE = f"cochlea-lightsheet:{BUCKET_NAME}"
WORK = os.path.expanduser("~/Documents/lightsheet-cochlea/ihc_postprocessing")


def version_output(base):
    """The local output folder of the versions of a base. IHC_v11b_pp1 was built in the folder of step 3."""
    return os.path.join(WORK, "step3_2026-12" if base == "IHC_v11b" else version_name(base))


def correction_name(cochlea):
    """The name of the saved C1 correction of a row in the output folder of its base (the name of step 3)."""
    return f"step3_{cochlea}_{VARIANT}"


# Correct.

def window_report(cochlea, base, run):
    """The reference report per window, with the owned row instances, their output labels and length fractions."""
    table, _, _ = production_row(cochlea, base)
    anchors = table.set_index(table["label_id"].astype("int64"))[COLUMNS]
    points, values = tonotopic_path(cochlea, base)
    tree = cKDTree(points)
    changes = run["correction"].changes
    report = run["correction"].references.set_index("window")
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
                     "larger_windows": int((~doubtful["unreliable"]).sum()), "owned": int(group["owned"].sum()),
                     "owned_doubtful": int(doubtful["owned"].sum()),
                     "output_cells_doubtful": int(doubtful["output_cells"].sum()),
                     "fraction_doubtful": doubtful["owned"].sum() / group["owned"].sum(),
                     "stretches_length_fraction": "; ".join(stretches)})
    return pd.DataFrame(rows)


def correct_file(output, cochlea, name):
    return os.path.join(output, "correct", f"{cochlea}_{name}.tsv")


def correct_row(output, cochlea, base):
    """C1 on one row; writes the correction, the window report and the row counts (C0 and C1) to <output>.

    A row with a window report and row counts is skipped.
    """
    paths = {name: correct_file(output, cochlea, name) for name in ("windows", "quality")}
    if all(os.path.exists(path) for path in paths.values()):
        return
    os.makedirs(os.path.dirname(paths["windows"]), exist_ok=True)
    run = run_cochlea(cochlea, base)
    save_correction(output, correction_name(cochlea), run)
    windows = window_report(cochlea, base, run)
    objects, _ = corrected_quality(cochlea, base, run["correction"])
    quality = pd.DataFrame([quality_counts(cochlea, "C0", row_classes(cochlea, base)),
                            quality_counts(cochlea, VARIANT, objects)])
    quality["seconds"] = [0.0, run["seconds"]]
    quality["removed"] = [0, len(removed_labels(run["correction"]))]
    windows.to_csv(paths["windows"], sep="\t", index=False)
    quality.to_csv(paths["quality"], sep="\t", index=False)
    print(quality.to_string(index=False))


# Local copies of the base and the version, in the layout of the bucket.

def base_folder(output, cochlea, base):
    return os.path.join(output, "base", cochlea, "images", "ome-zarr", f"{base}.ome.zarr")


def version_folder(output, cochlea, base):
    return os.path.join(output, "mobie", cochlea, "images", "ome-zarr", f"{version_name(base)}.ome.zarr")


def table_folder(output, cochlea, base):
    return os.path.join(output, "mobie", cochlea, "tables", version_name(base))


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


def download_base(output, cochlea, base):
    """The base source from the bucket, copied once; the number of files must equal that in the bucket."""
    folder = base_folder(output, cochlea, base)
    store, fs = get_s3_path(default_image_path(cochlea, base, s3=True))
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


def pyramid_mismatches(folder):
    """Each level against the order 0 rule (`downscale_indices`) applied to the previous level, on every chunk
    that holds or samples data."""
    group = zarr.open_group(folder, mode="r")
    scales = pyramid_scales(group)
    rows = []
    for fine_name, coarse_name in zip(scales[:-1], scales[1:]):
        fine, coarse = group[fine_name], group[coarse_name]
        chunks = stored_chunks(folder, coarse_name) | coarse_chunks(fine, coarse, stored_chunks(folder, fine_name))
        different, voxels, chunks_different = 0, 0, 0
        for index in sorted(chunks):
            expected = downscale_chunk(fine, coarse, index)
            stored = np.asarray(coarse[chunk_slice(index, coarse.chunks, coarse.shape)])
            n = int((expected != stored).sum())
            different += n
            chunks_different += n > 0
            voxels += int(((expected > 0) | (stored > 0)).sum())
        rows.append({"level": coarse_name, "chunks": len(chunks), "chunks_different": chunks_different,
                     "voxels_foreground": voxels, "voxels_different": different})
    return pd.DataFrame(rows)


# Build.

def base_table(cochlea, base):
    return read_table(default_table_path(cochlea, base, s3=True), s3=True)


def edit_attributes(path, edit):
    with open(path) as f:
        attributes = json.load(f)
    edit(attributes)
    with open(path, "w") as f:
        json.dump(attributes, f, indent=4)


def code_commit():
    """The commit of the repository and whether the package, the scripts or the method file have uncommitted
    changes."""
    def git(*arguments):
        return subprocess.run(["git", "-C", REPOSITORY, *arguments], capture_output=True, text=True,
                              check=True).stdout

    changed = git("status", "--porcelain", "--untracked-files=no", "--", "flamingo_tools",
                  "scripts/ihc_postprocessing", os.path.relpath(METHOD_FILE, REPOSITORY))
    return git("rev-parse", "HEAD").strip(), bool(changed.strip())


def build_cochlea(output, cochlea, base, overwrite=False):
    commit, uncommitted = code_commit()
    if uncommitted:
        print("Warning: the code has uncommitted changes; the record refuses this build.")
    source = download_base(output, cochlea, base)
    folder = version_folder(output, cochlea, base)
    if os.path.exists(folder):
        if not overwrite:
            raise FileExistsError(f"{folder} exists; use overwrite.")
        shutil.rmtree(folder)
    shutil.copytree(source, folder)
    correction, _ = load_correction(output, correction_name(cochlea))
    patches = version_patches(correction)
    group = zarr.open_group(folder, mode="r+")
    scales = pyramid_scales(group)
    start = time.time()
    written = write_label_patches(group[scales[0]], patches)
    changed = update_pyramid(group, written, scales)
    write_seconds = time.time() - start
    start = time.time()
    table = version_table(base_table(cochlea, base), correction, patches, group[scales[0]], VOXEL_SIZE)
    table_seconds = time.time() - start

    name = version_name(base)
    edit_attributes(os.path.join(folder, ".zattrs"),
                    lambda attributes: attributes["multiscales"][0].update(name=name))
    max_id = int(table["label_id"].max())
    edit_attributes(os.path.join(folder, scales[0], ".zattrs"),
                    lambda attributes: attributes.update(maxId=max(int(attributes.get("maxId", 0)), max_id)))

    tables = table_folder(output, cochlea, base)
    os.makedirs(tables, exist_ok=True)
    table[TABLE_COLUMNS].to_csv(os.path.join(tables, "default.tsv"), sep="\t", index=False)
    correction.changes.to_csv(os.path.join(tables, "changes.tsv"), sep="\t", index=False)
    windows = pd.read_csv(correct_file(output, cochlea, "windows"), sep="\t")
    windows.drop(columns="cochlea").to_csv(os.path.join(tables, "windows.tsv"), sep="\t", index=False)

    info = {"cochlea": cochlea, "base": base, "version": name, "commit": commit, "uncommitted": uncommitted,
            "date": time.strftime("%Y-%m-%d"), "patches_correction": len(correction.patches),
            "patches_version": len(patches), "removed": removed_labels(correction).tolist(), "max_id": max_id,
            "write_seconds": write_seconds, "table_seconds": table_seconds,
            "written": {scale: sorted(list(index) for index in changed[scale]) for scale in scales}}
    with open(os.path.join(output, f"build_{cochlea}.json"), "w") as f:
        json.dump(info, f)
    return build_summary(output, info)


def build_summary(output, info):
    """The row of a build in the results table: the build record without the chunk lists, with the chunk counts."""
    summary = {key: value for key, value in info.items() if key not in ("written", "commit", "uncommitted")}
    summary.update({f"written_{scale}": len(chunks) for scale, chunks in info["written"].items()})
    source = base_folder(output, info["cochlea"], info["base"])
    summary.update({f"stored_{scale}": len(stored_chunks(source, scale)) for scale in info["written"]})
    return summary


# Check.

def scan_table(folder):
    """Size, centroid and inclusive bounding box of every label, from all stored chunks of the finest level."""
    scale = pyramid_scales(zarr.open_group(folder, mode="r"))[0]
    array = zarr.open_group(folder, mode="r")[scale]
    parts = []
    for index in sorted(stored_chunks(folder, scale)):
        box = chunk_slice(index, array.chunks, array.shape)
        start = np.array([b.start for b in box])
        data = np.asarray(array[box])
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
    group = zarr.open_group(folder, mode="r")
    array = group[pyramid_scales(group)[0]]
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


def check_cochlea(output, cochlea, base):
    """The 15 checks of a version (7 levels): one row per check with 'pass' and a JSON 'detail'."""
    source, folder = base_folder(output, cochlea, base), version_folder(output, cochlea, base)
    with open(os.path.join(output, f"build_{cochlea}.json")) as f:
        info = json.load(f)
    rows = []

    def record(check, passed, **detail):
        rows.append({"cochlea": cochlea, "check": check, "pass": bool(passed), "detail": json.dumps(detail)})
        print(rows[-1])

    # 1. Byte identity: a chunk file differs from the base only if the build wrote that chunk.
    base_files, version_files = chunk_files(source), chunk_files(folder)
    for scale, indices in info["written"].items():
        written = {"/".join([scale] + [str(i) for i in index]) for index in indices}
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
    scale = pyramid_scales(zarr.open_group(folder, mode="r"))[0]
    base_s0, version_s0 = zarr.open_group(source, mode="r")[scale], zarr.open_group(folder, mode="r")[scale]
    keys = patches[["z", "y", "x"]].values // np.asarray(base_s0.chunks)
    wrong = 0
    unique_keys = np.unique(keys, axis=0)
    for index in unique_keys:
        box = chunk_slice(index, base_s0.chunks, base_s0.shape)
        inside = np.all(keys == index, axis=1)
        expected = apply_patches(np.asarray(base_s0[box]), [b.start for b in box], patches[inside])
        wrong += not np.array_equal(expected, np.asarray(version_s0[box]))
    record("patched chunks equal base + version patches", wrong == 0, chunks=len(unique_keys), wrong=int(wrong))

    # 3. The pyramid of the version follows the rule on every chunk.
    pyramid = pyramid_mismatches(folder)
    record("pyramid rule on the version", pyramid["voxels_different"].sum() == 0,
           different=pyramid.set_index("level")["voxels_different"].to_dict())

    # 4. The metadata.
    group = zarr.open_group(folder, mode="r")
    name = group.attrs["multiscales"][0]["name"]
    max_id = group[scale].attrs.get("maxId")
    record("metadata", name == version_name(base) and max_id >= info["max_id"], name=name, max_id=max_id)

    # 5. The table against the volume.
    table = pd.read_csv(os.path.join(table_folder(output, cochlea, base), "default.tsv"), sep="\t")
    scan = scan_table(folder)
    same_labels = set(table["label_id"]) == set(scan["label_id"])
    record("table labels equal the volume labels", same_labels, table=len(table), volume=len(scan),
           only_table=len(set(table["label_id"]) - set(scan["label_id"])),
           only_volume=len(set(scan["label_id"]) - set(table["label_id"])))
    if same_labels:
        changed = np.setdiff1d(table["label_id"], base_table(cochlea, base)["label_id"])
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
    rows_base, row_ids, _ = production_row(cochlea, base)
    expected = corrected_row(rows_base, row_ids, correction).set_index("label_id")["n_pixels"]
    row = table[table["component_labels"].isin(row_components(cochlea, base))].set_index("label_id")["n_pixels"]
    same = set(row.index) == set(expected.index) and (row.loc[expected.index].values == expected.values).all()
    removed = removed_labels(correction)
    removed_components = table.set_index("label_id")["component_labels"].reindex(removed)
    quality = pd.read_csv(correct_file(output, cochlea, "quality"), sep="\t").set_index("variant")
    record("row equals the C1 row", same and len(row) == quality.loc[VARIANT, "row"], row=len(row),
           c1_row=len(expected), row_quality=int(quality.loc[VARIANT, "row"]))
    record("removed labels have component 0", (removed_components == 0).all(), removed=removed.tolist())
    return rows


# Upload.

def run_command(command, confirm):
    print(" ".join(command))
    if confirm:
        subprocess.run(command, check=True)


def remote_dataset(cochlea):
    return json.loads(subprocess.run(["rclone", "cat", f"{RCLONE_REMOTE}/{cochlea}/dataset.json"],
                                     capture_output=True, text=True, check=True).stdout)


def dataset_changes(before, after):
    """The sources that `after` adds to the dataset.json `before`, and whether it keeps every entry and view."""
    added = set(after["sources"]) - set(before["sources"])
    kept = all(after["sources"].get(key) == value for key, value in before["sources"].items())
    kept = kept and all(after["views"].get(key) == value for key, value in before["views"].items())
    return added, kept


def rclone_check(local, remote):
    """`rclone check` of a local folder against the bucket: True if both hold the same files with the same hashes."""
    result = subprocess.run(["rclone", "check", "--checkers=16", local, remote], capture_output=True, text=True)
    lines = [line for line in result.stderr.splitlines() if "differences found" in line or "matching files" in line]
    return result.returncode == 0, "; ".join(line.split(": ", 1)[-1] for line in lines)


def repair_command(output, cochlea):
    """The command that registers the unlisted data of a cochlea in the S3 dataset.json (add -o for a preview)."""
    return ["slurm_wf.add_s3_dataset", "-p", os.path.join(output, "mobie"), "-r", RCLONE_REMOTE, "-d", cochlea,
            "--repair", "-e", SERVICE_ENDPOINT.rstrip("/")]


def preview_changes(cochlea, repair, preview):
    """The changes of a repair preview against the S3 dataset.json, and the previewed content."""
    run_command(repair + ["-o", preview], True)
    with open(preview) as f:
        after = json.load(f)
    return (*dataset_changes(remote_dataset(cochlea), after), after)


def upload_source(output, cochlea, name, folders, source_type, confirm):
    """Copy the folders of a source to the bucket and register it as the one new source of the S3 dataset.json.

    Before the copy, a repair of the bucket as it is may register no source but `name`: other unlisted data would
    stop the registration after the copy. `name` itself is allowed, so that an interrupted upload can resume.
    After the copy, the repair must add `name` as a complete entry and change no other entry. Without `confirm`,
    the commands are only printed.

    Args:
        folders: (local folder, path in the bucket below the cochlea) pairs.
        source_type: 'segmentation' (needs image data and a table) or 'spots' (needs a table, a unit and a box).

    Returns:
        One row per folder with the result of `rclone check`.
    """
    repair = repair_command(output, cochlea)
    remote = f"{RCLONE_REMOTE}/{cochlea}"
    rclone = ["rclone", "--transfers=16", "--checkers=16", "copy"]
    if not confirm:
        for local, relative in folders:
            run_command(rclone + [local, f"{remote}/{relative}"], False)
        run_command(repair, False)
        return []
    before = os.path.join(output, f"dataset_{cochlea}_{name}_before.json")
    added, kept, _ = preview_changes(cochlea, repair, before)
    if not added <= {name} or not kept:
        raise RuntimeError(f"{cochlea}: the repair of the bucket would register {sorted(added - {name})} or change "
                           f"an entry. Nothing was copied.")
    for local, relative in folders:
        run_command(rclone + [local, f"{remote}/{relative}"], True)
    added, kept, after = preview_changes(cochlea, repair, os.path.join(output, f"dataset_{cochlea}_{name}.json"))
    data = after["sources"].get(name, {}).get(source_type, {})
    if source_type == "segmentation":
        complete = "tableData" in data and {"ome.zarr", "ome.zarr.s3"} <= set(data.get("imageData", {}))
    else:
        complete = {"tableData", "unit", "boundingBoxMin", "boundingBoxMax"} <= set(data)
    if added != {name} or not kept or not complete:
        raise RuntimeError(f"The repair adds {sorted(added)} or changes an entry; {name} must be the only new "
                           f"source, a complete {source_type} entry. Nothing was registered.")
    run_command(repair, True)
    rows = []
    for local, relative in folders:
        equal, detail = rclone_check(local, f"{remote}/{relative}")
        rows.append({"cochlea": cochlea, "folder": relative, "rclone_check": equal, "detail": detail})
        print(rows[-1])
    return rows


def upload(output, cochlea, base, confirm):
    name = version_name(base)
    folders = [(version_folder(output, cochlea, base), f"images/ome-zarr/{name}.ome.zarr"),
               (table_folder(output, cochlea, base), f"tables/{name}")]
    return upload_source(output, cochlea, name, folders, "segmentation", confirm)


# Record.

def record_cochlea(output, cochlea, base, checks):
    """The record of a version: base, method, settings, code commit and the counts.

    `checks` is the table with the checks of the build (`check_cochlea`).
    """
    with open(os.path.join(output, f"build_{cochlea}.json")) as f:
        info = json.load(f)
    if info["uncommitted"]:
        raise RuntimeError(f"The build of {cochlea} ran with uncommitted code; commit and build again.")
    checks = checks[checks["cochlea"] == cochlea]
    if len(checks) == 0 or not checks["pass"].all():
        raise RuntimeError(f"The version of {cochlea} has no passed check.")
    method = load_method()
    quality = pd.read_csv(correct_file(output, cochlea, "quality"), sep="\t").set_index("variant")
    doubtful = doubtful_stretches(pd.read_csv(correct_file(output, cochlea, "windows"), sep="\t")).iloc[0]
    name = info["version"]
    record = {
        "dataset_name": cochlea,
        "segmentation_channel": name,
        "base_segmentation": base,
        "cell_type": "ihc",
        "component_list": row_components(cochlea, base),
        "date": info["date"],
        "code_commit": info["commit"],
        "method": {
            "name": "C1, the full-row 3D correction of the IHC row",
            "function": "flamingo_tools.postprocessing.ihc_cochlea_correction.correct_ihc_cochlea",
            "script": "scripts/ihc_postprocessing/apply_version.py (steps correct, build)",
            "method_file": os.path.relpath(METHOD_FILE, REPOSITORY),
            "windows_um": method["windows"],
            "settings": {key: method[key] for key in ("correction", "tips", "screen")},
            "removed_labels": "A row label that the correction removes keeps its voxels and its id, with "
                              "component 0. The trimmed voxels of kept cells become background.",
            "pyramid": "Only the changed chunks of the finest level are written. The coarser levels are recomputed "
                       "where they sample a changed chunk, with the order 0 rule of mobie.add_segmentation "
                       "(downscale_indices).",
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
    path = os.path.join(RECORDS, f"{cochlea}_{name}.json")
    with open(path, "w") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    print(path)
