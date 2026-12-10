"""Step 5 of the IHC count post-processing, part A: the application of IHC_v11b_pp1 (README section 21).

After T, Martin gave the go (2026-12-10): every cochlea with an IHC_v11b processing entry gets the version
IHC_v11b_pp1 of steps 3 and 4, besides the pilot M_AMD_000126_R. The cochleae with the S3 table synapse_v12_ihc_v11b
also get synapse_v12_ihc_v11b_pp1. The code and the checks are those of steps 3 and 4. The result tables are
results/step5_A_*.tsv; the tables of steps 3, 4 and 5T do not change. The output folder is the folder of step 3.

The versions of the test cochleae (`frozen_test.whole`, commit 9a0f650) are the tested versions. They get the
checks again, but no new build and no new match.

Steps:
- correct: C1 on the rows without a correction (`version_source.correct_row`); the row counts and the doubtful
  windows of all rows.
- build: the versions and the 15 checks of step 3.
- synapses: the synapse versions, the 7 checks of step 4 and the analysis of step 4 (synapses per IHC before and
  after).
- upload: per cochlea the version, then its synapse version, to the bucket; only with --confirm.
- readers: the S3 tables equal the local tables; the figure readers give the local counts.
- record: the record files of the versions.
"""
import argparse
import json
import os
import subprocess
from glob import glob

import pandas as pd

from flamingo_tools.s3_utils import BUCKET_NAME, create_s3_target, read_table

import synapse_version as sv
import version_source as vs
from common import PROCESSING, TEST_COCHLEAE, model_version
from data import get_mapped_table, read_source_table
from util import COCHLEA_DICT

PREFIX = "step5_A"
KEEP_BUILDS = sorted(TEST_COCHLEAE)


def write(name, table):
    table.to_csv(os.path.join(vs.RESULTS, f"{PREFIX}_{name}.tsv"), sep="\t", index=False)


def require(checks):
    print(checks[["cochlea", "check", "pass"]].to_string(index=False))
    if not checks["pass"].all():
        raise RuntimeError("A check failed; stop and report.")


def applied():
    """The cochleae with an IHC_v11b processing entry (`model_version`), without the pilot."""
    names = sorted(os.path.basename(path)[:-len("_IHC.json")] for path in glob(os.path.join(PROCESSING, "*_IHC.json")))
    return [cochlea for cochlea in names if model_version(cochlea) == "IHC_v11b" and cochlea not in vs.PILOT]


def synapse_cochleae(cochlea_list):
    """The cochleae with the S3 base synapse table (`synapse_version.base_source`)."""
    s3 = create_s3_target()
    return [cochlea for cochlea in cochlea_list
            if s3.exists(f"{BUCKET_NAME}/{cochlea}/tables/{sv.base_source(cochlea)}/default.tsv")]


def quality_table(output, cochlea):
    return pd.read_csv(os.path.join(output, "correct", f"{cochlea}_quality.tsv"), sep="\t").set_index("variant")


# Step correct.

def correct(output, cochlea_list):
    for cochlea in cochlea_list:
        vs.correct_row(output, cochlea)
    quality = pd.concat([quality_table(output, cochlea).reset_index() for cochlea in cochlea_list], ignore_index=True)
    windows = pd.concat([pd.read_csv(os.path.join(output, "correct", f"{cochlea}_windows.tsv"), sep="\t")
                         for cochlea in cochlea_list], ignore_index=True)
    doubtful = vs.doubtful_stretches(windows)
    write("row_quality", quality)
    write("doubtful", doubtful)
    counts = quality.pivot(index="cochlea", columns="variant", values="count")
    counts["change"] = counts[vs.VARIANT] / counts["C0"] - 1
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(counts.round(3).to_string())
        print(doubtful.round(3).to_string(index=False))
    print(quality.groupby("variant")[["row", "gap_cells", "count"]].sum())


# Step build.

def build(output, cochlea_list):
    builds, checks = [], []
    for cochlea in cochlea_list:
        if cochlea not in KEEP_BUILDS:
            vs.build_cochlea(output, cochlea, overwrite=True)
        with open(os.path.join(output, f"build_{cochlea}.json")) as f:
            info = json.load(f)
        builds.append({**vs.build_summary(output, info), "commit": info["commit"], "uncommitted": info["uncommitted"],
                       "rebuilt": cochlea not in KEEP_BUILDS})
        checks += vs.check_cochlea(output, cochlea)
    write("build", pd.DataFrame(builds).drop(columns="removed"))
    checks = pd.DataFrame(checks)
    write("check", checks)
    require(checks)


# Step synapses.

def synapses(output, cochlea_list):
    matches, checks = [], []
    for cochlea in cochlea_list:
        if cochlea in KEEP_BUILDS:
            # The kept match must still describe the S3 base table.
            base = read_table(f"{cochlea}/tables/{sv.base_source(cochlea)}/default.tsv", s3=True)
            saved = sv.read_tsv(sv.work_file(output, cochlea, "base.tsv"))
            checks.append({"cochlea": cochlea, "check": "S3 base table equals the base table of the match",
                           "pass": bool(base.equals(saved)), "detail": json.dumps({"rows": len(base)})})
        else:
            sv.match_cochlea(output, cochlea)
        with open(sv.work_file(output, cochlea, "match.json")) as f:
            matches.append(json.load(f))
        checks += sv.check_cochlea(output, cochlea)
    write("match", pd.DataFrame(matches))
    checks = pd.DataFrame(checks)
    write("synapse_check", checks)
    require(checks)
    sv.analyse(output, cochlea_list, prefix=f"{PREFIX}_synapse")


# Step upload.

def remote_dataset(cochlea):
    return json.loads(subprocess.run(["rclone", "cat", f"{vs.RCLONE_REMOTE}/{cochlea}/dataset.json"],
                                     capture_output=True, text=True, check=True).stdout)


def rclone_check(local, remote):
    """`rclone check` of a local folder against the bucket: True if both hold the same files with the same hashes."""
    result = subprocess.run(["rclone", "check", "--checkers=16", local, remote], capture_output=True, text=True)
    lines = [line for line in result.stderr.splitlines() if "differences found" in line or "matching files" in line]
    return result.returncode == 0, "; ".join(line.split(": ", 1)[-1] for line in lines)


def upload(output, cochlea_list, synapse_list, confirm):
    rows = []
    for cochlea in cochlea_list:
        before = remote_dataset(cochlea) if confirm else None
        vs.upload(output, [cochlea], confirm)
        name = vs.version_name(cochlea)
        folders = [(vs.version_folder(output, cochlea), f"images/ome-zarr/{name}.ome.zarr"),
                   (vs.table_folder(output, cochlea), f"tables/{name}")]
        expected = {name}
        if cochlea in synapse_list:
            sv.upload(output, [cochlea], confirm)
            folders.append((sv.synapse_folder(output, cochlea), f"tables/{sv.version_source(cochlea)}"))
            expected.add(sv.version_source(cochlea))
        if not confirm:
            continue
        after = remote_dataset(cochlea)
        added = set(after["sources"]) - set(before["sources"])
        kept = all(after["sources"].get(key) == value for key, value in before["sources"].items())
        kept = kept and all(after["views"].get(key) == value for key, value in before["views"].items())
        for local, relative in folders:
            equal, detail = rclone_check(local, f"{vs.RCLONE_REMOTE}/{cochlea}/{relative}")
            rows.append({"cochlea": cochlea, "folder": relative, "rclone_check": equal, "detail": detail,
                         "added_sources": ",".join(sorted(added)), "only_expected_added": added == expected,
                         "entries_kept": kept})
            print(rows[-1])
    if not confirm:
        return
    table = pd.DataFrame(rows)
    write("upload", table)
    if not (table["rclone_check"] & table["only_expected_added"] & table["entries_kept"]).all():
        raise RuntimeError("An upload differs from the local files or changed the dataset.json; stop and report.")


# Step readers.

def readers(output, cochlea_list, synapse_list):
    """The S3 table of each version (pilot included) equals the local table. For the cochleae of the figure registry
    (util.COCHLEA_DICT), `get_mapped_table` gives the count of VALUE_DICT, which must be the C1 row."""
    s3 = create_s3_target()
    rows = []
    for cochlea in [*vs.PILOT, *cochlea_list]:
        name = vs.version_name(cochlea)
        local = pd.read_csv(os.path.join(vs.table_folder(output, cochlea), "default.tsv"), sep="\t")
        remote = read_source_table(s3, cochlea, name)
        row = {"cochlea": cochlea, "source": name, "table_equal": bool(remote.equals(local)),
               "c1_row": int(quality_table(output, cochlea).loc[vs.VARIANT, "row"])}
        if name in COCHLEA_DICT.get(cochlea, {}).get("IHC", {}):
            row["mapped"] = len(get_mapped_table(s3, cochlea, "IHC", name))
        rows.append(row)
        print(row)
    table = pd.DataFrame(rows)
    write("readers", table)
    if not table["table_equal"].all():
        raise RuntimeError("An S3 table differs from the local table.")
    registry = table.dropna(subset=["mapped"]) if "mapped" in table else table.iloc[:0]
    print("VALUE_DICT counts:")
    for row in registry.itertuples():
        print(f'    {row.cochlea}: "{row.source}": {{"count": {int(row.mapped)}}}, C1 row {row.c1_row}')
    sv.readers(output, synapse_list, cells=f"{PREFIX}_synapse_cells.tsv", results=f"{PREFIX}_synapse_readers.tsv")


# Step record.

def record(output, cochlea_list, synapse_list):
    for cochlea in cochlea_list:
        vs.record_cochlea(output, cochlea, checks=f"{PREFIX}_check.tsv")
    for cochlea in synapse_list:
        sv.record_cochlea(output, cochlea, checks=f"{PREFIX}_synapse_check.tsv",
                          summary=f"{PREFIX}_synapse_summary.tsv")


STEPS = ["correct", "build", "synapses", "upload", "readers", "record"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=STEPS)
    parser.add_argument("-o", "--output", default=vs.DEFAULT_OUTPUT, help="Output folder (the folder of step 3).")
    parser.add_argument("--cochleae", nargs="+", default=None,
                        help="The cochleae. Default: every cochlea with an IHC_v11b processing entry, without the "
                             "pilot.")
    parser.add_argument("--confirm", action="store_true",
                        help="upload: run the commands. Without it, the commands are only printed.")
    args = parser.parse_args()
    cochlea_list = args.cochleae or applied()
    print(f"{len(cochlea_list)} cochleae: {', '.join(cochlea_list)}")
    if args.step == "correct":
        correct(args.output, cochlea_list)
    elif args.step == "build":
        build(args.output, cochlea_list)
    elif args.step == "synapses":
        synapses(args.output, synapse_cochleae(cochlea_list))
    elif args.step == "upload":
        upload(args.output, cochlea_list, synapse_cochleae(cochlea_list), args.confirm)
    elif args.step == "readers":
        readers(args.output, cochlea_list, synapse_cochleae(cochlea_list))
    elif args.step == "record":
        record(args.output, cochlea_list, synapse_cochleae(cochlea_list))


if __name__ == "__main__":
    main()
