"""Apply the IHC count post-processing to the IHC rows of a base segmentation (README, "Step 6").

Every cochlea with a processing entry of the base gets the version <base>_pp1 (`version_source`). The cochleae with
the S3 table synapse_v12_<base> also get synapse_v12_<base>_pp1 (`synapse_version`). The result tables are
<version>_<table>.tsv in the output folder and in results/.

Steps:
- correct: C1 on the rows without a correction; the row counts and the doubtful windows of all rows.
- build: the versions and their 15 checks. A cochlea with a build keeps it without --overwrite.
- synapses: the synapse versions, their 7 checks and the synapses per IHC before and after. A cochlea with a match
  keeps it without --overwrite, if the S3 base table did not change.
- upload: per cochlea the version, then its synapse version, to the bucket; only with --confirm (ask Martin).
- readers: the S3 tables equal the local tables; the figure readers give the local counts.
- record: the record files reproducibility/postprocessing/<cochlea>_<source>.json.

The test T of a new base (`frozen_test.py`) needs the versions of the test cochleae: run correct and build with
--cochleae for them first.
"""
import argparse
import json
import os
from glob import glob

import pandas as pd

from flamingo_tools.s3_utils import create_s3_target, default_table_path, read_table

import synapse_version as sv
import version_source as vs
from common import PROCESSING, processing_entries, version_name, write_results
from data import get_mapped_table, read_source_table
from util import COCHLEA_DICT


def results_name(base, name):
    return f"{version_name(base)}_{name}.tsv"


def require(checks):
    print(checks[["cochlea", "check", "pass"]].to_string(index=False))
    if not checks["pass"].all():
        raise RuntimeError("A check failed; stop and report.")


def base_cochleae(base):
    """The cochleae with a processing entry of the base segmentation."""
    names = sorted(os.path.basename(path)[:-len("_IHC.json")] for path in glob(os.path.join(PROCESSING, "*_IHC.json")))
    return [cochlea for cochlea in names if any(e["segmentation_channel"] == base for e in processing_entries(cochlea))]


def quality_table(output, cochlea):
    return pd.read_csv(vs.correct_file(output, cochlea, "quality"), sep="\t").set_index("variant")


def correct(output, cochlea_list, base):
    for cochlea in cochlea_list:
        vs.correct_row(output, cochlea, base)
    quality = pd.concat([quality_table(output, cochlea).reset_index() for cochlea in cochlea_list], ignore_index=True)
    windows = pd.concat([pd.read_csv(vs.correct_file(output, cochlea, "windows"), sep="\t")
                         for cochlea in cochlea_list], ignore_index=True)
    doubtful = vs.doubtful_stretches(windows)
    write_results(results_name(base, "row_quality"), quality, output, update=True)
    write_results(results_name(base, "doubtful"), doubtful, output, update=True)
    counts = quality.pivot(index="cochlea", columns="variant", values="count")
    counts["change"] = counts[vs.VARIANT] / counts["C0"] - 1
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(counts.round(3).to_string())
        print(doubtful.round(3).to_string(index=False))
    print(quality.groupby("variant")[["row", "gap_cells", "count"]].sum())


def build(output, cochlea_list, base, overwrite):
    builds, checks = [], []
    for cochlea in cochlea_list:
        path = os.path.join(output, f"build_{cochlea}.json")
        rebuilt = overwrite or not os.path.exists(path)
        if rebuilt:
            vs.build_cochlea(output, cochlea, base, overwrite=True)
        with open(path) as f:
            info = json.load(f)
        builds.append({**vs.build_summary(output, info), "commit": info["commit"], "uncommitted": info["uncommitted"],
                       "rebuilt": rebuilt})
        checks += vs.check_cochlea(output, cochlea, base)
    write_results(results_name(base, "build"), pd.DataFrame(builds).drop(columns="removed"), output, update=True)
    checks = write_results(results_name(base, "check"), pd.DataFrame(checks), output, update=True)
    require(checks[checks["cochlea"].isin(cochlea_list)])


def synapses(output, cochlea_list, base, overwrite):
    matches, checks = [], []
    for cochlea in cochlea_list:
        path = sv.work_file(output, cochlea, "match.json")
        if overwrite or not os.path.exists(path):
            sv.match_cochlea(output, cochlea, base)
        else:
            # A kept match must still describe the S3 base table.
            table = read_table(default_table_path(cochlea, sv.base_source(base), s3=True), s3=True)
            saved = sv.read_tsv(sv.work_file(output, cochlea, "base.tsv"))
            checks.append({"cochlea": cochlea, "check": "S3 base table equals the base table of the match",
                           "pass": bool(table.equals(saved)), "detail": json.dumps({"rows": len(table)})})
        with open(path) as f:
            matches.append(json.load(f))
        checks += sv.check_cochlea(output, cochlea, base)
    write_results(results_name(base, "match"), pd.DataFrame(matches), output, update=True)
    checks = write_results(results_name(base, "synapse_check"), pd.DataFrame(checks), output, update=True)
    require(checks[checks["cochlea"].isin(cochlea_list)])
    cells, summary = sv.summary(output, cochlea_list, base)
    cells.to_csv(os.path.join(output, results_name(base, "synapse_cells")), sep="\t", index=False)
    write_results(results_name(base, "synapse_summary"), summary, output, update=True)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(summary.round(3).to_string(index=False))


def upload(output, cochlea_list, synapse_list, base, confirm):
    rows = []
    for cochlea in cochlea_list:
        rows += vs.upload(output, cochlea, base, confirm)
        if cochlea in synapse_list:
            rows += sv.upload(output, cochlea, base, confirm)
    if not confirm:
        return
    table = write_results(results_name(base, "upload"), pd.DataFrame(rows), output, update=True)
    if not table["rclone_check"].all():
        raise RuntimeError("An upload differs from the local files; stop and report.")


def readers(output, cochlea_list, synapse_list, base):
    """The S3 table of each version equals the local table. For the cochleae of the figure registry
    (util.COCHLEA_DICT), `get_mapped_table` gives the count for VALUE_DICT, which must be the C1 row."""
    s3 = create_s3_target()
    name = version_name(base)
    rows = []
    for cochlea in cochlea_list:
        local = pd.read_csv(os.path.join(vs.table_folder(output, cochlea, base), "default.tsv"), sep="\t")
        remote = read_source_table(s3, cochlea, name)
        row = {"cochlea": cochlea, "source": name, "table_equal": bool(remote.equals(local)),
               "c1_row": int(quality_table(output, cochlea).loc[vs.VARIANT, "row"])}
        if name in COCHLEA_DICT.get(cochlea, {}).get("IHC", {}):
            row["mapped"] = len(get_mapped_table(s3, cochlea, "IHC", name))
        rows.append(row)
        print(row)
    table = write_results(results_name(base, "readers"), pd.DataFrame(rows), output, update=True)
    if not table["table_equal"].all():
        raise RuntimeError("An S3 table differs from the local table.")
    registry = table.dropna(subset=["mapped"]) if "mapped" in table else table.iloc[:0]
    print("VALUE_DICT counts:")
    for row in registry.itertuples():
        print(f'    {row.cochlea}: "{row.source}": {{"count": {int(row.mapped)}}}, C1 row {row.c1_row}')
    if not synapse_list:
        return
    cells = pd.read_csv(os.path.join(output, results_name(base, "synapse_cells")), sep="\t")
    synapse_readers = write_results(results_name(base, "synapse_readers"), sv.readers(synapse_list, base, cells),
                                    output, update=True)
    if not (synapse_readers["counts_equal"].all() and (synapse_readers["without_signal"] == 0).all()):
        raise RuntimeError("The synapse readers differ from the local counts.")


def record(output, cochlea_list, synapse_list, base):
    def table(name):
        return pd.read_csv(os.path.join(output, results_name(base, name)), sep="\t")

    for cochlea in cochlea_list:
        vs.record_cochlea(output, cochlea, base, table("check"))
    for cochlea in synapse_list:
        sv.record_cochlea(output, cochlea, table("synapse_check"), table("synapse_summary"))


STEPS = ["correct", "build", "synapses", "upload", "readers", "record"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=STEPS)
    parser.add_argument("--base", required=True, help="The base segmentation, for example IHC_v12.")
    parser.add_argument("-o", "--output", default=None,
                        help="Output folder. Default: `version_source.version_output` of the base.")
    parser.add_argument("--cochleae", nargs="+", default=None,
                        help="The cochleae. Default: every cochlea with a processing entry of the base.")
    parser.add_argument("--overwrite", action="store_true", help="build, synapses: build or match again.")
    parser.add_argument("--confirm", action="store_true",
                        help="upload: run the commands. Without it, the commands are only printed.")
    args = parser.parse_args()
    output = args.output or vs.version_output(args.base)
    os.makedirs(output, exist_ok=True)
    cochlea_list = args.cochleae or base_cochleae(args.base)
    print(f"{len(cochlea_list)} cochleae: {', '.join(cochlea_list)}")
    synapse_list = [] if args.step in ("correct", "build") else \
        [cochlea for cochlea in cochlea_list if sv.has_base_table(cochlea, args.base)]
    if args.step == "correct":
        correct(output, cochlea_list, args.base)
    elif args.step == "build":
        build(output, cochlea_list, args.base, args.overwrite)
    elif args.step == "synapses":
        synapses(output, synapse_list, args.base, args.overwrite)
    elif args.step == "upload":
        upload(output, cochlea_list, synapse_list, args.base, args.confirm)
    elif args.step == "readers":
        readers(output, cochlea_list, synapse_list, args.base)
    elif args.step == "record":
        record(output, cochlea_list, synapse_list, args.base)


if __name__ == "__main__":
    main()
