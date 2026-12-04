"""Summarize the scores of run_evaluation.py by the data source of the crops.

The domains are test_v11 (the consensus crops) and mwfls_test (the MWfLS crops), and 'all' sums both.
"""

import argparse
import json
import os

import pandas as pd

from flamingo_tools.validation import compute_scores_from_counts

DOMAINS = {"consensus_2026-04": "test_v11", "mwfls_2026-11-30": "mwfls_test"}


def scores_by_domain(scores_path: str, crops_path: str) -> pd.DataFrame:
    """Sum the counts of each run of a synapses.json over the crops of each domain.

    Args:
        scores_path: The synapses.json of run_evaluation.py, with one key per run.
        crops_path: The crops.tsv of the data folder, with the columns Name and Source.

    Returns:
        One row per run and domain, with the counts and the scores.
    """
    crops = pd.read_csv(crops_path, sep="\t")
    domain = dict(zip(crops.Name, crops.Source.map(DOMAINS)))
    with open(scores_path) as f:
        entries = json.load(f)
    rows = []
    for run, entry in entries.items():
        counts = pd.DataFrame({key: entry[key] for key in ("crops", "tp", "fp", "fn")})
        counts["domain"] = [domain[os.path.splitext(name)[0]] for name in counts.crops]
        for name, group in [("all", counts)] + list(counts.groupby("domain")):
            tp, fp, fn = (int(group[key].sum()) for key in ("tp", "fp", "fn"))
            rows.append({"run": run, "domain": name, "tp": tp, "fp": fp, "fn": fn,
                         **compute_scores_from_counts(tp, fp, fn)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scores_path", help="The synapses.json of run_evaluation.py.")
    parser.add_argument("crops_path", help="The crops.tsv of the test data folder.")
    parser.add_argument("output_path", help="The output TSV.")
    args = parser.parse_args()
    table = scores_by_domain(args.scores_path, args.crops_path)
    table.to_csv(args.output_path, sep="\t", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
