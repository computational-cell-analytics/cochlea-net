"""Compare IHC models by the per-crop results of their watershed gridsearch on the same validation crops.

The result folders come from `gridsearch_ihc.py -o`, all with one search setting (min_size, fg_threshold). Each
model is scored at its own best parameter combination. The paired delta against the reference model is the mean
over the animals of the per-animal mean delta, with a 95% CI from resampling the animals. Crops of one animal share
stain and imaging, so the animal is the unit of the CI. With few animals the bootstrap CI is too narrow, so the
t-interval over the per-animal means and the number of animals with a positive delta are also given. Crops whose
annotation has no object are left out (see `load_gridsearch_results`).

Example (IHC_v12 val crops):
    python compare_gridsearch.py -i ~/Documents/lightsheet-cochlea/IHC_v12_training_data/val \\
        -r v11=gridsearch_v12/v11/gridsearch_results v12-2=gridsearch_v12/v12-2/gridsearch_results \\
        --reference v11 --fixed 0.7 0.6 1.0 -o comparison.tsv
"""
import argparse
import os
from glob import glob

import numpy as np
import pandas as pd
from scipy import stats

from flamingo_tools.segmentation.gridsearch import (
    PARAMETERS, best_combination, grid_edges, load_gridsearch_results, scores_at, search_setting,
)

ANNOTATION_SUFFIX = "_annotations"
N_BOOTSTRAP = 2000


def parse_results(values):
    """Map the '<name>=<folder>' arguments to an ordered dict of model names and result folders."""
    results = {}
    for value in values:
        name, separator, folder = value.partition("=")
        if not separator or not name or not folder:
            raise ValueError(f"Expected '<name>=<folder>', got {value!r}.")
        if name in results:
            raise ValueError(f"The model name {name!r} occurs twice.")
        results[name] = folder
    return results


def crop_info(crops, crops_file=None):
    """The cochlea, the animal and the source set of each crop.

    The animal is the cochlea without its side, so the left and right cochlea of one animal are one unit.
    """
    table = None
    if crops_file is not None and os.path.exists(crops_file):
        table = pd.read_csv(crops_file, sep="\t").set_index("Name")
    rows = []
    for crop in crops:
        if table is not None and crop in table.index:
            cochlea, source = table.loc[crop, "Cochlea"], table.loc[crop, "Source"]
        else:
            cochlea, source = crop.split("_")[0], "unknown"
        rows.append({"crop": crop, "cochlea": cochlea, "animal": cochlea.rsplit("-", 1)[0], "source": source})
    return pd.DataFrame(rows).set_index("crop")


def sign_flip_p(values, max_exact=20):
    """The two-sided p-value of the exact sign-flip test of the mean of `values` against 0.

    Under the null hypothesis each value has a symmetric distribution around 0, so every sign pattern is equally
    likely. The p-value is the fraction of the 2^n patterns whose absolute mean is at least the observed one.

    Raises:
        ValueError: For more than `max_exact` values (2^n patterns).
    """
    values = np.asarray(values, dtype=float)
    if len(values) > max_exact:
        raise ValueError(f"{len(values)} values: the exact test enumerates 2^n patterns, at most 2^{max_exact}.")
    signs = 1 - 2 * ((np.arange(2 ** len(values))[:, None] >> np.arange(len(values))) & 1)
    means = np.abs(signs @ values) / len(values)
    # The tolerance keeps the observed pattern in the count despite rounding.
    return float(np.mean(means >= abs(values.mean()) - 1e-12))


def animal_delta(delta, animals, seed=0):
    """The mean over the animals of the per-animal mean delta, with two 95% intervals.

    'ci_low'/'ci_high' come from resampling the animals. 't_low'/'t_high' are the t-interval over the per-animal
    means (NaN for one animal); with few animals the bootstrap interval is narrower. 'positive_animals' is the
    number of animals with a mean delta above 0. 'p_signflip' is the two-sided p-value of the exact sign-flip test
    of the per-animal means (all 2^n sign patterns): it needs no normal approximation, but with n animals it cannot
    go below 2 / 2^n.
    """
    per_animal = delta.groupby(animals).mean().to_numpy()
    n_animals = len(per_animal)
    rng = np.random.default_rng(seed)
    estimates = per_animal[rng.integers(n_animals, size=(N_BOOTSTRAP, n_animals))].mean(axis=1)
    low, high = np.percentile(estimates, [2.5, 97.5])
    mean = float(per_animal.mean())
    half_width = np.nan
    if n_animals > 1:
        half_width = stats.t.ppf(0.975, n_animals - 1) * per_animal.std(ddof=1) / np.sqrt(n_animals)
    return {"crops": len(delta), "animals": n_animals, "delta": mean, "ci_low": float(low), "ci_high": float(high),
            "t_low": float(mean - half_width), "t_high": float(mean + half_width),
            "positive_animals": int((per_animal > 0).sum()), "p_signflip": sign_flip_p(per_animal)}


def compare(results, val_dir, reference, fixed=None, crops_file=None):
    """Compare the gridsearch results of several models on the same validation crops.

    Args:
        results: Model name -> gridsearch result folder.
        val_dir: The validation folder of the gridsearch runs.
        reference: The model name that the paired deltas compare against.
        fixed: Optional parameter combination at which every model is also scored.
        crops_file: Optional TSV with the columns 'Name', 'Cochlea' and 'Source' for each crop.

    Returns:
        The summary per model, the Dice per crop and the paired deltas against the reference.

    Raises:
        ValueError: If the models come from searches with different settings (min_size, fg_threshold).
    """
    if reference not in results:
        raise ValueError(f"The reference {reference!r} is not one of the models {list(results)}.")
    # load_gridsearch_results raises for a crop without a result, so all models have the same crops.
    tables = {name: load_gridsearch_results(folder, val_dir) for name, folder in results.items()}
    setting = search_setting(pd.concat(tables.values()))
    crops = sorted(next(iter(tables.values()))["crop"].unique())
    info = crop_info(crops, crops_file)

    summary, per_crop = [], info.copy()
    for name, table in tables.items():
        combination, mean = best_combination(table)
        per_crop[name] = scores_at(table, combination)
        row = {"model": name, "crops": len(crops), **setting, **combination, "mean_dice": mean}
        for source, group in info.groupby("source"):
            row[f"mean_{source}"] = float(per_crop.loc[group.index, name].mean())
        if fixed is not None:
            per_crop[f"{name}_fixed"] = scores_at(table, fixed)
            row["mean_dice_fixed"] = float(per_crop[f"{name}_fixed"].mean())
        row["notes"] = "; ".join(grid_edges(table, combination))
        summary.append(row)

    deltas = []
    for name in results:
        if name == reference:
            continue
        delta = per_crop[name] - per_crop[reference]
        deltas.append({"model": name, "stratum": "all", **animal_delta(delta, info["animal"])})
        for source, group in info.groupby("source"):
            deltas.append({"model": name, "stratum": source,
                           **animal_delta(delta[group.index], info.loc[group.index, "animal"])})
    return pd.DataFrame(summary), per_crop.reset_index(), pd.DataFrame(deltas)


def left_out_crops(val_dir, crops):
    """The images of the validation folder without a score, i.e. the crops without annotated objects."""
    stems = [os.path.splitext(os.path.basename(path))[0] for path in glob(os.path.join(val_dir, "*.tif"))]
    return sorted(stem for stem in stems if not stem.endswith(ANNOTATION_SUFFIX) and stem not in set(crops))


def main():
    parser = argparse.ArgumentParser(
        description="Compare IHC models by the per-crop results of their watershed gridsearch (gridsearch_ihc.py -o) "
                    "on the same validation crops. Each model is scored at its own best combination. The paired "
                    "deltas against the reference model have a 95% CI from resampling the animals.")
    parser.add_argument("-i", "--input", required=True,
                        help="The validation folder of the gridsearch runs, with '<name>.tif' and "
                             "'<name>_annotations.tif'.")
    parser.add_argument("-r", "--results", required=True, nargs="+",
                        help="The result folders as '<name>=<folder>', "
                             "e.g. v12-2=gridsearch_v12/v12-2/gridsearch_results.")
    parser.add_argument("--reference", required=True, help="The model name that the paired deltas compare against.")
    parser.add_argument("--fixed", type=float, nargs=3, default=None,
                        metavar=("CENTER", "BOUNDARY", "SMOOTHING"),
                        help="Also score every model at this combination, e.g. 0.7 0.6 1.0 (IHC_v11 production).")
    parser.add_argument("--crops", default=None,
                        help="TSV with the columns 'Name', 'Cochlea' and 'Source' per crop. Default: crops.tsv in the "
                             "parent folder of --input, if it exists.")
    parser.add_argument("-o", "--output", default=None, help="Optional TSV file for the Dice per crop.")
    args = parser.parse_args()

    crops_file = args.crops or os.path.join(os.path.dirname(os.path.abspath(args.input)), "crops.tsv")
    fixed = None if args.fixed is None else dict(zip(PARAMETERS, args.fixed))
    summary, per_crop, deltas = compare(
        parse_results(args.results), args.input, args.reference, fixed=fixed, crops_file=crops_file,
    )

    with pd.option_context("display.width", 200, "display.max_columns", None, "display.precision", 4):
        print(f"Crops with annotated objects: {len(per_crop)}")
        left_out = left_out_crops(args.input, per_crop["crop"])
        if left_out:
            print(f"Left out (no annotated objects): {', '.join(left_out)}")
        print("\nModels at their own best combination:")
        print(summary.to_string(index=False))
        print(f"\nPaired delta of the Dice against {args.reference} (mean over animals, 95% CI from "
              f"{N_BOOTSTRAP} animal resamples):")
        print(deltas.to_string(index=False))

    if args.output is not None:
        per_crop.to_csv(args.output, sep="\t", index=False)
        print(f"\nDice per crop written to {args.output}")


if __name__ == "__main__":
    main()
