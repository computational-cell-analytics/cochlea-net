"""Compare the synapse detections of model generations on the whole cochleae of the MWfLS and iDISCO cohorts.

A whole cochlea has no ground truth. The comparison shows:
- the synapses per IHC of each model;
- the IHCs without a synapse along the cochlea, where a long stretch can be a missing part of the prediction;
- the detections that the new model shares with the reference model, and the ones that it adds;
- the CtBP2 contrast (SNR) of the shared and of the added detections.

See doc/synapse_models.md, "The whole-cochlea result".
"""
import argparse
import os

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from flamingo_tools.s3_utils import create_s3_target
from flamingo_tools.synapse_detection.stain_comparison import match_stains

from data import read_source_table
from panel_style import (
    AXIS_LINE_WIDTH, COLORS, DATA_LINE_WIDTH, FONT_SIZE, MARKER_SIZE, box_plot, new_panel, nice_upper, save_panel,
    style, text_key,
)
from plot_mwfls import COHORTS, MODEL_VERSIONS, VERSION_LABELS, load_tables, plot_counts_by_model
from util import COCHLEA_DICT, COHORT_DICT, cochlea_label, cohort_cochleae

# The model generations of the comparison, keys of plot_mwfls.MODEL_VERSIONS. The reference model is
# CochleaNet synapse v3 on IHC_v11, the new model is v12-ens on IHC_v11b.
MODELS = ["cochleanet", "mwfls", "mwfls_v12"]
REFERENCE = "cochleanet"
NEW = "mwfls_v12"
# The maximal distance in micrometers of a detection of the new model to its partner of the reference
# model. Both models detect the maxima of a heatmap of the same image, so the peaks of one punctum lie
# within a few voxels.
MATCH_DISTANCE = 1.0
# A detection with a CtBP2 SNR below this value has little contrast to its local background.
LOW_SNR = 3.0
# The number of IHCs in the rolling mean of the coverage panel.
ROLLING_WINDOW = 11
# The print size of each panel in mm (width, height).
PANEL_SIZES = {"coverage": (180, 80), "overlap": (120, 55), "snr": (180, 60)}


def model_label(model: str) -> str:
    """Return the version label of the synapse model of a model generation, e.g. "v12"."""
    return VERSION_LABELS[MODEL_VERSIONS[model]["synapse"]]


def load_model_tables(models=MODELS) -> dict:
    """Load the tables of each model generation, see plot_mwfls.load_tables.

    The synapses of the NEW model get the CtBP2 spot measures, see data.get_synapse_table.

    Returns:
        Mapping of a key of MODEL_VERSIONS to the output of load_tables.
    """
    return {
        model: load_tables(intensity=("synapse",) if model == NEW else (), versions=MODEL_VERSIONS[model])
        for model in models
    }


def load_detections(models=(REFERENCE, NEW)) -> dict:
    """Read all detections of the synapse source of each model generation from S3.

    Returns:
        Mapping of a key of MODEL_VERSIONS to a mapping of cochlea name to the table.
    """
    s3 = create_s3_target()
    return {
        model: {
            name: read_source_table(s3, name, MODEL_VERSIONS[model]["synapse"])
            for cohort in COHORTS for name in cohort_cochleae(cohort)
        }
        for model in models
    }


def zero_runs(ihcs: pd.DataFrame) -> dict:
    """Find the longest run of adjacent IHCs without a synapse along the cochlea.

    Args:
        ihcs: IHC table with the columns 'length_fraction' and 'syn_per_IHC'.

    Returns:
        The number of IHCs of the run ('longest_zero_run') and the length fraction of its first and its
        last IHC ('run_start', 'run_end'). Without an IHC without synapses, the run has 0 IHCs and NaN ends.
    """
    ordered = ihcs.sort_values("length_fraction", kind="stable")
    zero = (ordered["syn_per_IHC"] == 0).to_numpy()
    fractions = ordered["length_fraction"].to_numpy()
    longest, end, current = 0, -1, 0
    for index, is_zero in enumerate(zero):
        current = current + 1 if is_zero else 0
        if current > longest:
            longest, end = current, index
    if longest == 0:
        return {"longest_zero_run": 0, "run_start": np.nan, "run_end": np.nan}
    return {"longest_zero_run": longest, "run_start": fractions[end - longest + 1], "run_end": fractions[end]}


def coverage_table(tables_by_model: dict) -> pd.DataFrame:
    """Summarize the synapses per IHC of each cochlea and model generation.

    Args:
        tables_by_model: Mapping of a key of MODEL_VERSIONS to the output of load_tables.

    Returns:
        One row per cochlea and model, with the number of IHCs and of counted synapses, the mean synapses
        per IHC, the share of IHCs without a synapse and the output of zero_runs.
    """
    rows = []
    for cohort in COHORTS:
        for name in cohort_cochleae(cohort):
            for model, tables in tables_by_model.items():
                ihcs = tables["IHC"][name]
                rows.append({
                    "cohort": cohort, "cochlea": name, "alias": cochlea_label(name, COCHLEA_DICT[name]),
                    "model": model_label(model), "n_ihcs": len(ihcs), "n_synapses": int(ihcs["syn_per_IHC"].sum()),
                    "synapses_per_ihc": ihcs["syn_per_IHC"].mean(), "zero_share": (ihcs["syn_per_IHC"] == 0).mean(),
                    **zero_runs(ihcs),
                })
    return pd.DataFrame(rows)


def classify_new_synapses(
    reference_detections: pd.DataFrame, new_detections: pd.DataFrame, reference_synapses: pd.DataFrame,
    new_synapses: pd.DataFrame, max_dist: float = MATCH_DISTANCE,
) -> tuple:
    """Match all detections of two models one to one and mark the counted synapses that have a partner.

    The match uses all detections of a model, so that a synapse that counts for another IHC in the other
    model still finds its partner.

    Args:
        reference_detections: All detections of the reference model, with 'spot_id' and 'x', 'y', 'z' in
            micrometers.
        new_detections: All detections of the new model.
        reference_synapses: The counted synapses of the reference model, a subset of reference_detections.
        new_synapses: The counted synapses of the new model, a subset of new_detections.
        max_dist: The maximal distance of a match in micrometers.

    Returns:
        The counted synapses of the new model with the column 'shared' (True if it has a reference
        partner), and the share of the counted reference synapses that have a partner of the new model.
    """
    reference, new = match_stains(reference_detections, new_detections, max_dist=max_dist)
    matched_reference = reference.loc[reference["matched"], "spot_id"]
    matched_new = new.loc[new["matched"], "spot_id"]
    kept_share = reference_synapses["spot_id"].isin(matched_reference).mean()
    return new_synapses.assign(shared=new_synapses["spot_id"].isin(matched_new)), kept_share


def overlap_table(tables_by_model: dict, detections: dict, reference: str = REFERENCE, new: str = NEW) -> tuple:
    """Compare the counted synapses of two model generations for each cochlea, see classify_new_synapses.

    Args:
        tables_by_model: Mapping of a key of MODEL_VERSIONS to the output of load_tables. The synapses
            of the new model need the column 'snr'.
        detections: Output of load_detections for both models.
        reference: Key of the reference model.
        new: Key of the new model.

    Returns:
        - One row per cochlea with the number of counted synapses of both models, the share of the
          reference synapses that the new model keeps, the share of the new synapses without a reference
          partner, and the median SNR and the share of SNR < LOW_SNR of the shared and of the added
          synapses. A synapse without an SNR is left out of the SNR values.
        - Mapping of cochlea name to the output table of classify_new_synapses.
    """
    rows, classified = [], {}
    for cohort in COHORTS:
        for name in cohort_cochleae(cohort):
            synapses, kept_share = classify_new_synapses(
                detections[reference][name], detections[new][name],
                tables_by_model[reference]["synapse"][name], tables_by_model[new]["synapse"][name],
            )
            classified[name] = synapses
            row = {
                "cohort": cohort, "cochlea": name, "alias": cochlea_label(name, COCHLEA_DICT[name]),
                f"n_{model_label(reference)}": len(tables_by_model[reference]["synapse"][name]),
                f"n_{model_label(new)}": len(synapses), "kept_share": kept_share,
                "added_share": (~synapses["shared"]).mean(),
            }
            for status, selected in (("shared", synapses["shared"]), ("added", ~synapses["shared"])):
                snr = synapses.loc[selected, "snr"].dropna()
                row[f"snr_median_{status}"] = snr.median()
                row[f"low_snr_share_{status}"] = (snr < LOW_SNR).mean() if len(snr) > 0 else np.nan
            rows.append(row)
    return pd.DataFrame(rows), classified


def comparison_table(coverage: pd.DataFrame, overlap: pd.DataFrame) -> pd.DataFrame:
    """Join the coverage and the overlap values in one row per cochlea.

    The coverage columns get the model label as suffix, e.g. 'synapses_per_ihc_v12'.
    """
    values = ["n_ihcs", "synapses_per_ihc", "zero_share", "longest_zero_run", "run_start", "run_end"]
    wide = coverage.pivot(index="cochlea", columns="model", values=values)
    models = list(dict.fromkeys(coverage["model"]))
    wide = wide.reindex(columns=pd.MultiIndex.from_product([values, models]))
    wide.columns = [f"{value}_{model}" for value, model in wide.columns]
    counts = [column for column in wide.columns if column.startswith(("n_ihcs_", "longest_zero_run_"))]
    wide = wide.astype({column: "Int64" for column in counts})
    return overlap.merge(wide.reset_index(), on="cochlea", how="left")


def _rolling_profile(ihcs: pd.DataFrame, window: int):
    ordered = ihcs.sort_values("length_fraction", kind="stable")
    rolling = ordered["syn_per_IHC"].rolling(window, center=True, min_periods=1).mean()
    return ordered["length_fraction"].to_numpy(), rolling.to_numpy(), ordered["syn_per_IHC"].to_numpy() == 0


@style()
def plot_synapse_coverage(
    tables_by_model: dict, save_path: str, reference: str = REFERENCE, new: str = NEW,
    window: int = ROLLING_WINDOW, plot: bool = False, labels: dict = None,
):
    """Plot the synapses per IHC along the cochlea for the reference and the new model, one axis per cochlea.

    The lines are the rolling mean over `window` adjacent IHCs: the reference model in gray, the new model
    in the cohort color. The ticks below 0 mark the IHCs without a synapse, the new model above the
    reference model. A stretch of ticks of only the new model can be a missing part of its prediction.

    Args:
        tables_by_model: Mapping of a key of MODEL_VERSIONS to the output of load_tables.
        save_path: Output path without an extension.
        reference: Key of the reference model.
        new: Key of the new model.
        window: Number of IHCs of the rolling mean.
        plot: Show interactive plot.
        labels: Mapping of the reference and the new model to their labels in the key. Default: the version
            labels of their synapse models, see model_label.
    """
    labels = labels or {model: model_label(model) for model in (reference, new)}
    n_columns = max(len(cohort_cochleae(cohort)) for cohort in COHORTS)
    # The x axes are not shared, so that an axis without an axis below it keeps its tick labels.
    fig, axes = new_panel(*PANEL_SIZES["coverage"], nrows=len(COHORTS), ncols=n_columns, sharey=True, squeeze=False)
    profiles = {
        (model, name): _rolling_profile(tables_by_model[model]["IHC"][name], window)
        for model in (reference, new) for cohort in COHORTS for name in cohort_cochleae(cohort)
    }
    upper = nice_upper(max(np.nanmax(rolling) for _, rolling, _ in profiles.values()))
    # The ticks of the IHCs without a synapse lie below 0, the new model above the reference model.
    rug_rows = {new: -0.07 * upper, reference: -0.15 * upper}
    for row, cohort in zip(axes, COHORTS):
        color = COHORT_DICT[cohort]["color"]
        names = cohort_cochleae(cohort)
        for ax, name in zip(row, names):
            for model, line_color in ((reference, COLORS["gray"]), (new, color)):
                x, rolling, zero = profiles[(model, name)]
                ax.plot(x, rolling, color=line_color, linewidth=DATA_LINE_WIDTH, zorder=2 if model == new else 1)
                ax.plot(x[zero], np.full(zero.sum(), rug_rows[model]), linestyle="none", marker="|",
                        markersize=0.75 * MARKER_SIZE, markeredgewidth=0.5, color=line_color)
            ax.set_title(cochlea_label(name, COCHLEA_DICT[name]))
            ax.set_xlim(0, 1)
            # Short labels, so that the labels of adjacent axes do not touch.
            ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        for ax in row[len(names):]:
            ax.axis("off")

    axes[0, 0].set_ylim(-0.2 * upper, upper)
    axes[0, 0].set_yticks([tick for tick in MaxNLocator(nbins=3, integer=True).tick_values(0, upper) if tick >= 0])
    for row in axes:
        row[0].set_ylabel("Synapses per IHC")
    fig.supxlabel("Length fraction", fontsize=FONT_SIZE, fontweight="bold")
    entries = [(labels[reference], COLORS["gray"])]
    entries += [(f"{labels[new]} {COHORT_DICT[cohort]['label']}", COHORT_DICT[cohort]["color"]) for cohort in COHORTS]
    # The key sits in the last axis of the last row, which has no cochlea.
    text_key(axes[-1, -1], entries, loc="center")
    save_panel(fig, save_path, plot)


def _set_cochlea_xaxis(ax, aliases):
    ax.set_xticks(np.arange(len(aliases)))
    ax.set_xticklabels(aliases, rotation=90)
    ax.set_xlim(-0.6, len(aliases) - 0.4)


def _cochlea_colors(table: pd.DataFrame) -> list:
    return [COHORT_DICT[cohort]["color"] for cohort in table["cohort"]]


@style()
def plot_synapse_overlap(
    overlap: pd.DataFrame, save_path: str, reference: str = REFERENCE, new: str = NEW, plot: bool = False,
):
    """Plot the share of the reference synapses that the new model keeps, and the share of the new synapses
    without a reference partner, one bar per cochlea in its cohort color.

    Args:
        overlap: The first output of overlap_table.
        save_path: Output path without an extension.
        reference: Key of the reference model of overlap_table.
        new: Key of the new model of overlap_table.
        plot: Show interactive plot.
    """
    reference, new = model_label(reference), model_label(new)
    fig, axes = new_panel(*PANEL_SIZES["overlap"], ncols=2, sharey=True)
    titles = {"kept_share": f"{reference} synapses kept by {new}", "added_share": f"{new} synapses without {reference}"}
    for ax, (column, title) in zip(axes, titles.items()):
        ax.bar(np.arange(len(overlap)), 100 * overlap[column], width=0.7, color=_cochlea_colors(overlap), linewidth=0)
        _set_cochlea_xaxis(ax, overlap["alias"])
        ax.set_title(title)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Share (%)")
    text_key(axes[1], [(COHORT_DICT[cohort]["label"], COHORT_DICT[cohort]["color"]) for cohort in COHORTS],
             outside=True)
    save_panel(fig, save_path, plot)


@style()
def plot_synapse_new_spot_snr(
    overlap: pd.DataFrame, classified: dict, save_path: str, reference: str = REFERENCE, new: str = NEW,
    plot: bool = False,
):
    """Plot the CtBP2 SNR of the synapses of the new model: the shared synapses in gray and the added synapses
    in the cohort color, two boxes per cochlea. The fliers are hidden. The dashed line is LOW_SNR.

    Args:
        overlap: The first output of overlap_table, for the cochlea order and the labels.
        classified: The second output of overlap_table.
        save_path: Output path without an extension.
        reference: Key of the reference model of overlap_table.
        new: Key of the new model of overlap_table.
        plot: Show interactive plot.
    """
    reference, new = model_label(reference), model_label(new)
    fig, ax = new_panel(*PANEL_SIZES["snr"])
    offset = 0.2
    upper = LOW_SNR
    for position, (name, cohort) in enumerate(zip(overlap["cochlea"], overlap["cohort"])):
        synapses = classified[name].dropna(subset=["snr"])
        for shift, selected, color in (
            (-offset, synapses["shared"], COLORS["gray"]), (offset, ~synapses["shared"], COHORT_DICT[cohort]["color"]),
        ):
            values = synapses.loc[selected, "snr"].to_numpy()
            if len(values) == 0:
                continue
            artists = box_plot(ax, values, position + shift, color, width=0.32)
            upper = max(upper, max(np.max(whisker.get_ydata()) for whisker in artists["whiskers"]))
    ax.axhline(LOW_SNR, color=COLORS["gray"], linestyle="--", linewidth=AXIS_LINE_WIDTH, zorder=0)
    _set_cochlea_xaxis(ax, overlap["alias"])
    ax.set_ylim(0, nice_upper(upper))
    ax.set_ylabel("CtBP2 SNR")
    entries = [(f"{new} and {reference}", COLORS["gray"])]
    entries += [(f"only {new}, {COHORT_DICT[cohort]['label']}", COHORT_DICT[cohort]["color"]) for cohort in COHORTS]
    text_key(ax, entries, outside=True)
    save_panel(fig, save_path, plot)


def print_summary(comparison: pd.DataFrame, models):
    """Print the mean and the sample SD over the cochleae of each cohort for the main values."""
    labels = [model_label(model) for model in models]
    columns = [f"synapses_per_ihc_{label}" for label in labels] + [f"zero_share_{label}" for label in labels]
    columns += ["kept_share", "added_share", "snr_median_shared", "snr_median_added", "low_snr_share_added"]
    for cohort in COHORTS:
        values = comparison[comparison["cohort"] == cohort]
        print(f"\n{COHORT_DICT[cohort]['label']} (n = {len(values)} cochleae)")
        for column in columns:
            print(f"  {column}: {values[column].mean():.2f} +/- {values[column].std(ddof=1):.2f}")


def main():
    parser = argparse.ArgumentParser(description="Compare the synapse models on whole MWfLS and iDISCO cochleae.")
    parser.add_argument("--figure_dir", "-f", type=str, default="./panels/synapse_models",
                        help="Output directory for the plots and the table.")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.figure_dir, exist_ok=True)

    def out(name):
        return os.path.join(args.figure_dir, name)

    tables_by_model = load_model_tables()
    coverage = coverage_table(tables_by_model)
    overlap, classified = overlap_table(tables_by_model, load_detections())
    comparison = comparison_table(coverage, overlap)
    comparison.to_csv(out("synapse_model_comparison.tsv"), sep="\t", index=False)
    print(comparison.drop(columns=["cohort", "cochlea"]).to_string(index=False, float_format="{:.2f}".format))
    print_summary(comparison, MODELS)

    plot_counts_by_model(tables_by_model, out("synapse_counts_by_model"), plot=args.plot, structures=("synapse",))
    plot_counts_by_model(
        tables_by_model, out("synapse_counts_by_model_outlier"), plot=args.plot, structures=("synapse",),
        remove_outliers=True,
    )
    plot_synapse_coverage(tables_by_model, out("synapse_coverage"), plot=args.plot)
    plot_synapse_overlap(overlap, out("synapse_overlap"), plot=args.plot)
    plot_synapse_new_spot_snr(overlap, classified, out("synapse_new_spot_snr"), plot=args.plot)


if __name__ == "__main__":
    main()
