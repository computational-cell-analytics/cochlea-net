"""Compare the IHC rows and the synapses per IHC before and after the IHC post-processing pp1 on the whole cochleae
of the MWfLS and iDISCO cohorts.

The post-processing pp1 corrects the merged and the split IHCs of the IHC_v11b row, see doc/ihc_postprocessing.md.
Its synapses are the v12 detections of IHC_v11b, matched again to the corrected row. A whole cochlea has no ground
truth. The comparison shows:
- the IHC count and the synapses per IHC of v11 (synapses v3), v11b and v11b-pp1 (synapses v12), and the gap cells
  of the post-processing records;
- the share of the row IHCs with the size of a merge or of a fragment;
- the spread of the synapses per IHC;
- the actions of the correction and the doubtful windows of its reference report.

See doc/analysis.md, "IHC post-processing comparison".
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from flamingo_tools.postprocessing.ihc_quality import ihc_row_quality
from flamingo_tools.s3_utils import create_s3_target

from data import read_source_table
from panel_style import AXIS_LINE_WIDTH, COLORS, MARKER_SIZE, new_panel, save_panel, style
from plot_mwfls import (
    COHORT_MARKERS, COHORTS, MODEL_VERSIONS, draw_counts_by_model, draw_values_by_model, load_tables,
)
from plot_synapse_models import plot_synapse_coverage
from util import COCHLEA_DICT, COHORT_DICT, VALUE_DICT, cochlea_components, cochlea_label, cohort_cochleae

# The model generations of the comparison, keys of plot_mwfls.MODEL_VERSIONS: the CochleaNet models (IHC_v11 with
# the synapses v3), the base of the post-processing (IHC_v11b with the synapses v12) and the post-processed row.
MODELS = ["cochleanet", "mwfls_v12", "mwfls_v12_pp1"]
BASE = "mwfls_v12"
POST = "mwfls_v12_pp1"
# The record files of the post-processed sources: '<cochlea>_<source>.json'.
RECORD_DIR = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reproducibility", "postprocessing")
)
# The relative tail of the synapses per IHC, as in scripts/ihc_postprocessing/synapse_version.py: an IHC with more
# than LOCAL_FACTOR times the median synapse count of the LOCAL_CELLS nearest IHCs by length fraction.
LOCAL_CELLS = 21
LOCAL_FACTOR = 2.0
# The size classes of ihc_row_quality that mark a probable merge or split.
SIZE_CLASSES = {"merged": "Merged IHCs", "fragment": "Fragments"}
# The actions of the correction in changes.tsv, in the order of the bars, with their colors.
ACTIONS = {
    "keep": COLORS["light_gray"], "merge": COLORS["blue"], "split": COLORS["orange"],
    "repartition": COLORS["purple"], "remove": COLORS["red"],
}
# The labels of BASE and POST in the key of the coverage panel: only the IHC row differs.
COVERAGE_LABELS = {BASE: "IHC v11b", POST: "IHC v11b-pp1"}
# The print size of each panel in mm (width, height).
PANEL_SIZES = {"counts": (120, 55), "size_classes": (90, 50), "spread": (140, 50), "corrections": (180, 60)}


def _cochleae():
    return [name for cohort in COHORTS for name in cohort_cochleae(cohort)]


def _cohort_of(name: str) -> str:
    return next(cohort for cohort in COHORTS if name in cohort_cochleae(cohort))


def read_count_record(cochlea: str, source: str = MODEL_VERSIONS[POST]["IHC"], record_dir: str = RECORD_DIR) -> dict:
    """Read the row and gap counts of a post-processed IHC source from its record file.

    The count of a cochlea is the row plus the gap cells: the cells that fit in the gaps between the neighbours
    of one row component. The gap cells are model misses, so they are no denominator of the synapses per IHC.

    Args:
        cochlea: Name of the cochlea.
        source: Name of the post-processed source.
        record_dir: Folder of the record files.

    Returns:
        The base source ('base') and the counts 'row_base', 'gap_cells_base', 'count_base', 'row', 'gap_cells'
        and 'count'.

    Raises:
        ValueError: If a row count differs from the count of VALUE_DICT, which load_tables checks.
    """
    with open(os.path.join(record_dir, f"{cochlea}_{source}.json"), encoding="utf-8") as f:
        record = json.load(f)
    base, result = record["base_segmentation"], record["result"]
    for version, row in ((base, result["row_base"]), (source, result["row"])):
        expected = VALUE_DICT[cochlea]["IHC"][version]["count"]
        if row != expected:
            raise ValueError(f"{cochlea} {version}: the record has {row} row cells, VALUE_DICT documents {expected}.")
    keys = ["row_base", "gap_cells_base", "count_base", "row", "gap_cells", "count"]
    return {"base": base, **{key: result[key] for key in keys}}


def local_ratio(ihcs: pd.DataFrame, n_cells: int = LOCAL_CELLS) -> pd.Series:
    """Return the synapses of each IHC over the median of the n_cells nearest IHCs by length fraction.

    The median needs more than half of the window. A median of 0 gives NaN.

    Args:
        ihcs: IHC table with the columns 'length_fraction' and 'syn_per_IHC'.
        n_cells: Number of IHCs of the window, the IHC itself included.

    Returns:
        The ratio, in the order of the table.
    """
    ordered = ihcs.reset_index(drop=True).sort_values("length_fraction", kind="stable")
    median = ordered["syn_per_IHC"].rolling(n_cells, center=True, min_periods=n_cells // 2 + 1).median()
    return (ordered["syn_per_IHC"] / median.replace(0, np.nan)).sort_index().set_axis(ihcs.index)


def spread_table(tables_by_model: dict, models=(BASE, POST)) -> pd.DataFrame:
    """Summarize the spread of the synapses per IHC of each cochlea and model generation.

    Args:
        tables_by_model: Mapping of a key of MODEL_VERSIONS to the output of plot_mwfls.load_tables.
        models: The model generations.

    Returns:
        One row per cochlea and model with the number of IHCs, the mean and the sample SD of the synapses per
        IHC, the share of IHCs without a synapse ('zero_share') and the share above LOCAL_FACTOR times the local
        median ('local_tail_share', see local_ratio).
    """
    rows = []
    for name in _cochleae():
        for model in models:
            ihcs = tables_by_model[model]["IHC"][name]
            synapses = ihcs["syn_per_IHC"]
            rows.append({
                "cochlea": name, "model": model, "n_ihcs": len(ihcs), "synapses_per_ihc": synapses.mean(),
                "synapses_sd": synapses.std(ddof=1), "zero_share": (synapses == 0).mean(),
                "local_tail_share": (local_ratio(ihcs) > LOCAL_FACTOR).mean(),
            })
    return pd.DataFrame(rows)


def size_class_table(tables_by_model: dict, models=(BASE, POST)) -> pd.DataFrame:
    """Return the share of the row IHCs in each class of ihc_row_quality for each cochlea and model generation.

    The classes come from the size of an IHC relative to the median of its 21 nearest row neighbours, with the
    default ranges and the default row path of ihc_row_quality. Without the ellipsoids, no IHC has the class
    'shape'.

    Args:
        tables_by_model: Mapping of a key of MODEL_VERSIONS to the output of plot_mwfls.load_tables.
        models: The model generations.

    Returns:
        One row per cochlea and model with the number of row IHCs and the columns '<class>_share' for 'normal',
        'merged', 'fragment' and 'off_row'.
    """
    rows = []
    for name in _cochleae():
        for model in models:
            source = MODEL_VERSIONS[model]["IHC"]
            table = tables_by_model[model]["IHC"][name]
            objects, _ = ihc_row_quality(table, cochlea_components(name, "IHC", source))
            classes = objects["class"].value_counts(normalize=True)
            rows.append({
                "cochlea": name, "model": model, "n_row": len(objects),
                **{f"{label}_share": classes.get(label, 0.0) for label in ("normal", "merged", "fragment", "off_row")},
            })
    return pd.DataFrame(rows)


def correction_table(changes: dict, windows: dict) -> pd.DataFrame:
    """Summarize the actions of the correction and its doubtful windows for each cochlea.

    Args:
        changes: Mapping of cochlea name to its changes.tsv: one row per row label of the base, with the
            column 'action'.
        windows: Mapping of cochlea name to its windows.tsv: one row per window, with the columns 'doubtful'
            and 'owned' (the row instances of the base that the window owns).

    Returns:
        One row per cochlea with the number of base row labels, the share of each action of ACTIONS
        ('<action>_share'), the number of windows and of doubtful windows, and the share of the base row
        instances in doubtful windows ('doubtful_share').

    Raises:
        ValueError: If changes.tsv has an action that ACTIONS does not list.
    """
    rows = []
    for name, table in changes.items():
        unknown = set(table["action"]) - set(ACTIONS)
        if unknown:
            raise ValueError(f"{name}: unknown actions {sorted(unknown)} in changes.tsv.")
        actions = table["action"].value_counts(normalize=True)
        window_table = windows[name]
        doubtful = window_table["doubtful"].astype(bool)
        rows.append({
            "cochlea": name, "n_base_row": len(table), **{f"{action}_share": actions.get(action, 0.0)
                                                          for action in ACTIONS},
            "n_windows": len(window_table), "doubtful_windows": int(doubtful.sum()),
            "doubtful_share": window_table.loc[doubtful, "owned"].sum() / window_table["owned"].sum(),
        })
    return pd.DataFrame(rows)


def load_correction_tables(source: str = MODEL_VERSIONS[POST]["IHC"]) -> tuple:
    """Read changes.tsv and windows.tsv of the post-processed source of each cochlea from S3.

    Returns:
        Two mappings of cochlea name to the table: changes and windows.
    """
    s3 = create_s3_target()
    changes = {name: read_source_table(s3, name, source, "changes.tsv") for name in _cochleae()}
    windows = {name: read_source_table(s3, name, source, "windows.tsv") for name in _cochleae()}
    return changes, windows


def _wide(table: pd.DataFrame, values) -> pd.DataFrame:
    """Pivot the per-model rows to one row per cochlea, with the IHC source as suffix."""
    wide = table.pivot(index="cochlea", columns="model", values=values)
    wide.columns = [f"{value}_{MODEL_VERSIONS[model]['IHC']}" for value, model in wide.columns]
    return wide


def comparison_table(
    tables_by_model: dict, records: dict, spread: pd.DataFrame, size_classes: pd.DataFrame,
    corrections: pd.DataFrame,
) -> pd.DataFrame:
    """Join the values of all panels in one row per cochlea.

    The IHC counts and the synapses per IHC of every model generation get their source as suffix, e.g.
    'n_ihcs_IHC_v11b_pp1' and 'synapses_per_ihc_synapse_v12_ihc_v11b_pp1'. The spread and the size classes get
    the IHC source. The records add the row, the gap cells and the count of the base ('_base') and of the
    post-processed row ('_pp').
    """
    rows = []
    for name in _cochleae():
        cohort = _cohort_of(name)
        row = {"cohort": cohort, "cochlea": name, "alias": cochlea_label(name, COCHLEA_DICT[name])}
        for model, tables in tables_by_model.items():
            row[f"n_ihcs_{MODEL_VERSIONS[model]['IHC']}"] = len(tables["IHC"][name])
        for model, tables in tables_by_model.items():
            row[f"synapses_per_ihc_{MODEL_VERSIONS[model]['synapse']}"] = tables["IHC"][name]["syn_per_IHC"].mean()
        record = records[name]
        row.update({
            "gap_cells_base": record["gap_cells_base"], "count_base": record["count_base"],
            "gap_cells_pp": record["gap_cells"], "count_pp": record["count"],
        })
        rows.append(row)
    table = pd.DataFrame(rows)
    spread_values = ["synapses_sd", "zero_share", "local_tail_share"]
    class_values = ["merged_share", "fragment_share", "off_row_share"]
    for part in (_wide(spread, spread_values), _wide(size_classes, class_values)):
        table = table.merge(part.reset_index(), on="cochlea", how="left")
    return table.merge(corrections, on="cochlea", how="left")


def _legend(fig, open_label: str = None):
    """Add one legend below all axes with the symbol of each cohort, and an open symbol if open_label is given."""
    handles = [
        Line2D([], [], linestyle="none", marker=COHORT_MARKERS[cohort], color=COHORT_DICT[cohort]["color"],
               markersize=MARKER_SIZE, markeredgewidth=0)
        for cohort in COHORTS
    ]
    labels = [f"{COHORT_DICT[cohort]['label']} (n = {len(cohort_cochleae(cohort))})" for cohort in COHORTS]
    if open_label is not None:
        handles.append(Line2D([], [], linestyle="none", marker="o", markerfacecolor="none",
                              markeredgecolor=COLORS["dark_gray"], markersize=MARKER_SIZE,
                              markeredgewidth=AXIS_LINE_WIDTH))
        labels.append(open_label)
    return fig.legend(handles, labels, loc="outside lower center", ncol=len(handles))


@style()
def plot_counts_by_version(
    tables_by_model: dict, records: dict, save_path: str, plot: bool = False, remove_outliers: bool = False,
):
    """Plot the IHC count and the synapses per IHC of each model generation, see plot_mwfls.draw_counts_by_model.

    On the IHC axis, an open symbol at the base and at the post-processed row marks the count of the record: the
    row plus the gap cells.

    Args:
        tables_by_model: Mapping of each key of MODELS to the output of plot_mwfls.load_tables.
        records: Mapping of cochlea name to the output of read_count_record.
        save_path: Output path without an extension.
        plot: Show interactive plot.
        remove_outliers: Draw the cochleae of OUTLIER_DICT as an outlier cross and leave them out of the mean and
            the SD.
    """
    fig, (ax_ihc, ax_synapse) = new_panel(*PANEL_SIZES["counts"], ncols=2)
    points = draw_counts_by_model(ax_ihc, tables_by_model, "IHC", remove_outliers)
    counts = {BASE: "count_base", POST: "count"}
    for (cohort, model), cochlea_points in points.items():
        if model not in counts:
            continue
        for name, (x, _) in cochlea_points.items():
            ax_ihc.scatter(x, records[name][counts[model]], s=MARKER_SIZE ** 2, marker=COHORT_MARKERS[cohort],
                           facecolors="none", edgecolors=COHORT_DICT[cohort]["color"], linewidths=AXIS_LINE_WIDTH,
                           zorder=2, gid="row_and_gaps")
    draw_counts_by_model(ax_synapse, tables_by_model, "synapse", remove_outliers)
    ax_ihc.set_ylabel("Count per cochlea")
    ax_synapse.set_ylabel("Mean per cochlea")
    _legend(fig, open_label="Row + gap cells")
    save_panel(fig, save_path, plot)


def _plot_paired_metrics(table: pd.DataFrame, columns: dict, ylabels: dict, size, save_path: str, plot: bool):
    """Plot one axis per column of the table: one point per cochlea at BASE and at POST, see draw_values_by_model.

    Args:
        table: Rows per cochlea and model, with the columns 'cochlea' and 'model'.
        columns: Mapping of a column to the axis title. A column that ends in '_share' is shown in percent.
        ylabels: Mapping of a column to its y label. An axis without a label repeats the label of the axis before.
        size: The print size in mm.
        save_path: Output path without an extension.
        plot: Show interactive plot.
    """
    fig, axes = new_panel(*size, ncols=len(columns), squeeze=False)
    for ax, (column, title) in zip(axes[0], columns.items()):
        scale = 100.0 if column.endswith("_share") else 1.0
        values = {}
        for model in (BASE, POST):
            part = table[table["model"] == model]
            values[model] = dict(zip(part["cochlea"], scale * part[column]))
        draw_values_by_model(ax, values, "IHC")
        ax.set_title(title)
        if column in ylabels:
            ax.set_ylabel(ylabels[column])
    _legend(fig)
    save_panel(fig, save_path, plot)


@style()
def plot_size_classes(size_classes: pd.DataFrame, save_path: str, plot: bool = False):
    """Plot the share of the row IHCs with the size of a merge and of a fragment, at BASE and at POST.

    Args:
        size_classes: Output of size_class_table.
        save_path: Output path without an extension.
        plot: Show interactive plot.
    """
    columns = {f"{label}_share": title for label, title in SIZE_CLASSES.items()}
    _plot_paired_metrics(size_classes, columns, {"merged_share": "Row IHCs (%)"}, PANEL_SIZES["size_classes"],
                         save_path, plot)


@style()
def plot_synapse_spread(spread: pd.DataFrame, save_path: str, plot: bool = False):
    """Plot the spread of the synapses per IHC at BASE and at POST: the sample SD over the IHCs of a cochlea, the
    share of IHCs without a synapse and the share above LOCAL_FACTOR times the local median.

    Args:
        spread: Output of spread_table.
        save_path: Output path without an extension.
        plot: Show interactive plot.
    """
    columns = {
        "synapses_sd": "SD of synapses per IHC", "zero_share": "IHCs without synapse",
        "local_tail_share": f"IHCs > {LOCAL_FACTOR:g}x local median",
    }
    ylabels = {"synapses_sd": "SD per cochlea", "zero_share": "IHCs (%)"}
    _plot_paired_metrics(spread, columns, ylabels, PANEL_SIZES["spread"], save_path, plot)


@style()
def plot_corrections(corrections: pd.DataFrame, save_path: str, plot: bool = False):
    """Plot the actions of the correction on the base row labels and the share of the row in doubtful windows.

    The left axis stacks the share of each action of ACTIONS per cochlea. The right axis shows the share of the
    base row instances in the doubtful windows of the reference report, in the cohort color.

    Args:
        corrections: Output of correction_table, one row per cochlea in the order of the bars.
        save_path: Output path without an extension.
        plot: Show interactive plot.
    """
    fig, (ax_actions, ax_doubtful) = new_panel(*PANEL_SIZES["corrections"], ncols=2,
                                               gridspec_kw={"width_ratios": [1.6, 1]})
    positions = np.arange(len(corrections))
    aliases = [cochlea_label(name, COCHLEA_DICT[name]) for name in corrections["cochlea"]]
    bottom = np.zeros(len(corrections))
    for action, color in ACTIONS.items():
        share = 100.0 * corrections[f"{action}_share"].to_numpy()
        ax_actions.bar(positions, share, bottom=bottom, width=0.7, color=color, edgecolor="white", linewidth=0.5,
                       label=action)
        bottom += share
    ax_actions.set_ylim(0, 100)
    ax_actions.set_ylabel("Base row IHCs (%)")
    ax_actions.set_title("Action of the correction")
    ax_actions.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), handlelength=1.0)

    colors = [COHORT_DICT[_cohort_of(name)]["color"] for name in corrections["cochlea"]]
    doubtful = 100.0 * corrections["doubtful_share"].to_numpy()
    bars = ax_doubtful.bar(positions, doubtful, width=0.7, color=colors, linewidth=0)
    for bar, windows in zip(bars, corrections["doubtful_windows"]):
        if windows > 0:
            ax_doubtful.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(windows), ha="center",
                             va="bottom", color=COLORS["black"])
    ax_doubtful.set_ylim(0, max(20.0, 1.2 * doubtful.max()))
    ax_doubtful.set_ylabel("Base row IHCs (%)")
    ax_doubtful.set_title("In doubtful windows (number)")
    for ax in (ax_actions, ax_doubtful):
        ax.set_xticks(positions)
        ax.set_xticklabels(aliases, rotation=90)
        ax.set_xlim(-0.6, len(corrections) - 0.4)
    save_panel(fig, save_path, plot)


def print_summary(comparison: pd.DataFrame):
    """Print the mean and the sample SD over the cochleae of each cohort for the numeric values."""
    columns = [column for column in comparison.columns if column not in ("cohort", "cochlea", "alias")]
    for cohort in COHORTS:
        values = comparison[comparison["cohort"] == cohort]
        print(f"\n{COHORT_DICT[cohort]['label']} (n = {len(values)} cochleae)")
        for column in columns:
            print(f"  {column}: {values[column].mean():.3f} +/- {values[column].std(ddof=1):.3f}")


def main():
    parser = argparse.ArgumentParser(
        description="Compare the IHC rows and the synapses per IHC before and after the IHC post-processing pp1.")
    parser.add_argument("--figure_dir", "-f", type=str, default="./panels/ihc_postprocessing",
                        help="Output directory for the plots and the table.")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.figure_dir, exist_ok=True)

    def out(name):
        return os.path.join(args.figure_dir, name)

    tables_by_model = {model: load_tables(intensity=(), versions=MODEL_VERSIONS[model]) for model in MODELS}
    records = {name: read_count_record(name) for name in _cochleae()}
    spread = spread_table(tables_by_model)
    size_classes = size_class_table(tables_by_model)
    corrections = correction_table(*load_correction_tables())
    comparison = comparison_table(tables_by_model, records, spread, size_classes, corrections)
    comparison.to_csv(out("ihc_pp1_comparison.tsv"), sep="\t", index=False)
    print(comparison.drop(columns=["cohort", "cochlea"]).to_string(index=False, float_format="{:.3f}".format))
    print_summary(comparison)

    plot_counts_by_version(tables_by_model, records, out("ihc_pp1_counts_by_version"), plot=args.plot)
    plot_counts_by_version(tables_by_model, records, out("ihc_pp1_counts_by_version_outlier"), plot=args.plot,
                           remove_outliers=True)
    plot_size_classes(size_classes, out("ihc_pp1_size_classes"), plot=args.plot)
    plot_synapse_spread(spread, out("ihc_pp1_synapse_spread"), plot=args.plot)
    plot_synapse_coverage(tables_by_model, out("ihc_pp1_synapse_coverage"), reference=BASE, new=POST, plot=args.plot,
                          labels=COVERAGE_LABELS)
    plot_corrections(corrections, out("ihc_pp1_corrections"), plot=args.plot)


if __name__ == "__main__":
    main()
