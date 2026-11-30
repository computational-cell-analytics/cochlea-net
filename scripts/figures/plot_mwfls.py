import argparse
import os

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from flamingo_tools.analysis.central_path_utils import mean_by_offset
from flamingo_tools.postprocessing.synapse_per_ihc_utils import SYNAPSE_DICT
from flamingo_tools.s3_utils import create_s3_target

from util import (
    literature_reference_values, average_by_fraction, cochlea_label,
    VALUE_DICT, COCHLEA_DICT, COHORT_DICT, cohort_cochleae, OUTLIER_DICT,
)
from data import add_synapses_per_ihc, get_mapped_table, get_synapse_table
from panel_style import (
    AXIS_LINE_WIDTH, COLORS, DATA_LINE_WIDTH, FONT_SIZE, MARKER_SIZE, MEAN_LINE_WIDTH, OUTLIER,
    box_plot, dot_plot, group_shades, label_points, new_panel, nice_upper, pin_legend, profile_plot, reference_band,
    save_panel, style, text_key,
)
from tonotopic_mapping import add_frequency_axis, meyer_synapse_profile

COHORTS = ["mwfls", "idisco"]
# The SGN segmentation of each cohort. The IHC segmentation and the synapse detection of a
# cochlea come from SYNAPSE_DICT.
SGN_VERSION = {"idisco": "SGN_v2", "mwfls": "SGN_v3"}
STAINS = {"SGN": "PV", "IHC": "Vglut3", "synapse": "CTBP2"}
# The stain names of the axis titles.
STAIN_LABELS = {"SGN": "PV", "IHC": "VGlut3", "synapse": "CtBP2"}
# The SGN and IHC intensity is the median of the object minus the median of the regional background
# mask: the tissue outside the segmented cells within 75 um of the object.
#
# The synapse intensity checks: one plot_intensity_check per spot measure, with the output file
# synapse_intensity_check_<measure> and the end of its axis title. The measures come from the
# spot-intensity tables, see data.SPOT_MEASURES and flamingo_tools.synapse_detection.spot_intensity.
# The tables use its default radii:
# - signal: the mean of the 3 x 3 x 3 voxels around the spot voxel, without a background correction.
# - bg: the background of the spot, the median of a local shell from 2.5 to 4.5 um (x, y) and from
#   3 to 5 um (z). The shell leaves out the cores of the other spots.
# - noise: 1.4826 x the median absolute deviation in the shell, an estimate of the SD of one voxel.
# The checks:
# - net_signal = signal - bg: the local contrast. This is the synapse intensity, SYNAPSE_INTENSITY.
# - signal: the raw signal. Compare it with net_signal to find if a difference comes from the spot
#   or from the background.
# - snr = (signal - bg) / noise: the contrast in units of the voxel noise.
# - ratio = signal / bg: the relative contrast. 1 means no contrast.
# The shell background is local, and the background mask of the SGNs and IHCs is regional. Thus the
# synapse values are not comparable with the SGN and IHC values. See doc/analysis.md, "Synapse
# intensity check".
SYNAPSE_CHECKS = {
    "net_signal": "signal - bg (a.u.)",
    "signal": "raw signal (a.u.)",
    "snr": "SNR",
    "ratio": "signal / bg",
}
SYNAPSE_INTENSITY = "net_signal"
# The axis title of cochlea_value.
COUNT_LABELS = {"SGN": "SGN count", "IHC": "IHC count", "synapse": "Synapses per IHC"}

# The sample IDs of the MWfLS manuscript. A cochlea gets the ID of its animal and its side, e.g. Mc01L.
SAMPLE_IDS = {"M_AMD_000126": "Mc01", "M_AMD_000127": "Mc02", "M_AMD_000137": "Mc03"}
# The value columns of the manuscript table (Table 3) in its order: the key of measurements_table, and the
# header and the number of decimals of format_measurements_table.
TABLE_COLUMNS = {
    "SGN_count": ("SGN #", 0),
    "SGN_intensity": ("SGN intensity", 0),
    "IHC_count": ("IHC #", 0),
    "IHC_intensity": ("IHC intensity", 0),
    "synapses_per_IHC": ("Synapse #", 1),
    "synapse_intensity": ("Synapse intensity", 0),
}

COHORT_MARKERS = {
    "idisco": "o",
    "mwfls": "s",
}
# The hue turn of the per-cochlea shades, away from the other cohort: MWfLS toward violet,
# iDISCO toward yellow-green. See panel_style.group_shades.
SHADE_HUE_RANGE = {"mwfls": 0.06, "idisco": -0.06}

# The print size of each panel type in mm (width, height). Fig 2D-G fill one 180 mm row.
PANEL_SIZES = {
    "cohort": (40, 45),  # 2D, 2F
    "profile": (50, 45),  # 2E, 2G
    "cohort_counts": (115, 50),  # 3A
    "synapses": (65, 50),  # 3B
    "synapses_legend": (120, 50),  # 3B with the cochlea legend
    "intensity_check": (120, 50),
}


def load_tables(cohorts=COHORTS, intensity=("SGN", "IHC", "synapse")):
    """Load the SGNs, the IHCs and the synapses of every cochlea of the cohorts.

    The SGN and IHC tables are mapped again in memory, see data.get_mapped_table. The synapses are
    the ones that count for the mapped IHCs, see data.get_synapse_table. The IHC tables get the
    column 'syn_per_IHC'.

    Args:
        cohorts: Keys of COHORT_DICT.
        intensity: Structures that get the column 'intensity' from the measures of their stain.
            The synapse intensity is the spot measure SYNAPSE_INTENSITY, and the synapse table also
            gets the other columns of data.SPOT_MEASURES.

    Returns:
        Mapping of structure ("SGN" / "IHC" / "synapse") to a mapping of cochlea name to table.
    """
    s3 = create_s3_target()
    tables = {"SGN": {}, "IHC": {}, "synapse": {}}
    for cohort in cohorts:
        for cochlea in cohort_cochleae(cohort):
            versions = {"SGN": SGN_VERSION[cohort], "IHC": SYNAPSE_DICT[cochlea]["ihc_table_name"]}
            for structure, version in versions.items():
                print("Loading", cochlea, version)
                stain = STAINS[structure] if structure in intensity else None
                table = get_mapped_table(s3, cochlea, structure, version, stain)
                expected = VALUE_DICT[cochlea][structure][version]["count"]
                if len(table) != expected:
                    raise ValueError(
                        f"{cochlea} {version}: {len(table)} mapped instances, VALUE_DICT documents {expected}."
                    )
                tables[structure][cochlea] = table

            synapse_source = SYNAPSE_DICT[cochlea]["synapse_table_name"]
            print("Loading", cochlea, synapse_source)
            synapse_stain = STAINS["synapse"] if "synapse" in intensity else None
            synapses = get_synapse_table(
                s3, cochlea, synapse_source, tables["IHC"][cochlea]["label_id"], stain=synapse_stain,
            )
            if synapse_stain is not None:
                synapses = synapses.assign(intensity=synapses[SYNAPSE_INTENSITY])
            tables["synapse"][cochlea] = synapses
            tables["IHC"][cochlea] = add_synapses_per_ihc(tables["IHC"][cochlea], synapses)
    return tables


def print_cohort_averages(tables: dict):
    """Print the mean and the sample SD over the cochleae of each cohort.

    A cochlea contributes its SGN count, its IHC count and its mean number of synapses per IHC, as in
    plot_counts_by_cohort. The pooled mean weights every IHC equally.

    Args:
        tables: Output of load_tables.
    """
    for cohort in COHORTS:
        cochleae = cohort_cochleae(cohort)
        syn_per_ihc = {name: tables["IHC"][name]["syn_per_IHC"] for name in cochleae}
        rows = [
            ("SGN count", [len(tables["SGN"][name]) for name in cochleae], ".0f"),
            ("IHC count", [len(tables["IHC"][name]) for name in cochleae], ".0f"),
            ("Synapses per IHC", [values.mean() for values in syn_per_ihc.values()], ".2f"),
        ]
        outliers = [name for name in cochleae if name in OUTLIER_DICT["synapse"]]
        if outliers:
            rows.append((f"Synapses per IHC without {', '.join(outliers)}",
                         [values.mean() for name, values in syn_per_ihc.items() if name not in outliers], ".2f"))

        print(f"\n{COHORT_DICT[cohort]['label']}")
        for label, values, fmt in rows:
            print(f"  {label}: {np.mean(values):{fmt}} +/- {np.std(values, ddof=1):{fmt}} (n = {len(values)} cochleae)")
        pooled = pd.concat(syn_per_ihc.values())
        print(f"  Synapses per IHC, pooled over {len(pooled)} IHCs: {pooled.mean():.2f}")


def _cohort_positions(cohorts) -> list:
    """Return the x positions of the cohorts in the panels that compare them."""
    return list(range(1, len(cohorts) + 1))


def _set_cohort_xaxis(ax, cohorts, n_cochleae=None, show_labels: bool = True):
    """Put the cohorts at their positions, with the number of cochleae below the cohort label if given.

    Without show_labels, the x axis has no ticks, e.g. because a legend names the cohorts.
    """
    positions = _cohort_positions(cohorts)
    ax.set_xlim(positions[0] - 0.6, positions[-1] + 0.6)
    if not show_labels:
        ax.set_xticks([])
        return
    ax.set_xticks(positions)
    labels = [COHORT_DICT[cohort]["label"] for cohort in cohorts]
    if n_cochleae is not None:
        labels = [f"{label}\nn = {n}" for label, n in zip(labels, n_cochleae)]
    ax.set_xticklabels(labels)


def _cohort_marker(cohort: str) -> str:
    return COHORT_MARKERS.get(cohort, "o")


def _cohort_legend(fig, cohorts, n_cochleae=None):
    """Add one legend below all axes with the symbol and the color of each cohort.

    Args:
        fig: The figure, with constrained layout.
        cohorts: Keys of COHORT_DICT.
        n_cochleae: The number of cochleae per cohort. If given, the labels show it.

    Returns:
        The legend.
    """
    handles = [
        Line2D([], [], linestyle="none", marker=_cohort_marker(cohort), color=COHORT_DICT[cohort]["color"],
               markersize=MARKER_SIZE, markeredgewidth=0)
        for cohort in cohorts
    ]
    labels = [COHORT_DICT[cohort]["label"] for cohort in cohorts]
    if n_cochleae is not None:
        labels = [f"{label} (n = {n})" for label, n in zip(labels, n_cochleae)]
    return fig.legend(handles, labels, loc="outside lower center", ncol=len(cohorts))


def _draw_cohort_points(ax, values, position: float, cohort: str, outliers=()):
    """Draw one value per cochlea as a dot plot with the mean and the sample SD, see panel_style.dot_plot.

    Set the axis limits first.
    """
    dot_plot(ax, values, position, COHORT_DICT[cohort]["color"], _cohort_marker(cohort), outliers)


def _set_cohort_ylim(ax, value_sets):
    """Set the y range from 0 to the next tick above the largest value or mean + SD of the value sets."""
    upper = max(max(np.max(values), np.mean(values) + np.std(values, ddof=1)) for values in value_sets)
    ax.set_ylim(0, nice_upper(upper))


def cochlea_value(tables: dict, structure: str, cochlea: str):
    """Return the SGN or IHC count of a cochlea, or its mean number of synapses per IHC for "synapse".

    Args:
        tables: Output of load_tables.
        structure: "SGN", "IHC" or "synapse".
        cochlea: Name of the cochlea.
    """
    if structure == "synapse":
        return tables["IHC"][cochlea]["syn_per_IHC"].mean()
    return len(tables[structure][cochlea])


def cohort_values(tables: dict, structure: str, cohort: str, remove_outliers: bool = False):
    """Return one value per cochlea of a cohort for a panel of plot_counts_by_cohort.

    Args:
        tables: Output of load_tables.
        structure: "SGN" or "IHC" for the count, "synapse" for the mean number of synapses per IHC.
        cohort: Key of COHORT_DICT.
        remove_outliers: Return the values of the OUTLIER_DICT cochleae separately.

    Returns:
        The values of the cochleae and the values of the outliers.
    """
    values, outliers = [], []
    for cochlea in cohort_cochleae(cohort):
        value = cochlea_value(tables, structure, cochlea)
        is_outlier = remove_outliers and cochlea in OUTLIER_DICT.get(structure, [])
        (outliers if is_outlier else values).append(value)
    return values, outliers


def sample_id(cochlea: str) -> str:
    """Return the manuscript sample ID of a MWfLS cochlea, e.g. "Mc01L" for "M_AMD_000126_L"."""
    animal, side = cochlea.rsplit("_", 1)
    return SAMPLE_IDS[animal] + side


def _describe(values) -> dict:
    """Return the mean, the sample SD and the number of the values that are not NaN."""
    values = pd.Series(values, dtype=float).dropna()
    return {"mean": values.mean(), "sd": values.std(ddof=1), "n": len(values)}


def measurements_table(tables: dict) -> pd.DataFrame:
    """Summarize the counts and the stain intensities of the MWfLS cochleae for the manuscript table.

    A cochlea row gives the SGN and IHC counts, and the mean, the sample SD and the number of values of
    the SGN, IHC and synapse intensities (the 'intensity' column of load_tables) and of the synapses per
    IHC. Instances without an intensity are left out. The row "Summary" gives the mean and the sample SD
    of the cochlea means over the cochleae, the cochleae of OUTLIER_DICT included.

    Args:
        tables: Output of load_tables with the intensity of all three structures.

    Returns:
        One row per cochlea in the order of the sample IDs, and the row "Summary". The columns are
        'sample', 'cochlea' and '<key>_mean', '<key>_sd' and '<key>_n' for each key of TABLE_COLUMNS.
        The counts of a cochlea row have no SD and no n.
    """
    def flatten(cells):
        return {f"{key}_{stat}": value for key, cell in cells.items() for stat, value in cell.items()}

    rows = []
    for name in sorted(cohort_cochleae("mwfls"), key=sample_id):
        cells = {
            "SGN_count": {"mean": cochlea_value(tables, "SGN", name)},
            "SGN_intensity": _describe(tables["SGN"][name]["intensity"]),
            "IHC_count": {"mean": cochlea_value(tables, "IHC", name)},
            "IHC_intensity": _describe(tables["IHC"][name]["intensity"]),
            "synapses_per_IHC": _describe(tables["IHC"][name]["syn_per_IHC"]),
            "synapse_intensity": _describe(tables["synapse"][name]["intensity"]),
        }
        rows.append({"sample": sample_id(name), "cochlea": name, **flatten(cells)})

    columns = ["sample", "cochlea", *(f"{key}_{stat}" for key in TABLE_COLUMNS for stat in ("mean", "sd", "n"))]
    cochleae = pd.DataFrame(rows, columns=columns)
    summary = {key: _describe(cochleae[f"{key}_mean"]) for key in TABLE_COLUMNS}
    rows.append({"sample": "Summary", "cochlea": "", **flatten(summary)})
    return pd.DataFrame(rows, columns=columns).astype({f"{key}_n": "Int64" for key in TABLE_COLUMNS})


def _format_cell(mean, sd, decimals: int) -> str:
    if pd.isna(mean):
        return ""
    text = f"{mean:.{decimals}f}"
    return text if pd.isna(sd) else f"{text} ± {sd:.{decimals}f}"


def format_measurements_table(table: pd.DataFrame) -> pd.DataFrame:
    """Format the output of measurements_table in the layout of the manuscript table.

    A cell shows "mean +/- SD" (with the plus-minus sign) and the decimals of TABLE_COLUMNS. A cell
    without an SD shows only the mean. A cell without a mean is empty.
    """
    formatted = {"Sample": table["sample"]}
    for key, (header, decimals) in TABLE_COLUMNS.items():
        formatted[header] = [
            _format_cell(mean, sd, decimals) for mean, sd in zip(table[f"{key}_mean"], table[f"{key}_sd"])
        ]
    return pd.DataFrame(formatted)


def write_measurements(tables: dict, save_path: str) -> pd.DataFrame:
    """Write the manuscript table of the MWfLS cochleae, see measurements_table.

    Args:
        tables: Output of load_tables with the intensity of all three structures.
        save_path: Output path without an extension. The numeric table goes to '<save_path>.tsv' and
            the output of format_measurements_table to '<save_path>_formatted.tsv', both in UTF-8.

    Returns:
        The formatted table.
    """
    table = measurements_table(tables)
    formatted = format_measurements_table(table)
    table.to_csv(f"{save_path}.tsv", sep="\t", index=False, encoding="utf-8")
    formatted.to_csv(f"{save_path}_formatted.tsv", sep="\t", index=False, encoding="utf-8")
    return formatted


@style()
def plot_counts_by_cohort(
    tables: dict,
    save_path: str,
    plot: bool = False,
    remove_outliers: bool = False,
    cohort_labels: str = "legend",
    show_n: bool = True,
):
    """Compare the cohorts in the SGN count, the IHC count and the mean number of synapses per IHC.

    Each point is one cochlea, with the mean and the sample SD of the cohort. The SGN and IHC
    counts are the counts that load_tables checks against VALUE_DICT.

    Args:
        tables: Output of load_tables.
        save_path: Output path without an extension.
        plot: Show interactive plot.
        remove_outliers: Draw the cochleae of OUTLIER_DICT as an outlier cross and leave them out
            of the mean and the SD.
        cohort_labels: "legend" names the cohorts in one legend below the three axes. "axis" names
            them in the x tick labels of each axis.
        show_n: Show the number of cochleae of each cohort in the legend or below the tick label.
    """
    if cohort_labels not in ("legend", "axis"):
        raise ValueError(f"cohort_labels must be 'legend' or 'axis', got '{cohort_labels}'.")
    n_cochleae = [len(cohort_cochleae(cohort)) for cohort in COHORTS] if show_n else None
    fig, axes = new_panel(*PANEL_SIZES["cohort_counts"], ncols=3)
    panels = [
        ("SGN", "SGN", (4000, 12000), range(4000, 12001, 2000)),
        ("IHC", "IHC", (400, 800), range(400, 801, 100)),
        ("synapse", "Synapses per IHC", (-0.5, 20), range(0, 21, 5)),
    ]
    for ax, (structure, title, ylim, y_ticks) in zip(axes, panels):
        _set_cohort_xaxis(ax, COHORTS, n_cochleae, show_labels=cohort_labels == "axis")
        ax.set_yticks(list(y_ticks))
        ax.set_ylim(*ylim)
        ax.set_title(title)
        for position, cohort in zip(_cohort_positions(COHORTS), COHORTS):
            values, outliers = cohort_values(tables, structure, cohort, remove_outliers)
            _draw_cohort_points(ax, values, position, cohort, outliers)
        # The SGN label sits below the band at the right, where no SGN count is.
        reference_band(ax, *literature_reference_values(structure), label="literature" if structure == "SGN" else None)

    axes[0].set_ylabel("Count per cochlea")
    axes[2].set_ylabel("Mean per cochlea")
    if cohort_labels == "legend":
        _cohort_legend(fig, COHORTS, n_cochleae)
    save_panel(fig, save_path, plot)


def _grouped_legend(fig, groups):
    """Add a legend right of the axes with one column per group and a bold group heading.

    Args:
        fig: The figure.
        groups: Pairs of a heading and a list of (handle, label) pairs.
    """
    n_rows = 1 + max(len(entries) for _, entries in groups)
    handles, labels, headings = [], [], []
    for heading, entries in groups:
        headings.append(len(labels))
        column = [(Line2D([], [], linestyle="none"), heading)] + entries
        # Blank entries fill the column, so that the next group starts a new column.
        column += [(Line2D([], [], linestyle="none"), "")] * (n_rows - len(column))
        handles += [handle for handle, _ in column]
        labels += [label for _, label in column]
    legend = fig.legend(handles, labels, loc="outside right upper", ncol=len(groups), handletextpad=0.3)
    for index in headings:
        legend.get_texts()[index].set_fontweight("bold")


@style()
def plot_synapses_by_tonotopy(
    tables: dict,
    save_path: str,
    n_bins: int = 25,
    trendline: bool = False,
    plot: bool = False,
    show_legend: bool = False,
):
    """Plot the synapses per IHC along the cochlea for the cochleae of both cohorts.

    Each cochlea has a shade of its cohort color and the cohort symbol. The synapse outliers of
    OUTLIER_DICT are drawn as outlier crosses and stay out of the cohort mean. The counts of
    Meyer et al. 2009 are the black line.

    Args:
        tables: Output of load_tables.
        save_path: Output path without an extension.
        n_bins: Number of bins along the cochlea length.
        trendline: Draw the mean over the cochleae of each cohort as dashed line.
        plot: Show interactive plot.
        show_legend: Add a legend with one column per cohort right of the plot.
    """
    fig, ax = new_panel(*PANEL_SIZES["synapses_legend" if show_legend else "synapses"])
    point_size = (0.75 * MARKER_SIZE) ** 2
    legend_groups = []
    for cohort in COHORTS:
        color = COHORT_DICT[cohort]["color"]
        cochleae = cohort_cochleae(cohort)
        included = [name for name in cochleae if name not in OUTLIER_DICT["synapse"]]
        cochlea_colors = dict(zip(included, group_shades(color, len(included), hue_range=SHADE_HUE_RANGE[cohort])))
        profiles, entries = {}, []
        for name in cochleae:
            table = tables["IHC"][name]
            binned = average_by_fraction(table["length_fraction"].values, table["syn_per_IHC"].values, n_bins=n_bins)
            x = binned["fraction_midpoint"].values.astype(float)
            y = binned["mean_syn_per_IHC"].values
            if name in cochlea_colors:
                handle = ax.scatter(x, y, s=point_size, color=cochlea_colors[name], marker=_cohort_marker(cohort),
                                    linewidths=0, alpha=0.8, zorder=1)
                profiles[name] = pd.Series(y, index=x)
            else:
                handle = ax.scatter(x, y, s=point_size, color=OUTLIER["color"], marker=OUTLIER["marker"],
                                    linewidths=AXIS_LINE_WIDTH, zorder=1)
            entries.append((handle, cochlea_label(name, COCHLEA_DICT[name])))
        if trendline:
            mean = pd.DataFrame(profiles).mean(axis=1)
            line, = ax.plot(mean.index, mean.values, color=color, linestyle="--", linewidth=MEAN_LINE_WIDTH, zorder=2)
            entries.insert(0, (line, "Mean"))
        legend_groups.append((COHORT_DICT[cohort]["label"], entries))

    meyer = meyer_synapse_profile(n_bins)
    if meyer is not None:
        # Meyer et al. have no counts between 53 % and 66 % from the apex. The line connects the bins
        # with data across the empty bins.
        meyer = meyer.dropna(subset=["mean_syn_per_IHC"])
        line, = ax.plot(meyer["fraction_midpoint"].values.astype(float), meyer["mean_syn_per_IHC"].values,
                        color=COLORS["black"], marker="D", markersize=0.75 * MARKER_SIZE, linewidth=DATA_LINE_WIDTH,
                        zorder=3)
        legend_groups.append(("Literature", [(line, "Meyer et al. 2009")]))

    ax.set_xlim(0, 1)
    ax.set_xlabel("Length fraction")
    ax.set_ylabel("Synapses per IHC")
    add_frequency_axis(ax, FONT_SIZE, FONT_SIZE, label="Frequency (kHz)")
    if show_legend:
        _grouped_legend(fig, legend_groups)
    save_panel(fig, save_path, plot)


@style()
def plot_intensity_by_cohort(
    structure_tables: dict, title: str, save_path: str, per_cochlea: bool = True, plot: bool = False,
):
    """Compare the stain intensity of the cohorts.

    By default, each point is the mean intensity of one cochlea, with the mean and the sample SD of
    the cohort. Without per_cochlea, a box plot pools all instances of all cochleae of the cohort.
    Its fliers are hidden, because a box holds thousands of instances.

    Args:
        structure_tables: Tables of one structure, a value of load_tables.
        title: Title of the plot.
        save_path: Output path without an extension.
        per_cochlea: Use the mean intensity of each cochlea instead of every instance.
        plot: Show interactive plot.
    """
    fig, ax = new_panel(*PANEL_SIZES["cohort"])
    intensities = {
        cohort: [structure_tables[c]["intensity"].values for c in cohort_cochleae(cohort)] for cohort in COHORTS
    }
    _set_cohort_xaxis(ax, COHORTS, [len(cohort_cochleae(cohort)) for cohort in COHORTS] if per_cochlea else None)
    if per_cochlea:
        means = {cohort: [values.mean() for values in intensities[cohort]] for cohort in COHORTS}
        _set_cohort_ylim(ax, means.values())
        for position, cohort in zip(_cohort_positions(COHORTS), COHORTS):
            _draw_cohort_points(ax, means[cohort], position, cohort)
    else:
        for position, cohort in zip(_cohort_positions(COHORTS), COHORTS):
            box_plot(ax, np.concatenate(intensities[cohort]), position, COHORT_DICT[cohort]["color"])
        ax.relim()
        ax.autoscale_view()
        ax.set_ylim(0, nice_upper(ax.get_ylim()[1]))

    ax.set_ylabel("Mean intensity (a.u.)" if per_cochlea else "Intensity (a.u.)")
    ax.set_title(title)
    save_panel(fig, save_path, plot)


def intensity_check_summary(tables: dict, structure: str, column: str = "intensity", cohorts=COHORTS) -> pd.DataFrame:
    """Summarize the stain intensity and the count value of each cochlea for plot_intensity_check.

    Args:
        tables: Output of load_tables.
        structure: "SGN", "IHC" or "synapse".
        column: Column of the intensity of each instance. Instances without a value are left out of
            the mean and the median.
        cohorts: Keys of COHORT_DICT.

    Returns:
        One row per cochlea with the alias, the cohort, the count (see cochlea_value), the mean and
        median intensity and the share of the instances with an intensity.
    """
    rows = []
    for cohort in cohorts:
        for name in cohort_cochleae(cohort):
            values = tables[structure][name][column]
            rows.append({
                "cochlea": name, "alias": cochlea_label(name, COCHLEA_DICT[name]), "cohort": cohort,
                "count": cochlea_value(tables, structure, name), "mean_intensity": values.mean(),
                "median_intensity": values.median(), "measured_share": values.notna().mean(),
            })
    return pd.DataFrame(rows)


def _intensity_label(structure: str, column: str = "intensity") -> str:
    stain = STAIN_LABELS[structure]
    if structure != "synapse":
        return f"Mean {stain} intensity (a.u.)"
    measure = SYNAPSE_INTENSITY if column == "intensity" else column
    return f"Mean {stain} {SYNAPSE_CHECKS[measure]}"


@style()
def plot_intensity_check(
    tables: dict,
    structure: str,
    save_path: str,
    column: str = "intensity",
    cohorts=COHORTS,
    plot: bool = False,
) -> pd.DataFrame:
    """Plot the mean stain intensity of each cochlea, and the count of the structure against it.

    A cochlea with a weak stain can have a low count, because the segmentation or the detection misses
    dim instances. The left panel shows the mean intensity per cohort. The right panel shows the count
    against the mean intensity, with the literature band of the structure. Each point of the right
    panel is labeled with the cochlea alias. A cochlea without an intensity is left out of the panels,
    but not out of the returned summary. A cohort without such a cochlea shows n = 0.

    Args:
        tables: Output of load_tables.
        structure: "SGN", "IHC" or "synapse". The count of "synapse" is the mean number of synapses per IHC.
        save_path: Output path without an extension.
        column: Column of the intensity of each instance, see intensity_check_summary. For "synapse",
            it is "intensity" (the measure SYNAPSE_INTENSITY) or a key of SYNAPSE_CHECKS. The column
            selects the axis title.
        cohorts: Keys of COHORT_DICT. They must have the same animal, because the literature band
            depends on it.
        plot: Show interactive plot.

    Returns:
        The output of intensity_check_summary.
    """
    animals = {COHORT_DICT[cohort]["animal"] for cohort in cohorts}
    if len(animals) != 1:
        raise ValueError(f"The cohorts {cohorts} must have one animal, got {sorted(animals)}.")
    intensity_label = _intensity_label(structure, column)
    summary = intensity_check_summary(tables, structure, column, cohorts)
    plotted = summary.dropna(subset=["mean_intensity"])
    if len(plotted) == 0:
        raise ValueError(f"No cochlea of the cohorts {cohorts} has a value in the {structure} column '{column}'.")
    missing = summary.loc[summary["mean_intensity"].isna(), "cochlea"]
    if len(missing) > 0:
        print(f"{structure} {column}: no intensity for {', '.join(missing)}.")

    fig, (ax_cohort, ax_count) = new_panel(*PANEL_SIZES["intensity_check"], ncols=2,
                                           gridspec_kw={"width_ratios": [1, 2.4]})
    means = {cohort: plotted.loc[plotted["cohort"] == cohort, "mean_intensity"].values for cohort in cohorts}
    shown = [cohort for cohort in cohorts if len(means[cohort]) > 0]
    _set_cohort_xaxis(ax_cohort, cohorts, [len(means[cohort]) for cohort in cohorts])
    _set_cohort_ylim(ax_cohort, [means[cohort] for cohort in shown])
    for position, cohort in zip(_cohort_positions(cohorts), cohorts):
        if cohort in shown:
            _draw_cohort_points(ax_cohort, means[cohort], position, cohort)
    ax_cohort.set_ylabel(intensity_label)

    for cohort in shown:
        cohort_rows = plotted[plotted["cohort"] == cohort]
        ax_count.scatter(cohort_rows["mean_intensity"], cohort_rows["count"], color=COHORT_DICT[cohort]["color"],
                         marker=_cohort_marker(cohort), s=MARKER_SIZE ** 2, linewidths=0, zorder=3,
                         label=COHORT_DICT[cohort]["label"])
    ax_count.set_xlim(0, nice_upper(1.1 * plotted["mean_intensity"].max()))
    ax_count.set_xlabel(intensity_label)
    ax_count.set_ylabel(COUNT_LABELS[structure])
    band_label = reference_band(
        ax_count, *literature_reference_values(structure, animals.pop()), label="literature", label_side="auto",
    )
    legend = ax_count.legend(loc="best")
    pin_legend(legend)
    label_points(ax_count, plotted["mean_intensity"], plotted["count"], plotted["alias"], avoid=[legend, band_label])
    save_panel(fig, save_path, plot)
    return summary


def _draw_cohort_profiles(ax, profiles: dict):
    """Draw the per-cochlea profiles as points and the cohort mean +/- 1 sample SD over the cochleae as a line.

    Args:
        ax: The axis.
        profiles: Mapping of cochlea name to a series of the value per x position.
    """
    for cohort in COHORTS:
        samples = pd.DataFrame({name: profiles[name] for name in cohort_cochleae(cohort)})
        profile_plot(ax, samples, COHORT_DICT[cohort]["color"], _cohort_marker(cohort))
    text_key(ax, [(COHORT_DICT[cohort]["label"], COHORT_DICT[cohort]["color"]) for cohort in COHORTS])
    ax.set_ylabel("Intensity (a.u.)")


@style()
def plot_intensity_by_rc_offset(
    structure_tables: dict, save_path: str, offset_step: float = 10.0, max_offset: float = 100.0,
    min_count: int = 10, plot: bool = False,
):
    """Plot the mean stain intensity against the offset to the central path of Rosenthal's canal.

    Each point is the mean of one cochlea in one offset bin, drawn at the bin center. The last bin
    holds every offset of `max_offset` or more.

    Args:
        structure_tables: Tables of one structure, a value of load_tables.
        save_path: Output path without an extension.
        offset_step: Width of an offset bin in micrometers.
        max_offset: Lower edge of the last, open offset bin in micrometers.
        min_count: Minimal number of instances of a cochlea in a bin.
        plot: Show interactive plot.
    """
    profiles = {}
    for name, table in structure_tables.items():
        binned = mean_by_offset(table, ["intensity"], n_length_bins=1, offset_step=offset_step, max_offset=max_offset)
        binned = binned[binned["n"] >= min_count]
        profiles[name] = pd.Series(
            binned["intensity"].values, index=binned["offset_bin"].astype(float).values + offset_step / 2,
        )

    fig, ax = new_panel(*PANEL_SIZES["profile"])
    _draw_cohort_profiles(ax, profiles)
    ax.set_xlim(0, max_offset + offset_step)
    ax.set_xlabel("Offset to RC center (µm)")
    save_panel(fig, save_path, plot)


@style()
def plot_intensity_by_tonotopy(structure_tables: dict, save_path: str, n_bins: int = 20, plot: bool = False):
    """Plot the mean stain intensity against the length fraction, with the frequency as top axis.

    Args:
        structure_tables: Tables of one structure, a value of load_tables.
        save_path: Output path without an extension.
        n_bins: Number of fractional bins along the cochlea length.
        plot: Show interactive plot.
    """
    profiles = {}
    for name, table in structure_tables.items():
        binned = average_by_fraction(table["length_fraction"].values, table["intensity"].values, n_bins=n_bins)
        profiles[name] = pd.Series(
            binned["mean_syn_per_IHC"].values, index=binned["fraction_midpoint"].values.astype(float),
        )

    fig, ax = new_panel(*PANEL_SIZES["profile"])
    _draw_cohort_profiles(ax, profiles)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Length fraction")
    add_frequency_axis(ax, FONT_SIZE, FONT_SIZE, label="Frequency (kHz)")
    save_panel(fig, save_path, plot)


def main():
    parser = argparse.ArgumentParser(description="Generate MWfLS vs iDISCO comparison plots.")
    parser.add_argument("--figure_dir", "-f", type=str, default="./panels/mwfls",
                        help="Output directory for plots.")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--intensity", nargs="*", choices=["SGN", "IHC", "synapse"], default=["SGN", "IHC", "synapse"],
                        help="Structures whose intensity panels to plot. Leave out a structure whose object "
                             "measures or spot-intensity tables are not on S3.")
    args = parser.parse_args()

    os.makedirs(args.figure_dir, exist_ok=True)

    def out(name):
        # save_panel writes a PDF and a PNG preview.
        return os.path.join(args.figure_dir, name)

    tables = load_tables(intensity=args.intensity)
    print_cohort_averages(tables)
    if set(args.intensity) == {"SGN", "IHC", "synapse"}:
        formatted = write_measurements(tables, out("table_03_measurements"))
        print("\nTable 3, MWfLS cochleae (mean +/- SD)")
        print(formatted.to_string(index=False))
    # The SGN and IHC intensity panels leave out the instances without a measure. The count and
    # synapse panels keep them.
    measured = {
        structure: {name: table.dropna(subset=["intensity"]) for name, table in tables[structure].items()}
        for structure in args.intensity if structure != "synapse"
    }

    if "SGN" in args.intensity:
        plot_intensity_by_cohort(measured["SGN"], "PV@SGNs", out("fig_02d_sgn_intensity_by_cohort"), plot=args.plot)
        plot_intensity_by_cohort(
            measured["SGN"], "PV@SGNs", out("fig_02d_sgn_intensity_by_cohort_all_instances"), per_cochlea=False,
            plot=args.plot,
        )
        plot_intensity_by_rc_offset(measured["SGN"], out("fig_02e_sgn_intensity_by_rc_offset"), plot=args.plot)
    if "IHC" in args.intensity:
        plot_intensity_by_cohort(
            measured["IHC"], "VGlut3@IHCs", out("fig_02f_ihc_intensity_by_cohort"), plot=args.plot,
        )
        plot_intensity_by_cohort(
            measured["IHC"], "VGlut3@IHCs", out("fig_02f_ihc_intensity_by_cohort_all_instances"), per_cochlea=False,
            plot=args.plot,
        )
        plot_intensity_by_tonotopy(measured["IHC"], out("fig_02g_ihc_intensity_by_tonotopy"), plot=args.plot)

    for structure in args.intensity:
        if structure != "synapse":
            summary = plot_intensity_check(
                tables, structure, out(f"{structure.lower()}_intensity_check"), plot=args.plot,
            )
            print(f"\n{COUNT_LABELS[structure]} and {STAIN_LABELS[structure]} intensity per cochlea")
            print(summary.to_string(index=False, float_format="{:.2f}".format))
            continue
        means = {}
        for measure in SYNAPSE_CHECKS:
            summary = plot_intensity_check(
                tables, structure, out(f"synapse_intensity_check_{measure}"), column=measure, plot=args.plot,
            )
            means[measure] = summary["mean_intensity"]
        print(f"\n{COUNT_LABELS[structure]} and mean {STAIN_LABELS[structure]} spot measures per cochlea")
        print(summary[["alias", "count"]].assign(**means).to_string(index=False, float_format="{:.2f}".format))

    plot_counts_by_cohort(tables, out("fig_03a_counts_by_cohort"), plot=args.plot)
    plot_counts_by_cohort(tables, out("fig_03a_counts_by_cohort_outlier"), plot=args.plot, remove_outliers=True)
    plot_synapses_by_tonotopy(tables, out("fig_03b_synapses_by_tonotopy"), plot=args.plot)
    plot_synapses_by_tonotopy(tables, out("fig_03b_synapses_by_tonotopy_trendline"), plot=args.plot, trendline=True)
    plot_synapses_by_tonotopy(
        tables, out("fig_03b_synapses_by_tonotopy_trendline_legend"), plot=args.plot, trendline=True,
        show_legend=True,
    )


if __name__ == "__main__":
    main()
