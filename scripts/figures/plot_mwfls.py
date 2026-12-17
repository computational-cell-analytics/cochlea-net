import argparse
import os

import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.textpath import TextPath

from flamingo_tools.analysis.central_path_utils import mean_by_offset
from flamingo_tools.postprocessing.synapse_per_ihc_utils import SYNAPSE_DICT
from flamingo_tools.s3_utils import create_s3_target
from flamingo_tools.validation import compute_scores_from_counts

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
from segmentation_accuracy import COLOR_F, COLOR_P, COLOR_R, METRICS, read_accuracy_entry
from tonotopic_mapping import add_frequency_axis, meyer_synapse_profile

COHORTS = ["mwfls", "idisco"]
# The default SGN segmentation of each cohort. The IHC segmentation and the synapse detection of a
# cochlea come from SYNAPSE_DICT. --manuscript uses SGN_v3 for both cohorts, see MANUSCRIPT_MODELS.
SGN_VERSION = {"idisco": "SGN_v2", "mwfls": "SGN_v3"}
# The synapse model of the main panels (--synapse_model): the synapse source and the IHC segmentation
# that its synapses are matched to. "v3" gives the sources of SYNAPSE_DICT for the cochleae of COHORTS.
# "v12_pp1" is "v12" on the post-processed IHC_v11b (doc/ihc_postprocessing.md, scripts/ihc_postprocessing).
SYNAPSE_MODELS = {
    "v3": {"IHC": "IHC_v11", "synapse": "synapse_v3_ihc_v11"},
    "v12": {"IHC": "IHC_v11b", "synapse": "synapse_v12_ihc_v11b"},
    "v12_pp1": {"IHC": "IHC_v11b_pp1", "synapse": "synapse_v12_ihc_v11b_pp1"},
}
# The model generations of the supplementary comparison: the source of each structure. The
# synapse source names the IHC segmentation that its synapses are matched to. IHC_v11b has the
# weights of IHC_v11. It differs in the mask rule, the halo and the row refinement. "mwfls_v12"
# differs from "mwfls" only in the synapse model, v12-ens. "mwfls_v12_pp1" is "mwfls_v12" with the
# post-processed IHC row: the same v12 detections, matched again to IHC_v11b_pp1.
MODEL_VERSIONS = {
    "cochleanet": {"SGN": "SGN_v2", "IHC": "IHC_v11", "synapse": "synapse_v3_ihc_v11"},
    "mwfls": {"SGN": "SGN_v3", "IHC": "IHC_v11b", "synapse": "synapse_v11_ihc_v11b"},
    "mwfls_v12": {"SGN": "SGN_v3", "IHC": "IHC_v11b", "synapse": "synapse_v12_ihc_v11b"},
    "mwfls_v12_pp1": {"SGN": "SGN_v3", "IHC": "IHC_v11b_pp1", "synapse": "synapse_v12_ihc_v11b_pp1"},
}
MODEL_LABELS = {
    "cochleanet": "CochleaNet models", "mwfls": "MWfLS models", "mwfls_v12": "MWfLS models, synapses v12",
    "mwfls_v12_pp1": "MWfLS models, synapses v12, IHC post-processing pp1",
}
# The model generations of the supplement for each synapse model of the main panels. The supplement of
# "v12_pp1" shows the post-processed IHC row and its synapses next to their base, "mwfls_v12".
SUPPLEMENT_MODELS = {
    "v3": ["cochleanet", "mwfls"], "v12": ["cochleanet", "mwfls", "mwfls_v12"],
    "v12_pp1": ["cochleanet", "mwfls", "mwfls_v12", "mwfls_v12_pp1"],
}
# The tick label of each source: the version of its model. "+pp1" is the post-processing pp1 of the IHC row of
# the position before it: IHC_v11b_pp1, and the v12 synapses matched again to it. A longer label does not fit
# between the ticks.
VERSION_LABELS = {
    "SGN_v2": "v2", "SGN_v3": "v3", "IHC_v11": "v11", "IHC_v11b": "v11b", "IHC_v11b_pp1": "+pp1",
    "synapse_v3_ihc_v11": "v3", "synapse_v11_ihc_v11b": "v11", "synapse_v12_ihc_v11b": "v12",
    "synapse_v12_ihc_v11b_pp1": "+pp1",
}
# The test-set accuracy of each structure: the accuracy file and the key of each model generation.
# A generation without a key for a structure shares the model of an earlier generation in every list
# of SUPPLEMENT_MODELS. "mwfls_v12_pp1" has every key, because it follows "cochleanet" in MANUSCRIPT_MODELS.
# Each model is at its production setting. The synapse keys differ in the threshold and in
# min_distance, the minimal distance in voxels between two detected peaks: v3 (0.5, 2), v11 (0.5, 1)
# and v12-ens (0.15, 1). They are scored on the 4 test crops that were not v11 validation crops.
# The IHC key "v11b_pp1" scores the post-processed rows on the 12 IHC test planes. The synapses of
# "mwfls_v12_pp1" are the v12 detections, and the synapse test crops do not test the IHC post-processing.
# Thus they have the key of "mwfls_v12", and model_accuracy shows a repeated key only once.
ACCURACY_ENTRIES = {
    "SGN": ("SGN_3D.json", {"cochleanet": "v2", "mwfls": "v3", "mwfls_v12_pp1": "v3"}),
    "IHC": ("IHC_3D.json", {"cochleanet": "v11", "mwfls": "v11b", "mwfls_v12_pp1": "v11b_pp1"}),
    "synapse": (
        "synapses.json", {
            "cochleanet": "v3-ihc11-md2", "mwfls": "v11-2-latest-md1", "mwfls_v12": "v12-ens-t015-md1",
            "mwfls_v12_pp1": "v12-ens-t015-md1",
        },
    ),
}
# The model generations of the manuscript panels (--manuscript): the published CochleaNet models and the
# current models. The main panels use the current models for both cohorts. The supplement labels the
# generations with the names of the manuscript text, "published" and "adapted". The version names do not
# fit between the ticks, and "MWfLS" is also a cohort label.
MANUSCRIPT_MODELS = ("cochleanet", "mwfls_v12_pp1")
MANUSCRIPT_LABELS = {"cochleanet": "published", "mwfls_v12_pp1": "adapted"}
# The rotation in degrees of the MANUSCRIPT_LABELS tick labels of the count panel (Supp Fig 1B). Its ticks are
# about 9.5 mm apart, too close for the horizontal labels. The accuracy panel has the space.
MANUSCRIPT_COUNT_TICK_ROTATION = 45
# The outputs of --manuscript. These are the panels of the manuscript draft and Table 3. The variants of the
# internal comparison are left out.
MANUSCRIPT_OUTPUTS = (
    "fig_02d_sgn_intensity_by_cohort", "fig_02e_sgn_intensity_by_rc_offset",
    "fig_02f_ihc_intensity_by_cohort", "fig_02g_ihc_intensity_by_tonotopy",
    "fig_03a_counts_by_cohort_outlier", "fig_03b_synapses_by_tonotopy_trendline",
    "supp_01a_counts_by_model_outlier", "supp_01b_model_accuracy", "table_03_measurements",
)
ACCURACY_DIR = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reproducibility", "model_accuracy")
)
ACCURACY_METRICS = dict(zip(METRICS, ("Precision", "Recall", "F1-score")))
# The metric colors of the CochleaNet accuracy figures.
METRIC_COLORS = dict(zip(METRICS, (COLOR_P, COLOR_R, COLOR_F)))
STAINS = {"SGN": "PV", "IHC": "Vglut3", "synapse": "CTBP2"}
# The stain names of the axis titles.
STAIN_LABELS = {"SGN": "PV", "IHC": "VGLUT3", "synapse": "CtBP2"}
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
# The axes of the count panels in their order: the title, and the y range and ticks of each structure.
COUNT_PANELS = {
    "SGN": ("SGN", (4000, 12000), range(4000, 12001, 2000)),
    "IHC": ("IHC", (400, 800), range(400, 801, 100)),
    "synapse": ("Synapses per IHC", (-0.5, 20), range(0, 21, 5)),
}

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
    "model_counts": (170, 55),  # Supp 1A
    "model_counts_single": (75, 55),  # one structure of Supp 1A
    "model_accuracy": (115, 50),  # Supp 1B
}


def load_tables(cohorts=COHORTS, intensity=("SGN", "IHC", "synapse"), versions=None, sgn: bool = True, cache=None):
    """Load the SGNs, the IHCs and the synapses of every cochlea of the cohorts.

    The SGN and IHC tables are mapped again in memory, see data.get_mapped_table. The synapses are
    the ones that count for the mapped IHCs, see data.get_synapse_table. The IHC tables get the
    column 'syn_per_IHC'.

    Args:
        cohorts: Keys of COHORT_DICT.
        intensity: Structures that get the column 'intensity' from the measures of their stain.
            The synapse intensity is the spot measure SYNAPSE_INTENSITY, and the synapse table also
            gets the other columns of data.SPOT_MEASURES.
        versions: Sources that replace the default source of a structure ("SGN", "IHC", "synapse") for
            every cochlea, e.g. a value of MODEL_VERSIONS or SYNAPSE_MODELS. The default SGN source
            comes from SGN_VERSION, and the default IHC and synapse sources come from SYNAPSE_DICT.
        sgn: Load the SGN tables. Without them, the mapping of "SGN" is empty.
        cache: Optional mapping of (cochlea, source, stain) to a mapped SGN or IHC table. A table in it is
            not loaded again, and a loaded table is added. Share it between calls with common sources.
            The tables are shared, so do not change them in place.

    Returns:
        Mapping of structure ("SGN" / "IHC" / "synapse") to a mapping of cochlea name to table.
    """
    s3 = create_s3_target()
    cache = {} if cache is None else cache
    tables = {"SGN": {}, "IHC": {}, "synapse": {}}
    for cohort in cohorts:
        for cochlea in cohort_cochleae(cohort):
            sources = {
                "SGN": SGN_VERSION[cohort], "IHC": SYNAPSE_DICT[cochlea]["ihc_table_name"],
                "synapse": SYNAPSE_DICT[cochlea]["synapse_table_name"], **(versions or {}),
            }
            for structure in ("SGN", "IHC") if sgn else ("IHC",):
                version = sources[structure]
                stain = STAINS[structure] if structure in intensity else None
                key = (cochlea, version, stain)
                if key not in cache:
                    print("Loading", cochlea, version)
                    table = get_mapped_table(s3, cochlea, structure, version, stain)
                    expected = VALUE_DICT[cochlea][structure][version]["count"]
                    if len(table) != expected:
                        raise ValueError(
                            f"{cochlea} {version}: {len(table)} mapped instances, VALUE_DICT documents {expected}."
                        )
                    cache[key] = table
                tables[structure][cochlea] = cache[key]

            synapse_source = sources["synapse"]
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


def load_tables_by_model(models, sgn: bool = True, intensity=None) -> dict:
    """Load the tables of each model generation with its sources, see load_tables.

    A segmentation table that an earlier generation shares is loaded and mapped only once.

    Args:
        models: Keys of MODEL_VERSIONS.
        sgn: Load the SGN tables.
        intensity: Optional mapping of a model generation to the structures that get the column 'intensity'.
            By default, no table gets it.

    Returns:
        Mapping of each model generation to the output of load_tables.
    """
    cache, intensity = {}, intensity or {}
    return {
        model: load_tables(intensity=intensity.get(model, ()), versions=MODEL_VERSIONS[model], sgn=sgn, cache=cache)
        for model in models
    }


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


def cohort_legend(fig, cohorts, n_cochleae=None, extra=()):
    """Add one legend below all axes with the symbol and the color of each cohort.

    Args:
        fig: The figure, with constrained layout.
        cohorts: Keys of COHORT_DICT.
        n_cochleae: The number of cochleae per cohort. If given, the labels show it.
        extra: Pairs of a legend handle and its label, after the cohorts.

    Returns:
        The legend.
    """
    labels = [COHORT_DICT[cohort]["label"] for cohort in cohorts]
    if n_cochleae is not None:
        labels = [f"{label} (n = {n})" for label, n in zip(labels, n_cochleae)]
    return _symbol_legend(fig, [
        (_cohort_marker(cohort), COHORT_DICT[cohort]["color"], label) for cohort, label in zip(cohorts, labels)
    ], extra)


def _symbol_legend(fig, entries, extra=()):
    """Add one legend below all axes with one symbol per entry, in one row.

    Args:
        fig: The figure, with constrained layout.
        entries: Triples of the marker, the color and the label.
        extra: Pairs of a legend handle and its label, after the entries.

    Returns:
        The legend.
    """
    handles = [
        Line2D([], [], linestyle="none", marker=marker, color=color, markersize=MARKER_SIZE, markeredgewidth=0)
        for marker, color, _ in entries
    ]
    handles += [handle for handle, _ in extra]
    labels = [label for _, _, label in entries] + [label for _, label in extra]
    return fig.legend(handles, labels, loc="outside lower center", ncol=len(handles))


def _draw_cohort_points(ax, values, position: float, cohort: str, outliers=()):
    """Draw one value per cochlea as a dot plot with the mean and the sample SD, see panel_style.dot_plot.

    Set the axis limits first.

    Returns:
        The output of panel_style.dot_plot.
    """
    return dot_plot(ax, values, position, COHORT_DICT[cohort]["color"], _cohort_marker(cohort), outliers)


def _upper_value(values, outliers=()) -> float:
    """Return the largest of the values and the outliers, or the mean + sample SD of the values if it is larger."""
    upper = np.max([*values, *outliers])
    if len(values) > 1:
        upper = max(upper, np.mean(values) + np.std(values, ddof=1))
    return upper


def _set_cohort_ylim(ax, value_sets, min_upper: float = 0.0):
    """Set the y range from 0 to the next tick above the largest value or mean + SD of the value sets.

    The range reaches at least min_upper, e.g. the upper end of a reference band.
    """
    upper = max(_upper_value(values) for values in value_sets)
    ax.set_ylim(0, nice_upper(max(upper, min_upper)))


def _set_count_ylim(ax, ylim, y_ticks, groups):
    """Set the fixed y range and ticks of a count axis, see COUNT_PANELS.

    The range ends on its last tick. If a value or a mean + SD of the groups is above the range, the range
    grows by whole tick steps until it holds them. Thus the range stays the same for the data that it was
    made for.

    Args:
        ax: The axis.
        ylim: The lower and upper end of the range.
        y_ticks: The ticks, at equal steps up to the upper end.
        groups: Pairs of the values and the outlier values of each dot plot on the axis.
    """
    highest = max([ylim[1], *(_upper_value(values, outliers) for values, outliers in groups)])
    ticks = list(y_ticks)
    step = ticks[1] - ticks[0]
    while ticks[-1] < highest:
        ticks.append(ticks[-1] + step)
    ax.set_yticks(ticks)
    ax.set_ylim(ylim[0], max(ylim[1], ticks[-1]))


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
    values, outliers = _cohort_values_by_name(tables, structure, cohort, remove_outliers)
    return list(values.values()), list(outliers.values())


def _cohort_values_by_name(tables: dict, structure: str, cohort: str, remove_outliers: bool) -> tuple:
    """Return the values of cohort_values as two mappings of cochlea name to value, both in cohort order."""
    cochleae = cohort_cochleae(cohort)
    outliers = [name for name in cochleae if remove_outliers and name in OUTLIER_DICT.get(structure, [])]
    values = {name: cochlea_value(tables, structure, name) for name in cochleae if name not in outliers}
    return values, {name: cochlea_value(tables, structure, name) for name in outliers}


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
    IHC. Instances without an intensity are left out. A structure without the 'intensity' column has
    no intensity values. The row "Summary" gives the mean and the sample SD of the cochlea means over
    the cochleae, the cochleae of OUTLIER_DICT included.

    Args:
        tables: Output of load_tables.

    Returns:
        One row per cochlea in the order of the sample IDs, and the row "Summary". The columns are
        'sample', 'cochlea' and '<key>_mean', '<key>_sd' and '<key>_n' for each key of TABLE_COLUMNS.
        The counts of a cochlea row have no SD and no n.
    """
    def flatten(cells):
        return {f"{key}_{stat}": value for key, cell in cells.items() for stat, value in cell.items()}

    def intensity(table):
        return _describe(table["intensity"] if "intensity" in table else [])

    rows = []
    for name in sorted(cohort_cochleae("mwfls"), key=sample_id):
        cells = {
            "SGN_count": {"mean": cochlea_value(tables, "SGN", name)},
            "SGN_intensity": intensity(tables["SGN"][name]),
            "IHC_count": {"mean": cochlea_value(tables, "IHC", name)},
            "IHC_intensity": intensity(tables["IHC"][name]),
            "synapses_per_IHC": _describe(tables["IHC"][name]["syn_per_IHC"]),
            "synapse_intensity": intensity(tables["synapse"][name]),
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
    # The number style of the manuscript: a thousands separator and no spaces around the plus-minus sign.
    text = f"{mean:,.{decimals}f}"
    return text if pd.isna(sd) else f"{text}±{sd:,.{decimals}f}"


def format_measurements_table(table: pd.DataFrame) -> pd.DataFrame:
    """Format the output of measurements_table in the layout of the manuscript table.

    A cell shows "mean+/-SD" (with the plus-minus sign, e.g. "10,140±1,705") and the decimals of
    TABLE_COLUMNS. A cell without an SD shows only the mean. A cell without a mean is empty.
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
        tables: Output of load_tables.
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
    fig, axes = new_panel(*PANEL_SIZES["cohort_counts"], ncols=len(COUNT_PANELS))
    for ax, (structure, (title, ylim, y_ticks)) in zip(axes, COUNT_PANELS.items()):
        _set_cohort_xaxis(ax, COHORTS, n_cochleae, show_labels=cohort_labels == "axis")
        groups = [cohort_values(tables, structure, cohort, remove_outliers) for cohort in COHORTS]
        _set_count_ylim(ax, ylim, y_ticks, groups)
        ax.set_title(title)
        for position, cohort, (values, outliers) in zip(_cohort_positions(COHORTS), COHORTS, groups):
            _draw_cohort_points(ax, values, position, cohort, outliers)
        # The SGN label sits below the band at the right, where no SGN count is.
        reference_band(ax, *literature_reference_values(structure), label="literature" if structure == "SGN" else None)

    _set_count_ylabels(axes, COUNT_PANELS)
    if cohort_labels == "legend":
        cohort_legend(fig, COHORTS, n_cochleae)
    save_panel(fig, save_path, plot)


def _axis_models(models, structure: str) -> list:
    """Return the model generations that get a position on the axis of a structure.

    A generation whose source of the structure is the source of an earlier generation is left out,
    e.g. the SGN and IHC sources of "mwfls_v12" are those of "mwfls".
    """
    sources = {}
    for model in models:
        sources.setdefault(MODEL_VERSIONS[model][structure], model)
    return list(sources.values())


def _model_positions(models) -> dict:
    """Return the x position of each (cohort, model) pair. The models of a cohort are adjacent, and a gap
    separates the cohorts."""
    gap = 0.6
    return {
        (cohort, model): 1 + i * (len(models) + gap) + j
        for i, cohort in enumerate(COHORTS) for j, model in enumerate(models)
    }


def _model_xlim(positions) -> tuple:
    """Return the x range of a model axis: the first and the last position with a margin."""
    return min(positions) - 0.6, max(positions) + 0.6


def _model_xspan(models) -> float:
    """Return the length of the x range of _set_model_xaxis for the positions of the models."""
    lower, upper = _model_xlim(_model_positions(models).values())
    return upper - lower


def _model_label(model: str, structure: str, labels=None) -> str:
    """Return the tick label of a model generation: its value in labels, or the version of its source."""
    return labels[model] if labels is not None else VERSION_LABELS[MODEL_VERSIONS[model][structure]]


def _set_model_xaxis(ax, positions: dict, structure: str, labels=None, rotation: float = 0):
    """Label each position with the model version or its value in labels, and each cohort below its positions.

    A rotation in degrees turns the model labels counterclockwise, with their end at the tick. The cohort labels
    then move down by the extra height of the rotated labels.
    """
    ax.set_xlim(*_model_xlim(positions.values()))
    ax.set_xticks(list(positions.values()))
    tick_labels = [_model_label(model, structure, labels) for _, model in positions]
    ax.set_xticklabels(tick_labels)
    pad = FONT_SIZE + 5
    if rotation:
        for text in ax.get_xticklabels():
            text.set_rotation(rotation)
            text.set_horizontalalignment("right")
            text.set_rotation_mode("anchor")
        # The width in points of the longest label in the current font. After the rotation, the label is
        # width * sin + FONT_SIZE * cos high instead of FONT_SIZE.
        width = max(TextPath((0, 0), text, prop=FontProperties(size=FONT_SIZE)).get_extents().width
                    for text in tick_labels)
        angle = np.deg2rad(rotation)
        pad += width * np.sin(angle) + FONT_SIZE * np.cos(angle) - FONT_SIZE
    centers = {
        cohort: np.mean([x for (name, _), x in positions.items() if name == cohort]) for cohort in COHORTS
    }
    groups = ax.secondary_xaxis("bottom")
    groups.set_xticks(list(centers.values()))
    groups.set_xticklabels([COHORT_DICT[cohort]["label"] for cohort in centers])
    groups.tick_params(length=0, pad=pad)
    groups.spines["bottom"].set_visible(False)


def _set_count_ylabels(axes, structures):
    """Label the y axis of the first count panel and of each panel whose value differs from the panel before."""
    labels = {"SGN": "Count per cochlea", "IHC": "Count per cochlea", "synapse": "Mean per cochlea"}
    previous = None
    for ax, structure in zip(axes, structures):
        if labels[structure] != previous:
            ax.set_ylabel(labels[structure])
        previous = labels[structure]


@style()
def plot_counts_by_model(
    tables_by_model: dict,
    save_path: str,
    plot: bool = False,
    remove_outliers: bool = False,
    structures=tuple(COUNT_PANELS),
    labels=None,
    tick_rotation: float = 0,
):
    """Compare the model generations in the SGN count, the IHC count and the mean number of synapses per IHC.

    Each cohort has one x position per model of the structure, labeled with the model version or with its value
    in labels. A generation that shares the model of an earlier generation gets no position, see _axis_models.
    Each point is one cochlea, with the mean and the sample SD of the cohort as in plot_counts_by_cohort. A gray
    line joins the values of one cochlea.

    Args:
        tables_by_model: Mapping of a key of MODEL_VERSIONS to the output of load_tables with its versions.
            The order of the mapping is the order on the x axis.
        save_path: Output path without an extension.
        plot: Show interactive plot.
        remove_outliers: Draw the cochleae of OUTLIER_DICT as an outlier cross and leave them out of the
            mean and the SD.
        structures: Keys of COUNT_PANELS, one axis each.
        labels: Optional mapping of a model generation to its tick label, e.g. MANUSCRIPT_LABELS. By default,
            the tick label is the version of the source.
        tick_rotation: Rotation of the model tick labels in degrees, e.g. MANUSCRIPT_COUNT_TICK_ROTATION.
    """
    size = PANEL_SIZES["model_counts" if len(structures) > 1 else "model_counts_single"]
    # The width of an axis follows its x range, so that the version labels of every axis have the same space.
    widths = [_model_xspan(_axis_models(tables_by_model, structure)) for structure in structures]
    fig, axes = new_panel(*size, ncols=len(structures), squeeze=False, gridspec_kw={"width_ratios": widths})
    axes = axes[0]
    for ax, structure in zip(axes, structures):
        draw_counts_by_model(ax, tables_by_model, structure, remove_outliers, labels, tick_rotation)

    _set_count_ylabels(axes, structures)
    cohort_legend(fig, COHORTS, [len(cohort_cochleae(cohort)) for cohort in COHORTS])
    save_panel(fig, save_path, plot)


def draw_paired_groups(ax, groups: dict, positions: dict) -> dict:
    """Draw one dot plot per position and a gray line through the values of each cochlea.

    Set the axis limits first, see _draw_cohort_points.

    Args:
        ax: The axis.
        groups: Mapping of a (cohort, key) pair to two mappings of cochlea name to value: the values of
            the cochleae and the values of the outliers, as _cohort_values_by_name returns them.
        positions: Mapping of the same (cohort, key) pairs to the x position.

    Returns:
        Mapping of the (cohort, key) pair to a mapping of cochlea name to the (x, y) of its point.
    """
    points = {}
    for (cohort, key), position in positions.items():
        values, outliers = groups[(cohort, key)]
        _, _, x, x_outliers = _draw_cohort_points(ax, list(values.values()), position, cohort, list(outliers.values()))
        points[(cohort, key)] = {
            name: (x_point, y_point)
            for (name, y_point), x_point in zip({**values, **outliers}.items(), [*x, *x_outliers])
        }
    lines = {}
    for group_points in points.values():
        for name, point in group_points.items():
            lines.setdefault(name, []).append(point)
    for cochlea_points in lines.values():
        x_line, y_line = zip(*cochlea_points)
        ax.plot(x_line, y_line, color=COLORS["gray"], linewidth=0.5, zorder=1, gid="cochlea_pair")
    return points


def draw_counts_by_model(
    ax, tables_by_model: dict, structure: str, remove_outliers: bool = False, labels=None, tick_rotation: float = 0,
) -> dict:
    """Draw one axis of plot_counts_by_model: the values of one structure for each model generation.

    Args:
        ax: The axis.
        tables_by_model: Mapping of a key of MODEL_VERSIONS to the output of load_tables with its versions.
        structure: Key of COUNT_PANELS.
        remove_outliers: Draw the cochleae of OUTLIER_DICT as an outlier cross and leave them out of the
            mean and the SD.
        labels: Optional mapping of a model generation to its tick label, see plot_counts_by_model.
        tick_rotation: Rotation of the model tick labels in degrees, see plot_counts_by_model.

    Returns:
        The output of draw_paired_groups, with the (cohort, model) pairs of the positions.
    """
    title, ylim, y_ticks = COUNT_PANELS[structure]
    positions = _model_positions(_axis_models(tables_by_model, structure))
    _set_model_xaxis(ax, positions, structure, labels, tick_rotation)
    literature = literature_reference_values(structure)
    groups = {
        (cohort, model): _cohort_values_by_name(tables_by_model[model], structure, cohort, remove_outliers)
        for cohort, model in positions
    }
    value_sets = [(list(values.values()), list(outliers.values())) for values, outliers in groups.values()]
    if structure == "SGN":
        # The SGN axis starts at 0, because SGN_v2 finds only 1494 SGNs in M_AMD_000127_L.
        outlier_values = [value for _, outliers in value_sets for value in outliers]
        _set_cohort_ylim(ax, [values for values, _ in value_sets], min_upper=max([literature[1], *outlier_values]))
    else:
        _set_count_ylim(ax, ylim, y_ticks, value_sets)
    ax.set_title(title)
    points = draw_paired_groups(ax, groups, positions)
    reference_band(ax, *literature, label="literature" if structure == "SGN" else None)
    return points


def draw_values_by_model(ax, values_by_model: dict, structure: str) -> dict:
    """Draw one value per cochlea for each model generation, with the layout of draw_counts_by_model.

    The y axis starts at 0, see _set_cohort_ylim. No cochlea is an outlier.

    Args:
        ax: The axis.
        values_by_model: Mapping of a key of MODEL_VERSIONS to a mapping of cochlea name to value. The order of
            the mapping is the order on the x axis.
        structure: The structure whose source versions label the positions, e.g. "IHC".

    Returns:
        The output of draw_paired_groups, with the (cohort, model) pairs of the positions.
    """
    positions = _model_positions(list(values_by_model))
    _set_model_xaxis(ax, positions, structure)
    groups = {
        (cohort, model): ({name: values_by_model[model][name] for name in cohort_cochleae(cohort)}, {})
        for cohort, model in positions
    }
    _set_cohort_ylim(ax, [list(values.values()) for values, _ in groups.values()])
    return draw_paired_groups(ax, groups, positions)


def model_accuracy(
    structure: str, data_dir: str = ACCURACY_DIR, models=tuple(SUPPLEMENT_MODELS["v3"]),
) -> pd.DataFrame:
    """Return the test-set precision, recall and F1-score of the model generations for one structure.

    The scores come from the true positives, false positives and false negatives summed over the test
    crops, with flamingo_tools.validation.compute_scores_from_counts as in the evaluation scripts. All
    entries must be scored on the same crops.

    Args:
        structure: Key of ACCURACY_ENTRIES.
        data_dir: Folder of the accuracy files.
        models: Keys of MODEL_VERSIONS. A generation that shares the model of an earlier generation is
            left out, see _axis_models. A generation whose key is the key of an earlier generation is
            also left out, because its score is the same.

    Returns:
        One row per model generation that is not left out, with the columns 'structure', 'model', 'key',
        'n_crops', 'tp', 'fp', 'fn' and one column per key of ACCURACY_METRICS.

    Raises:
        KeyError: If ACCURACY_ENTRIES has no key for a model, or if the accuracy file has no entry for a key.
        ValueError: If the entries are scored on different crops, or if a score differs from the value in
            the accuracy file.
    """
    file_name, all_keys = ACCURACY_ENTRIES[structure]
    path = os.path.join(data_dir, file_name)
    axis_models = _axis_models(models, structure)
    missing = [model for model in axis_models if model not in all_keys]
    if missing:
        raise KeyError(f"ACCURACY_ENTRIES has no {structure} key for the models {missing}.")
    keys = {}
    for model in axis_models:
        if all_keys[model] not in keys.values():
            keys[model] = all_keys[model]
    entries = {model: read_accuracy_entry(data_dir, file_name, key) for model, key in keys.items()}

    crops = sorted(next(iter(entries.values()))["crops"])
    rows = []
    for model, key in keys.items():
        entry = entries[model]
        if sorted(entry["crops"]) != crops:
            raise ValueError(f"{path}: the entries {sorted(keys.values())} are scored on different crops.")
        tp, fp, fn = (int(np.sum(entry[count])) for count in ("tp", "fp", "fn"))
        scores = compute_scores_from_counts(tp, fp, fn)
        stored = {metric: entry[metric] for metric in METRICS}
        if scores != stored:
            raise ValueError(f"{path} '{key}': the counts give {scores}, the file has {stored}.")
        rows.append({
            "structure": structure, "model": model, "key": key, "n_crops": len(crops), "tp": tp, "fp": fp, "fn": fn,
            **scores,
        })
    return pd.DataFrame(rows)


@style()
def plot_model_accuracy(
    save_path: str, data_dir: str = ACCURACY_DIR, plot: bool = False, models=tuple(SUPPLEMENT_MODELS["v3"]),
    labels=None,
) -> pd.DataFrame:
    """Plot the test-set precision, recall and F1-score of the model generations, see model_accuracy.

    Each structure has one axis, with one x position per model, labeled with the model version or with its value
    in labels.

    Args:
        save_path: Output path without an extension.
        data_dir: Folder of the accuracy files.
        plot: Show interactive plot.
        models: Keys of MODEL_VERSIONS, see model_accuracy.
        labels: Optional mapping of a model generation to its tick label, see plot_counts_by_model.

    Returns:
        The output of model_accuracy for all structures.
    """
    fig, axes = new_panel(*PANEL_SIZES["model_accuracy"], ncols=len(ACCURACY_ENTRIES), sharey=True)
    titles = {"SGN": "SGN", "IHC": "IHC", "synapse": "Synapses"}
    offsets = dict(zip(ACCURACY_METRICS, (-0.2, 0.0, 0.2)))
    tables = []
    for ax, structure in zip(axes, ACCURACY_ENTRIES):
        table = model_accuracy(structure, data_dir, models)
        tables.append(table)
        positions = np.arange(1, len(table) + 1)
        for position, (_, row) in zip(positions, table.iterrows()):
            for metric, offset in offsets.items():
                ax.scatter(position + offset, row[metric], s=MARKER_SIZE ** 2, color=METRIC_COLORS[metric],
                           linewidths=0, zorder=2)
        ax.set_xlim(*_model_xlim(positions))
        ax.set_xticks(positions)
        ax.set_xticklabels([_model_label(model, structure, labels) for model in table["model"]])
        ax.set_title(titles[structure])

    axes[0].set_ylim(0.7, 1.0)
    axes[0].set_yticks([0.7, 0.8, 0.9, 1.0])
    axes[0].set_ylabel("Score")
    _symbol_legend(fig, [("o", METRIC_COLORS[metric], label) for metric, label in ACCURACY_METRICS.items()])
    save_panel(fig, save_path, plot)
    return pd.concat(tables, ignore_index=True)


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
    outliers=tuple(OUTLIER_DICT["synapse"]),
):
    """Plot the synapses per IHC along the cochlea for the cochleae of both cohorts.

    Each cochlea has a shade of its cohort color and the cohort symbol. The outliers are drawn as
    outlier crosses and stay out of the cohort mean. The counts of Meyer et al. 2009 are the black line.

    Args:
        tables: Output of load_tables.
        save_path: Output path without an extension.
        n_bins: Number of bins along the cochlea length.
        trendline: Draw the mean over the cochleae of each cohort as dashed line.
        plot: Show interactive plot.
        show_legend: Add a legend with one column per cohort right of the plot.
        outliers: Names of the outlier cochleae. By default, the synapse outliers of OUTLIER_DICT.
    """
    fig, ax = new_panel(*PANEL_SIZES["synapses_legend" if show_legend else "synapses"])
    point_size = (0.75 * MARKER_SIZE) ** 2
    legend_groups = []
    for cohort in COHORTS:
        color = COHORT_DICT[cohort]["color"]
        cochleae = cohort_cochleae(cohort)
        included = [name for name in cochleae if name not in outliers]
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


def _plot_supplement(out, plot: bool, models, labels=None, wanted=lambda name: True, count_tick_rotation: float = 0):
    """Plot the supplementary comparison of model generations and print its values.

    Args:
        out: Function that gives the output path of a panel name.
        plot: Show interactive plots.
        models: Keys of MODEL_VERSIONS, in the order of the x axes.
        labels: Optional mapping of a model generation to its tick label, see plot_counts_by_model.
        wanted: Function that tells if an output name is written.
        count_tick_rotation: Rotation of the tick labels of the count panels in degrees.
    """
    tables_by_model = load_tables_by_model(models)
    for model, tables in tables_by_model.items():
        print(f"\n{MODEL_LABELS[model]}: {', '.join(MODEL_VERSIONS[model].values())}")
        print_cohort_averages(tables)

    rows = []
    for cohort in COHORTS:
        for name in cohort_cochleae(cohort):
            row = {"cohort": COHORT_DICT[cohort]["label"], "alias": cochlea_label(name, COCHLEA_DICT[name])}
            for structure in ("SGN", "IHC", "synapse"):
                for model in _axis_models(models, structure):
                    row[f"{structure} {_model_label(model, structure, labels)}"] = \
                        cochlea_value(tables_by_model[model], structure, name)
            rows.append(row)
    print("\nCount per cochlea, synapses as the mean per IHC")
    print(pd.DataFrame(rows).to_string(index=False, float_format="{:.2f}".format))

    for name, remove_outliers in (("supp_01a_counts_by_model", False), ("supp_01a_counts_by_model_outlier", True)):
        if wanted(name):
            plot_counts_by_model(
                tables_by_model, out(name), plot=plot, remove_outliers=remove_outliers, labels=labels,
                tick_rotation=count_tick_rotation,
            )
    if wanted("supp_01b_model_accuracy"):
        accuracy = plot_model_accuracy(out("supp_01b_model_accuracy"), plot=plot, models=models, labels=labels)
        print("\nTest-set accuracy")
        print(accuracy.to_string(index=False, float_format="{:.3f}".format))


def main():
    parser = argparse.ArgumentParser(description="Generate MWfLS vs iDISCO comparison plots.")
    parser.add_argument("--figure_dir", "-f", type=str, default="./panels/mwfls",
                        help="Output directory for plots.")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--intensity", nargs="*", choices=["SGN", "IHC", "synapse"], default=["SGN", "IHC", "synapse"],
                        help="Structures whose intensity panels to plot. Leave out a structure whose object "
                             "measures or spot-intensity tables are not on S3.")
    parser.add_argument("--panels", nargs="+", choices=["main", "supplement"], default=["main", "supplement"],
                        help="'main' plots the panels of Fig 2 and 3 and Table 3. 'supplement' plots the "
                             "comparison of the CochleaNet models with the MWfLS models.")
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--synapse_model", choices=list(SYNAPSE_MODELS), default="v3",
                        help="Synapse model of the main panels, see SYNAPSE_MODELS. It also selects the IHC "
                             "segmentation: 'v12_pp1' uses the post-processed IHC_v11b. 'v12' adds the v12 "
                             "synapses to the supplement, and 'v12_pp1' adds them and the post-processed IHC "
                             "row with its synapses. Default: v3")
    models.add_argument("--manuscript", action="store_true",
                        help="Plot only the manuscript panels, MANUSCRIPT_OUTPUTS. The main panels use the current "
                             "models for both cohorts, and the supplement compares them with the CochleaNet "
                             "models, see MANUSCRIPT_MODELS.")
    args = parser.parse_args()

    os.makedirs(args.figure_dir, exist_ok=True)

    def out(name):
        # save_panel writes a PDF and a PNG preview.
        return os.path.join(args.figure_dir, name)

    def wanted(name):
        return not args.manuscript or name in MANUSCRIPT_OUTPUTS

    if args.manuscript:
        supplement_models, labels = MANUSCRIPT_MODELS, MANUSCRIPT_LABELS
        count_tick_rotation = MANUSCRIPT_COUNT_TICK_ROTATION
        versions = MODEL_VERSIONS[MANUSCRIPT_MODELS[-1]]
    else:
        supplement_models, labels, count_tick_rotation = SUPPLEMENT_MODELS[args.synapse_model], None, 0
        versions = SYNAPSE_MODELS[args.synapse_model]

    if "supplement" in args.panels:
        _plot_supplement(out, args.plot, supplement_models, labels, wanted, count_tick_rotation)
    if "main" not in args.panels:
        return

    print("Main panels:", ", ".join(f"{structure} {source}" for structure, source in versions.items()))
    tables = load_tables(intensity=args.intensity, versions=versions)
    print_cohort_averages(tables)
    if wanted("table_03_measurements"):
        formatted = write_measurements(tables, out("table_03_measurements"))
        print("\nTable 3, MWfLS cochleae (mean +/- SD)")
        missing = [structure for structure in ("SGN", "IHC", "synapse") if structure not in args.intensity]
        if missing:
            print(f"The intensity cells of {', '.join(missing)} are empty, because --intensity leaves them out.")
        print(formatted.to_string(index=False))
    # The SGN and IHC intensity panels leave out the instances without a measure. The count and
    # synapse panels keep them.
    measured = {
        structure: {name: table.dropna(subset=["intensity"]) for name, table in tables[structure].items()}
        for structure in args.intensity if structure != "synapse"
    }

    cohort_panels = {"SGN": "fig_02d_sgn_intensity_by_cohort", "IHC": "fig_02f_ihc_intensity_by_cohort"}
    for structure in measured:
        name, title = cohort_panels[structure], f"{STAIN_LABELS[structure]}@{structure}s"
        if wanted(name):
            plot_intensity_by_cohort(measured[structure], title, out(name), plot=args.plot)
        if wanted(f"{name}_all_instances"):
            plot_intensity_by_cohort(
                measured[structure], title, out(f"{name}_all_instances"), per_cochlea=False, plot=args.plot,
            )
    if "SGN" in measured and wanted("fig_02e_sgn_intensity_by_rc_offset"):
        plot_intensity_by_rc_offset(measured["SGN"], out("fig_02e_sgn_intensity_by_rc_offset"), plot=args.plot)
    if "IHC" in measured and wanted("fig_02g_ihc_intensity_by_tonotopy"):
        plot_intensity_by_tonotopy(measured["IHC"], out("fig_02g_ihc_intensity_by_tonotopy"), plot=args.plot)

    for structure in args.intensity:
        if structure != "synapse":
            name = f"{structure.lower()}_intensity_check"
            if not wanted(name):
                continue
            summary = plot_intensity_check(tables, structure, out(name), plot=args.plot)
            print(f"\n{COUNT_LABELS[structure]} and {STAIN_LABELS[structure]} intensity per cochlea")
            print(summary.to_string(index=False, float_format="{:.2f}".format))
            continue
        means = {}
        for measure in SYNAPSE_CHECKS:
            name = f"synapse_intensity_check_{measure}"
            if wanted(name):
                summary = plot_intensity_check(tables, structure, out(name), column=measure, plot=args.plot)
                means[measure] = summary["mean_intensity"]
        if means:
            print(f"\n{COUNT_LABELS[structure]} and mean {STAIN_LABELS[structure]} spot measures per cochlea")
            print(summary[["alias", "count"]].assign(**means).to_string(index=False, float_format="{:.2f}".format))

    for name, remove_outliers in (("fig_03a_counts_by_cohort", False), ("fig_03a_counts_by_cohort_outlier", True)):
        if wanted(name):
            plot_counts_by_cohort(tables, out(name), plot=args.plot, remove_outliers=remove_outliers)
    # The variants "_all_cochleae" have no outlier: every cochlea is part of the cohort mean.
    for suffix, trendline, show_legend in (
        ("", False, False), ("_trendline", True, False), ("_trendline_legend", True, True),
    ):
        for variant, outliers in (("", tuple(OUTLIER_DICT["synapse"])), ("_all_cochleae", ())):
            name = f"fig_03b_synapses_by_tonotopy{suffix}{variant}"
            if wanted(name):
                plot_synapses_by_tonotopy(
                    tables, out(name), plot=args.plot, trendline=trendline, show_legend=show_legend,
                    outliers=outliers,
                )


if __name__ == "__main__":
    main()
