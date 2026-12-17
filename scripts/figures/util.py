from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox

# Directory with synapse measurement tables
SYNAPSE_DIR_ROOT = "/mnt/vast-nhr/projects/nim00007/data/moser/cochlea-lightsheet/predictions/synapses"
# SYNAPSE_DIR_ROOT = "./synapses"
png_dpi = 300

# Documented instance counts per cochlea, structure and segmentation version. The component
# lists that produced these counts live in COCHLEA_DICT.
VALUE_DICT = {
    # iDISCO
    "M_LR_000226_L": {
        "IHC": {
            "IHC_v4c": {"count": 712},
            "IHC_v11": {"count": 654},
            "IHC_v11b": {"count": 623},
            "IHC_v11b_pp1": {"count": 570},
        },
        "SGN": {
            "SGN_v2": {"count": 11153},
            "SGN_v3": {"count": 11419},
        },
    },
    "M_LR_000226_R": {
        "IHC": {
            "IHC_v4c": {"count": 710},
            "IHC_v11": {"count": 633},
            "IHC_v11b": {"count": 633},
            "IHC_v11b_pp1": {"count": 631},
        },
        "SGN": {
            "SGN_v2": {"count": 11398},
            "SGN_v3": {"count": 11879},
        },
    },
    "M_LR_000227_L": {
        "IHC": {
            "IHC_v4c": {"count": 721},
            "IHC_v11": {"count": 615},
            "IHC_v11b": {"count": 620},
            "IHC_v11b_pp1": {"count": 640},
        },
        "SGN": {
            "SGN_v2": {"count": 10333},
            "SGN_v3": {"count": 10934},
        },
    },
    "M_LR_000227_R": {
        "IHC": {
            "IHC_v4c": {"count": 675},
            "IHC_v11": {"count": 635},
            "IHC_v11b": {"count": 636},
            "IHC_v11b_pp1": {"count": 636},
        },
        "SGN": {
            "SGN_v2": {"count": 11820},
            "SGN_v3": {"count": 12041},
        },
    },
    # PELCOfHC2longnoDCM
    "M_AMD_000126_L": {
        "IHC": {
            "IHC_v9": {"count": 665},
            "IHC_v11": {"count": 584},
            "IHC_v11b": {"count": 589},
            "IHC_v11b_pp1": {"count": 599},
        },
        "SGN": {
            "SGN_v2": {"count": 11360},
            "SGN_v3": {"count": 11671},
        },
    },
    "M_AMD_000126_R": {
        "IHC": {
            "IHC_v9": {"count": 669},
            "IHC_v11": {"count": 704},
            "IHC_v11b": {"count": 699},
            "IHC_v11b_pp1": {"count": 672},
        },
        "SGN": {
            "SGN_v2": {"count": 10751},
            "SGN_v3": {"count": 11034},
        },
    },
    "M_AMD_000127_L": {
        "IHC": {
            "IHC_v9": {"count": 617},
            "IHC_v11": {"count": 511},
            "IHC_v11b": {"count": 540},
            "IHC_v11b_pp1": {"count": 542},
        },
        "SGN": {
            "SGN_v2": {"count": 1494},
            "SGN_v3": {"count": 6934},
        },
    },
    "M_AMD_000127_R": {
        "IHC": {
            "IHC_v9": {"count": 647},
            "IHC_v11": {"count": 525},
            "IHC_v11b": {"count": 527},
            "IHC_v11b_pp1": {"count": 506},
        },
        "SGN": {
            "SGN_v2": {"count": 7860},
            "SGN_v3": {"count": 9646},
        },
    },
    "M_AMD_000137_L": {
        "IHC": {
            "IHC_v11": {"count": 601},
            "IHC_v11b": {"count": 602},
            "IHC_v11b_pp1": {"count": 640},
        },
        "SGN": {
            "SGN_v2": {"count": 10495},
            "SGN_v3": {"count": 10944},
        },
    },
    "M_AMD_000137_R": {
        "IHC": {
            "IHC_v11": {"count": 671},
            "IHC_v11b": {"count": 626},
            "IHC_v11b_pp1": {"count": 640},
        },
        "SGN": {
            "SGN_v2": {"count": 10142},
            "SGN_v3": {"count": 10612},
        },
    },
    "G_EK_000233_L": {
        "IHC": {
            "IHC_v11": {"count": 1018},
        },
        "SGN": {
            "SGN_v2": {"count": 18541},
        },
    },
    # The SGN count is component 1 of the local SGN_v2 result. The IHC count comes from the
    # dilated-mask IHC_v11 re-prediction and components 1-13 of its component table.
    "G_LR_000301_L": {
        "IHC": {
            "IHC_v11": {"count": 946},
        },
        "SGN": {
            "SGN_v2": {"count": 22284},
        },
    },
    "G_LR_000301_R": {
        "IHC": {
            "IHC_v11": {"count": 1074},
        },
        "SGN": {
            "SGN_v2": {"count": 21801},
        },
    },
    "G_LR_000302_R": {
        "IHC": {
            "IHC_v11": {"count": 930},
        },
        "SGN": {
            "SGN_v2": {"count": 23717},
        },
    },
}


prism_palette = [
    "#4E79A7",  # blue
    "#F28E2B",  # orange
    "#E15759",  # red
    "#76B7B2",  # teal
    "#59A14F",  # green
    "#EDC948",  # yellow
    "#B07AA1",  # purple
    "#FF9DA7",  # pink
    "#9C755F",  # brown
    "#BAB0AC"   # gray
]

# Cochlea side colors for the ChReef analysis: the left cochlea is injected, the right is not.
COLOR_LEFT = "#8E00DB"
COLOR_RIGHT = "#DB0063"

# Color of the untreated reference, drawn as a band or a pair of bounds.
COLOR_UNTREATED = "#DB7B00"

# Style of the synapse counts of Meyer et al. 2009.
MEYER_COLOR = "black"
MEYER_MARKER = "s"


def custom_formatter(precision=1):
    """Get a tick formatter that prints 0 and 1 without decimals.

    The bounds are returned as literals rather than formatted with '.0f', because matplotlib
    passes a tiny negative value for the zero tick, which would render as '-0'.

    Args:
        precision: Number of decimals for every other tick.

    Returns:
        Tick formatter to pass to Axis.set_major_formatter.
    """
    def _format(x, pos):
        if np.isclose(x, 1.0):
            return "1"
        if np.isclose(x, 0.0):
            return "0"
        return f"{x:.{precision}f}"

    return mticker.FuncFormatter(_format)


def export_legend(legend, filename="legend.png", extra_artists=None):
    """Save a legend as its own image file.

    Args:
        legend: Legend to save. Its axes are turned off, so the host figure holds only the legend.
        filename: Output path.
        extra_artists: Artists drawn beside the legend, e.g. a box around a group of entries.
            They are included in the saved crop, which would otherwise cut them off.
    """
    legend.axes.axis("off")
    fig = legend.figure
    fig.canvas.draw()
    boxes = [legend.get_window_extent()]
    boxes += [artist.get_window_extent() for artist in extra_artists or []]
    bbox = Bbox.union(boxes).transformed(fig.dpi_scale_trans.inverted())
    fig.savefig(filename, bbox_inches=bbox, dpi=png_dpi)


def save_legend(handles, labels, save_path, **kwargs):
    """Draw a legend without a plot and save it as its own image file.

    Args:
        handles: Legend handles.
        labels: One label per handle.
        save_path: Output path.
        kwargs: Arguments for plt.legend. They override loc=3, framealpha=1 and frameon=False.
    """
    legend = plt.legend(handles, labels, **{"loc": 3, "framealpha": 1, "frameon": False, **kwargs})
    export_legend(legend, save_path)
    legend.remove()
    plt.close()


def save_figure(save_path, plot=False, **kwargs):
    """Save the current figure, then show or close it.

    A PNG gets a small padding and png_dpi. Every other format is cropped without padding.

    Args:
        save_path: Output path.
        plot: Show the figure after saving instead of closing it.
        kwargs: Additional arguments for plt.savefig.
    """
    if ".png" in save_path:
        plt.savefig(save_path, bbox_inches="tight", pad_inches=0.1, dpi=png_dpi, **kwargs)
    else:
        plt.savefig(save_path, bbox_inches="tight", pad_inches=0, **kwargs)
    if plot:
        plt.show()
    else:
        plt.close()


def get_marker_handle(color, marker, edgecolors=None):
    """Get function handle for plotting external legend without plot.
    """
    if edgecolors is None:
        return plt.plot([], [], marker=marker, color=color, ls="none")[0]
    else:
        return plt.plot([], [], marker=marker, markerfacecolor='none', markeredgecolor=edgecolors, ls="none")[0]


def cochlea_label(cochlea_name, meta, use_alias=True):
    """Get the plot label of a cochlea: its alias, or the shortened cochlea name."""
    return meta["alias"] if use_alias else cochlea_name.replace("_", "").replace("0", "")


def animal_colors(cochleae_dict, use_alias=True):
    """Map every animal to the color that its left and right cochlea share.

    The animal is the plot label without the side suffix, which is the grouping that
    group_lr returns. A cochlea without a color in the registry falls back to
    prism_palette.

    Args:
        cochleae_dict: Mapping of cochlea name to its COCHLEA_DICT entry.
        use_alias: Use the alias instead of the shortened cochlea name.

    Returns:
        Mapping of animal to color.
    """
    colors = {}
    for name, meta in cochleae_dict.items():
        animal = cochlea_label(name, meta, use_alias)[:-1]
        if animal in colors:
            continue
        colors[animal] = meta.get("color", prism_palette[len(colors) % len(prism_palette)])
    return colors


def cochlea_colors(cochleae_dict, names=None, use_alias=True):
    """Map every cochlea to the color to plot it with.

    A cochlea without a color in the registry falls back to prism_palette, like animal_colors.

    Args:
        cochleae_dict: Mapping of cochlea name to its metadata.
        names: Cochleae to include, in the order they should appear. Defaults to all of them.
        use_alias: Use the alias instead of the shortened cochlea name.

    Returns:
        Mapping of plot label to color.
    """
    colors = {}
    for name in (cochleae_dict if names is None else names):
        meta = cochleae_dict[name]
        label = cochlea_label(name, meta, use_alias)
        colors[label] = meta.get("color", prism_palette[len(colors) % len(prism_palette)])
    return colors


def plot_cochlea_legend(save_path, cochleae_dict, ncol=2, meyer=False):
    """Plot a legend with one round marker per cochlea.

    Args:
        save_path: Output path.
        cochleae_dict: Mapping of cochlea name to its metadata, in legend order.
        ncol: Number of legend columns.
        meyer: Add the entry for the synapse counts of Meyer et al. 2009.
    """
    color_dict = cochlea_colors(cochleae_dict)
    colors = list(color_dict.values())
    labels = list(color_dict)
    markers = ["o"] * len(labels)
    if meyer:
        colors.append(MEYER_COLOR)
        labels.append("Meyer et al. 2009")
        markers.append(MEYER_MARKER)
    handles = [get_marker_handle(c, m) for (c, m) in zip(colors, markers)]
    save_legend(handles, labels, save_path, ncol=ncol)


def group_lr(
    names_lr: List[str],
    values: List[float],
):
    """Group values of left and right cochleae.

    Args:
        names_lr: List of cochleae names or aliases with "L" or "R" appendix.
        values: List of values.

    Returns:
        Sorted animal names or aliases.
        Values of left cochleae.
        Values of right cochleae.
    """
    assert len(names_lr) == len(values)
    names = []
    values_left, values_right = {}, {}
    for name_lr, val in zip(names_lr, values):
        name, side = name_lr[:-1], name_lr[-1]
        names.append(name)
        if side == "R":
            values_right[name] = val
        elif side == "L":
            values_left[name] = val
        else:
            raise RuntimeError
    names = sorted(list(set(names)))

    values_left = [values_left.get(name, np.nan) for name in names]
    values_right = [values_right.get(name, np.nan) for name in names]

    return names, values_left, values_right


def paired_x_positions(n_values, x_center, offset):
    """Get the x positions of n_values points that share one column, offset apart."""
    return [x_center - n_values // 2 * offset + offset * i for i in range(n_values)]


def documented_counts(cochleae, structure, source_name):
    """Get the documented instance count of every cochlea from VALUE_DICT.

    Args:
        cochleae: Cochlea names.
        structure: "SGN" or "IHC".
        source_name: Segmentation source key, e.g. "SGN_v2" or "IHC_v11".

    Returns:
        One count per cochlea, in the given order.
    """
    counts = []
    for cochlea in cochleae:
        if cochlea not in VALUE_DICT:
            raise ValueError(f"Cochlea {cochlea} is not in value dictionary.")
        counts.append(VALUE_DICT[cochlea][structure][source_name]["count"])
    return counts


def iteration_statistics(
    metrics: Dict[str, dict],
    keys: Sequence[str],
    metric_names: Sequence[str] = ("precision", "recall", "f1-score"),
) -> Tuple[Dict[str, Tuple[float, float]], List[str]]:
    """Average a metric over several training iterations of the same network.

    Args:
        metrics: Accuracy entries of one accuracy JSON file, keyed by network iteration.
        keys: Iteration entries to average. Keys that are absent from metrics are skipped.
        metric_names: Metrics to average. A metric is skipped for an entry that stores None.

    Returns:
        The mean and the population standard deviation per metric, and the keys found in metrics.
    """
    present = [key for key in keys if key in metrics]
    if not present:
        return {}, present

    stats = {}
    for metric in metric_names:
        values = [metrics[key][metric] for key in present if metrics[key].get(metric) is not None]
        if values:
            stats[metric] = (float(np.mean(values)), float(np.std(values)))
    return stats, present


def get_flatline_handle(color, linestyle="solid"):
    return Line2D([], [], lw=3, color=color, linestyle=linestyle)


def get_line_marker_handle(color, linestyle="solid", marker="o"):
    """Get a legend handle that shows a line and its markers."""
    return Line2D([], [], lw=3, color=color, linestyle=linestyle, marker=marker)


def get_trendline_handle(linestyle, linewidth):
    return Line2D(
        [], [], lw=3, color="gray", linestyle=linestyle,
        alpha=0.6, linewidth=linewidth,
    )


def prism_style():
    """Set the global style of the published CochleaNet panels. New panels use panel_style.style."""
    plt.style.use("default")  # reset any active styles
    plt.rcParams.update({
        # Fonts
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        # "font.sans-serif": ["Arial"],  # Prism uses Arial by default
        "font.size": 12,

        # Axes
        "axes.linewidth": 1.2,
        "axes.labelsize": 14,
        "axes.labelweight": "bold",
        "axes.prop_cycle": plt.cycler("color", prism_palette),

        # Ticks
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "xtick.major.size": 5,
        "ytick.major.size": 5,

        # Grid
        "axes.grid": False,

        # Legend
        "legend.frameon": True,
        "legend.fontsize": 10,

        # Error bars (Prism-style)
        "errorbar.capsize": 3,   # short caps

        # Markers
        "lines.markersize": 6,
        "lines.linewidth": 1.5,

        # Savefig
        "savefig.dpi": 300,
        "savefig.bbox": "tight"
    })


def prism_cleanup_axes(ax):
    """
    Apply Prism-style cleanup to one or multiple axes.
    """
    # If ax is an array (from plt.subplots), flatten it
    if isinstance(ax, (np.ndarray, list)):
        for a in np.ravel(ax):
            prism_cleanup_axes(a)  # recurse
        return

    # Otherwise ax is a single matplotlib Axes
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)


# Define the animal specific octave bands.
def _get_mapping(animal):
    if animal == "mouse":
        bin_edges = [0, 2, 4, 8, 16, 32, 64, np.inf]
        bin_labels = [
            "<2", "2-4", "4-8", "8-16", "16-32", "32-64", ">64"
        ]
    elif animal == "gerbil":
        bin_edges = [0, 0.5, 1, 2, 4, 8, 16, 32, np.inf]
        bin_labels = [
            "<0.5", "0.5-1", "1-2", "2-4", "4-8", "8-16", "16-32", ">32"
        ]
    else:
        raise ValueError
    assert len(bin_edges) == len(bin_labels) + 1
    return bin_edges, bin_labels


def frequency_mapping(
    frequencies, values, animal="mouse", transduction_efficiency=False,
    bin_edges=None, bin_labels=None, aggregation="mean",
):
    # Get the mapping of frequencies to octave bands for the given species.
    if bin_edges is None:
        assert bin_labels is None
        bin_edges, bin_labels = _get_mapping(animal)

    # Construct the data frame with octave bands.
    df = pd.DataFrame({"freq_khz": frequencies, "value": values})
    df["octave_band"] = pd.cut(
        df["freq_khz"], bins=bin_edges, labels=bin_labels, right=False
    )

    if transduction_efficiency:  # We compute the transduction efficiency per band.
        num_pos = df[df["value"] == 1].groupby("octave_band", observed=False).size()
        num_tot = df[df["value"].isin([1, 2])].groupby("octave_band", observed=False).size()
        value_by_band = (num_pos / num_tot).reindex(bin_labels)
    else:  # Otherwise, aggregate the values over the octave band using the mean.
        aggregator = getattr(df.groupby("octave_band", observed=True)["value"], aggregation)
        value_by_band = aggregator().reindex(bin_labels)  # keep octave order even if a bin is empty
    return value_by_band


def band_table(binned):
    """Collect per-cochlea octave band values into one long table.

    Args:
        binned: Mapping of plot label to the values per octave band, as returned by
            frequency_mapping.

    Returns:
        Table with the columns cochlea, octave_band, value and x_pos, where x_pos is the index
        of the octave band.
        The octave band labels, in plot order.
    """
    result = {"cochlea": [], "octave_band": [], "value": []}
    for label, octave_binned in binned.items():
        result["cochlea"].extend([label] * len(octave_binned))
        result["octave_band"].extend(octave_binned.axes[0].values.tolist())
        result["value"].extend(octave_binned.values.tolist())
    result = pd.DataFrame(result)
    bin_labels = pd.unique(result["octave_band"])
    band_to_x = {band: i for i, band in enumerate(bin_labels)}
    result["x_pos"] = result["octave_band"].map(band_to_x)
    return result, bin_labels


def band_trendline(trend_dict, side=None):
    """Get the mean and standard deviation of several per-band curves as a step line.

    Every band becomes a flat segment from the leftmost to the rightmost point of that band.

    Args:
        trend_dict: Mapping of a curve name to a dict with "x_sorted" and "y_sorted", and a
            "side" ("L" or "R") when side is given. All curves have the same number of points.
        side: Only average the curves of this side.

    Returns:
        X values, mean, mean + standard deviation, and mean - standard deviation. Each list holds
        two values per band.
    """
    curves = [curve for curve in trend_dict.values() if side is None or curve["side"] == side]
    x_values, y_center, y_upper, y_lower = [], [], [], []
    for num in range(len(curves[0]["x_sorted"])):
        x_band = [curve["x_sorted"][num] for curve in curves]
        y_band = [curve["y_sorted"][num] for curve in curves]
        mean, std = np.mean(y_band), np.std(y_band)
        x_values += [min(x_band), max(x_band)]
        y_center += [mean, mean]
        y_upper += [mean + std, mean + std]
        y_lower += [mean - std, mean - std]
    return x_values, y_center, y_upper, y_lower


def average_by_fraction(length_fraction, syn_count, n_bins=10):
    """Average syn_per_IHC within equally spaced fractional bins."""
    # Define bins and labels
    bins = np.linspace(0, 1, n_bins + 1)
    labels = (bins[:-1] + bins[1:]) / 2  # midpoint of each bin

    # Put data into a DataFrame for convenience
    df = pd.DataFrame({
        "fraction": length_fraction,
        "syn_per_IHC": syn_count
    })

    # Bin the data
    df["bin"] = pd.cut(df["fraction"], bins=bins, labels=labels, include_lowest=True)

    # Compute mean per bin
    avg_per_bin = df.groupby("bin", observed=False)["syn_per_IHC"].mean().reset_index()
    avg_per_bin.columns = ["fraction_midpoint", "mean_syn_per_IHC"]

    return avg_per_bin


def length_column(table):
    """Get the name of the absolute run length column, which holds a non-ASCII character.

    Some tables are stored with a mangled 'length[µm]' header, so the column is matched by prefix.
    """
    for column in table.columns:
        if column.startswith("length["):
            return column
    raise KeyError(f"No 'length[µm]' column in {list(table.columns)}.")


def total_run_length(table):
    """Get the total length of the central path through Rosenthal's canal in µm.

    The tonotopic mapping writes 'length[µm]' as 'length_fraction' times the total path length,
    so the ratio of the two columns is constant. Rows with a length fraction of 0 carry no
    information, and rows outside of the mapped components are set to 0 by the tonotopic mapping.

    Args:
        table: Segmentation table with the columns 'length_fraction' and 'length[µm]'.

    Returns:
        Total length of the central path in µm.
    """
    fraction = np.asarray(table["length_fraction"], dtype=float)
    length = np.asarray(table[length_column(table)], dtype=float)
    valid = fraction > 0
    if not valid.any():
        raise ValueError("The table does not contain any instance with a length fraction above 0.")
    return float(np.median(length[valid] / fraction[valid]))


def density_by_fraction_bins(length_fraction, total_length, n_bins=10):
    """Compute the linear density in cells/µm for equally spaced length fraction bins.

    Args:
        length_fraction: Length fraction of every instance along Rosenthal's canal.
        total_length: Total length of the central path in µm.
        n_bins: Number of bins to divide the length fraction into.

    Returns:
        Midpoint of every bin.
        Density in cells/µm per bin.
    """
    edges = np.linspace(0, 1, n_bins + 1)
    midpoints = (edges[:-1] + edges[1:]) / 2
    counts, _ = np.histogram(np.asarray(length_fraction, dtype=float), bins=edges)
    return midpoints, counts / (total_length / n_bins)


def density_by_sliding_window(length_fraction, total_length, window=0.05, n_points=200):
    """Compute the linear density in cells/µm with a centered sliding window.

    The window is given as a length fraction. The evaluation grid is limited to
    [window / 2, 1 - window / 2], so that every point uses a full window and no roll-off
    occurs at the ends.

    Args:
        length_fraction: Length fraction of every instance along Rosenthal's canal.
        total_length: Total length of the central path in µm.
        window: Width of the sliding window as a length fraction.
        n_points: Number of points to evaluate the window at.

    Returns:
        Positions of the evaluation grid as a length fraction.
        Density in cells/µm at every position.
    """
    if not 0 < window <= 1:
        raise ValueError(f"The window must be a length fraction in (0, 1], got {window}.")
    values = np.sort(np.asarray(length_fraction, dtype=float))
    positions = np.linspace(window / 2, 1 - window / 2, n_points)
    lower = np.searchsorted(values, positions - window / 2, side="left")
    upper = np.searchsorted(values, positions + window / 2, side="right")
    return positions, (upper - lower) / (window * total_length)


# Reference intervals from the literature, per species and structure. SGN and IHC are instance
# counts per cochlea, synapse is the number of synapses per IHC.
_LITERATURE_REFERENCE_VALUES = {
    "mouse": {"SGN": (8894, 11153), "IHC": (662, 693), "synapse": (13.69, 16.48)},
    "gerbil": {"SGN": (25173, 26828), "IHC": (1081, 1130), "synapse": (21.57, 22.68)},
}


def literature_reference_values(structure, animal="mouse"):
    """Get the reference interval of one structure from the literature.

    Args:
        structure: "SGN", "IHC" or "synapse".
        animal: "mouse" or "gerbil".

    Returns:
        Lower bound of the interval.
        Upper bound of the interval.
    """
    if animal not in _LITERATURE_REFERENCE_VALUES:
        raise ValueError(f"animal must be one of {list(_LITERATURE_REFERENCE_VALUES)}, got '{animal}'.")
    values = _LITERATURE_REFERENCE_VALUES[animal]
    if structure not in values:
        raise ValueError(f"structure must be one of {list(values)}, got '{structure}'.")
    return values[structure]


# Central registry of the cochlea cohorts. "cochleae" is the member list, "label" the text shown
# on a plot, and "animal" selects the Greenwood parameters and the octave bands. The keys are the
# --cohort values of plot_sgn_density_profile.py. Read the member list through cohort_cochleae();
# "label" and "animal" are single level, so indexing them directly is fine. "color" is optional,
# because not every cohort is drawn as one group. The iDISCO and MWfLS colors are the green and
# blue of panel_style.COLORS. This module does not import panel_style, because the tests load it
# by its file path.
# reproducibility/cohorts.json documents the membership of every cochlea, including the cohorts
# that no figure draws. test/test_cohorts.py fails if the members or the labels of the two disagree.
# TODO: populate "cochleae" from reproducibility/cohorts.json, which is repo local and therefore
# readable from here, and keep only the presentation keys in this dict.
COHORT_DICT = {
    "idisco": {
        "label": "iDISCO+", "animal": "mouse", "color": "#33A02C",
        "cochleae": ["M_LR_000226_L", "M_LR_000226_R", "M_LR_000227_L", "M_LR_000227_R"],
    },
    "mwfls": {
        "label": "MWfLS", "animal": "mouse", "color": "#1F78B4",
        "cochleae": [
            "M_AMD_000126_L", "M_AMD_000126_R", "M_AMD_000127_L", "M_AMD_000127_R",
            "M_AMD_000137_L", "M_AMD_000137_R",
        ],
    },
    # M_LR_000143 is the pilot animal. It has no color in COCHLEA_DICT, so a figure that colors
    # per cochlea rather than per animal leaves it out.
    "chreef_mouse": {
        "label": "ChReef mouse", "animal": "mouse", "color": "#DB0063",
        "cochleae": [
            "M_LR_000143_L", "M_LR_000144_L", "M_LR_000145_L",
            "M_LR_000153_L", "M_LR_000155_L", "M_LR_000189_L",
            "M_LR_000143_R", "M_LR_000144_R", "M_LR_000145_R",
            "M_LR_000153_R", "M_LR_000155_R", "M_LR_000189_R",
        ],
    },
    # These have no SGN segmentation, so they carry no density profile.
    "otof_mouse": {
        "label": "OTOF mouse", "animal": "mouse",
        "cochleae": ["M_AMD_OTOF27_L", "M_AMD_OTOF27_R", "M_AMD_OTOF28_L", "M_AMD_OTOF28_R"],
    },
    "fchrimson_gerbil": {
        "label": "f-Chrimson gerbil", "animal": "gerbil", "color": "#8E00DB",
        "cochleae": [
            "G_EK_000049_L", "G_EK_000049_R", "G_EK_000071_L", "G_EK_000071_R",
            "G_EK_000074_L", "G_EK_000074_R", "G_EK_000076_L", "G_EK_000076_R",
        ],
        # G_EK_000049 received the injection postnatally, the other three animals as adults.
        # The two groups are not comparable, so a figure can plot and average them apart.
        "postnatal": ["G_EK_000049_L", "G_EK_000049_R"],
    },
    "wt_gerbil": {
        "label": "WT gerbil", "animal": "gerbil", "color": COLOR_UNTREATED,
        "cochleae": [
            "G_EK_000233_L", "G_LR_000301_L", "G_LR_000301_R", "G_LR_000302_R",
        ],
    },
}


def cohort_cochleae(cohort):
    """Get the cochleae of one cohort.

    Args:
        cohort: Key in COHORT_DICT.

    Returns:
        List of cochlea names.
    """
    if cohort not in COHORT_DICT:
        raise KeyError(f"Unknown cohort {cohort}, expected one of {list(COHORT_DICT)}.")
    return COHORT_DICT[cohort]["cochleae"]


def cohort_postnatal(cohort):
    """Get the cochleae of one cohort that were injected postnatally.

    Args:
        cohort: Key in COHORT_DICT.

    Returns:
        List of cochlea names, empty if the cohort holds no postnatal injection.
    """
    if cohort not in COHORT_DICT:
        raise KeyError(f"Unknown cohort {cohort}, expected one of {list(COHORT_DICT)}.")
    return COHORT_DICT[cohort].get("postnatal", [])


# Central registry of the cochleae used by the figure scripts. A component list belongs to one
# segmentation of one cochlea, so it is nested per structure ("SGN" / "IHC") and per segmentation
# version, mirroring VALUE_DICT. "alias" and "color" are structure independent. Read the registry
# through cochlea_components() or cochleae_for(), never by indexing the nested dicts directly.
# Only the (structure, version) pairs that a figure script needs are listed, so an unintended
# lookup raises instead of filtering on a guessed component list.
# TODO: data.py still defines its own LAVISION_COCHLEAE_DICT. Its LaVision cochleae are not
# in this registry, and plot_lavision.py holds a third, conflicting component list for them.
COCHLEA_DICT = {
    # iDISCO reference cochleae. IHC_v4c keeps the component lists of the IHC_v11 rows before the
    # refined rows of 2026-11-10.
    "M_LR_000226_L": {
        "alias": "M_01L", "color": "#9C5027",
        "SGN": {"SGN_v2": {"component": [1]}, "SGN_v3": {"component": [1]}},
        "IHC": {
            "IHC_v11": {"component": [1, 2]}, "IHC_v4c": {"component": [1, 3]}, "IHC_v11b": {"component": [1]},
            "IHC_v11b_pp1": {"component": [1]},
        },
    },
    "M_LR_000226_R": {
        "alias": "M_01R", "color": "#279C52",
        "SGN": {"SGN_v2": {"component": [1]}, "SGN_v3": {"component": [1]}},
        "IHC": {
            "IHC_v11": {"component": [1]}, "IHC_v4c": {"component": [1]}, "IHC_v11b": {"component": [1]},
            "IHC_v11b_pp1": {"component": [1]},
        },
    },
    "M_LR_000227_L": {
        "alias": "M_02L", "color": "#67279C",
        "SGN": {"SGN_v2": {"component": [1]}, "SGN_v3": {"component": [1]}},
        "IHC": {
            "IHC_v11": {"component": [1]}, "IHC_v4c": {"component": [1]}, "IHC_v11b": {"component": [1]},
            "IHC_v11b_pp1": {"component": [1]},
        },
    },
    "M_LR_000227_R": {
        "alias": "M_02R", "color": "#27339C",
        "SGN": {"SGN_v2": {"component": [1]}, "SGN_v3": {"component": [1]}},
        "IHC": {
            "IHC_v11": {"component": [1]}, "IHC_v4c": {"component": [1]}, "IHC_v11b": {"component": [1]},
            "IHC_v11b_pp1": {"component": [1]},
        },
    },
    # MWfLS cochleae. The IHC_v11b row of M_AMD_000127_R is five components, which label_components
    # did not merge.
    "M_AMD_000126_L": {
        "alias": "M_03L", "color": "#5B1CE8",
        "SGN": {"SGN_v2": {"component": [1]}, "SGN_v3": {"component": [1]}},
        "IHC": {
            "IHC_v9": {"component": [1]}, "IHC_v11": {"component": [1]}, "IHC_v11b": {"component": [1]},
            "IHC_v11b_pp1": {"component": [1]},
        },
    },
    "M_AMD_000126_R": {
        "alias": "M_03R", "color": "#1C1FE8",
        "SGN": {"SGN_v2": {"component": [1]}, "SGN_v3": {"component": [1]}},
        "IHC": {
            "IHC_v9": {"component": [1]}, "IHC_v11": {"component": [1]}, "IHC_v11b": {"component": [1]},
            "IHC_v11b_pp1": {"component": [1]},
        },
    },
    "M_AMD_000127_L": {
        "alias": "M_04L", "color": "#1C60E9",
        "SGN": {"SGN_v2": {"component": [1]}, "SGN_v3": {"component": [1]}},
        "IHC": {
            "IHC_v9": {"component": [1]}, "IHC_v11": {"component": [1]}, "IHC_v11b": {"component": [1]},
            "IHC_v11b_pp1": {"component": [1]},
        },
    },
    "M_AMD_000127_R": {
        "alias": "M_04R", "color": "#1CA0E8",
        "SGN": {"SGN_v2": {"component": [1]}, "SGN_v3": {"component": [1]}},
        "IHC": {
            "IHC_v9": {"component": [1]}, "IHC_v11": {"component": [1]},
            "IHC_v11b": {"component": [1, 2, 3, 4, 5]}, "IHC_v11b_pp1": {"component": [1, 2, 3, 4, 5]},
        },
    },
    "M_AMD_000137_L": {
        "alias": "M_05L", "color": "#1CCDE8",
        "SGN": {"SGN_v2": {"component": [1]}, "SGN_v3": {"component": [1]}},
        "IHC": {"IHC_v11": {"component": [1]}, "IHC_v11b": {"component": [1]}, "IHC_v11b_pp1": {"component": [1]}},
    },
    "M_AMD_000137_R": {
        "alias": "M_05R", "color": "#1CE8C4",
        "SGN": {"SGN_v2": {"component": [1]}, "SGN_v3": {"component": [1]}},
        "IHC": {"IHC_v11": {"component": [1]}, "IHC_v11b": {"component": [1]}, "IHC_v11b_pp1": {"component": [1]}},
    },
    # Mouse cochleae for the OTOF gene therapy. These have no SGN segmentation. The components
    # match the component_list used to generate each
    # reproducibility/processing/M_AMD_OTOF2[78]_[LR]_IHC.json.
    "M_AMD_OTOF27_L": {
        "alias": "M_30L", "color": "#9C5027",
        "IHC": {"IHC_v11": {"component": [1]}},
    },
    "M_AMD_OTOF27_R": {
        "alias": "M_30R", "color": "#9C5027",
        "IHC": {"IHC_v11": {"component": [2, 4, 10]}},
    },
    "M_AMD_OTOF28_L": {
        "alias": "M_31L", "color": "#279C52",
        "IHC": {"IHC_v11": {"component": [5, 9, 1, 3, 4, 14, 8, 15]}},
    },
    "M_AMD_OTOF28_R": {
        "alias": "M_31R", "color": "#279C52",
        "IHC": {"IHC_v11": {"component": [2, 1, 3, 4]}},
    },
    # Mouse cochleae for the ChReef analysis.
    "M_LR_000143_L": {"alias": "M0L", "SGN": {"SGN_v2": {"component": [1]}}},
    "M_LR_000144_L": {"alias": "M_05L", "color": "#9C5027", "SGN": {"SGN_v2": {"component": [1]}}},
    "M_LR_000145_L": {"alias": "M_06L", "color": "#279C52", "SGN": {"SGN_v2": {"component": [1]}}},
    "M_LR_000153_L": {"alias": "M_07L", "color": "#67279C", "SGN": {"SGN_v2": {"component": [1, 2, 3]}}},
    "M_LR_000155_L": {"alias": "M_08L", "color": "#27339C", "SGN": {"SGN_v2": {"component": [1]}}},
    "M_LR_000189_L": {"alias": "M_09L", "color": "#9C276F", "SGN": {"SGN_v2": {"component": [1]}}},
    "M_LR_000143_R": {"alias": "M0R", "SGN": {"SGN_v2": {"component": [1]}}},
    "M_LR_000144_R": {"alias": "M_05R", "color": "#9C5027", "SGN": {"SGN_v2": {"component": [1]}}},
    "M_LR_000145_R": {"alias": "M_06R", "color": "#279C52", "SGN": {"SGN_v2": {"component": [1]}}},
    "M_LR_000153_R": {"alias": "M_07R", "color": "#67279C", "SGN": {"SGN_v2": {"component": [1]}}},
    "M_LR_000155_R": {"alias": "M_08R", "color": "#27339C", "SGN": {"SGN_v2": {"component": [1]}}},
    "M_LR_000189_R": {"alias": "M_09R", "color": "#9C276F", "SGN": {"SGN_v2": {"component": [1]}}},
    # Gerbil cochleae for the f-Chrimson analysis. The components match the component_list used to
    # generate each SGN_density_2d.json.
    "G_EK_000049_L": {"alias": "G_4L", "color": "#9C5027", "SGN": {"SGN_v2": {"component": [1, 3, 4, 5]}}},
    "G_EK_000071_L": {"alias": "G_5L", "color": "#279C52", "SGN": {"SGN_v2": {"component": [1]}}},
    "G_EK_000074_L": {"alias": "G_6L", "color": "#67279C", "SGN": {"SGN_v2": {"component": [1]}}},
    "G_EK_000076_L": {"alias": "G_7L", "color": "#27339C", "SGN": {"SGN_v2": {"component": [1, 2, 3]}}},
    "G_EK_000049_R": {"alias": "G_4R", "color": "#9C5027", "SGN": {"SGN_v2": {"component": [1, 2]}}},
    "G_EK_000071_R": {"alias": "G_5R", "color": "#279C52", "SGN": {"SGN_v2": {"component": [1]}}},
    "G_EK_000074_R": {"alias": "G_6R", "color": "#67279C", "SGN": {"SGN_v2": {"component": [1]}}},
    "G_EK_000076_R": {"alias": "G_7R", "color": "#27339C", "SGN": {"SGN_v2": {"component": [1]}}},
    # Untreated gerbil cochleae. G_LR_000302_R keeps component 3, which holds 234 of its 23717
    # SGNs; the SGN_density_2d_extended.json on S3 was recalculated with [1, 3].
    "G_EK_000233_L": {
        "alias": "G_1L", "color": "#279C52",
        "IHC": {"IHC_v11": {"component": [2, 1, 6, 4, 3, 5]}},
        "SGN": {"SGN_v2": {"component": [1]}},
    },
    "G_LR_000301_L": {
        "alias": "G_2L", "color": "#67279C",
        "IHC": {"IHC_v11": {"component": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]}},
        "SGN": {"SGN_v2": {"component": [1]}},
    },
    "G_LR_000301_R": {
        "alias": "G_2R", "color": "#67279C",
        "IHC": {"IHC_v11": {"component": [8, 9, 7, 6, 4, 3, 11, 1, 5, 2]}},
        "SGN": {"SGN_v2": {"component": [1]}},
    },
    "G_LR_000302_R": {
        "alias": "G_3R", "color": "#27339C",
        "IHC": {"IHC_v11": {"component": [3, 1, 2]}},
        "SGN": {"SGN_v2": {"component": [1, 3]}},
    },
}


def cochlea_components(cochlea_name, structure, version):
    """Get the component labels to keep for one segmentation of one cochlea.

    A component list is only valid for the labeling run it was derived from, so the version is
    required and never defaulted.

    Args:
        cochlea_name: Key in COCHLEA_DICT.
        structure: "SGN" or "IHC".
        version: Segmentation version, e.g. "SGN_v2" or "IHC_v11".

    Returns:
        List of component labels.
    """
    entry = COCHLEA_DICT[cochlea_name]
    if structure not in entry:
        raise KeyError(f"Cochlea {cochlea_name} has no {structure} segmentation in COCHLEA_DICT.")
    if version not in entry[structure]:
        raise KeyError(
            f"Cochlea {cochlea_name} has no {structure} component list for {version}, "
            f"only for {sorted(entry[structure])}."
        )
    return entry[structure][version]["component"]


def cochleae_for(cochlea_names, structure, version):
    """Get a flat per-cochlea view of COCHLEA_DICT for one segmentation.

    The view holds the keys the figure scripts read from a metadata mapping, so a consumer keeps
    using meta["component"], meta["alias"] and meta["color"] without knowing about the nesting.
    A consumer may add its own keys to an entry, so every entry is a fresh dict.

    Args:
        cochlea_names: Iterable of keys in COCHLEA_DICT.
        structure: "SGN" or "IHC".
        version: Segmentation version, e.g. "SGN_v2" or "IHC_v11".

    Returns:
        Mapping of cochlea name to a flat metadata dict.
    """
    view = {}
    for name in cochlea_names:
        entry = COCHLEA_DICT[name]
        meta = {"alias": entry["alias"], "component": cochlea_components(name, structure, version)}
        if "color" in entry:
            meta["color"] = entry["color"]
        view[name] = meta
    return view


# Cochleae per structure that a figure draws apart from their cohort. M_AMD_000137_L has a weak CtBP2
# stain. With synapse v3 it has less than one synapse per IHC, and every other MWfLS cochlea has 3.5 or
# more. With v12 on IHC_v11b_pp1 it has 5.7, and the other MWfLS cochleae have 9.7 to 13.6. Crops of
# M_AMD_000137_L are in the v12 training data.
OUTLIER_DICT = {"SGN": [], "synapse": ["M_AMD_000137_L"]}
