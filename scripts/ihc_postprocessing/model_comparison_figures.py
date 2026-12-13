"""The panels of the IHC model comparison (`model_comparison.py figures`), in the style of scripts/figures/panel_style.

One symbol per model (V, T) or per model pair (agreement); the black line is the mean and the whiskers are the SD.
The colors identify the model groups; the group names are on the x axis, so the color is not the only cue.
"""
import os

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

# common adds scripts/figures (panel_style) to sys.path.
from common import RESULTS
import panel_style as ps  # noqa: E402


GROUPS = ("v11", "v11-x", "v12-x")
GROUP_COLORS = {"v11": ps.COLORS["purple"], "v11-x": ps.COLORS["blue"], "v12-x": ps.COLORS["orange"]}
# The ensembles keep the color of their family and get another symbol.
ENSEMBLES = {"v11-ens": ("v11-x", "D"), "v12-ens": ("v12-x", "D")}
COCHLEAE_SHORT = {"M_LR_000226_L": "226_L", "M_LR_000226_R": "226_R", "M_LR_000227_L": "227_L",
                  "M_LR_000227_R": "227_R"}


def table(name):
    path = os.path.join(RESULTS, f"model_comparison_{name}.tsv")
    return pd.read_csv(path, sep="\t") if os.path.exists(path) else None


def limits(values, pad=0.1):
    values = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    low, high = values.min(), values.max()
    margin = pad * (high - low if high > low else abs(high) or 1.0)
    return low - margin, high + margin


def group_axis(ax, groups, values_by_group, ylabel, reference=None, ylim=None):
    """Dot plots of the groups at the positions 0..n-1, with the sample size under each group name."""
    all_values = [v for values in values_by_group.values() for v in values]
    if reference is not None:
        all_values += [reference[1]]
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylim(*(ylim or limits(all_values)))
    for position, name in enumerate(groups):
        values = values_by_group.get(name, [])
        if len(values):
            ps.dot_plot(ax, values, position, GROUP_COLORS[name], show_sd=len(values) > 1)
    if reference is not None:
        ax.axhline(reference[1], color=ps.REFERENCE_COLOR, linestyle="--", linewidth=ps.AXIS_LINE_WIDTH, zorder=1)
        # The label sits at the left end: the reference group v11 lies below the line in every T panel.
        ax.text(-0.55, reference[1], reference[0], ha="left", va="bottom", color=ps.COLORS["dark_gray"])
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{name}\nn = {len(values_by_group.get(name, []))}" for name in groups])
    ax.set_ylabel(ylabel)


def panel_v(output):
    summary = table("V_summary")
    if summary is None:
        return
    fig, axes = ps.new_panel(110, 55, ncols=2)
    titles = ("Own best combination", "Leave one animal out")
    shared = limits(summary[["own", "loao"]].to_numpy().ravel())
    for ax, column, title in zip(axes, ("own", "loao"), titles):
        values = {name: summary.loc[summary["group"] == name, column].tolist() for name in GROUPS}
        group_axis(ax, GROUPS, values, "Mean Dice on V", ylim=shared)
        for model, (family, marker) in ENSEMBLES.items():
            row = summary[summary["model"] == model]
            if len(row):
                ax.scatter(GROUPS.index(family) + 0.3, row[column].iloc[0], marker=marker,
                           color=GROUP_COLORS[family], s=ps.MARKER_SIZE ** 2, zorder=3)
                ax.annotate("ens", (GROUPS.index(family) + 0.3, row[column].iloc[0]), xytext=(0, 5),
                            textcoords="offset points", ha="center", va="bottom", color=ps.COLORS["dark_gray"])
        ax.set_title(title)
    ps.save_panel(fig, os.path.join(output, "V_dice"))


def panel_t(output):
    summary = table("T_summary")
    if summary is None:
        return
    summary = summary[(summary["stratum"] == "all") & (summary["measure"] == "amended")
                      & (summary.get("subset", "all") == "all")]
    reference = summary[summary["model"] == "v11b_pp1"]
    summary = summary[summary["model"] != "v11b_pp1"]
    fig, axes = ps.new_panel(165, 55, ncols=3)
    for ax, column, label in zip(axes, ("f1", "precision", "recall"), ("F1 on T", "Precision on T", "Recall on T")):
        values = {name: summary.loc[summary["group"] == name, column].tolist() for name in GROUPS}
        ref = ("v11b_pp1", float(reference[column].iloc[0])) if len(reference) else None
        group_axis(ax, GROUPS, values, label, reference=ref)
    ps.save_panel(fig, os.path.join(output, "T_scores"))


def per_cochlea_axis(ax, frame, column, ylabel, key="group", categories=GROUPS, colors=None):
    """Per cochlea: one dot plot per category of the column `key`, side by side."""
    colors = colors or GROUP_COLORS
    cochleae = sorted(frame["cochlea"].unique())
    width = 0.8 / len(categories)
    offsets = {name: (index - (len(categories) - 1) / 2) * width for index, name in enumerate(categories)}
    rows = [(cochlea, name, frame.loc[(frame["cochlea"] == cochlea) & (frame[key] == name), column].to_numpy(float))
            for cochlea in cochleae for name in categories]
    ax.set_xlim(-0.6, len(cochleae) - 0.4)
    ax.set_ylim(*limits([v for _, _, values in rows for v in values]))
    for cochlea, name, values in rows:
        if len(values):
            ps.dot_plot(ax, values, cochleae.index(cochlea) + offsets[name], colors[name],
                        mean_half_width=width / 3, show_sd=len(values) > 1)
    ax.set_xticks(range(len(cochleae)))
    ax.set_xticklabels([COCHLEAE_SHORT.get(c, c) for c in cochleae])
    ax.set_ylabel(ylabel)


def legend(ax, labels, colors, loc="best"):
    handles = [Line2D([], [], marker="o", linestyle="", color=colors[name], markersize=ps.MARKER_SIZE,
                      label=labels.get(name, name)) for name in colors]
    ax.legend(handles=handles, frameon=False, loc=loc)


def panel_rows(output):
    """The row of IHC_v11b in M_LR_000226_L is shorter (component 1 only), so its counts there are lower."""
    counts = table("rows_counts")
    classes = table("stability_classes")
    if counts is None or classes is None:
        return
    fig, axes = ps.new_panel(170, 60, ncols=3)
    per_cochlea_axis(axes[0], counts, "row", "Row instances")
    per_cochlea_axis(axes[1], classes, "instances", "All instances")
    per_cochlea_axis(axes[2], counts, "flagged_fraction", "Flagged row instances (fraction)")
    legend(axes[2], {}, GROUP_COLORS, loc="upper right")
    ps.save_panel(fig, os.path.join(output, "T_rows"))


def panel_agreement(output):
    """Left: the pairs within a group. Right: each model against IHC_v11b."""
    pairs = table("stability_pairs")
    if pairs is None:
        return
    fig, axes = ps.new_panel(170, 60, ncols=2)
    within = pairs[pairs["kind"].isin(["v11-x", "v12-x"])]
    # One value per run (the mean over its pairs), so that the symbols are not counted twice.
    per_run = pd.concat([within.rename(columns={"a": "run"}), within.rename(columns={"b": "run"})])
    per_run = per_run.groupby(["cochlea", "kind", "run"], as_index=False)["agreement"].mean()
    colors = {name: GROUP_COLORS[name] for name in ("v11-x", "v12-x")}
    per_cochlea_axis(axes[0], per_run, "agreement", "Mean agreement with the other runs", key="kind",
                     categories=("v11-x", "v12-x"), colors=colors)
    axes[0].set_title("Training runs of a group")
    against = pairs[pairs["kind"] == "against_v11b"].assign(group=lambda frame: frame["b"].map(group_of))
    per_cochlea_axis(axes[1], against, "agreement", "Agreement with v11b", key="group", categories=GROUPS)
    axes[1].set_title("Each model against v11b")
    legend(axes[1], {}, GROUP_COLORS, loc="lower right")
    ps.save_panel(fig, os.path.join(output, "T_agreement"))


def group_of(model):
    if model in ENSEMBLES:
        return ENSEMBLES[model][0]
    return "v11" if model in ("v11", "v11b") else model[:3] + "-x"


def main(output):
    folder = os.path.join(output, "figures")
    os.makedirs(folder, exist_ok=True)
    with ps.style():
        for panel in (panel_v, panel_t, panel_rows, panel_agreement):
            panel(folder)
    print(f"Panels in {folder}")
