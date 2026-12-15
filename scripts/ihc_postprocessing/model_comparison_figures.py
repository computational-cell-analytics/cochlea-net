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


def draw_ensemble(ax, model, x, value, label=True):
    """An ensemble: a diamond in the color of its family, with the label 'ens' to its right.

    The label is to the right, not above: above, it can sit next to a replicate symbol and name the wrong point.
    """
    family, marker = ENSEMBLES[model]
    ax.scatter(x, value, marker=marker, color=GROUP_COLORS[family], s=ps.MARKER_SIZE ** 2, zorder=3)
    if label:
        ax.annotate("ens", (x, value), xytext=(5, 0), textcoords="offset points", ha="left", va="center",
                    color=ps.COLORS["dark_gray"])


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
        for model, (family, _) in ENSEMBLES.items():
            row = summary[summary["model"] == model]
            if len(row):
                draw_ensemble(ax, model, GROUPS.index(family) + 0.3, row[column].iloc[0])
        ax.set_title(title)
    ps.save_panel(fig, os.path.join(output, "V_dice"))


# The second grid (min_size 1000): the model colors follow the families; the ensembles keep their family color.
GRID2 = "V2"
MODEL_COLORS = {"v11": GROUP_COLORS["v11"], "v11-ens": GROUP_COLORS["v11-x"], "v12-ens": GROUP_COLORS["v12-x"]}
MODEL_MARKERS = {"v11": "o", "v11-ens": "D", "v12-ens": "D"}


def animal_deltas(per_crop, column, reference_column):
    """The per-animal mean of the per-crop delta of two columns of a per-crop table."""
    delta = per_crop[column] - per_crop[reference_column]
    return delta.groupby(per_crop["animal"]).mean()


def delta_axis(ax, entries, deltas, ylim):
    """One dot plot per entry (label, model, reference, measure) of the per-animal deltas, with the p-value."""
    ax.set_xlim(-0.6, len(entries) - 0.4)
    ax.set_ylim(*ylim)
    ax.axhline(0.0, color=ps.REFERENCE_COLOR, linestyle="--", linewidth=ps.AXIS_LINE_WIDTH, zorder=1)
    labels = []
    for position, (label, model, reference, measure, values) in enumerate(entries):
        ps.dot_plot(ax, values, position, MODEL_COLORS[model], marker=MODEL_MARKERS[model])
        row = deltas[(deltas["model"] == model) & (deltas["reference"] == reference)
                     & (deltas["measure"] == measure) & (deltas["stratum"] == "all")]
        p_value = row["p_signflip"].iloc[0] if len(row) and "p_signflip" in row else np.nan
        labels.append(f"{label}\nn = {len(values)}, p = {p_value:.3f}")
    ax.set_xticks(range(len(entries)))
    ax.set_xticklabels(labels)


def panel_v2_deltas(output):
    """Left: the LOAO deltas of the three pairs. Right: the LOAO of each ensemble against v11 at 0.7/0.6/1.0."""
    per_crop, deltas = table(f"{GRID2}_per_crop"), table(f"{GRID2}_deltas")
    if per_crop is None or deltas is None:
        return
    left = [("v11-ens\n- v11", "v11-ens", "v11", "loao"), ("v12-ens\n- v11", "v12-ens", "v11", "loao"),
            ("v12-ens\n- v11-ens", "v12-ens", "v11-ens", "loao")]
    right = [("v11-ens\n- v11b", "v11-ens", "v11", "loao_vs_production"),
             ("v12-ens\n- v11b", "v12-ens", "v11", "loao_vs_production")]
    columns = {"loao": "loao", "loao_vs_production": "production"}
    left = [(*entry, animal_deltas(per_crop, f"{entry[1]}_loao", f"{entry[2]}_loao")) for entry in left]
    right = [(*entry, animal_deltas(per_crop, f"{entry[1]}_loao", f"{entry[2]}_{columns[entry[3]]}"))
             for entry in right]
    ylim = limits(np.concatenate([entry[-1].to_numpy() for entry in left + right] + [[0.0]]))
    fig, axes = ps.new_panel(150, 65, ncols=2, gridspec_kw={"width_ratios": [3, 2]})
    delta_axis(axes[0], left, deltas, ylim)
    axes[0].set_ylabel("LOAO Dice delta per animal")
    axes[0].set_title("Both models with LOAO parameters")
    delta_axis(axes[1], right, deltas, ylim)
    axes[1].set_title("v11 at 0.7/0.6/1.0 (v11b)")
    ps.save_panel(fig, os.path.join(output, f"{GRID2}_deltas"))


def panel_v2_center(output):
    """The best mean Dice per center threshold (over boundary and smoothing) of the three models."""
    profile = table(f"{GRID2}_center_profile")
    if profile is None:
        return
    # Center 0.1 and 0.15 fail for all models (Dice far below 0.75); the axis starts at 0.2 and the note says so.
    shown = profile[profile["center_distance_threshold"] >= 0.2 - 1e-9]
    hidden = profile[profile["center_distance_threshold"] < 0.2 - 1e-9]
    fig, ax = ps.new_panel(80, 60)
    for model, part in shown.groupby("model", sort=False):
        part = part.sort_values("center_distance_threshold")
        ax.plot(part["center_distance_threshold"], part["dice"], color=MODEL_COLORS[model],
                marker=MODEL_MARKERS[model], markersize=ps.MARKER_SIZE, linewidth=ps.DATA_LINE_WIDTH, label=model)
    ax.set_xlabel("Center distance threshold")
    ax.set_ylabel("Best mean Dice on V")
    ax.legend(loc="lower right", frameon=False)
    if len(hidden):
        ax.set_title(f"Center < 0.2 not shown (Dice <= {hidden['dice'].max():.2f})")
    ps.save_panel(fig, os.path.join(output, f"{GRID2}_center_profile"))


DOMAINS = ("PELCOfHC", "mouse_v11", "gerbil")
DOMAIN_LABELS = {"PELCOfHC": "PELCOfHC", "mouse_v11": "mouse (v11)", "gerbil": "gerbil (v11)"}


def panel_v2_validity(output):
    """The Dice delta per crop of the chosen combination against the default 0.5/0.6/0.6, per source and model.

    Left: the V choice (chosen on all crops). Right: the choice on the other two sources (leave one source out).
    """
    per_crop = table(f"{GRID2}_validity_per_crop")
    if per_crop is None:
        return
    models = [model for model in MODEL_COLORS if model in set(per_crop["model"])]
    offsets = dict(zip(models, np.linspace(-0.27, 0.27, len(models))))
    deltas = {measure: per_crop[f"dice_{measure}"] - per_crop["dice_default"] for measure in ("own", "loso")}
    ylim = limits(np.concatenate([values.to_numpy() for values in deltas.values()] + [[0.0]]))
    fig, axes = ps.new_panel(170, 65, ncols=2)
    titles = {"own": "V choice (all 19 crops)", "loso": "Choice on the other two sources"}
    for ax, (measure, delta) in zip(axes, deltas.items()):
        ax.set_xlim(-0.6, len(DOMAINS) - 0.4)
        ax.set_ylim(*ylim)
        ax.axhline(0.0, color=ps.REFERENCE_COLOR, linestyle="--", linewidth=ps.AXIS_LINE_WIDTH, zorder=1)
        for position, domain in enumerate(DOMAINS):
            for model in models:
                selected = (per_crop["domain"] == domain) & (per_crop["model"] == model)
                ps.dot_plot(ax, delta[selected].to_numpy(), position + offsets[model], MODEL_COLORS[model],
                            marker=MODEL_MARKERS[model], mean_half_width=0.1)
        counts = per_crop[per_crop["model"] == models[0]]["domain"].value_counts()
        ax.set_xticks(range(len(DOMAINS)))
        ax.set_xticklabels([f"{DOMAIN_LABELS[domain]}\nn = {counts.get(domain, 0)}" for domain in DOMAINS])
        ax.set_title(titles[measure])
    axes[0].set_ylabel("Dice delta per crop\nagainst 0.5/0.6/0.6")
    handles = [Line2D([], [], color=MODEL_COLORS[model], marker=MODEL_MARKERS[model], linestyle="none",
                      markersize=ps.MARKER_SIZE, label=model) for model in models]
    axes[1].legend(handles=handles, loc="upper right", frameon=False)
    ps.save_panel(fig, os.path.join(output, f"{GRID2}_validity"))


def panel_t(output):
    summary = table("T_summary")
    if summary is None:
        return
    summary = summary[(summary["stratum"] == "all") & (summary["measure"] == "amended")
                      & (summary.get("subset", "all") == "all")]
    reference = summary[summary["model"] == "v11b_pp1"]
    summary = summary[summary["model"] != "v11b_pp1"]
    ensembles = summary[summary["model"].isin(ENSEMBLES)]
    fig, axes = ps.new_panel(165, 55, ncols=3)
    for ax, column, label in zip(axes, ("f1", "precision", "recall"), ("F1 on T", "Precision on T", "Recall on T")):
        values = {name: summary.loc[summary["group"] == name, column].tolist() for name in GROUPS}
        ref = ("v11b_pp1", float(reference[column].iloc[0])) if len(reference) else None
        ylim = limits(summary[column].tolist() + ([ref[1]] if ref else []))
        group_axis(ax, GROUPS, values, label, reference=ref, ylim=ylim)
        for _, row in ensembles.iterrows():
            draw_ensemble(ax, row["model"], GROUPS.index(ENSEMBLES[row["model"]][0]) + 0.3, row[column])
    ps.save_panel(fig, os.path.join(output, "T_scores"))


def per_cochlea_axis(ax, frame, column, ylabel, key="group", categories=GROUPS, colors=None):
    """Per cochlea: one dot plot per category of the column `key`, side by side.

    A row whose column 'model' names an ensemble is a diamond to the right of its family, not part of a dot plot.
    """
    colors = colors or GROUP_COLORS
    cochleae = sorted(frame["cochlea"].unique())
    width = 0.8 / len(categories)
    offsets = {name: (index - (len(categories) - 1) / 2) * width for index, name in enumerate(categories)}
    models = frame["model"] if "model" in frame else pd.Series(None, index=frame.index, dtype=object)
    is_ensemble = models.isin(ENSEMBLES)
    ensembles = frame[is_ensemble & models.map(lambda model: ENSEMBLES.get(model, (None,))[0] in offsets)]
    frame = frame[~is_ensemble]
    rows = [(cochlea, name, frame.loc[(frame["cochlea"] == cochlea) & (frame[key] == name), column].to_numpy(float))
            for cochlea in cochleae for name in categories]
    ax.set_xlim(-0.6, len(cochleae) - 0.4)
    ax.set_ylim(*limits([v for _, _, values in rows for v in values] + ensembles[column].tolist()))
    for cochlea, name, values in rows:
        if len(values):
            ps.dot_plot(ax, values, cochleae.index(cochlea) + offsets[name], colors[name],
                        mean_half_width=width / 3, show_sd=len(values) > 1)
    for _, row in ensembles.iterrows():
        x = cochleae.index(row["cochlea"]) + offsets[ENSEMBLES[row["model"]][0]] + width / 2
        draw_ensemble(ax, row["model"], x, row[column], label=False)
    ax.set_xticks(range(len(cochleae)))
    ax.set_xticklabels([COCHLEAE_SHORT.get(c, c) for c in cochleae])
    ax.set_ylabel(ylabel)


def legend(ax, labels, colors, loc="best", ensembles=()):
    handles = [Line2D([], [], marker="o", linestyle="", color=colors[name], markersize=ps.MARKER_SIZE,
                      label=labels.get(name, name)) for name in colors]
    handles += [Line2D([], [], marker=ENSEMBLES[name][1], linestyle="", color=GROUP_COLORS[ENSEMBLES[name][0]],
                       markersize=ps.MARKER_SIZE, label=name) for name in ensembles]
    ax.legend(handles=handles, frameon=False, loc=loc)


def ensembles_in(*frames):
    """The ensembles with a row in one of the frames (column 'model'), in the order of ENSEMBLES."""
    models = set().union(*(frame["model"] for frame in frames if "model" in frame))
    return [name for name in ENSEMBLES if name in models]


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
    legend(axes[2], {}, GROUP_COLORS, loc="upper right", ensembles=ensembles_in(counts, classes))
    ps.save_panel(fig, os.path.join(output, "T_rows"))


def panel_agreement(output):
    """Left: the pairs within a group; an ensemble with its members. Right: each model against IHC_v11b."""
    pairs = table("stability_pairs")
    if pairs is None:
        return
    fig, axes = ps.new_panel(170, 60, ncols=2)
    within = pairs[pairs["kind"].isin(["v11-x", "v12-x"])]
    # One value per run (the mean over its pairs), so that the symbols are not counted twice.
    per_run = pd.concat([within.rename(columns={"a": "run"}), within.rename(columns={"b": "run"})])
    per_run = per_run.groupby(["cochlea", "kind", "run"], as_index=False)["agreement"].mean()
    # An ensemble: the mean agreement with its members, next to the runs of its family.
    members = pairs[pairs["kind"] == "ensemble_member"]
    per_ensemble = members.groupby(["cochlea", "a"], as_index=False)["agreement"].mean().rename(columns={"a": "model"})
    per_run = pd.concat([per_run, per_ensemble.assign(kind="ensemble")], ignore_index=True)
    colors = {name: GROUP_COLORS[name] for name in ("v11-x", "v12-x")}
    per_cochlea_axis(axes[0], per_run, "agreement", "Mean agreement with the other runs", key="kind",
                     categories=("v11-x", "v12-x"), colors=colors)
    axes[0].set_title("Training runs of a group (ensemble: with its members)")
    against = pairs[pairs["kind"] == "against_v11b"].assign(group=lambda frame: frame["b"].map(group_of),
                                                            model=lambda frame: frame["b"])
    per_cochlea_axis(axes[1], against, "agreement", "Agreement with v11b", key="group", categories=GROUPS)
    axes[1].set_title("Each model against v11b")
    legend(axes[1], {}, GROUP_COLORS, loc="lower right", ensembles=ensembles_in(against))
    ps.save_panel(fig, os.path.join(output, "T_agreement"))


BOUNDARY_COLORS = {0.55: ps.COLORS["orange"], 0.6: ps.COLORS["blue"]}
SWEEP_REFERENCE = "0.5/0.6/0.6"


def panel_t_sweep(output):
    """The T sweep of v12-ens, one color per boundary threshold.

    Left: the error events of each combination per T cochlea, relative to 0.5/0.6/0.6 in the same cochlea (one
    symbol per cochlea). Right: the mean V Dice against the error events on T (sum of the 4 cochleae).
    """
    rows = table("T_sweep_rows")
    summary = table("T_sweep_summary")
    if rows is None or summary is None:
        return
    order = summary.sort_values(["boundary_distance_threshold", "center_distance_threshold",
                                 "distance_smoothing"])["combination"].tolist()
    reference = rows[rows["combination"] == SWEEP_REFERENCE].set_index("cochlea")["error_events"]
    relative = rows.assign(relative=rows["error_events"] / rows["cochlea"].map(reference))
    has_v = "v_dice" in summary
    fig, axes = ps.new_panel(170, 70, ncols=2 if has_v else 1,
                             **({"gridspec_kw": {"width_ratios": [1.25, 1]}} if has_v else {}))
    axes = np.atleast_1d(axes)
    ax = axes[0]
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylim(*limits(relative["relative"].tolist() + [1.0]))
    ax.axhline(1.0, color=ps.REFERENCE_COLOR, linestyle="--", linewidth=ps.AXIS_LINE_WIDTH, zorder=1)
    for position, name in enumerate(order):
        part = relative[relative["combination"] == name]
        ps.dot_plot(ax, part["relative"].to_numpy(), position,
                    BOUNDARY_COLORS[float(part["boundary_distance_threshold"].iloc[0])], mean_half_width=0.2)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=45, ha="right")
    ax.set_xlabel(f"Center / boundary / smoothing (n = {rows['cochlea'].nunique()} cochleae each)")
    ax.set_ylabel(f"Error events on the T rows\nrelative to {SWEEP_REFERENCE}")
    handles = [Line2D([], [], marker="o", linestyle="", color=color, markersize=ps.MARKER_SIZE,
                      label=f"boundary {boundary:g}") for boundary, color in BOUNDARY_COLORS.items()]
    ax.legend(handles=handles, frameon=False, loc="upper right")
    if has_v:
        ax = axes[1]
        x, y = summary["error_events"].to_numpy(float), summary["v_dice"].to_numpy(float)
        ax.set_xlim(*limits(x, pad=0.15))
        ax.set_ylim(*limits(y, pad=0.15))
        colors = [BOUNDARY_COLORS[float(b)] for b in summary["boundary_distance_threshold"]]
        ax.scatter(x, y, c=colors, s=ps.MARKER_SIZE ** 2, zorder=3)
        ax.set_xlabel("Error events on T (4 cochleae)")
        ax.set_ylabel("Mean Dice on V (19 crops)")
        ps.label_points(ax, x, y, summary["combination"].tolist())
    ps.save_panel(fig, os.path.join(output, "T_sweep"))


def group_of(model):
    if model in ENSEMBLES:
        return "ensemble"
    return "v11" if model in ("v11", "v11b") else model[:3] + "-x"


def main(output):
    folder = os.path.join(output, "figures")
    os.makedirs(folder, exist_ok=True)
    with ps.style():
        for panel in (panel_v, panel_v2_deltas, panel_v2_center, panel_v2_validity, panel_t, panel_rows,
                      panel_agreement, panel_t_sweep):
            panel(folder)
    print(f"Panels in {folder}")
