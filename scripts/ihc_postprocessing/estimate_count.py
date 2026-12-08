"""Step 1 of the IHC count post-processing: the IHC count of a row from its segmentation table (README section 15).

Result (2026-12-08): no table-only count is adopted; the count stays B0. B1 passed on D, but failed on V,
because the local reference size collapses where partial cells are the majority. This script is the record.

The input is `default.tsv` only (Martin, 2026-12-07). The candidates, simplest first:
- B0: one cell per row instance, the comparator of step 0;
- B1: the summed relative size of the row instances and of the extra objects near the path, rounded per stretch;
- B3: the length of the row along the path divided by the local cell spacing, rounded per stretch;
- B2: class rules: normal 1, merged round(n_rel), a run of fragments round(summed n_rel), off_row 0, plus the
  cells that fit in the gaps between the counted units;
- B4: B2, but a merged unit or a fragment run whose summed n_rel is within w of a half integer (weak size
  evidence) is dropped, so the gap rule counts its cells from the spacing.

Shared machinery (`measure_row`): `ihc_row_quality` with the production path gives the first classes. The
reference size of an instance is the median size of the first-pass 'normal' instances within WINDOW along the
path, and the classes are recomputed with it. The local spacing is the median gap between neighbouring normal
instances within WINDOW. Each candidate gives weighted cells on the path (`candidate_points`); the count of a
stretch is the sum of the weights in it. A crop is scored on its frozen count interval (`common.path_interval`).

Validation (one animal left out on D): `size_range` is the 1st-99th percentile of the relative size of the
complete annotated cells of the other animals (`reference_cells.tsv`). The band w of B4 is the band with the
lowest mean local count of the other animals. The decision follows the frozen rules (`endpoints.stratum_deltas`).

Steps:
- develop: the reference-size gate, the B0 regression against step 0, the candidates on D (real output; the
  synthetic scenarios 'identity', 'simulated' and 'deletion'; the unannotated row instances and set C), the
  decision. It writes step1_choice.json for `validate`.
- validate: the frozen choice on V, once.
- reference: after the V failure, B1 with other reference sizes on D (table-only, annotation-based, a guard), the
  failed V crop as a diagnosis, and the collapse of the local reference in all rows (`reference_rules`).
"""
import argparse
import glob
import json
import os
import zlib
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from flamingo_tools.postprocessing.cochlea_mapping import arc_length
from flamingo_tools.postprocessing.ihc_morphology import row_frame
from flamingo_tools.postprocessing.ihc_quality import ihc_row_quality
from flamingo_tools.postprocessing.label_components import compute_table_on_the_fly

import endpoints as ep
from common import (
    COLUMNS, MAX_PATH_DEVIATION, PROCESSING, SPLIT_FILE, VOXEL_SIZE, annotation_cells, crop_info, crop_start,
    gt_crops, model_version, path_interval, production_row,
)
from shape_analysis import SEEDS, gt_row, simulate_errors
from shape_files import tonotopic_path

RESULTS = os.path.dirname(SPLIT_FILE)
CHOICE_FILE = os.path.join(RESULTS, "step1_choice.json")
DEFAULT_OUTPUT = os.path.expanduser("~/Documents/lightsheet-cochlea/ihc_postprocessing/step1_2026-12")
REFERENCE_CELLS = os.path.expanduser("~/Documents/lightsheet-cochlea/ihc_shape_tonotopy/reference_cells.tsv")
BASELINE = os.path.expanduser("~/Documents/lightsheet-cochlea/ihc_postprocessing/step0_2026-12/baseline_crops.tsv")

# The half window along the path of the reference size and of the local spacing, in um (fixed, declared).
WINDOW = 150.0
# With fewer unflagged instances (normal pairs) in the window, the reference is the plain rolling median of
# `ihc_row_quality` (the spacing is the median of the row).
MIN_IN_WINDOW = 5
# The minimal size of an extra object, in pixels (the default of `ihc_row_quality`).
EXTRA_MIN_SIZE = 1000
CANDIDATES = ["B0", "B1", "B3", "B2", "B4"]
ROUNDED = {"B1", "B3"}
WEAK_BANDS = [0.1, 0.2, 0.3]
# The gate of the reference size: the median complete annotated cell relative to the reference at the crop.
GATE = (0.9, 1.1)
# The step `reference` (2026-12-08, after the V failure): the half window of the wide reference in um, the guard
# factors, the length-fraction bins of the size summary and the V crop of the failure.
WIDE_WINDOW = 500.0
GUARDS = [0.6, 0.7, 0.75, 0.8, 0.85, 0.9]
LF_BINS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
FAILED_CROP = "M-AMD-000112-L_crop_0572-0367-0357_Vglut3"
INSTANCE_COLUMNS = ["n_gt", "n_out", "tp", "fp", "fn", "f1", "tp_75", "fp_75", "fn_75", "f1_75", "n_complete",
                    "merges", "merged_cells", "splits", "fn_model_miss", "fn_row_filter", "fn_merge", "fn_split",
                    "fn_boundary"]


def round_half_up(values):
    return np.floor(np.asarray(values, dtype="float64") + 0.5)


class RowPath:
    """The row path in um, (x, y, z) order, sampled at 1 um, with its arc length and a tree of its points."""

    def __init__(self, path):
        self.path = path
        self.arc = arc_length(path)
        self.tree = cKDTree(path)

    def index(self, s):
        """The nearest path index of positions along the path, in um."""
        s = np.atleast_1d(np.asarray(s, dtype="float64"))
        right = np.clip(np.searchsorted(self.arc, s), 1, len(self.arc) - 1)
        left = right - 1
        return np.where(s - self.arc[left] <= self.arc[right] - s, left, right)


@lru_cache(maxsize=None)
def cochlea_row(cochlea, segmentation=None):
    """The instances of a cochlea (component 1 = row) and the production path (`common.production_row`)."""
    table, row_ids, path = production_row(cochlea, segmentation)
    rows = table[["label_id", "n_pixels"] + COLUMNS].copy()
    rows["label_id"] = rows["label_id"].astype("int64")
    rows["component_labels"] = np.isin(rows["label_id"].values, row_ids).astype(int)
    return rows, RowPath(path)


@lru_cache(maxsize=None)
def reference_cells():
    """The complete annotated cells of the D crops (shape files of step 0)."""
    cells = pd.read_csv(REFERENCE_CELLS, sep="\t")
    return cells[(cells["set"] == "D") & ~cells["border"]]


def fold_size_range(animal=None):
    """The 1st-99th percentile of the relative size of the complete D cells of the other animals."""
    cells = reference_cells()
    sizes = cells.loc[cells["animal"] != animal, "n_rel"]
    return float(sizes.quantile(0.01)), float(sizes.quantile(0.99))


def local_spacing(row, row_path):
    """The local cell spacing at each path index: the median gap between neighbouring normal instances."""
    on_path = row[row["class"] != "off_row"]
    s = on_path["s"].values
    normal = (on_path["class"] == "normal").values
    pairs = normal[1:] & normal[:-1]
    if not pairs.any():
        raise ValueError("The row has no two neighbouring normal instances, so the cell spacing is not defined.")
    gaps, centers = np.diff(s)[pairs], ((s[1:] + s[:-1]) / 2)[pairs]
    order = np.argsort(centers, kind="stable")
    gaps, centers = gaps[order], centers[order]
    low = np.searchsorted(centers, row_path.arc - WINDOW, "left")
    high = np.searchsorted(centers, row_path.arc + WINDOW, "right")
    median = np.median(gaps)
    return np.array([np.median(gaps[a:b]) if b - a >= MIN_IN_WINDOW else median for a, b in zip(low, high)])


def measure_row(rows, row_path, size_range):
    """The row instances and the extra objects with the reference size, 'n_rel' and 'class', and the spacing.

    Returns:
        The row instances in the order of the path, the extra objects, and the local spacing at each path index.
        Both tables have 'index' (the nearest path index), 's', 'distance', 'reference_size' and 'n_rel'.
    """
    objects, _ = ihc_row_quality(rows, [1], size_range=size_range, max_path_distance=MAX_PATH_DEVIATION,
                                 min_size=EXTRA_MIN_SIZE, path=row_path.path)
    objects["index"] = row_path.tree.query(objects[COLUMNS].values)[1]
    row = objects[objects["class"] != "extra"].reset_index(drop=True)
    extra = objects[objects["class"] == "extra"].reset_index(drop=True)

    plain = (row["n_pixels"] / row["n_rel"]).values
    s, sizes = row["s"].values, row["n_pixels"].values
    normal = (row["class"] == "normal").values
    low = np.searchsorted(s[normal], s - WINDOW, "left")
    high = np.searchsorted(s[normal], s + WINDOW, "right")
    reference = np.array([np.median(sizes[normal][a:b]) if b - a >= MIN_IN_WINDOW else p
                          for a, b, p in zip(low, high, plain)])
    row["reference_plain"] = plain
    row["reference_size"] = reference
    row["n_rel"] = row["n_pixels"] / reference
    row["class"] = np.select(
        [row["distance"] > MAX_PATH_DEVIATION, row["n_rel"] > size_range[1], row["n_rel"] < size_range[0]],
        ["off_row", "merged", "fragment"], "normal",
    )
    nearest = np.abs(s[None, :] - extra["s"].values[:, None]).argmin(axis=1) if len(extra) else np.zeros(0, int)
    extra["reference_size"] = reference[nearest]
    extra["n_rel"] = extra["n_pixels"] / extra["reference_size"]
    return row, extra, local_spacing(row, row_path)


def count_units(row, spacing, row_path):
    """The counting units of B2 and B4 along the path.

    A normal instance counts 1 and a merged instance round(n_rel). Neighbouring fragments that are closer than
    the local spacing form one unit, which counts round(summed n_rel) and can count 0. Off-row instances are no
    unit. 'value' is the summed n_rel, 's' the size-weighted position along the path.
    """
    on_path = row[row["class"] != "off_row"]
    s, classes = on_path["s"].values, on_path["class"].values
    n_rel, sizes, ids = on_path["n_rel"].values, on_path["n_pixels"].values, on_path["label_id"].values
    units, i = [], 0
    while i < len(on_path):
        j = i
        if classes[i] == "fragment":
            while (j + 1 < len(on_path) and classes[j + 1] == "fragment" and
                   s[j + 1] - s[j] < spacing[row_path.index((s[j] + s[j + 1]) / 2)[0]]):
                j += 1
        members = slice(i, j + 1)
        value = float(n_rel[members].sum())
        units.append({"s": float(np.average(s[members], weights=sizes[members])), "kind": classes[i],
                      "value": value, "n": 1 if classes[i] == "normal" else int(round_half_up(value)),
                      "label_ids": ids[members].tolist()})
        i = j + 1
    return pd.DataFrame(units, columns=["s", "kind", "value", "n", "label_ids"])


def weak_units(units, weak_band):
    """The flagged units whose summed n_rel is within `weak_band` of a half integer, except groups at a row end.

    A group of neighbouring weak units needs a counted unit on both sides for the spacing count. A group at an end
    of the row keeps its B2 count. Units that count 0 and are not weak are no neighbours.
    """
    if not weak_band:
        return np.zeros(len(units), dtype=bool)
    fraction = units["value"].values - np.floor(units["value"].values)
    weak = (units["kind"].values != "normal") & (np.abs(fraction - 0.5) < weak_band)
    relevant = np.flatnonzero((units["n"].values > 0) | weak)
    flags = weak[relevant]
    for run in np.split(np.arange(len(relevant)), np.flatnonzero(np.diff(flags.astype(int))) + 1):
        if len(run) and flags[run[0]] and (run[0] == 0 or run[-1] == len(relevant) - 1):
            weak[relevant[run]] = False
    return weak


def unit_cells(units, spacing, row_path, weak_band=None):
    """The cell positions along the path of B2 (no `weak_band`) or B4, and their source ('unit' or 'gap').

    The cells of a unit are spread at the local spacing around its position. Between two counted units, the gap
    holds max(0, round(gap / spacing - (n_left + n_right) / 2)) cells, spread evenly in the free part of the gap.
    """
    weak = weak_units(units, weak_band)
    counted = units[(units["n"].values > 0) & ~weak]
    positions, sources, previous = [], [], None
    for unit in counted.itertuples():
        if previous is not None:
            step = spacing[row_path.index((previous.s + unit.s) / 2)[0]]
            missed = int(max(0, round_half_up((unit.s - previous.s) / step - (previous.n + unit.n) / 2)))
            low = previous.s + (previous.n - 1) / 2 * step
            high = unit.s - (unit.n - 1) / 2 * step
            positions.append(low + (high - low) * np.arange(1, missed + 1) / (missed + 1))
            sources += ["gap"] * missed
        step = spacing[row_path.index(unit.s)[0]]
        positions.append(unit.s + (np.arange(unit.n) - (unit.n - 1) / 2) * step)
        sources += ["unit"] * unit.n
        previous = unit
    positions = np.concatenate(positions) if positions else np.zeros(0)
    return positions, np.array(sources)


def candidate_points(name, state, row_path, weak_band=None):
    """The cells of a candidate as (path index, weight, gap flag). The gap flag marks the cells of the gap rule."""
    row, extra, spacing, units = state["row"], state["extra"], state["spacing"], state["units"]
    if name == "B0":
        return row["index"].values, np.ones(len(row)), np.zeros(len(row), dtype=bool)
    if name == "B1":
        index = np.concatenate([row["index"].values, extra["index"].values])
        return index, np.concatenate([row["n_rel"].values, extra["n_rel"].values]), np.zeros(len(index), dtype=bool)
    if name == "B3":
        on_path = row.loc[row["class"] != "off_row", "index"]
        index = np.arange(on_path.min(), on_path.max() + 1)
        return index, np.gradient(row_path.arc)[index] / spacing[index], np.zeros(len(index), dtype=bool)
    if name in ("B2", "B4"):
        positions, sources = unit_cells(units, spacing, row_path, weak_band if name == "B4" else None)
        return row_path.index(positions), np.ones(len(positions)), sources == "gap"
    raise ValueError(name)


def estimate(rows, row_path, size_range):
    row, extra, spacing = measure_row(rows, row_path, size_range)
    return {"row": row, "extra": extra, "spacing": spacing, "units": count_units(row, spacing, row_path)}


def stretch_count(name, index, weights, mask):
    """The count of a candidate in a stretch (a boolean mask over the path indices)."""
    total = weights[mask[index]].sum()
    return float(round_half_up(total)) if name in ROUNDED else float(total)


def candidate_variants(weak_bands):
    """(candidate, band) pairs: every band for B4."""
    return [(name, None) for name in CANDIDATES if name != "B4"] + [("B4", band) for band in weak_bands]


def crop_reference(crop, row_path):
    """The annotated cells of a crop, its start, its count interval and the reference count in the interval."""
    gt = annotation_cells(crop)
    start = crop_start(crop, gt.shape)
    interval = path_interval(row_path.path, start, gt.shape, crop["species"])
    points, _ = ep.centroids(gt, start)
    inside, _ = ep.in_interval(points, row_path.tree, interval)
    return gt, start, interval, int(inside.sum())


def score_counts(state, row_path, interval, n_ref, weak_bands, info):
    rows = []
    for name, band in candidate_variants(weak_bands):
        index, weights, gap = candidate_points(name, state, row_path, band)
        n_out = stretch_count(name, index, weights, interval)
        rows.append({**info, "variant": name, "weak_band": band, "n_ref": n_ref, "n_out_interval": n_out,
                     "count_error": n_out - n_ref, "local_count": abs(n_out - n_ref) / n_ref * 10 if n_ref else np.nan,
                     "interval_um": int(interval.sum()), "gap_cells": int(gap[interval[index]].sum())})
    return rows


def splice(rows, labels, start):
    """The instances of a cochlea with the instances in the box of a crop replaced by the crop labels (as row)."""
    cells = compute_table_on_the_fly(labels, VOXEL_SIZE)
    cells[COLUMNS] += np.asarray(start)[::-1] * VOXEL_SIZE
    inside = ep.in_box(rows[COLUMNS].values, start, labels.shape)
    first = int(rows["label_id"].max()) + 1
    cells = cells[["n_pixels"] + COLUMNS].assign(
        label_id=first + cells["label_id"].values.astype("int64"), component_labels=1)
    return pd.concat([rows[~inside], cells[rows.columns]], ignore_index=True)


def delete_run(rows, state, interval, rng):
    """The instances of a cochlea without a run of 1-3 neighbouring row instances in the interval."""
    row = state["row"]
    candidates = row[interval[row["index"].values] & (row["class"] != "off_row").values]
    if len(candidates) == 0:
        return None, 0
    length = min(int(rng.integers(1, 4)), len(candidates))
    first = int(rng.integers(0, len(candidates) - length + 1))
    removed = candidates["label_id"].values[first:first + length]
    return rows[~rows["label_id"].isin(removed)].reset_index(drop=True), length


def crop_seed(name, seed):
    return np.random.default_rng([seed, zlib.crc32(name.encode())])


def reference_gate(crop, gt, state, interval):
    """The median complete annotated cell relative to the unflagged and the plain reference at the crop."""
    row = state["row"]
    inside = row[interval[row["index"].values]]
    complete = np.flatnonzero(~ep.border_cells(gt)[1:]) + 1
    if len(inside) == 0 or len(complete) == 0:
        return None
    sizes = np.bincount(gt.ravel())[complete]
    median = float(np.median(sizes))
    return {**crop_info(crop), "n_complete": len(complete), "n_row": len(inside), "median_cell": median,
            "ratio_unflagged": median / float(np.median(inside["reference_size"])),
            "ratio_plain": median / float(np.median(inside["reference_plain"]))}


def instance_rows(state, label_ids, weak_band, info):
    """How the candidates count given row instances: class, n_rel, B1 weight, B2 unit count, B4 weak flag."""
    row, units = state["row"].set_index("label_id"), state["units"]
    weak = weak_units(units, weak_band)
    result = []
    for label_id in label_ids:
        entry = {**info, "label_id": int(label_id), "in_row": label_id in row.index}
        if label_id in row.index:
            instance = row.loc[label_id]
            entry.update({"class": instance["class"], "n_rel": instance["n_rel"],
                          "n_rel_plain": instance["n_pixels"] / instance["reference_plain"], "s": instance["s"]})
            unit = [i for i, ids in enumerate(units["label_ids"]) if label_id in ids]
            if unit:
                found = units.iloc[unit[0]]
                entry.update({"unit_kind": found["kind"], "unit_value": found["value"],
                              "unit_members": len(found["label_ids"]), "b2_unit_count": found["n"],
                              "b4_weak": bool(weak[unit[0]])})
            else:
                entry.update({"b2_unit_count": 0})
        result.append(entry)
    return result


def count_summary(scores, by):
    """Per group: the mean local count and the bias over the animals, with a 95% CI, and the exact crops."""
    rows = []
    for key, group in scores.groupby(by, dropna=False):
        animals = group["animal"].values
        local = ep.mean_ci(ep.animal_means(group["local_count"], animals).values)
        bias_values = ep.animal_bias(group)
        bias = ep.mean_ci(bias_values.values)
        rows.append({**dict(zip(by, key if isinstance(key, tuple) else (key,))), "crops": group["crop"].nunique(),
                     "rows": len(group), "animals": group["animal"].nunique(),
                     "local_count": local[0], "local_count_low": local[1], "local_count_high": local[2],
                     "bias": bias[0], "bias_low": bias[1], "bias_high": bias[2], "abs_bias": bias_values.abs().mean(),
                     "exact": float((group["count_error"] == 0).mean())})
    return pd.DataFrame(rows)


def select_band(scores, animal=None):
    """The band of B4 with the lowest mean local count over the animals (other than `animal`)."""
    b4 = scores[(scores["variant"] == "B4") & (scores["animal"] != animal)]
    means = {band: ep.animal_means(group["local_count"], group["animal"]).mean()
             for band, group in b4.groupby("weak_band")}
    return min(means, key=lambda band: (means[band], band))


def decide(scores):
    """The frozen decision rules on D: each candidate against B0, then the simplest passing candidate.

    A more complex passing candidate replaces the current choice only if its paired delta against it has a CI
    below 0.
    """
    comparator = scores[scores["variant"] == "B0"]
    variants = {name: scores[scores["variant"] == name] for name in CANDIDATES[1:]}
    deltas, decisions = [], []
    for name, variant in variants.items():
        table = ep.stratum_deltas(variant, comparator)
        overall = table[table["stratum"] == "all"].iloc[0]
        passes = bool(overall["local_count_delta_high"] < 0 and not table["exceeds"].any())
        deltas.append(table.assign(variant=name))
        decisions.append({"variant": name, "comparator": "B0", **overall.drop(["stratum", "value"]).to_dict(),
                          "strata_exceeding": int(table["exceeds"].sum()), "passes": passes})
    choice, steps = "B0", []
    for decision in decisions:
        if not decision["passes"]:
            continue
        if choice == "B0":
            choice = decision["variant"]
            continue
        delta = ep.paired_delta(variants[decision["variant"]], variants[choice], "local_count")
        steps.append({"variant": decision["variant"], "comparator": choice,
                      **{f"local_count_{key}": value for key, value in delta.items()}})
        if delta["delta_high"] < 0:
            choice = decision["variant"]
    return choice, pd.DataFrame(decisions + steps), pd.concat(deltas, ignore_index=True)


def with_instance_columns(scores):
    """Add the instance endpoints of the step 0 row (a table-only count changes no instance)."""
    baseline = pd.read_csv(BASELINE, sep="\t")
    baseline = baseline.loc[baseline["variant"] == "row", ["crop"] + INSTANCE_COLUMNS]
    return scores.merge(baseline, on="crop", how="left")


def b0_regression(scores):
    baseline = pd.read_csv(BASELINE, sep="\t")
    baseline = baseline.loc[baseline["variant"] == "row", ["crop", "n_ref", "n_out_interval"]]
    b0 = scores[scores["variant"] == "B0"].merge(baseline, on="crop", suffixes=("", "_step0"))
    wrong = b0[(b0["n_ref"] != b0["n_ref_step0"]) | (b0["n_out_interval"] != b0["n_out_interval_step0"])]
    if len(b0) != (scores["variant"] == "B0").sum() or len(wrong):
        raise RuntimeError(f"B0 differs from the step 0 baseline:\n{wrong.to_string()}")
    print(f"B0 regression: {len(b0)} crops equal to step 0.")


def develop(output, simulate=True):
    crops = gt_crops(sets=("D",))
    real, synthetic, gate, cases = [], [], [], []
    states = {}
    unannotated = pd.read_csv(os.path.join(RESULTS, "unannotated_row_instances.tsv"), sep="\t")
    for crop in crops:
        cochlea, animal = crop["cochlea"], crop["animal"]
        rows, row_path = cochlea_row(cochlea)
        if cochlea not in states:
            states[cochlea] = estimate(rows, row_path, fold_size_range(animal))
        state = states[cochlea]
        gt, start, interval, n_ref = crop_reference(crop, row_path)
        info = {**crop_info(crop), "cochlea": cochlea}
        real += score_counts(state, row_path, interval, n_ref, WEAK_BANDS, info)
        check = reference_gate(crop, gt, state, interval)
        if check is not None:
            gate.append(check)
        flagged = unannotated.loc[unannotated["crop"] == crop["name"], "label_id"].values
        if len(flagged):
            cases.append((cochlea, flagged, {**info, "case": "unannotated"}))

        inputs = [("identity", 0, splice(rows, gt, start))]
        if simulate:
            loaded = gt_row(crop)
            if loaded is not None:
                frame = row_frame(loaded[0], loaded[1], loaded[2], VOXEL_SIZE)
                inputs += [("simulated", seed, splice(rows, simulate_errors(loaded[0], frame, seed), start))
                           for seed in SEEDS]
        for seed in SEEDS:
            deleted, length = delete_run(rows, state, interval, crop_seed(crop["name"], seed))
            if deleted is not None:
                inputs.append((f"deletion_{length}", seed, deleted))
        for scenario, seed, modified in inputs:
            modified_state = estimate(modified, row_path, fold_size_range(animal))
            name, _, deleted = scenario.partition("_")
            synthetic += [{**row, "scenario": name, "seed": seed, "deleted": int(deleted or 0)}
                          for row in score_counts(modified_state, row_path, interval, n_ref, WEAK_BANDS, info)]
        print(f"{crop['name']}: n_ref {n_ref}, " + ", ".join(
            f"{r['variant']}{'' if r['weak_band'] is None else r['weak_band']} {r['n_out_interval']:g}"
            for r in real[-len(candidate_variants(WEAK_BANDS)):]))

    real, synthetic, gate = pd.DataFrame(real), pd.DataFrame(synthetic), pd.DataFrame(gate)
    b0_regression(real)
    gate_summary = gate_check(gate)
    write(output, {"step1_reference_check.tsv": gate, "step1_reference_check_animals.tsv": gate_summary},
          results=True)
    if not gate_summary["in_gate"].all():
        raise SystemExit("The reference gate fails for an animal: stop and discuss with Martin.")

    # B4: the band of each fold from the other animals; the D score of a crop is out of fold.
    bands = {animal: select_band(real, animal) for animal in real["animal"].unique()}
    is_b4 = real["variant"] == "B4"
    keep = ~is_b4 | (real["weak_band"] == real["animal"].map(bands))
    real_all, real = real, real[keep].copy()
    synthetic = synthetic[(synthetic["variant"] != "B4") |
                          (synthetic["weak_band"] == synthetic["animal"].map(bands))].copy()
    real = with_instance_columns(real)
    choice, decisions, deltas = decide(real)

    summary = ep.summarize(real)
    synthetic_summary = count_summary(synthetic, ["scenario", "variant"])
    synthetic_strata = count_summary(synthetic, ["scenario", "species", "variant"])
    b4_bands = count_summary(real_all[real_all["variant"] == "B4"], ["weak_band"])
    band_choice = select_band(real_all)

    # Set C: the IHC_v11b row of M_AMD_000126_R with the settings of all D animals.
    set_c = pd.read_csv(os.path.join(RESULTS, "set_c.tsv"), sep="\t")
    set_c = set_c[set_c["kind"] == "row_instance"].sort_values("voxels_in_crop", ascending=False)
    set_c = set_c.drop_duplicates("v11b_id")
    rows, row_path = cochlea_row("M_AMD_000126_R", "IHC_v11b")
    state = estimate(rows, row_path, fold_size_range())
    instances = [row for cochlea, label_ids, info in cases
                 for row in instance_rows(states[cochlea], label_ids, bands[info["animal"]], info)]
    c_rows = pd.DataFrame(instance_rows(state, set_c["v11b_id"].values, band_choice,
                                        {"case": "set_c", "cochlea": "M_AMD_000126_R"}))
    c_rows = c_rows.merge(set_c[["v11b_id", "status", "voxels_in_crop", "crop"]].rename(
        columns={"v11b_id": "label_id"}), on="label_id")
    instances = pd.concat([pd.DataFrame(instances), c_rows], ignore_index=True)

    # The frozen choice and its settings from all D animals, for `validate`.
    record = {"candidate": choice, "weak_band": band_choice if choice == "B4" else None,
              "size_range": fold_size_range(), "window": WINDOW, "min_in_window": MIN_IN_WINDOW,
              "extra_min_size": EXTRA_MIN_SIZE, "max_path_distance": MAX_PATH_DEVIATION,
              "folds": {a: b for a, b in bands.items()}}
    with open(CHOICE_FILE, "w") as f:
        json.dump(record, f, indent=2)

    write(output, {"step1_crops.tsv": real_all, "step1_synthetic_crops.tsv": synthetic, "step1_cases.tsv": instances})
    write(output, {"step1_summary.tsv": summary, "step1_decision.tsv": decisions, "step1_strata.tsv": deltas,
                   "step1_synthetic.tsv": pd.concat([synthetic_summary, synthetic_strata], ignore_index=True),
                   "step1_b4_bands.tsv": b4_bands}, results=True)
    columns = ["set", "variant", "stratum", "value", "crops", "animals", "bias", "bias_low", "bias_high",
               "abs_bias", "local_count", "local_count_low", "local_count_high"]
    print(summary[columns].round(3).to_string(index=False))
    print(decisions.round(3).to_string(index=False))
    print(synthetic_summary.round(3).to_string(index=False))
    print(f"Folds of B4: {bands}; band on all D: {band_choice}. Choice: {choice}")


def gate_check(gate):
    animals = gate.groupby("animal")[["ratio_unflagged", "ratio_plain"]].median()
    animals["crops"] = gate.groupby("animal").size()
    animals["in_gate"] = animals["ratio_unflagged"].between(*GATE)
    print(animals.round(3).to_string())
    return animals.reset_index()


def write(output, tables, results=False):
    os.makedirs(output, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(os.path.join(output, name), sep="\t", index=False)
        if results:
            table.to_csv(os.path.join(RESULTS, name), sep="\t", index=False)


def load_choice():
    with open(CHOICE_FILE) as f:
        return json.load(f)


def validate(output):
    """The frozen choice on V, once, against B0."""
    choice = load_choice()
    name, band = choice["candidate"], choice["weak_band"]
    size_range = tuple(choice["size_range"])
    scores = []
    for crop in gt_crops(sets=("V",)):
        rows, row_path = cochlea_row(crop["cochlea"])
        state = estimate(rows, row_path, size_range)
        _, _, interval, n_ref = crop_reference(crop, row_path)
        info = {**crop_info(crop), "cochlea": crop["cochlea"]}
        scores += [row for row in score_counts(state, row_path, interval, n_ref, [band] if band else [], info)
                   if row["variant"] in ("B0", name)]
    scores = pd.DataFrame(scores)
    b0_regression(scores)
    scores = with_instance_columns(scores)
    deltas = ep.stratum_deltas(scores[scores["variant"] == name], scores[scores["variant"] == "B0"])
    development = pd.read_csv(os.path.join(RESULTS, "step1_decision.tsv"), sep="\t")
    d_delta = development.loc[(development["variant"] == name) & (development["comparator"] == "B0"),
                              "local_count_delta"].iloc[0]
    overall = deltas[deltas["stratum"] == "all"].iloc[0]
    passes = bool(np.sign(overall["local_count_delta"]) == np.sign(d_delta) and not deltas["exceeds"].any())
    summary = ep.summarize(scores)
    write(output, {"step1_validation_crops.tsv": scores})
    write(output, {"step1_validation_summary.tsv": summary, "step1_validation_strata.tsv": deltas}, results=True)
    print(summary[["set", "variant", "stratum", "value", "crops", "animals", "bias", "abs_bias",
                   "local_count"]].round(3).to_string(index=False))
    print(deltas.round(3).to_string(index=False))
    print(f"V {'passes' if passes else 'FAILS'}: delta {overall['local_count_delta']:.3f} (D {d_delta:.3f}).")


def processing_cochleae():
    return sorted(os.path.basename(path)[:-len("_IHC.json")]
                  for path in glob.glob(os.path.join(PROCESSING, "*_IHC.json")))


def wide_reference(row, size_range, half=WIDE_WINDOW):
    """The median size of the first-pass normal row instances within `half` um along the path (else 'local')."""
    s = row["s"].values
    normal = (row["n_pixels"] / row["reference_plain"]).between(*size_range).values
    sizes = row["n_pixels"].values[normal]
    low = np.searchsorted(s[normal], s - half, "left")
    high = np.searchsorted(s[normal], s + half, "right")
    wide = np.array([np.median(sizes[a:b]) if b - a >= MIN_IN_WINDOW else np.nan for a, b in zip(low, high)])
    return np.where(np.isnan(wide), row["reference_size"].values, wide)


def size_prior(cells):
    """The median size and a quadratic model of the log size in the length fraction, of annotated cells."""
    log_size = np.log(cells["volume"] / VOXEL_SIZE ** 3)
    return {"constant": float(np.exp(log_size.median())),
            "poly": np.polyfit(cells["length_fraction"], log_size, 2)}


@lru_cache(maxsize=None)
def length_fraction_lookup(cochlea):
    """A tree of the tonotopic path of the cochlea (`shape_files.tonotopic_path`) and its length fractions."""
    points, values = tonotopic_path(cochlea)
    return cKDTree(points), values[:, 1]


def b1_count(state, reference, interval):
    """The B1 count of a stretch with a reference size per row instance (extra objects: the nearest one)."""
    row, extra = state["row"], state["extra"]
    total = (row["n_pixels"].values / reference)[interval[row["index"].values]].sum()
    if len(extra):
        nearest = np.abs(row["s"].values[None, :] - extra["s"].values[:, None]).argmin(axis=1)
        total += (extra["n_pixels"].values / reference[nearest])[interval[extra["index"].values]].sum()
    return float(round_half_up(total))


def rule_references(state, size_range, prior, lf):
    """The reference size of each row instance for each rule of `reference_rules`, without 'oracle'."""
    row = state["row"]
    local = row["reference_size"].values
    wide = wide_reference(row, size_range)
    normal = (row["n_pixels"] / row["reference_plain"]).between(*size_range).values
    profile = np.exp(np.polyval(prior["poly"], lf))
    references = {
        "local": local, "plain": row["reference_plain"].values, "wide": wide,
        "cochlea": np.full(len(row), np.median(row["n_pixels"].values[normal])),
        "species": np.full(len(row), prior["constant"]), "tonotopic": profile,
        "cochlea_profile": np.median(row["n_pixels"].values[normal] / profile[normal]) * profile,
    }
    references.update({f"guard_{guard}": np.maximum(local, guard * wide) for guard in GUARDS})
    return references


def rule_summary(scores, rules):
    """Per rule on D: local count and bias over the animals, and the paired delta against B0 with the margin."""
    comparator = scores.assign(n_out_interval=scores["n_B0"])
    comparator["local_count"] = (comparator["n_out_interval"] - comparator["n_ref"]).abs() / comparator["n_ref"] * 10
    rows = []
    for rule in ["B0"] + rules:
        variant = scores.assign(n_out_interval=scores[f"n_{rule}"])
        variant["local_count"] = (variant["n_out_interval"] - variant["n_ref"]).abs() / variant["n_ref"] * 10
        local = ep.mean_ci(ep.animal_means(variant["local_count"], variant["animal"]).values)
        bias = ep.animal_bias(variant)
        entry = {"rule": rule, "local_count": local[0], "local_count_low": local[1], "local_count_high": local[2],
                 "bias": bias.mean(), "abs_bias": bias.abs().mean(),
                 **{f"local_count_{species}": ep.animal_means(group["local_count"], group["animal"]).mean()
                    for species, group in variant.groupby("species")}}
        if rule != "B0":
            ratio = np.log(scores[f"ratio_{rule}"])
            strata = ep.stratum_deltas(variant, comparator)
            overall = strata[strata["stratum"] == "all"].iloc[0]
            entry.update({"ratio_median": float(np.exp(ratio.median())), "abs_log_ratio": float(ratio.abs().median()),
                          "delta": overall["local_count_delta"], "delta_low": overall["local_count_delta_low"],
                          "delta_high": overall["local_count_delta_high"],
                          "strata_exceeding": int(strata["exceeds"].sum())})
        rows.append(entry)
    return pd.DataFrame(rows)


def size_variance():
    """The spread of the complete annotated cells of D and V per species: animals, crops in an animal, cells."""
    cells = pd.read_csv(REFERENCE_CELLS, sep="\t")
    cells = cells[cells["set"].isin(["D", "V"]) & ~cells["border"]].assign(
        n_pixels=lambda table: table["volume"] / VOXEL_SIZE ** 3)
    cells["log_size"] = np.log(cells["n_pixels"])
    rows = []
    for species, group in cells.groupby("species"):
        crop_means = group.groupby(["animal", "crop"])["log_size"].mean()
        entry = {"species": species, "cells": len(group), "crops": group["crop"].nunique(),
                 "animals": group["animal"].nunique(), "median": group["n_pixels"].median(),
                 "sd_animals": crop_means.groupby("animal").mean().std(),
                 "sd_crops_in_animal": (crop_means - crop_means.groupby("animal").transform("mean")).std(),
                 "sd_cells_in_crop": (group["log_size"] - group.groupby("crop")["log_size"].transform("mean")).std()}
        animal_sizes = group.groupby("animal")["n_pixels"].median()
        entry.update({f"animal_{animal}": size for animal, size in animal_sizes.items()})
        bins = pd.cut(group["length_fraction"], LF_BINS)
        entry.update({f"lf_{b.left:.1f}-{b.right:.1f}": part["n_pixels"].median()
                      for b, part in group.groupby(bins, observed=True)})
        rows.append(entry)
    return pd.DataFrame(rows)


def collapse_check():
    """Per cochlea with an IHC processing file: the row fraction where the local reference is far from the wide one."""
    size_range = fold_size_range()
    rows = []
    for cochlea in processing_cochleae():
        entry = {"cochlea": cochlea, "segmentation": model_version(cochlea)}
        try:
            instances, row_path = cochlea_row(cochlea)
            state = estimate(instances, row_path, size_range)
        except Exception as error:
            rows.append({**entry, "error": repr(error)})
            continue
        row = state["row"]
        wide = wide_reference(row, size_range)
        ratio = row["reference_size"].values / wide
        everything = np.ones(len(row_path.arc), dtype=bool)
        entry.update({"n_row": len(row), "median_reference": float(np.median(row["reference_size"])),
                      "below_0.7": float((ratio < 0.7).mean()), "below_0.8": float((ratio < 0.8).mean()),
                      "above_1.25": float((ratio > 1.25).mean()), "min_ratio": float(ratio.min()),
                      "B1": b1_count(state, row["reference_size"].values, everything),
                      "B1_guard_0.8": b1_count(state, np.maximum(row["reference_size"].values, 0.8 * wide),
                                               everything)})
        rows.append(entry)
    return pd.DataFrame(rows)


def reference_rules(output):
    """B1 with other reference sizes on D, the failed V crop as a diagnosis, and the collapse check of all rows.

    Rules: 'local' (the B1 reference), 'plain' (the rolling median of `ihc_row_quality`), 'wide' (the first-pass
    normal instances within WIDE_WINDOW), 'cochlea' (the median first-pass normal row instance), 'species' and
    'tonotopic' (the median and the quadratic model in the length fraction of the complete annotated D cells of
    the other animals), 'cochlea_profile' (the tonotopic model scaled to the cochlea), 'guard_<g>'
    (max(local, g * wide)) and 'oracle' (the median complete annotated cell of the crop).
    """
    crops = gt_crops(sets=("D",)) + [crop for crop in gt_crops(sets=("V",)) if crop["name"] == FAILED_CROP]
    cells = reference_cells()
    states, rows = {}, []
    for crop in crops:
        cochlea, animal = crop["cochlea"], crop["animal"]
        size_range = fold_size_range(animal) if crop["set"] == "D" else fold_size_range()
        instances, row_path = cochlea_row(cochlea)
        if (cochlea, size_range) not in states:
            state = estimate(instances, row_path, size_range)
            tree, fractions = length_fraction_lookup(cochlea)
            states[(cochlea, size_range)] = (state, fractions[tree.query(state["row"][COLUMNS].values)[1]])
        state, lf = states[(cochlea, size_range)]
        train = cells[(cells["animal"] != animal) & (cells["species"] == crop["species"])]
        references = rule_references(state, size_range, size_prior(train), lf)
        gt, _, interval, n_ref = crop_reference(crop, row_path)
        complete = np.flatnonzero(~ep.border_cells(gt)[1:]) + 1
        references["oracle"] = np.full(len(state["row"]), float(np.median(np.bincount(gt.ravel())[complete])))
        in_row = interval[state["row"]["index"].values]
        entry = {**crop_info(crop), "cochlea": cochlea, "n_ref": n_ref, "n_B0": int(in_row.sum()),
                 "annotated": references["oracle"][0]}
        for rule, reference in references.items():
            entry[f"n_{rule}"] = b1_count(state, reference, interval)
            entry[f"ratio_{rule}"] = entry["annotated"] / float(np.median(reference[in_row]))
        rows.append(entry)
    scores = pd.DataFrame(rows)
    rules = [column[2:] for column in scores.columns if column.startswith("n_") and column not in ("n_ref", "n_B0")]
    summary = rule_summary(scores[scores["set"] == "D"], rules)
    failed = scores[scores["crop"] == FAILED_CROP].melt(
        id_vars=["crop", "n_ref", "n_B0"], value_vars=[f"n_{rule}" for rule in rules], var_name="rule",
        value_name="n_out")
    variance, collapse = size_variance(), collapse_check()
    write(output, {"step1_reference_rules_crops.tsv": scores})
    write(output, {"step1_reference_rules.tsv": summary, "step1_reference_failed_crop.tsv": failed,
                   "step1_size_variance.tsv": variance, "step1_collapse.tsv": collapse}, results=True)
    print(summary.round(3).to_string(index=False))
    print(failed.to_string(index=False))
    print(variance.round(3).T.to_string())
    print(collapse.round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["develop", "validate", "reference"])
    parser.add_argument("-o", "--output", default=DEFAULT_OUTPUT, help="Output folder.")
    parser.add_argument("--no_simulation", action="store_true", help="Skip the scenario 'simulated' (pilot).")
    args = parser.parse_args()
    if args.step == "develop":
        develop(args.output, simulate=not args.no_simulation)
    elif args.step == "validate":
        validate(args.output)
    else:
        reference_rules(args.output)


if __name__ == "__main__":
    main()
