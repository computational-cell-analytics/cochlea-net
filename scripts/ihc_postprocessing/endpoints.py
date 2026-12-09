"""The endpoints and the decision rules of the IHC count post-processing, frozen in step 0 (2026-12-07).

The definitions are in the to-do file of the post-processing and in README.md, section 14. Steps 1, 2 and 5
score their variants with these functions.

Count convention: the reference cell centroids and the output anchors are projected onto the row path. Both are
counted in the count interval of the crop (`common.path_interval`).
"""
import numpy as np
import pandas as pd
from elf.evaluation import matching
from scipy.stats import binomtest
from skimage.segmentation import relabel_sequential

from flamingo_tools.segmentation.synapse_detection import map_and_filter_detections

from common import MIN_IHC_SIZE, N_BOOTSTRAP, VOXEL_SIZE

# A label covers a cell if it holds this fraction of the cell.
COVER_FRACTION = 0.3
# A cell is unchanged by a correction if an output label matches it with this IoU (identity control).
CORRECT_IOU = 0.9
# The production rule of the synapse assignment: the nearest voxel of a row cell within this distance in um.
SYNAPSE_DISTANCE = 3.0
# The measure of the synapse outliers: cells with more synapses.
MANY_SYNAPSES = 25
# The decision margin (Martin, 2026-12-07): the largest worsening of the mean paired delta in a stratum.
MARGIN = {"local_count": 0.25, "abs_bias": 0.02, "f1": -0.01, "abs_synapse_error": 0.02}
# The minimum number of animals for a CI.
MIN_ANIMALS_CI = 3


def centroids(labels, start):
    """The centroid of each label in um in the volume, in (x, y, z) order, and the label ids."""
    coords = np.nonzero(labels)
    ids, inverse = np.unique(labels[coords], return_inverse=True)
    sums = np.stack([np.bincount(inverse, weights=c) for c in coords], axis=1)
    centers = sums / np.bincount(inverse)[:, None] + np.asarray(start)
    return centers[:, ::-1] * VOXEL_SIZE, ids


def in_interval(points, path_tree, interval):
    """If each point (um, (x, y, z) order) projects onto the count interval, and its distance to the path."""
    if len(points) == 0:
        return np.zeros(0, dtype=bool), np.zeros(0)
    distance, index = path_tree.query(points)
    return interval[index], distance


def in_box(points, start, shape):
    low = np.asarray(start)[::-1] * VOXEL_SIZE
    high = (np.asarray(start) + np.asarray(shape))[::-1] * VOXEL_SIZE
    return np.all((points >= low) & (points < high), axis=1)


def border_cells(labels):
    """A boolean array over the label ids: True for the labels that touch the crop border."""
    border = np.zeros(int(labels.max()) + 1, dtype=bool)
    for axis in range(3):
        for index in (0, labels.shape[axis] - 1):
            border[np.unique(np.take(labels, index, axis=axis))] = True
    border[0] = False
    return border


def overlap_table(labels, gt):
    """The voxel overlaps of the output labels and the annotated cells, with the sizes inside the crop."""
    foreground = (labels > 0) & (gt > 0)
    n_cells = int(gt.max()) + 1
    pairs, counts = np.unique(labels[foreground].astype("int64") * n_cells + gt[foreground], return_counts=True)
    table = pd.DataFrame({"label": pairs // n_cells, "cell": pairs % n_cells, "overlap": counts})
    label_ids, label_sizes = np.unique(labels[labels > 0], return_counts=True)
    cell_ids, cell_sizes = np.unique(gt[gt > 0], return_counts=True)
    table["label_size"] = pd.Series(label_sizes, index=label_ids).reindex(table["label"]).values
    table["cell_size"] = pd.Series(cell_sizes, index=cell_ids).reindex(table["cell"]).values
    table["iou"] = table["overlap"] / (table["label_size"] + table["cell_size"] - table["overlap"])
    table["covers"] = table["overlap"] >= COVER_FRACTION * table["cell_size"]
    return table


def size_filter(labels):
    """The labels with MIN_IHC_SIZE voxels or more in the crop, the count rule of the annotation."""
    ids, sizes = np.unique(labels[labels > 0], return_counts=True)
    return np.where(np.isin(labels, ids[sizes >= MIN_IHC_SIZE]), labels, 0)


def instance_scores(labels, gt, objects=None):
    """The instance endpoints of an output in a crop.

    Args:
        labels: The output labels in the crop (for example the row instances).
        gt: The annotated cells (`common.annotation_cells`).
        objects: All output instances in the crop, for the model misses. Default: labels.

    Returns:
        The scores of the crop and a table of the complete cells. F1 at IoU 0.5 and 0.75 after the size rule
        (`size_filter`). 'merges': labels that cover two or more complete cells; 'splits': complete cells that two
        or more labels cover. The cause of a missed complete cell: 'model_miss' (no object covers it),
        'row_filter' (only objects outside the labels cover it), 'merge', 'split' or 'boundary'.
    """
    objects = labels if objects is None else objects
    kept = size_filter(labels)
    n_gt, n_out = int(gt.max()), len(np.unique(kept[kept > 0]))
    scores = {"n_gt": n_gt, "n_out": n_out}
    for threshold, suffix in ((0.5, ""), (0.75, "_75")):
        tp = int(round(matching(relabel_sequential(kept)[0], gt, threshold=threshold)["recall"] * n_gt)) \
            if n_out and n_gt else 0
        scores.update({f"tp{suffix}": tp, f"fp{suffix}": n_out - tp, f"fn{suffix}": n_gt - tp,
                       f"f1{suffix}": 2 * tp / max(n_out + n_gt, 1)})

    border = border_cells(gt)
    complete = np.flatnonzero(~border[1:]) + 1
    overlaps = overlap_table(labels, gt)
    kept_overlaps = overlap_table(kept, gt)
    object_overlaps = overlap_table(objects, gt)
    covering = overlaps[overlaps["covers"]]
    cells_per_label = covering[covering["cell"].isin(complete)].groupby("label").size()
    merge_labels = cells_per_label.index[cells_per_label >= 2]
    labels_per_cell = covering.groupby("cell").size()
    any_cells_per_label = covering.groupby("label").size()

    rows = []
    for cell in complete:
        best_iou = kept_overlaps.loc[kept_overlaps["cell"] == cell, "iou"].max()
        best_iou = 0.0 if np.isnan(best_iou) else float(best_iou)
        cell_labels = covering.loc[covering["cell"] == cell, "label"].values
        # IoU > 0.5 keeps the match one-to-one.
        if best_iou > 0.5:
            cause = None
        elif not object_overlaps.loc[object_overlaps["cell"] == cell, "covers"].any():
            cause = "model_miss"
        elif len(cell_labels) == 0:
            cause = "row_filter"
        elif (any_cells_per_label.reindex(cell_labels).fillna(0) >= 2).any():
            cause = "merge"
        elif len(cell_labels) >= 2:
            cause = "split"
        else:
            cause = "boundary"
        rows.append({"cell": int(cell), "best_iou": best_iou, "matched": best_iou > 0.5, "cause": cause,
                     "n_covering": len(cell_labels)})
    cells = pd.DataFrame(rows, columns=["cell", "best_iou", "matched", "cause", "n_covering"])
    scores.update({
        "n_complete": len(complete), "merges": len(merge_labels),
        "merged_cells": int(covering[covering["label"].isin(merge_labels) & covering["cell"].isin(complete)]
                            ["cell"].nunique()),
        "splits": int((labels_per_cell.reindex(complete).fillna(0) >= 2).sum()),
        **{f"fn_{cause}": int((cells["cause"] == cause).sum())
           for cause in ("model_miss", "row_filter", "merge", "split", "boundary")},
    })
    return scores, cells


def count_scores(reference_points, output_points, path_tree, interval, start, shape):
    """The interval counts of a crop (count convention). Points are in um, in (x, y, z) order."""
    reference_in, reference_distance = in_interval(reference_points, path_tree, interval)
    output_in, _ = in_interval(output_points, path_tree, interval)
    n_ref, n_out = int(reference_in.sum()), int(output_in.sum())
    return {
        "interval_um": int(interval.sum()), "n_ref": n_ref, "n_out_interval": n_out, "count_error": n_out - n_ref,
        "local_count": abs(n_out - n_ref) / n_ref * 10 if n_ref else np.nan,
        "out_outside_box": int((output_in & ~in_box(output_points, start, shape)).sum()) if len(output_points) else 0,
        "ref_path_distance_max": float(reference_distance[reference_in].max()) if n_ref else np.nan,
    }


def eligible_cells(gt, shell=SYNAPSE_DISTANCE):
    """The complete cells whose shell of `shell` um lies inside the crop."""
    margin = int(np.ceil(shell / VOXEL_SIZE))
    inner = np.zeros(gt.shape, dtype=bool)
    inner[tuple(slice(margin, s - margin) for s in gt.shape)] = True
    cell_ids = np.unique(gt[gt > 0])
    outside = np.unique(gt[~inner & (gt > 0)])
    return np.setdiff1d(cell_ids, outside)


def assign_synapses(segmentation, detections, start):
    """The synapses per label by the production rule (`map_and_filter_detections`, SYNAPSE_DISTANCE).

    Args:
        segmentation: The labels in a box of the volume.
        detections: The detections in um in the volume, columns x, y, z.
        start: The start of the box in pixels, in (z, y, x) order.

    Returns:
        The number of synapses per label id.
    """
    low = np.asarray(start)[::-1] * VOXEL_SIZE
    local = detections[["x", "y", "z"]] - low
    pixels = np.round(local.values / VOXEL_SIZE)
    inside = np.all((pixels >= 0) & (pixels < np.array(segmentation.shape[::-1])), axis=1)
    local = local[inside].reset_index(drop=True)
    if len(local) == 0 or segmentation.max() == 0:
        return pd.Series(dtype="int64")
    mapped = map_and_filter_detections(segmentation, local, SYNAPSE_DISTANCE, voxel_size=(VOXEL_SIZE,) * 3,
                                       verbose=False)
    return mapped["matched_ihc"].astype("int64").value_counts()


def synapse_scores(reference_counts, output_counts, eligible, owners):
    """The synapse endpoints of a crop.

    Args:
        reference_counts: The synapses per annotated cell.
        output_counts: The synapses per output label.
        eligible: The eligible cells E (`eligible_cells`).
        owners: The output labels O_E: labels whose largest overlap is an eligible cell.
    """
    reference = reference_counts.reindex(eligible).fillna(0).values
    output = output_counts.reindex(owners).fillna(0).values
    reference_mean = reference.mean() if len(reference) else np.nan
    output_mean = output.mean() if len(output) else np.nan
    return {"n_eligible": len(reference), "n_owners": len(output), "syn_ref_mean": reference_mean,
            "syn_out_mean": output_mean, "synapse_error": output_mean / reference_mean - 1
            if reference_mean else np.nan,
            "syn_ref_many": int((reference > MANY_SYNAPSES).sum()), "syn_out_many": int((output > MANY_SYNAPSES).sum())}


def owner_labels(labels, gt, eligible):
    """The output labels whose largest overlap with the annotated cells is an eligible cell."""
    overlaps = overlap_table(labels, gt)
    if len(overlaps) == 0:
        return np.zeros(0, dtype="int64")
    best = overlaps.sort_values("overlap", ascending=False).drop_duplicates("label")
    return best.loc[best["cell"].isin(eligible), "label"].values.astype("int64")


def animal_means(values, animals):
    return pd.Series(np.asarray(values, dtype="float64")).groupby(np.asarray(animals)).mean().dropna()


def mean_ci(per_animal, seed=0):
    """The mean over the animals and its 95% CI from resampling the animals (NaN below MIN_ANIMALS_CI)."""
    per_animal = np.asarray(per_animal, dtype="float64")
    if len(per_animal) < MIN_ANIMALS_CI:
        return per_animal.mean() if len(per_animal) else np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    estimates = per_animal[rng.integers(len(per_animal), size=(N_BOOTSTRAP, len(per_animal)))].mean(axis=1)
    low, high = np.percentile(estimates, [2.5, 97.5])
    return per_animal.mean(), low, high


def animal_bias(per_crop):
    """The signed relative count error per animal: sum(output) / sum(reference) - 1 over its crops."""
    sums = per_crop.groupby("animal")[["n_out_interval", "n_ref"]].sum()
    sums = sums[sums["n_ref"] > 0]
    return sums["n_out_interval"] / sums["n_ref"] - 1


def summarize(per_crop, strata=("origin", "species", "model_version", "in_sample")):
    """The endpoints per set and stratum: the mean over the animals with a 95% CI from resampling the animals.

    'bias' is the signed relative count error per animal, 'local_count' the absolute count error per 10
    reference cells, 'merges' and 'splits' per 10 complete cells, 'synapse_error' the relative error of the mean
    synapses per IHC.
    """
    rows = []
    groups = [("all", "all", per_crop)]
    for stratum in strata:
        groups += [(stratum, str(value), group) for value, group in per_crop.groupby(stratum)]
    for stratum, value, group in groups:
        for (set_name, variant), scores in group.groupby(["set", "variant"]):
            animals = scores["animal"].values
            row = {"set": set_name, "variant": variant, "stratum": stratum, "value": value, "crops": len(scores),
                   "animals": scores["animal"].nunique(), "n_ref": scores["n_ref"].sum(),
                   "n_out_interval": scores["n_out_interval"].sum()}
            bias = animal_bias(scores)
            row.update(dict(zip(["bias", "bias_low", "bias_high"], mean_ci(bias.values))))
            row["abs_bias"] = bias.abs().mean()
            # Over all reference cells of the set: an animal with few cells has less weight than in 'bias'.
            row["bias_pooled"] = row["n_out_interval"] / row["n_ref"] - 1 if row["n_ref"] else np.nan
            per_complete = 10 / scores["n_complete"].replace(0, np.nan)
            measures = {"local_count": scores["local_count"], "f1": scores["f1"], "f1_75": scores["f1_75"],
                        "merges": scores["merges"] * per_complete, "splits": scores["splits"] * per_complete}
            if "synapse_error" in scores:
                measures["synapse_error"] = scores["synapse_error"]
                measures["abs_synapse_error"] = scores["synapse_error"].abs()
            for name, values in measures.items():
                row.update(dict(zip([name, f"{name}_low", f"{name}_high"],
                                    mean_ci(animal_means(values, animals).values))))
            tp, fp, fn = scores["tp"].sum(), scores["fp"].sum(), scores["fn"].sum()
            row["f1_pooled"] = 2 * tp / max(2 * tp + fp + fn, 1)
            for cause in ("model_miss", "row_filter", "merge", "split", "boundary"):
                row[f"fn_{cause}"] = scores[f"fn_{cause}"].sum()
            rows.append(row)
    return pd.DataFrame(rows)


def paired_delta(variant, comparator, column, seed=0):
    """The paired delta of an endpoint between two variants: the decision helper of the frozen rules.

    Args:
        variant, comparator: The per-crop scores with the columns 'crop', 'animal' and `column`.
        column: The endpoint.

    Returns:
        The mean over the animals of the per-animal mean delta, its 95% CI from resampling the animals, and the
        two-sided p-value of the sign test over the animals with a non-zero delta.
    """
    merged = variant.merge(comparator, on=["crop", "animal"], suffixes=("", "_comparator"))
    delta = animal_means(merged[column] - merged[f"{column}_comparator"], merged["animal"])
    mean, low, high = mean_ci(delta.values, seed)
    nonzero = delta[delta != 0]
    p = binomtest(int((nonzero > 0).sum()), len(nonzero)).pvalue if len(nonzero) else 1.0
    return {"delta": mean, "delta_low": low, "delta_high": high, "animals": len(delta),
            "positive": int((nonzero > 0).sum()), "negative": int((nonzero < 0).sum()), "sign_test_p": p}


def stratum_deltas(variant, comparator, strata=("origin", "species", "model_version", "in_sample"),
                   endpoints=("local_count", "abs_bias")):
    """The paired deltas of the endpoints per stratum, checked against MARGIN (step 1; F1 and synapses step 2).

    Args:
        variant, comparator: The per-crop scores with 'crop', 'animal', 'n_ref', 'n_out_interval', the strata
            columns and the columns of the endpoints: 'local_count', 'f1', 'synapse_error'.
        endpoints: The endpoints of MARGIN to check: 'local_count', 'abs_bias', 'f1', 'abs_synapse_error'.

    Returns:
        One row per stratum value: the paired delta of each endpoint (`paired_delta`, prefix '<endpoint>_'; the
        change of the absolute bias per animal for 'abs_bias', as 'abs_bias_delta'), and 'exceeds' if a delta is
        worse than the margin. F1 gets worse downwards, the other endpoints upwards. Only for the report, not
        for 'exceeds': the signed changes 'bias_delta' (mean over the animals) and 'synapse_error_delta'. A shift
        of one sign can leave the absolute errors unchanged.
    """
    variant, comparator = variant.copy(), comparator.copy()
    for table in (variant, comparator):
        if "synapse_error" in table:
            table["abs_synapse_error"] = table["synapse_error"].abs()
    groups = [("all", "all", variant)]
    for stratum in strata:
        groups += [(stratum, str(value), group) for value, group in variant.groupby(stratum)]
    rows = []
    for stratum, value, group in groups:
        other = comparator[comparator["crop"].isin(group["crop"])]
        row = {"stratum": stratum, "value": value, "crops": group["crop"].nunique()}
        exceeds = False
        for endpoint in endpoints:
            if endpoint == "abs_bias":
                bias = (animal_bias(group).abs() - animal_bias(other).abs()).dropna()
                delta = bias.mean() if len(bias) else np.nan
                row["abs_bias_delta"] = delta
            else:
                result = paired_delta(group.dropna(subset=[endpoint]), other.dropna(subset=[endpoint]), endpoint)
                row.update({f"{endpoint}_{key}": item for key, item in result.items()})
                delta = result["delta"]
            worse = delta < MARGIN[endpoint] if endpoint == "f1" else delta > MARGIN[endpoint]
            exceeds |= bool(worse)
        bias = (animal_bias(group) - animal_bias(other)).dropna()
        row["bias_delta"] = bias.mean() if len(bias) else np.nan
        if "synapse_error" in group:
            row["synapse_error_delta"] = paired_delta(group.dropna(subset=["synapse_error"]),
                                                      other.dropna(subset=["synapse_error"]), "synapse_error")["delta"]
        row["exceeds"] = exceeds
        rows.append(row)
    return pd.DataFrame(rows)


def best_ious(labels, gt, cells):
    """The largest IoU of each annotated cell with an output label."""
    overlaps = overlap_table(labels, gt)
    return overlaps.groupby("cell")["iou"].max().reindex(cells).fillna(0.0).values
