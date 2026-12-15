"""Pure helpers of model_comparison.py: gridsearch tables, instance matching between models, count classes and the
error events of a row.

The module imports no S3 or script code, so that the unit tests stay small.
"""
import itertools
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

# best_combination, leave_one_group_out and scores_at are re-exported for model_comparison.py.
from flamingo_tools.segmentation.gridsearch import (  # noqa: F401
    PARAMETERS, best_combination, leave_one_group_out, load_gridsearch_results, scores_at, search_setting,
)
from flamingo_tools.validation import match_detections

ANCHORS = ["anchor_x", "anchor_y", "anchor_z"]
# Two instances of two models are the same cell if their anchors are within MATCH_DISTANCE um and their size ratio
# is in SIZE_RATIO: the rule of a correct object in the GT crops (memory of the row quality work, 2026-10-29).
MATCH_DISTANCE = 3.0
SIZE_RATIO = (0.75, 4.0 / 3.0)
COUNT_CLASSES = ("row", "near", "near_small", "far", "far_small")


# Gridsearch tables.

def combination_keys(table):
    """The parameter combination of each row as a tuple of values rounded to 3 decimals."""
    return [tuple(values) for values in np.round(table[list(PARAMETERS)].to_numpy(dtype=float), 3)]


def load_results(folders, val_dir):
    """The gridsearch results of one model from one or more result folders, for example one per job.

    A combination that occurs in more than one folder is kept once. Each column takes its first value that is not
    missing, in folder order: the Dice of the first folder, and the F1 of a later folder if an older search of the
    first folder has no F1. The largest Dice difference of the repeats is printed: it shows how well a search
    reproduces. All folders must come from one search setting (`search_setting`): a merge of min_size 0 and 1000
    raises a ValueError.

    Args:
        folders: The result folders of `gridsearch_ihc.py -o`.
        val_dir: The validation folder of the searches.

    Returns:
        The table of `load_gridsearch_results` over all folders.
    """
    table = pd.concat([load_gridsearch_results(folder, val_dir) for folder in folders], ignore_index=True)
    search_setting(table)
    keys = pd.DataFrame(combination_keys(table), columns=[f"_{name}" for name in PARAMETERS])
    keys["_crop"] = table["crop"].to_numpy()
    key_columns = list(keys.columns)
    table = pd.concat([table, keys], axis=1)
    repeated = table.duplicated(key_columns, keep=False)
    if repeated.any():
        spread = table[repeated].groupby(key_columns)["dice"].agg(np.ptp)
        print(f"{len(folders)} folders: {int(table.duplicated(key_columns).sum())} repeated results, largest Dice "
              f"difference {spread.max():.2g}.")
    merged = table.groupby(key_columns, sort=False).first().reset_index(drop=True)
    return merged[[column for column in merged if not column.startswith("_")]]


def shared_grid(tables):
    """Keep only the parameter combinations that every table has.

    Args:
        tables: Model name -> gridsearch table with the PARAMETERS columns, 'crop' and 'dice'.

    Returns:
        The filtered tables and the number of shared combinations.

    Raises:
        ValueError: If the tables have no combination in common, or if they come from different search settings.
    """
    settings = {name: search_setting(table) for name, table in tables.items()}
    if len({tuple(setting.items()) for setting in settings.values()}) > 1:
        raise ValueError(f"The models come from different search settings: {settings}.")
    keys = {name: combination_keys(table) for name, table in tables.items()}
    shared = set.intersection(*(set(values) for values in keys.values()))
    if not shared:
        raise ValueError("The gridsearch tables have no parameter combination in common.")
    filtered = {}
    for name, table in tables.items():
        keep = np.array([key in shared for key in keys[name]])
        filtered[name] = table[keep].reset_index(drop=True)
    return filtered, len(shared)


def subgrid(table, values):
    """The rows of a gridsearch table whose parameters take only the given values.

    Args:
        table: Gridsearch table with the PARAMETERS columns.
        values: Parameter name -> allowed values. A parameter that is not named keeps all its values.

    Returns:
        The selected rows (an empty table if the grid has none of the values).
    """
    unknown = set(values) - set(PARAMETERS)
    if unknown:
        raise ValueError(f"Unknown parameters {sorted(unknown)}; expected names of {PARAMETERS}.")
    keep = np.ones(len(table), dtype=bool)
    for name, allowed in values.items():
        keep &= np.isin(np.round(table[name].to_numpy(dtype=float), 3), np.round(np.asarray(allowed, dtype=float), 3))
    return table[keep]


def values_at(table, chosen, column):
    """The value of `column` for each crop at the combination chosen for this crop.

    Args:
        table: Gridsearch table of one model ('crop', PARAMETERS and `column`).
        chosen: One row per crop (index) with the PARAMETERS columns, for example the result of `loao_scores`.
        column: The column to read, for example 'f1'.

    Returns:
        The values per crop; NaN if the table does not have the combination for the crop.
    """
    values = {}
    for crop, row in chosen.iterrows():
        selected = (table["crop"] == crop).to_numpy() & np.logical_and.reduce(
            [np.isclose(table[name], row[name]) for name in PARAMETERS])
        values[crop] = float(table.loc[selected, column].iloc[0]) if selected.any() else np.nan
    return pd.Series(values, name=column)


def loao_scores(table, animals):
    """The Dice of each crop at the combination that the crops of the other animals select.

    The own best combination of a model is chosen on the same crops that score it, which makes its mean
    optimistic. Here the combination for the crops of one animal comes from the crops of all other animals
    (`leave_one_group_out` with the animals as groups).

    Args:
        table: Gridsearch table of one model ('crop', PARAMETERS, 'dice'; optional 'f1').
        animals: Crop name -> animal.

    Returns:
        One row per crop with 'animal', 'dice' (and 'f1') and the chosen combination.
    """
    return leave_one_group_out(table, animals).rename(columns={"group": "animal"})


def split_train_crops(path):
    """The crop names of the training images in a split file of the training script.

    The file has the form {"train": {"images": [...], "labels": [...]}, "val": {...}}. A name is the file stem.
    """
    with open(path) as f:
        split = json.load(f)
    return {os.path.splitext(os.path.basename(image))[0] for image in split["train"]["images"]}


# Instances of two models.

def match_points(a, b, max_distance):
    """One-to-one matches of two point sets (N x 3 and M x 3, um) within `max_distance`: the row positions."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) == 0 or len(b) == 0:
        return np.empty(0, int), np.empty(0, int)
    index_a, index_b, _, _ = match_detections(a, b, max_distance)
    return index_a, index_b


def match_instances(a, b, max_distance=MATCH_DISTANCE, size_ratio=SIZE_RATIO):
    """One-to-one matches of the instances of two tables: anchors within `max_distance`, size ratio in range.

    Args:
        a, b: Tables with ANCHORS (um) and 'n_pixels'.
        max_distance: The maximal anchor distance in um.
        size_ratio: The range of n_pixels(b) / n_pixels(a) of a match.

    Returns:
        The matched row positions in a and in b.
    """
    index_a, index_b = match_points(a[ANCHORS], b[ANCHORS], max_distance)
    ratio = b["n_pixels"].to_numpy(float)[index_b] / a["n_pixels"].to_numpy(float)[index_a]
    keep = (ratio >= size_ratio[0]) & (ratio <= size_ratio[1])
    return index_a[keep], index_b[keep]


def agreement(a, b, **kwargs):
    """The agreement of two instance sets: 2 x matches / (n_a + n_b), 1.0 for identical sets."""
    if len(a) + len(b) == 0:
        return np.nan
    index_a, _ = match_instances(a, b, **kwargs)
    return 2 * len(index_a) / (len(a) + len(b))


def count_classes(table, row_ids, path, max_distance, min_size):
    """The count class of each instance of a segmentation table.

    Classes: 'row' (an instance of the row), 'near' / 'near_small' (other instances within `max_distance` um of the
    row path, with at least / less than `min_size` pixels) and 'far' / 'far_small' (the other instances). A 'near'
    instance is an 'extra' of `ihc_row_quality`.

    Args:
        table: The segmentation table with 'label_id', ANCHORS and 'n_pixels'.
        row_ids: The label ids of the row.
        path: The row path in um, (x, y, z) order.
        max_distance: The distance limit to the path in um.
        min_size: The size limit in pixels.

    Returns:
        The class and the distance to the path of each instance, in table order.
    """
    distance, _ = cKDTree(path).query(table[ANCHORS].to_numpy(float))
    in_row = table["label_id"].astype("int64").isin(np.asarray(row_ids, dtype="int64")).to_numpy()
    large = table["n_pixels"].to_numpy() >= min_size
    near = distance <= max_distance
    classes = np.select([in_row, near & large, near, large], ["row", "near", "near_small", "far"], "far_small")
    return pd.DataFrame({"class": classes, "distance": distance}, index=table.index)


# Two fragments are the halves of one split cell if they are neighbours along the row path, at most
# SPLIT_PAIR_DISTANCE um apart, and their summed relative size is a normal size (the size range of the pp1 screen).
SPLIT_PAIR_DISTANCE = 12.0
SPLIT_SIZE_SUM = (0.58, 1.42)


def error_events(row):
    """The segmentation errors of a row, from the classes of `ihc_row_quality`.

    The screen flags both halves of a split cell, but only one instance for a merge of two cells. The error count
    removes this double count:
    - A 'merged' instance counts n_cells - 1 errors, at least 1.
    - Two neighbouring 'fragment' instances (along the path, see SPLIT_PAIR_DISTANCE and SPLIT_SIZE_SUM) count 1
      split. Each fragment is in one pair at most.
    - Each other fragment counts 1 error.

    Args:
        row: The row instances (class not 'extra') with 'class', 's', 'n_rel' and 'n_cells'.

    Returns:
        Dict with 'merged', 'merge_errors', 'fragments', 'split_events', 'single_fragments' and 'error_events'.
    """
    merged = row[row["class"] == "merged"]
    fragments = row[row["class"] == "fragment"].sort_values("s", kind="stable")
    s, n_rel = fragments["s"].to_numpy(float), fragments["n_rel"].to_numpy(float)
    used = np.zeros(len(fragments), dtype=bool)
    splits = 0
    for i in range(len(fragments) - 1):
        j = i + 1
        if used[i] or used[j] or s[j] - s[i] > SPLIT_PAIR_DISTANCE:
            continue
        if SPLIT_SIZE_SUM[0] <= n_rel[i] + n_rel[j] <= SPLIT_SIZE_SUM[1]:
            used[i] = used[j] = True
            splits += 1
    merge_errors = int((merged["n_cells"] - 1).clip(lower=1).sum())
    single = int((~used).sum())
    return {"merged": len(merged), "merge_errors": merge_errors, "fragments": len(fragments), "split_events": splits,
            "single_fragments": single, "error_events": merge_errors + splits + single}


def parse_combination(name):
    """The combination (center, boundary, smoothing) of a sweep folder 'c<center>_b<boundary>_s<smoothing>'."""
    match = re.fullmatch(r"c([0-9.]+)_b([0-9.]+)_s([0-9.]+)", name)
    if match is None:
        raise ValueError(f"{name!r} is not a combination name 'c<center>_b<boundary>_s<smoothing>'.")
    return tuple(float(value) for value in match.groups())


def mean_subset_range(values, size):
    """The mean range (max - min) over all subsets of `size` values. It compares groups with different sizes."""
    values = np.asarray(values, dtype=float)
    if len(values) < size:
        raise ValueError(f"{len(values)} values, fewer than the subset size {size}.")
    return float(np.mean([np.ptp(subset) for subset in itertools.combinations(values, size)]))


# Annotation suspects.

def suspect_cells(cells, judges, min_judges=2):
    """The annotated cells that every judge model misses (best IoU <= 0.5).

    Args:
        cells: One row per model, crop and annotated cell, with 'model', 'crop', 'cell', 'matched' and 'cause'.
        judges: The models that did not train on the crop.
        min_judges: A cell needs this many judges with a result.

    Returns:
        One row per crop and cell with the number of judges, of misses, the most common cause and 'suspect'.
    """
    selected = cells[cells["model"].isin(judges)]
    rows = []
    for (crop, cell), group in selected.groupby(["crop", "cell"], sort=True):
        misses = group[~group["matched"]]
        causes = misses["cause"].value_counts()
        rows.append({"crop": crop, "cell": cell, "judges": len(group), "misses": len(misses),
                     "cause": causes.index[0] if len(causes) else None,
                     "same_cause": int(causes.iloc[0]) if len(causes) else 0})
    table = pd.DataFrame(rows, columns=["crop", "cell", "judges", "misses", "cause", "same_cause"])
    table["suspect"] = (table["judges"] >= min_judges) & (table["misses"] == table["judges"])
    return table
