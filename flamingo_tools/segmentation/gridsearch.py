"""Gridsearch for IHC distance-watershed segmentation parameters.

Predictions are computed once per image and kept in memory; the watershed
step is then swept over all combinations of ``center_distance_threshold``,
``boundary_distance_threshold``, and ``distance_smoothing``.  Per-image
results are written as JSON so that interrupted runs can be resumed cheaply.
A later run with more parameter values computes only the combinations that
the JSON file does not have.
"""
import itertools
import json
import os
from glob import glob

import imageio.v3 as imageio
import numpy as np
import pandas as pd
from elf.evaluation.dice import symmetric_best_dice_score
from elf.evaluation.matching import matching
from tqdm import tqdm

from flamingo_tools.segmentation.unet_prediction import distance_watershed_implementation, prediction_impl

DEFAULT_GRID_SEARCH_VALUES = {
    "center_distance_threshold": [0.4, 0.5, 0.6, 0.7],
    "boundary_distance_threshold": [0.4, 0.5, 0.6, 0.7],
    "distance_smoothing": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
}

_ANNOTATION_SUFFIX = "_annotations"
# Parameter values are compared after rounding to this number of decimals.
_DECIMALS = 6


def _find_image_label_pairs(val_dir, annotation_suffix=_ANNOTATION_SUFFIX):
    """Return sorted list of (image_path, label_path) TIF pairs from *val_dir*."""
    all_tifs = sorted(glob(os.path.join(val_dir, "*.tif")))
    pairs = []
    for path in all_tifs:
        stem = os.path.splitext(os.path.basename(path))[0]
        if stem.endswith(annotation_suffix):
            continue
        label_path = os.path.join(val_dir, stem + annotation_suffix + ".tif")
        if os.path.exists(label_path):
            pairs.append((path, label_path))
    return pairs


def _has_objects(label_path):
    """Return True if the annotation at *label_path* holds at least one object."""
    return bool(imageio.imread(label_path).any())


def _combination_key(values):
    return tuple(round(float(value), _DECIMALS) for value in values)


def grid_edges(table, combination):
    """A note for each parameter whose value in *combination* is at an edge of the searched values.

    The edge is taken along one parameter, with the other parameters fixed at their values in
    *combination*. Thus a grid that is the union of several searches (for example one block of
    center thresholds per job) has an edge where a search stopped, and not only at the global
    minimum or maximum. An optimum at an edge means that the true optimum can lie outside the grid.

    Args:
        table: The search results, one row per combination (and image), with a column per parameter.
        combination: Parameter name -> value, for example the best combination.

    Returns:
        The notes, for example ``["center_distance_threshold at grid minimum"]``.
    """
    notes = []
    for name in combination:
        selected = np.ones(len(table), dtype=bool)
        for other, value in combination.items():
            if other != name:
                selected &= np.isclose(table[other].to_numpy(dtype=float), value)
        values = np.unique(np.round(table.loc[selected, name].to_numpy(dtype=float), _DECIMALS))
        if len(values) < 2:
            continue
        if np.isclose(combination[name], values[0]):
            notes.append(f"{name} at grid minimum")
        elif np.isclose(combination[name], values[-1]):
            notes.append(f"{name} at grid maximum")
    return notes


def gridsearch_watershed_params(
    val_dir,
    model_path,
    result_dir=None,
    annotation_suffix=_ANNOTATION_SUFFIX,
    grid_search_values=None,
    block_shape=None,
    halo=None,
    min_size=0,
    fg_threshold=0.5,
):
    """Find watershed parameters that maximise symmetric best-Dice on a validation set.

    For each TIF image in *val_dir* (paired with ``<stem>_annotations.tif``),
    the model prediction is computed once and held in memory.  The watershed is
    then applied for every combination of gridsearch parameters, scored with
    :func:`elf.evaluation.dice.symmetric_best_dice_score`, and the result is
    written to ``<result_dir>/<image_stem>.json``.  An existing JSON file is
    re-used: only the combinations that it does not have are computed and
    added. Thus an interrupted search resumes, and a search with more
    parameter values computes only the new combinations. The JSON file does
    not record ``fg_threshold``, ``min_size`` or the model: use one result
    folder for one model and one setting.

    Each record also holds ``f1``, the instance F1 score at IoU 0.5
    (:func:`elf.evaluation.matching.matching`), for an analysis of the object
    count. Records of older searches have no ``f1``. The best combination is
    chosen by ``dice`` among the requested combinations only. A warning is
    printed for each parameter whose best value is at an edge of the grid (see
    :func:`grid_edges`).

    An image whose annotation has no object is skipped. The symmetric best-Dice
    of such an image is 0 for every segmentation, so it only lowers the mean
    of every parameter combination by the same amount.

    Args:
        val_dir: Directory containing TIF image / annotation pairs.
        model_path: Path to the model checkpoint or exported model file.
        result_dir: Directory for per-image JSON result files.  No files are
            written when ``None``.
        annotation_suffix: Suffix that distinguishes label files from image
            files (default ``"_annotations"``).
        grid_search_values: Dict mapping parameter names to lists of values to
            sweep.  Defaults to :data:`DEFAULT_GRID_SEARCH_VALUES`.
        block_shape: Block shape for tiled prediction (auto-detected when None).
        halo: Halo for tiled prediction (auto-detected when None).
        min_size: Minimum object size passed to the watershed (default 0).
        fg_threshold: Foreground threshold for the watershed mask.

    Returns:
        Tuple ``(best_params, best_score)`` where *best_params* is a dict of
        parameter names to values and *best_score* is the mean
        symmetric-best-Dice across the validation images with annotated objects.
    """
    if grid_search_values is None:
        grid_search_values = DEFAULT_GRID_SEARCH_VALUES

    if result_dir is not None:
        os.makedirs(result_dir, exist_ok=True)

    pairs = _find_image_label_pairs(val_dir, annotation_suffix)
    if not pairs:
        raise ValueError(f"No image/label TIF pairs found in {val_dir!r} (annotation suffix: {annotation_suffix!r})")

    param_names = list(grid_search_values.keys())
    combos = list(itertools.product(*[grid_search_values[k] for k in param_names]))
    print(
        f"Gridsearch: {len(combos)} parameter combinations x {len(pairs)} images "
        f"= {len(combos) * len(pairs)} evaluations"
    )

    # records: list of dicts {param_key_0: v0, ..., "dice": score} per image per combo
    all_records = []
    skipped = []

    for image_path, label_path in pairs:
        image_stem = os.path.splitext(os.path.basename(image_path))[0]
        if not _has_objects(label_path):
            skipped.append(image_stem)
            continue

        records = []
        cache_path = None if result_dir is None else os.path.join(result_dir, f"{image_stem}.json")
        if cache_path is not None and os.path.exists(cache_path):
            with open(cache_path) as fh:
                records = json.load(fh)
        done = {_combination_key(record[k] for k in param_names) for record in records}
        missing = [combo for combo in combos if _combination_key(combo) not in done]

        if missing:
            print(f"\n{image_stem}: {len(missing)} of {len(combos)} combinations to compute, running prediction ...")
            _, prediction = prediction_impl(
                image_path, None, None, model_path,
                scale=None, block_shape=block_shape, halo=halo,
                apply_postprocessing=False, output_channels=3,
            )
            gt = imageio.imread(label_path)
            for combo in tqdm(missing, desc=f"  {image_stem} sweep"):
                params = dict(zip(param_names, combo))
                seg = distance_watershed_implementation(
                    prediction,
                    output_folder=None,
                    min_size=min_size,
                    fg_threshold=fg_threshold,
                    **params,
                )
                score = symmetric_best_dice_score(seg, gt)
                f1 = matching(seg, gt, threshold=0.5)["f1"]
                records.append({**params, "dice": float(score), "f1": float(f1)})
            if cache_path is not None:
                # The temporary file keeps a killed job from leaving a truncated JSON file.
                with open(cache_path + ".tmp", "w") as fh:
                    json.dump(records, fh, indent=2)
                os.replace(cache_path + ".tmp", cache_path)
        else:
            print(f"  {image_stem}: all {len(combos)} combinations are in {cache_path}")

        requested = {_combination_key(combo) for combo in combos}
        all_records.extend(
            record for record in records if _combination_key(record[k] for k in param_names) in requested
        )

    if skipped:
        print(f"Skipped {len(skipped)} image(s) without annotated objects: {', '.join(skipped)}")
    if not all_records:
        raise ValueError(f"No image in {val_dir!r} has annotated objects.")

    # Average dice over images for each parameter combination.
    combo_totals = {}
    combo_counts = {}
    for record in all_records:
        key = tuple(record[k] for k in param_names)
        combo_totals[key] = combo_totals.get(key, 0.0) + record["dice"]
        combo_counts[key] = combo_counts.get(key, 0) + 1

    best_key = max(combo_totals, key=lambda k: combo_totals[k] / combo_counts[k])
    best_params = dict(zip(param_names, best_key))
    best_score = combo_totals[best_key] / combo_counts[best_key]

    print(f"\nBest parameters: {best_params}")
    print(f"Mean symmetric best-Dice: {best_score:.4f}")
    for note in grid_edges(pd.DataFrame(all_records), best_params):
        print(f"Warning: {note}. Search beyond this value; the result folder keeps the computed combinations.")
    return best_params, float(best_score)


def load_gridsearch_results(result_dir, val_dir, annotation_suffix=_ANNOTATION_SUFFIX):
    """Load the per-image results of :func:`gridsearch_watershed_params`.

    The images of *val_dir* select the result files. The rule for images without
    annotated objects is the same as in the gridsearch: they are left out.

    Args:
        result_dir: Directory with the per-image JSON result files.
        val_dir: The validation directory of the gridsearch.
        annotation_suffix: Suffix distinguishing label files from image files.

    Returns:
        A table with one row per image and parameter combination, with the
        columns ``crop`` (the image stem), the parameter names and ``dice``.

    Raises:
        FileNotFoundError: If an image with annotated objects has no result file,
            for example after an interrupted gridsearch.
    """
    rows, missing = [], []
    for image_path, label_path in _find_image_label_pairs(val_dir, annotation_suffix):
        image_stem = os.path.splitext(os.path.basename(image_path))[0]
        if not _has_objects(label_path):
            continue
        result_path = os.path.join(result_dir, f"{image_stem}.json")
        if not os.path.exists(result_path):
            missing.append(image_stem)
            continue
        with open(result_path) as fh:
            rows.extend({"crop": image_stem, **record} for record in json.load(fh))
    if missing:
        raise FileNotFoundError(f"{result_dir!r} has no result for {len(missing)} image(s): {', '.join(missing)}")
    if not rows:
        raise ValueError(f"No image in {val_dir!r} has annotated objects.")
    return pd.DataFrame(rows)


def get_or_compute_best_params(
    model_path,
    val_dir,
    annotation_suffix=_ANNOTATION_SUFFIX,
    grid_search_values=None,
    params_path=None,
    **gridsearch_kwargs,
):
    """Return the cached best watershed parameters for *model_path*, running gridsearch if needed.

    The result is stored in *params_path*. Subsequent calls skip the gridsearch
    and return the cached values immediately.

    Args:
        model_path: Path to the model file.
        val_dir: Directory containing TIF image / annotation pairs.
        annotation_suffix: Suffix distinguishing label files from image files.
        grid_search_values: Parameter sweep dict forwarded to :func:`gridsearch_watershed_params`.
        params_path: The JSON file of the best parameters. Default:
            ``<model_path_without_extension>_best_params.json`` next to the model.
            The slurm-workflows deployment reads this default file of a model
            folder (``best_best_params.json`` for ``best.pt``). Give another
            path to search a model on another validation set.
        **gridsearch_kwargs: Additional keyword arguments forwarded to
            :func:`gridsearch_watershed_params` (e.g. ``block_shape``, ``halo``, ``min_size``).

    Returns:
        Tuple ``(best_params, best_score)``.
    """
    cache_path = os.path.splitext(model_path)[0] + "_best_params.json" if params_path is None else params_path

    if os.path.exists(cache_path):
        with open(cache_path) as fh:
            data = json.load(fh)
        print(f"Loaded cached best params from {cache_path}")
        return data["params"], data["score"]

    # Create the folder before the search, so that a long search does not fail at the end.
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    best_params, best_score = gridsearch_watershed_params(
        val_dir, model_path,
        annotation_suffix=annotation_suffix,
        grid_search_values=grid_search_values,
        **gridsearch_kwargs,
    )

    with open(cache_path, "w") as fh:
        json.dump({"params": best_params, "score": best_score}, fh, indent=2)
    print(f"Best params saved to {cache_path}")
    return best_params, best_score
