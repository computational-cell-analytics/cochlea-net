"""Gridsearch for IHC distance-watershed segmentation parameters.

Predictions are computed once per image and kept in memory; the watershed
step is then swept over all combinations of ``center_distance_threshold``,
``boundary_distance_threshold``, and ``distance_smoothing``.  Per-image
results are written as JSON so that interrupted runs can be resumed cheaply.
A later run with more parameter values computes only the combinations that
the JSON file does not have. Each record names the ``min_size`` and
``fg_threshold`` of its search, so that results of different settings are
never mixed.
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

# The IHC grid of 2026-12-13 (288 combinations), validated on the 19 IHC_v12 val crops with min_size 1000: the best
# combinations of IHC_v11 and of the v11 and v12 ensembles are inside it. The step 0.05 resolves the narrow
# optimum of the boundary threshold. Center 0.1 and 0.15 gave a Dice of 0.73 or less for all 3 models, so 0.2 is
# the lower guard; boundary 0.4 and smoothing below 0.6 were never best in the earlier grids.
DEFAULT_GRID_SEARCH_VALUES = {
    "center_distance_threshold": [0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7],
    "boundary_distance_threshold": [0.5, 0.55, 0.6, 0.65, 0.7, 0.8],
    "distance_smoothing": [0.6, 0.8, 1.0, 1.25, 1.5, 2.0],
}

PARAMETERS = tuple(DEFAULT_GRID_SEARCH_VALUES)
# The min_size of the production IHC segment jobs. The search scores the segmentation that production writes.
DEFAULT_MIN_SIZE = 1000
DEFAULT_FG_THRESHOLD = 0.5
# The setting of all searches before 2026-12-13. Their records do not name it.
_LEGACY_SETTING = {"min_size": 0, "fg_threshold": 0.5}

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


def _setting(min_size, fg_threshold):
    return {"min_size": int(min_size), "fg_threshold": round(float(fg_threshold), _DECIMALS)}


def _record_setting(record):
    return _setting(*(record.get(key, value) for key, value in _LEGACY_SETTING.items()))


def search_setting(table):
    """The ``min_size`` and ``fg_threshold`` of the searches in a result table.

    A table without these columns comes from searches before 2026-12-13 (min_size 0, fg_threshold 0.5).

    Args:
        table: Search results, for example of :func:`load_gridsearch_results`.

    Returns:
        The setting, for example ``{"min_size": 1000, "fg_threshold": 0.5}``.

    Raises:
        ValueError: If the rows come from searches with different settings.
    """
    columns = {key: table[key] if key in table else pd.Series(value, index=table.index)
               for key, value in _LEGACY_SETTING.items()}
    settings = {tuple(_setting(*values).values()) for values in zip(*columns.values())}
    if len(settings) != 1:
        raise ValueError(f"The results come from {len(settings)} search settings (min_size, fg_threshold): "
                         f"{sorted(settings)}. Compare only results of one setting.")
    return dict(zip(_LEGACY_SETTING, settings.pop()))


def best_combination(table, parameters=PARAMETERS):
    """The parameter combination with the highest mean Dice over the images of a result table, and that mean.

    Args:
        table: Search results with a column per parameter and ``dice``, one row per combination and image.
        parameters: The parameter columns.

    Returns:
        Tuple ``(combination, mean_dice)``.
    """
    means = table.groupby(list(parameters))["dice"].mean()
    best = means.idxmax()
    best = best if isinstance(best, tuple) else (best,)
    return {name: float(value) for name, value in zip(parameters, best)}, float(means.max())


def scores_at(table, combination):
    """The Dice per image (column ``crop``) at one parameter combination."""
    selected = np.logical_and.reduce([np.isclose(table[name], value) for name, value in combination.items()])
    scores = table[selected].set_index("crop")["dice"]
    if scores.empty:
        raise ValueError(f"The combination {combination} is not in the grid.")
    if scores.index.has_duplicates:
        raise ValueError(f"The combination {combination} occurs more than once for a crop.")
    return scores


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
    min_size=DEFAULT_MIN_SIZE,
    fg_threshold=DEFAULT_FG_THRESHOLD,
):
    """Find watershed parameters that maximise symmetric best-Dice on a validation set.

    For each TIF image in *val_dir* (paired with ``<stem>_annotations.tif``),
    the model prediction is computed once and held in memory.  The watershed is
    then applied for every combination of gridsearch parameters, scored with
    :func:`elf.evaluation.dice.symmetric_best_dice_score`, and the result is
    written to ``<result_dir>/<image_stem>.json``.  An existing JSON file is
    re-used: only the combinations that it does not have are computed and
    added. Thus an interrupted search resumes, and a search with more
    parameter values computes only the new combinations. Each record names
    ``min_size`` and ``fg_threshold``; a JSON file of another setting raises a
    ``ValueError``. The JSON file does not record the model: use one result
    folder for one model.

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
        min_size: Minimum object size passed to the watershed. The default is the
            min_size of the production IHC segment jobs.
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

    setting = _setting(min_size, fg_threshold)
    requested = {_combination_key(combo) for combo in combos}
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
            other = {tuple(_record_setting(record).items()) for record in records} - {tuple(setting.items())}
            if other:
                raise ValueError(f"{cache_path} holds results of another setting {[dict(s) for s in other]}, not "
                                 f"{setting}. Use another result folder.")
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
                records.append({**params, **setting, "dice": float(score), "f1": float(f1)})
            if cache_path is not None:
                # The temporary file keeps a killed job from leaving a truncated JSON file.
                with open(cache_path + ".tmp", "w") as fh:
                    json.dump(records, fh, indent=2)
                os.replace(cache_path + ".tmp", cache_path)
        else:
            print(f"  {image_stem}: all {len(combos)} combinations are in {cache_path}")

        all_records.extend(
            record for record in records if _combination_key(record[k] for k in param_names) in requested
        )

    if skipped:
        print(f"Skipped {len(skipped)} image(s) without annotated objects: {', '.join(skipped)}")
    if not all_records:
        raise ValueError(f"No image in {val_dir!r} has annotated objects.")

    table = pd.DataFrame(all_records)
    best_params, best_score = best_combination(table, param_names)

    print(f"\nBest parameters: {best_params}")
    print(f"Mean symmetric best-Dice: {best_score:.4f}")
    for note in grid_edges(table, best_params):
        print(f"Warning: {note}. Search beyond this value; the result folder keeps the computed combinations.")
    return best_params, best_score


def load_gridsearch_results(result_dir, val_dir, annotation_suffix=_ANNOTATION_SUFFIX):
    """Load the per-image results of :func:`gridsearch_watershed_params`.

    The images of *val_dir* select the result files. The rule for images without
    annotated objects is the same as in the gridsearch: they are left out.
    Records without ``min_size`` and ``fg_threshold`` get the setting of the
    searches before 2026-12-13 (0 and 0.5).

    Args:
        result_dir: Directory with the per-image JSON result files.
        val_dir: The validation directory of the gridsearch.
        annotation_suffix: Suffix distinguishing label files from image files.

    Returns:
        A table with one row per image and parameter combination, with the
        columns ``crop`` (the image stem), the parameter names, ``min_size``,
        ``fg_threshold``, ``dice`` and, for searches from 2026-12-13 on, ``f1``.

    Raises:
        FileNotFoundError: If an image with annotated objects has no result file,
            for example after an interrupted gridsearch.
        ValueError: If a combination is missing for some images: an extension of
            the folder stopped before all images. Run the search with the same
            values again to complete it. Also if the files come from different
            settings (:func:`search_setting`).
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
            rows.extend({"crop": image_stem, **_LEGACY_SETTING, **record} for record in json.load(fh))
    if missing:
        raise FileNotFoundError(f"{result_dir!r} has no result for {len(missing)} image(s): {', '.join(missing)}")
    if not rows:
        raise ValueError(f"No image in {val_dir!r} has annotated objects.")
    table = pd.DataFrame(rows)
    search_setting(table)
    parameters = [name for name in PARAMETERS if name in table]
    images = table.groupby([table[name].round(_DECIMALS) for name in parameters])["crop"].nunique()
    incomplete = images[images < table["crop"].nunique()]
    if len(incomplete):
        raise ValueError(f"{result_dir!r}: {len(incomplete)} parameter combinations have results for only some images, "
                         f"for example {dict(zip(parameters, incomplete.index[0]))}. An extension of the folder "
                         f"stopped; run the search with the same values again to complete it.")
    return table


def get_or_compute_best_params(
    model_path,
    val_dir,
    annotation_suffix=_ANNOTATION_SUFFIX,
    grid_search_values=None,
    params_path=None,
    min_size=DEFAULT_MIN_SIZE,
    fg_threshold=DEFAULT_FG_THRESHOLD,
    **gridsearch_kwargs,
):
    """Return the cached best watershed parameters for *model_path*, running gridsearch if needed.

    The result is stored in *params_path*, with the grid, ``min_size`` and
    ``fg_threshold`` of the search. A later call with the same search returns
    the stored values without a search. A call with another search raises a
    ``ValueError``, so that a stored best is never taken for another grid. A
    file without the stored search (before 2026-12-13) is returned as it is.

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
        min_size: Forwarded to :func:`gridsearch_watershed_params`.
        fg_threshold: Forwarded to :func:`gridsearch_watershed_params`.
        **gridsearch_kwargs: Additional keyword arguments forwarded to
            :func:`gridsearch_watershed_params` (e.g. ``block_shape``, ``halo``, ``result_dir``).

    Returns:
        Tuple ``(best_params, best_score)``.
    """
    cache_path = os.path.splitext(model_path)[0] + "_best_params.json" if params_path is None else params_path
    if grid_search_values is None:
        grid_search_values = DEFAULT_GRID_SEARCH_VALUES
    search = {"grid_search_values": {name: [round(float(value), _DECIMALS) for value in values]
                                     for name, values in grid_search_values.items()},
              **_setting(min_size, fg_threshold)}

    if os.path.exists(cache_path):
        with open(cache_path) as fh:
            data = json.load(fh)
        stored = {key: data[key] for key in search if key in data}
        if stored and stored != {key: search[key] for key in stored}:
            raise ValueError(f"{cache_path} holds the best parameters of another search: {stored}. Requested: "
                             f"{search}. Pass another params file.")
        print(f"Loaded cached best params from {cache_path}")
        return data["params"], data["score"]

    # Create the folder before the search, so that a long search does not fail at the end.
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    best_params, best_score = gridsearch_watershed_params(
        val_dir, model_path,
        annotation_suffix=annotation_suffix,
        grid_search_values=grid_search_values,
        min_size=min_size,
        fg_threshold=fg_threshold,
        **gridsearch_kwargs,
    )

    with open(cache_path, "w") as fh:
        json.dump({"params": best_params, "score": best_score, **search}, fh, indent=2)
    print(f"Best params saved to {cache_path}")
    return best_params, best_score
