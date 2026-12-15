"""Gridsearch for IHC distance-watershed segmentation parameters.

Predictions are computed once per image and kept in memory; the watershed
step is then swept over all combinations of ``center_distance_threshold``,
``boundary_distance_threshold``, and ``distance_smoothing``.  Per-image
results are written as JSON so that interrupted runs can be resumed cheaply.
A later run with more parameter values computes only the combinations that
the JSON file does not have. Each record names the ``min_size`` and
``fg_threshold`` of its search, so that results of different settings are
never mixed.

The best mean over the images can come from a few images with a sharp
optimum. With the source of each image, :func:`select_combination` takes the
best combination only if it beats a reference combination on new sources.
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
from scipy import stats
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

# The reference of the selection (select_combination): the IHC watershed default of the slurm-workflows deployment.
# On the IHC_v12 val crops, the best combination of IHC_v12-ens beat it on 1 of 3 new sources (2026-12-14).
DEFAULT_REFERENCE = {"center_distance_threshold": 0.5, "boundary_distance_threshold": 0.6, "distance_smoothing": 0.6}
# The plateau of a source: the combinations within this mean Dice of its best.
PLATEAU_DELTA = 0.005

_ANNOTATION_SUFFIX = "_annotations"
# The animal resamples of the bootstrap intervals.
N_BOOTSTRAP = 2000
# The keys of a params file that a selection against a reference adds to the search.
_SELECTION_KEYS = ("reference", "sources")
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


def leave_one_group_out(table, groups, parameters=PARAMETERS):
    """The scores of each image at the combination that the images of the other groups select.

    The best combination of a search is chosen on the images that score it, so its mean is optimistic. Here the
    combination for the images of one group comes from the images of all other groups (:func:`best_combination`).
    With animals as groups, the result estimates the transfer to a new animal of the same sources. With sources
    (for example the protocol or the annotation set) as groups, it estimates the transfer to a source that the search
    did not see.

    Args:
        table: Search results with 'crop', a column per parameter, 'dice' and optionally 'f1'.
        groups: Image name ('crop') -> group.
        parameters: The parameter columns.

    Returns:
        One row per image (index 'crop'), in sorted order, with 'group', the chosen combination, and 'dice' (and
        'f1') at this combination.

    Raises:
        ValueError: If an image has no group, if there is only one group, or if a held-out image does not have the
            chosen combination exactly once.
    """
    crops = pd.Series(sorted(table["crop"].unique()))
    crop_groups = crops.map(groups)
    if crop_groups.isna().any():
        raise ValueError(f"No group for the images {crops[crop_groups.isna()].tolist()}.")
    if crop_groups.nunique() < 2:
        raise ValueError("A leave-one-group-out choice needs at least two groups.")
    scores = [column for column in ("dice", "f1") if column in table]
    rows = []
    for group in sorted(crop_groups.unique()):
        held_out_crops = crops[crop_groups == group]
        held_out = table["crop"].isin(held_out_crops).to_numpy()
        combination, _ = best_combination(table[~held_out], parameters)
        selected = table[held_out & np.logical_and.reduce(
            [np.isclose(table[name], value) for name, value in combination.items()])]
        if sorted(selected["crop"]) != sorted(held_out_crops):
            raise ValueError(f"The images of group {group!r} need the combination {combination} exactly once.")
        rows += [{"crop": row["crop"], "group": group, **combination,
                  **{column: float(row[column]) for column in scores}} for _, row in selected.iterrows()]
    return pd.DataFrame(rows).set_index("crop").loc[crops]


def sign_flip_p(values, max_exact=20):
    """The two-sided p-value of the exact sign-flip test of the mean of `values` against 0.

    Under the null hypothesis each value has a symmetric distribution around 0, so every sign pattern is equally
    likely. The p-value is the fraction of the 2^n patterns whose absolute mean is at least the observed one.

    Raises:
        ValueError: For more than `max_exact` values (2^n patterns).
    """
    values = np.asarray(values, dtype=float)
    if len(values) > max_exact:
        raise ValueError(f"{len(values)} values: the exact test enumerates 2^n patterns, at most 2^{max_exact}.")
    signs = 1 - 2 * ((np.arange(2 ** len(values))[:, None] >> np.arange(len(values))) & 1)
    means = np.abs(signs @ values) / len(values)
    # The tolerance keeps the observed pattern in the count despite rounding.
    return float(np.mean(means >= abs(values.mean()) - 1e-12))


def animal_delta(delta, animals, seed=0, n_bootstrap=N_BOOTSTRAP):
    """The mean over the animals of the per-animal mean delta, with two 95% intervals.

    Images of one animal share stain and imaging, so the animal is the unit of the intervals. 'ci_low'/'ci_high'
    come from resampling the animals. 't_low'/'t_high' are the t-interval over the per-animal means (NaN for one
    animal); with few animals the bootstrap interval is narrower. 'positive_animals' is the number of animals with a
    mean delta above 0. 'p_signflip' is the two-sided p-value of the exact sign-flip test of the per-animal means
    (all 2^n sign patterns): it needs no normal approximation, but with n animals it cannot go below 2 / 2^n.

    Args:
        delta: The delta per image (a pandas Series).
        animals: The animal per image (a Series with the index of `delta`, or a mapping).
        seed: The seed of the bootstrap.
        n_bootstrap: The number of animal resamples.

    Returns:
        Dict with 'crops', 'animals', 'delta', 'ci_low', 'ci_high', 't_low', 't_high', 'positive_animals' and
        'p_signflip'.
    """
    per_animal = delta.groupby(animals).mean().to_numpy()
    n_animals = len(per_animal)
    rng = np.random.default_rng(seed)
    estimates = per_animal[rng.integers(n_animals, size=(n_bootstrap, n_animals))].mean(axis=1)
    low, high = np.percentile(estimates, [2.5, 97.5])
    mean = float(per_animal.mean())
    half_width = np.nan
    if n_animals > 1:
        half_width = stats.t.ppf(0.975, n_animals - 1) * per_animal.std(ddof=1) / np.sqrt(n_animals)
    return {"crops": len(delta), "animals": n_animals, "delta": mean, "ci_low": float(low), "ci_high": float(high),
            "t_low": float(mean - half_width), "t_high": float(mean + half_width),
            "positive_animals": int((per_animal > 0).sum()), "p_signflip": sign_flip_p(per_animal)}


def plateau(table, delta, parameters=PARAMETERS):
    """The combinations whose mean Dice is within `delta` of the best mean Dice, best first.

    A large plateau means that the images do not separate these combinations: the best one is then chosen by noise,
    or by the few images whose Dice changes most with the parameters.

    Args:
        table: Search results with a column per parameter and 'dice', one row per combination and image.
        delta: The largest distance to the best mean Dice.
        parameters: The parameter columns.

    Returns:
        A table with the parameter columns and 'dice' (the mean over the images).
    """
    means = table.groupby(list(parameters))["dice"].mean().sort_values(ascending=False, kind="stable")
    return means[means >= means.iloc[0] - delta].reset_index()


def read_sources(path):
    """The source and the animal of each image, from a TSV file with the columns 'crop', 'source' and 'animal'.

    'crop' is the image stem. A source is a group of images that share a protocol, for example one annotation
    campaign or one clearing method. The selection of :func:`select_combination` tests the transfer to a new source.

    Returns:
        A table indexed by the image stem, with the columns 'source' and 'animal'.
    """
    table = pd.read_csv(path, sep="\t", dtype=str)
    missing = {"crop", "source", "animal"} - set(table.columns)
    if missing:
        raise ValueError(f"{path} has no column {sorted(missing)}. It needs 'crop', 'source' and 'animal'.")
    if table["crop"].duplicated().any():
        raise ValueError(f"{path} names the images {sorted(table.loc[table['crop'].duplicated(), 'crop'])} twice.")
    return table.set_index("crop")[["source", "animal"]]


def source_delta(delta, sources, seed=0, n_bootstrap=N_BOOTSTRAP):
    """The mean over the sources of the per-source mean delta, with a 95% interval.

    Each source has equal weight, and within a source each animal has equal weight. The interval comes from
    resampling the animals within each source. It does not include the variation between sources, so it is only a
    check of the given sources. A source with one animal adds no variation to it.

    Args:
        delta: The delta per image (a pandas Series indexed by the image stem).
        sources: The table of :func:`read_sources`.
        seed: The seed of the bootstrap.
        n_bootstrap: The number of resamples.

    Returns:
        Dict with 'sources', 'delta', 'ci_low', 'ci_high', 'positive_sources' and 'per_source' (source -> mean).
    """
    groups = sources.loc[delta.index]
    per_animal = delta.groupby([groups["source"], groups["animal"]]).mean()
    rng = np.random.default_rng(seed)
    per_source, estimates = {}, np.zeros(n_bootstrap)
    for source, values in per_animal.groupby(level=0):
        values = values.to_numpy()
        per_source[source] = float(values.mean())
        estimates += values[rng.integers(len(values), size=(n_bootstrap, len(values)))].mean(axis=1)
    estimates /= len(per_source)
    low, high = np.percentile(estimates, [2.5, 97.5])
    return {"sources": len(per_source), "delta": float(np.mean(list(per_source.values()))), "ci_low": float(low),
            "ci_high": float(high), "positive_sources": int(sum(value > 0 for value in per_source.values())),
            "per_source": per_source}


def select_combination(table, sources, reference=None, parameters=PARAMETERS, seed=0, n_bootstrap=N_BOOTSTRAP):
    """Select the best combination of a search only if it beats a reference combination on new sources.

    The best combination fits the images that score it. If a few images of one source have a sharp optimum, they
    decide the best combination, and it can be worse than the reference on data of another protocol. Thus the
    selection tests the procedure 'take the best combination' by leave-one-source-out (:func:`leave_one_group_out`):
    the combination that the other sources select is scored on each source. The gain is the paired delta of this
    score against the reference, averaged by :func:`source_delta`. The selection takes the best combination of
    all images only if the 95% interval of the gain is above 0. Else it keeps the reference.

    Args:
        table: Search results with 'crop', the parameters and 'dice' (for example of :func:`gridsearch_table`).
        sources: The table of :func:`read_sources`. It must name every image of `table`, from at least 2 sources.
        reference: The reference combination; it must be in the grid. Default: :data:`DEFAULT_REFERENCE`.
        parameters: The parameter columns.
        seed: The seed of the bootstrap.
        n_bootstrap: The number of resamples.

    Returns:
        Dict with 'params' (the selected combination), 'score' (its mean Dice over the images), 'rule' ('best' or
        'reference'), 'best' and 'best_score', 'reference' and 'reference_score', 'loso_gain', 'loso_gain_ci',
        'plateau_delta' and 'per_source'. For each source, 'per_source' has the number of images and animals, the
        best combination of the source and its score, the plateau size (the combinations within
        :data:`PLATEAU_DELTA` of the best), the leave-one-source-out choice and its score, and the reference score.
    """
    parameters = list(parameters)
    crops = sorted(table["crop"].unique())
    unknown = [crop for crop in crops if crop not in sources.index]
    if unknown:
        raise ValueError(f"The sources do not name {len(unknown)} image(s): {', '.join(unknown)}")
    sources = sources.loc[crops]
    reference = {name: float((DEFAULT_REFERENCE if reference is None else reference)[name]) for name in parameters}
    best, best_score = best_combination(table, parameters)
    reference_scores = scores_at(table, reference)
    loso = leave_one_group_out(table, sources["source"], parameters)
    gain = source_delta(loso["dice"] - reference_scores.loc[loso.index], sources, seed=seed, n_bootstrap=n_bootstrap)

    per_source = {}
    for source, source_crops in sources.groupby("source").groups.items():
        source_crops = list(source_crops)
        part = table[table["crop"].isin(source_crops)]
        source_best, source_best_score = best_combination(part, parameters)
        per_source[source] = {
            "crops": len(source_crops), "animals": int(sources.loc[source_crops, "animal"].nunique()),
            "best": source_best, "best_score": source_best_score,
            "plateau_size": len(plateau(part, PLATEAU_DELTA, parameters)),
            "loso_choice": {name: float(loso.loc[source_crops[0], name]) for name in parameters},
            "loso_score": float(loso.loc[source_crops, "dice"].mean()),
            "reference_score": float(reference_scores.loc[source_crops].mean()),
        }
    selected = gain["ci_low"] > 0
    params = best if selected else reference
    return {"params": params, "score": float(scores_at(table, params).mean()),
            "rule": "best" if selected else "reference", "best": best, "best_score": best_score,
            "reference": reference, "reference_score": float(reference_scores.mean()),
            "loso_gain": gain["delta"], "loso_gain_ci": [gain["ci_low"], gain["ci_high"]],
            "plateau_delta": PLATEAU_DELTA, "per_source": per_source}


def _name(combination):
    return "/".join(f"{value:g}" for value in combination.values())


def print_selection(selection):
    """Print the result of :func:`select_combination`."""
    rows = [{"source": source, "images": values["crops"], "animals": values["animals"],
             "best": _name(values["best"]), "best_dice": values["best_score"], "plateau": values["plateau_size"],
             "choice_on_others": _name(values["loso_choice"]), "choice_dice": values["loso_score"],
             "reference_dice": values["reference_score"]} for source, values in selection["per_source"].items()]
    low, high = selection["loso_gain_ci"]
    print(f"\nLeave one source out against the reference {_name(selection['reference'])} "
          f"(plateau: combinations within {selection['plateau_delta']} Dice of the best of the source):")
    print(pd.DataFrame(rows).to_string(index=False, float_format="%.3f"))
    print(f"Gain of the choice on new sources: {selection['loso_gain']:+.4f} [{low:+.4f}, {high:+.4f}]")
    print(f"Best on all images: {_name(selection['best'])} ({selection['best_score']:.4f}); "
          f"reference: {selection['reference_score']:.4f}")
    if selection["rule"] == "best":
        print("Selected: the best combination. The interval of the gain is above 0.")
    else:
        print("Selected: the reference. The interval of the gain is not above 0.")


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
    table = gridsearch_table(
        val_dir, model_path, result_dir=result_dir, annotation_suffix=annotation_suffix,
        grid_search_values=grid_search_values, block_shape=block_shape, halo=halo, min_size=min_size,
        fg_threshold=fg_threshold,
    )
    best_params, best_score = best_combination(table, list(grid_search_values or DEFAULT_GRID_SEARCH_VALUES))

    print(f"\nBest parameters: {best_params}")
    print(f"Mean symmetric best-Dice: {best_score:.4f}")
    for note in grid_edges(table, best_params):
        print(f"Warning: {note}. Search beyond this value; the result folder keeps the computed combinations.")
    return best_params, best_score


def gridsearch_table(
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
    """The search of :func:`gridsearch_watershed_params`, without the choice.

    The arguments are those of :func:`gridsearch_watershed_params`.

    Returns:
        A table with one row per image with annotated objects and requested combination: 'crop' (the image stem),
        the parameters, 'min_size', 'fg_threshold', 'dice' and, for records since 2026-12-13, 'f1'.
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
            {"crop": image_stem, **record} for record in records
            if _combination_key(record[k] for k in param_names) in requested
        )

    if skipped:
        print(f"Skipped {len(skipped)} image(s) without annotated objects: {', '.join(skipped)}")
    if not all_records:
        raise ValueError(f"No image in {val_dir!r} has annotated objects.")

    return pd.DataFrame(all_records)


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


def _check_selection(val_dir, annotation_suffix, grid_search_values, sources, reference):
    """Raise before the search if the selection would fail after it."""
    outside = [name for name, value in reference.items()
               if not np.isclose(grid_search_values[name], value).any()]
    if outside:
        raise ValueError(f"The reference {reference} is not in the grid: {outside} have other values.")
    unknown = [os.path.splitext(os.path.basename(image_path))[0]
               for image_path, label_path in _find_image_label_pairs(val_dir, annotation_suffix)
               if os.path.splitext(os.path.basename(image_path))[0] not in sources.index and _has_objects(label_path)]
    if unknown:
        raise ValueError(f"The sources do not name {len(unknown)} image(s): {', '.join(unknown)}")


def get_or_compute_best_params(
    model_path,
    val_dir,
    annotation_suffix=_ANNOTATION_SUFFIX,
    grid_search_values=None,
    params_path=None,
    min_size=DEFAULT_MIN_SIZE,
    fg_threshold=DEFAULT_FG_THRESHOLD,
    sources=None,
    reference=None,
    **gridsearch_kwargs,
):
    """Return the cached best watershed parameters for *model_path*, running gridsearch if needed.

    The result is stored in *params_path*, with the grid, ``min_size`` and
    ``fg_threshold`` of the search. A later call with the same search returns
    the stored values without a search. A call with another search raises a
    ``ValueError``, so that a stored best is never taken for another grid. A
    file without the stored search (before 2026-12-13) is returned as it is.

    With *sources*, :func:`select_combination` decides between the best
    combination and the reference: the file stores the selected combination as
    ``params``, and the details under ``selection``. The reference and the
    sources are part of the stored search. The slurm-workflows deployment reads
    only ``params``.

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
        sources: Optional table of :func:`read_sources`. It turns on the
            selection against *reference*.
        reference: The reference combination of the selection. Default:
            :data:`DEFAULT_REFERENCE`. It needs *sources*.
        **gridsearch_kwargs: Additional keyword arguments forwarded to
            :func:`gridsearch_watershed_params` (e.g. ``block_shape``, ``halo``, ``result_dir``).

    Returns:
        Tuple ``(best_params, best_score)``: the selected combination and its mean Dice.
    """
    cache_path = os.path.splitext(model_path)[0] + "_best_params.json" if params_path is None else params_path
    if grid_search_values is None:
        grid_search_values = DEFAULT_GRID_SEARCH_VALUES
    search = {"grid_search_values": {name: [round(float(value), _DECIMALS) for value in values]
                                     for name, values in grid_search_values.items()},
              **_setting(min_size, fg_threshold)}
    if reference is not None and sources is None:
        raise ValueError("The selection against a reference needs the sources of the images.")
    if sources is not None:
        reference = DEFAULT_REFERENCE if reference is None else reference
        search["reference"] = {name: round(float(reference[name]), _DECIMALS) for name in grid_search_values}
        search["sources"] = sources.to_dict(orient="index")

    if os.path.exists(cache_path):
        with open(cache_path) as fh:
            data = json.load(fh)
        stored = {key: data[key] for key in search if key in data}
        # A file since 2026-12-13 stores its search; a selection also stores its reference and sources.
        if stored:
            keys = [*stored, *(key for key in _SELECTION_KEYS if key not in stored and key in {*data, *search})]
            stored = {key: data.get(key) for key in keys}
            if stored != {key: search.get(key) for key in keys}:
                raise ValueError(f"{cache_path} holds the best parameters of another search: {stored}. Requested: "
                                 f"{search}. Pass another params file.")
        print(f"Loaded cached best params from {cache_path}")
        return data["params"], data["score"]

    # Create the folder before the search, so that a long search does not fail at the end.
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    extra = {}
    if sources is None:
        best_params, best_score = gridsearch_watershed_params(
            val_dir, model_path,
            annotation_suffix=annotation_suffix,
            grid_search_values=grid_search_values,
            min_size=min_size,
            fg_threshold=fg_threshold,
            **gridsearch_kwargs,
        )
    else:
        _check_selection(val_dir, annotation_suffix, grid_search_values, sources, search["reference"])
        table = gridsearch_table(
            val_dir, model_path,
            annotation_suffix=annotation_suffix,
            grid_search_values=grid_search_values,
            min_size=min_size,
            fg_threshold=fg_threshold,
            **gridsearch_kwargs,
        )
        selection = select_combination(table, sources, search["reference"], parameters=list(grid_search_values))
        print_selection(selection)
        for note in grid_edges(table, selection["best"]):
            print(f"Warning: {note} for the best combination. Search beyond this value; the result folder keeps "
                  f"the computed combinations.")
        best_params, best_score = selection.pop("params"), selection.pop("score")
        extra = {"selection": selection}

    with open(cache_path, "w") as fh:
        json.dump({"params": best_params, "score": best_score, **search, **extra}, fh, indent=2)
    print(f"Best params saved to {cache_path}")
    return best_params, best_score
