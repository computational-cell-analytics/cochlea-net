"""Compare IHC_v12 with IHC_v11 and its training iterations, before the choice of the base of step 6 (README).

The models (MODELS) form groups:
- 'v11': the production weights IHC_v11 (2026-07-20), as IHC_v11, IHC_v11b (0.7/0.6/1.0) and IHC_v11b_pp1.
- 'v11-x': the training iterations IHC_v11-1..4 (2026-07-28). Their split files are the split of IHC_v11 (75 train,
  14 val crops), so they are seed replicates like v12-x. Their watershed parameters come from a gridsearch on the old
  IHC_v11_2026-07/val, which overlaps their training split.
- 'v12-x': the seed replicates IHC_v12-0..4 (2026-12-06) of one nested split 103/20, with the parameters of the
  gridsearch on the 20 val crops (V).
- 'ensemble': the mean ensembles v11-ens and v12-ens (cluster job). v12-ens also segmented the 4 T cochleae
  (S3 source IHC_v12-ens, 2026-12-14); v11-ens has V and the crops only.

Steps:
- v: the gridsearch results on V. Each model at its own best combination, at its production combination, at
  0.7/0.6/1.0 and at the best combination of every other model; the leave-one-animal-out (LOAO) choice and the
  combination that each LOAO fold chooses; paired deltas against v11 with an animal bootstrap, a t-interval and an
  exact sign-flip test, also against v11 at its production combination; the deltas on the sub-grids of SUBGRIDS;
  the replicate spread per crop.
- validity: does the V choice of the watershed parameters transfer to a new data source? The V choice, the LOAO
  choice and the leave-one-domain-out choice against the slurm-workflows default DEFAULT, per domain (PELCOfHC,
  mouse and gerbil crops of IHC_v11), with the plateau and the influence of each crop (`step_validity`).
- planes: the 12 consensus planes of T (scripts/validation/IHCs/run_evaluation.py), scored with
  `frozen_test.score_plane` on the S3 rows. The published keys of IHC_3D.json must be reproduced. The F1 deltas are
  against v11b, and of PLANE_PAIRS (v12-ens against the production base v11b_pp1). The subset
  'no_overlap' leaves out the points and objects in the 3 T crops of M_LR_000226_L, which both IHC_v11 and IHC_v12
  trained on (`frozen_test.overlap_mask`).
- rows: `ihc_row_quality` of the whole rows on the 4 T cochleae. v11-1..4 have no processing entry; they are
  replayed with the settings of the IHC_v12-0 entry of the cochlea, and the seed components along its row path
  guide the row (`seed_path_components`).
- stability: the count classes (row, near, far), their spread per group, and the pairwise instance agreement:
  within a replicate group, against v11b, between the groups, and of an ensemble against its members.
- sweep: the T sweep of v12-ens (production watershed at several combinations on the 4 T cochleae): which
  parameter changes the errors of the iDISCO rows? Rows replayed along the IHC_v12-ens row path, the row screen
  without the class 'shape', the error events, the T planes, the V scores of the same combinations
  (`step_sweep`). The combinations of the two earlier T runs must reproduce them.
- annotations: the annotated cells of the IHC_v12 crops by source (shape, screen flags, contacts, volume against
  the model instance).
- cells: the per-cell causes of `endpoints.instance_scores` for the crop predictions of the cluster job, and the
  annotation suspects (cells that every judge model misses).
- figures: the panels of the report.

Outputs: tables in RESULTS (prefix PREFIX) and in OUTPUT, figures in OUTPUT/figures. S3 is read only.
"""
import argparse
import itertools
import json
import os
import sys
from functools import lru_cache
from glob import glob

import numpy as np
import pandas as pd
import tifffile
from scipy.spatial import cKDTree

from flamingo_tools.annotation.crop_reference import open_source
from flamingo_tools.json_utils import STEP_KEYS
from flamingo_tools.postprocessing.cochlea_mapping import arc_length
from flamingo_tools.postprocessing.ihc_quality import ihc_row_quality
from flamingo_tools.postprocessing.label_components import label_components_table, linked_row_path
from flamingo_tools.postprocessing.measurements import compute_object_measures_impl
from flamingo_tools.s3_utils import default_table_path, read_table
from flamingo_tools.segmentation.gridsearch import grid_edges, select_combination

import comparison_utils as cu
import endpoints as ep
from common import (
    COLUMNS, COMPONENT_DICT, CROP_ROOT, MAX_PATH_DEVIATION, MIN_IHC_SIZE, N_BOOTSTRAP, REPOSITORY, RESULTS,
    TEST_COCHLEAE, VOXEL_SIZE, annotation_cells, load_method, processing_entries, production_path_components,
    production_row, read_volume, tonotopic_path, write_results,
)
from correct_cochlea import ELLIPSOIDS, SCREEN_CLASSES, WORK, quality_counts
from frozen_test import ACCURACY, check_overlap, evaluation_planes, overlap_mask, score_plane

sys.path.append(os.path.join(REPOSITORY, "scripts", "prediction"))
from compare_gridsearch import animal_delta, crop_info  # noqa: E402

OUTPUT = os.path.join(WORK, "step6_2026-12", "model_comparison")
GRIDSEARCH = os.path.join(REPOSITORY, "gridsearch_v12")
VAL_DIR = os.path.join(CROP_ROOT, "val")
CROPS_FILE = os.path.join(CROP_ROOT, "crops.tsv")
REFERENCE_CELLS = os.path.expanduser("~/Documents/lightsheet-cochlea/ihc_shape_tonotopy/reference_cells.tsv")
PREFIX = "model_comparison"
COCHLEAE = sorted(TEST_COCHLEAE)
FIXED = (0.7, 0.6, 1.0)
REFERENCE = "v11"
PLANE_REFERENCE = "v11b"
# The replay of IHC_v11-1..4 uses the labeling settings and the row path of this source.
PATH_REFERENCE = "IHC_v12-0"
# Name -> (group, S3 source, production watershed combination). The production combination is the one in the
# best_best_params.json of the model folder (params.json of the crop predictions of 2026-12-13). The ones of v12-x
# agree with the segment jobs of 2026-12-10/11 (job archive), the one of v11b with its segment jobs of 2026-11-25.
# The ensembles have their own best on V in the second grid (min_size 1000, 360 combinations, 2026-12-13). The crop
# predictions of 2026-12-12 used the combinations of the first grid (min_size 0): 0.3/0.6/0.8 and 0.3/0.6/1.0.
# v11-ens has no S3 source: it is not applied to the T cochleae.
MODELS = {
    "v11": ("v11", "IHC_v11", FIXED),
    "v11b": ("v11", "IHC_v11b", FIXED),
    "v11b_pp1": ("v11", "IHC_v11b_pp1", FIXED),
    "v11-1": ("v11-x", "IHC_v11-1", (0.7, 0.6, 1.0)),
    "v11-2": ("v11-x", "IHC_v11-2", (0.6, 0.5, 1.0)),
    "v11-3": ("v11-x", "IHC_v11-3", (0.4, 0.5, 0.8)),
    "v11-4": ("v11-x", "IHC_v11-4", (0.5, 0.5, 1.0)),
    "v12-0": ("v12-x", "IHC_v12-0", (0.4, 0.6, 1.0)),
    "v12-1": ("v12-x", "IHC_v12-1", (0.4, 0.5, 0.6)),
    "v12-2": ("v12-x", "IHC_v12-2", (0.5, 0.6, 1.0)),
    "v12-3": ("v12-x", "IHC_v12-3", (0.4, 0.5, 1.0)),
    "v12-4": ("v12-x", "IHC_v12-4", (0.4, 0.5, 0.8)),
    "v11-ens": ("ensemble", None, (0.25, 0.6, 0.6)),
    "v12-ens": ("ensemble", "IHC_v12-ens", (0.35, 0.55, 1.5)),
}
V11_X = [f"v11-{i}" for i in range(1, 5)]
V12_X = [f"v12-{i}" for i in range(5)]
ROW_MODELS = ["v11", "v11b"] + V11_X + V12_X + ["v12-ens"]
PLANE_MODELS = ["v11", "v11b", "v11b_pp1"] + V11_X + V12_X + ["v12-ens"]
CHECKPOINTS = {
    "v11": "v11_cochlea_distance_unet_IHC_supervised_2026-07-20",
    **{name: f"{name}_cochlea_distance_unet_IHC_supervised_2026-07-28" for name in V11_X},
    **{name: f"{name}_cochlea_distance_unet_IHC_supervised_2026-12-06" for name in V12_X},
}
ENSEMBLE_MEMBERS = {"v11-ens": ["v11"] + V11_X, "v12-ens": V12_X}
# The step `v` gives paired deltas of every model against REFERENCE and of these pairs (model, reference).
# v12-ens against v11-ens separates the effect of the training data from the effect of the ensemble.
PAIRS = [("v12-ens", "v11-ens")]
# The step `planes` gives F1 deltas of every model against PLANE_REFERENCE and of these pairs (model, reference).
# v11b_pp1 is the production base; v12-ens has no pp1 version, so this pair is for information only.
PLANE_PAIRS = [("v12-ens", "v11b_pp1")]
# Sub-grids of the second grid (step `v`, table <label>_subgrids): does the LOAO result depend on the grid values?
# 'grid1_common' has the values that the first grid (min_size 0) shares with the second grid.
SUBGRIDS = {
    "grid1_common": {"center_distance_threshold": [0.4, 0.5, 0.6, 0.7], "boundary_distance_threshold": [0.5, 0.6, 0.7],
                     "distance_smoothing": [0.6, 0.8, 1.0]},
    "center_0.4-0.7": {"center_distance_threshold": [0.4, 0.5, 0.6, 0.7]},
    "center_0.25-0.7": {"center_distance_threshold": [0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7]},
    "boundary_step_0.1": {"boundary_distance_threshold": [0.5, 0.6, 0.7, 0.8]},
    "smoothing_0.6-1.0": {"distance_smoothing": [0.6, 0.8, 1.0]},
}
# The IHC watershed default of slurm-workflows (WATERSHED_DEFAULTS, chosen for IHC_v4b). A model folder without a
# parameter file gets it; the first T run of v12-ens used it by accident (2026-12-13).
DEFAULT = (0.5, 0.6, 0.6)
# Step validity: the models of the second grid.
VALIDITY_MODELS = ["v11", "v11-ens", "v12-ens"]
# The models that did not train on the PELCOfHC crops judge their annotations in the step `cells`.
V11_FAMILY = ["v11"] + V11_X + ["v11-ens"]
V12_FAMILY = V12_X + ["v12-ens"]
# Thirds of the row by the length fraction of the IHC_v11b tonotopic path (0 = apex).
POSITIONS = ("apex", "mid", "base")
PELCOFHC_COCHLEAE = ("M-AMD-N140", "M-AMD-N142", "M-AMD-N75")


def group(name):
    return MODELS[name][0]


def source(name):
    return MODELS[name][1]


def results_name(name):
    return f"{PREFIX}_{name}.tsv"


# Per-object tables: only in the output folder, so that results/ stays small.
LOCAL_ONLY = {"rows_objects", "rows_windows", "annotations_cells", "annotations_volumes", "cells_cells"}


def save(name, table, output, models=None):
    """Write a result table. With `models`, the saved rows of the other models stay."""
    os.makedirs(output, exist_ok=True)
    folder = output if name in LOCAL_ONLY else RESULTS
    path = os.path.join(folder, results_name(name))
    if models is not None and os.path.exists(path):
        saved = pd.read_csv(path, sep="\t")
        table = pd.concat([saved[~saved["model"].isin(models)], table], ignore_index=True)
    if name in LOCAL_ONLY:
        table.to_csv(path, sep="\t", index=False)
        return table
    return write_results(results_name(name), table, output)


def load(name, output=OUTPUT):
    folder = output if name in LOCAL_ONLY else RESULTS
    return pd.read_csv(os.path.join(folder, results_name(name)), sep="\t")


def combination(values):
    return dict(zip(cu.PARAMETERS, values))


def production_score(name, table):
    """The mean Dice at the production combination. NaN if the shared grid does not have it (center 0.3)."""
    values = MODELS[name][2]
    if values is None:
        return np.nan
    if tuple(np.round(values, 3)) not in set(cu.combination_keys(table)):
        print(f"{name}: the production combination {values} is not in the shared grid.")
        return np.nan
    return float(cu.scores_at(table, combination(values)).mean())


def bootstrap_ci(values, statistic, n=N_BOOTSTRAP, seed=0):
    """The 2.5 and 97.5 percentiles of a statistic over resamples of the rows of `values`."""
    rng = np.random.default_rng(seed)
    estimates = [statistic(values[rng.integers(len(values), size=len(values))]) for _ in range(n)]
    return float(np.percentile(estimates, 2.5)), float(np.percentile(estimates, 97.5))


# Step v.

def training_crops(name, splits_folder):
    """The crops that a model trained on: from the split files of its checkpoints (union over the members).

    The split files of the v11 models name 25 crops with their names of 2026-07 (for example
    'G_EK_000233_L_crop_...', '171R_Vglut3_apexIHC_HCAT_C1'), so these names do not match. A check by hand
    (2026-12-13) put all 25 on the same side as in IHC_v12: 22 train, 3 val crops.
    """
    if splits_folder is None:
        return set()
    members = ENSEMBLE_MEMBERS.get(name, [name])
    crops = set()
    for member in members:
        path = os.path.join(splits_folder, f"{CHECKPOINTS[member]}.json")
        if os.path.exists(path):
            crops |= cu.split_train_crops(path)
        else:
            print(f"{name}: no split file for {member} in {splits_folder}.")
    return crops


def crop_measures(table, animals):
    """The Dice per crop at the own best and at the LOAO combination, and the instance F1 at the same choices.

    The combination is always chosen by the Dice. The F1 is NaN where the search has no F1 (searches before
    2026-12-13). Returns the measures per crop and the LOAO table of `comparison_utils.loao_scores`.
    """
    best, _ = cu.best_combination(table)
    loao = cu.loao_scores(table, animals)
    measures = pd.DataFrame({"own": cu.scores_at(table, best), "loao": loao["dice"]})
    if "f1" in table:
        own_rows = pd.DataFrame([best] * len(loao), index=loao.index)
        measures["own_f1"] = cu.values_at(table, own_rows, "f1")
        measures["loao_f1"] = cu.values_at(table, loao, "f1")
    return measures, loao


def fixed_scores(table, values):
    """The Dice per crop at one combination; NaN if the grid does not have it."""
    if tuple(np.round(values, 3)) not in set(cu.combination_keys(table)):
        return pd.Series(np.nan, index=sorted(table["crop"].unique()))
    return cu.scores_at(table, combination(values))


# Measure of the paired deltas -> (column of the model, column of the reference). 'loao_vs_production' compares the
# LOAO score of the model with the reference at its production combination: for v11 this is IHC_v11b
# (0.7/0.6/1.0), a choice made before V existed, so it is not optimistic.
DELTA_MEASURES = {"own": ("own", "own"), "loao": ("loao", "loao"), "own_f1": ("own_f1", "own_f1"),
                  "loao_f1": ("loao_f1", "loao_f1"), "loao_vs_production": ("loao", "production")}


def paired_deltas(per_crop, info, name, reference, grid):
    """The animal-bootstrap deltas of `name` against `reference` for DELTA_MEASURES, in all strata.

    Args:
        per_crop: The columns '<model>_<measure>' per crop.
        info: The columns 'animal', 'source' and 'species' per crop.
        name, reference: The two models.
        grid: The number of parameter combinations that both scores were chosen from.
    """
    rows = []
    for measure, (column, reference_column) in DELTA_MEASURES.items():
        if f"{name}_{column}" not in per_crop or f"{reference}_{reference_column}" not in per_crop:
            continue
        delta = (per_crop[f"{name}_{column}"] - per_crop[f"{reference}_{reference_column}"]).dropna()
        if delta.empty:
            continue
        strata = [("all", delta.index)] + [
            (f"{column}={stratum}", part.index.intersection(delta.index))
            for column in ("source", "species") for stratum, part in info.groupby(column)]
        for stratum, index in strata:
            rows.append({"model": name, "reference": reference, "grid": grid, "measure": measure,
                         "stratum": stratum, **animal_delta(delta[index], info.loc[index, "animal"])})
    return rows


def center_profile(table):
    """The best mean Dice for each center threshold (over the other parameters), with the boundary and smoothing."""
    means = table.groupby(list(cu.PARAMETERS))["dice"].mean().reset_index()
    best = means.loc[means.groupby("center_distance_threshold")["dice"].idxmax()]
    return best[list(cu.PARAMETERS) + ["dice"]].reset_index(drop=True)


def subgrid_deltas(tables, info):
    """The LOAO deltas against REFERENCE and of PAIRS on each sub-grid of SUBGRIDS (stratum 'all').

    A sub-grid that leaves fewer than 2 combinations is skipped: the LOAO choice needs a choice.
    """
    animals = info["animal"].to_dict()
    pairs = [(name, REFERENCE) for name in tables if name != REFERENCE] + list(PAIRS)
    rows = []
    for subgrid_name, values in SUBGRIDS.items():
        selected = {name: cu.subgrid(table, values) for name, table in tables.items()}
        n_combinations = min(len(set(cu.combination_keys(table))) for table in selected.values())
        if n_combinations < 2:
            continue
        loao = {name: cu.loao_scores(table, animals)["dice"] for name, table in selected.items()}
        for name, reference in pairs:
            if name not in loao or reference not in loao:
                continue
            rows.append({"subgrid": subgrid_name, "combinations": n_combinations, "model": name,
                         "reference": reference, "model_loao": float(loao[name].mean()),
                         "reference_loao": float(loao[reference].mean()),
                         **animal_delta(loao[name] - loao[reference], info["animal"])})
    return pd.DataFrame(rows)


def v_tables(extra_results, splits_folder, models=None):
    """The gridsearch tables of the steps v and validity, on the grid that all models share.

    A model does not score the V crops of its training split.

    Returns:
        The tables on the shared grid, the full tables, the crop information ('cochlea', 'animal', 'source',
        'species'), the search setting and the number of shared combinations.
    """
    folders = {name: [os.path.join(GRIDSEARCH, name, "gridsearch_results")] for name in [REFERENCE] + V12_X}
    folders = {name: paths for name, paths in folders.items() if os.path.isdir(paths[0])}
    for name, paths in extra_results.items():
        missing = [path for path in paths if not os.path.isdir(path)]
        if missing:
            raise FileNotFoundError(f"{name}: no result folder {missing}.")
        folders[name] = paths
    if models is not None:
        folders = {name: paths for name, paths in folders.items() if name in models}
    if REFERENCE not in folders:
        raise ValueError(f"The step v needs the reference {REFERENCE!r}.")
    full = {name: cu.load_results(paths, VAL_DIR) for name, paths in folders.items()}
    tables, n_shared = cu.shared_grid(full)
    setting = cu.search_setting(next(iter(tables.values())))
    crops = sorted(next(iter(tables.values()))["crop"].unique())
    info = crop_info(crops, CROPS_FILE)
    info["species"] = np.where(info.index.str.startswith("G-"), "gerbil", "mouse")
    print(f"{len(tables)} models, {len(crops)} crops, {info['animal'].nunique()} animals, {n_shared} shared "
          f"combinations; min_size {setting['min_size']}, fg_threshold {setting['fg_threshold']}.")

    excluded = {name: training_crops(name, splits_folder) & set(crops) for name in tables}
    for name, names in excluded.items():
        if names:
            print(f"{name}: {len(names)} V crops are in its training split and are left out.")
    tables = {name: table[~table["crop"].isin(excluded[name])] for name, table in tables.items()}
    full = {name: table[~table["crop"].isin(excluded[name])] for name, table in full.items()}
    return tables, full, info, setting, n_shared


def step_v(output, extra_results, splits_folder, models=None, label="V"):
    """The step v. `models` limits the models, `label` names the tables (<label>_summary, ...)."""
    tables, full, info, setting, n_shared = v_tables(extra_results, splits_folder, models)
    animals = info["animal"].to_dict()
    best = {name: cu.best_combination(table) for name, table in tables.items()}
    per_crop, summary, choices, profile = info.copy(), [], [], []
    for name, table in tables.items():
        measures, loao = crop_measures(table, animals)
        for measure, values in measures.items():
            per_crop[f"{name}_{measure}"] = values
        per_crop[f"{name}_fixed"] = fixed_scores(table, FIXED)
        if MODELS[name][2] is not None:
            per_crop[f"{name}_production"] = fixed_scores(table, MODELS[name][2])
        held_out = loao.groupby("animal").agg(crops=("dice", "size"), dice=("dice", "mean"),
                                              **{key: (key, "first") for key in cu.PARAMETERS})
        choices.append(held_out.reset_index().assign(model=name))
        profile.append(center_profile(table).assign(model=name))
        row = {"model": name, "group": group(name), **setting, "crops": int(per_crop[f"{name}_loao"].notna().sum()),
               **{f"own_{key}": value for key, value in best[name][0].items()}, "own": best[name][1],
               "loao": float(per_crop[f"{name}_loao"].mean()),
               # NaN if a chosen combination has no F1 (a search before 2026-12-13), not a mean over fewer crops.
               **{measure: float(measures[measure].mean(skipna=False)) for measure in ("own_f1", "loao_f1")
                  if measure in measures},
               "loao_animal_mean": float(per_crop[f"{name}_loao"].groupby(info["animal"]).mean().mean()),
               "fixed_0.7_0.6_1.0": float(per_crop[f"{name}_fixed"].mean()),
               "production": production_score(name, table),
               "loao_combinations": loao[list(cu.PARAMETERS)].drop_duplicates().shape[0]}
        full_best, full_mean = cu.best_combination(full[name])
        # The decision uses the shared grid; its best can be at an edge of the shared grid only.
        row.update({"edges": "; ".join(grid_edges(table, best[name][0])),
                    "full_grid": len(set(cu.combination_keys(full[name]))), "full_own": full_mean,
                    "full_best": "/".join(f"{value:g}" for value in full_best.values()),
                    "full_edges": "; ".join(grid_edges(full[name], full_best))})
        for column, values in (("source", info["source"]), ("species", info["species"])):
            for stratum, part in per_crop.groupby(values):
                row[f"loao_{stratum}"] = float(part[f"{name}_loao"].mean())
        summary.append(row)
    summary = pd.DataFrame(summary)

    cross = pd.DataFrame({f"at_{other}": {name: float(cu.scores_at(table, best[other][0]).mean())
                                          for name, table in tables.items()} for other in tables})
    cross.index.name = "model"

    deltas = []
    for name in tables:
        if name != REFERENCE:
            deltas += paired_deltas(per_crop, info, name, REFERENCE, n_shared)
    for name, reference in PAIRS:
        if name not in tables or reference not in tables:
            continue
        deltas += paired_deltas(per_crop, info, name, reference, n_shared)
        # The pair can have a larger common grid than all models (center 0.3 for both ensembles).
        pair, n_pair = cu.shared_grid({key: full[key] for key in (name, reference)})
        if n_pair > n_shared:
            pair_crop = info.copy()
            for key, table in pair.items():
                for measure, values in crop_measures(table, animals)[0].items():
                    pair_crop[f"{key}_{measure}"] = values
            deltas += paired_deltas(pair_crop, info, name, reference, n_pair)
    deltas = pd.DataFrame(deltas)
    choices = pd.concat(choices, ignore_index=True)
    choices = choices[["model", "animal", "crops", *cu.PARAMETERS, "dice"]]
    profile = pd.concat(profile, ignore_index=True)
    subgrids = subgrid_deltas(tables, info)

    spread = []
    for group_name, names in (("v12-x", V12_X), ("v11-x", V11_X)):
        names = [name for name in names if name in tables]
        if len(names) < 2:
            continue
        values = per_crop[[f"{name}_loao" for name in names]]
        sd = values.std(axis=1, ddof=1)
        for stratum, index in [("all", per_crop.index)] + list(per_crop.groupby("source").groups.items()):
            spread.append({"group": group_name, "models": len(names), "stratum": stratum,
                           "crops": len(index), "mean_crop_sd": float(sd[index].mean()),
                           "sd_of_model_means": float(values.loc[index].mean().std(ddof=1))})
    spread = pd.DataFrame(spread)

    groups = summary.groupby("group").agg(models=("model", "size"), loao_mean=("loao", "mean"),
                                          loao_sd=("loao", "std"), own_mean=("own", "mean"),
                                          own_sd=("own", "std")).reset_index()
    save(f"{label}_summary", summary, output)
    save(f"{label}_per_crop", per_crop.reset_index(), output)
    save(f"{label}_cross", cross.reset_index(), output)
    save(f"{label}_deltas", deltas, output)
    # The spread needs 2 replicates of a group; a run of the ensembles alone has none.
    if len(spread):
        save(f"{label}_spread", spread, output)
    save(f"{label}_groups", groups, output)
    save(f"{label}_loao_choices", choices, output)
    save(f"{label}_subgrids", subgrids, output)
    save(f"{label}_center_profile", profile, output)
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.precision", 4):
        print(summary.drop(columns=[c for c in summary if c.startswith("own_")]).to_string(index=False))
        print(deltas[deltas["stratum"] == "all"].to_string(index=False))
        print(choices.to_string(index=False))
        print(subgrids.to_string(index=False))
        if len(spread):
            print(spread.to_string(index=False))
        print(groups.to_string(index=False))


# Step validity.

def domains(info):
    """The data source of each crop: 'PELCOfHC' for the PELCOfHC annotations, else the species of the v11 annotations
    ('mouse_v11', 'gerbil')."""
    pelcofhc = info["source"].str.contains("PELCOfHC").to_numpy()
    return pd.Series(np.where(pelcofhc, "PELCOfHC", np.where(info["species"] == "gerbil", "gerbil", "mouse_v11")),
                     index=info.index)


def column_at(table, values, column):
    """`column` per crop at one combination (values in PARAMETERS order)."""
    selected = np.logical_and.reduce([np.isclose(table[name], value) for name, value in zip(cu.PARAMETERS, values)])
    return table[selected].set_index("crop")[column]


def combination_name(values):
    return "/".join(f"{float(value):g}" for value in values)


def rank_of(means, values):
    """The rank of a combination by its mean Dice (1 = best); ties get the best rank."""
    return int((means > means.loc[tuple(np.round(values, 6))] + 1e-12).sum() + 1)


def grid_means(table):
    means = table.groupby(list(cu.PARAMETERS))["dice"].mean()
    means.index = means.index.map(lambda key: tuple(np.round(key, 6)))
    return means


def domain_row(table, choice, label, means=None):
    """The best combination, the plateau and the scores of the V choice and of DEFAULT on one set of crops.

    `means` replaces the mean over the crops, for example by the mean of the domain means.
    """
    means = grid_means(table) if means is None else means
    best = means.idxmax()
    row = {"domain": label, "crops": int(table["crop"].nunique()), "best": combination_name(best),
           "best_dice": float(means.max()),
           **{f"plateau_{delta}": int((means >= means.max() - delta).sum()) for delta in (0.005, 0.01)},
           "choice_dice": float(means.loc[tuple(np.round(choice, 6))]),
           "default_dice": float(means.loc[tuple(np.round(DEFAULT, 6))]),
           "choice_rank": rank_of(means, choice), "default_rank": rank_of(means, DEFAULT)}
    if "f1" in table and label != "balanced":
        f1 = table.groupby(list(cu.PARAMETERS))["f1"].mean()
        f1.index = f1.index.map(lambda key: tuple(np.round(key, 6)))
        row.update({"choice_f1": float(f1.loc[tuple(np.round(choice, 6))]),
                    "default_f1": float(f1.loc[tuple(np.round(DEFAULT, 6))])})
    return row


def validity_tables(name, table, info):
    """The tables of the step validity for one model (see `step_validity`)."""
    animals, domain = info["animal"].to_dict(), info["domain"].to_dict()
    choice = tuple(cu.best_combination(table)[0].values())
    crops = sorted(table["crop"].unique())
    loao = cu.loao_scores(table, animals)
    loso = cu.leave_one_group_out(table, domain)
    crop_best = table.loc[table.groupby("crop")["dice"].idxmax()].set_index("crop")
    per_crop = info.loc[crops, ["cochlea", "animal", "domain"]].copy()
    per_crop.insert(0, "model", name)
    per_crop["choice"] = combination_name(choice)
    for metric in ("dice", "f1"):
        per_crop[f"{metric}_own"] = column_at(table, choice, metric)
        per_crop[f"{metric}_loao"] = loao[metric]
        per_crop[f"{metric}_loso"] = loso[metric]
        per_crop[f"{metric}_default"] = column_at(table, DEFAULT, metric)
        per_crop[f"{metric}_fixed"] = column_at(table, FIXED, metric)
    per_crop["loso_choice"] = [combination_name(values) for values in loso[list(cu.PARAMETERS)].to_numpy()]
    per_crop["dice_crop_best"] = crop_best["dice"]
    per_crop["crop_best"] = [combination_name(values) for values in crop_best.loc[crops, list(cu.PARAMETERS)]
                             .to_numpy()]

    with_domain = table.assign(domain=table["crop"].map(domain))
    domain_rows = [domain_row(table, choice, "all")]
    domain_rows += [domain_row(part, choice, label) for label, part in with_domain.groupby("domain")]
    balanced = with_domain.groupby(list(cu.PARAMETERS) + ["domain"])["dice"].mean().groupby(list(cu.PARAMETERS)).mean()
    balanced.index = balanced.index.map(lambda key: tuple(np.round(key, 6)))
    domain_rows.append(domain_row(table, choice, "balanced", means=balanced))
    domain_rows = pd.DataFrame(domain_rows).assign(model=name, choice=combination_name(choice))

    loso_rows = []
    for label, part in per_crop.groupby("domain"):
        others = with_domain[with_domain["domain"] != label]
        train_means = grid_means(others)
        test_means = grid_means(with_domain[with_domain["domain"] == label])
        loso_choice = tuple(loso.loc[part.index[0], list(cu.PARAMETERS)])
        loso_rows.append({
            "model": name, "test_domain": label, "test_crops": len(part), "test_animals": part["animal"].nunique(),
            "loso_choice": combination_name(loso_choice),
            "train_dice_choice": float(train_means.max()),
            "train_dice_default": float(train_means.loc[tuple(np.round(DEFAULT, 6))]),
            "test_dice_choice": float(part["dice_loso"].mean()),
            "test_dice_default": float(part["dice_default"].mean()),
            "test_f1_choice": float(part["f1_loso"].mean()), "test_f1_default": float(part["f1_default"].mean()),
            "test_best": combination_name(test_means.idxmax()), "test_dice_best": float(test_means.max()),
            **{f"dice_{key}": value for key, value in
               animal_delta(part["dice_loso"] - part["dice_default"], part["animal"]).items()}})

    default_rows = []
    strata = [("all", per_crop.index)] + list(per_crop.groupby("domain").groups.items())
    for measure, metric in itertools.product(("own", "loao", "loso"), ("dice", "f1")):
        delta = per_crop[f"{metric}_{measure}"] - per_crop[f"{metric}_default"]
        for stratum, index in strata:
            default_rows.append({"model": name, "measure": measure, "metric": metric, "stratum": stratum,
                                 **animal_delta(delta[index], per_crop.loc[index, "animal"])})

    influence = []
    for crop in crops:
        rest = table[table["crop"] != crop]
        without = tuple(cu.best_combination(rest)[0].values())
        influence.append({"model": name, "crop": crop, "domain": domain[crop],
                          "choice_without": combination_name(without),
                          "changed": not np.allclose(without, choice),
                          "delta_dice_own": float(per_crop.loc[crop, "dice_own"] - per_crop.loc[crop, "dice_default"]),
                          "rest_delta_dice": float((column_at(rest, without, "dice")
                                                    - column_at(rest, DEFAULT, "dice")).mean())})
    sources = info.loc[crops, ["domain", "animal"]].rename(columns={"domain": "source"})
    selection = select_combination(table, sources, combination(DEFAULT))
    selection_row = {"model": name, "rule": selection["rule"],
                     "selected": combination_name(selection["params"].values()),
                     "selected_dice": selection["score"], "best": combination_name(selection["best"].values()),
                     "best_dice": selection["best_score"], "reference_dice": selection["reference_score"],
                     "loso_gain": selection["loso_gain"], "loso_gain_low": selection["loso_gain_ci"][0],
                     "loso_gain_high": selection["loso_gain_ci"][1],
                     **{f"gain_{source}": values["loso_score"] - values["reference_score"]
                        for source, values in selection["per_source"].items()}}
    return (per_crop.reset_index(), domain_rows, pd.DataFrame(loso_rows), pd.DataFrame(default_rows),
            pd.DataFrame(influence), pd.DataFrame([selection_row]))


def step_validity(output, extra_results, splits_folder, models=None, label="V2"):
    """Is the V choice of the watershed parameters valid beyond the V crops? (REPORT, "Validity of the gridsearch")

    The crops have three domains (`domains`): the PELCOfHC annotations, and the mouse and gerbil annotations of
    IHC_v11. For each model, the V choice (own best) is compared with DEFAULT on the crops that choose it (own), on
    a new animal (LOAO) and on a new domain (leave-one-domain-out, LOSO). Tables <label>_validity_*:
    - per_crop: Dice and F1 per crop at the V choice, the LOAO and LOSO choices, DEFAULT and 0.7/0.6/1.0, and the
      crop's own best combination.
    - domains: per domain, the best combination, the plateau (combinations within 0.005 and 0.01 Dice of the best),
      and the V choice and DEFAULT with their ranks. 'balanced' is the mean of the domain means.
    - loso: the choice on two domains, its score on the third, DEFAULT and the own best of the third.
    - against_default: the paired delta (V choice, LOAO or LOSO choice) minus DEFAULT, Dice and F1, per stratum,
      with the animal bootstrap CI, the t-interval and the sign-flip p.
    - influence: the V choice without each crop, and the mean Dice delta of that choice against DEFAULT on the
      other crops.
    - selection: the result of the gridsearch selection rule (`select_combination`, reference DEFAULT, the domains
      as sources): the selected combination, the LOSO gain with its interval and the gain per domain.
    - sources: the domain and the animal per crop, the '--sources' file of gridsearch_ihc.py for the IHC_v12 val
      crops.
    """
    models = models or VALIDITY_MODELS
    tables, _, info, setting, n_shared = v_tables(extra_results, splits_folder, models)
    info["domain"] = domains(info)
    results = [validity_tables(name, table, info) for name, table in tables.items()]
    names = ("per_crop", "domains", "loso", "against_default", "influence", "selection")
    combined = {key: pd.concat([result[i] for result in results], ignore_index=True) for i, key in enumerate(names)}
    for key, table in combined.items():
        save(f"{label}_validity_{key}", table, output)
    sources = info[["domain", "animal"]].rename(columns={"domain": "source"}).rename_axis("crop").reset_index()
    save(f"{label}_validity_sources", sources, output)
    print(f"Default {combination_name(DEFAULT)}; {n_shared} combinations; min_size {setting['min_size']}.")
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.precision", 3):
        print(combined["domains"].to_string(index=False))
        print(combined["loso"].to_string(index=False))
        against = combined["against_default"]
        print(against[against["metric"] == "dice"].to_string(index=False))
        influence = combined["influence"]
        print(influence[influence["changed"]].to_string(index=False))
        print(combined["selection"].to_string(index=False))


# Step planes.

@lru_cache(maxsize=None)
def s3_table(cochlea, segmentation):
    return read_table(default_table_path(cochlea, segmentation, s3=True), s3=True)


def entry(cochlea, segmentation):
    entries = [e for e in processing_entries(cochlea) if e["segmentation_channel"] == segmentation]
    return entries[0] if len(entries) == 1 else None


def s3_row_ids(cochlea, segmentation):
    """The S3 row of the published evaluation: COMPONENT_DICT, else the component list of the processing entry."""
    if segmentation in COMPONENT_DICT:
        components = COMPONENT_DICT[segmentation][cochlea]
    else:
        components = entry(cochlea, segmentation)["component_list"]
    table = s3_table(cochlea, segmentation)
    return table.loc[table["component_labels"].isin(components), "label_id"].to_numpy().astype("int64")


def pooled(table):
    tp, fp, fn = (int(table[column].sum()) for column in ("tp", "fp", "fn"))
    return {"planes": len(table), "tp": tp, "fp": fp, "fn": fn, "f1": 2 * tp / (2 * tp + fp + fn),
            "precision": tp / (tp + fp), "recall": tp / (tp + fn), "fn_miss": int(table["fn_miss"].sum()),
            "fn_merge": int(table["fn_merge"].sum()), "objects": int(table["n_objects"].sum()),
            "points": int(table["n_points"].sum()),
            "bias": float((table["n_objects"] - table["n_points"]).sum() / table["n_points"].sum())}


def amended(table):
    """The amended measure of frozen_test: an unmatched object below ARTIFACT_SIZE plane pixels is no FP."""
    return table.assign(fp=table["fp"] - table["fp_artifact"], n_objects=table["n_objects"] - table["fp_artifact"])


def plane_delta(measured, model, reference):
    """The pooled F1 of `model` minus the pooled F1 of `reference`, with a bootstrap CI over the planes."""
    reference_part = measured[measured["model"] == reference].set_index("name")
    part = measured[measured["model"] == model].set_index("name").loc[reference_part.index]
    names = np.asarray(reference_part.index)

    def delta(selected):
        return pooled(part.loc[selected])["f1"] - pooled(reference_part.loc[selected])["f1"]

    low, high = bootstrap_ci(names, delta)
    return {"f1_delta": delta(names), "ci_low": low, "ci_high": high}


def plane_annotations():
    """The T planes of `evaluation_planes`, each with its annotated points."""
    return [(info, pd.read_csv(info["path"]).drop(columns=["index", "axis-0"], errors="ignore"))
            for info in evaluation_planes()]


def subset_scores(labels, annotations, plane_info):
    """The `score_plane` scores of the row labels of a plane, for the subsets 'all' and 'no_overlap'."""
    name, cochlea, z = plane_info["name"], plane_info["cochlea"], plane_info["z"]
    drop_points, drop_labels = overlap_mask(cochlea, z, labels, annotations[["axis-1", "axis-2"]].values)
    check_overlap(name, drop_points)
    reduced = np.where(np.isin(labels, drop_labels), 0, labels)
    return {"all": score_plane(labels, annotations),
            "no_overlap": score_plane(reduced, annotations[~drop_points].reset_index(drop=True))}


def step_planes(output):
    cache = os.path.join(output, "cache")
    os.makedirs(cache, exist_ok=True)
    with open(ACCURACY) as f:
        published = json.load(f)
    rows = []
    for plane_info, annotations in plane_annotations():
        name, cochlea, z = plane_info["name"], plane_info["cochlea"], plane_info["z"]
        for model in PLANE_MODELS:
            segmentation = source(model)
            plane = read_volume(cochlea, segmentation, z, os.path.join(cache, f"{cochlea}_{segmentation}_z{z}.tif"))
            labels = np.where(np.isin(plane, s3_row_ids(cochlea, segmentation)), plane, 0).astype("int64")
            scores = subset_scores(labels, annotations, plane_info)
            key = segmentation[len("IHC_"):]
            equal = np.nan
            if key in published and name in published[key]["crops"]:
                index = published[key]["crops"].index(name)
                equal = all(scores["all"][c] == published[key][c][index] for c in ("tp", "fp", "fn"))
            info = {"name": name, "cochlea": cochlea, "z": z, "model": model, "group": group(model)}
            rows.append({**info, "subset": "all", **scores["all"], "published_equal": equal})
            rows.append({**info, "subset": "no_overlap", **scores["no_overlap"]})
        print(f"{name}: {len(PLANE_MODELS)} models scored.")
    table = pd.DataFrame(rows)
    save("T_planes", table, output)

    mismatches = table[(table["subset"] == "all") & (table["published_equal"] == False)]  # noqa: E712
    if len(mismatches):
        print(f"WARNING: {len(mismatches)} planes differ from the published IHC_3D.json keys:")
        print(mismatches[["name", "model", "tp", "fp", "fn"]].to_string(index=False))
    else:
        print("All published keys of IHC_3D.json are reproduced.")

    summary, deltas = [], []
    measures = (("frozen", table), ("amended", amended(table)))
    for (measure, measured_all), subset in itertools.product(measures, ("all", "no_overlap")):
        measured = measured_all[measured_all["subset"] == subset]
        for model, part in measured.groupby("model", sort=False):
            labels = {"measure": measure, "subset": subset, "model": model, "group": group(model)}
            summary.append({**labels, "stratum": "all", **pooled(part)})
            for cochlea, cochlea_part in part.groupby("cochlea"):
                summary.append({**labels, "stratum": cochlea, **pooled(cochlea_part)})
        models = list(measured["model"].unique())
        pairs = [(model, PLANE_REFERENCE) for model in models if model != PLANE_REFERENCE]
        pairs += [pair for pair in PLANE_PAIRS if set(pair) <= set(models)]
        for model, reference in pairs:
            deltas.append({"measure": measure, "subset": subset, "model": model, "group": group(model),
                           "reference": reference, **plane_delta(measured, model, reference)})
    summary, deltas = pd.DataFrame(summary), pd.DataFrame(deltas)
    groups = (summary[summary["stratum"] == "all"].groupby(["measure", "subset", "group"])
              .agg(models=("model", "size"), f1_mean=("f1", "mean"), f1_sd=("f1", "std"),
                   precision_mean=("precision", "mean"), recall_mean=("recall", "mean"),
                   fn_miss_mean=("fn_miss", "mean"), fn_merge_mean=("fn_merge", "mean")).reset_index())
    save("T_summary", summary, output)
    save("T_deltas", deltas, output)
    save("T_groups", groups, output)
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.precision", 4):
        print(summary[(summary["stratum"] == "all") & (summary["subset"] == "all")].to_string(index=False))
        print(deltas[deltas["subset"] == "all"].to_string(index=False))
        print(groups.to_string(index=False))


# Step rows.

def replay_settings(cochlea, reference=PATH_REFERENCE):
    """The labeling settings of the `reference` entry of a cochlea, without its component lists."""
    template = entry(cochlea, reference)
    keys = (STEP_KEYS["label_components"] | {"cell_type"}) - {"component_list_path"}
    return {key: value for key, value in template.items() if key in keys}


def seed_path_components(seed, reference_path, max_distance, min_instances, min_near=0.5):
    """The seed components along a reference row path, in the order of the path.

    The S3 component numbers of IHC_v11-1..4 come from an older labeling and do not map to the seed components of a
    replay. The row of the same cochlea is anatomy, so the reference is the row path of another model (IHC_v12-0).
    A seed component is a path component if at least `min_near` of its instances are within `max_distance` um of
    the reference path and it has at least `min_instances` instances.
    """
    arc = arc_length(reference_path)
    distance, index = cKDTree(reference_path).query(seed[COLUMNS].to_numpy(float))
    labels = seed["component_labels"].to_numpy()
    selected = []
    for component in np.unique(labels[labels > 0]):
        member = labels == component
        if member.sum() >= min_instances and (distance[member] <= max_distance).mean() >= min_near:
            selected.append((float(np.median(arc[index[member]])), int(component)))
    return [component for _, component in sorted(selected)]


def replay_row(cochlea, table, reference=PATH_REFERENCE):
    """The row of a segmentation table, labeled with the settings and along the row path of `reference`.

    The component numbers of the table do not map to the components of the `reference` entry, so the seed
    components along the `reference` row path form the row (`seed_path_components`).

    Returns:
        The labeled table, the row label ids, the path, the component of each path point, the row component list
        and the seed components of the path.
    """
    settings = replay_settings(cochlea, reference)
    seed_settings = {key: value for key, value in settings.items() if key not in ("refine_row", "max_path_deviation")}
    seed = label_components_table(table, **seed_settings).seed
    _, _, reference_path = production_row(cochlea, reference)
    min_instances = settings.get("min_component_length", 10)
    path_components = seed_path_components(seed, reference_path, MAX_PATH_DEVIATION, min_instances)
    labeling = label_components_table(table, component_list_path=path_components, **settings)
    labeled = labeling.table
    components = sorted(int(c) for c in labeled["component_labels"].unique() if c > 0)
    row_ids = np.sort(labeled.loc[labeled["component_labels"].isin(components), "label_id"].to_numpy()
                      .astype("int64"))
    path, path_point_components = linked_row_path(labeling.seed, path_components, return_components=True)
    return labeled, row_ids, path, path_point_components, components, path_components


@lru_cache(maxsize=None)
def model_row(cochlea, model):
    """The row of a model: the processing entry (as `common.production_row`), else a replay with the v12 settings.

    Returns:
        The labeled table, the row label ids, the path, the path components, the row component list and a dict
        with the replay information.
    """
    segmentation = source(model)
    if entry(cochlea, segmentation) is not None:
        table, row_ids, path = production_row(cochlea, segmentation)
        components = entry(cochlea, segmentation)["component_list"]
        return (table, row_ids, path, production_path_components(cochlea, segmentation), components,
                {"labeling": "processing entry", "s3_row": len(s3_row_ids(cochlea, segmentation))})
    table = s3_table(cochlea, segmentation)
    labeled, row_ids, path, path_point_components, components, path_components = replay_row(cochlea, table)
    s3_ids = s3_row_ids(cochlea, segmentation)
    info = {"labeling": f"replay with the {PATH_REFERENCE} settings and path, path components {path_components}",
            "s3_row": len(s3_ids), "replay_and_s3": len(np.intersect1d(row_ids, s3_ids))}
    return labeled, row_ids, path, path_point_components, components, info


def ellipsoids(cochlea, segmentation, rows, cache_folder):
    """The ellipsoid measures of the row instances, cached per cochlea and source; missing ids are added."""
    path = os.path.join(cache_folder, f"{cochlea}_{segmentation}.tsv")
    cached = pd.DataFrame(columns=["label_id"])
    for candidate in (path, os.path.join(ELLIPSOIDS, f"{cochlea}_{segmentation}.tsv")):
        if os.path.exists(candidate):
            cached = pd.read_csv(candidate, sep="\t")
            break
    missing = rows[~rows["label_id"].astype("int64").isin(cached["label_id"].astype("int64"))]
    if len(missing):
        print(f"{cochlea} {segmentation}: ellipsoids of {len(missing)} instances")
        new = compute_object_measures_impl(open_source(cochlea, segmentation), open_source(cochlea, segmentation),
                                           voxel_size=(VOXEL_SIZE,) * 3, table=missing.reset_index(drop=True),
                                           feature_set="ellipsoid")
        cached = pd.concat([cached, new], ignore_index=True) if len(cached) else new
        os.makedirs(cache_folder, exist_ok=True)
        cached.to_csv(path, sep="\t", index=False)
    return cached[cached["label_id"].astype("int64").isin(rows["label_id"].astype("int64"))]


@lru_cache(maxsize=None)
def length_fraction_lookup(cochlea):
    points, values = tonotopic_path(cochlea, "IHC_v11b")
    return cKDTree(points), values[:, 1]


def length_fractions(cochlea, positions):
    tree, fractions = length_fraction_lookup(cochlea)
    return fractions[tree.query(np.asarray(positions, dtype=float))[1]]


def position_class(fractions):
    return np.array(POSITIONS)[np.minimum((np.asarray(fractions) * 3).astype(int), 2)]


def step_rows(output, models):
    cache_folder = os.path.join(output, "ellipsoid")
    screen = load_method()["screen"]
    counts, objects_all, windows_all = [], [], []
    for cochlea in COCHLEAE:
        for model in models:
            segmentation = source(model)
            table, row_ids, path, path_components, components, info = model_row(cochlea, model)
            rows = table[table["label_id"].astype("int64").isin(row_ids)]
            ellipsoid = ellipsoids(cochlea, segmentation, rows, cache_folder)
            objects, windows = ihc_row_quality(table, components, ellipsoid, max_path_distance=MAX_PATH_DEVIATION,
                                               path=path, path_components=path_components, **screen)
            objects["length_fraction_v11b"] = length_fractions(cochlea, objects[COLUMNS].values)
            objects["position"] = position_class(objects["length_fraction_v11b"])
            windows["length_fraction_v11b"] = length_fractions(cochlea, windows[["x", "y", "z"]].values)
            windows["position"] = position_class(windows["length_fraction_v11b"])
            row = objects[objects["class"] != "extra"]
            count = quality_counts(cochlea, model, row)
            count.update({"model": model, "group": group(model), "extra": int((objects["class"] == "extra").sum()),
                          "instances": len(table), "flagged_fraction": count["flagged"] / count["row"],
                          "row_length_um": float(arc_length(path)[-1]), **info})
            for position in POSITIONS:
                part = windows[windows["position"] == position]
                length = float((part["stop"] - part["start"]).sum())
                count[f"errors_per_100um_{position}"] = 100 * part["errors"].sum() / length if length else np.nan
                part_row = row[row["position"] == position]
                count[f"flagged_fraction_{position}"] = (part_row["class"].isin(SCREEN_CLASSES).mean()
                                                         if len(part_row) else np.nan)
            counts.append(count)
            objects_all.append(objects.assign(cochlea=cochlea, model=model, group=group(model)))
            windows_all.append(windows.assign(cochlea=cochlea, model=model, group=group(model)))
            print(f"{cochlea} {model}: row {count['row']}, flagged {count['flagged']}, gap cells "
                  f"{count['gap_cells']}, extra {count['extra']} ({info['labeling']})")
    counts = save("rows_counts", pd.DataFrame(counts), output, models)
    save("rows_objects", pd.concat(objects_all, ignore_index=True), output, models)
    save("rows_windows", pd.concat(windows_all, ignore_index=True), output, models)
    columns = ["row", "count", "flagged_fraction", "merged", "fragment", "shape", "off_row", "gap_cells", "extra"]
    spread = (counts.groupby(["cochlea", "group"])[columns].agg(["mean", "std", "min", "max"]))
    spread.columns = ["_".join(column) for column in spread.columns]
    save("rows_spread", spread.reset_index(), output)
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.precision", 3):
        print(counts[["cochlea", "model"] + columns].to_string(index=False))


# Step stability.

def pair_kind(a, b):
    """The kind of a model pair in the step `stability`, and the pair in the order of the table.

    Kinds: within a replicate group ('v11-x', 'v12-x'), 'against_v11b' (v11b first), 'between' the replicate
    groups, and 'ensemble_member' (the ensemble first). Other pairs give the kind None.
    """
    if group(a) == group(b) and group(a) in ("v11-x", "v12-x"):
        return group(a), a, b
    if "v11b" in (a, b):
        return "against_v11b", "v11b", b if a == "v11b" else a
    if {group(a), group(b)} == {"v11-x", "v12-x"}:
        return "between", a, b
    if b in ENSEMBLE_MEMBERS.get(a, ()):
        return "ensemble_member", a, b
    if a in ENSEMBLE_MEMBERS.get(b, ()):
        return "ensemble_member", b, a
    return None, a, b


def step_stability(output, models):
    objects = load("rows_objects", output)
    classes, sizes = [], []
    for cochlea in COCHLEAE:
        for model in models:
            table = s3_table(cochlea, source(model))
            _, row_ids, path, _, _, _ = model_row(cochlea, model)
            labeled = cu.count_classes(table, row_ids, path, MAX_PATH_DEVIATION, MIN_IHC_SIZE)
            counts = labeled["class"].value_counts()
            classes.append({"cochlea": cochlea, "model": model, "group": group(model), "instances": len(table),
                            **{name: int(counts.get(name, 0)) for name in cu.COUNT_CLASSES},
                            "center_threshold": (MODELS[model][2] or (np.nan,))[0]})
            off_row = table[labeled["class"] != "row"].assign(distance=labeled["distance"])
            for (distance_bin, size_bin), part in off_row.groupby(
                    [pd.cut(off_row["distance"], [0, 15, 50, 100, np.inf], include_lowest=True),
                     pd.cut(off_row["n_pixels"], [0, 1000, 5000, 20000, np.inf], include_lowest=True)],
                    observed=True):
                sizes.append({"cochlea": cochlea, "model": model, "group": group(model),
                              "distance_um": str(distance_bin), "n_pixels": str(size_bin), "instances": len(part)})
    classes = pd.DataFrame(classes)
    save("stability_classes", classes, output)
    save("stability_off_row", pd.DataFrame(sizes), output)

    spread = []
    for cochlea, part in classes.groupby("cochlea"):
        for group_name, names in (("v11-x", V11_X), ("v12-x", V12_X)):
            selected = part[part["model"].isin(names)].set_index("model").loc[[n for n in names if n in models]]
            for column in ("instances",) + cu.COUNT_CLASSES:
                values = selected[column].to_numpy(float)
                spread.append({"cochlea": cochlea, "group": group_name, "class": column, "models": len(values),
                               "mean": values.mean(), "sd": values.std(ddof=1), "range": np.ptp(values),
                               "range_of_4": cu.mean_subset_range(values, 4) if len(values) >= 4 else np.nan})
    spread = pd.DataFrame(spread)
    save("stability_spread", spread, output)

    pairs = []
    row_objects = objects[objects["class"] != "extra"]
    for cochlea in COCHLEAE:
        rows = {model: row_objects[(row_objects["cochlea"] == cochlea) & (row_objects["model"] == model)]
                .reset_index(drop=True) for model in models}
        for a, b in itertools.combinations(models, 2):
            kind, a, b = pair_kind(a, b)
            if kind is None:
                continue
            index_a, index_b = cu.match_instances(rows[a], rows[b])
            ratio = rows[b]["n_pixels"].to_numpy(float)[index_b] / rows[a]["n_pixels"].to_numpy(float)[index_a]
            record = {"cochlea": cochlea, "a": a, "b": b, "kind": kind, "n_a": len(rows[a]), "n_b": len(rows[b]),
                      "matched": len(index_a), "agreement": 2 * len(index_a) / (len(rows[a]) + len(rows[b])),
                      "median_size_ratio_b_to_a": float(np.median(ratio)) if len(ratio) else np.nan}
            for name, rows_x, index in (("a", rows[a], index_a), ("b", rows[b], index_b)):
                unmatched = rows_x.drop(index=index)
                for cls, n in unmatched["class"].value_counts().items():
                    record[f"unmatched_{name}_{cls}"] = int(n)
                for position, n in unmatched["position"].value_counts().items():
                    record[f"unmatched_{name}_{position}"] = int(n)
            pairs.append(record)
    pairs = pd.DataFrame(pairs).fillna(0)
    save("stability_pairs", pairs, output)
    agreement = (pairs.groupby(["kind", "cochlea"])["agreement"].agg(["mean", "min", "max", "size"])
                 .reset_index())
    save("stability_agreement", agreement, output)
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.precision", 3):
        print(classes.to_string(index=False))
        print(spread[spread["class"].isin(["instances", "row", "near", "far", "near_small", "far_small"])]
              .pivot_table(index=["cochlea", "class"], columns="group", values=["range", "range_of_4", "sd"])
              .to_string())
        print(agreement.to_string(index=False))
        against = pairs[pairs["kind"] == "against_v11b"]
        print(against[["cochlea", "a", "b", "agreement", "median_size_ratio_b_to_a"]].to_string(index=False))


# Step sweep.

# The T sweep of v12-ens (sbatch files 2026-12-14_sbatch_{predict,segment}_IHC_v12-ens_T_sweep): one prediction per
# T cochlea, the production watershed at several combinations, the MoBIE default table and the T planes of each.
SWEEP_MODEL = "v12-ens"
SWEEP_SOURCE = MODELS[SWEEP_MODEL][1]
SWEEP = os.path.join(REPOSITORY, "T_sweep")
# The count columns of a row in the sweep, summed over the cochleae in the summary.
SWEEP_COUNTS = ["instances", "row", "not_in_row", "merged", "merge_errors", "fragments", "split_events",
                "single_fragments", "error_events", "off_row", "flagged_no_shape", "gap_cells", "extra", "near",
                "near_small", "far", "far_small"]
PARAMETER_NAMES = {"center_distance_threshold": "center", "boundary_distance_threshold": "boundary",
                   "distance_smoothing": "smoothing"}


def sweep_records(output):
    """The earlier T runs of SWEEP_MODEL that a sweep combination must reproduce: combination -> (run, folder).

    The folder holds the rows_counts and T_planes tables of the run: RESULTS for the rerun at the MODELS
    combination (2026-12-14), the record folder for the run at DEFAULT (2026-12-13).
    """
    return {tuple(MODELS[SWEEP_MODEL][2]): ("rerun", RESULTS),
            DEFAULT: ("fallback", os.path.join(output, "fallback_0.5-0.6-0.6"))}


def sweep_folders(sweep):
    """The combination folders of the sweep: {(cochlea, combination): folder}.

    Raises:
        ValueError: If a T cochlea has no folder or other combinations than the others.
        FileNotFoundError: If a combination folder has no 'default.tsv'.
    """
    folders = {}
    for cochlea in COCHLEAE:
        for folder in sorted(glob(os.path.join(sweep, cochlea, "sweep", "c*"))):
            folders[cochlea, cu.parse_combination(os.path.basename(folder))] = folder
    per_cochlea = {cochlea: frozenset(values for c, values in folders if c == cochlea) for cochlea in COCHLEAE}
    if not folders or len(set(per_cochlea.values())) != 1:
        found = {cochlea: len(values) for cochlea, values in per_cochlea.items()}
        raise ValueError(f"{sweep} needs the same combinations for each T cochlea; combinations found: {found}.")
    missing = [folder for folder in folders.values() if not os.path.exists(os.path.join(folder, "default.tsv"))]
    if missing:
        raise FileNotFoundError(f"No default.tsv in {missing}.")
    return folders


def sweep_row(cochlea, folder, screen):
    """The replayed row of one sweep combination and its row measures (without the class 'shape')."""
    table = pd.read_csv(os.path.join(folder, "default.tsv"), sep="\t")
    labeled, row_ids, path, path_components, components, seed_components = replay_row(cochlea, table, SWEEP_SOURCE)
    # No segmentation volume, so no ellipsoids: the screen gives no instance the class 'shape'.
    objects, _ = ihc_row_quality(labeled, components, None, max_path_distance=MAX_PATH_DEVIATION, path=path,
                                 path_components=path_components, **screen)
    row = objects[objects["class"] != "extra"]
    classes = cu.count_classes(table, row_ids, path, MAX_PATH_DEVIATION, MIN_IHC_SIZE)["class"].value_counts()
    length = float(arc_length(path)[-1])
    events = cu.error_events(row)
    off_row = int((row["class"] == "off_row").sum())
    record = {"instances": len(table), "row": len(row), "not_in_row": len(table) - len(row), **events,
              "off_row": off_row, "flagged_no_shape": events["merged"] + events["fragments"] + off_row,
              "gap_cells": int(row["missed"].sum()), "extra": int((objects["class"] == "extra").sum()),
              **{name: int(classes.get(name, 0)) for name in cu.COUNT_CLASSES if name != "row"},
              "row_length_um": length, "row_per_mm": 1000 * len(row) / length,
              "path_components": str(seed_components)}
    return record, row_ids


def sweep_v_scores(combinations, extra_results, splits_folder):
    """The V scores of SWEEP_MODEL at the sweep combinations, from its gridsearch results.

    Per combination: the mean Dice and F1 over the V crops, the rank of the mean Dice in the grid (1 = best), the
    mean Dice per source (`domains`), and the paired delta against DEFAULT per animal (`animal_delta`), for the Dice
    and the F1.
    """
    tables, _, info, setting, n_shared = v_tables(extra_results, splits_folder, list(extra_results))
    table = tables[SWEEP_MODEL]
    info["domain"] = domains(info)
    means = grid_means(table)
    f1 = table.groupby(list(cu.PARAMETERS))["f1"].mean()
    f1.index = f1.index.map(lambda key: tuple(np.round(key, 6)))
    sources = {name: grid_means(table[table["crop"].isin(info.index[info["domain"] == name])])
               for name in sorted(info["domain"].unique())}
    records = []
    for values in combinations:
        key = tuple(np.round(values, 6))
        if key not in means.index:
            raise ValueError(f"The V grid of {SWEEP_MODEL} has no combination {combination_name(values)}.")
        record = {"combination": combination_name(values), "v_dice": float(means.loc[key]),
                  "v_rank": rank_of(means, values), "v_combinations": len(means), "v_f1": float(f1.loc[key]),
                  **{f"v_dice_{name}": float(source_means.loc[key]) for name, source_means in sources.items()}}
        for metric in ("dice", "f1"):
            delta = column_at(table, values, metric) - column_at(table, DEFAULT, metric)
            result = animal_delta(delta, info.loc[delta.index, "animal"])
            record.update({f"v_{metric}_{name}_vs_default": result[name]
                           for name in ("delta", "ci_low", "ci_high", "t_low", "t_high", "positive_animals",
                                        "p_signflip")})
        records.append(record)
    print(f"V: {SWEEP_MODEL} on {table['crop'].nunique()} crops, {n_shared} combinations, min_size "
          f"{setting['min_size']}.")
    return pd.DataFrame(records)


def sweep_factors(frame, measures):
    """The effect of each parameter: the combinations that differ only in it, its highest minus its lowest value.

    Args:
        frame: One row per cochlea and combination, with 'cochlea', the PARAMETERS columns and `measures`.
        measures: The columns to compare.

    Returns:
        One row per parameter, pair and cochlea, with 'delta_<measure>' (the value at the highest minus the value
        at the lowest value of the parameter).
    """
    records = []
    for parameter in cu.PARAMETERS:
        others = [name for name in cu.PARAMETERS if name != parameter]
        for fixed, part in frame.groupby(others):
            levels = np.sort(part[parameter].unique())
            if len(levels) < 2:
                continue
            low = part[np.isclose(part[parameter], levels[0])].set_index("cochlea")
            high = part[np.isclose(part[parameter], levels[-1])].set_index("cochlea")
            fixed_name = ", ".join(f"{PARAMETER_NAMES[name]} {value:g}" for name, value in zip(others, fixed))
            for cochlea in low.index:
                records.append({"parameter": PARAMETER_NAMES[parameter], "low": levels[0], "high": levels[-1],
                                "fixed": fixed_name, "cochlea": cochlea,
                                **{f"delta_{m}": high.loc[cochlea, m] - low.loc[cochlea, m] for m in measures}})
    return pd.DataFrame(records)


def check_sweep_records(rows, planes, s3_equal, output):
    """Print whether the sweep reproduces the rows and the T plane scores of the earlier runs (`sweep_records`)."""
    columns = {"instances": "instances", "row": "row", "merged": "merged", "fragment": "fragments",
               "gap_cells": "gap_cells"}
    for values, (run, folder) in sweep_records(output).items():
        name = combination_name(values)
        own_rows = rows[rows["combination"] == name].set_index("cochlea")
        if own_rows.empty:
            print(f"WARNING: the sweep has no combination {name} of the {run} run.")
            continue
        counts = pd.read_csv(os.path.join(folder, results_name("rows_counts")), sep="\t")
        counts = counts[counts["model"] == SWEEP_MODEL].set_index("cochlea")
        differ = [f"{cochlea} {column}: {counts.loc[cochlea, column]} against {own_rows.loc[cochlea, own]}"
                  for cochlea in own_rows.index for column, own in columns.items()
                  if counts.loc[cochlea, column] != own_rows.loc[cochlea, own]]
        recorded = pd.read_csv(os.path.join(folder, results_name("T_planes")), sep="\t")
        recorded = recorded[recorded["model"] == SWEEP_MODEL].set_index(["name", "subset"])[["tp", "fp", "fn"]]
        own_planes = planes[planes["combination"] == name].set_index(["name", "subset"])[["tp", "fp", "fn"]]
        recorded = recorded.reindex(own_planes.index)
        differ += [f"plane {index}" for index in own_planes.index[(own_planes != recorded).any(axis=1)]]
        if differ:
            print(f"WARNING: {name} differs from the {run} run ({folder}): " + "; ".join(differ))
        else:
            print(f"{name} reproduces the {run} run: instances, row, merged, fragments and gap cells in "
                  f"{len(own_rows)} cochleae, tp/fp/fn of {len(own_planes)} plane scores.")
    differ = [cochlea for cochlea, equal in s3_equal.items() if not equal]
    if differ:
        print(f"WARNING: the row of {combination_name(MODELS[SWEEP_MODEL][2])} differs from the S3 row of "
              f"{SWEEP_SOURCE} in {differ}.")
    elif s3_equal:
        print(f"{combination_name(MODELS[SWEEP_MODEL][2])}: the row ids equal the S3 row of {SWEEP_SOURCE} in "
              f"{len(s3_equal)} cochleae.")


def step_sweep(output, sweep, extra_results, splits_folder):
    """The T sweep of SWEEP_MODEL: which watershed parameter changes the errors on the iDISCO rows?

    T is a diagnostic here, not a selection set (REPORT, section "The T sweep"). Per cochlea and combination, the
    row is replayed with the settings and along the row path of SWEEP_SOURCE (`replay_row`). Measures: the row
    screen of `ihc_row_quality` without the class 'shape' (no segmentation volumes, so no ellipsoids), the error
    events (`comparison_utils.error_events`), the count classes, and the T planes (`score_plane` of the row
    labels). With `extra_results` (the gridsearch results of SWEEP_MODEL and REFERENCE on one grid), also the V
    scores of each combination (`sweep_v_scores`).

    Tables: T_sweep_rows (cochlea x combination), T_sweep_planes (plane x combination x subset), T_sweep_summary
    (per combination, summed over the cochleae) and T_sweep_factors (`sweep_factors`, per cochlea and 'all').
    """
    if extra_results and (SWEEP_MODEL not in extra_results or REFERENCE not in extra_results):
        raise ValueError(f"The V scores need the gridsearch results of {SWEEP_MODEL} and {REFERENCE} on one grid "
                         f"(-r {REFERENCE}=... {SWEEP_MODEL}=...).")
    folders = sweep_folders(sweep)
    screen = load_method()["screen"]
    planes_by_cochlea = {}
    for plane_info, annotations in plane_annotations():
        planes_by_cochlea.setdefault(plane_info["cochlea"], []).append((plane_info, annotations))
    rerun = tuple(MODELS[SWEEP_MODEL][2])
    row_records, plane_records, s3_equal = [], [], {}
    for (cochlea, values), folder in sorted(folders.items()):
        name = combination_name(values)
        info = {"cochlea": cochlea, "combination": name, **combination(values)}
        record, row_ids = sweep_row(cochlea, folder, screen)
        if np.allclose(values, rerun):
            s3_equal[cochlea] = np.array_equal(row_ids, production_row(cochlea, SWEEP_SOURCE)[1])
        own_planes = []
        for plane_info, annotations in planes_by_cochlea[cochlea]:
            z = plane_info["z"]
            plane = tifffile.imread(os.path.join(folder, "planes", f"{cochlea}_{os.path.basename(folder)}_z{z}.tif"))
            labels = np.where(np.isin(plane, row_ids), plane, 0).astype("int64")
            for subset, scores in subset_scores(labels, annotations, plane_info).items():
                own_planes.append({**info, "name": plane_info["name"], "z": z, "subset": subset, **scores})
        plane_records += own_planes
        own_planes = pd.DataFrame(own_planes)
        scores = pooled(amended(own_planes[own_planes["subset"] == "all"]))
        record.update({"t_f1": scores["f1"], "t_precision": scores["precision"], "t_recall": scores["recall"]})
        row_records.append({**info, **record})
        print(f"{cochlea} {name}: row {record['row']}, error events {record['error_events']} (merge "
              f"{record['merge_errors']}, split {record['split_events']}, single {record['single_fragments']}), "
              f"T F1 {scores['f1']:.3f}")
    rows, planes = pd.DataFrame(row_records), pd.DataFrame(plane_records)
    check_sweep_records(rows, planes, s3_equal, output)

    combinations = sorted({values for _, values in folders}, key=lambda values: (values[1], values[0], values[2]))
    summary = []
    for values in combinations:
        name = combination_name(values)
        part = rows[rows["combination"] == name]
        selected = planes[planes["combination"] == name]
        record = {"combination": name, **combination(values), **part[SWEEP_COUNTS].sum().to_dict()}
        record["flagged_fraction_no_shape"] = record["flagged_no_shape"] / record["row"]
        for measure, measured in (("amended", amended(selected)), ("frozen", selected)):
            for subset in ("all", "no_overlap"):
                scores = pooled(measured[measured["subset"] == subset])
                suffix = "" if (measure, subset) == ("amended", "all") else f"_{measure}_{subset}"
                if suffix:
                    record[f"t_f1{suffix}"] = scores["f1"]
                else:
                    record.update({f"t_{key}": scores[key] for key in ("f1", "precision", "recall", "tp", "fp", "fn",
                                                                       "fn_miss", "fn_merge")})
        summary.append(record)
    summary = pd.DataFrame(summary)
    if extra_results:
        summary = summary.merge(sweep_v_scores(combinations, extra_results, splits_folder), on="combination")
    measures = ["error_events", "merge_errors", "split_events", "single_fragments", "fragments", "row", "t_f1"]
    factors = pd.concat([sweep_factors(rows, measures), sweep_factors(summary.assign(cochlea="all"), measures)],
                        ignore_index=True)
    save("T_sweep_rows", rows, output)
    save("T_sweep_planes", planes, output)
    save("T_sweep_summary", summary, output)
    save("T_sweep_factors", factors, output)

    per_cochlea = factors[factors["cochlea"] != "all"]
    effects = per_cochlea.groupby("parameter").agg(
        pairs=("delta_error_events", "size"), more_events=("delta_error_events", lambda d: int((d > 0).sum())),
        fewer_events=("delta_error_events", lambda d: int((d < 0).sum())),
        mean_delta_events=("delta_error_events", "mean"), mean_delta_fragments=("delta_fragments", "mean"),
        mean_delta_merge_errors=("delta_merge_errors", "mean"), mean_delta_t_f1=("delta_t_f1", "mean"))
    columns = ["combination", "error_events", "merge_errors", "split_events", "single_fragments", "fragments",
               "gap_cells", "not_in_row", "t_f1", "t_precision", "t_recall"]
    columns += [column for column in ("v_dice", "v_rank", "v_f1", "v_dice_delta_vs_default") if column in summary]
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.precision", 3):
        print(summary[columns].sort_values("error_events").to_string(index=False))
        print(rows.pivot(index="combination", columns="cochlea", values="error_events").to_string())
        print("Per parameter, the pairs of combinations that differ only in it (highest minus lowest value), per "
              "cochlea:")
        print(effects.to_string())


# Step annotations.

def crop_table():
    crops = pd.read_csv(CROPS_FILE, sep="\t")
    crops["species"] = np.where(crops["Name"].str.startswith("G-"), "gerbil", "mouse")
    crops["origin"] = np.where(crops["Source"] == "IHC_training_data_PELCOfHC", "pelcofhc",
                               "v11_" + crops["Split"])
    crops["pelcofhc_cochlea"] = crops["Name"].str.startswith(PELCOFHC_COCHLEAE)
    return crops.set_index("Name")


def contacts(annotation):
    """Per cell of an annotation: the number of voxel faces that touch another cell."""
    faces = np.zeros(int(annotation.max()) + 1, dtype="int64")
    for axis in range(3):
        a = np.moveaxis(annotation, axis, 0)
        first, second = a[:-1], a[1:]
        touch = (first > 0) & (second > 0) & (first != second)
        np.add.at(faces, first[touch], 1)
        np.add.at(faces, second[touch], 1)
    return faces


def step_annotations(output):
    crops = crop_table()
    cells = pd.read_csv(REFERENCE_CELLS, sep="\t")
    cells = cells[~cells["border"]].copy()
    screen = load_method()["screen"]
    cells["a_rel"] = cells["a"] / cells.groupby("crop")["a"].transform("median")
    cells["flag_size"] = (cells["n_rel"] < screen["size_range"][0]) | (cells["n_rel"] > screen["size_range"][1])
    cells["flag_axis"] = (cells["a_rel"] < screen["axis_range"][0]) | (cells["a_rel"] > screen["axis_range"][1])
    cells["flag_elongation"] = cells["elongation"] < screen["min_elongation"]
    cells["flag_angle"] = cells["axis_angle_neighbours"] > 30.0
    flags = ["flag_size", "flag_axis", "flag_elongation", "flag_angle"]
    cells["flagged"] = cells[flags].any(axis=1)
    cells["same_cochleae"] = cells["cochlea"].isin(["M_AMD_N142_R", "M_AMD_N75_L"])
    features = ["volume", "n_rel", "a", "b", "c", "elongation", "axis_angle_neighbours", "spacing", "vglut3_median",
                "length_axis_rel", "path_width_rel"]

    def summarize(frame, keys):
        grouped = frame.groupby(keys + ["cochlea"])
        per_cochlea = grouped[features].median().join(grouped[flags + ["flagged"]].mean().astype(float))
        per_cochlea["cells"] = grouped.size()
        summary = per_cochlea.groupby(keys).agg(["median", "min", "max"])
        summary.columns = ["_".join(column) for column in summary.columns]
        summary["cochleae"] = per_cochlea.groupby(keys).size()
        return per_cochlea.reset_index(), summary.reset_index()

    per_cochlea, summary = summarize(cells, ["species", "origin"])
    same_per_cochlea, same_summary = summarize(cells[cells["same_cochleae"]], ["origin"])
    save("annotations_cells", cells, output)
    save("annotations_per_cochlea", per_cochlea, output)
    save("annotations_summary", summary, output)
    save("annotations_same_cochleae", same_per_cochlea, output)

    contact_rows = []
    for name, crop in crops.iterrows():
        path = os.path.join(CROP_ROOT, crop["Split"], f"{name}_annotations.tif")
        annotation = annotation_cells({"name": name, "path": path})
        if annotation.max() == 0:
            continue
        faces = contacts(annotation)[1:]
        border = ep.border_cells(annotation)[1:]
        ids, sizes = np.unique(annotation[annotation > 0], return_counts=True)
        complete = ~border
        contact_rows.append({"crop": name, "origin": crop["origin"], "species": crop["species"],
                             "cochlea": crop["Cochlea"], "cells": int(complete.sum()),
                             "touching_fraction": float((faces[complete] > 0).mean()) if complete.any() else np.nan,
                             "median_contact_faces": float(np.median(faces[complete])) if complete.any() else np.nan,
                             "median_volume_px": float(np.median(sizes[complete])) if complete.any() else np.nan})
    contact_table = pd.DataFrame(contact_rows)
    save("annotations_contacts", contact_table, output)

    volume_rows = []
    split = pd.read_csv(os.path.join(RESULTS, "crop_split.tsv"), sep="\t").set_index("crop")
    for cochlea, part in cells.groupby("cochlea"):
        versions = split.loc[split["cochlea"] == cochlea, "model_version"].dropna().unique()
        if len(versions) != 1:
            continue
        models = [versions[0]] + ([source(m) for m in V11_X + V12_X] if cochlea in COCHLEAE else [])
        for segmentation in models:
            table = s3_table(cochlea, segmentation)
            index_cells, index_table = cu.match_points(part[["centroid_x", "centroid_y", "centroid_z"]],
                                                       table[COLUMNS], cu.MATCH_DISTANCE)
            for i, j in zip(index_cells, index_table):
                cell = part.iloc[i]
                volume_rows.append({"crop": cell["crop"], "cochlea": cochlea, "origin": cell["origin"],
                                    "in_sample": cell["in_sample"], "segmentation": segmentation,
                                    "annotated_volume": cell["volume"],
                                    "model_volume": table["n_pixels"].iloc[j] * VOXEL_SIZE ** 3})
    volumes = pd.DataFrame(volume_rows)
    volumes["ratio"] = volumes["annotated_volume"] / volumes["model_volume"]
    save("annotations_volumes", volumes, output)
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.precision", 3):
        print(summary[["species", "origin", "cochleae", "cells_median", "volume_median", "n_rel_median",
                       "elongation_median", "vglut3_median_median", "flagged_median", "flag_size_median",
                       "flag_axis_median"]].to_string(index=False))
        print(same_summary[["origin", "cochleae", "cells_median", "volume_median", "flagged_median"]].to_string(
            index=False))
        contact_columns = ["touching_fraction", "median_contact_faces", "median_volume_px"]
        print(contact_table.groupby(["species", "origin"])[contact_columns].median().to_string())
        print(volumes.groupby(["segmentation", "origin", "in_sample"])["ratio"]
              .agg(["size", "median", lambda v: np.percentile(v, 25), lambda v: np.percentile(v, 75)])
              .to_string())


# Step cells.

def original_ids(annotation_path, cells):
    """The label id in the annotation file (as napari shows it) of each cell of `annotation_cells`."""
    raw = tifffile.imread(annotation_path)
    ids = {}
    for cell in np.unique(cells[cells > 0]):
        values, counts = np.unique(raw[cells == cell], return_counts=True)
        ids[int(cell)] = int(values[np.argmax(counts)])
    return ids


def step_cells(output, crops_folder, splits_folder):
    crops = crop_table()
    model_folders = sorted(folder for folder in glob(os.path.join(crops_folder, "*")) if os.path.isdir(folder))
    if not model_folders:
        raise FileNotFoundError(f"No model folders in {crops_folder}. Download the output of the cluster job.")
    models = [os.path.basename(folder) for folder in model_folders]
    trained = {model: training_crops(model, splits_folder) if model in CHECKPOINTS or model in ENSEMBLE_MEMBERS
               else set() for model in models}
    names = sorted({os.path.splitext(os.path.basename(path))[0] for folder in model_folders
                    for path in glob(os.path.join(folder, "*.tif"))} & set(crops.index))
    # Crop by crop, so that only one annotation is in memory (a mouse crop is 512 x 512 x 256 pixels).
    scores, cells, ids = [], [], {}
    for index, name in enumerate(names, 1):
        crop = crops.loc[name]
        annotation_path = os.path.join(CROP_ROOT, crop["Split"], f"{name}_annotations.tif")
        gt = annotation_cells({"name": name, "path": annotation_path})
        ids[name] = original_ids(annotation_path, gt)
        print(f"{index}/{len(names)} {name}: {int(gt.max())} cells", flush=True)
        if gt.max() == 0:
            continue
        for model, folder in zip(models, model_folders):
            path = os.path.join(folder, f"{name}.tif")
            if not os.path.exists(path):
                continue
            crop_scores, crop_cells = ep.instance_scores(tifffile.imread(path), gt)
            # v12-x and v12-ens trained on every train crop of IHC_v12; the v11 models on the v11 train crops and,
            # by their split files, maybe on V crops.
            v12_model = model in V12_FAMILY
            in_training = ((crop["Split"] == "train" and (v12_model or crop["origin"] != "pelcofhc"))
                           or name in trained[model])
            info = {"model": model, "group": group(model), "crop": name, "origin": crop["origin"],
                    "split": crop["Split"], "species": crop["species"], "in_training": bool(in_training)}
            scores.append({**info, **crop_scores})
            cells.append(crop_cells.assign(**info))
    scores, cells = pd.DataFrame(scores), pd.concat(cells, ignore_index=True)
    cells["annotation_id"] = [ids[crop].get(int(cell)) for crop, cell in zip(cells["crop"], cells["cell"])]
    save("cells_scores", scores, output)
    save("cells_cells", cells, output)

    suspects = []
    for (origin, split_name), part in cells.groupby(["origin", "split"]):
        for judge_name, judges in (("v11_family", V11_FAMILY), ("v12_family", V12_FAMILY)):
            independent = part[~part["in_training"]]
            table = cu.suspect_cells(independent, judges)
            if table.empty:
                continue
            table = table.assign(origin=origin, split=split_name, judges_set=judge_name)
            suspects.append(table)
    suspects = pd.concat(suspects, ignore_index=True)
    suspects["annotation_id"] = [ids[crop].get(int(cell)) for crop, cell in zip(suspects["crop"], suspects["cell"])]
    save("cells_suspects", suspects, output)
    rates = (suspects.groupby(["judges_set", "origin", "split"])
             .agg(cells=("cell", "size"), suspects=("suspect", "sum"), suspect_rate=("suspect", "mean"))
             .reset_index())
    save("cells_suspect_rates", rates, output)
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.precision", 3):
        print(scores.groupby(["group", "origin", "split", "in_training"])[["f1", "f1_75", "merges", "splits"]]
              .mean().to_string())
        print(rates.to_string(index=False))
        top = suspects[suspects["suspect"]].sort_values(["judges_set", "crop", "cell"])
        print(top[["judges_set", "crop", "annotation_id", "judges", "cause", "same_cause"]].to_string(index=False))


def parse_results(values):
    """Map the '<model>=<folder>[,<folder>...]' arguments to model -> list of result folders."""
    results = {}
    for value in values or []:
        name, separator, folders = value.partition("=")
        if not separator or name not in MODELS or not folders:
            raise ValueError(f"Expected '<model>=<folder>[,<folder>...]' with a model of MODELS, got {value!r}.")
        results[name] = folders.split(",")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=["v", "validity", "planes", "rows", "stability", "sweep", "annotations",
                                         "cells", "figures"])
    parser.add_argument("-o", "--output", default=OUTPUT)
    parser.add_argument("-r", "--results", nargs="*", default=None,
                        help="More gridsearch result folders as '<model>=<folder>[,<folder>...]' (steps v, validity "
                             "and sweep), e.g. the downloaded results of the cluster job for v11-1..4 and the "
                             "ensembles. The folders of one model are merged, e.g. one folder per block of center "
                             "thresholds. They replace the default folder of the model.")
    parser.add_argument("--splits", default=None,
                        help="The folder of the split files <checkpoint folder>.json of the cluster job (steps v, "
                             "validity, sweep and cells). A model does not score V crops of its training split.")
    parser.add_argument("--crops", default=None,
                        help="The folder of the crop predictions <model>/<crop>.tif (step cells). "
                             "Default: <output>/crops.")
    parser.add_argument("--models", nargs="*", default=None,
                        help="The models of the steps v, validity, rows and stability. Default: all models with "
                             "results (v), VALIDITY_MODELS (validity), ROW_MODELS (rows, stability).")
    parser.add_argument("--sweep", default=SWEEP,
                        help="The downloaded T sweep (step sweep): <cochlea>/sweep/c<center>_b<boundary>_s<smoothing>/ "
                             "with default.tsv and planes/. Default: T_sweep in the repository root.")
    parser.add_argument("--label", default="V",
                        help="The name of the tables of the steps v and validity, e.g. V2 for a search on another "
                             "grid. Default: V.")
    args = parser.parse_args()

    if args.step == "v":
        step_v(args.output, parse_results(args.results), args.splits, args.models, args.label)
    elif args.step == "validity":
        step_validity(args.output, parse_results(args.results), args.splits, args.models, args.label)
    elif args.step == "planes":
        step_planes(args.output)
    elif args.step == "rows":
        step_rows(args.output, args.models or ROW_MODELS)
    elif args.step == "stability":
        step_stability(args.output, args.models or ROW_MODELS)
    elif args.step == "sweep":
        step_sweep(args.output, args.sweep, parse_results(args.results), args.splits)
    elif args.step == "annotations":
        step_annotations(args.output)
    elif args.step == "cells":
        step_cells(args.output, args.crops or os.path.join(args.output, "crops"), args.splits)
    elif args.step == "figures":
        import model_comparison_figures
        model_comparison_figures.main(args.output)


if __name__ == "__main__":
    main()
