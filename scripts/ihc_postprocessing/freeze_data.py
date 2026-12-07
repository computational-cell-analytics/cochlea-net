"""Freeze the data of the IHC count post-processing (step 0 of the IHC post-processing to-do).

Writes to results/ (README.md, section 14):
- crop_split.tsv: one row per crop of the IHC_v12 training data (common.CROP_ROOT): the set, the strata, the
  verified position, the cell counts, the IHC row and the synapse detections of its cochlea;
- plane_overlap.tsv: the points of the IHC test planes (evaluate_planes.py) inside the crops of the test cochleae;
- set_c.tsv: set C, the basal crops of M_AMD_000126_R with Martin's viable IHC_v11 ids, against the IHC_v11b row.

Sets: D = train crops with a position, V = val crops with a position, T = crops of the test cochleae. Crops
without a position and empty crops are excluded.
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
import tifffile
from scipy.spatial import cKDTree

from flamingo_tools.annotation.crop_reference import (
    crop_candidates, locate_crop, open_source, position_hypotheses, read_padded,
)
from flamingo_tools.export_data.utils import parse_crop_file, source_types
from flamingo_tools.s3_utils import default_table_path, read_table

from common import (
    COLUMNS, CROP_ROOT, REPOSITORY, ROW_REPLAY, SPLIT_FILE, TEST_COCHLEAE, VOXEL_SIZE, annotation_cells,
    model_version, production_row, species_of,
)
from evaluate_planes import ANNOTATIONS, evaluation_planes

RESULTS = os.path.dirname(SPLIT_FILE)
# The meaning of the matched position hypothesis of `position_hypotheses`.
CONVENTIONS = ["center_um_xyz", "center_px_zyx", "export_box_end", "export_box_start"]
IHC_V10_CROPS = os.path.join(REPOSITORY, "doc", "data", "IHC_v10.tsv")
# The unfiltered synapse_v3 detections on S3 come from runs without a detection mask (all before the masked
# detection of 2026-09-17; sbatch files in the job archive). They cover the whole volume.
SYNAPSE_SOURCE = "synapse_v3"
# The largest median distance in um from the IHC row anchors to the nearest detection for aligned detections. An
# aligned table gives about 7 um (G_EK_000233_L), a misaligned one 40-70 um (G_LR_000234_L).
MAX_ANCHOR_DISTANCE = 15.0

SET_C_ROOT = os.path.expanduser("~/Documents/lightsheet-cochlea/synapse_MAMD126R_high_CTBP2")
SET_C_COCHLEA = "M_AMD_000126_R"
# Martin's viable IHC_v11 ids of the set C crops (2026-12-07). Use them to find row instances that are not IHCs,
# not as shape references: the listed cells are partial too. 1704 and 1705 are two parts of one cell.
SET_C = {
    "M-AMD-000126-R_crop_0633-0256-0218": {},
    "M-AMD-000126-R_crop_0810-0287-0351": {1377: "ihc", 1252: "probable_ihc"},
    "M-AMD-000126-R_crop_0863-0306-0414": {1377: "ihc", 1394: "ihc", 1387: "ihc", 1398: "ihc"},
    "M-AMD-000126-R_crop_0905-0338-0480": {1609: "ihc", 1506: "ihc", 1504: "ihc", 1501: "ihc", 1398: "ihc",
                                           1610: "partial", 1608: "partial"},
    "M-AMD-000126-R_crop_0925-0360-0523": {1707: "ihc", 1706: "ihc", 1704: "split", 1705: "split", 1703: "ihc",
                                           1702: "ihc", 1611: "ihc"},
}


def ihc_v10_train_crops():
    table = pd.read_csv(IHC_V10_CROPS, sep="\t")
    return set(table.loc[table["Dataset"] == "train", "Standardized"])


def located(name, image):
    """The verified crop start in pixels, (z, y, x) order, the position convention and if S3 confirmed it."""
    info, sources = locate_crop(name, image)
    if info is None:
        raise RuntimeError(f"{name}: the crop position is not found on S3.")
    _, triplet, stain, _ = crop_candidates(name)
    hypotheses = position_hypotheses(triplet, image.shape, VOXEL_SIZE)
    return np.array(info.start), CONVENTIONS[hypotheses.index(tuple(info.start))], stain in sources


def synapse_check(cochlea, segmentation):
    """The unit of the x, y, z columns of the S3 synapse_v3 table and the check of its alignment.

    The unit is 'pixel' (tables written before 2026-01-07) if a coordinate exceeds the volume extent in um, else
    'um'. The detections are aligned if the median distance from the IHC row anchors to the nearest detection is
    at most MAX_ANCHOR_DISTANCE um. The table of G_LR_000234_L fits the volume in neither unit and axis order
    (2026-12-07): it comes from another volume of the cochlea.

    Returns:
        The unit (None without a usable table), the number of detections and the median anchor distance in um.
    """
    if SYNAPSE_SOURCE not in source_types(cochlea):
        return None, 0, np.nan
    detections = read_table(default_table_path(cochlea, SYNAPSE_SOURCE, s3=True), s3=True)
    extent = np.array(open_source(cochlea, segmentation).shape[::-1]) * VOXEL_SIZE
    maximum = detections[["x", "y", "z"]].max().values
    unit = "pixel" if (maximum > 1.02 * extent).any() else "um"
    points = detections[["x", "y", "z"]].values * (VOXEL_SIZE if unit == "pixel" else 1.0)
    table, row_ids, _ = production_row(cochlea, segmentation)
    anchors = table.set_index("label_id").loc[row_ids, COLUMNS].values
    distance = float(np.median(cKDTree(points).query(anchors)[0]))
    usable = (points.max(axis=0) <= 1.02 * extent).all() and distance <= MAX_ANCHOR_DISTANCE
    return (unit if usable else None), len(detections), distance


def crop_split():
    crops = pd.read_csv(os.path.join(CROP_ROOT, "crops.tsv"), sep="\t")
    v10_train = ihc_v10_train_crops()
    cochleae = {}
    rows = []
    for crop in crops.itertuples():
        name, split = crop.Name, crop.Split
        cochlea = crop.Cochlea.replace("-", "_")
        origin = "pelcofhc" if crop.Source == "IHC_training_data_PELCOfHC" else f"v11_{split}"
        version = model_version(cochlea)
        row = {"crop": name, "cochlea": cochlea, "animal": re.sub(r"_[LR]$", "", cochlea),
               "species": species_of(cochlea), "folder_split": split, "origin": origin, "model_version": version,
               "in_sample": (origin == "v11_train") if version in ("IHC_v11b", "IHC_v11") else name in v10_train,
               "reference_from_model": origin == "pelcofhc"}
        if parse_crop_file(name) is None:
            rows.append({**row, "set": "excluded", "reason": "no position"})
            continue
        if name.endswith("_empty"):
            rows.append({**row, "set": "excluded", "reason": "empty"})
            continue
        row["set"] = "T" if cochlea in TEST_COCHLEAE else {"train": "D", "val": "V"}[split]
        image = tifffile.imread(os.path.join(CROP_ROOT, split, f"{name}.tif"))
        start, convention, checked = located(name, image)
        info = {"name": name, "path": os.path.join(CROP_ROOT, split, f"{name}_annotations.tif")}
        cells = annotation_cells(info)
        shape = np.array(cells.shape)
        border = np.zeros(int(cells.max()) + 1, dtype=bool)
        for axis in range(3):
            for index in (0, shape[axis] - 1):
                border[np.unique(np.take(cells, index, axis=axis))] = True
        n_cells = int(cells.max())
        if cochlea not in cochleae:
            production_row(cochlea)
            only_s3, only_replay = ROW_REPLAY[(cochlea, version)]
            unit, n_detections, distance = synapse_check(cochlea, version)
            cochleae[cochlea] = {"row_replay": "equal" if not (only_s3 or only_replay) else
                                 f"differs: {len(only_s3)} only S3, {len(only_replay)} only replay",
                                 "synapse_source": SYNAPSE_SOURCE if unit else None, "synapse_units": unit,
                                 "n_detections": n_detections, "synapse_anchor_distance": distance}
        rows.append({**row, "reason": None, "start_z": start[0], "start_y": start[1], "start_x": start[2],
                     "shape_z": shape[0], "shape_y": shape[1], "shape_x": shape[2], "position": convention,
                     "position_checked": checked, "n_cells": n_cells,
                     "n_complete": n_cells - int(border[1:].sum()), **cochleae[cochlea]})
        print(f"{name}: set {row['set']}, {version}, start {start.tolist()} ({convention}), {n_cells} cells")
    return pd.DataFrame(rows)


def plane_overlap(split):
    """The points of the test planes inside the crops of the same cochlea."""
    rows = []
    for plane in evaluation_planes(ANNOTATIONS):
        points = pd.read_csv(plane["path"])[["axis-1", "axis-2"]].values
        for crop in split[(split["set"] == "T") & (split["cochlea"] == plane["cochlea"])].itertuples():
            low = np.array([crop.start_z, crop.start_y, crop.start_x])
            high = low + np.array([crop.shape_z, crop.shape_y, crop.shape_x])
            if not low[0] <= plane["z"] < high[0]:
                continue
            inside = np.all((points >= low[1:]) & (points < high[1:]), axis=1)
            rows.append({"plane": plane["name"], "cochlea": plane["cochlea"], "z": plane["z"], "crop": crop.crop,
                         "folder_split": crop.folder_split, "n_points": len(points), "n_inside": int(inside.sum()),
                         "point_index": " ".join(map(str, np.flatnonzero(inside)))})
    return pd.DataFrame(rows)


def _overlaps(source, target, source_id):
    """The target ids under a source label and the fraction of the source voxels that each holds."""
    ids, counts = np.unique(target[source == source_id], return_counts=True)
    return pd.Series(counts / counts.sum(), index=ids).sort_values(ascending=False)


def set_c():
    """Martin's viable IHC_v11 ids of set C against the IHC_v11b row of M_AMD_000126_R.

    - kind 'listed_id': a viable IHC_v11 id, the IHC_v11b instance that holds most of it and if it is a row
      instance;
    - kind 'row_instance': an IHC_v11b row instance in the crop, the IHC_v11 id that holds most of it and its
      status ('not_listed' and 'background' are candidates for row instances that are not IHCs).
    The crops overlap, so the status of a row instance comes from the ids of all crops.
    """
    crops = pd.read_csv(os.path.join(SET_C_ROOT, "crops.tsv"), sep="\t").set_index("crop_prefix")
    statuses = {v11_id: status for listed in SET_C.values() for v11_id, status in listed.items()}
    _, row_ids, _ = production_row(SET_C_COCHLEA, "IHC_v11b")
    rows = []
    for prefix, listed in SET_C.items():
        image = tifffile.imread(os.path.join(SET_C_ROOT, f"{prefix}_Vglut3.tif"))
        start, convention, _ = located(f"{prefix}_Vglut3", image)
        v11 = tifffile.imread(os.path.join(SET_C_ROOT, f"{prefix}_IHC-v11.tif"))
        v11b = read_padded(open_source(SET_C_COCHLEA, "IHC_v11b"), start, v11.shape).astype("int64")
        info = {"crop": prefix, "name": crops.loc[prefix, "name"], "start": " ".join(map(str, start))}
        for v11_id, status in listed.items():
            if not (v11 == v11_id).any():
                rows.append({**info, "kind": "listed_id", "v11_id": v11_id, "status": status, "v11b_id": None})
                continue
            overlap = _overlaps(v11, v11b, v11_id)
            best = int(overlap.index[0])
            rows.append({**info, "kind": "listed_id", "v11_id": v11_id, "status": status, "v11b_id": best,
                         "fraction": overlap.iloc[0], "v11b_in_row": best in set(row_ids),
                         "voxels_in_crop": int((v11 == v11_id).sum())})
        for v11b_id in np.intersect1d(np.unique(v11b), row_ids):
            overlap = _overlaps(v11b, v11, v11b_id)
            best = int(overlap.index[0])
            status = "background" if best == 0 else statuses.get(best, "not_listed")
            rows.append({**info, "kind": "row_instance", "v11b_id": int(v11b_id), "v11_id": best, "status": status,
                         "fraction": overlap.iloc[0], "v11b_in_row": True,
                         "voxels_in_crop": int((v11b == v11b_id).sum())})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-s", "--steps", nargs="+", choices=["split", "planes", "set_c"],
                        default=["split", "planes", "set_c"])
    args = parser.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    if "split" in args.steps:
        split = crop_split()
        split.to_csv(SPLIT_FILE, sep="\t", index=False)
        print(split.groupby(["set", "origin"]).agg(crops=("crop", "size"), animals=("animal", "nunique"),
                                                   cells=("n_cells", "sum")).to_string())
    if "planes" in args.steps:
        overlap = plane_overlap(pd.read_csv(SPLIT_FILE, sep="\t"))
        overlap.to_csv(os.path.join(RESULTS, "plane_overlap.tsv"), sep="\t", index=False)
        print(overlap.drop(columns="point_index").to_string(index=False))
    if "set_c" in args.steps:
        cases = set_c()
        cases.to_csv(os.path.join(RESULTS, "set_c.tsv"), sep="\t", index=False)
        print(cases.to_string(index=False))


if __name__ == "__main__":
    main()
