"""Write the files for a later analysis of the IHC shape along the tonotopic axis (to-do step 7).

Output folder (default `OUTPUT`; the folder has a README):
- reference_cells.tsv: one row per annotated cell (>= MIN_IHC_SIZE pixels) of the crops of the sets D, V and T
  (`common.gt_crops`). 'border' marks the cells that the crop cuts; only the other cells have the tip and path
  frame columns. The position columns come from the tonotopic mapping of the production row of the cochlea.
- cochleae.tsv: one row per cochlea of these crops.

Units: um, um^3, degree, kHz. Coordinates are in (x, y, z) order.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage
from scipy.spatial import cKDTree

from flamingo_tools.postprocessing.cochlea_mapping import tonotopic_mapping
from flamingo_tools.postprocessing.ihc_morphology import row_frame

from common import (
    COLUMNS, REPOSITORY, VOXEL_SIZE, annotation_cells, crop_info, gt_crops, model_version, processing_entries,
    production_row,
)
from shape_analysis import _angle, cell_geometry, find_tips, gt_row, load_gt

OUTPUT = os.path.expanduser("~/Documents/lightsheet-cochlea/ihc_shape_tonotopy")
COHORTS = os.path.join(REPOSITORY, "reproducibility", "cohorts.json")
# A row is complete if its length is at least this fraction of the median row length of the species.
COMPLETE_ROW = 0.9


def tonotopic_path(cochlea):
    """The central path of the tonotopic mapping of the production row, densified to 1 um.

    Returns the path points in um, (x, y, z) order, and the distance from the apex in um, the length fraction and
    the frequency at each point. OTOF cochleae use the OTOF map.
    """
    table, _, _ = production_row(cochlea)
    version = model_version(cochlea)
    entry = next(e for e in processing_entries(cochlea) if e["segmentation_channel"] == version)
    _, path = tonotopic_mapping(table, component_label=entry.get("component_list", [1]), cell_type="ihc",
                                animal="gerbil" if cochlea.startswith("G") else "mouse", otof="OTOF" in cochlea)
    path = path.sort_values("length[µm]")
    points = path[["x", "y", "z"]].values.astype(float)
    values = path[["length[µm]", "length_fraction", "frequency[kHz]"]].values
    steps = np.maximum(np.ceil(np.linalg.norm(np.diff(points, axis=0), axis=1)).astype(int), 1)
    fractions = np.concatenate([np.arange(n) / n for n in steps] + [np.zeros(1)])
    index = np.concatenate([np.full(n, i) for i, n in enumerate(steps)] + [np.array([len(points) - 1])])
    after = np.minimum(index + 1, len(points) - 1)
    dense_points = points[index] + fractions[:, None] * (points[after] - points[index])
    dense_values = values[index] + fractions[:, None] * (values[after] - values[index])
    return dense_points, dense_values


def crop_cells(crop, path_points, path_values):
    """The rows of reference_cells.tsv for one crop."""
    gt, _ = load_gt(crop)
    label_ids = gt["label_id"].values.astype(int)
    medians = dict(zip(label_ids, ndimage.median(tifffile.imread(crop["image_path"]), annotation_cells(crop),
                                                 label_ids)))
    coords = gt[COLUMNS].values
    spacing = cKDTree(coords).query(coords, k=2)[0][:, 1] if len(gt) > 1 else np.full(len(gt), np.nan)
    distance, index = cKDTree(path_points).query(coords)

    inner = ~gt["border"].values
    axes = gt[["axis_x", "axis_y", "axis_z"]].values
    tree = cKDTree(coords)
    rows = []
    for i in range(len(gt)):
        neighbours = [j for j in tree.query(coords[i], k=min(7, len(gt)))[1] if j != i][:6]
        mean_axis = np.linalg.eigh(axes[neighbours].T @ axes[neighbours])[1][:, -1] if neighbours else axes[i]
        rows.append({
            **crop_info(crop), "cochlea": crop["cochlea"], "label_id": int(gt.at[i, "label_id"]),
            "border": bool(gt.at[i, "border"]),
            "centroid_x": coords[i, 0], "centroid_y": coords[i, 1], "centroid_z": coords[i, 2],
            "path_position": path_values[index[i], 0], "row_length": path_values[-1, 0],
            "length_fraction": path_values[index[i], 1], "frequency": path_values[index[i], 2],
            "path_distance": distance[i], "volume": gt.at[i, "n_pixels"] * VOXEL_SIZE ** 3,
            "n_rel": gt.at[i, "n_pixels"] / np.median(gt.loc[inner, "n_pixels"]) if inner.any() else np.nan,
            "a": gt.at[i, "a"], "b": gt.at[i, "b"], "c": gt.at[i, "c"],
            "axis_x": axes[i, 0], "axis_y": axes[i, 1], "axis_z": axes[i, 2],
            "elongation": gt.at[i, "a"] / gt.at[i, "b"], "axis_angle_neighbours": _angle(axes[i], mean_axis),
            "spacing": spacing[i], "vglut3_median": medians[int(gt.at[i, "label_id"])],
        })
    cells = pd.DataFrame(rows)

    loaded = gt_row(crop)
    if loaded is None:
        return cells
    gt_labels, path, reference = loaded
    frame = row_frame(gt_labels, path, reference, VOXEL_SIZE)
    geometry = pd.DataFrame(cell_geometry(gt_labels, frame, reference, find_tips("path", gt_labels, frame, reference)))
    if geometry.empty:
        return cells
    features = frame[0]
    geometry["length_axis"] = geometry["label_id"].map(lambda i: features[i]["length_axis"])
    geometry["width_path"] = geometry["label_id"].map(lambda i: features[i]["length_path"])
    geometry = geometry.drop(columns=["volume", "elongation"]).rename(
        columns={"axis_angle": "axis_angle_path", "n_rel": "n_rel_reference"})
    geometry["typical"] = (geometry["top_detected"] == 1) & (geometry["bottom_detected"] == 1)
    return cells.merge(geometry, on="label_id", how="left")


def cochlea_table(paths, cells):
    with open(COHORTS) as f:
        axes = json.load(f)["axes"]
    membership = {(axis, cochlea): cohort for axis, cohorts in axes.items()
                  for cohort, info in cohorts.items() for cochlea in info["cochleae"]}
    rows = []
    for cochlea, (_, values) in sorted(paths.items()):
        _, row_ids, _ = production_row(cochlea)
        rows.append({
            "cochlea": cochlea, "species": "gerbil" if cochlea.startswith("G") else "mouse",
            "protocol": membership.get(("protocol", cochlea)), "group": membership.get(("group", cochlea)),
            "microscope": "LaVision" if cochlea.startswith("LaVision") else "flamingo", "voxel_size": VOXEL_SIZE,
            "model_version": model_version(cochlea), "row_instances": len(row_ids), "row_length": values[-1, 0],
            "sets": " ".join(sorted(cells.loc[cells["cochlea"] == cochlea, "set"].unique())),
        })
    table = pd.DataFrame(rows)
    median = table.groupby("species")["row_length"].transform("median")
    table["row_length_ratio"] = table["row_length"] / median
    table["complete_row"] = table["row_length_ratio"] >= COMPLETE_ROW
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-o", "--output", default=OUTPUT, help="Output folder.")
    parser.add_argument("--crops", nargs="+", default=None, help="Only these crops, for a pilot run.")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    crops = gt_crops(sets=("D", "V", "T"))
    if args.crops is not None:
        crops = [crop for crop in crops if crop["name"] in args.crops]
    paths, tables = {}, []
    for crop in crops:
        if crop["cochlea"] not in paths:
            paths[crop["cochlea"]] = tonotopic_path(crop["cochlea"])
        print(f"{crop['name']}: {crop['set']}")
        tables.append(crop_cells(crop, *paths[crop["cochlea"]]))
    cells = pd.concat(tables, ignore_index=True)
    cells.to_csv(os.path.join(args.output, "reference_cells.tsv"), sep="\t", index=False)
    cochleae = cochlea_table(paths, cells)
    cochleae.to_csv(os.path.join(args.output, "cochleae.tsv"), sep="\t", index=False)
    print(f"{len(cells)} cells ({int((~cells['border']).sum())} complete) in {cells['crop'].nunique()} crops")
    print(cochleae.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
