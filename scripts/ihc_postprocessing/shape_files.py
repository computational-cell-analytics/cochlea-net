"""Write the files for a later analysis of the IHC shape along the tonotopic axis (README, "Shape files").

Output folder (default `OUTPUT`; the folder has a README):
- reference_cells.tsv (step `reference`): one row per annotated cell (>= MIN_IHC_SIZE pixels) of the crops of the
  sets D, V and T (`common.gt_crops`). 'border' marks the cells that the crop cuts; only the other cells have the
  tip and path frame columns. The position columns come from the tonotopic mapping of the production row.
- cochleae.tsv (step `reference`, extended by step `rows`): one row per cochlea of the crops and of the row files.
- row_cells_<cochlea>_<segmentation>.tsv (step `rows`): one row per row instance of the base segmentation, with the
  C1 correction of IHC_v11b_pp1 (the saved corrections of `version_source.correct_row`).

Units: um, um^3, degree, kHz. Coordinates are in (x, y, z) order.
"""
import argparse
import json
import os
from glob import glob

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage
from scipy.spatial import cKDTree

from flamingo_tools.annotation.issues import annotation_row_path, cell_voxels
from flamingo_tools.postprocessing.ihc_morphology import (
    TIP_DISTANCE, find_ihc_tips_path, foot_points, ihc_row_reference, row_frame, row_voxels,
)
from flamingo_tools.postprocessing.label_components import compute_table_on_the_fly
from flamingo_tools.postprocessing.measurements import compute_object_measures_impl

from common import (
    COLUMNS, REPOSITORY, VOXEL_SIZE, annotation_cells, crop_info, crop_start, gt_crops, model_version, production_row,
    tonotopic_path,
)
from correct_cochlea import ellipsoid_table, load_correction, row_classes
from version_source import correction_name, version_output

OUTPUT = os.path.expanduser("~/Documents/lightsheet-cochlea/ihc_shape_tonotopy")
COHORTS = os.path.join(REPOSITORY, "reproducibility", "cohorts.json")
# A row is complete if its length is at least this fraction of the median row length of the species.
COMPLETE_ROW = 0.9


# The annotated cells.

def load_gt(crop):
    """Measure the annotated IHCs of a crop. Positions are in um in the volume, in (x, y, z) order."""
    annotation = annotation_cells(crop)
    shape = np.array(annotation.shape)
    start = crop_start(crop, shape)
    table = compute_table_on_the_fly(annotation, VOXEL_SIZE)
    border = (np.isclose(table[["bb_min_z", "bb_min_y", "bb_min_x"]].values / VOXEL_SIZE, 0) |
              np.isclose(table[["bb_max_z", "bb_max_y", "bb_max_x"]].values / VOXEL_SIZE, shape)).any(axis=1)
    ellipsoids = compute_object_measures_impl(
        annotation, annotation, n_threads=8, voxel_size=(VOXEL_SIZE,) * 3, table=table, feature_set="ellipsoid",
    )
    gt = table.merge(ellipsoids, on="label_id").assign(border=border)
    gt[COLUMNS] += start[::-1] * VOXEL_SIZE
    return gt


def _angle(axis, reference):
    return np.degrees(np.arccos(min(1.0, abs(axis @ reference))))


def gt_row(crop):
    """The annotated IHCs of a crop (`annotation_cells`), the path through them and the reference IHC.

    The path is in pixels in (z, y, x) order. It goes 20 um beyond the outer IHCs, so their tips are not at the
    path end.
    """
    gt = annotation_cells(crop)
    path = annotation_row_path(gt, cell_voxels(gt), VOXEL_SIZE)
    if path is None:
        return None
    return gt, path, ihc_row_reference([gt], path, VOXEL_SIZE)


def path_tips(gt, frame, reference):
    """The tips of the annotated IHCs (`find_ihc_tips_path` with the module defaults)."""
    features, coords, points, axes = frame
    voxels, labels = row_voxels(coords, list(features))
    tip_distance = tuple(np.array(TIP_DISTANCE) * reference["length_axis"])
    return find_ihc_tips_path(voxels, labels, points, axes, gt.shape, VOXEL_SIZE, tip_distance=tip_distance)


def cell_geometry(gt, frame, reference, tips):
    """The tips and the shape of each complete annotated IHC in the path frame.

    The tips are the extreme voxels along the local axis. The offsets along the path ('ds') are between the
    foot points of the tip and of the cell center. 'radius_p98' is the 98th percentile of the voxel distances
    from the cell center in the plane perpendicular to the local axis, relative to the reference path length
    (the trim of `correct_ihc_row`).
    """
    features, coords, points, axes = frame
    detected = tips.groupby(["label_id", "side"]).size()
    rows = []
    for label_id, feature in features.items():
        if feature["border"]:
            continue
        index, offset, height = foot_points(coords[label_id].astype(float), points, axes)
        projection = coords[label_id] @ np.linalg.svd(axes[feature["index"]][None])[2][1:].T
        radius = np.linalg.norm(projection - np.median(projection, axis=0), axis=1) * VOXEL_SIZE
        row = {"label_id": label_id, "n_rel": feature["n_rel"], "volume": feature["n_pixels"] * VOXEL_SIZE ** 3,
               "length": (height.max() - height.min()) * VOXEL_SIZE,
               "length_axis_rel": feature["length_axis"] / reference["length_axis"],
               "path_width_rel": feature["length_path"] / reference["length_path"],
               "elongation": feature["elongation"], "axis_angle": _angle(feature["axis"], axes[feature["index"]]),
               "radius_p98": np.percentile(radius, 98) / reference["length_path"]}
        for side, tip in (("top", np.argmax(height)), ("bottom", np.argmin(height))):
            sign = 1 if side == "top" else -1
            row[f"{side}_distance"] = sign * height[tip] * VOXEL_SIZE
            row[f"{side}_distance_rel"] = sign * height[tip] * VOXEL_SIZE / reference["length_axis"]
            cosine = sign * height[tip] / np.linalg.norm(offset[tip])
            row[f"{side}_angle"] = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
            row[f"{side}_ds"] = (index[tip] - feature["index"]) * VOXEL_SIZE
            row[f"{side}_detected"] = int(detected.get((label_id, side), 0))
        row["pair_ds"] = abs(row["top_ds"] - row["bottom_ds"])
        rows.append(row)
    return rows


def crop_cells(crop, path_points, path_values):
    """The rows of reference_cells.tsv for one crop."""
    gt = load_gt(crop)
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
    geometry = pd.DataFrame(cell_geometry(gt_labels, frame, reference, path_tips(gt_labels, frame, reference)))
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


# The row instances.

def row_cells(output, cochlea, base, corrections):
    """The shape file row_cells_<cochlea>_<base>.tsv of the base row, from the saved C1 correction.

    One row per row instance: ellipsoid, class of `ihc_row_quality` (the screen ranges of the method), path position,
    length fraction and frequency, and from the C1 correction its class, action and tips. 'typical': the class
    'normal' of `correct_ihc_row` and one top and one bottom tip.
    """
    correction, _ = load_correction(corrections, correction_name(cochlea))
    cells = row_classes(cochlea, base).merge(ellipsoid_table(cochlea, base), on="label_id", how="left")
    points, values = tonotopic_path(cochlea, base)
    index = cKDTree(points).query(cells[COLUMNS].values)[1]
    cells["path_position"], cells["length_fraction"], cells["frequency"] = values[index].T
    cells["row_length"] = values[-1, 0]
    changes = correction.changes.set_index("label_id")
    for column in ("class", "action", "n_rel", "tips", "output_ids"):
        cells[f"correction_{column}"] = changes[column].reindex(cells["label_id"]).values
    tips = correction.tips
    for side in ("top", "bottom"):
        count = tips[tips["side"] == side].groupby("label_id").size() if len(tips) else pd.Series(dtype=int)
        cells[f"{side}_tips"] = count.reindex(cells["label_id"]).fillna(0).astype(int).values
    cells["typical"] = (cells["correction_class"] == "normal") & (cells["top_tips"] == 1) & (cells["bottom_tips"] == 1)
    cells.insert(0, "cochlea", cochlea)
    cells.insert(1, "version", base)
    cells.to_csv(row_file(output, cochlea, base), sep="\t", index=False)
    return cells


def row_file(output, cochlea, base):
    return os.path.join(output, f"row_cells_{cochlea}_{base}.tsv")


def corrected_cochleae(corrections):
    """The cochleae with a saved C1 correction in a folder (`version_source.correct_row`)."""
    prefix, suffix = correction_name("|").split("|")
    suffix += "_changes.tsv"
    names = glob(os.path.join(corrections, "corrections", f"{prefix}*{suffix}"))
    return sorted(os.path.basename(name)[len(prefix):-len(suffix)] for name in names)


def extend_cochleae(output):
    """cochleae.tsv of step `reference`, extended to the cochleae of the row files in the output folder."""
    path = os.path.join(output, "cochleae.tsv")
    cells = pd.read_csv(os.path.join(output, "reference_cells.tsv"), sep="\t", usecols=["cochlea", "set"])
    names = set(pd.read_csv(path, sep="\t")["cochlea"]) if os.path.exists(path) else set(cells["cochlea"])
    names |= set(names_with_rows(output))
    table = cochlea_table({cochlea: tonotopic_path(cochlea) for cochlea in sorted(names)}, cells)
    table["row_cells"] = [os.path.exists(row_file(output, c, model_version(c))) for c in table["cochlea"]]
    table.to_csv(path, sep="\t", index=False)
    return table


def names_with_rows(output):
    files = glob(os.path.join(output, "row_cells_*.tsv"))
    return [pd.read_csv(f, sep="\t", usecols=["cochlea"], nrows=1)["cochlea"].iloc[0] for f in files]


def reference(output, crop_names=None):
    crops = gt_crops(sets=("D", "V", "T"))
    if crop_names is not None:
        crops = [crop for crop in crops if crop["name"] in crop_names]
    paths, tables = {}, []
    for crop in crops:
        if crop["cochlea"] not in paths:
            paths[crop["cochlea"]] = tonotopic_path(crop["cochlea"])
        print(f"{crop['name']}: {crop['set']}")
        tables.append(crop_cells(crop, *paths[crop["cochlea"]]))
    cells = pd.concat(tables, ignore_index=True)
    cells.to_csv(os.path.join(output, "reference_cells.tsv"), sep="\t", index=False)
    cochleae = cochlea_table(paths, cells)
    cochleae.to_csv(os.path.join(output, "cochleae.tsv"), sep="\t", index=False)
    print(f"{len(cells)} cells ({int((~cells['border']).sum())} complete) in {cells['crop'].nunique()} crops")
    print(cochleae.round(2).to_string(index=False))


def rows(output, cochlea_list, overwrite):
    """The row files of the cochleae with a C1 correction of IHC_v11b_pp1; an existing file stays without
    `overwrite`."""
    corrections = version_output("IHC_v11b")
    for cochlea in cochlea_list or corrected_cochleae(corrections):
        base = model_version(cochlea)
        if os.path.exists(row_file(output, cochlea, base)) and not overwrite:
            print(f"{cochlea}: the row file exists")
            continue
        cells = row_cells(output, cochlea, base, corrections)
        print(f"{cochlea} {base}: {len(cells)} row instances, {int(cells['typical'].sum())} typical")
    print(extend_cochleae(output).round(2).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["reference", "rows"])
    parser.add_argument("-o", "--output", default=OUTPUT, help="Output folder.")
    parser.add_argument("--crops", nargs="+", default=None, help="reference: only these crops, for a pilot run.")
    parser.add_argument("--cochleae", nargs="+", default=None,
                        help="rows: the cochleae. Default: every cochlea with a C1 correction of IHC_v11b_pp1.")
    parser.add_argument("--overwrite", action="store_true", help="rows: replace the existing row files.")
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    if args.step == "reference":
        reference(args.output, args.crops)
    else:
        rows(args.output, args.cochleae, args.overwrite)


if __name__ == "__main__":
    main()
