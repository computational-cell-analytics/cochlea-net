"""Estimate the segmentation errors of an IHC row from its tables, without the image or the segmentation.

`ihc_row_quality` compares each row instance with its neighbours along the row, and `find_crop_centers_quality`
places crops at the parts of the row with a moderate number of flagged instances, for example as candidates for new
training crops. The validation of the measure on the annotated training crops
(scripts/ihc_postprocessing/row_quality.py) is at the tag ihc-count-postprocessing-record.
`local_synapse_ratio` finds IHCs with many more synapses than their neighbours, a sign of a merge.
"""
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from flamingo_tools.analysis.training_data_utils import check_overlapping_crops
from flamingo_tools.postprocessing.cochlea_mapping import arc_length
from flamingo_tools.postprocessing.ihc_morphology import ELONGATION
from flamingo_tools.postprocessing.label_components import linked_row_path

ANCHORS = ["anchor_x", "anchor_y", "anchor_z"]
# The classes of a suspected merge, split or unusual shape. `find_crop_centers_quality` selects crops by them.
FLAGGED_CLASSES = ["merged", "fragment", "shape"]
# The relative synapse tail: an IHC with more than SYNAPSE_TAIL_FACTOR times the median synapse count of the
# SYNAPSE_TAIL_CELLS nearest IHCs by length fraction (itself included). A merge of two cells doubles the count.
SYNAPSE_TAIL_CELLS = 21
SYNAPSE_TAIL_FACTOR = 2.0


def _orientation(axes: np.ndarray) -> np.ndarray:
    """Return the mean direction of unit axes with an arbitrary sign: the top eigenvector of their tensor."""
    return np.linalg.eigh(axes.T @ axes)[1][:, -1]


def _axis_angles(axes: np.ndarray, n_side: int = 3) -> np.ndarray:
    """Angle in degree between each axis and the mean axis of its n_side neighbours on each side."""
    angles = []
    for i, axis in enumerate(axes):
        neighbours = np.concatenate([axes[max(i - n_side, 0):i], axes[i + 1:i + 1 + n_side]])
        angles.append(np.degrees(np.arccos(min(1.0, abs(axis @ _orientation(neighbours))))))
    return np.array(angles)


def _rolling_median(values: pd.Series) -> pd.Series:
    """Median of the 21 nearest values in the order of the series, the value itself included."""
    return values.rolling(21, center=True, min_periods=1).median()


def ihc_row_quality(
    table: pd.DataFrame,
    component_list: List[int],
    ellipsoids: Optional[pd.DataFrame] = None,
    window: float = 100.0,
    size_range: Tuple[float, float] = (0.58, 1.42),
    axis_range: Tuple[float, float] = (0.70, 1.23),
    min_elongation: float = ELONGATION[0],
    max_axis_angle: float = 30.0,
    max_path_distance: float = 15.0,
    min_size: int = 1000,
    path: Optional[np.ndarray] = None,
    path_components: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate the segmentation errors of an IHC row from the segmentation table.

    Each row instance is compared with its neighbours along the central path of the row (`linked_row_path`),
    because the size of the IHCs follows the tonotopy. The default ranges are the 1-99 percentiles of the
    complete annotated IHCs in the refined IHC_v11 training crops (`gt_objects.tsv` of
    scripts/ihc_postprocessing/shape_analysis.py at the tag ihc-count-postprocessing-record). The classes are, in
    this order:
    - 'off_row': the center is more than `max_path_distance` from the path.
    - 'merged': the size is above `size_range`. It counts round(size) - 1 errors.
    - 'fragment': the size is below `size_range`.
    - 'shape': the main axis is shorter or longer than `axis_range`, the cell is rounder than `min_elongation`,
      or its main axis is not parallel to the main axis of its neighbours. This needs the ellipsoids.
    - 'extra': an instance outside the row, with at least `min_size` pixels and within `max_path_distance`
      of the path. It is an artifact, a fragment or a cell that is missing from the row.
    A gap between two row instances counts the cells that fit in it as missed. The cell spacing is the
    median gap between normal neighbours. Cells that are missing at the ends of the row are not found. A gap
    between two components (table components, or components of the path) is a break of the row and counts no
    missed cells.

    Args:
        table: Segmentation table with a 'component_labels' column.
        component_list: The components that form the IHC row, in the order of the cochlea.
        ellipsoids: Optional ellipsoid measures of all row instances, from the feature set 'ellipsoid' of
            `compute_object_measures`. Without them, no instance gets the class 'shape'.
        window: Length of the windows along the path in micrometers.
        size_range: Range of a normal size, relative to the median of the 21 nearest row instances along the path.
        axis_range: Range of a normal main-axis length, relative to the median of the 21 nearest row instances.
        min_elongation: Minimal ratio between the two largest semi-axes.
        max_axis_angle: Maximal angle in degree between the main axis and the mean main axis of the
            3 row neighbours on each side.
        max_path_distance: Maximal distance in micrometers between the center of a row instance and the path.
        min_size: Minimal number of pixels of an extra instance.
        path: The central path of the row in micrometers, in (x, y, z) order, sampled at 1 micrometer.
            By default, `linked_row_path` of the table and the component list.
        path_components: The component of each point of `path`, 0 on the links between components, from
            `linked_row_path(..., return_components=True)`. Pass it with a linked path, for example the path
            of the seed components of a refined row. By default, the components of the default path, or one
            component for a given path.

    Returns:
        One row per row instance and per extra instance, with 'label_id', 'n_pixels', 'anchor_x', 'anchor_y',
        'anchor_z', 's' (position along the path in micrometers), 'distance' (to the path in micrometers),
        'path_component' (the component of the nearest path point), 'table_component' (the component label),
        'n_rel' (relative size), 'n_cells', 'class' and 'missed' (the missed cells in the gap to the next row
        instance along the path).
        With ellipsoids also 'a_rel', 'elongation' and 'axis_angle'.
        One row per window along the path, with 'start' and 'stop' (in micrometers along the path), 'x', 'y' and
        'z' (the path point at the center), 'length_fraction' (median of the row instances, if the table has
        the column), 'n_row', 'expected' (cells for the median spacing), the error counts 'missed', 'merged',
        'fragment', 'shape', 'off_row' and 'extra', and their sum 'errors'.

    Raises:
        ValueError: If an instance of the row has no ellipsoid, or if no two neighbouring row instances are
            normal.
    """
    in_row = table["component_labels"].isin(component_list).values
    if path is None:
        path, path_components = linked_row_path(table, component_list, return_components=True)
    if path_components is None:
        path_components = np.ones(len(path), dtype=int)
    arc = arc_length(path)
    distances, index = cKDTree(path).query(table[ANCHORS].values)
    keep = ["label_id", "n_pixels"] + ANCHORS + (["length_fraction"] if "length_fraction" in table else [])
    objects = table[keep].assign(s=arc[index], distance=distances, path_component=path_components[index],
                                 table_component=table["component_labels"].values)

    row = objects[in_row].sort_values("s", kind="stable").reset_index(drop=True)
    row["n_rel"] = row["n_pixels"] / _rolling_median(row["n_pixels"])
    row["n_cells"] = np.maximum(1, np.floor(row["n_rel"] + 0.5)).astype(int)
    shape = np.zeros(len(row), dtype=bool)
    if ellipsoids is not None:
        row = row.merge(ellipsoids[["label_id", "a", "b", "axis_x", "axis_y", "axis_z"]], on="label_id", how="left")
        if row["a"].isna().any():
            raise ValueError(f"{row['a'].isna().sum()} row instances have no ellipsoid.")
        row["a_rel"] = row["a"] / _rolling_median(row["a"])
        row["elongation"] = row["a"] / row["b"]
        row["axis_angle"] = _axis_angles(row[["axis_x", "axis_y", "axis_z"]].values)
        row = row.drop(columns=["a", "b", "axis_x", "axis_y", "axis_z"])
        shape = ((row["a_rel"] < axis_range[0]) | (row["a_rel"] > axis_range[1]) |
                 (row["elongation"] < min_elongation) | (row["axis_angle"] > max_axis_angle)).values
    row["class"] = np.select(
        [row["distance"] > max_path_distance, row["n_rel"] > size_range[1], row["n_rel"] < size_range[0], shape],
        ["off_row", "merged", "fragment", "shape"], "normal",
    )

    on_path = row[row["class"] != "off_row"]
    s, n_cells, normal = on_path["s"].values, on_path["n_cells"].values, (on_path["class"] == "normal").values
    gaps = np.diff(s)
    path_component, table_component = on_path["path_component"].values, on_path["table_component"].values
    same_component = ((path_component[1:] == path_component[:-1]) & (path_component[1:] != 0)
                      & (table_component[1:] == table_component[:-1]))
    normal_pairs = normal[1:] & normal[:-1] & same_component
    if not normal_pairs.any():
        raise ValueError("The row has no two neighbouring normal instances, so the cell spacing is not defined.")
    spacing = np.median(gaps[normal_pairs])
    missed = np.maximum(0, np.floor(gaps / spacing - (n_cells[1:] + n_cells[:-1]) / 2 + 0.5))
    missed[~same_component] = 0
    row["missed"] = 0
    row.loc[on_path.index[:-1], "missed"] = missed.astype(int)

    extra = objects[~in_row & (objects["distance"] <= max_path_distance) & (objects["n_pixels"] >= min_size)]
    objects = pd.concat([row, extra.assign(**{"class": "extra"})], ignore_index=True)

    edges = np.arange(0.0, arc[-1] + window, window)
    centers = path[np.minimum(np.searchsorted(arc, (edges[:-1] + edges[1:]) / 2), len(path) - 1)]
    windows = pd.DataFrame({
        "start": edges[:-1], "stop": edges[1:], "x": centers[:, 0], "y": centers[:, 1], "z": centers[:, 2],
    })
    if "length_fraction" in row:
        windows["length_fraction"] = row.groupby(np.digitize(row["s"], edges) - 1)["length_fraction"].median()
    windows["n_row"] = np.histogram(row["s"], edges)[0]
    windows["expected"] = np.diff(np.minimum(edges, arc[-1])) / spacing
    windows["missed"] = np.histogram((s[1:] + s[:-1]) / 2, edges, weights=missed)[0]
    extra_cells = np.where(row["class"] == "merged", row["n_cells"] - 1, 0)
    windows["merged"] = np.histogram(row["s"], edges, weights=extra_cells)[0]
    for name in ["fragment", "shape", "off_row"]:
        windows[name] = np.histogram(row["s"], edges, weights=(row["class"] == name).astype(float))[0]
    windows["extra"] = np.histogram(extra["s"], edges)[0]
    error_columns = ["missed", "merged", "fragment", "shape", "off_row", "extra"]
    windows[error_columns] = windows[error_columns].astype(int)
    windows["errors"] = windows[error_columns].sum(axis=1)
    return objects, windows


def _crop_counts(objects: pd.DataFrame, centers: np.ndarray, crop_size: Sequence[float]) -> pd.DataFrame:
    """Count the instances of `ihc_row_quality` per class in a box of `crop_size` around each center."""
    anchors = objects[ANCHORS].values
    classes = objects["class"].values
    in_row = classes != "extra"
    missed = objects["missed"].fillna(0).values
    half = np.asarray(crop_size) / 2
    rows = []
    for center in centers:
        inside = (np.abs(anchors - center) < half).all(axis=1)
        counts = {"n_row": int((inside & in_row).sum())}
        for name in FLAGGED_CLASSES + ["off_row", "extra"]:
            counts[name] = int((inside & (classes == name)).sum())
        counts["missed"] = int(missed[inside & in_row].sum())
        rows.append(counts)
    counts = pd.DataFrame(rows, columns=["n_row"] + FLAGGED_CLASSES + ["off_row", "extra", "missed"], dtype=int)
    counts["flagged"] = counts[FLAGGED_CLASSES].sum(axis=1)
    counts["rate"] = counts["flagged"] / counts["n_row"].clip(lower=1)
    return counts


def find_crop_centers_quality(
    objects: pd.DataFrame,
    n_crops: int,
    crop_size: Tuple[float, float, float],
    flag_range: Tuple[float, float] = (0.15, 0.5),
    max_missed: int = 2,
    min_row: int = 15,
    exclude: Sequence[Sequence[float]] = (),
    bounds: Optional[Sequence[float]] = None,
) -> pd.DataFrame:
    """Find crops with a moderate number of suspected merges, splits or unusual shapes in the IHC row.

    A candidate crop is centered on a row instance. It is eligible if the fraction of its row instances with the
    class 'merged', 'fragment' or 'shape' is in `flag_range`, if it holds at least `min_row` row instances, and if
    the gaps in it miss at most `max_missed` cells. So a crop of a correct part of the row, a crop of a part with
    mostly wrong instances, and a crop at a large gap are not chosen. The crop with the most flagged instances
    comes first, and a crop does not overlap a chosen crop or a crop of `exclude`.

    Args:
        objects: The instances of `ihc_row_quality`.
        n_crops: Maximal number of crops.
        crop_size: Size of the crops in micrometer, in (x, y, z) order.
        flag_range: Range of the fraction of flagged row instances in a crop.
        max_missed: Maximal number of missed cells in the gaps of a crop.
        min_row: Minimal number of row instances in a crop.
        exclude: Centers of existing crops in micrometer, in (x, y, z) order.
        bounds: Size of the volume in micrometer, in (x, y, z) order. A crop must be inside the volume.

    Returns:
        One row per crop, in the order of selection, with 'label_id' (the row instance at the center),
        'center_x', 'center_y', 'center_z' (in micrometer, rounded), 's', 'path_fraction' (s relative to the
        last row instance), the instance counts 'n_row', 'merged', 'fragment', 'shape', 'off_row' and 'extra',
        'missed', 'flagged' (merged + fragment + shape) and 'rate' (flagged / n_row).
    """
    row = objects[objects["class"] != "extra"]
    candidates = row[row["class"] != "off_row"].sort_values("s", kind="stable")
    centers = np.round(candidates[ANCHORS].values).astype(int)
    length = row["s"].max() if len(row) else 0.0
    crops = pd.DataFrame({
        "label_id": candidates["label_id"].values,
        "center_x": centers[:, 0], "center_y": centers[:, 1], "center_z": centers[:, 2],
        "s": candidates["s"].values,
        "path_fraction": candidates["s"].values / length if length > 0 else np.zeros(len(candidates)),
    })
    crops = pd.concat([crops, _crop_counts(objects, centers, crop_size)], axis=1)

    eligible = crops["rate"].between(*flag_range) & (crops["n_row"] >= min_row) & (crops["missed"] <= max_missed)
    if bounds is not None:
        half = np.asarray(crop_size) / 2
        eligible &= ((centers - half >= 0) & (centers + half <= np.asarray(bounds))).all(axis=1)

    chosen, taken = [], [np.asarray(center, dtype=float) for center in exclude]
    for index, crop in crops[eligible].sort_values("flagged", ascending=False, kind="stable").iterrows():
        if len(chosen) == n_crops:
            break
        center = crop[["center_x", "center_y", "center_z"]].values.astype(float)
        if any(check_overlapping_crops(center, other, crop_size) for other in taken):
            continue
        chosen.append(index)
        taken.append(center)
    return crops.loc[chosen].reset_index(drop=True)


def local_synapse_ratio(
    table: pd.DataFrame, column: str = "syn_per_IHC", n_cells: int = SYNAPSE_TAIL_CELLS,
) -> pd.Series:
    """Return the synapse count of each IHC over the median of the n_cells nearest IHCs by length fraction.

    The median needs more than half of the window. A median of 0 gives NaN. An IHC is in the relative synapse
    tail if its ratio is above SYNAPSE_TAIL_FACTOR.

    Args:
        table: IHC table with the column 'length_fraction' and the synapse count column.
        column: The column of the synapse count per IHC.
        n_cells: Number of IHCs of the window, the IHC itself included.

    Returns:
        The ratio, with the index of the table.
    """
    ordered = table.reset_index(drop=True).sort_values("length_fraction", kind="stable")
    median = ordered[column].rolling(n_cells, center=True, min_periods=n_cells // 2 + 1).median()
    return (ordered[column] / median.replace(0, np.nan)).sort_index().set_axis(table.index)
