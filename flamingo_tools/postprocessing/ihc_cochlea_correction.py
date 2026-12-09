"""Correct the IHC row of a whole cochlea with `correct_ihc_row`, window by window along the row path.

The row instances are ordered by their position along the row path. Each window has a core, a stretch of the
path, and a halo of one cell length on both sides. The window owns the row instances whose position is in its
core, and it holds the instances of the core and of the halo. So an owned instance has its neighbours in the
window and does not touch the window border. Only the voxels of the owned instances are written back. Each
voxel has exactly one writer, also where two windows overlap.

The input segmentation is never changed. The result is a change list per base label, the changed voxels (the
patches) and the size and centroid of each changed or new label. `apply_patches` gives the corrected labels in
a box of the volume.

Each window estimates its own reference IHC. Where most instances of a window are halves or merges, the
reference can be a half or a merged cell. `check_references` replaces such a reference with the median of the
nearest supported windows (`correct_ihc_cochlea(..., reference_check=True)`).
"""
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from skimage.segmentation import relabel_sequential

from flamingo_tools.analysis.training_data_utils import filter_segmentation_3d
from flamingo_tools.postprocessing.cochlea_mapping import arc_length
from flamingo_tools.postprocessing.ihc_morphology import correct_ihc_row, ihc_row_reference

ANCHORS = ["anchor_x", "anchor_y", "anchor_z"]
BB_MIN = ["bb_min_z", "bb_min_y", "bb_min_x"]
BB_MAX = ["bb_max_z", "bb_max_y", "bb_max_x"]
PATCH_COLUMNS = ["z", "y", "x", "old", "new"]
# The check of the window references (`check_references`), declared in the review of 2026-12-08, not tuned: the
# reference size of neighbouring windows differs by a factor of 0.83-1.16 (5th-95th percentile, 23 whole rows).
REFERENCE_KEYS = ["n_pixels", "length_axis", "length_path"]
REFERENCE_RANGE = (0.8, 1.25)
MIN_SUPPORT = 5
N_NEIGHBOURS = 4
UNRELIABLE_DISTANCE = 300.0


@dataclass
class Window:
    """A window of the row correction.

    Positions along the path are in micrometers. `start` and `stop` are the box in pixels, in (z, y, x) order.
    `path_start` and `path_stop` are the indices of the path stretch of the window.
    """
    index: int
    core: Tuple[float, float]
    owned: np.ndarray
    context: np.ndarray
    start: np.ndarray
    stop: np.ndarray
    path_start: int
    path_stop: int
    flagged: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype="int64"))


@dataclass
class WindowResult:
    """The result of `correct_window`.

    In 'patch', 'stats' and 'report', a negative id is a new label of the window (minus its id in the window);
    `stitch_windows` gives it a global id. 0 in 'new' is a removed voxel. 'follows' maps the output labels that
    stand for a label that the window does not own to that label (`_output_identities`).
    """
    window: int
    patch: pd.DataFrame
    stats: pd.DataFrame
    report: pd.DataFrame
    tips: pd.DataFrame
    reference: Dict[str, Any]
    timing: Dict[str, float]
    follows: Dict[int, int] = field(default_factory=dict)


@dataclass
class CochleaCorrection:
    """The result of `stitch_windows`.

    - changes: one row per owned base label: its window, class, action and output label ids.
    - patches: the changed voxels, with the base id ('old') and the corrected id ('new', 0 = removed), in
      pixels in (z, y, x) order.
    - labels: every changed or new label of the output: 'n_pixels', the centroid in micrometers ('anchor_x',
      'anchor_y', 'anchor_z'), 'component_labels' and 'base_ids'.
    - reports: the report rows of all labels of all windows, also of the labels that a window does not own.
    - tips: the tips of the owned labels, in pixels of the volume.
    - references: with the reference check, one row per window (`check_references`); else empty.
    """
    changes: pd.DataFrame
    patches: pd.DataFrame
    labels: pd.DataFrame
    reports: pd.DataFrame
    tips: pd.DataFrame
    references: pd.DataFrame = field(default_factory=pd.DataFrame)


def path_positions(table: pd.DataFrame, path: np.ndarray) -> pd.Series:
    """The position of each instance along the path in micrometers: the arc length of the nearest path point."""
    index = cKDTree(path).query(table[ANCHORS].values)[1]
    return pd.Series(arc_length(path)[index], index=table["label_id"].values.astype("int64"))


def _cores(s: np.ndarray, flagged_s: Optional[np.ndarray], block: float, halo: float, pad: float):
    if flagged_s is None:
        # The last core must hold s.max() also if it is a multiple of the block.
        edges = block * np.arange(int(s.max() // block) + 2)
        return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if ((s >= a) & (s < b)).any()]
    cores = []
    for value in np.sort(flagged_s):
        low, high = value - pad, value + pad
        # Windows whose halos overlap read the same voxels; one window reads them once.
        if cores and low - cores[-1][1] < 2 * halo:
            cores[-1] = (cores[-1][0], max(cores[-1][1], high))
        else:
            cores.append((low, high))
    split = []
    for low, high in cores:
        stack = [(low, high)]
        while stack:
            a, b = stack.pop()
            inside = np.sort(s[(s > a) & (s < b)])
            if b - a <= block or len(inside) < 2:
                split.append((a, b))
                continue
            gaps = np.diff(inside)
            cut = (inside[np.argmax(gaps)] + inside[np.argmax(gaps) + 1]) / 2
            stack += [(cut, b), (a, cut)]
    return sorted(split)


def plan_windows(
    table: pd.DataFrame,
    row_ids: Sequence[int],
    path: np.ndarray,
    shape: Sequence[int],
    voxel_size: float = 0.38,
    screen: Optional[Sequence[int]] = None,
    block: float = 120.0,
    halo: float = 30.0,
    pad: float = 15.0,
    margin: float = 5.0,
    path_margin: float = 60.0,
) -> List[Window]:
    """Plan the windows of the row correction.

    Full mode (`screen` None): the cores are consecutive stretches of `block` micrometers along the path, from
    the path start. Screened mode: a core is the stretch of `pad` micrometers around each flagged instance, so
    that its touching neighbours are owned too. Cores whose halos overlap are merged, and a core longer than
    `block` is split in the middle of its largest gap between row instances.

    Args:
        table: The segmentation table, with 'label_id', 'anchor_x', 'anchor_y', 'anchor_z' and the bounding box
            columns in micrometers.
        row_ids: The label ids of the IHC row.
        path: The row path in micrometers, in (x, y, z) order, sampled at about 1 micrometer.
        shape: The shape of the volume in pixels, in (z, y, x) order.
        voxel_size: Isotropic voxel size in micrometer.
        screen: The flagged row instances, or None for the whole row.
        block: Maximal core length in micrometers.
        halo: Length of the halo on both sides of a core in micrometers, about one cell length.
        pad: Core margin around a flagged instance in micrometers (screened mode).
        margin: Margin of the window box around the bounding boxes of its instances in micrometers.
        path_margin: Length of the path beyond the halo in micrometers.

    Returns:
        The windows in the order of the path. Each row instance is owned by exactly one window in full mode,
        and each flagged instance in screened mode.
    """
    row_ids = np.asarray(row_ids, dtype="int64")
    rows = table[table["label_id"].astype("int64").isin(row_ids)]
    s = path_positions(rows, path)
    flagged_s = None
    if screen is not None:
        screen = np.asarray(screen, dtype="int64")
        unknown = np.setdiff1d(screen, s.index.values)
        if len(unknown):
            raise ValueError(f"{len(unknown)} flagged instances are not in the row, for example {unknown[:5]}.")
        flagged_s = s.loc[screen].values
    arc = arc_length(path)
    boxes = rows.set_index(rows["label_id"].astype("int64"))
    shape = np.asarray(shape)
    windows = []
    for low, high in _cores(s.values, flagged_s, block, halo, pad):
        owned = s.index.values[(s.values >= low) & (s.values < high)]
        if len(owned) == 0:
            continue
        context = s.index.values[(s.values >= low - halo) & (s.values < high + halo)]
        start = np.floor(boxes.loc[context, BB_MIN].values.min(axis=0) / voxel_size - margin / voxel_size)
        stop = np.ceil(boxes.loc[context, BB_MAX].values.max(axis=0) / voxel_size + margin / voxel_size) + 1
        path_index = np.flatnonzero((arc >= low - halo - path_margin) & (arc <= high + halo + path_margin))
        windows.append(Window(
            index=len(windows), core=(float(low), float(high)), owned=np.sort(owned), context=np.sort(context),
            start=np.maximum(start.astype(int), 0), stop=np.minimum(stop.astype(int), shape),
            path_start=int(path_index[0]), path_stop=int(path_index[-1]) + 1,
            flagged=np.intersect1d(owned, screen) if screen is not None else np.zeros(0, dtype="int64"),
        ))
    return windows


def _window_input(segmentation, window, path, voxel_size):
    """The base ids of the context instances in the window box, their filtered sequential ids, the map back, the
    path stretch in pixels of the box and the read time."""
    timer = time.perf_counter()
    box = tuple(slice(a, b) for a, b in zip(window.start, window.stop))
    data = np.asarray(segmentation[box])
    read_time = time.perf_counter() - timer
    data = np.where(np.isin(data, window.context), data, 0)
    # correct_ihc_row filters the small instances and pieces first and numbers its new labels from the largest
    # remaining id. After the same filter here, every id above the window maximum is a new label.
    local, _, inverse = relabel_sequential(filter_segmentation_3d(data))
    local_path = path[window.path_start:window.path_stop][:, ::-1] / voxel_size - window.start
    return data, local.astype("uint32"), inverse, local_path, read_time


def window_reference(
    segmentation: Any,
    window: Window,
    path: np.ndarray,
    voxel_size: float = 0.38,
    tip_settings: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """The reference IHC of a window: `ihc_row_reference` of its context instances, with its 'support'.

    Args: see `correct_window`.
    """
    _, local, _, local_path, _ = _window_input(segmentation, window, path, voxel_size)
    return ihc_row_reference([local], local_path, voxel_size, tip_settings=tip_settings)


def check_references(
    windows: Sequence[Window],
    references: Sequence[Dict[str, Any]],
    min_support: int = MIN_SUPPORT,
    ratio_range: Tuple[float, float] = REFERENCE_RANGE,
    n_neighbours: int = N_NEIGHBOURS,
    unreliable_distance: float = UNRELIABLE_DISTANCE,
) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
    """Check the reference IHC of each window against the nearest supported windows along the path.

    The IHC size changes slowly along the row, but a window with mostly halves or merges can have the reference
    of a half or of a merged cell. A window is supported if its reference comes from `min_support` or more single
    cells. The reference of a window is replaced by the median of the `n_neighbours` nearest other supported
    windows (by the distance of the core centers) if:
    - the window is not supported, or
    - one of 'n_pixels', 'length_axis' and 'length_path' is outside `ratio_range` times that median.
    The replacement takes all three values from the median. The axis stays the one of the window.

    Args:
        windows: The windows, from `plan_windows`.
        references: The reference of each window, from `window_reference`.
        min_support: Minimal number of single cells of a supported window.
        ratio_range: Range of the ratio between a reference value and the neighbour median.
        n_neighbours: Number of supported windows for the median.
        unreliable_distance: A window that is not supported and has no supported window within this distance
            in micrometers is unreliable.

    Returns:
        The reference of each window after the check.
        A table with one row per window: 'window', 'core_low', 'core_high', 'support', the own values, the
        neighbour medians ('median_n_pixels', ...), 'replaced', 'distance' (to the nearest other supported
        window, um) and 'unreliable'. Without a supported window, no reference is replaced.
    """
    centers = np.array([np.mean(window.core) for window in windows])
    values = np.array([[reference[key] for key in REFERENCE_KEYS] for reference in references], dtype=float)
    support = np.array([reference.get("support", 0) for reference in references])
    supported = np.flatnonzero(support >= min_support)
    checked, rows = [], []
    for i, (window, reference) in enumerate(zip(windows, references)):
        others = supported[supported != i]
        median, replace, distance = np.full(len(REFERENCE_KEYS), np.nan), False, np.inf
        if len(others):
            distances = np.abs(centers[others] - centers[i])
            median = np.median(values[others[np.argsort(distances, kind="stable")[:n_neighbours]]], axis=0)
            ratio = values[i] / median
            replace = bool(support[i] < min_support or np.any((ratio < ratio_range[0]) | (ratio > ratio_range[1])))
            distance = float(distances.min())
        rows.append({
            "window": window.index, "core_low": window.core[0], "core_high": window.core[1],
            "support": int(support[i]), **dict(zip(REFERENCE_KEYS, values[i])),
            **{f"median_{key}": value for key, value in zip(REFERENCE_KEYS, median)},
            "replaced": replace, "distance": distance,
            "unreliable": bool(support[i] < min_support and distance > unreliable_distance),
        })
        checked.append({**reference, **dict(zip(REFERENCE_KEYS, median.tolist()))} if replace else reference)
    return checked, pd.DataFrame(rows)


def correct_window(
    segmentation: Any,
    window: Window,
    path: np.ndarray,
    voxel_size: float = 0.38,
    tip_settings: Optional[Dict[str, Any]] = None,
    reference: Optional[Dict[str, Any]] = None,
    **settings: Any,
) -> WindowResult:
    """Correct the row instances of one window with `ihc_row_reference` and `correct_ihc_row`.

    Args:
        segmentation: The IHC segmentation of the volume, any array that gives a numpy array for a box, for
            example a zarr array. In (z, y, x) order.
        window: The window, from `plan_windows`.
        path: The row path in micrometers, in (x, y, z) order.
        voxel_size: Isotropic voxel size in micrometer.
        tip_settings: Settings of the tip detection, for `ihc_row_reference` and `correct_ihc_row`.
        reference: The reference IHC of the window, for example from `check_references`. By default,
            `ihc_row_reference` of the window.
        settings: Further keyword arguments of `correct_ihc_row`.

    Returns:
        The changed voxels of the owned instances, the voxel counts and coordinate sums of the owned voxels per
        (output, base) label, the report of `correct_ihc_row` with global ids and the column 'owned', the tips
        of the owned instances and the reference IHC.
    """
    timer = time.perf_counter()
    data, local, inverse, local_path, read_time = _window_input(segmentation, window, path, voxel_size)
    n_local = int(local.max())
    if reference is None:
        reference = ihc_row_reference([local], local_path, voxel_size, tip_settings=tip_settings)
    labels, report, tips = correct_ihc_row(local, local_path, reference, voxel_size, tip_settings=tip_settings,
                                           **settings)

    def to_global(ids):
        ids = np.asarray(ids, dtype="int64")
        known = (ids > 0) & (ids <= n_local)
        mapped = np.where(known, np.asarray(inverse[np.where(known, ids, 0)], dtype="int64"), -ids)
        return np.where(ids == 0, 0, mapped)

    report = report.copy()
    report["label_id"] = to_global(report["label_id"].values)
    report["output_ids"] = [
        ",".join(str(i) for i in to_global([int(o) for o in value.split(",")])) if value else ""
        for value in report["output_ids"]
    ]
    tips = tips.copy()
    if len(tips):
        tips["label_id"] = to_global(tips["label_id"].values)
    result = _window_result(window, data, to_global(labels), report, tips, reference)
    result.timing = {"read": read_time, "correct": time.perf_counter() - timer - read_time,
                     "voxels": int(np.prod(data.shape))}
    return result


def _output_identities(output: np.ndarray, base: np.ndarray, owned: Sequence[int], lowest: int = 0):
    """The base label that each output label of a window stands for.

    An output label continues the base label with its id if the window gives most voxels of that base label to
    it. Otherwise it stands for the base label that gives most of its voxels: `correct_ihc_row` can give the id of
    a merged label to a piece of another label. `output` and `base` are the ids of the window voxels.

    Returns:
        'follows': the output labels that stand for a label that the window does not own, with that label.
        'renamed': the output labels with the id of a base label that the window does not own, but that stand for
        an owned label, with a new id (negative, below 'lowest', the smallest output id of the window).
    """
    pairs = pd.DataFrame({"output": np.asarray(output, dtype="int64"), "base": np.asarray(base, dtype="int64")})
    counts = pairs.value_counts().reset_index(name="n").sort_values(
        ["n", "output", "base"], ascending=[False, True, True], kind="stable")
    main_output = counts.drop_duplicates("base").set_index("base")["output"]
    main_source = counts.drop_duplicates("output").set_index("output")["base"]
    owned = set(np.asarray(owned).tolist())
    follows, renamed = {}, {}
    next_new = min(lowest, int(counts["output"].min()) if len(counts) else 0, 0) - 1
    for output_id, source in main_source.items():
        identity = output_id if output_id > 0 and main_output.get(output_id) == output_id else source
        if identity not in owned:
            follows[int(output_id)] = int(identity)
        elif output_id > 0 and output_id not in owned:
            renamed[int(output_id)] = next_new
            next_new -= 1
    return follows, renamed


def _window_result(window, data, output, report, tips, reference):
    """The result of a window from the base ids ('data') and the output ids ('output') of its box.

    The output ids are global; a negative id is a new label of the window. The report and the tips use the same
    ids, the tips in pixels of the box.
    """
    present = (output != 0) & (data > 0)
    follows, renamed = _output_identities(output[present], data[present], window.owned, int(output.min()))
    if renamed:
        output = output.copy()
        for old_id, new_id in renamed.items():
            output[output == old_id] = new_id
        report = report.copy()
        report["output_ids"] = [
            ",".join(str(renamed.get(int(i), int(i))) for i in value.split(",")) if value else ""
            for value in report["output_ids"]
        ]

    owned_mask = np.isin(data, window.owned)
    coords = np.argwhere(owned_mask)
    old = data[owned_mask].astype("int64")
    new = output[owned_mask].astype("int64")
    # The voxels of an output label that stands for another window's label are written even if they keep their id.
    changed = (old != new) | np.isin(new, list(follows))
    patch = pd.DataFrame(coords[changed] + window.start, columns=["z", "y", "x"])
    patch["old"], patch["new"] = old[changed], new[changed]

    kept = new != 0
    voxels = pd.DataFrame(coords[kept] + window.start, columns=["z", "y", "x"])
    voxels["output"], voxels["base"] = new[kept], old[kept]
    stats = voxels.groupby(["output", "base"]).agg(
        n=("z", "size"), sum_z=("z", "sum"), sum_y=("y", "sum"), sum_x=("x", "sum")).reset_index()

    report = report.copy()
    # correct_ihc_row reports no instance that the filter of small instances removes first.
    missing = np.setdiff1d(window.owned, report["label_id"].values)
    if len(missing):
        in_box = np.isin(missing, old)
        report = pd.concat([report, pd.DataFrame({
            "label_id": missing, "class": np.where(in_box, "small", "absent"),
            "action": np.where(in_box, "remove", "keep"), "output_ids": "",
        })], ignore_index=True)
    report["owned"] = report["label_id"].isin(window.owned)
    report["window"] = window.index

    tips = tips.copy()
    if len(tips):
        tips[["z", "y", "x"]] = tips[["z", "y", "x"]].values + window.start
        tips = tips[tips["label_id"].isin(window.owned)]
    tips = tips.assign(window=window.index)
    return WindowResult(window.index, patch, stats, report, tips, reference, {}, follows)


def stitch_windows(
    results: Sequence[WindowResult],
    table: pd.DataFrame,
    voxel_size: float = 0.38,
) -> CochleaCorrection:
    """Combine the window results into one consistent correction.

    The new labels get global ids above the largest base label id, in the order of the windows. The component
    of an output label is the component of the base label that gives most of its voxels: split parts keep the
    component of their parent, and a merge keeps the component of its largest part.

    A window can give voxels of its owned labels to an output label that stands for a label it does not own
    (`_output_identities`): a neighbour (a merge or a repartition), or a new label or a reused id made mostly from
    such a neighbour. The owner of the neighbour decides what the neighbour becomes. So these voxels go to the
    output label that holds most of the neighbour after its owner window; a neighbour that no window owns keeps
    its id. If the owner window removed the neighbour, the voxels go to the output of their own base label, or
    are removed if that output also stands for the neighbour. Without this rule, two windows can disagree, and a
    label keeps only the few voxels that the other window gives it. Two labels that each go to the other become
    one label with the smaller id.

    Args:
        results: The results of `correct_window`, one per window, in the order of the windows.
        table: The segmentation table with 'label_id', 'n_pixels', the anchors in micrometers and
            'component_labels'. The anchor must be the centroid: it gives the centroid of a base label that no
            window owns and that gets voxels from a window.
        voxel_size: Isotropic voxel size in micrometer.

    Returns:
        The correction. See `CochleaCorrection`.
    """
    base = table.set_index(table["label_id"].astype("int64"))
    next_id = int(base.index.max()) + 1
    patches, stats, reports, tips, follows = [], [], [], [], {}
    for result in sorted(results, key=lambda r: r.window):
        new_ids = np.unique(np.concatenate([result.patch["new"].values, result.stats["output"].values]))
        new_ids = new_ids[new_ids < 0]
        global_ids = np.arange(next_id, next_id + len(new_ids), dtype="int64")
        mapping = dict(zip(new_ids.tolist(), global_ids.tolist()))
        next_id += len(new_ids)

        def remap(values):
            values = np.asarray(values, dtype="int64").copy()
            new = values < 0
            values[new] = global_ids[np.searchsorted(new_ids, values[new])]
            return values

        patch = result.patch.copy()
        patch["new"] = remap(patch["new"].values)
        patch["window"] = result.window
        stat = result.stats.copy()
        stat["output"] = remap(stat["output"].values)
        stat["window"] = result.window
        report = result.report.copy()
        # The new labels of a window that hold no owned voxel are never written: '?' marks them.
        report["output_ids"] = [
            ",".join(str(mapping[i]) if i in mapping else (str(i) if i > 0 else "?")
                     for i in (int(o) for o in value.split(","))) if value else ""
            for value in report["output_ids"]
        ]
        # A new label of the window without an owned voxel is never written, so it needs no global id.
        follows.update({(result.window, mapping.get(i, i)): label for i, label in result.follows.items()
                        if i > 0 or i in mapping})
        patches.append(patch)
        stats.append(stat)
        reports.append(report)
        tips.append(result.tips)

    patches = pd.concat(patches, ignore_index=True) if patches else pd.DataFrame(columns=PATCH_COLUMNS + ["window"])
    stats = pd.concat(stats, ignore_index=True) if stats else pd.DataFrame(
        columns=["output", "base", "n", "sum_z", "sum_y", "sum_x", "window"])
    reports = pd.concat(reports, ignore_index=True) if reports else pd.DataFrame()
    tips = pd.concat(tips, ignore_index=True) if tips else pd.DataFrame()

    if len(reports):
        owned_rows = reports[reports["owned"]]
        owner = dict(zip(owned_rows["label_id"].astype("int64"), owned_rows["window"]))
        final, final_id = _final_ids(follows, _main_outputs(stats, owner), set(owner))
        patches["new"] = final(patches["window"].values, patches["new"].values, patches["old"].values)
        stats["output"] = final(stats["window"].values, stats["output"].values, stats["base"].values)
        reports["output_ids"] = [
            ",".join(i if i == "?" else str(final_id(int(window), int(i), int(base))) for i in value.split(","))
            if value else ""
            for value, window, base in zip(reports["output_ids"], reports["window"], reports["label_id"])
        ]
    patches = patches[patches["new"] != patches["old"]].drop(columns="window").reset_index(drop=True)
    stats = stats.groupby(["output", "base"], as_index=False)[["n", "sum_z", "sum_y", "sum_x"]].sum()
    changes = reports[reports["owned"]].drop(columns="owned").reset_index(drop=True) if len(reports) else reports
    labels = _label_table(patches, stats, base, changes, voxel_size)
    return CochleaCorrection(changes, patches, labels, reports, tips)


def _main_outputs(stats, owner):
    """The owner window of each owned base label and the output label that gets most of its voxels there."""
    windows = stats["base"].map(owner)
    own = stats[(stats["output"] != 0) & (windows.values == stats["window"].values)]
    own = own.sort_values(["n", "output"], ascending=[False, True], kind="stable").drop_duplicates("base")
    return {int(b): (int(w), int(o)) for b, w, o in zip(own["base"], own["window"], own["output"])}


def _final_ids(follows, main, owned):
    """The final id of each voxel group, given by its window, its output label and its base label.

    An output label that stands for a label of another window (`follows`) gets the final id of the output label
    that holds most of that label in its owner window (`main`), and so on. A label that no window owns keeps its
    id. A cycle (two labels that each go to the other) ends at its smallest label id. If the owner window
    removed the label (an `owned` label without a main output), the voxels go to the final output of their own
    base label. If that output also stands for the removed label, the voxels are removed with it.
    """
    cache = {}

    def resolve(window, output):
        key, chain = (window, output), []
        while key in follows:
            label = follows[key]
            if label in chain:
                return min(chain[chain.index(label):])
            chain.append(label)
            if label not in main:
                return None if label in owned else label
            key = main[label]
        return key[1]

    def final_id(window, output, base):
        if output == 0:
            return 0
        if (window, output, base) not in cache:
            result = resolve(window, output)
            if result is None:
                result = resolve(*main[base]) if base in main else None
            cache[(window, output, base)] = 0 if result is None else result
        return cache[(window, output, base)]

    def final(windows, ids, bases):
        groups = pd.DataFrame({"window": np.asarray(windows, dtype="int64"), "output": np.asarray(ids, dtype="int64"),
                               "base": np.asarray(bases, dtype="int64")})
        unique = groups.drop_duplicates().reset_index(drop=True)
        keys = zip(unique["window"].tolist(), unique["output"].tolist(), unique["base"].tolist())
        unique["final"] = np.asarray([final_id(*key) for key in keys], dtype="int64")
        return groups.merge(unique, on=["window", "output", "base"], how="left")["final"].values

    return final, final_id


def _label_table(patches, stats, base, changes, voxel_size):
    affected = np.union1d(patches["old"].values, patches["new"].values[patches["new"].values > 0]).astype("int64")
    owned = set(changes["label_id"].astype("int64")) if len(changes) else set()
    stats = stats[stats["output"].isin(affected)]
    # An affected base label that no window owns keeps its base voxels; the table holds their count and
    # centroid.
    unowned = [i for i in affected if i in base.index and i not in owned]
    if unowned:
        rows = base.loc[unowned]
        n = rows["n_pixels"].values.astype("float64")
        centroid = rows[ANCHORS].values[:, ::-1] / voxel_size
        extra = pd.DataFrame({"output": unowned, "base": unowned, "n": n, "sum_z": centroid[:, 0] * n,
                              "sum_y": centroid[:, 1] * n, "sum_x": centroid[:, 2] * n})
        stats = pd.concat([stats, extra], ignore_index=True)
    columns = ["label_id", "n_pixels", "anchor_x", "anchor_y", "anchor_z", "component_labels", "base_ids"]
    if len(stats) == 0:
        return pd.DataFrame(columns=columns)
    totals = stats.groupby("output")[["n", "sum_z", "sum_y", "sum_x"]].sum()
    largest = stats.sort_values("n", ascending=False, kind="stable").drop_duplicates("output").set_index("output")
    bases = stats.groupby("output")["base"].apply(lambda b: ",".join(str(int(i)) for i in sorted(set(b))))
    labels = pd.DataFrame({
        "label_id": totals.index.values.astype("int64"),
        "n_pixels": totals["n"].values.astype("int64"),
        "anchor_x": totals["sum_x"].values / totals["n"].values * voxel_size,
        "anchor_y": totals["sum_y"].values / totals["n"].values * voxel_size,
        "anchor_z": totals["sum_z"].values / totals["n"].values * voxel_size,
        "component_labels": base.loc[largest.loc[totals.index, "base"].values.astype("int64"),
                                     "component_labels"].values,
        "base_ids": bases.loc[totals.index].values,
    })
    return labels[labels["n_pixels"] > 0].reset_index(drop=True)


def correct_ihc_cochlea(
    segmentation: Any,
    table: pd.DataFrame,
    row_ids: Sequence[int],
    path: np.ndarray,
    voxel_size: float = 0.38,
    screen: Optional[Sequence[int]] = None,
    window_settings: Optional[Dict[str, float]] = None,
    tip_settings: Optional[Dict[str, Any]] = None,
    reference_check: bool = False,
    **settings: Any,
) -> Tuple[CochleaCorrection, List[Window]]:
    """Correct the IHC row of a whole cochlea: `plan_windows`, `correct_window` per window, `stitch_windows`.

    With `reference_check`, a first pass estimates the reference of each window (`window_reference`), and
    `check_references` checks them before the correction. The segmentation is then read twice.

    Args:
        segmentation: The IHC segmentation of the volume in (z, y, x) order, for example a zarr array.
        table: The segmentation table, see `plan_windows` and `stitch_windows`.
        row_ids: The label ids of the IHC row.
        path: The row path in micrometers, in (x, y, z) order, sampled at about 1 micrometer.
        voxel_size: Isotropic voxel size in micrometer.
        screen: The flagged row instances, or None for the whole row.
        window_settings: Keyword arguments of `plan_windows` ('block', 'halo', 'pad', 'margin', 'path_margin').
        tip_settings: Settings of the tip detection.
        reference_check: Check the reference of each window against the nearest supported windows.
        settings: Further keyword arguments of `correct_ihc_row`.

    Returns:
        The correction and the windows.
    """
    windows = plan_windows(table, row_ids, path, segmentation.shape, voxel_size, screen, **(window_settings or {}))
    references, checked = [None] * len(windows), pd.DataFrame()
    if reference_check:
        own = [window_reference(segmentation, window, path, voxel_size, tip_settings) for window in windows]
        references, checked = check_references(windows, own)
    results = [correct_window(segmentation, window, path, voxel_size, tip_settings, reference, **settings)
               for window, reference in zip(windows, references)]
    correction = stitch_windows(results, table, voxel_size)
    correction.references = checked
    return correction, windows


def apply_patches(box: np.ndarray, start: Sequence[int], patches: pd.DataFrame) -> np.ndarray:
    """The corrected labels in a box of the volume.

    Args:
        box: The base segmentation in the box, in (z, y, x) order.
        start: The start of the box in the volume in pixels, in (z, y, x) order.
        patches: The changed voxels, from `stitch_windows`.

    Returns:
        A corrected copy of the box.
    """
    corrected = np.array(box, dtype="int64")
    local = patches[["z", "y", "x"]].values - np.asarray(start)
    inside = np.all((local >= 0) & (local < np.array(box.shape)), axis=1)
    corrected[tuple(local[inside].T)] = patches["new"].values[inside]
    return corrected


def corrected_row(table: pd.DataFrame, row_ids: Sequence[int], correction: CochleaCorrection) -> pd.DataFrame:
    """The row instances after the correction: the unchanged base rows and the changed or new labels.

    Returns:
        One row per output label of the row, with 'label_id', 'n_pixels', the anchors in micrometers and
        'component_labels'.
    """
    columns = ["label_id", "n_pixels"] + ANCHORS + ["component_labels"]
    affected = set(correction.patches["old"].astype("int64")) | set(correction.labels["label_id"].astype("int64"))
    base = table[table["label_id"].astype("int64").isin(row_ids)]
    base = base[~base["label_id"].astype("int64").isin(affected)][columns]
    return pd.concat([base, correction.labels[columns]], ignore_index=True)
