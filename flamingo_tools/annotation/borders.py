"""Place the borders between the cells of a merged IHC label by the shape of the label.

IHC_v11b often gets the outer surface of two touching cells right, but gives them one label. Where the two cells
meet, the outer surface of their union has a concave crease. `refine_parts` improves a partition of such a label,
for example the cut of `correct_ihc_row` along the row path, in two steps:
1. Mixture: one Gaussian (an ellipsoid) per part is fitted to the voxels, starting from the parts. Each voxel takes
   the part with the largest posterior.
2. Crease plane: for each pair of touching parts, a plane is fitted to the concave surface voxels near their border.
   The voxels near the border take the side of the plane.

Validation on the corrected PELCOfHC row-quality crops (`scripts/annotation/split_borders.py`, record in
`scripts/annotation/README.md`, round 9): on held-out animals, `refine_partition` moves the borders of the
`correct_ihc_row` proposals closer to the corrected borders, from a mean distance of 2.17 to 1.61 um.
"""
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

FACES = ndimage.generate_binary_structure(3, 1)


def _padded(mask: np.ndarray, crop_faces: Sequence[bool], pad: int) -> np.ndarray:
    """The mask padded with zeros, and with its edge values at the crop faces: a crop face is no surface."""
    out = np.pad(mask, pad)
    for axis in range(3):
        moved = np.moveaxis(out, axis, 0)
        if crop_faces[axis]:
            moved[:pad] = moved[pad]
        if crop_faces[axis + 3]:
            moved[-pad:] = moved[-pad - 1]
    return out


def surface(mask: np.ndarray) -> np.ndarray:
    """The voxels of the mask with a face neighbour outside it. The array border counts as inside."""
    return mask & ~ndimage.binary_erosion(mask, FACES, border_value=1)


def concavity(
    mask: np.ndarray, voxel_size: float, sigma: float = 1.5, crop_faces: Sequence[bool] = (False,) * 6,
) -> np.ndarray:
    """The negative mean curvature of the smoothed mask in 1/um: positive in a groove, negative on a bulge.

    Args:
        mask: The mask, in (z, y, x) order.
        voxel_size: Isotropic voxel size in micrometer.
        sigma: The Gaussian smoothing of the mask in pixels.
        crop_faces: The array faces (low z, y, x, then high z, y, x) that are faces of the crop. The mask goes on
            beyond them, so they get no curvature.
    """
    pad = int(np.ceil(3 * sigma)) + 2
    phi = ndimage.gaussian_filter(_padded(mask, crop_faces, pad).astype("float32"), sigma)
    gradient = np.gradient(phi)
    norm = np.sqrt(sum(g * g for g in gradient)) + 1e-6
    # The outward normal is -grad(phi) / |grad(phi)|; its divergence is twice the mean curvature.
    divergence = sum(np.gradient(-g / norm, axis=axis) for axis, g in enumerate(gradient))
    return (-divergence / 2 / voxel_size)[(slice(pad, -pad),) * 3]


def interface(parts: np.ndarray, a: Optional[int] = None, b: Optional[int] = None) -> np.ndarray:
    """The voxels of a partition with a face neighbour in another part (in the parts a and b, if given)."""
    out = np.zeros(parts.shape, dtype=bool)
    for axis in range(parts.ndim):
        p, o = np.moveaxis(parts, axis, 0), np.moveaxis(out, axis, 0)
        first, second = p[:-1], p[1:]
        touch = (first > 0) & (second > 0) & (first != second)
        if a is not None:
            touch &= ((first == a) & (second == b)) | ((first == b) & (second == a))
        o[:-1] |= touch
        o[1:] |= touch
    return out


def keep_largest_pieces(parts: np.ndarray) -> np.ndarray:
    """Each part keeps its largest face-connected piece. The other pieces go to the part with the most contacts."""
    out = parts.copy()
    for part in range(1, int(out.max()) + 1):
        pieces, n_pieces = ndimage.label(out == part, FACES)
        if n_pieces < 2:
            continue
        sizes = np.bincount(pieces.ravel())
        sizes[0] = 0
        for piece_id in np.flatnonzero(sizes):
            if piece_id == np.argmax(sizes):
                continue
            piece = pieces == piece_id
            shell = ndimage.binary_dilation(piece, FACES) & ~piece
            values, counts = np.unique(out[shell], return_counts=True)
            keep = (values > 0) & (values != part)
            if keep.any():
                out[piece] = values[keep][np.argmax(counts[keep])]
    return out


def mixture_parts(mask: np.ndarray, parts: np.ndarray, max_sample: int = 20000) -> np.ndarray:
    """Fit one Gaussian per part to the voxels of the mask, starting from the parts, and assign by posterior.

    Args:
        mask: The voxels to partition.
        parts: The start partition with the parts 1..k. Each part needs voxels in the mask.
        max_sample: The largest number of voxels for the fit.

    Returns:
        The new partition of the mask, with each part in one piece. A part with fewer than 10 voxels in the mask
        keeps the start partition.
    """
    from sklearn.mixture import GaussianMixture

    voxels = np.argwhere(mask).astype(float)
    start = parts[mask]
    k = int(parts.max())
    if np.bincount(start, minlength=k + 1)[1:].min() < 10:
        return keep_largest_pieces(parts)
    means = np.stack([voxels[start == i].mean(axis=0) for i in range(1, k + 1)])
    # The identity keeps the covariance of a flat or tiny part invertible.
    precisions = np.stack([np.linalg.inv(np.cov(voxels[start == i].T) + np.eye(3)) for i in range(1, k + 1)])
    sample = voxels[np.random.default_rng(0).permutation(len(voxels))[:max_sample]]
    mixture = GaussianMixture(k, covariance_type="full", means_init=means, precisions_init=precisions,
                              max_iter=200, random_state=0).fit(sample)
    out = np.zeros(parts.shape, dtype=parts.dtype)
    out[mask] = mixture.predict(voxels) + 1
    return keep_largest_pieces(out)


def _design(uv: np.ndarray, model: str) -> np.ndarray:
    u, v = uv[:, 0], uv[:, 1]
    columns = [np.ones_like(u), u, v]
    if model == "quadratic":
        columns += [u * u, u * v, v * v]
    elif model != "plane":
        raise ValueError(f"Invalid surface model {model}. Choose 'plane' or 'quadratic'.")
    return np.stack(columns, axis=1)


def _plane_frame(normal: np.ndarray) -> np.ndarray:
    """The columns e1, e2, normal of an orthonormal frame."""
    helper = np.eye(3)[np.argmin(np.abs(normal))]
    e1 = np.cross(normal, helper)
    e1 /= np.linalg.norm(e1)
    return np.stack([e1, np.cross(normal, e1), normal], axis=1)


def crease_parts(
    mask: np.ndarray,
    parts: np.ndarray,
    concave: np.ndarray,
    voxel_size: float,
    min_concavity: float = 0.2,
    rim_distance: float = 3.0,
    reach: float = 4.0,
    prior: float = 0.01,
    min_rim: int = 20,
    model: str = "plane",
) -> np.ndarray:
    """Move each border of a partition onto a plane fitted to the creases next to it.

    The rim of a border: the surface voxels of the mask with a concavity of at least `min_concavity` (1/um), within
    `rim_distance` um of the border, in one of its two parts. The plane w = c0 + c1 u + c2 v lies in the frame whose
    axis w joins the centers of the two parts. It is fitted to the rim voxels (weighted by their concavity) and to
    the voxels of the old border (total weight `prior` times the rim weight; this keeps the fit determined if the
    rim lies on one line). The voxels of the two parts within `reach` um of the old border take the side of the
    plane. A border with fewer than `min_rim` rim voxels stays.

    Args:
        mask: The voxels of the partition.
        parts: The partition with the parts 1..k.
        concave: The concavity of the mask (`concavity`).
        voxel_size: Isotropic voxel size in micrometer.
        min_concavity: The minimal concavity of a rim voxel in 1/um.
        rim_distance: The largest distance of a rim voxel from the border in micrometer.
        reach: The largest distance of a moved voxel from the border in micrometer.
        prior: The weight of the old border in the fit, relative to the rim.
        min_rim: The minimal number of rim voxels.
        model: The surface: 'plane', or 'quadratic' (w also depends on u^2, uv and v^2; no gain in the validation).

    Returns:
        The new partition, with each part in one piece.
    """
    out = parts.copy()
    crease = surface(mask) & (concave >= min_concavity)
    k = int(parts.max())
    for a in range(1, k + 1):
        for b in range(a + 1, k + 1):
            border = interface(out, a, b)
            if border.sum() < min_rim:
                continue
            near = ndimage.distance_transform_edt(~border) * voxel_size
            pair = (out == a) | (out == b)
            rim = np.argwhere(crease & (near <= rim_distance) & pair)
            if len(rim) < min_rim:
                continue
            center_a, center_b = np.argwhere(out == a).mean(axis=0), np.argwhere(out == b).mean(axis=0)
            basis = _plane_frame((center_b - center_a) / np.linalg.norm(center_b - center_a))
            old = np.argwhere(border)
            origin = old.mean(axis=0)
            rim_local = (rim - origin) @ basis
            old_local = (old[::max(1, len(old) // 2000)] - origin) @ basis
            weight = concave[tuple(rim.T)]
            points = np.concatenate([rim_local, old_local])
            w = np.sqrt(np.concatenate([weight, np.full(len(old_local), prior * weight.sum() / len(old_local))]))
            design = _design(points[:, :2], model)
            coef = np.linalg.lstsq(design * w[:, None], points[:, 2] * w, rcond=None)[0]
            zone = np.argwhere(pair & (near <= reach))
            local = (zone - origin) @ basis
            side = local[:, 2] < _design(local[:, :2], model) @ coef
            out[tuple(zone.T)] = np.where(side, a, b)
    return keep_largest_pieces(out)


def refine_parts(
    mask: np.ndarray,
    parts: np.ndarray,
    voxel_size: float,
    crop_faces: Sequence[bool] = (False,) * 6,
    sigma: float = 1.5,
    **kwargs,
) -> np.ndarray:
    """Refine the borders of a partition of a merged label: the mixture step, then the crease planes.

    Args:
        mask: The voxels of the merged label, with a margin of background around it.
        parts: The start partition of the mask with the parts 1..k, for example the cut along the row path.
        voxel_size: Isotropic voxel size in micrometer.
        crop_faces: The array faces that are faces of the crop, see `concavity`.
        sigma: The smoothing of the mask for the concavity, in pixels.
        kwargs: The settings of `crease_parts`.

    Returns:
        The refined partition. If a step empties a part, the start partition: the refinement moves borders and
        keeps the cell count of the start.
    """
    concave = concavity(mask, voxel_size, sigma, crop_faces)
    refined = crease_parts(mask, mixture_parts(mask, parts), concave, voxel_size, **kwargs)
    if len(np.unique(refined[mask])) < len(np.unique(parts[mask])):
        return parts
    return refined


def _groups(
    labels: np.ndarray, corrected: np.ndarray, label_ids: Optional[Sequence[int]], min_overlap: float,
) -> List[Tuple[List[int], List[int]]]:
    """The groups of input labels and corrected cells that overlap by `min_overlap` of either, linked transitively.

    Only the listed input labels take part (all labels if None). Returns the input labels and the corrected cells
    of each group.
    """
    listed = labels > 0 if label_ids is None else np.isin(labels, [int(i) for i in label_ids])
    pairs, counts = np.unique(np.stack([labels[listed], corrected[listed]]), axis=1, return_counts=True)
    sizes_in = dict(zip(*np.unique(labels[listed], return_counts=True)))
    present = np.unique(pairs[1][pairs[1] > 0])
    sizes_out = dict(zip(present.tolist(), ndimage.sum_labels(np.ones(corrected.shape, "uint8"), corrected, present)))
    parent: Dict[tuple, tuple] = {}

    def root(node):
        while parent.setdefault(node, node) != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for (a, b), n in zip(pairs.T.tolist(), counts.tolist()):
        if b and (n >= min_overlap * sizes_in[a] or n >= min_overlap * sizes_out[b]):
            parent[root(("in", a))] = root(("out", b))
    groups: Dict[tuple, list] = {}
    for node in list(parent):
        groups.setdefault(root(node), []).append(node)
    return [(sorted(i for kind, i in nodes if kind == "in"), sorted(i for kind, i in nodes if kind == "out"))
            for nodes in groups.values()]


def _cells_box(
    boxes: Sequence[Optional[Tuple[slice, ...]]], cells: Sequence[int], shape: Tuple[int, ...], pad: int,
) -> Tuple[Optional[Tuple[slice, ...]], List[bool]]:
    """The bounding box of the cells (boxes from `ndimage.find_objects`) with `pad`, and its crop faces."""
    cell_boxes = [boxes[c - 1] for c in cells if c - 1 < len(boxes) and boxes[c - 1] is not None]
    if not cell_boxes:
        return None, []
    low = [max(0, min(b[d].start for b in cell_boxes) - pad) for d in range(len(shape))]
    high = [min(shape[d], max(b[d].stop for b in cell_boxes) + pad) for d in range(len(shape))]
    box = tuple(slice(lo, hi) for lo, hi in zip(low, high))
    return box, [sl.start == 0 for sl in box] + [sl.stop == n for sl, n in zip(box, shape)]


def refine_partition(
    labels: np.ndarray,
    corrected: np.ndarray,
    label_ids: Sequence[int],
    voxel_size: float,
    pad: int = 12,
    min_overlap: float = 0.1,
    **kwargs,
) -> np.ndarray:
    """Refine the borders that a row correction places in merged labels (`refine_parts`).

    A group holds the listed labels and the corrected labels that overlap by `min_overlap` of either, linked as in
    `issues.row_proposals` but only through the listed labels. So each group lies in one proposal group. In each
    group with two or more corrected cells, the voxels of these cells are partitioned again among them. The other
    voxels stay.

    Args:
        labels: The labels before the correction.
        corrected: The corrected labels.
        label_ids: The labels that the correction changed.
        voxel_size: Isotropic voxel size in micrometer.
        pad: The background margin around a group in pixels.
        min_overlap: The minimal overlap that links two labels.
        kwargs: The settings of `refine_parts`.

    Returns:
        The corrected labels with the refined borders.
    """
    out = corrected.copy()
    if not len(label_ids):
        return out
    boxes = ndimage.find_objects(out)
    for _, cells in _groups(labels, corrected, label_ids, min_overlap):
        if len(cells) < 2:
            continue
        box, crop_faces = _cells_box(boxes, cells, out.shape, pad)
        region = out[box]
        local_mask = np.isin(region, cells)
        table = np.zeros(int(max(cells)) + 1, dtype="uint32")
        table[cells] = np.arange(1, len(cells) + 1)
        parts = np.where(local_mask, table[np.where(local_mask, region, 0)], 0)
        refined = refine_parts(local_mask, parts, voxel_size, crop_faces, **kwargs)
        region[local_mask] = np.asarray(cells, dtype=out.dtype)[refined[local_mask] - 1]
    return out
