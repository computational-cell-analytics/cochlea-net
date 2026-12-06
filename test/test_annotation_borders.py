import unittest

import numpy as np


def two_cells(shift=0):
    """Two touching ellipsoids side by side along y, elongated along z, and their true partition.

    The cells overlap, so their union has a crease where they meet. The true border is where the normalized
    distances to the two centers are equal. `shift` moves the second cell along x, so the border is oblique.
    """
    shape = (50, 50, 36)
    z, y, x = np.indices(shape).astype(float)
    distances = []
    for center_y, center_x in ((18.0, 18.0), (31.0, 18.0 + shift)):
        distances.append(np.sqrt(((z - 25) / 16) ** 2 + ((y - center_y) / 7.5) ** 2 + ((x - center_x) / 6) ** 2))
    distances = np.stack(distances)
    mask = distances.min(axis=0) <= 1
    truth = np.where(mask, distances.argmin(axis=0) + 1, 0).astype("uint32")
    return mask, truth


def accuracy(parts, truth):
    inside = truth > 0
    return float((parts[inside] == truth[inside]).mean())


class TestBorders(unittest.TestCase):

    def test_concavity(self):
        from scipy import ndimage

        from flamingo_tools.annotation.borders import concavity, interface, surface

        mask, truth = two_cells()
        concave = concavity(mask, voxel_size=0.5, sigma=1.5)
        outer = surface(mask)
        rim = outer & ndimage.binary_dilation(interface(truth, 1, 2))
        far = outer & (np.indices(mask.shape)[1] < 16)
        # The surface next to the true border (the crease) is concave; the far sides of the cells are convex.
        self.assertGreater(np.median(concave[rim]), np.percentile(concave[outer], 90))
        self.assertLess(np.median(concave[far]), 0.0)
        # A crop face is no surface: the mask continues beyond it, so the cut gives no extreme curvature.
        cut = mask[:, :, :18]
        faces = (False, False, False, False, False, True)
        self.assertLess(np.abs(concavity(cut, 0.5, 1.5, faces)[surface(cut)]).max(), 0.5)

    def test_refine_parts(self):
        from flamingo_tools.annotation.borders import refine_parts

        for shift in (0, 5):
            mask, truth = two_cells(shift)
            # A cut perpendicular to y, 3 px off the true border.
            start = np.where(mask, np.where(np.indices(mask.shape)[1] < 28, 1, 2), 0).astype("uint32")
            refined = refine_parts(mask, start, voxel_size=0.5)
            self.assertEqual(set(np.unique(refined[mask]).tolist()), {1, 2})
            self.assertGreater(accuracy(refined, truth), accuracy(start, truth) + 0.03)
            self.assertGreater(accuracy(refined, truth), 0.97)

    def test_refine_parts_keeps_the_count(self):
        from unittest import mock

        from flamingo_tools.annotation import borders

        mask, _ = two_cells()
        start = np.where(mask, np.where(np.indices(mask.shape)[1] < 28, 1, 2), 0).astype("uint32")
        # A step that empties a part gives back the start partition.
        with mock.patch.object(borders, "crease_parts", return_value=mask.astype("uint32")):
            np.testing.assert_array_equal(borders.refine_parts(mask, start, voxel_size=0.5), start)

    def test_refine_partition(self):
        from flamingo_tools.annotation.borders import refine_partition

        mask, truth = two_cells(shift=3)
        labels = np.zeros((50, 70, 36), dtype="uint32")
        labels[:, :50][mask] = 5
        # A third cell that touches the merged label and is not part of the correction.
        labels[10:40, 50:60, 12:24] = 8
        corrected = labels.copy()
        corrected[:, :28][labels[:, :28] == 5] = 5
        corrected[:, 28:50][labels[:, 28:50] == 5] = 9
        refined = refine_partition(labels, corrected, [5], voxel_size=0.5)
        true_labels = np.where(truth == 2, 9, np.where(truth == 1, 5, 0))
        self.assertGreater(accuracy(refined[:, :50], true_labels), accuracy(corrected[:, :50], true_labels) + 0.03)
        np.testing.assert_array_equal(refined == 8, labels == 8)
        np.testing.assert_array_equal(refined > 0, corrected > 0)
        # Without listed labels, nothing changes.
        np.testing.assert_array_equal(refine_partition(labels, corrected, [], voxel_size=0.5), corrected)


if __name__ == "__main__":
    unittest.main()
