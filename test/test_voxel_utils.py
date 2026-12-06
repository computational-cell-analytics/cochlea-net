import unittest

import numpy as np


class TestVoxelUtils(unittest.TestCase):
    def test_normalize_voxel_size(self):
        from flamingo_tools.voxel_utils import normalize_voxel_size

        self.assertEqual(normalize_voxel_size(0.38), (0.38, 0.38, 0.38))
        self.assertEqual(normalize_voxel_size(1), (1.0, 1.0, 1.0))
        self.assertEqual(normalize_voxel_size(np.float32(0.5)), (0.5, 0.5, 0.5))
        self.assertEqual(normalize_voxel_size([0.38]), (0.38, 0.38, 0.38))
        self.assertEqual(normalize_voxel_size(np.array([0.76, 0.76, 3.0])), (0.76, 0.76, 3.0))
        with self.assertRaises(ValueError):
            normalize_voxel_size((0.38, 0.38))

    def test_position_to_voxel(self):
        from flamingo_tools.voxel_utils import position_to_voxel

        # The position is (x, y, z), the voxel (z, y, x).
        np.testing.assert_array_equal(position_to_voxel([10.0, 20.0, 30.0], (1.0, 2.0, 3.0)), [10, 10, 10])
        np.testing.assert_array_equal(position_to_voxel([10.0, 20.0, 30.0], 1.0, scale=1), [15, 10, 5])

    def test_boxes_and_border(self):
        from flamingo_tools.voxel_utils import (
            box_at_border, padded_box, union_box, voxel_box, voxels_at_border,
        )

        shape = (10, 12, 14)
        inside = np.array([[2, 3, 4], [5, 6, 7]])
        on_border = np.array([[0, 3, 4], [5, 6, 7]])
        self.assertEqual(voxel_box(inside, shape), (slice(2, 6), slice(3, 7), slice(4, 8)))
        self.assertEqual(voxel_box(inside, shape, pad=3), (slice(0, 9), slice(0, 10), slice(1, 11)))
        self.assertEqual(padded_box(voxel_box(inside, shape), shape, 1), voxel_box(inside, shape, pad=1))

        for voxels in (inside, on_border, np.array([[9, 3, 4]])):
            self.assertEqual(box_at_border(voxel_box(voxels, shape), shape), voxels_at_border(voxels, shape).any())
        np.testing.assert_array_equal(voxels_at_border(on_border, shape), [True, False])

        boxes = [voxel_box(inside[:1], shape), voxel_box(inside[1:], shape)]
        self.assertEqual(union_box(boxes, shape), voxel_box(inside, shape))
        self.assertEqual(union_box(boxes, shape, pad=3), voxel_box(inside, shape, pad=3))

    def test_projected_extent(self):
        from flamingo_tools.voxel_utils import projected_extent

        voxels = np.stack([np.zeros(101), np.zeros(101), np.arange(101)], axis=1)
        direction = np.array([0.0, 0.0, 1.0])
        self.assertAlmostEqual(projected_extent(voxels, direction), 96.0)
        self.assertAlmostEqual(projected_extent(voxels, direction, voxel_size=0.5), 48.0)


if __name__ == "__main__":
    unittest.main()
