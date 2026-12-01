import unittest

import numpy as np
import pandas as pd


class TestIhcRowQuality(unittest.TestCase):

    def setUp(self):
        # 60 IHC positions, 9 um apart on an arc with a radius of 300 um, with parallel main axes along z.
        # Cells 20-22 are missing, cell 10 is a fragment, cells 40 and 41 are one merged instance, the
        # main axis of cell 30 is tilted by 60 degree, and cell 50 is round. Label 101 is an instance outside
        # the row next to cell 5, label 102 is far from the row, and label 103 is next to the row but small.
        angles = np.arange(60) * 9.0 / 300.0
        angles[40] = (angles[40] + angles[41]) / 2
        sizes = {10: 9000, 40: 60000}
        rows = [(i + 1, 300.0, angles[i], sizes.get(i, 30000), 1) for i in range(60) if i not in (20, 21, 22, 41)]
        rows += [(101, 308.0, angles[5], 5000, 0), (102, 400.0, angles[30], 30000, 0), (103, 306.0, angles[50], 500, 0)]
        label_ids, radii, phis, sizes, components = map(np.array, zip(*rows))
        self.table = pd.DataFrame({
            "label_id": label_ids,
            "anchor_x": 500 + radii * np.cos(phis),
            "anchor_y": 500 + radii * np.sin(phis),
            "anchor_z": 100.0,
            "n_pixels": sizes,
            "component_labels": components,
        })
        row_ids = label_ids[components == 1]
        tilt = np.radians(60)
        self.ellipsoids = pd.DataFrame({
            "label_id": row_ids,
            "a": 14.0, "b": np.where(row_ids == 51, 13.0, 7.0), "c": 5.0,
            "axis_x": np.where(row_ids == 31, np.sin(tilt), 0.0), "axis_y": 0.0,
            "axis_z": np.where(row_ids == 31, np.cos(tilt), 1.0),
        })
        self.gap_center = np.array([500 + 300 * np.cos(angles[21]), 500 + 300 * np.sin(angles[21]), 100.0])

    def test_ihc_row_quality(self):
        from flamingo_tools.postprocessing.ihc_quality import ihc_row_quality

        objects, windows = ihc_row_quality(self.table, [1], ellipsoids=self.ellipsoids)
        classes = objects.set_index("label_id")["class"]
        self.assertEqual(classes[11], "fragment")
        self.assertEqual(classes[41], "merged")
        self.assertEqual(classes[31], "shape")
        self.assertEqual(classes[51], "shape")
        self.assertEqual(classes[101], "extra")
        self.assertNotIn(102, classes.index)
        self.assertNotIn(103, classes.index)
        self.assertEqual((classes == "normal").sum(), 52)
        totals = windows[["missed", "merged", "fragment", "shape", "off_row", "extra"]].sum().to_dict()
        self.assertEqual(totals, {"missed": 3, "merged": 1, "fragment": 1, "shape": 2, "off_row": 0, "extra": 1})
        self.assertEqual(windows["n_row"].sum(), 56)

        # Without the ellipsoids, the shape errors are not found.
        _, windows = ihc_row_quality(self.table, [1])
        self.assertEqual(windows["shape"].sum(), 0)

    def test_find_crop_centers_quality(self):
        from flamingo_tools.postprocessing.ihc_quality import find_crop_centers_quality, ihc_row_quality

        _, windows = ihc_row_quality(self.table, [1], ellipsoids=self.ellipsoids)
        centers, n_errors = find_crop_centers_quality(windows, n_crops=2, crop_size=(50, 50, 50))
        self.assertEqual(n_errors[0], 3)
        self.assertLess(np.linalg.norm(np.array(centers[0]) - self.gap_center), 60)
        self.assertEqual(len(centers), 2)

        # An existing crop at the gap moves the first crop elsewhere.
        centers, _ = find_crop_centers_quality(windows, n_crops=1, crop_size=(50, 50, 50), exclude=[self.gap_center])
        self.assertGreater(np.linalg.norm(np.array(centers[0]) - self.gap_center), 50)


if __name__ == "__main__":
    unittest.main()
