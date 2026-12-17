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
        objects, windows = ihc_row_quality(self.table, [1])
        self.assertEqual(windows["shape"].sum(), 0)

        # The default path is the linked row path.
        from flamingo_tools.postprocessing.label_components import linked_row_path

        explicit, _ = ihc_row_quality(self.table, [1], path=linked_row_path(self.table, [1]))
        pd.testing.assert_frame_equal(explicit, objects)

    def test_gap_between_components(self):
        from flamingo_tools.postprocessing.ihc_quality import ihc_row_quality
        from flamingo_tools.postprocessing.label_components import linked_row_path

        # The gap of cells 20-22 separates two components: it is a break of the row, not 3 missed cells.
        split = self.table.copy()
        split.loc[split["component_labels"].eq(1) & split["label_id"].gt(20), "component_labels"] = 2
        _, windows = ihc_row_quality(split, [1, 2])
        self.assertEqual(windows["missed"].sum(), 0)
        # A refined row that merged the two seed components into component 1 keeps the break, if the path
        # components of the seed come with the path.
        path, components = linked_row_path(split, [1, 2], return_components=True)
        _, windows = ihc_row_quality(self.table, [1], path=path, path_components=components)
        self.assertEqual(windows["missed"].sum(), 0)
        _, windows = ihc_row_quality(self.table, [1], path=path)
        self.assertEqual(windows["missed"].sum(), 3)

    def test_find_crop_centers_quality(self):
        from flamingo_tools.analysis.training_data_utils import check_overlapping_crops
        from flamingo_tools.postprocessing.ihc_quality import find_crop_centers_quality, ihc_row_quality

        objects, _ = ihc_row_quality(self.table, [1], ellipsoids=self.ellipsoids)
        size = (100, 100, 60)
        options = {"n_crops": 10, "crop_size": size, "flag_range": (0.1, 0.5), "min_row": 5}
        crops = find_crop_centers_quality(objects, **options)
        # The first crop holds the merged instance and the tilted cell. The crops with the fragment have 1 flagged
        # instance of 11 or 12, below the flag range.
        self.assertEqual(crops["flagged"].tolist(), [2, 1])
        self.assertEqual((crops.loc[0, "merged"], crops.loc[0, "shape"]), (1, 1))
        self.assertEqual(crops["fragment"].sum(), 0)
        centers = crops[["center_x", "center_y", "center_z"]].values
        self.assertFalse(check_overlapping_crops(centers[0], centers[1], size))

        # Crops with too many flagged or too few row instances, and crops outside the volume are not chosen.
        self.assertEqual(len(find_crop_centers_quality(objects, **{**options, "flag_range": (0.5, 1.0)})), 0)
        self.assertEqual(len(find_crop_centers_quality(objects, **{**options, "min_row": 100})), 0)
        self.assertEqual(len(find_crop_centers_quality(objects, **options, bounds=(1000, 1000, 120))), 0)

        # An existing crop moves the first crop elsewhere.
        crops = find_crop_centers_quality(objects, **options, exclude=[centers[0]])
        first = crops[["center_x", "center_y", "center_z"]].values[0]
        self.assertFalse(check_overlapping_crops(first, centers[0], size))

    def test_find_crop_centers_quality_gap(self):
        from flamingo_tools.postprocessing.ihc_quality import find_crop_centers_quality

        # A straight row along x, 10 um apart. Instance 5 is merged, instance 20 is a fragment, and the gap after
        # instance 20 misses 3 cells, so each crop with the fragment also holds the gap.
        x = np.arange(30) * 10.0
        objects = pd.DataFrame({
            "label_id": np.arange(1, 31), "anchor_x": x, "anchor_y": 50.0, "anchor_z": 50.0, "s": x,
            "class": np.where(x == 50, "merged", np.where(x == 200, "fragment", "normal")),
            "missed": np.where(x == 200, 3, 0),
        })
        options = {"n_crops": 10, "crop_size": (60, 60, 60), "flag_range": (0.1, 0.5), "min_row": 5}
        crops = find_crop_centers_quality(objects, **options)
        self.assertEqual((crops["merged"].sum(), crops["fragment"].sum()), (1, 0))
        crops = find_crop_centers_quality(objects, **options, max_missed=3)
        self.assertEqual((crops["merged"].sum(), crops["fragment"].sum()), (1, 1))
        self.assertEqual(crops.loc[crops["fragment"] == 1, "missed"].item(), 3)

        # Without a candidate instance, there is no crop. A row of one instance has the path fraction 0.
        for classes in (["extra", "off_row"], ["normal", "extra"]):
            few = objects.iloc[:2].assign(**{"class": classes})
            crops = find_crop_centers_quality(few, **{**options, "flag_range": (0.0, 1.0), "min_row": 1})
            self.assertIn("rate", crops)
            self.assertEqual(crops["path_fraction"].tolist(), [] if classes[0] == "extra" else [0.0])

    def test_local_synapse_ratio(self):
        from flamingo_tools.postprocessing.ihc_quality import local_synapse_ratio

        ihcs = pd.DataFrame({"length_fraction": np.linspace(0, 1, 30), "syn_per_IHC": np.full(30, 2)})
        ihcs.loc[15, "syn_per_IHC"] = 10
        # A shuffled table with another index keeps the value of each IHC.
        shuffled = ihcs.sample(frac=1, random_state=0).set_axis(np.arange(100, 130))
        ratio = local_synapse_ratio(shuffled)
        self.assertTrue(ratio.index.equals(shuffled.index))
        self.assertEqual(ratio[shuffled["syn_per_IHC"] == 10].tolist(), [5.0])
        self.assertTrue((ratio[shuffled["syn_per_IHC"] == 2] == 1.0).all())
        # A duplicate index also keeps the value of each IHC.
        duplicate = shuffled.set_axis(np.zeros(30, dtype=int))
        np.testing.assert_array_equal(local_synapse_ratio(duplicate).values, ratio.values)
        # The count can have another column name.
        renamed = shuffled.rename(columns={"syn_per_IHC": "syn"})
        self.assertTrue(local_synapse_ratio(renamed, column="syn").equals(ratio))
        # A median of 0 gives NaN.
        self.assertTrue(local_synapse_ratio(ihcs.assign(syn_per_IHC=0)).isna().all())


if __name__ == "__main__":
    unittest.main()
