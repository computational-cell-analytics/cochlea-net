import json
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts",
                             "ihc_postprocessing"))
import comparison_utils as cu  # noqa: E402


def grid_table(scores):
    """A gridsearch table from {(crop, center): dice}; the other two parameters are fixed."""
    return pd.DataFrame([{"crop": crop, "center_distance_threshold": center, "boundary_distance_threshold": 0.6,
                          "distance_smoothing": 1.0, "dice": dice} for (crop, center), dice in scores.items()])


def instances(anchors, sizes):
    anchors = np.asarray(anchors, dtype=float)
    return pd.DataFrame({"label_id": np.arange(1, len(anchors) + 1), "anchor_x": anchors[:, 0],
                         "anchor_y": anchors[:, 1], "anchor_z": anchors[:, 2], "n_pixels": sizes})


class TestGridsearchTables(unittest.TestCase):
    def test_shared_grid_keeps_the_common_combinations(self):
        a = grid_table({("c1", 0.3): 0.9, ("c1", 0.4): 0.8})
        b = grid_table({("c1", 0.4): 0.7, ("c1", 0.5): 0.6})
        tables, n_shared = cu.shared_grid({"a": a, "b": b})
        self.assertEqual(n_shared, 1)
        for table in tables.values():
            self.assertEqual(table["center_distance_threshold"].tolist(), [0.4])

    def test_shared_grid_without_common_combination_raises(self):
        with self.assertRaises(ValueError):
            cu.shared_grid({"a": grid_table({("c1", 0.3): 0.9}), "b": grid_table({("c1", 0.5): 0.9})})

    def test_loao_uses_the_combination_of_the_other_animals(self):
        # Animal A prefers 0.4 strongly; the animals B and C prefer 0.5. The own best (mean) is 0.4.
        scores = {("a1", 0.4): 1.0, ("a1", 0.5): 0.0, ("b1", 0.4): 0.5, ("b1", 0.5): 0.6,
                  ("c1", 0.4): 0.5, ("c1", 0.5): 0.6}
        table = grid_table(scores)
        best, _ = cu.best_combination(table)
        self.assertAlmostEqual(best["center_distance_threshold"], 0.4)
        loao = cu.loao_scores(table, {"a1": "A", "b1": "B", "c1": "C"})
        self.assertAlmostEqual(loao.loc["a1", "dice"], 0.0)
        self.assertAlmostEqual(loao.loc["a1", "center_distance_threshold"], 0.5)
        # Without B, A and C select 0.4 (mean 0.75 against 0.3).
        self.assertAlmostEqual(loao.loc["b1", "dice"], 0.5)

    def test_loao_needs_two_animals(self):
        with self.assertRaises(ValueError):
            cu.loao_scores(grid_table({("a1", 0.4): 1.0, ("a2", 0.4): 0.5}), {"a1": "A", "a2": "A"})

    def test_load_results_merges_folders(self):
        with tempfile.TemporaryDirectory() as folder:
            val_dir = os.path.join(folder, "val")
            os.makedirs(val_dir)
            import imageio.v3 as imageio
            labels = np.zeros((2, 4, 4), dtype=np.uint16)
            labels[0, :2, :2] = 1
            imageio.imwrite(os.path.join(val_dir, "c1.tif"), labels)
            imageio.imwrite(os.path.join(val_dir, "c1_annotations.tif"), labels)
            # Two blocks of center thresholds; 0.4 is in both. The old block 'a' has no F1.
            for block, centers in (("a", (0.3, 0.4)), ("b", (0.4, 0.5))):
                os.makedirs(os.path.join(folder, block))
                records = [{"center_distance_threshold": c, "boundary_distance_threshold": 0.6,
                            "distance_smoothing": 1.0, "dice": c, **({"f1": c + 0.1} if block == "b" else {})}
                           for c in centers]
                with open(os.path.join(folder, block, "c1.json"), "w") as f:
                    json.dump(records, f)
            table = cu.load_results([os.path.join(folder, "a"), os.path.join(folder, "b")], val_dir)
            table = table.sort_values("center_distance_threshold")
            self.assertEqual(table["center_distance_threshold"].tolist(), [0.3, 0.4, 0.5])
            self.assertEqual(table["crop"].unique().tolist(), ["c1"])
            self.assertEqual(set(table.columns), {"crop", *cu.PARAMETERS, "min_size", "fg_threshold", "dice", "f1"})
            # The repeat at 0.4 takes the F1 of block 'b'; 0.3 has no F1.
            np.testing.assert_allclose(table["f1"].to_numpy(), [np.nan, 0.5, 0.6])

            # A block of another setting (min_size 1000) is never merged with the blocks of min_size 0.
            os.makedirs(os.path.join(folder, "c"))
            with open(os.path.join(folder, "c", "c1.json"), "w") as f:
                json.dump([{"center_distance_threshold": 0.6, "boundary_distance_threshold": 0.6,
                            "distance_smoothing": 1.0, "min_size": 1000, "fg_threshold": 0.5, "dice": 0.6}], f)
            with self.assertRaises(ValueError):
                cu.load_results([os.path.join(folder, "a"), os.path.join(folder, "c")], val_dir)

    def test_shared_grid_needs_one_search_setting(self):
        a = grid_table({("c1", 0.4): 0.8})
        b = grid_table({("c1", 0.4): 0.7}).assign(min_size=1000, fg_threshold=0.5)
        with self.assertRaises(ValueError):
            cu.shared_grid({"a": a, "b": b})

    def test_values_at_reads_the_chosen_combination(self):
        table = grid_table({("c1", 0.3): 0.9, ("c1", 0.4): 0.8, ("c2", 0.3): 0.7, ("c2", 0.4): 0.6})
        table["f1"] = [0.1, 0.2, 0.3, 0.4]
        chosen = pd.DataFrame({"center_distance_threshold": [0.4, 0.3], "boundary_distance_threshold": 0.6,
                               "distance_smoothing": 1.0}, index=["c1", "c2"])
        self.assertEqual(cu.values_at(table, chosen, "f1").tolist(), [0.2, 0.3])
        chosen.loc["c2", "center_distance_threshold"] = 0.5
        self.assertTrue(np.isnan(cu.values_at(table, chosen, "f1")["c2"]))

    def test_subgrid_keeps_the_named_values(self):
        table = grid_table({("c1", 0.3): 0.9, ("c1", 0.35): 0.8, ("c1", 0.4): 0.7})
        # 0.1 + 0.2 is not exactly 0.3: the values are compared after rounding.
        selected = cu.subgrid(table, {"center_distance_threshold": [0.1 + 0.2, 0.4]})
        self.assertEqual(selected["center_distance_threshold"].tolist(), [0.3, 0.4])
        self.assertEqual(len(cu.subgrid(table, {"distance_smoothing": [1.0]})), 3)
        self.assertTrue(cu.subgrid(table, {"center_distance_threshold": [0.5]}).empty)
        with self.assertRaises(ValueError):
            cu.subgrid(table, {"center": [0.3]})

    def test_split_train_crops_reads_the_training_images(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "split.json")
            with open(path, "w") as f:
                json.dump({"train": {"images": ["/data/val/X_crop_1.tif", "/data/train/X_crop_2.tif"],
                                     "labels": ["/data/val/X_crop_1_annotations.tif",
                                                "/data/train/X_crop_2_annotations.tif"]},
                           "val": {"images": ["/data/train/X_crop_3.tif"],
                                   "labels": ["/data/train/X_crop_3_annotations.tif"]}}, f)
            self.assertEqual(cu.split_train_crops(path), {"X_crop_1", "X_crop_2"})


class TestInstances(unittest.TestCase):
    def setUp(self):
        self.row = instances([[0, 0, 0], [10, 0, 0], [20, 0, 0]], [1000, 1000, 1000])

    def test_identical_sets_agree(self):
        self.assertEqual(cu.agreement(self.row, self.row), 1.0)

    def test_match_needs_distance_and_size_ratio(self):
        other = instances([[1, 0, 0], [15, 0, 0], [20, 1, 0]], [1100, 1000, 2000])
        index_a, index_b = cu.match_instances(self.row, other)
        # The second instance is 5 um away and the third has the size ratio 2.
        self.assertEqual(index_a.tolist(), [0])
        self.assertEqual(index_b.tolist(), [0])
        self.assertAlmostEqual(cu.agreement(self.row, other), 2 / 6)

    def test_empty_sets(self):
        empty = self.row.iloc[:0]
        self.assertEqual(len(cu.match_instances(empty, self.row)[0]), 0)
        self.assertEqual(cu.agreement(empty, self.row), 0.0)
        self.assertTrue(np.isnan(cu.agreement(empty, empty)))

    def test_count_classes(self):
        path = np.column_stack([np.arange(0, 101), np.zeros(101), np.zeros(101)]).astype(float)
        table = instances([[10, 0, 0], [20, 5, 0], [30, 5, 0], [40, 50, 0], [50, 50, 0]],
                          [6000, 6000, 100, 6000, 100])
        classes = cu.count_classes(table, row_ids=[1], path=path, max_distance=15.0, min_size=5000)
        self.assertEqual(classes["class"].tolist(), ["row", "near", "near_small", "far", "far_small"])
        self.assertAlmostEqual(classes["distance"].iloc[3], 50.0)

    def test_error_events(self):
        row = pd.DataFrame({
            "class": ["normal", "fragment", "fragment", "merged", "fragment", "fragment", "fragment"],
            "s": [0.0, 10.0, 18.0, 30.0, 60.0, 100.0, 120.0],
            "n_rel": [1.0, 0.45, 0.5, 2.9, 0.3, 0.5, 0.5],
            "n_cells": [1, 1, 1, 3, 1, 1, 1],
        })
        events = cu.error_events(row)
        # Split: the halves at 10 and 18 um. Single: 60 um (40 um to the next fragment), 100 and 120 um (20 um
        # apart). Merge: 3 cells count 2 errors.
        self.assertEqual(events, {"merged": 1, "merge_errors": 2, "fragments": 5, "split_events": 1,
                                  "single_fragments": 3, "error_events": 6})

    def test_error_events_pairs_each_fragment_once(self):
        row = pd.DataFrame({"class": ["fragment"] * 3, "s": [0.0, 8.0, 16.0], "n_rel": [0.5, 0.5, 0.5],
                            "n_cells": [1, 1, 1]})
        events = cu.error_events(row)
        self.assertEqual((events["split_events"], events["single_fragments"]), (1, 1))

    def test_parse_combination(self):
        self.assertEqual(cu.parse_combination("c0.35_b0.55_s1.5"), (0.35, 0.55, 1.5))
        with self.assertRaises(ValueError):
            cu.parse_combination("c0.35_b0.55")

    def test_mean_subset_range(self):
        self.assertAlmostEqual(cu.mean_subset_range([1, 2, 3, 10], 3), 7.0)
        self.assertAlmostEqual(cu.mean_subset_range([1, 2, 3, 10], 4), 9.0)
        with self.assertRaises(ValueError):
            cu.mean_subset_range([1, 2], 3)


class TestSuspectCells(unittest.TestCase):
    def test_a_cell_that_every_judge_misses_is_a_suspect(self):
        cells = pd.DataFrame([
            {"model": "j1", "crop": "c", "cell": 1, "matched": False, "cause": "merge"},
            {"model": "j2", "crop": "c", "cell": 1, "matched": False, "cause": "merge"},
            {"model": "j1", "crop": "c", "cell": 2, "matched": False, "cause": "split"},
            {"model": "j2", "crop": "c", "cell": 2, "matched": True, "cause": None},
            {"model": "trained", "crop": "c", "cell": 3, "matched": False, "cause": "boundary"},
            {"model": "j1", "crop": "c", "cell": 3, "matched": False, "cause": "boundary"},
        ])
        table = cu.suspect_cells(cells, judges=["j1", "j2"]).set_index("cell")
        self.assertTrue(table.loc[1, "suspect"])
        self.assertEqual(table.loc[1, "cause"], "merge")
        self.assertEqual(table.loc[1, "same_cause"], 2)
        self.assertFalse(table.loc[2, "suspect"])
        # Cell 3 has one judge only.
        self.assertFalse(table.loc[3, "suspect"])
        self.assertEqual(table.loc[3, "judges"], 1)


if __name__ == "__main__":
    unittest.main()
