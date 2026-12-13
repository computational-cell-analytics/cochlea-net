import importlib.util
import json
import os
import tempfile
import unittest

import imageio.v3 as imageio
import numpy as np
import torch
from torch_em.model import UNet3d

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COMPARE_SCRIPT = os.path.join(REPO_ROOT, "scripts", "prediction", "compare_gridsearch.py")


class TestIHCGridsearch(unittest.TestCase):
    shape = (32, 64, 64)

    GRID_SEARCH_VALUES = {
        "center_distance_threshold": [0.4, 0.6],
        "boundary_distance_threshold": [0.4, 0.6],
        "distance_smoothing": [0.0, 0.5],
    }

    def _create_model(self, tmp_dir):
        model = UNet3d(in_channels=1, out_channels=3, initial_features=4, depth=2)
        model_path = os.path.join(tmp_dir, "model.pt")
        torch.save(model, model_path)
        return model_path

    def _create_val_dir(self, tmp_dir, n_images=2):
        val_dir = os.path.join(tmp_dir, "val")
        os.makedirs(val_dir)
        rng = np.random.default_rng(0)
        for i in range(n_images):
            image = rng.integers(0, 255, size=self.shape, dtype=np.uint16)
            label = rng.integers(0, 3, size=self.shape, dtype=np.uint16)
            imageio.imwrite(os.path.join(val_dir, f"sample_{i:02d}.tif"), image)
            imageio.imwrite(os.path.join(val_dir, f"sample_{i:02d}_annotations.tif"), label)
        return val_dir

    def _add_empty_crop(self, val_dir):
        image = np.random.default_rng(1).integers(0, 255, size=self.shape, dtype=np.uint16)
        imageio.imwrite(os.path.join(val_dir, "sample_empty.tif"), image)
        imageio.imwrite(os.path.join(val_dir, "sample_empty_annotations.tif"), np.zeros(self.shape, dtype=np.uint16))

    def test_find_image_label_pairs(self):
        from flamingo_tools.segmentation.gridsearch import _find_image_label_pairs
        with tempfile.TemporaryDirectory() as tmp_dir:
            val_dir = self._create_val_dir(tmp_dir, n_images=3)
            pairs = _find_image_label_pairs(val_dir)
            self.assertEqual(len(pairs), 3)
            for image_path, label_path in pairs:
                self.assertTrue(os.path.exists(image_path))
                self.assertTrue(os.path.exists(label_path))
                self.assertFalse(image_path.endswith("_annotations.tif"))
                self.assertTrue(label_path.endswith("_annotations.tif"))

    def test_gridsearch_returns_best_params(self):
        from flamingo_tools.segmentation.gridsearch import gridsearch_watershed_params
        with tempfile.TemporaryDirectory() as tmp_dir:
            val_dir = self._create_val_dir(tmp_dir)
            model_path = self._create_model(tmp_dir)
            best_params, best_score = gridsearch_watershed_params(
                val_dir, model_path,
                grid_search_values=self.GRID_SEARCH_VALUES,
                block_shape=(32, 64, 64), halo=(4, 8, 8),
            )
            self.assertIsInstance(best_params, dict)
            self.assertIn("center_distance_threshold", best_params)
            self.assertIn("boundary_distance_threshold", best_params)
            self.assertIn("distance_smoothing", best_params)
            self.assertIsInstance(best_score, float)
            self.assertGreaterEqual(best_score, 0.0)
            self.assertLessEqual(best_score, 1.0)

    def test_gridsearch_writes_per_image_json(self):
        from flamingo_tools.segmentation.gridsearch import gridsearch_watershed_params
        with tempfile.TemporaryDirectory() as tmp_dir:
            val_dir = self._create_val_dir(tmp_dir)
            model_path = self._create_model(tmp_dir)
            result_dir = os.path.join(tmp_dir, "results")
            gridsearch_watershed_params(
                val_dir, model_path,
                result_dir=result_dir,
                grid_search_values=self.GRID_SEARCH_VALUES,
                block_shape=(32, 64, 64), halo=(4, 8, 8),
            )
            json_files = [f for f in os.listdir(result_dir) if f.endswith(".json")]
            self.assertEqual(len(json_files), 2)
            for jf in json_files:
                with open(os.path.join(result_dir, jf)) as fh:
                    records = json.load(fh)
                # 2×2×2 combos = 8 records per image
                self.assertEqual(len(records), 8)
                for rec in records:
                    self.assertIn("dice", rec)
                    self.assertIn("center_distance_threshold", rec)
                    self.assertTrue(0.0 <= rec["f1"] <= 1.0)
                    self.assertEqual((rec["min_size"], rec["fg_threshold"]), (1000, 0.5))

    def test_gridsearch_cache_of_another_setting_raises(self):
        from flamingo_tools.segmentation.gridsearch import gridsearch_watershed_params
        kwargs = dict(grid_search_values=self.GRID_SEARCH_VALUES, block_shape=(32, 64, 64), halo=(4, 8, 8))
        with tempfile.TemporaryDirectory() as tmp_dir:
            val_dir = self._create_val_dir(tmp_dir, n_images=1)
            result_dir = os.path.join(tmp_dir, "results")
            os.makedirs(result_dir)
            # Records of a search before 2026-12-13 name no setting; they come from min_size 0.
            records = [{"center_distance_threshold": c, "boundary_distance_threshold": b, "distance_smoothing": s,
                        "dice": 0.5} for c in (0.4, 0.6) for b in (0.4, 0.6) for s in (0.0, 0.5)]
            with open(os.path.join(result_dir, "sample_00.json"), "w") as fh:
                json.dump(records, fh)

            # No prediction runs: all combinations of min_size 0 are in the file.
            params, score = gridsearch_watershed_params(
                val_dir, "nonexistent_model.pt", result_dir=result_dir, min_size=0, **kwargs
            )
            self.assertAlmostEqual(score, 0.5)
            with self.assertRaises(ValueError):
                gridsearch_watershed_params(val_dir, "nonexistent_model.pt", result_dir=result_dir, **kwargs)

    def test_gridsearch_resumes_from_cache(self):
        from flamingo_tools.segmentation.gridsearch import gridsearch_watershed_params
        with tempfile.TemporaryDirectory() as tmp_dir:
            val_dir = self._create_val_dir(tmp_dir, n_images=1)
            model_path = self._create_model(tmp_dir)
            result_dir = os.path.join(tmp_dir, "results")

            # First run: writes JSON
            params1, score1 = gridsearch_watershed_params(
                val_dir, model_path,
                result_dir=result_dir,
                grid_search_values=self.GRID_SEARCH_VALUES,
                block_shape=(32, 64, 64), halo=(4, 8, 8),
            )

            # Second run: must load from cache (model path is invalid to verify no re-prediction)
            params2, score2 = gridsearch_watershed_params(
                val_dir, "nonexistent_model.pt",
                result_dir=result_dir,
                grid_search_values=self.GRID_SEARCH_VALUES,
                block_shape=(32, 64, 64), halo=(4, 8, 8),
            )

            self.assertEqual(params1, params2)
            self.assertAlmostEqual(score1, score2, places=6)

    def test_gridsearch_extends_cache_with_new_values(self):
        from flamingo_tools.segmentation.gridsearch import gridsearch_watershed_params
        kwargs = dict(block_shape=(32, 64, 64), halo=(4, 8, 8))
        with tempfile.TemporaryDirectory() as tmp_dir:
            val_dir = self._create_val_dir(tmp_dir, n_images=1)
            model_path = self._create_model(tmp_dir)
            result_dir = os.path.join(tmp_dir, "results")
            cache_path = os.path.join(result_dir, "sample_00.json")
            params1, score1 = gridsearch_watershed_params(
                val_dir, model_path, result_dir=result_dir, grid_search_values=self.GRID_SEARCH_VALUES, **kwargs
            )
            with open(cache_path) as fh:
                first = json.load(fh)

            extended = dict(self.GRID_SEARCH_VALUES, center_distance_threshold=[0.3, 0.4, 0.6])
            gridsearch_watershed_params(val_dir, model_path, result_dir=result_dir,
                                        grid_search_values=extended, **kwargs)
            with open(cache_path) as fh:
                second = json.load(fh)
            # Only the 4 combinations with center 0.3 are new; the first 8 records stay unchanged.
            self.assertEqual(len(second), 12)
            self.assertEqual(second[:8], first)
            self.assertEqual(sorted({r["center_distance_threshold"] for r in second[8:]}), [0.3])

            # The best combination comes from the requested grid only; no prediction runs.
            params3, score3 = gridsearch_watershed_params(
                val_dir, "nonexistent_model.pt", result_dir=result_dir,
                grid_search_values=self.GRID_SEARCH_VALUES, **kwargs
            )
            self.assertEqual(params1, params3)
            self.assertAlmostEqual(score1, score3, places=6)

    def test_grid_edges(self):
        import pandas as pd
        from flamingo_tools.segmentation.gridsearch import grid_edges
        names = ("center_distance_threshold", "boundary_distance_threshold", "distance_smoothing")
        rows = [dict(zip(names, (c, b, 1.0))) for c in (0.3, 0.4, 0.5) for b in (0.5, 0.6)]
        # Block of a second search: center 0.2 only at boundary 0.6.
        rows.append(dict(zip(names, (0.2, 0.6, 1.0))))
        table = pd.DataFrame(rows)
        best = dict(zip(names, (0.3, 0.5, 1.0)))
        # Along center at boundary 0.5, the values are 0.3 to 0.5: 0.3 is an edge.
        self.assertEqual(grid_edges(table, best), ["center_distance_threshold at grid minimum",
                                                   "boundary_distance_threshold at grid minimum"])
        # At boundary 0.6, center 0.2 exists, so center 0.3 is inside; boundary 0.6 is the maximum.
        self.assertEqual(grid_edges(table, dict(zip(names, (0.3, 0.6, 1.0)))),
                         ["boundary_distance_threshold at grid maximum"])
        # A single smoothing value gives no note.
        self.assertEqual(grid_edges(table, dict(zip(names, (0.4, 0.6, 1.0)))),
                         ["boundary_distance_threshold at grid maximum"])

    def test_get_or_compute_best_params_caches(self):
        from flamingo_tools.segmentation.gridsearch import get_or_compute_best_params
        with tempfile.TemporaryDirectory() as tmp_dir:
            val_dir = self._create_val_dir(tmp_dir)
            model_path = self._create_model(tmp_dir)
            result_dir = os.path.join(tmp_dir, "results")

            params1, score1 = get_or_compute_best_params(
                model_path, val_dir,
                result_dir=result_dir,
                grid_search_values=self.GRID_SEARCH_VALUES,
                block_shape=(32, 64, 64), halo=(4, 8, 8),
            )

            cache_path = os.path.splitext(model_path)[0] + "_best_params.json"
            self.assertTrue(os.path.exists(cache_path))

            params2, score2 = get_or_compute_best_params(
                model_path, val_dir,
                result_dir=result_dir,
                grid_search_values=self.GRID_SEARCH_VALUES,
                block_shape=(32, 64, 64), halo=(4, 8, 8),
            )

            self.assertEqual(params1, params2)
            self.assertAlmostEqual(score1, score2, places=6)

    def test_gridsearch_skips_empty_annotation(self):
        from flamingo_tools.segmentation.gridsearch import gridsearch_watershed_params
        kwargs = dict(grid_search_values=self.GRID_SEARCH_VALUES, block_shape=(32, 64, 64), halo=(4, 8, 8))
        with tempfile.TemporaryDirectory() as tmp_dir:
            val_dir = self._create_val_dir(tmp_dir, n_images=1)
            model_path = self._create_model(tmp_dir)
            params1, score1 = gridsearch_watershed_params(
                val_dir, model_path, result_dir=os.path.join(tmp_dir, "without_empty"), **kwargs
            )

            self._add_empty_crop(val_dir)
            result_dir = os.path.join(tmp_dir, "with_empty")
            params2, score2 = gridsearch_watershed_params(val_dir, model_path, result_dir=result_dir, **kwargs)

            self.assertEqual(os.listdir(result_dir), ["sample_00.json"])
            self.assertEqual(params1, params2)
            self.assertAlmostEqual(score1, score2, places=6)

    def test_gridsearch_raises_without_objects(self):
        from flamingo_tools.segmentation.gridsearch import gridsearch_watershed_params
        with tempfile.TemporaryDirectory() as tmp_dir:
            val_dir = os.path.join(tmp_dir, "val")
            os.makedirs(val_dir)
            self._add_empty_crop(val_dir)
            # No prediction runs for an empty crop, so the model path is not read.
            with self.assertRaises(ValueError):
                gridsearch_watershed_params(val_dir, "nonexistent_model.pt", grid_search_values=self.GRID_SEARCH_VALUES)

    def test_load_gridsearch_results_ignores_empty_crop(self):
        from flamingo_tools.segmentation.gridsearch import load_gridsearch_results
        with tempfile.TemporaryDirectory() as tmp_dir:
            val_dir = self._create_val_dir(tmp_dir, n_images=1)
            self._add_empty_crop(val_dir)
            result_dir = os.path.join(tmp_dir, "results")
            os.makedirs(result_dir)
            record = {"center_distance_threshold": 0.4, "boundary_distance_threshold": 0.4,
                      "distance_smoothing": 0.0, "dice": 0.8}
            for stem in ("sample_00", "sample_empty"):
                with open(os.path.join(result_dir, f"{stem}.json"), "w") as fh:
                    json.dump([record], fh)

            table = load_gridsearch_results(result_dir, val_dir)
            self.assertEqual(table["crop"].tolist(), ["sample_00"])
            self.assertEqual(set(table.columns), {"crop", *record, "min_size", "fg_threshold"})
            self.assertEqual((table["min_size"].iloc[0], table["fg_threshold"].iloc[0]), (0, 0.5))

            os.remove(os.path.join(result_dir, "sample_00.json"))
            with self.assertRaises(FileNotFoundError):
                load_gridsearch_results(result_dir, val_dir)

    def test_get_or_compute_best_params_params_path(self):
        from flamingo_tools.segmentation.gridsearch import get_or_compute_best_params
        with tempfile.TemporaryDirectory() as tmp_dir:
            val_dir = self._create_val_dir(tmp_dir, n_images=1)
            model_path = self._create_model(tmp_dir)
            params_path = os.path.join(tmp_dir, "other_val_set", "best_params.json")

            params, score = get_or_compute_best_params(
                model_path, val_dir,
                grid_search_values=self.GRID_SEARCH_VALUES,
                params_path=params_path,
                block_shape=(32, 64, 64), halo=(4, 8, 8),
            )

            self.assertTrue(os.path.exists(params_path))
            self.assertFalse(os.path.exists(os.path.splitext(model_path)[0] + "_best_params.json"))
            with open(params_path) as fh:
                self.assertEqual(json.load(fh), {"params": params, "score": score,
                                                 "grid_search_values": self.GRID_SEARCH_VALUES,
                                                 "min_size": 1000, "fg_threshold": 0.5})

            # A file of another grid or setting raises; the stored best is never taken for another search.
            larger = dict(self.GRID_SEARCH_VALUES, center_distance_threshold=[0.3, 0.4, 0.6])
            for kwargs in ({"grid_search_values": larger},
                           {"grid_search_values": self.GRID_SEARCH_VALUES, "min_size": 0}):
                with self.subTest(**kwargs), self.assertRaises(ValueError):
                    get_or_compute_best_params(model_path, val_dir, params_path=params_path, **kwargs)

            # A file before 2026-12-13 does not store its search and loads for every search.
            with open(params_path, "w") as fh:
                json.dump({"params": params, "score": score}, fh)
            self.assertEqual(get_or_compute_best_params(model_path, val_dir, grid_search_values=larger,
                                                        params_path=params_path), (params, score))

    def test_load_gridsearch_results_raises_for_incomplete_combinations(self):
        from flamingo_tools.segmentation.gridsearch import load_gridsearch_results
        with tempfile.TemporaryDirectory() as tmp_dir:
            val_dir = self._create_val_dir(tmp_dir, n_images=2)
            result_dir = os.path.join(tmp_dir, "results")
            os.makedirs(result_dir)
            # The extension to center 0.6 stopped after the first image.
            for stem, centers in (("sample_00", (0.4, 0.6)), ("sample_01", (0.4,))):
                records = [{"center_distance_threshold": c, "boundary_distance_threshold": 0.4,
                            "distance_smoothing": 0.0, "dice": 0.8} for c in centers]
                with open(os.path.join(result_dir, f"{stem}.json"), "w") as fh:
                    json.dump(records, fh)
            with self.assertRaises(ValueError):
                load_gridsearch_results(result_dir, val_dir)

    def test_search_setting(self):
        import pandas as pd
        from flamingo_tools.segmentation.gridsearch import search_setting
        self.assertEqual(search_setting(pd.DataFrame({"dice": [0.5]})), {"min_size": 0, "fg_threshold": 0.5})
        table = pd.DataFrame({"dice": [0.5, 0.6], "min_size": [1000, 1000], "fg_threshold": [0.5, 0.5]})
        self.assertEqual(search_setting(table), {"min_size": 1000, "fg_threshold": 0.5})
        table.loc[1, "min_size"] = 0
        with self.assertRaises(ValueError):
            search_setting(table)


def _load_compare_script():
    spec = importlib.util.spec_from_file_location("compare_gridsearch", COMPARE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestCompareGridsearch(unittest.TestCase):
    # Two animals: A-1 with the left and right cochlea, B-2 with one cochlea.
    CROPS = ("A-1-L_crop_0_Vglut3", "A-1-R_crop_0_Vglut3", "B-2-L_crop_0_Vglut3")
    # (center, boundary, smoothing) -> Dice per crop of model 'a'.
    DICE_A = {(0.4, 0.5, 0.0): [0.6, 0.7, 0.8], (0.6, 0.5, 0.0): [0.5, 0.5, 0.5]}

    def setUp(self):
        self.compare_gridsearch = _load_compare_script()
        self.tmp_dir = tempfile.mkdtemp()
        self.val_dir = os.path.join(self.tmp_dir, "val")
        os.makedirs(self.val_dir)
        labels = np.zeros((2, 4, 4), dtype=np.uint16)
        labels[0, :2, :2] = 1
        for crop in self.CROPS:
            imageio.imwrite(os.path.join(self.val_dir, f"{crop}.tif"), labels)
            imageio.imwrite(os.path.join(self.val_dir, f"{crop}_annotations.tif"), labels)
        imageio.imwrite(os.path.join(self.val_dir, "C-3-L_empty.tif"), labels)
        imageio.imwrite(os.path.join(self.val_dir, "C-3-L_empty_annotations.tif"), np.zeros_like(labels))
        # Model 'b' is 0.1 better than 'a' at every combination.
        self.results = {"a": self._write_results("a", 0.0), "b": self._write_results("b", 0.1)}

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp_dir)

    def _write_results(self, name, offset):
        folder = os.path.join(self.tmp_dir, name)
        os.makedirs(folder)
        for i, crop in enumerate(self.CROPS):
            records = [{"center_distance_threshold": c, "boundary_distance_threshold": b, "distance_smoothing": s,
                        "dice": dice[i] + offset} for (c, b, s), dice in self.DICE_A.items()]
            with open(os.path.join(folder, f"{crop}.json"), "w") as fh:
                json.dump(records, fh)
        return folder

    def test_compare(self):
        summary, per_crop, deltas = self.compare_gridsearch.compare(
            self.results, self.val_dir, "a", fixed={"center_distance_threshold": 0.6,
                                                    "boundary_distance_threshold": 0.5, "distance_smoothing": 0.0},
        )
        self.assertEqual(per_crop["crop"].tolist(), list(self.CROPS))
        self.assertEqual(per_crop["animal"].tolist(), ["A-1", "A-1", "B-2"])
        best = summary.set_index("model")
        self.assertEqual(best.loc["a", "center_distance_threshold"], 0.4)
        self.assertAlmostEqual(best.loc["a", "mean_dice"], 0.7)
        self.assertAlmostEqual(best.loc["b", "mean_dice"], 0.8)
        self.assertAlmostEqual(best.loc["a", "mean_dice_fixed"], 0.5)
        self.assertIn("center_distance_threshold at grid minimum", best.loc["a", "notes"])

        overall = deltas[deltas["stratum"] == "all"].iloc[0]
        self.assertEqual(overall["model"], "b")
        self.assertEqual((overall["crops"], overall["animals"]), (3, 2))
        self.assertAlmostEqual(overall["delta"], 0.1)
        self.assertAlmostEqual(overall["ci_low"], 0.1)
        self.assertAlmostEqual(overall["ci_high"], 0.1)
        self.assertAlmostEqual(overall["t_low"], 0.1)
        self.assertAlmostEqual(overall["t_high"], 0.1)
        self.assertEqual(overall["positive_animals"], 2)
        self.assertEqual((best.loc["a", "min_size"], best.loc["a", "fg_threshold"]), (0, 0.5))

    def test_compare_raises_for_different_settings(self):
        folder = os.path.join(self.tmp_dir, "c")
        os.makedirs(folder)
        for crop in self.CROPS:
            records = [{"center_distance_threshold": c, "boundary_distance_threshold": b, "distance_smoothing": s,
                        "min_size": 1000, "fg_threshold": 0.5, "dice": 0.5} for c, b, s in self.DICE_A]
            with open(os.path.join(folder, f"{crop}.json"), "w") as fh:
                json.dump(records, fh)
        with self.assertRaises(ValueError):
            self.compare_gridsearch.compare({**self.results, "c": folder}, self.val_dir, "a")

    def test_animal_delta_weights_animals_equally(self):
        import pandas as pd
        delta = pd.Series([0.0, 0.2, 1.0], index=list(self.CROPS))
        animals = pd.Series(["A-1", "A-1", "B-2"], index=list(self.CROPS))
        result = self.compare_gridsearch.animal_delta(delta, animals)
        # Per animal: 0.1 and 1.0, so the mean over the animals is 0.55, not the crop mean 0.4.
        self.assertAlmostEqual(result["delta"], 0.55)
        # t-interval over the 2 animal means: 0.55 +- t(0.975, 1) * SD / sqrt(2).
        half_width = 12.7062 * np.std([0.1, 1.0], ddof=1) / np.sqrt(2)
        self.assertAlmostEqual(result["t_low"], 0.55 - half_width, places=3)
        self.assertAlmostEqual(result["t_high"], 0.55 + half_width, places=3)
        self.assertEqual(result["positive_animals"], 2)
        # Sign patterns of (0.1, 1.0): |mean| 0.55, 0.45, 0.45, 0.55.
        self.assertAlmostEqual(result["p_signflip"], 0.5)
        one_animal = self.compare_gridsearch.animal_delta(delta[:2], animals[:2])
        self.assertTrue(np.isnan(one_animal["t_low"]))

    def test_sign_flip_p(self):
        sign_flip_p = self.compare_gridsearch.sign_flip_p
        # All positive: only the observed pattern and its full flip reach the observed |mean|.
        self.assertAlmostEqual(sign_flip_p([0.1, 0.2, 0.3]), 2 / 8)
        self.assertAlmostEqual(sign_flip_p([0.1, 0.2, -0.3]), 1.0)
        self.assertAlmostEqual(sign_flip_p([0.5]), 1.0)
        with self.assertRaises(ValueError):
            sign_flip_p(np.ones(5), max_exact=4)

    def test_errors(self):
        with self.assertRaises(ValueError):
            self.compare_gridsearch.compare(self.results, self.val_dir, "missing")
        with self.assertRaises(ValueError):
            self.compare_gridsearch.compare(
                self.results, self.val_dir, "a",
                fixed={"center_distance_threshold": 0.9, "boundary_distance_threshold": 0.5,
                       "distance_smoothing": 0.0},
            )
        with self.assertRaises(ValueError):
            self.compare_gridsearch.parse_results(["a=x", "a=y"])
        with self.assertRaises(ValueError):
            self.compare_gridsearch.parse_results(["no_folder"])

    def test_left_out_crops(self):
        self.assertEqual(self.compare_gridsearch.left_out_crops(self.val_dir, self.CROPS), ["C-3-L_empty"])


if __name__ == "__main__":
    unittest.main()
