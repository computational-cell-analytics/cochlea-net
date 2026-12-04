import csv
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VALIDATION_DIR = os.path.join(REPO_ROOT, "scripts", "validation", "synapses")


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestSynapseModelRegistry(unittest.TestCase):
    """Guard the two synapse model registries against drifting apart.

    prediction.py maps a version to a checkpoint, run_evaluation.py lists the versions it will
    score. A version present in only one of them means `-v <version>` predicts but cannot be
    evaluated, or the other way round, and the failure only appears on the cluster.
    """

    @classmethod
    def setUpClass(cls):
        cls.prediction = _load_module("synapse_prediction", os.path.join(VALIDATION_DIR, "prediction.py"))
        cls.evaluation = _load_module("synapse_run_evaluation", os.path.join(VALIDATION_DIR, "run_evaluation.py"))

    def test_registries_agree(self):
        self.assertEqual(
            set(self.prediction.PREDICTION_DICT), set(self.evaluation._PRODUCTION_VERSIONS)
        )

    def test_entries_are_complete(self):
        expected = {"image_root", "pred_root", "synapse_model", "ihc_model"}
        for version, entry in self.prediction.PREDICTION_DICT.items():
            self.assertEqual(set(entry), expected, msg=version)

    def test_prediction_output_matches_the_version(self):
        # _entry() takes the version twice over, as the dict key and as the argument that names
        # the output folder. A mismatch would write predictions where another version reads them.
        for version, entry in self.prediction.PREDICTION_DICT.items():
            self.assertEqual(os.path.basename(entry["pred_root"]), version)

    def test_checkpoints_are_distinct(self):
        # An '-ihc11' entry rescores its base version against IHC v11, so it shares that model.
        entries = self.prediction.PREDICTION_DICT
        models = [entry["synapse_model"] for version, entry in entries.items() if not version.endswith("-ihc11")]
        self.assertEqual(len(set(models)), len(models))
        for version, entry in entries.items():
            if version.endswith("-ihc11"):
                self.assertEqual(entry["synapse_model"], entries[version[:-len("-ihc11")]]["synapse_model"])

    def test_one_ihc_model_for_every_version(self):
        # Scores are only comparable across versions when they were filtered against the same IHC
        # segmentation, so the IHC model is deliberately not per entry.
        ihc_models = {entry["ihc_model"] for entry in self.prediction.PREDICTION_DICT.values()}
        self.assertEqual(len(ihc_models), 1)


class TestPredictionRoots(unittest.TestCase):
    """The version must supply defaults without swallowing a command line override.

    Passing --output_root together with --version used to be ignored, so a run meant for a
    private directory went to the shared production tree instead.
    """

    @classmethod
    def setUpClass(cls):
        cls.prediction = _load_module("synapse_prediction", os.path.join(VALIDATION_DIR, "prediction.py"))

    def _run(self, argv):
        recorded = {}
        with mock.patch.object(self.prediction, "process_everything", lambda **kw: recorded.update(kw)), \
             mock.patch.object(sys, "argv", ["prediction.py"] + argv):
            self.prediction.main()
        return recorded

    def test_version_defaults(self):
        entry = self.prediction.PREDICTION_DICT["v7"]
        recorded = self._run(["-v", "v7"])
        self.assertEqual(recorded["output_root"], entry["pred_root"])
        self.assertEqual(recorded["input_root"], entry["image_root"])
        self.assertEqual(recorded["synapse_model_path"], entry["synapse_model"])
        self.assertEqual(recorded["ihc_model_path"], entry["ihc_model"])

    def test_output_root_overrides_the_version(self):
        recorded = self._run(["-v", "v7", "-o", "/tmp/somewhere"])
        self.assertEqual(recorded["output_root"], os.path.join("/tmp/somewhere", "v7"))

    def test_every_entry_field_is_overridable(self):
        recorded = self._run([
            "-v", "v7", "-i", "/tmp/img",
            "--model_synapse", "/tmp/syn.pt", "--model_ihc", "/tmp/ihc",
        ])
        self.assertEqual(recorded["input_root"], "/tmp/img")
        self.assertEqual(recorded["synapse_model_path"], "/tmp/syn.pt")
        self.assertEqual(recorded["ihc_model_path"], "/tmp/ihc")

    def test_detection_settings_reach_the_prediction(self):
        recorded = self._run(["-v", "v7"])
        self.assertEqual((recorded["threshold"], recorded["min_distance"]), (0.5, 1))
        recorded = self._run(["-v", "v7", "--threshold", "0.4", "--min_distance", "2"])
        self.assertEqual((recorded["threshold"], recorded["min_distance"]), (0.4, 2))

    def test_without_a_version_the_output_root_is_exact(self):
        recorded = self._run(["-i", "/tmp/img", "-o", "/tmp/out", "--model_synapse", "/tmp/syn.pt"])
        self.assertEqual(recorded["output_root"], "/tmp/out")


class TestEvaluationRoots(unittest.TestCase):
    """-p must take the same directory that prediction.py was given as -o."""

    voxel_size = 0.38
    points = [(10.0, 20.0, 30.0), (40.0, 50.0, 60.0)]

    @classmethod
    def setUpClass(cls):
        cls.evaluation = _load_module("synapse_run_evaluation", os.path.join(VALIDATION_DIR, "run_evaluation.py"))

    def _create_data(self, tmp_dir, version):
        images = os.path.join(tmp_dir, "images")
        refs = os.path.join(tmp_dir, "refs")
        crop_dir = os.path.join(tmp_dir, "preds", version, "crop")
        for folder in (os.path.join(images, "crop.zarr"), refs, crop_dir):
            os.makedirs(folder)

        with open(os.path.join(refs, "crop.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["axis-0", "axis-1", "axis-2"])
            writer.writerows(self.points)

        # The detections are in physical coordinates, the annotations in voxels, so a perfect
        # prediction is the annotation scaled by the voxel size.
        with open(os.path.join(crop_dir, "synapse_detection.tsv"), "w", newline="") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(["z", "y", "x"])
            writer.writerows([[c * self.voxel_size for c in point] for point in self.points])

        return images, refs, os.path.join(tmp_dir, "preds")

    def test_pred_root_overrides_the_version(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            images, refs, preds = self._create_data(tmp_dir, "v7")
            out_dir = os.path.join(tmp_dir, "accuracy")

            argv = ["run_evaluation.py", "-v", "v7", "-c", images, "-r", refs, "-p", preds, "-o", out_dir]
            with mock.patch.object(sys, "argv", argv):
                self.evaluation.main()

            with open(os.path.join(out_dir, "synapses.json")) as f:
                results = json.load(f)

            # Read from <preds>/v7, and stored under the version rather than the directory name.
            self.assertEqual(list(results), ["v7"])
            self.assertEqual(results["v7"]["tp"], [len(self.points)])
            self.assertEqual(results["v7"]["fp"], [0])
            self.assertEqual(results["v7"]["fn"], [0])

    def test_reference_is_paired_by_crop_name(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            images, refs, preds = self._create_data(tmp_dir, "v7")
            # A reference crop without an image sorts first, as a held-out crop does.
            with open(os.path.join(refs, "another.csv"), "w", newline="") as f:
                csv.writer(f).writerows([["axis-0", "axis-1", "axis-2"], [500.0, 500.0, 500.0]])
            out_dir = os.path.join(tmp_dir, "accuracy")

            argv = ["run_evaluation.py", "-v", "v7", "-c", images, "-r", refs, "-p", preds, "-o", out_dir]
            with mock.patch.object(sys, "argv", argv):
                self.evaluation.main()

            with open(os.path.join(out_dir, "synapses.json")) as f:
                result = json.load(f)["v7"]
            self.assertEqual(result["crops"], ["crop.csv"])
            self.assertEqual(result["tp"], [len(self.points)])

    def test_existing_entry_needs_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            images, refs, preds = self._create_data(tmp_dir, "v7")
            out_dir = os.path.join(tmp_dir, "accuracy")
            argv = ["run_evaluation.py", "-v", "v7", "-c", images, "-r", refs, "-p", preds, "-o", out_dir]

            with mock.patch.object(sys, "argv", argv):
                self.evaluation.main()
                with self.assertRaises(ValueError):
                    self.evaluation.main()
            with mock.patch.object(sys, "argv", argv + ["--overwrite"]):
                self.evaluation.main()


class TestTrainingRecipe(unittest.TestCase):
    """The flags of train() decide which recipe a run reproduces."""

    @classmethod
    def setUpClass(cls):
        cls.training = _load_module(
            "synapse_training",
            os.path.join(REPO_ROOT, "scripts", "synapse_marker_detection", "train_synapse_detection.py"),
        )

    def _train(self, folder_split=None, **kwargs):
        recorded = {}
        with tempfile.TemporaryDirectory() as tmp_dir:
            for folder, ext in (("images", ".zarr"), ("labels", ".csv")):
                os.makedirs(os.path.join(tmp_dir, "v0", folder))
                for name in ("a", "b", "c"):
                    open(os.path.join(tmp_dir, "v0", folder, name + ext), "w").close()
            if folder_split is not None:
                with open(os.path.join(tmp_dir, "v0", "train_val_split.json"), "w") as f:
                    json.dump(folder_split, f)
            with mock.patch.object(self.training, "supervised_training", lambda **kw: recorded.update(kw)), \
                 mock.patch("flamingo_tools.synapse_detection.detection_dataset._spotiflow_available", True):
                self.training.train(tmp_dir, version="v0", val_sample_size=1, **kwargs)
        return recorded

    def test_default_is_the_v11_recipe(self):
        recorded = self._train()
        self.assertEqual(recorded["sampler"].min_points, 1)
        self.assertIsNone(recorded["metric"])
        self.assertEqual(recorded["val_patch_seed"], 42)
        self.assertTrue(recorded["label_transform"].fixed_target)
        self.assertEqual(recorded["lr_schedule"], "cosine")
        self.assertEqual(recorded["n_iterations"], 30000)

    def test_legacy_recipe(self):
        recorded = self._train(legacy_recipe=True)
        self.assertIsNone(recorded["sampler"])
        self.assertIsInstance(recorded["metric"], torch.nn.MSELoss)
        self.assertIsNone(recorded["val_patch_seed"])
        self.assertFalse(recorded["label_transform"].fixed_target)
        self.assertEqual(recorded["lr_schedule"], "plateau")
        self.assertEqual(recorded["n_iterations"], int(1e5))
        # v5 and v3-flow-1 used the sampler.
        self.assertIsNotNone(self._train(legacy_recipe=True, use_flow=True)["sampler"])

    def test_split_of_the_data_folder(self):
        split = {"train": ["a", "b"], "val": ["c"]}
        recorded = self._train(folder_split=split)
        self.assertEqual([os.path.basename(p) for p in recorded["val_paths"]], ["c.zarr"])
        # The legacy runs keep their random split, which takes "a" for random state 42.
        recorded = self._train(folder_split=split, legacy_recipe=True)
        self.assertEqual([os.path.basename(p) for p in recorded["val_paths"]], ["a.zarr"])

    def test_split_file(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            split_path = os.path.join(tmp_dir, "split.json")
            with open(split_path, "w") as f:
                json.dump({"train": ["a", "c"], "val": ["b"]}, f)
            recorded = self._train(split_path=split_path)
        self.assertEqual([os.path.basename(p) for p in recorded["train_paths"]], ["a.zarr", "c.zarr"])
        self.assertEqual([os.path.basename(p) for p in recorded["val_label_paths"]], ["b.csv"])


class TestScoresByDomain(unittest.TestCase):
    def test_counts_are_summed_per_domain(self):
        module = _load_module("synapse_scores_by_domain", os.path.join(VALIDATION_DIR, "scores_by_domain.py"))
        with tempfile.TemporaryDirectory() as tmp_dir:
            crops_path = os.path.join(tmp_dir, "crops.tsv")
            with open(crops_path, "w") as f:
                f.write("Name\tSource\nc1\tconsensus_2026-04\nc2\tmwfls_2026-11-30\nc3\tmwfls_2026-11-30\n")
            scores_path = os.path.join(tmp_dir, "synapses.json")
            with open(scores_path, "w") as f:
                json.dump({"run": {"crops": ["c1.csv", "c2.csv", "c3.csv"],
                                   "tp": [8, 3, 5], "fp": [2, 1, 1], "fn": [0, 4, 2]}}, f)
            table = module.scores_by_domain(scores_path, crops_path).set_index("domain")

        self.assertEqual(list(table.index), ["all", "mwfls_test", "test_v11"])
        self.assertEqual(table.loc["all", ["tp", "fp", "fn"]].tolist(), [16, 4, 6])
        self.assertEqual(table.loc["mwfls_test", ["tp", "fp", "fn"]].tolist(), [8, 2, 6])
        self.assertAlmostEqual(table.loc["test_v11", "precision"], 0.8)
        self.assertAlmostEqual(table.loc["test_v11", "recall"], 1.0)


if __name__ == "__main__":
    unittest.main()
