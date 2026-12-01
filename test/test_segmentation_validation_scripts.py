import importlib.util
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VALIDATION_DIR = os.path.join(REPO_ROOT, "scripts", "validation")


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestSegmentationEvaluation(unittest.TestCase):
    """Cover the slice selection and the JSON guard of the SGN and IHC evaluation scripts.

    The S3 download and the slice scoring are mocked. Each slice scores 1 TP.
    """

    @classmethod
    def setUpClass(cls):
        cls.sgn = _load_module("sgn_run_evaluation", os.path.join(VALIDATION_DIR, "SGNs", "run_evaluation.py"))
        cls.ihc = _load_module("ihc_run_evaluation", os.path.join(VALIDATION_DIR, "IHCs", "run_evaluation.py"))

    def _annotations(self, tmp_dir, folder, names):
        os.makedirs(os.path.join(tmp_dir, folder))
        for name in names:
            pd.DataFrame({"axis-0": [0.0]}).to_csv(os.path.join(tmp_dir, folder, name), index=False)

    def _run(self, module, argv):
        fetched = []

        def fetch(annotation_path, **kwargs):
            fetched.append(os.path.basename(annotation_path))
            return np.zeros((1, 1), dtype="uint32"), pd.DataFrame()

        scores = {"tp": 1, "fp": 0, "fn": 0}
        with mock.patch.object(module, "fetch_data_for_evaluation", side_effect=fetch), \
                mock.patch.object(module, "compute_scores_for_annotated_slice", return_value=scores), \
                mock.patch.object(sys, "argv", argv), mock.patch("builtins.print"):
            module.main()
        return fetched

    def test_sgn_cochlea_subset(self):
        names = ["MAMD58L_PV_z100_points.csv", "MLR226L_PV_z200_points.csv", "MLR227R_PV_z300_points.csv"]
        with tempfile.TemporaryDirectory() as tmp_dir:
            self._annotations(tmp_dir, "consensus", names)
            out_dir = os.path.join(tmp_dir, "accuracy")
            argv = ["run_evaluation.py", "-i", tmp_dir, "--folders", "consensus", "-o", out_dir,
                    "--segmentation_name", "SGN_v3", "--cochleae", "M_LR_000226_L", "M_LR_000227_R"]
            fetched = self._run(self.sgn, argv)
            self.assertEqual(fetched, names[1:])
            with open(os.path.join(out_dir, "SGN_3D.json")) as f:
                entry = json.load(f)["v3"]
            self.assertEqual(entry["crops"], ["MLR226L_PV_z200_points", "MLR227R_PV_z300_points"])
            self.assertEqual(entry["tp"], [1, 1])

            # A cochlea without an annotated slice is an error before any download.
            argv = ["run_evaluation.py", "-i", tmp_dir, "--folders", "consensus",
                    "--segmentation_name", "SGN_v3", "--cochleae", "M_LR_000169_R"]
            with self.assertRaises(ValueError):
                self._run(self.sgn, argv)

    def test_existing_entry_needs_overwrite(self):
        cases = [
            (self.sgn, "SGN_v3", "SGN_3D.json", "MLR226L_PV_z200_points.csv"),
            (self.ihc, "IHC_v11b", "IHC_3D.json", "MLR226L_Vglut3_z200_points.csv"),
        ]
        for module, segmentation_name, json_name, name in cases:
            with self.subTest(json_name), tempfile.TemporaryDirectory() as tmp_dir:
                self._annotations(tmp_dir, "consensus_annotation", [name])
                out_dir = os.path.join(tmp_dir, "accuracy")
                argv = ["run_evaluation.py", "-i", tmp_dir, "--folders", "consensus_annotation", "-o", out_dir,
                        "--segmentation_name", segmentation_name]
                self.assertEqual(self._run(module, argv), [name])
                with self.assertRaises(ValueError):
                    self._run(module, argv)
                self.assertEqual(self._run(module, argv + ["--overwrite"]), [name])

    def test_ihc_v11b_components(self):
        # The IHC_v11b rows of the test cochleae are component 1, see reproducibility/processing.
        self.assertEqual(self.ihc.COMPONENT_DICT["IHC_v11b"], {
            "M_LR_000226_L": [1], "M_LR_000226_R": [1], "M_LR_000227_L": [1], "M_LR_000227_R": [1],
        })


if __name__ == "__main__":
    unittest.main()
