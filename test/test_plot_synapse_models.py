import importlib.util
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURE_DIR = os.path.join(REPO_ROOT, "scripts", "figures")


@unittest.skipIf(
    any(importlib.util.find_spec(name) is None for name in ("matplotlib", "sklearn")),
    "the figure scripts need matplotlib and scikit-learn",
)
class TestPlotSynapseModels(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, FIGURE_DIR)
        try:
            import plot_synapse_models
        finally:
            sys.path.remove(FIGURE_DIR)
        cls.module = plot_synapse_models

    def _names(self):
        module = self.module
        return [name for cohort in module.COHORTS for name in module.cohort_cochleae(cohort)]

    def _tables_by_model(self):
        """Synthetic tables of each model of MODELS for every cochlea.

        Cochlea i has 20 IHCs along the cochlea. With the reference model, the IHCs 5 to 9 have no synapse
        and the others have 2. With every other model, IHC 0 has no synapse and the others have 3. Each
        counted synapse has its own spot_id, the SNR 2 for an even and 6 for an odd spot_id, and a position
        on the x axis, 10 um apart.
        """
        module = self.module
        tables_by_model = {}
        for model in module.MODELS:
            tables = {"IHC": {}, "synapse": {}}
            for name in self._names():
                counts = np.full(20, 2) if model == module.REFERENCE else np.full(20, 3)
                if model == module.REFERENCE:
                    counts[5:10] = 0
                else:
                    counts[0] = 0
                tables["IHC"][name] = pd.DataFrame({
                    "label_id": np.arange(20), "length_fraction": np.linspace(0, 0.95, 20)[::-1],
                    "syn_per_IHC": counts[::-1],
                })
                spot_ids = np.arange(counts.sum())
                tables["synapse"][name] = pd.DataFrame({
                    "spot_id": spot_ids, "x": 10.0 * spot_ids, "y": 0.0, "z": 0.0,
                    "snr": np.where(spot_ids % 2 == 0, 2.0, 6.0),
                })
            tables_by_model[model] = tables
        return tables_by_model

    def test_zero_runs(self):
        zero_runs = self.module.zero_runs
        ihcs = pd.DataFrame({
            "length_fraction": [0.9, 0.1, 0.5, 0.3, 0.4, 0.7], "syn_per_IHC": [0, 0, 0, 3, 0, 0],
        })
        # Along the cochlea: 0.1 (0), 0.3 (3), 0.4 (0), 0.5 (0), 0.7 (0), 0.9 (0).
        self.assertEqual(zero_runs(ihcs), {"longest_zero_run": 4, "run_start": 0.4, "run_end": 0.9})
        run = zero_runs(ihcs.assign(syn_per_IHC=1))
        self.assertEqual(run["longest_zero_run"], 0)
        self.assertTrue(np.isnan(run["run_start"]) and np.isnan(run["run_end"]))

    def test_coverage_table(self):
        module = self.module
        coverage = module.coverage_table(self._tables_by_model())
        self.assertEqual(len(coverage), len(self._names()) * len(module.MODELS))
        reference = coverage[coverage["model"] == module.model_label(module.REFERENCE)]
        self.assertTrue((reference["n_synapses"] == 30).all())
        self.assertTrue((reference["zero_share"] == 0.25).all())
        self.assertTrue((reference["longest_zero_run"] == 5).all())
        new = coverage[coverage["model"] == module.model_label(module.NEW)]
        np.testing.assert_allclose(new["synapses_per_ihc"], 57 / 20)
        # The IHC without synapses is at the length fraction 0.
        np.testing.assert_allclose(new["run_start"], 0.0)

    def test_classify_new_synapses(self):
        module = self.module
        reference = pd.DataFrame({"spot_id": [1, 2, 3], "x": [0.0, 10.0, 20.0], "y": 0.0, "z": 0.0})
        new = pd.DataFrame({
            "spot_id": [7, 8, 9, 10], "x": [0.5, 20.3, 30.0, 10.0], "y": 0.0, "z": [0.0, 0.0, 0.0, 1.5],
        })
        # Spot 10 is 1.5 um from spot 2, beyond the match distance of 1 um.
        synapses, kept_share = module.classify_new_synapses(reference, new, reference.iloc[:2], new.iloc[[0, 2, 3]])
        self.assertEqual(synapses["spot_id"].tolist(), [7, 9, 10])
        self.assertEqual(synapses["shared"].tolist(), [True, False, False])
        self.assertEqual(kept_share, 0.5)
        _, kept_share = module.classify_new_synapses(reference, new, reference, new, max_dist=2.0)
        self.assertEqual(kept_share, 1.0)

    def test_overlap_and_comparison_table(self):
        module = self.module
        tables_by_model = self._tables_by_model()
        detections = {model: tables_by_model[model]["synapse"] for model in (module.REFERENCE, module.NEW)}
        overlap, classified = module.overlap_table(tables_by_model, detections)
        self.assertEqual(overlap["cochlea"].tolist(), self._names())
        # The first 30 spots of the new model sit on the 30 spots of the reference model.
        self.assertTrue((overlap["kept_share"] == 1.0).all())
        np.testing.assert_allclose(overlap["added_share"], 27 / 57)
        self.assertTrue((overlap["low_snr_share_shared"] == 0.5).all())
        # 14 of the 27 added spots have an even spot_id.
        self.assertTrue((overlap["snr_median_added"] == 2.0).all())
        name = self._names()[0]
        self.assertEqual(classified[name]["shared"].sum(), 30)

        comparison = module.comparison_table(module.coverage_table(tables_by_model), overlap)
        self.assertEqual(comparison["cochlea"].tolist(), self._names())
        for model in module.MODELS:
            self.assertIn(f"synapses_per_ihc_{module.model_label(model)}", comparison.columns)
        self.assertTrue((comparison[f"zero_share_{module.model_label(module.REFERENCE)}"] == 0.25).all())

    def test_plots(self):
        import matplotlib.pyplot as plt

        module = self.module
        tables_by_model = self._tables_by_model()
        detections = {model: tables_by_model[model]["synapse"] for model in (module.REFERENCE, module.NEW)}
        overlap, classified = module.overlap_table(tables_by_model, detections)
        with tempfile.TemporaryDirectory() as tmp:
            for name, draw in (
                ("coverage", lambda path: module.plot_synapse_coverage(tables_by_model, path)),
                ("overlap", lambda path: module.plot_synapse_overlap(overlap, path)),
                ("snr", lambda path: module.plot_synapse_new_spot_snr(overlap, classified, path)),
            ):
                path = os.path.join(tmp, name)
                draw(path)
                self.assertTrue(os.path.isfile(f"{path}.pdf"), name)
                self.assertTrue(os.path.isfile(f"{path}.png"), name)
        self.assertEqual(plt.get_fignums(), [])

        # The labels name the reference and the new model in the key.
        figures = []
        labels = {module.REFERENCE: "reference", module.NEW: "new"}
        with mock.patch.object(module, "save_panel", side_effect=lambda fig, *args: figures.append(fig)):
            module.plot_synapse_coverage(tables_by_model, "unused", labels=labels)
        fig, = figures
        key = fig.axes[-1].get_legend()
        self.assertEqual([text.get_text() for text in key.get_texts()],
                         ["reference", *(f"new {module.COHORT_DICT[cohort]['label']}" for cohort in module.COHORTS)])
        plt.close(fig)


if __name__ == "__main__":
    unittest.main()
