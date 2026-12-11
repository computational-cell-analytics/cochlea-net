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
FIGURE_DIR = os.path.join(REPO_ROOT, "scripts", "figures")


@unittest.skipIf(
    any(importlib.util.find_spec(name) is None for name in ("matplotlib", "sklearn")),
    "the figure scripts need matplotlib and scikit-learn",
)
class TestPlotIhcPostprocessing(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, FIGURE_DIR)
        try:
            import plot_ihc_postprocessing
        finally:
            sys.path.remove(FIGURE_DIR)
        cls.module = plot_ihc_postprocessing

    def _names(self):
        module = self.module
        return [name for cohort in module.COHORTS for name in module.cohort_cochleae(cohort)]

    def _row(self, n_pixels, step=10.0):
        """A straight synthetic IHC row along x: one instance per value of n_pixels, `step` um apart."""
        n = len(n_pixels)
        return pd.DataFrame({
            "label_id": np.arange(1, n + 1), "anchor_x": step * np.arange(n), "anchor_y": 0.0, "anchor_z": 0.0,
            "n_pixels": n_pixels, "component_labels": 1, "length_fraction": np.linspace(0, 1, n),
        })

    def _tables_by_model(self):
        """Synthetic tables of each model of MODELS for every cochlea.

        Each row has 40 IHCs along x. In BASE, IHC 10 is a merge (3 times the size), IHC 20 a fragment (0.3 times
        the size), IHC 30 has 12 synapses, the IHCs 0 to 3 have none and the others have 3. In POST, every IHC has
        the normal size and 3 synapses. The CochleaNet model has the BASE row with 2 synapses per IHC.
        """
        module = self.module
        base_pixels = np.full(40, 1000)
        base_pixels[10], base_pixels[20] = 3000, 300
        base_synapses = np.full(40, 3)
        base_synapses[30], base_synapses[:4] = 12, 0
        rows = {
            "cochleanet": (base_pixels, np.full(40, 2)),
            module.BASE: (base_pixels, base_synapses),
            module.POST: (np.full(40, 1000), np.full(40, 3)),
        }
        tables_by_model = {}
        for model, (n_pixels, synapses) in rows.items():
            ihcs = self._row(n_pixels).assign(syn_per_IHC=synapses)
            tables_by_model[model] = {
                "IHC": {name: ihcs for name in self._names()},
                "synapse": {name: pd.DataFrame({"spot_id": np.arange(synapses.sum())}) for name in self._names()},
            }
        return tables_by_model

    def _records(self):
        return {
            name: {"base": "IHC_v11b", "row_base": 40, "gap_cells_base": 2, "count_base": 42, "row": 40,
                   "gap_cells": 5, "count": 45}
            for name in self._names()
        }

    def _corrections(self):
        changes = {
            name: pd.DataFrame({"action": ["keep"] * 6 + ["merge", "merge", "split", "remove"]})
            for name in self._names()
        }
        windows = {
            name: pd.DataFrame({"doubtful": [False, True, False], "owned": [4, 3, 3]}) for name in self._names()
        }
        return changes, windows

    def test_read_count_record(self):
        module = self.module
        name = "M_AMD_000126_R"
        result = {"row_base": 699, "gap_cells_base": 30, "count_base": 729, "row": 672, "gap_cells": 66,
                  "count": 738, "windows": 56}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, f"{name}_IHC_v11b_pp1.json")
            with open(path, "w") as f:
                json.dump({"base_segmentation": "IHC_v11b", "result": result}, f)
            record = module.read_count_record(name, record_dir=tmp)
            self.assertEqual(record, {"base": "IHC_v11b", "row_base": 699, "gap_cells_base": 30, "count_base": 729,
                                      "row": 672, "gap_cells": 66, "count": 738})
            # A row count that load_tables would not find.
            with open(path, "w") as f:
                json.dump({"base_segmentation": "IHC_v11b", "result": {**result, "row": 671}}, f)
            with self.assertRaisesRegex(ValueError, "VALUE_DICT documents 672"):
                module.read_count_record(name, record_dir=tmp)

    def test_repository_records(self):
        # Each cochlea of the comparison has a record whose row counts match VALUE_DICT.
        module = self.module
        for name in self._names():
            record = module.read_count_record(name)
            self.assertEqual(record["count"], record["row"] + record["gap_cells"], name)
            self.assertEqual(record["count_base"], record["row_base"] + record["gap_cells_base"], name)

    def test_local_ratio(self):
        local_ratio = self.module.local_ratio
        ihcs = pd.DataFrame({"length_fraction": np.linspace(0, 1, 30), "syn_per_IHC": np.full(30, 2)})
        ihcs.loc[15, "syn_per_IHC"] = 10
        # A shuffled table with another index keeps the value of each IHC.
        shuffled = ihcs.sample(frac=1, random_state=0).set_axis(np.arange(100, 130))
        ratio = local_ratio(shuffled)
        self.assertTrue(ratio.index.equals(shuffled.index))
        self.assertEqual(ratio[shuffled["syn_per_IHC"] == 10].tolist(), [5.0])
        self.assertTrue((ratio[shuffled["syn_per_IHC"] == 2] == 1.0).all())
        # A median of 0 gives NaN.
        self.assertTrue(local_ratio(ihcs.assign(syn_per_IHC=0)).isna().all())

    def test_spread_table(self):
        module = self.module
        spread = module.spread_table(self._tables_by_model())
        self.assertEqual(len(spread), 2 * len(self._names()))
        base = spread[spread["model"] == module.BASE].iloc[0]
        post = spread[spread["model"] == module.POST].iloc[0]
        self.assertAlmostEqual(base["zero_share"], 4 / 40)
        self.assertAlmostEqual(base["local_tail_share"], 1 / 40)
        self.assertAlmostEqual(base["synapses_per_ihc"], (36 * 3 + 12 - 3) / 40)
        self.assertEqual((post["zero_share"], post["local_tail_share"], post["synapses_sd"]), (0.0, 0.0, 0.0))

    def test_size_class_table(self):
        module = self.module
        with mock.patch.object(module, "cochlea_components", return_value=[1]):
            classes = module.size_class_table(self._tables_by_model())
        self.assertEqual(len(classes), 2 * len(self._names()))
        base = classes[classes["model"] == module.BASE].iloc[0]
        post = classes[classes["model"] == module.POST].iloc[0]
        self.assertEqual(base["n_row"], 40)
        self.assertAlmostEqual(base["merged_share"], 1 / 40)
        self.assertAlmostEqual(base["fragment_share"], 1 / 40)
        self.assertEqual((post["merged_share"], post["fragment_share"], post["normal_share"]), (0.0, 0.0, 1.0))

    def test_correction_table(self):
        module = self.module
        changes, windows = self._corrections()
        table = module.correction_table(changes, windows)
        row = table.iloc[0]
        self.assertEqual(row["n_base_row"], 10)
        self.assertEqual([row[f"{action}_share"] for action in module.ACTIONS], [0.6, 0.2, 0.1, 0.0, 0.1])
        self.assertEqual((row["n_windows"], row["doubtful_windows"]), (3, 1))
        self.assertAlmostEqual(row["doubtful_share"], 0.3)
        name = self._names()[0]
        changes[name] = pd.DataFrame({"action": ["keep", "flip"]})
        with self.assertRaisesRegex(ValueError, "flip"):
            module.correction_table(changes, windows)

    def test_comparison_table(self):
        module = self.module
        tables_by_model = self._tables_by_model()
        spread = module.spread_table(tables_by_model)
        with mock.patch.object(module, "cochlea_components", return_value=[1]):
            classes = module.size_class_table(tables_by_model)
        corrections = module.correction_table(*self._corrections())
        table = module.comparison_table(tables_by_model, self._records(), spread, classes, corrections)
        self.assertEqual(table["cochlea"].tolist(), self._names())
        for column in ("n_ihcs_IHC_v11", "n_ihcs_IHC_v11b", "n_ihcs_IHC_v11b_pp1",
                       "synapses_per_ihc_synapse_v3_ihc_v11", "synapses_per_ihc_synapse_v12_ihc_v11b",
                       "synapses_per_ihc_synapse_v12_ihc_v11b_pp1",
                       "zero_share_IHC_v11b", "zero_share_IHC_v11b_pp1", "merged_share_IHC_v11b", "count_base",
                       "count_pp", "keep_share", "doubtful_share"):
            self.assertIn(column, table.columns)
        row = table.iloc[0]
        self.assertEqual((row["synapses_per_ihc_synapse_v3_ihc_v11"], row["synapses_per_ihc_synapse_v12_ihc_v11b_pp1"]),
                         (2.0, 3.0))
        self.assertEqual((row["count_base"], row["count_pp"]), (42, 45))

    def test_plots(self):
        import matplotlib.pyplot as plt

        module = self.module
        tables_by_model = self._tables_by_model()
        figures = []
        with mock.patch.object(module, "save_panel", side_effect=lambda fig, *args: figures.append(fig)):
            module.plot_counts_by_version(tables_by_model, self._records(), "unused")
        fig, = figures
        ax_ihc = fig.axes[0]
        # One open symbol per cochlea at the base and at the post-processed row.
        open_symbols = [collection for collection in ax_ihc.collections if collection.get_gid() == "row_and_gaps"]
        self.assertEqual(len(open_symbols), 2 * len(self._names()))
        self.assertEqual([label.get_text() for label in ax_ihc.get_xticklabels()], ["v11", "v11b", "+pp1"] * 2)
        legend, = fig.legends
        self.assertEqual(legend.get_texts()[-1].get_text(), "Row + gap cells")
        plt.close(fig)

        spread = module.spread_table(tables_by_model)
        with mock.patch.object(module, "cochlea_components", return_value=[1]):
            classes = module.size_class_table(tables_by_model)
        corrections = module.correction_table(*self._corrections())
        with tempfile.TemporaryDirectory() as tmp:
            module.plot_size_classes(classes, os.path.join(tmp, "classes"))
            module.plot_synapse_spread(spread, os.path.join(tmp, "spread"))
            module.plot_corrections(corrections, os.path.join(tmp, "corrections"))
            for name in ("classes", "spread", "corrections"):
                for extension in ("pdf", "png"):
                    self.assertTrue(os.path.isfile(os.path.join(tmp, f"{name}.{extension}")), name)


if __name__ == "__main__":
    unittest.main()
