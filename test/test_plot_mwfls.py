import contextlib
import importlib.util
import io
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
class TestPlotMwfls(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, FIGURE_DIR)
        try:
            import data
            import plot_mwfls
        finally:
            sys.path.remove(FIGURE_DIR)
        cls.data = data
        cls.plot_mwfls = plot_mwfls

    def _tables(self, cohorts):
        """Synthetic tables for the cochleae of the cohorts. Cochlea i has 100 + i SGNs and 10 + i IHCs.

        The SGN intensity of the first SGN is NaN. Each IHC has i synapses.
        """
        tables = {"SGN": {}, "IHC": {}, "synapse": {}}
        names = [name for cohort in cohorts for name in self.plot_mwfls.cohort_cochleae(cohort)]
        for i, name in enumerate(names):
            sgn_intensity = np.arange(100.0 + i)
            sgn_intensity[0] = np.nan
            tables["SGN"][name] = pd.DataFrame({"label_id": np.arange(100 + i), "intensity": sgn_intensity})
            tables["IHC"][name] = pd.DataFrame({
                "label_id": np.arange(10 + i), "intensity": np.full(10 + i, 50.0 + i),
                "syn_per_IHC": np.full(10 + i, i),
            })
            n_synapses = (10 + i) * i
            tables["synapse"][name] = pd.DataFrame({
                "intensity": np.full(n_synapses, 2.0 * i), "snr": np.full(n_synapses, 3.0),
            })
        return names, tables

    def test_cohort_values(self):
        plot_mwfls = self.plot_mwfls
        cochleae = plot_mwfls.cohort_cochleae("mwfls")
        outlier, = plot_mwfls.OUTLIER_DICT["synapse"]
        tables = {
            "SGN": {name: pd.DataFrame({"label_id": np.arange(100 + i)}) for i, name in enumerate(cochleae)},
            "IHC": {name: pd.DataFrame({"syn_per_IHC": [i, i + 2]}) for i, name in enumerate(cochleae)},
        }
        counts = [100 + i for i in range(len(cochleae))]
        self.assertEqual(plot_mwfls.cohort_values(tables, "SGN", "mwfls"), (counts, []))
        self.assertEqual(plot_mwfls.cohort_values(tables, "IHC", "mwfls"), ([2] * len(cochleae), []))

        means = [i + 1.0 for i in range(len(cochleae))]
        self.assertEqual(plot_mwfls.cohort_values(tables, "synapse", "mwfls"), (means, []))
        values, outliers = plot_mwfls.cohort_values(tables, "synapse", "mwfls", remove_outliers=True)
        outlier_mean = means[cochleae.index(outlier)]
        self.assertEqual(outliers, [outlier_mean])
        self.assertEqual(values, [mean for mean in means if mean != outlier_mean])

    def test_counted_synapses(self):
        synapses = pd.DataFrame({
            "spot_id": [1, 2, 3, 4, 5], "matched_ihc": [1, 1, 2, 3, 2], "distance_to_ihc": [0.5, 3.0, 3.5, 1.0, 2.0],
        })
        counted = self.data.counted_synapses(synapses, ihc_ids=[1, 2])
        # Spot 3 is too far from its IHC, and spot 4 belongs to an IHC that is not in the table.
        self.assertEqual(counted["spot_id"].tolist(), [1, 2, 5])
        ihcs = self.data.add_synapses_per_ihc(pd.DataFrame({"label_id": [1, 2, 7]}), counted)
        self.assertEqual(ihcs["syn_per_IHC"].tolist(), [2, 1, 0])

    def test_get_synapse_table(self):
        synapses = pd.DataFrame({"spot_id": [1, 2, 3], "matched_ihc": [1, 1, 1], "distance_to_ihc": [1.0, 1.0, 1.0]})
        measures = pd.DataFrame({"spot_id": [1, 2]})
        for measure in self.data.SPOT_MEASURES:
            measures[f"CTBP2_{measure}"] = [10.0, 20.0]
        # Spot 2 has a signal, but no SNR. Spot 3 has no row in the spot-intensity table.
        measures.loc[1, "CTBP2_snr"] = np.nan
        tables = {"default.tsv": synapses, "CTBP2_synapse-v3-ihc-v11_spot-intensity.tsv": measures}

        def read_source_table(s3, cochlea, source_name, table_name="default.tsv"):
            return tables[table_name]

        with mock.patch.object(self.data, "read_source_table", side_effect=read_source_table), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            result = self.data.get_synapse_table(None, "M_test", "synapse_v3_ihc_v11", ihc_ids=[1], stain="CTBP2")
        self.assertEqual(result["spot_id"].tolist(), [1, 2, 3])
        self.assertEqual(result["signal"].iloc[:2].tolist(), [10.0, 20.0])
        self.assertTrue(np.isnan(result["signal"].iloc[2]))
        self.assertTrue(np.isnan(result["snr"].iloc[1]))
        # Only spot 3 has no signal.
        self.assertIn("1 / 3", output.getvalue())

    def test_synapse_checks(self):
        plot_mwfls = self.plot_mwfls
        # Each spot measure of get_synapse_table has one check, with its own axis title.
        self.assertEqual(set(plot_mwfls.SYNAPSE_CHECKS), set(self.data.SPOT_MEASURES))
        self.assertIn(plot_mwfls.SYNAPSE_INTENSITY, plot_mwfls.SYNAPSE_CHECKS)
        label = plot_mwfls._intensity_label
        self.assertEqual(label("synapse"), "Mean CtBP2 signal - bg (a.u.)")
        self.assertEqual(label("synapse", "net_signal"), label("synapse"))
        self.assertEqual(label("synapse", "ratio"), "Mean CtBP2 signal / bg")
        self.assertEqual(label("SGN"), "Mean PV intensity (a.u.)")

    def test_intensity_check_summary(self):
        plot_mwfls = self.plot_mwfls
        names, tables = self._tables(plot_mwfls.COHORTS)
        sgn = plot_mwfls.intensity_check_summary(tables, "SGN")
        self.assertEqual(sgn["cochlea"].tolist(), names)
        self.assertEqual(sgn["count"].tolist(), [100 + i for i in range(len(names))])
        # The SGN without an intensity counts, but stays out of the mean.
        self.assertEqual(sgn["mean_intensity"].tolist(), [np.arange(1, 100 + i).mean() for i in range(len(names))])
        np.testing.assert_allclose(sgn["measured_share"], [(99 + i) / (100 + i) for i in range(len(names))])

        ihc = plot_mwfls.intensity_check_summary(tables, "IHC")
        self.assertEqual(ihc["count"].tolist(), [10 + i for i in range(len(names))])
        self.assertEqual(ihc["mean_intensity"].tolist(), [50.0 + i for i in range(len(names))])

        synapse = plot_mwfls.intensity_check_summary(tables, "synapse", column="snr")
        self.assertEqual(synapse["count"].tolist(), [float(i) for i in range(len(names))])
        # The first cochlea has no synapses.
        self.assertTrue(np.isnan(synapse["mean_intensity"].iloc[0]))
        self.assertEqual(synapse["mean_intensity"].iloc[1:].tolist(), [3.0] * (len(names) - 1))

    def test_plot_intensity_check(self):
        plot_mwfls = self.plot_mwfls
        cohorts = ["mwfls", "idisco", "chreef_mouse"]
        names, tables = self._tables(cohorts)
        with tempfile.TemporaryDirectory() as tmp:
            for structure in ("SGN", "IHC", "synapse"):
                save_path = os.path.join(tmp, f"{structure}_intensity_check")
                summary = plot_mwfls.plot_intensity_check(tables, structure, save_path, cohorts=cohorts)
                self.assertEqual(summary["cochlea"].tolist(), names)
                self.assertTrue(os.path.exists(f"{save_path}.pdf"))
                self.assertTrue(os.path.exists(f"{save_path}.png"))
            save_path = os.path.join(tmp, "synapse_intensity_check_snr")
            plot_mwfls.plot_intensity_check(tables, "synapse", save_path, column="snr", cohorts=cohorts)
            self.assertTrue(os.path.exists(f"{save_path}.png"))

            # A cohort without synapse values shows n = 0. The other cohorts stay in the panels.
            idisco = plot_mwfls.cohort_cochleae("idisco")
            synapses = tables["synapse"]
            partial = {**tables, "synapse": {n: t.iloc[:0] if n in idisco else t for n, t in synapses.items()}}
            summary = plot_mwfls.plot_intensity_check(partial, "synapse", os.path.join(tmp, "partial"), cohorts=cohorts)
            self.assertTrue(summary.loc[summary["cohort"] == "idisco", "mean_intensity"].isna().all())
            self.assertTrue(summary.loc[summary["cohort"] == "chreef_mouse", "mean_intensity"].notna().all())
            empty = {**tables, "synapse": {n: t.iloc[:0] for n, t in synapses.items()}}
            with self.assertRaises(ValueError):
                plot_mwfls.plot_intensity_check(empty, "synapse", os.path.join(tmp, "empty"), cohorts=cohorts)
        # The literature band depends on the animal, so the cohorts must not mix animals.
        _, tables = self._tables(["mwfls", "fchrimson_gerbil"])
        with self.assertRaises(ValueError):
            plot_mwfls.plot_intensity_check(tables, "SGN", "unused", cohorts=["mwfls", "fchrimson_gerbil"])

    def test_plot_counts_by_cohort(self):
        import matplotlib.pyplot as plt

        plot_mwfls = self.plot_mwfls
        _, tables = self._tables(plot_mwfls.COHORTS)
        names = [plot_mwfls.COHORT_DICT[cohort]["label"] for cohort in plot_mwfls.COHORTS]
        sizes = [len(plot_mwfls.cohort_cochleae(cohort)) for cohort in plot_mwfls.COHORTS]

        def draw(**kwargs):
            figures = []
            with mock.patch.object(plot_mwfls, "save_panel", side_effect=lambda fig, *args: figures.append(fig)):
                plot_mwfls.plot_counts_by_cohort(tables, "unused", **kwargs)
            fig, = figures
            fig.canvas.draw()
            tick_labels = [[label.get_text() for label in ax.get_xticklabels()] for ax in fig.axes]
            legend_labels = [[text.get_text() for text in legend.get_texts()] for legend in fig.legends]
            plt.close(fig)
            return tick_labels, legend_labels

        tick_labels, legend_labels = draw()
        self.assertEqual(legend_labels, [[f"{name} (n = {n})" for name, n in zip(names, sizes)]])
        self.assertEqual(tick_labels, [[], [], []])

        _, legend_labels = draw(show_n=False)
        self.assertEqual(legend_labels, [names])

        tick_labels, legend_labels = draw(cohort_labels="axis")
        self.assertEqual(legend_labels, [])
        self.assertEqual(tick_labels, [[f"{name}\nn = {n}" for name, n in zip(names, sizes)]] * 3)

        with self.assertRaises(ValueError):
            plot_mwfls.plot_counts_by_cohort(tables, "unused", cohort_labels="ticks")

    def test_set_count_ylim(self):
        import matplotlib.pyplot as plt

        plot_mwfls = self.plot_mwfls
        _, ylim, y_ticks = plot_mwfls.COUNT_PANELS["SGN"]
        fig, ax = plt.subplots()
        # Values inside the range keep it.
        plot_mwfls._set_count_ylim(ax, ylim, y_ticks, [([9000, 10000, 11000], []), ([7000], [])])
        self.assertEqual(ax.get_ylim(), ylim)
        self.assertEqual(list(ax.get_yticks()), list(y_ticks))
        # A mean + SD above the range adds one tick step.
        plot_mwfls._set_count_ylim(ax, ylim, y_ticks, [([11400, 11900, 12040, 10930], [])])
        self.assertEqual(ax.get_ylim(), (ylim[0], 14000))
        self.assertEqual(list(ax.get_yticks()), [*y_ticks, 14000])
        # An outlier above the range also counts.
        plot_mwfls._set_count_ylim(ax, ylim, y_ticks, [([9000, 10000], [15000])])
        self.assertEqual(ax.get_ylim(), (ylim[0], 16000))
        plt.close(fig)

    def test_measurements_table(self):
        plot_mwfls = self.plot_mwfls
        _, tables = self._tables(["mwfls"])
        table = plot_mwfls.measurements_table(tables)
        cochleae, summary = table.iloc[:-1], table.iloc[-1]
        indices = np.arange(len(cochleae))

        self.assertEqual(table["sample"].tolist(), ["Mc01L", "Mc01R", "Mc02L", "Mc02R", "Mc03L", "Mc03R", "Summary"])
        self.assertEqual(cochleae["SGN_count_mean"].tolist(), (100 + indices).tolist())
        self.assertTrue(cochleae["SGN_count_sd"].isna().all())
        self.assertTrue(cochleae["SGN_count_n"].isna().all())
        # The first SGN of each cochlea has no intensity.
        self.assertEqual(cochleae["SGN_intensity_n"].tolist(), (99 + indices).tolist())
        np.testing.assert_allclose(cochleae["SGN_intensity_mean"], 50 + indices / 2)
        self.assertEqual(cochleae["synapses_per_IHC_n"].tolist(), (10 + indices).tolist())
        # The first cochlea has no synapses.
        self.assertEqual(cochleae["synapse_intensity_n"].tolist(), ((10 + indices) * indices).tolist())
        self.assertTrue(np.isnan(cochleae["synapse_intensity_mean"].iloc[0]))

        self.assertEqual(summary["SGN_count_mean"], np.mean(100 + indices))
        self.assertAlmostEqual(summary["SGN_count_sd"], np.std(100 + indices, ddof=1))
        self.assertEqual(summary["SGN_count_n"], len(cochleae))
        self.assertEqual(summary["synapse_intensity_n"], len(cochleae) - 1)
        self.assertEqual(summary["synapse_intensity_mean"], np.mean(2.0 * indices[1:]))

        with tempfile.TemporaryDirectory() as tmp:
            save_path = os.path.join(tmp, "table")
            plot_mwfls.write_measurements(tables, save_path)
            self.assertEqual(len(pd.read_csv(f"{save_path}.tsv", sep="\t")), len(table))
            formatted = pd.read_csv(f"{save_path}_formatted.tsv", sep="\t", dtype=str, keep_default_na=False,
                                    encoding="utf-8")
        self.assertEqual(formatted.columns.tolist(), [
            "Sample", "SGN #", "SGN intensity", "IHC #", "IHC intensity", "Synapse #", "Synapse intensity",
        ])
        first, last = formatted.iloc[0], formatted.iloc[-1]
        self.assertEqual(first["SGN #"], "100")
        self.assertEqual(first["SGN intensity"], f"50±{np.std(np.arange(1, 100), ddof=1):.0f}")
        self.assertEqual(first["IHC intensity"], "50±0")
        self.assertEqual(first["Synapse #"], "0.0±0.0")
        self.assertEqual(first["Synapse intensity"], "")
        self.assertEqual(last["Synapse #"], f"2.5±{np.std(indices, ddof=1):.1f}")
        # The manuscript style has a thousands separator.
        self.assertEqual(plot_mwfls._format_cell(10140.4, 1705.2, 0), "10,140±1,705")

        # A structure without intensities, e.g. IHC_v11b without Vglut3 measures, has empty intensity cells.
        tables["IHC"] = {name: table.drop(columns="intensity") for name, table in tables["IHC"].items()}
        table = plot_mwfls.measurements_table(tables)
        self.assertTrue(table["IHC_intensity_mean"].isna().all())
        self.assertEqual(table["IHC_intensity_n"].tolist(), [0] * len(table))
        formatted = plot_mwfls.format_measurements_table(table)
        self.assertEqual(formatted["IHC intensity"].tolist(), [""] * len(table))
        self.assertEqual(formatted["SGN intensity"].iloc[0], first["SGN intensity"])

    def test_load_tables_versions(self):
        plot_mwfls = self.plot_mwfls
        name = plot_mwfls.cohort_cochleae("mwfls")[0]
        versions = plot_mwfls.MODEL_VERSIONS["mwfls"]
        read = []

        def get_mapped_table(s3, cochlea, structure, version, stain):
            read.append((cochlea, structure, version))
            count = plot_mwfls.VALUE_DICT[cochlea][structure][version]["count"]
            return pd.DataFrame({"label_id": np.arange(count)})

        def get_synapse_table(s3, cochlea, source, ihc_ids, stain=None):
            read.append((cochlea, "synapse", source))
            return pd.DataFrame({"matched_ihc": [0, 0, 1]})

        with mock.patch.object(plot_mwfls, "create_s3_target"), \
                mock.patch.object(plot_mwfls, "cohort_cochleae", return_value=[name]), \
                mock.patch.object(plot_mwfls, "get_mapped_table", side_effect=get_mapped_table), \
                mock.patch.object(plot_mwfls, "get_synapse_table", side_effect=get_synapse_table), \
                contextlib.redirect_stdout(io.StringIO()):
            tables = plot_mwfls.load_tables(cohorts=["mwfls"], intensity=(), versions=versions)
            self.assertEqual(read, [(name, structure, versions[structure]) for structure in ("SGN", "IHC", "synapse")])
            self.assertEqual(tables["IHC"][name]["syn_per_IHC"].iloc[:2].tolist(), [2, 1])

            # Without versions, the sources of Fig 2 and 3.
            read.clear()
            plot_mwfls.load_tables(cohorts=["mwfls"], intensity=())
            defaults = list(read)

            # A partial mapping replaces only its structures.
            read.clear()
            plot_mwfls.load_tables(cohorts=["mwfls"], intensity=(), versions=plot_mwfls.SYNAPSE_MODELS["v12"])
            overrides = list(read)
        synapse_entry = plot_mwfls.SYNAPSE_DICT[name]
        self.assertEqual(defaults, [
            (name, "SGN", plot_mwfls.SGN_VERSION["mwfls"]), (name, "IHC", synapse_entry["ihc_table_name"]),
            (name, "synapse", synapse_entry["synapse_table_name"]),
        ])
        self.assertEqual(overrides, [
            (name, "SGN", plot_mwfls.SGN_VERSION["mwfls"]), (name, "IHC", "IHC_v11b"),
            (name, "synapse", "synapse_v12_ihc_v11b"),
        ])

    def test_load_tables_by_model(self):
        plot_mwfls = self.plot_mwfls
        name = plot_mwfls.cohort_cochleae("mwfls")[0]
        read = []

        def get_mapped_table(s3, cochlea, structure, version, stain):
            read.append((version, stain))
            count = plot_mwfls.VALUE_DICT[cochlea][structure][version]["count"]
            return pd.DataFrame({"label_id": np.arange(count)})

        def get_synapse_table(s3, cochlea, source, ihc_ids, stain=None):
            read.append((source, stain))
            return pd.DataFrame({"matched_ihc": [0, 0, 1], "net_signal": 1.0})

        with mock.patch.object(plot_mwfls, "create_s3_target"), \
                mock.patch.object(plot_mwfls, "cohort_cochleae",
                                  side_effect=lambda cohort: [name] if cohort == "mwfls" else []), \
                mock.patch.object(plot_mwfls, "get_mapped_table", side_effect=get_mapped_table), \
                mock.patch.object(plot_mwfls, "get_synapse_table", side_effect=get_synapse_table), \
                contextlib.redirect_stdout(io.StringIO()):
            tables_by_model = plot_mwfls.load_tables_by_model(plot_mwfls.SUPPLEMENT_MODELS["v12_pp1"])
            # A segmentation source that an earlier generation shares is read once. Each synapse source is read.
            self.assertEqual([source for source, _ in read], [
                "SGN_v2", "IHC_v11", "synapse_v3_ihc_v11", "SGN_v3", "IHC_v11b", "synapse_v11_ihc_v11b",
                "synapse_v12_ihc_v11b", "IHC_v11b_pp1", "synapse_v12_ihc_v11b_pp1",
            ])
            self.assertTrue(all(stain is None for _, stain in read))
            self.assertIs(tables_by_model["mwfls"]["SGN"][name], tables_by_model["mwfls_v12_pp1"]["SGN"][name])
            # Each generation has its own synapses per IHC.
            self.assertIsNot(tables_by_model["mwfls"]["IHC"][name], tables_by_model["mwfls_v12"]["IHC"][name])
            self.assertEqual(tables_by_model["mwfls_v12"]["IHC"][name]["syn_per_IHC"].iloc[:2].tolist(), [2, 1])

            # Without SGNs, and with the synapse intensity of one generation.
            read.clear()
            tables_by_model = plot_mwfls.load_tables_by_model(
                ["mwfls", "mwfls_v12"], sgn=False, intensity={"mwfls_v12": ("synapse",)},
            )
        self.assertEqual(read, [
            ("IHC_v11b", None), ("synapse_v11_ihc_v11b", None), ("synapse_v12_ihc_v11b", "CTBP2"),
        ])
        self.assertEqual(tables_by_model["mwfls"]["SGN"], {})
        self.assertIn("intensity", tables_by_model["mwfls_v12"]["synapse"][name])
        self.assertNotIn("intensity", tables_by_model["mwfls"]["synapse"][name])

    def test_synapse_models(self):
        plot_mwfls = self.plot_mwfls
        # The default synapse model gives the sources of SYNAPSE_DICT, so the default panels do not change.
        v3 = plot_mwfls.SYNAPSE_MODELS["v3"]
        for cohort in plot_mwfls.COHORTS:
            for name in plot_mwfls.cohort_cochleae(cohort):
                entry = plot_mwfls.SYNAPSE_DICT[name]
                self.assertEqual((entry["ihc_table_name"], entry["synapse_table_name"]), (v3["IHC"], v3["synapse"]))
                for versions in plot_mwfls.SYNAPSE_MODELS.values():
                    self.assertIn(versions["IHC"], plot_mwfls.VALUE_DICT[name]["IHC"], name)
        self.assertEqual(set(plot_mwfls.SUPPLEMENT_MODELS), set(plot_mwfls.SYNAPSE_MODELS))
        for models in plot_mwfls.SUPPLEMENT_MODELS.values():
            self.assertTrue(set(models) <= set(plot_mwfls.MODEL_VERSIONS))

    def test_post_processed_versions_are_registered(self):
        # A post-processed IHC segmentation keeps the components of its base, and load_tables checks its count.
        plot_mwfls = self.plot_mwfls
        versions = {name: entry["IHC"] for name, entry in plot_mwfls.COCHLEA_DICT.items() if "IHC" in entry}
        post_processed = [(name, version) for name, ihc in versions.items() for version in ihc if "_pp" in version]
        self.assertTrue(post_processed)
        for name, version in post_processed:
            base = version.rsplit("_pp", 1)[0]
            self.assertEqual(versions[name][version]["component"], versions[name][base]["component"], name)
            self.assertIn(version, plot_mwfls.VALUE_DICT[name]["IHC"], name)
        for cohort in plot_mwfls.COHORTS:
            for name in plot_mwfls.cohort_cochleae(cohort):
                for models in plot_mwfls.SYNAPSE_MODELS.values():
                    self.assertIn(models["IHC"], plot_mwfls.COCHLEA_DICT[name]["IHC"], name)

    def test_axis_models(self):
        plot_mwfls = self.plot_mwfls
        models = ["cochleanet", "mwfls", "mwfls_v12"]
        self.assertEqual(plot_mwfls._axis_models(models, "SGN"), ["cochleanet", "mwfls"])
        self.assertEqual(plot_mwfls._axis_models(models, "IHC"), ["cochleanet", "mwfls"])
        self.assertEqual(plot_mwfls._axis_models(models, "synapse"), models)
        self.assertEqual(plot_mwfls._axis_models(["mwfls_v12", "mwfls"], "SGN"), ["mwfls_v12"])
        # The post-processed generation adds an IHC and a synapse source, but no SGN source.
        models = plot_mwfls.SUPPLEMENT_MODELS["v12_pp1"]
        self.assertEqual(plot_mwfls._axis_models(models, "SGN"), ["cochleanet", "mwfls"])
        self.assertEqual(plot_mwfls._axis_models(models, "IHC"), ["cochleanet", "mwfls", "mwfls_v12_pp1"])
        self.assertEqual(plot_mwfls._axis_models(models, "synapse"), models)

    def test_model_versions_are_registered(self):
        # load_tables checks each count against VALUE_DICT and reads the components from COCHLEA_DICT.
        plot_mwfls = self.plot_mwfls
        for versions in plot_mwfls.MODEL_VERSIONS.values():
            for cohort in plot_mwfls.COHORTS:
                for name in plot_mwfls.cohort_cochleae(cohort):
                    for structure in ("SGN", "IHC"):
                        version = versions[structure]
                        self.assertIn(version, plot_mwfls.VALUE_DICT[name][structure], name)
                        self.assertIn(version, plot_mwfls.COCHLEA_DICT[name][structure], name)
            self.assertTrue(set(versions.values()) <= set(plot_mwfls.VERSION_LABELS))

    def _write_accuracy(self, data_dir, crops_b=None):
        """Write accuracy files with every key of each structure of ACCURACY_ENTRIES.

        All keys have the crops ["a", "b"], unless crops_b replaces the crops of the second key.
        """
        counts = {"tp": [8, 10], "fp": [2, 0], "fn": [0, 5]}
        for file_name, keys in self.plot_mwfls.ACCURACY_ENTRIES.values():
            entries = {}
            for index, key in enumerate(dict.fromkeys(keys.values())):
                crops = crops_b if index == 1 and crops_b is not None else ["a", "b"]
                entries[key] = {
                    "crops": crops, **counts, "precision": 0.9, "recall": round(18 / 23, 3),
                    "f1-score": round(36 / 43, 3),
                }
            with open(os.path.join(data_dir, file_name), "w") as f:
                json.dump(entries, f)

    def test_model_accuracy(self):
        plot_mwfls = self.plot_mwfls
        with tempfile.TemporaryDirectory() as tmp:
            self._write_accuracy(tmp)
            table = plot_mwfls.model_accuracy("SGN", tmp)
            self.assertEqual(table["model"].tolist(), plot_mwfls.SUPPLEMENT_MODELS["v3"])
            self.assertEqual(table[["tp", "fp", "fn"]].values.tolist(), [[18, 2, 5]] * 2)
            # The scores are rounded to 3 decimals, as in the accuracy files.
            self.assertEqual(table["precision"].tolist(), [0.9] * 2)
            self.assertEqual(table["f1-score"].tolist(), [round(36 / 43, 3)] * 2)

            # The v12 generation shares the SGN model of "mwfls" and adds a synapse model.
            models = plot_mwfls.SUPPLEMENT_MODELS["v12"]
            self.assertEqual(plot_mwfls.model_accuracy("SGN", tmp, models)["model"].tolist(), ["cochleanet", "mwfls"])
            self.assertEqual(plot_mwfls.model_accuracy("synapse", tmp, models)["model"].tolist(), models)
            with self.assertRaisesRegex(KeyError, "ACCURACY_ENTRIES has no SGN key"):
                plot_mwfls.model_accuracy("SGN", tmp, ["cochleanet", "mwfls_v12"])

            # The post-processed generation has its own IHC score. Its synapses have the key of "mwfls_v12",
            # so they are left out after "mwfls_v12".
            models = plot_mwfls.SUPPLEMENT_MODELS["v12_pp1"]
            self.assertEqual(plot_mwfls.model_accuracy("IHC", tmp, models)["model"].tolist(),
                             ["cochleanet", "mwfls", "mwfls_v12_pp1"])
            self.assertEqual(plot_mwfls.model_accuracy("synapse", tmp, models)["model"].tolist(),
                             ["cochleanet", "mwfls", "mwfls_v12"])
            # Without "mwfls_v12", the post-processed generation gets the v12 synapse score.
            for structure in plot_mwfls.ACCURACY_ENTRIES:
                table = plot_mwfls.model_accuracy(structure, tmp, plot_mwfls.MANUSCRIPT_MODELS)
                self.assertEqual(table["model"].tolist(), list(plot_mwfls.MANUSCRIPT_MODELS))

            self._write_accuracy(tmp, crops_b=["a", "c"])
            with self.assertRaises(ValueError):
                plot_mwfls.model_accuracy("SGN", tmp)

            # A stored score that the counts do not give.
            path = os.path.join(tmp, plot_mwfls.ACCURACY_ENTRIES["IHC"][0])
            self._write_accuracy(tmp)
            with open(path) as f:
                entries = json.load(f)
            next(iter(entries.values()))["precision"] = 0.8
            with open(path, "w") as f:
                json.dump(entries, f)
            with self.assertRaises(ValueError):
                plot_mwfls.model_accuracy("IHC", tmp)

            # A missing key names the available entries.
            del entries[next(iter(entries))]
            with open(path, "w") as f:
                json.dump(entries, f)
            with self.assertRaisesRegex(KeyError, "Available entries"):
                plot_mwfls.model_accuracy("IHC", tmp)

    def test_repository_model_accuracy(self):
        # The accuracy files of the repository hold the keys of ACCURACY_ENTRIES on the same crops.
        plot_mwfls = self.plot_mwfls
        for models in [*plot_mwfls.SUPPLEMENT_MODELS.values(), plot_mwfls.MANUSCRIPT_MODELS]:
            for structure, (_, keys) in plot_mwfls.ACCURACY_ENTRIES.items():
                table = plot_mwfls.model_accuracy(structure, models=models)
                first = {}
                for model in plot_mwfls._axis_models(models, structure):
                    first.setdefault(keys[model], model)
                self.assertEqual(table["model"].tolist(), list(first.values()))
        # v12-ens at (0.15, 1) on the test v11 crops, see doc/synapse_models.md "The ensemble result".
        table = plot_mwfls.model_accuracy("synapse", models=plot_mwfls.SUPPLEMENT_MODELS["v12"])
        self.assertEqual(table.set_index("model").loc["mwfls_v12", "f1-score"], 0.912)
        # The post-processed IHC rows on the 12 test planes, see doc/ihc_postprocessing.md.
        table = plot_mwfls.model_accuracy("IHC", models=plot_mwfls.SUPPLEMENT_MODELS["v12_pp1"])
        self.assertEqual(table.set_index("model")["f1-score"].to_dict(),
                         {"cochleanet": 0.874, "mwfls": 0.884, "mwfls_v12_pp1": 0.891})
        # The manuscript compares the CochleaNet models with the current models.
        f1_scores = {
            structure: plot_mwfls.model_accuracy(structure, models=plot_mwfls.MANUSCRIPT_MODELS)["f1-score"].tolist()
            for structure in plot_mwfls.ACCURACY_ENTRIES
        }
        self.assertEqual(f1_scores, {"SGN": [0.884, 0.898], "IHC": [0.874, 0.891], "synapse": [0.862, 0.912]})

    def test_plot_counts_by_model(self):
        import matplotlib.pyplot as plt

        plot_mwfls = self.plot_mwfls
        _, tables = self._tables(plot_mwfls.COHORTS)
        n_cochleae = sum(len(plot_mwfls.cohort_cochleae(cohort)) for cohort in plot_mwfls.COHORTS)

        cases = [(models, None, 0) for models in plot_mwfls.SUPPLEMENT_MODELS.values()]
        cases.append(
            (plot_mwfls.MANUSCRIPT_MODELS, plot_mwfls.MANUSCRIPT_LABELS, plot_mwfls.MANUSCRIPT_COUNT_TICK_ROTATION)
        )
        for models, tick_labels, tick_rotation in cases:
            tables_by_model = {model: tables for model in models}
            for remove_outliers, structures in ((False, ("SGN", "IHC", "synapse")), (True, ("synapse",))):
                figures = []
                with mock.patch.object(plot_mwfls, "save_panel", side_effect=lambda fig, *args: figures.append(fig)):
                    plot_mwfls.plot_counts_by_model(
                        tables_by_model, "unused", remove_outliers=remove_outliers, structures=structures,
                        labels=tick_labels, tick_rotation=tick_rotation,
                    )
                fig, = figures
                fig.canvas.draw()
                axes = [ax for ax in fig.axes if ax.get_title()]
                self.assertEqual(len(axes), len(structures))
                for ax, structure in zip(axes, structures):
                    axis_models = plot_mwfls._axis_models(models, structure)
                    if tick_labels is None:
                        labels = [plot_mwfls.VERSION_LABELS[plot_mwfls.MODEL_VERSIONS[model][structure]]
                                  for model in axis_models]
                    else:
                        labels = [tick_labels[model] for model in axis_models]
                    tick_texts = ax.get_xticklabels()
                    self.assertEqual([label.get_text() for label in tick_texts], labels * 2)
                    self.assertTrue(all(label.get_rotation() == tick_rotation for label in tick_texts))
                    # The model labels do not overlap. The cohort labels start below their boxes, also when
                    # they are rotated.
                    renderer = fig.canvas.get_renderer()
                    boxes = [label.get_window_extent(renderer) for label in tick_texts]
                    self.assertTrue(all(left.x1 < right.x0 for left, right in zip(boxes, boxes[1:])))
                    groups, = ax.child_axes
                    cohort_boxes = [label.get_window_extent(renderer) for label in groups.get_xticklabels()]
                    self.assertLessEqual(max(box.y1 for box in cohort_boxes), min(box.y0 for box in boxes) + 1e-6)
                    # One gray line per cochlea joins its values, also for an outlier.
                    lines = [line for line in ax.get_lines() if line.get_gid() == "cochlea_pair"]
                    self.assertEqual(len(lines), n_cochleae)
                    self.assertTrue(all(len(line.get_xdata()) == len(axis_models) for line in lines))
                self.assertEqual(axes[0].get_ylabel(), "Count per cochlea" if len(structures) > 1 else
                                 "Mean per cochlea")
                # The axis widths follow the x ranges, so the version labels of all axes have the same space.
                spacing = [np.diff(ax.transData.transform([(1, 0), (2, 0)])[:, 0])[0] for ax in axes]
                np.testing.assert_allclose(spacing, spacing[0], rtol=0.02)
                legend, = fig.legends
                self.assertEqual(len(legend.get_texts()), len(plot_mwfls.COHORTS))
                plt.close(fig)

    def test_plot_model_accuracy(self):
        import matplotlib.pyplot as plt

        plot_mwfls = self.plot_mwfls
        with tempfile.TemporaryDirectory() as tmp:
            self._write_accuracy(tmp)
            table = plot_mwfls.plot_model_accuracy(os.path.join(tmp, "accuracy"), data_dir=tmp)
            self.assertTrue(os.path.isfile(os.path.join(tmp, "accuracy.pdf")))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "accuracy.png")))
            table_v12 = plot_mwfls.plot_model_accuracy(
                os.path.join(tmp, "accuracy_v12"), data_dir=tmp, models=plot_mwfls.SUPPLEMENT_MODELS["v12"],
            )
            figures = []
            with mock.patch.object(plot_mwfls, "save_panel", side_effect=lambda fig, *args: figures.append(fig)):
                table_manuscript = plot_mwfls.plot_model_accuracy(
                    "unused", data_dir=tmp, models=plot_mwfls.MANUSCRIPT_MODELS, labels=plot_mwfls.MANUSCRIPT_LABELS,
                )
        self.assertEqual(table["structure"].tolist(), [s for s in plot_mwfls.ACCURACY_ENTRIES for _ in range(2)])
        self.assertEqual(table_v12["structure"].tolist(), ["SGN", "SGN", "IHC", "IHC", "synapse", "synapse", "synapse"])
        self.assertEqual(table_manuscript["structure"].tolist(), table["structure"].tolist())
        fig, = figures
        axes = [ax for ax in fig.axes if ax.get_title()]
        self.assertEqual([[label.get_text() for label in ax.get_xticklabels()] for ax in axes],
                         [list(plot_mwfls.MANUSCRIPT_LABELS.values())] * 3)
        plt.close(fig)

    def test_plot_synapses_by_tonotopy_outliers(self):
        import matplotlib.pyplot as plt

        plot_mwfls = self.plot_mwfls
        # Cochlea i of a cohort has i synapses at each IHC, at every length fraction.
        tables = {"IHC": {}}
        for cohort in plot_mwfls.COHORTS:
            for i, name in enumerate(plot_mwfls.cohort_cochleae(cohort)):
                tables["IHC"][name] = pd.DataFrame({
                    "length_fraction": np.linspace(0, 1, 50), "syn_per_IHC": np.full(50, i),
                })
        names = plot_mwfls.cohort_cochleae("mwfls")
        outlier = plot_mwfls.OUTLIER_DICT["synapse"][0]
        means = {}
        for key, outliers in (("default", plot_mwfls.OUTLIER_DICT["synapse"]), ("all", ())):
            figures = []
            with mock.patch.object(plot_mwfls, "save_panel", side_effect=lambda fig, *args: figures.append(fig)):
                plot_mwfls.plot_synapses_by_tonotopy(tables, "unused", trendline=True, outliers=outliers)
            fig, = figures
            color = plot_mwfls.COHORT_DICT["mwfls"]["color"]
            line, = [
                line for line in fig.axes[0].get_lines() if line.get_linestyle() == "--" and line.get_color() == color
            ]
            means[key] = np.nanmean(line.get_ydata())
            plt.close(fig)
        included = [i for i, name in enumerate(names) if name != outlier]
        self.assertAlmostEqual(means["default"], np.mean(included))
        self.assertAlmostEqual(means["all"], np.mean(range(len(names))))

    def test_cohort_colors_are_panel_colors(self):
        # util.COHORT_DICT holds the hex values, because util does not import panel_style.
        plot_mwfls = self.plot_mwfls
        self.assertEqual(plot_mwfls.COHORT_DICT["mwfls"]["color"], plot_mwfls.COLORS["blue"])
        self.assertEqual(plot_mwfls.COHORT_DICT["idisco"]["color"], plot_mwfls.COLORS["green"])


if __name__ == "__main__":
    unittest.main()
