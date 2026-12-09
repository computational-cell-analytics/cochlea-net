import unittest

import numpy as np


def _row(n_cells=40):
    """A straight row of parallel IHCs along y (long axis z), voxel size 1 um, 9 um apart.

    Returns the true cells (label k + 1 for cell k) and the row path in um, in (x, y, z) order.
    """
    shape = (60, 12 + 9 * n_cells, 40)
    z, y, x = np.indices(shape)
    centers = 12 + 9 * np.arange(n_cells)
    nearest = np.argmin(np.abs(y[..., None] - centers), axis=-1)
    inside = ((z - 30) / 14) ** 2 + ((y - centers[nearest]) / 5) ** 2 + ((x - 20) / 4.5) ** 2 <= 1
    cells = np.where(inside, nearest + 1, 0).astype("uint32")
    path = np.stack([np.full(shape[1], 20.0), np.arange(shape[1], dtype=float), np.full(shape[1], 30.0)], axis=1)
    return cells, path


def _table(segmentation, row_ids, components=None):
    from flamingo_tools.postprocessing.label_components import compute_table_on_the_fly

    table = compute_table_on_the_fly(segmentation, 1.0)
    table["component_labels"] = np.where(table["label_id"].isin(row_ids), 1, 0)
    for label_id, component in (components or {}).items():
        table.loc[table["label_id"] == label_id, "component_labels"] = component
    return table


def _window_result(index, segmentation, owned, output):
    """The result of a window over the whole volume with a given output (negative ids are new labels)."""
    import pandas as pd
    from flamingo_tools.postprocessing.ihc_cochlea_correction import Window, _window_result

    window = Window(index, (0.0, 0.0), np.asarray(owned), np.unique(segmentation[segmentation > 0]),
                    np.zeros(3, dtype="int64"), np.array(segmentation.shape), 0, 0)
    report = pd.DataFrame({"label_id": owned, "action": "test",
                           "output_ids": [",".join(str(i) for i in np.unique(output[segmentation == o]))
                                          for o in owned]})
    return _window_result(window, segmentation, np.asarray(output, dtype="int64"), report, pd.DataFrame(), {})


class TestIhcCochleaCorrection(unittest.TestCase):

    def setUp(self):
        # Cells 11 and 12 (y = 111 and 120 um) share label 12, across the core border at 120 um. Cell 25 is split
        # into an upper and a lower half (labels 26 and 100). Label 200 is a blob outside the row.
        self.cells, self.path = _row()
        segmentation = self.cells.copy()
        segmentation[segmentation == 11] = 12
        z = np.indices(segmentation.shape)[0]
        segmentation[(segmentation == 26) & (z > 30)] = 100
        segmentation[5:10, 50:55, 2:7] = 200
        self.segmentation = segmentation
        self.row_ids = np.setdiff1d(np.unique(segmentation), [0, 200])
        # Cells 30-39 are a second component.
        self.table = _table(segmentation, self.row_ids, {i: 2 for i in range(31, 41)})

    def _correct(self, **window_settings):
        from flamingo_tools.postprocessing.ihc_cochlea_correction import correct_ihc_cochlea

        return correct_ihc_cochlea(self.segmentation, self.table, self.row_ids, self.path, voxel_size=1.0,
                                   window_settings=window_settings)

    def test_plan_windows(self):
        from flamingo_tools.postprocessing.ihc_cochlea_correction import plan_windows

        windows = plan_windows(self.table, self.row_ids, self.path, self.segmentation.shape, voxel_size=1.0)
        owned = np.concatenate([w.owned for w in windows])
        np.testing.assert_array_equal(np.sort(owned), self.row_ids)
        for first, second in zip(windows[:-1], windows[1:]):
            self.assertLessEqual(first.core[1], second.core[0])
        for window in windows:
            self.assertTrue(np.isin(window.owned, window.context).all())
            self.assertTrue((window.start >= 0).all() and (window.stop <= self.segmentation.shape).all())
            self.assertNotIn(200, window.context)

        # Screened: the flagged instances are owned, nearby flags share a window, and the window is small.
        windows = plan_windows(self.table, self.row_ids, self.path, self.segmentation.shape, voxel_size=1.0,
                               screen=[12, 16])
        self.assertEqual(len(windows), 1)
        self.assertTrue(np.isin([12, 16], windows[0].owned).all())
        self.assertLess(len(windows[0].owned), len(self.row_ids))
        np.testing.assert_array_equal(windows[0].flagged, [12, 16])
        # Flags at 115 and 237 um: the halos do not overlap.
        windows = plan_windows(self.table, self.row_ids, self.path, self.segmentation.shape, voxel_size=1.0,
                               screen=[12, 26, 100])
        self.assertEqual(len(windows), 2)
        np.testing.assert_array_equal(windows[1].flagged, [26, 100])
        # A core longer than the block is split at its largest gap.
        windows = plan_windows(self.table, self.row_ids, self.path, self.segmentation.shape, voxel_size=1.0,
                               screen=self.row_ids, block=100.0)
        self.assertTrue(all(w.core[1] - w.core[0] <= 100.0 for w in windows))
        np.testing.assert_array_equal(np.sort(np.concatenate([w.owned for w in windows])), self.row_ids)
        with self.assertRaises(ValueError):
            plan_windows(self.table, self.row_ids, self.path, self.segmentation.shape, voxel_size=1.0, screen=[200])

        # The last instance at a multiple of the block (cell 13 at y = 120 um) has an owner.
        row_ids = np.arange(1, 14)
        windows = plan_windows(_table(self.cells, row_ids), row_ids, self.path, self.cells.shape, voxel_size=1.0)
        np.testing.assert_array_equal(np.sort(np.concatenate([w.owned for w in windows])), row_ids)

    def test_correct_ihc_cochlea(self):
        from flamingo_tools.postprocessing.ihc_cochlea_correction import apply_patches, corrected_row

        correction, windows = self._correct()
        self.assertGreater(len(windows), 2)
        corrected = apply_patches(self.segmentation, (0, 0, 0), correction.patches)

        # Only row voxels change, and every changed voxel is in the patches.
        np.testing.assert_array_equal(corrected[self.segmentation == 200], 200)
        changed = corrected != self.segmentation
        self.assertEqual(int(changed.sum()), len(correction.patches))
        # The merged pair across the core border is split, and the halves of cell 25 are one cell again.
        for cell in (11, 12, 26):
            ids, counts = np.unique(corrected[self.cells == cell], return_counts=True)
            self.assertGreater(counts.max(), 0.9 * counts.sum())
            others = corrected[(self.cells != cell) & (self.cells > 0)]
            self.assertLess(np.mean(others == ids[np.argmax(counts)]), 0.01)
        # New ids are above the base maximum and unique.
        new_ids = np.setdiff1d(np.unique(corrected), np.unique(self.segmentation))
        self.assertTrue((new_ids > self.table["label_id"].max()).all())

        # The label table holds the exact size and centroid of each changed or new label.
        labels = correction.labels.set_index("label_id")
        for label_id, row in labels.iterrows():
            voxels = np.argwhere(corrected == label_id)
            self.assertEqual(row["n_pixels"], len(voxels))
            np.testing.assert_allclose(row[["anchor_z", "anchor_y", "anchor_x"]].values.astype(float),
                                       voxels.mean(axis=0), atol=1e-6)
        # The split part of the merged pair keeps the component of its parent; the second component stays.
        self.assertTrue((labels["component_labels"] == 1).all())
        row = corrected_row(self.table, self.row_ids, correction)
        self.assertEqual(len(row), 40)
        self.assertEqual(set(row["label_id"]), set(np.unique(corrected[self.cells > 0])))
        self.assertEqual(int((row["component_labels"] == 2).sum()), 10)

        # The changes list each owned base label once, and the merged pair is split.
        changes = correction.changes.set_index("label_id")
        self.assertEqual(len(changes), len(self.row_ids))
        self.assertEqual(changes.loc[12, "action"], "split")

    def test_stitch_foreign_targets(self):
        from flamingo_tools.postprocessing.ihc_cochlea_correction import apply_patches, corrected_row, stitch_windows

        # Labels 1, 2 and 3 along y. Window 0 owns label 1, window 1 owns label 2.
        segmentation = np.zeros((4, 12, 4), dtype="int64")
        y = np.indices(segmentation.shape)[1]
        segmentation[:] = y // 4 + 1
        table = _table(segmentation, [1, 2, 3])
        max_id = int(table["label_id"].max())

        def check(results, expected):
            correction = stitch_windows(results, table, voxel_size=1.0)
            corrected = apply_patches(segmentation, (0, 0, 0), correction.patches)
            np.testing.assert_array_equal(corrected, expected)
            self.assertEqual(int((corrected != segmentation).sum()), len(correction.patches))
            for row in correction.labels.itertuples():
                voxels = np.argwhere(corrected == row.label_id)
                self.assertEqual(row.n_pixels, len(voxels))
                np.testing.assert_allclose([row.anchor_z, row.anchor_y, row.anchor_x], voxels.mean(axis=0))
            row = corrected_row(table, [1, 2, 3], correction)
            self.assertEqual(sorted(row["label_id"]), sorted(np.unique(corrected[corrected > 0]).tolist()))

        # Window 0 merges label 1 into label 2. Window 1 keeps most of label 2, gives its first plane to label 1
        # and splits off its last plane. Label 1 must not survive with the first plane of label 2.
        merge = np.where(segmentation == 1, 2, segmentation)
        split = np.where(y == 4, 1, np.where(y == 7, -1, segmentation))
        expected = np.where(segmentation == 1, 2, np.where(y == 7, max_id + 1, segmentation))
        check([_window_result(0, segmentation, [1], merge), _window_result(1, segmentation, [2], split)], expected)

        # Window 0 splits label 2, which it does not own, and gives the last plane of label 1 to the new part.
        # Window 1 keeps label 2. That plane goes to label 2, not to a new label with one plane.
        split_other = np.where((y == 3) | (y >= 6) & (y < 8), -1, segmentation)
        expected = np.where(y == 3, 2, segmentation)
        check([_window_result(0, segmentation, [1], split_other),
               _window_result(1, segmentation, [2], segmentation)], expected)

        # Window 0 owns labels 1 and 2. It merges label 2 into label 1 and gives the id 2 to a piece of label 3,
        # which window 1 owns, and to the last plane of label 1. Window 1 keeps label 3. That plane goes to label 3.
        reuse = np.where(segmentation == 2, 1, np.where((y == 3) | (y == 8) | (y == 9), 2, segmentation))
        expected = np.where(segmentation == 2, 1, np.where(y == 3, 3, segmentation))
        check([_window_result(0, segmentation, [1, 2], reuse),
               _window_result(1, segmentation, [3], segmentation)], expected)

        # Window 0 gives the id 3 of window 1 to the last plane of its label 1, and the voxels of label 3 to label 2.
        # The plane gets a new id; window 1 keeps label 3.
        reuse_own = np.where(segmentation == 3, 2, np.where(y == 3, 3, segmentation))
        expected = np.where(y == 3, max_id + 1, segmentation)
        check([_window_result(0, segmentation, [1], reuse_own),
               _window_result(1, segmentation, [2, 3], segmentation)], expected)

        # Each window merges its label into the other one: one label with the smaller id.
        swap = np.where(segmentation == 2, 1, segmentation)
        expected = np.where(segmentation == 2, 1, segmentation)
        check([_window_result(0, segmentation, [1], merge), _window_result(1, segmentation, [2], swap)], expected)

        # Window 0 gives the last plane of label 1 to label 2, and window 1 removes label 2. The plane stays with
        # label 1; no label 2 of one plane remains.
        give = np.where(y == 3, 2, segmentation)
        remove = np.where(segmentation == 2, 0, segmentation)
        expected = np.where(segmentation == 2, 0, segmentation)
        check([_window_result(0, segmentation, [1], give), _window_result(1, segmentation, [2], remove)], expected)
        # Window 0 merges label 1 into label 2, and window 1 removes label 2: label 1 is removed with it.
        expected = np.where(segmentation <= 2, 0, segmentation)
        check([_window_result(0, segmentation, [1], merge), _window_result(1, segmentation, [2], remove)], expected)

    def test_check_references(self):
        from flamingo_tools.postprocessing.ihc_cochlea_correction import Window, check_references

        def window(index, low):
            return Window(index, (low, low + 120.0), np.zeros(0), np.zeros(0), np.zeros(3), np.zeros(3), 0, 0)

        # Windows 0-6 along the path; window 3 has the reference of a merged pair, window 5 has 2 single cells.
        # Windows 7 and 8 are far away and not supported.
        lows = [0, 120, 240, 360, 480, 600, 720, 2000, 2120]
        sizes = [100, 104, 96, 200, 100, 140, 98, 50, 50]
        support = [10, 10, 10, 10, 10, 2, 10, 1, 0]
        references = [{"n_pixels": float(n), "length_axis": 20.0, "length_path": 9.0, "axis": np.eye(3)[i % 3],
                       "support": s} for i, (n, s) in enumerate(zip(sizes, support))]
        windows = [window(i, float(low)) for i, low in enumerate(lows)]
        checked, table = check_references(windows, references)
        np.testing.assert_array_equal(table["replaced"], [False, False, False, True, False, True, False, True, True])
        np.testing.assert_array_equal(table["unreliable"], [False] * 7 + [True, True])
        # Window 3 takes the median of the 4 nearest supported windows 2, 4, 1 and 0 (window 5 is not supported;
        # of the equal distances of windows 0 and 6, the first window counts) and keeps its axis.
        self.assertEqual(checked[3]["n_pixels"], np.median([96, 100, 104, 100]))
        np.testing.assert_array_equal(checked[3]["axis"], references[3]["axis"])
        self.assertIs(checked[0], references[0])
        # Without a supported window, nothing is replaced.
        checked, table = check_references(windows[7:], references[7:])
        self.assertFalse(table["replaced"].any())
        self.assertTrue(table["unreliable"].all())

    def test_reference_check(self):
        from flamingo_tools.postprocessing.ihc_cochlea_correction import apply_patches

        from flamingo_tools.postprocessing.ihc_cochlea_correction import correct_ihc_cochlea

        correction, windows = self._correct()
        checked, _ = correct_ihc_cochlea(self.segmentation, self.table, self.row_ids, self.path, voxel_size=1.0,
                                         reference_check=True)
        # The last window holds 4 single cells: it takes the median of the other windows, which is the same here.
        self.assertEqual(len(checked.references), len(windows))
        np.testing.assert_array_equal(checked.references["replaced"], [False, False, False, True])
        np.testing.assert_array_equal(apply_patches(self.segmentation, (0, 0, 0), correction.patches),
                                      apply_patches(self.segmentation, (0, 0, 0), checked.patches))

    def test_window_border(self):
        from flamingo_tools.postprocessing.ihc_cochlea_correction import apply_patches

        # The merged pair at the core border gives the same cells as one window over the whole row.
        small, _ = self._correct()
        large, windows = self._correct(block=1000.0)
        self.assertEqual(len(windows), 1)
        for correction in (small, large):
            corrected = apply_patches(self.segmentation, (0, 0, 0), correction.patches)
            for cell in range(1, 41):
                _, counts = np.unique(corrected[self.cells == cell], return_counts=True)
                self.assertGreater(counts.max(), 0.9 * counts.sum())

    def test_correct_row_unchanged(self):
        from flamingo_tools.postprocessing.ihc_cochlea_correction import correct_ihc_cochlea

        row_ids = np.arange(1, 41)
        correction, _ = correct_ihc_cochlea(self.cells, _table(self.cells, row_ids), row_ids, self.path,
                                            voxel_size=1.0)
        self.assertLess(len(correction.patches), 0.01 * (self.cells > 0).sum())
        self.assertTrue((correction.changes["action"] == "keep").all())
