import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import zarr

from flamingo_tools.synapse_detection import gridsearch as gs


class TestDetectionGridsearch(unittest.TestCase):
    shape = (20, 128, 128)
    # Two adjacent synapses two voxels apart, and one isolated synapse.
    annotations = [(10, 20, 20), (10, 20, 22), (10, 60, 60)]
    # A spot far from every annotation, in the unannotated part of a training crop.
    unannotated = (10, 120, 120)

    def _run(self, extra_peaks=(), ihc_at_unannotated=False, ihc_at_isolated=True):
        # The prediction of the crop zero-padded to the production block shape.
        heatmap = np.zeros((64, 256, 256), dtype="float32")
        for point, value in zip(self.annotations + [self.unannotated], (2.0, 1.5, 2.0, 2.0)):
            heatmap[point] = value
        for point in extra_peaks:
            heatmap[point] = 2.0

        with tempfile.TemporaryDirectory() as tmp_dir:
            image_dir, label_dir = os.path.join(tmp_dir, "images"), os.path.join(tmp_dir, "labels")
            os.makedirs(label_dir)
            zarr.open(store=os.path.join(image_dir, "crop.zarr"), mode="w").create_array(
                "raw", data=np.zeros(self.shape, dtype="uint16")
            )
            pd.DataFrame(self.annotations, columns=["axis-0", "axis-1", "axis-2"]).to_csv(
                os.path.join(label_dir, "crop.csv"), index=False
            )
            # One IHC next to the pair, and optionally one next to the isolated annotation and one
            # next to the unannotated spot.
            segmentation = np.zeros(self.shape, dtype="uint32")
            segmentation[8:13, 16:26, 16:26] = 1
            if ihc_at_isolated:
                segmentation[8:13, 56:64, 56:64] = 2
            if ihc_at_unannotated:
                segmentation[8:13, 116:124, 116:124] = 3
            ihc_dir = os.path.join(tmp_dir, "ihc")
            zarr.open(store=os.path.join(ihc_dir, "crop_ihc", "segmentation.zarr"), mode="w").create_array(
                "segmentation", data=segmentation
            )
            with mock.patch.object(gs, "prediction_impl", return_value=(None, heatmap)):
                return gs.gridsearch_detection_params(
                    "model.pt", ihc_dir, image_dir=image_dir, label_dir=label_dir, out_channels=1
                )

    def test_min_distance_one_separates_the_pair(self):
        threshold, min_distance, scores = self._run()
        self.assertEqual(min_distance, 1)
        self.assertLessEqual(threshold, 1.5)
        self.assertEqual(scores.loc[(1, 0.5), "recall"], 1.0)
        self.assertAlmostEqual(scores.loc[(2, 0.5), "recall"], 2 / 3)

    def test_detections_far_from_the_ihcs_are_not_scored(self):
        _, _, scores = self._run()
        self.assertEqual(scores.loc[(1, 0.5), "precision"], 1.0)

        # Next to an IHC, the unannotated spot is a false positive.
        _, _, scores = self._run(ihc_at_unannotated=True)
        self.assertEqual(scores.loc[(1, 0.5), "precision"], 0.75)

        # Without an IHC, the isolated annotation is lost.
        _, _, scores = self._run(ihc_at_isolated=False)
        self.assertEqual(scores.loc[(1, 0.5), "n_pred"], 2)
        self.assertEqual(scores.loc[(1, 0.5), "tp"], 2)

    def test_padding_is_not_scored(self):
        # 15 voxels from an annotation, but in the padding beyond the last z plane of the crop.
        _, _, scores = self._run(extra_peaks=[(25, 60, 60)])
        self.assertEqual(scores.loc[(1, 0.5), "n_pred"], 3)


if __name__ == "__main__":
    unittest.main()
