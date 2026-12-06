import importlib.util
import os
import unittest
from unittest import mock

import numpy as np

HAS_NAPARI = all(importlib.util.find_spec(name) is not None for name in ("napari", "qtpy", "superqt"))


def _models():
    import torch

    # predict_with_halo reads out_channels and the device of the first model parameter.
    class Heatmap(torch.nn.Module):
        out_channels = 1

        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(1))

        def forward(self, x):
            return self.scale * x

    class Distances(Heatmap):
        # The foreground, center distance and boundary distance channels of the segmentation models.
        out_channels = 3

        def forward(self, x):
            x = self.scale * x
            return torch.cat([x, 1 - x, 1 - x], dim=1)

    return Heatmap(), Distances()


@unittest.skipUnless(HAS_NAPARI, "the plugin widgets need napari")
class TestPredictionWidgets(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        import napari

        self.viewer = napari.Viewer(show=False)

    def tearDown(self):
        self.viewer.close()

    def _set_tiling(self, widget, tile, halo):
        for key, value in (("tile", tile), ("halo", halo)):
            for param in widget.tiling_params[key].values():
                param.setValue(value)
        widget.device_dropdown.setCurrentText("cpu")

    def test_segmentation(self):
        from flamingo_tools.plugin import base_widget
        from flamingo_tools.plugin.segmentation_widget import SegmentationWidget

        image = np.zeros((32, 48, 48), dtype="float32")
        image[4:14, 4:14, 4:14] = 1
        image[18:28, 30:40, 30:40] = 1
        self.viewer.add_image(image, name="image")

        widget = SegmentationWidget()
        self._set_tiling(widget, tile=32, halo=8)

        # Neither a model nor a custom checkpoint: no run.
        with mock.patch.object(widget, "_run_prediction") as run:
            widget.on_predict()
        run.assert_not_called()

        # A custom model needs the selected model for the post-processing settings.
        widget.checkpoint_param.setText("model.pt")
        with mock.patch.object(widget, "_run_prediction") as run:
            widget.on_predict()
        run.assert_not_called()
        widget.checkpoint_param.setText("")

        widget.model_selector.setCurrentText("SGN")
        with mock.patch.object(base_widget, "get_model", return_value=_models()[1]):
            widget.on_predict()
        segmentation = self.viewer.layers["SGN"].data
        self.assertEqual(len(np.unique(segmentation[segmentation > 0])), 2)

        widget.checkpoint_param.setText("model.pt")
        widget.return_intermediates_checkbox.setChecked(True)
        with mock.patch.object(base_widget, "_load_custom_model", return_value=_models()[1]):
            widget.on_predict()
        self.assertTrue(np.array_equal(self.viewer.layers["custom"].data > 0, segmentation > 0))
        self.assertIn("custom foreground", self.viewer.layers)

    def test_detection(self):
        from flamingo_tools.plugin import base_widget, detection_widget
        from flamingo_tools.plugin.detection_widget import DetectionWidget

        image = np.zeros((32, 48, 48), dtype="float32")
        points = [[5, 6, 7], [20, 30, 40], [25, 10, 12]]
        image[tuple(np.array(points).T)] = 1
        self.viewer.add_image(image, name="image")

        widget = DetectionWidget()
        self._set_tiling(widget, tile=32, halo=8)

        # The only model gives the settings of a custom model.
        widget.checkpoint_param.setText("model.pt")
        with mock.patch.object(base_widget, "_load_custom_model", return_value=_models()[0]):
            widget.on_predict()
        detections = self.viewer.layers["custom"].data
        self.assertEqual(sorted(detections.astype(int).tolist()), sorted(points))

        # Each run reads the current tiling.
        widget.tiling_params["tile"]["z"].setValue(16)
        with mock.patch.object(base_widget, "_load_custom_model", return_value=_models()[0]), \
                mock.patch.object(detection_widget, "predict_with_halo",
                                  wraps=detection_widget.predict_with_halo) as predict:
            widget.on_predict()
        self.assertEqual(predict.call_args.kwargs["block_shape"], [16, 32, 32])


if __name__ == "__main__":
    unittest.main()
