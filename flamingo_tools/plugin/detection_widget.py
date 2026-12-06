from skimage.feature import peak_local_max
from torch_em.util.prediction import predict_with_halo

from .base_widget import BaseWidget
from .reader import POINT_SIZE
from ..model_utils import get_default_detection_settings


def _run_detection(image, model, model_type, tiling, device, return_intermediates=False):
    block_shape = [tiling["tile"][ax] for ax in "zyx"]
    halo = [tiling["halo"][ax] for ax in "zyx"]
    prediction = predict_with_halo(
        image, model, gpu_ids=[device], block_shape=block_shape, halo=halo,
        tqdm_desc="Run prediction"
    )
    heatmap = prediction[0] if prediction.ndim == image.ndim + 1 else prediction
    settings = get_default_detection_settings(model_type)
    detections = peak_local_max(heatmap, min_distance=settings["min_distance"], threshold_abs=settings["threshold"])
    if return_intermediates:
        return detections, heatmap
    return detections


def _add_detection_layers(viewer, detections, model_type, heatmap=None):
    if heatmap is not None:
        viewer.add_image(heatmap, name=f"{model_type} heatmap")
    viewer.add_points(detections, name=model_type, size=POINT_SIZE)


class DetectionWidget(BaseWidget):
    def __init__(self):
        super().__init__()
        self._create_prediction_layout(
            "Detection", ["Synapses"], intermediates_tooltip="Add the synapse heatmap as an image layer.",
        )

    def _run_prediction(self, image, model, model_type, settings_model, tiling, device):
        result = _run_detection(
            image, model=model, model_type=settings_model, tiling=tiling, device=device,
            return_intermediates=self.return_intermediates,
        )
        detections, heatmap = result if self.return_intermediates else (result, None)
        _add_detection_layers(self.viewer, detections, model_type, heatmap)
