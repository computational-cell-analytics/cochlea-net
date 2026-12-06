from bioimage_cpp.filters import gaussian_smoothing
from torch_em.util.prediction import predict_with_halo
from torch_em.util.segmentation import watershed_from_center_and_boundary_distances

from .base_widget import BaseWidget
from ..model_utils import get_default_segmentation_settings


def _run_segmentation(image, model, model_type, tiling, device, min_size, return_intermediates=False):
    block_shape = [tiling["tile"][ax] for ax in "zyx"]
    halo = [tiling["halo"][ax] for ax in "zyx"]
    prediction = predict_with_halo(
        image, model, gpu_ids=[device], block_shape=block_shape, halo=halo,
        tqdm_desc="Run prediction"
    )
    # Smooth the center distances as prediction_impl does for run_segmentation.
    prediction[1] = gaussian_smoothing(prediction[1], sigma=2.0)
    settings = get_default_segmentation_settings(model_type)
    foreground_threshold = settings.pop("fg_threshold", 0.5)
    settings.pop("seg_class", None)
    settings = {name: 1.0 if val is None else val for name, val in settings.items()}
    foreground_map, center_distances, boundary_distances = prediction
    segmentation = watershed_from_center_and_boundary_distances(
        center_distances, boundary_distances, foreground_map,
        min_size=min_size, foreground_threshold=foreground_threshold,
        **settings,
    )
    if return_intermediates:
        return segmentation, prediction
    return segmentation


def _add_segmentation_layers(viewer, segmentation, model_type, prediction=None):
    if prediction is not None:
        foreground_map, center_distances, boundary_distances = prediction
        viewer.add_image(foreground_map, name=f"{model_type} foreground")
        viewer.add_image(center_distances, name=f"{model_type} center distances")
        viewer.add_image(boundary_distances, name=f"{model_type} boundary distances")
    viewer.add_labels(segmentation, name=model_type)


class SegmentationWidget(BaseWidget):
    def __init__(self):
        super().__init__()
        self._create_prediction_layout(
            "Segmentation", ["SGN", "IHC", "SGN-lowres", "IHC-lowres"],
            intermediates_tooltip="Add the model predictions as image layers.", min_size=100,
        )

    def _run_prediction(self, image, model, model_type, settings_model, tiling, device):
        result = _run_segmentation(
            image, model=model, model_type=settings_model, tiling=tiling, device=device, min_size=self.min_size,
            return_intermediates=self.return_intermediates,
        )
        segmentation, prediction = result if self.return_intermediates else (result, None)
        _add_segmentation_layers(self.viewer, segmentation, model_type, prediction)
