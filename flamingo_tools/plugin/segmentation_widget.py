import copy

import napari

from bioimage_cpp.filters import gaussian_smoothing
from torch_em.util.prediction import predict_with_halo
from torch_em.util.segmentation import watershed_from_center_and_boundary_distances
from napari.utils.notifications import show_info
from qtpy.QtWidgets import QWidget, QVBoxLayout, QPushButton, QLabel, QComboBox

from .base_widget import BaseWidget
from .utils import _load_custom_model, _available_devices, _get_current_tiling
from ..model_utils import (
    MODELS, get_model, get_device, get_default_tiling, get_default_segmentation_settings
)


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

        self.viewer = napari.current_viewer()
        layout = QVBoxLayout()
        self.tiling = {}

        # Create the image selection dropdown.
        self.image_selector_name = "Image data"
        self.image_selector_widget = self._create_layer_selector(self.image_selector_name, layer_type="Image")

        # Create buttons and widgets.
        self.predict_button = QPushButton("Run Segmentation")
        self.predict_button.clicked.connect(self.on_predict)
        self.model_selector_widget = self.load_model_widget()
        self.settings = self._create_settings_widget()

        # Add the widgets to the layout.
        layout.addWidget(self.image_selector_widget)
        layout.addWidget(self.model_selector_widget)
        layout.addWidget(self.settings)
        layout.addWidget(self.predict_button)

        self.setLayout(layout)

    def load_model_widget(self):
        model_widget = QWidget()
        title_label = QLabel("Select Model:")

        model_list = list(MODELS.keys())

        # Exclude the detection models.
        segmentation_models = ["SGN", "IHC", "SGN-lowres", "IHC-lowres"]
        model_list = [name for name in model_list if name in segmentation_models]

        models = ["- choose -"] + model_list
        self.model_selector = QComboBox()
        self.model_selector.addItems(models)
        # Create a layout and add the title label and combo box
        layout = QVBoxLayout()
        layout.addWidget(title_label)
        layout.addWidget(self.model_selector)

        # Set layout on the model widget
        model_widget.setLayout(layout)
        return model_widget

    def on_predict(self):
        # Get the model and postprocessing settings.
        model_type = self.model_selector.currentText()
        custom_model_path = self.checkpoint_param.text()
        if model_type == "- choose -" and custom_model_path is None:
            show_info("INFO: Please choose a model.")
            return

        device = get_device(self.device_dropdown.currentText())

        # Load the model. Override if user chose custom model
        if custom_model_path:
            model = _load_custom_model(custom_model_path, device)
            if model:
                show_info(f"INFO: Using custom model from path: {custom_model_path}")
                model_type = "custom"
            else:
                show_info(f"ERROR: Failed to load custom model from path: {custom_model_path}")
                return
        else:
            model = get_model(model_type, device)

        # Get the image data.
        image = self._get_layer_selector_data(self.image_selector_name)
        if image is None:
            show_info("INFO: Please choose an image.")
            return

        # Get the current tiling.
        self.tiling = _get_current_tiling(self.tiling, self.default_tiling, model_type)
        result = _run_segmentation(
            image, model=model, model_type=model_type, tiling=self.tiling, device=device, min_size=self.min_size,
            return_intermediates=self.return_intermediates,
        )
        if self.return_intermediates:
            segmentation, prediction = result
        else:
            segmentation, prediction = result, None

        _add_segmentation_layers(self.viewer, segmentation, model_type, prediction)
        show_info(f"INFO: Segmentation of {model_type} added to layers.")

    def _create_settings_widget(self):
        setting_values = QWidget()
        # setting_values.setToolTip(get_tooltip("embedding", "settings"))
        setting_values.setLayout(QVBoxLayout())

        # Create UI for the min-size parameter.
        self.min_size = 100
        self.min_size_menu, layout = self._add_int_param("min_size", self.min_size, 0, 10000)
        setting_values.layout().addLayout(layout)

        # Create UI for the device.
        device = "auto"
        device_options = ["auto"] + _available_devices()

        self.device_dropdown, layout = self._add_choice_param("device", device, device_options)
        setting_values.layout().addLayout(layout)

        # Create UI for the tile shape.
        self.default_tiling = get_default_tiling()
        self.tiling = copy.deepcopy(self.default_tiling)
        self.tiling["tile"]["x"], self.tiling["tile"]["y"], self.tiling["tile"]["z"], layout = self._add_shape_param(
            ("tile_x", "tile_y", "tile_z"),
            (self.default_tiling["tile"]["x"], self.default_tiling["tile"]["y"], self.default_tiling["tile"]["z"]),
            min_val=0, max_val=2048, step=16,
            # tooltip=get_tooltip("embedding", "tiling")
        )
        setting_values.layout().addLayout(layout)

        # Create UI for the halo.
        self.tiling["halo"]["x"], self.tiling["halo"]["y"], self.tiling["halo"]["z"], layout = self._add_shape_param(
            ("halo_x", "halo_y", "halo_z"),
            (self.default_tiling["halo"]["x"], self.default_tiling["halo"]["y"], self.default_tiling["halo"]["z"]),
            min_val=0, max_val=512,
        )
        setting_values.layout().addLayout(layout)

        self.checkpoint_param, layout = self._add_string_param(
            name="checkpoint", value="", title="Load Custom Model",
            placeholder="path/to/checkpoint.pt",
        )
        setting_values.layout().addLayout(layout)

        self.return_intermediates = False
        self.return_intermediates_checkbox = self._add_boolean_param(
            "return_intermediates", self.return_intermediates, title="Show intermediate outputs",
            tooltip="Add the model predictions as image layers.",
        )
        setting_values.layout().addWidget(self.return_intermediates_checkbox)

        settings = self._make_collapsible(widget=setting_values, title="Advanced Settings")
        return settings
