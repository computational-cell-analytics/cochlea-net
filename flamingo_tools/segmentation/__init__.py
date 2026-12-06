"""This module implements the functionality to run instance segmentation and detection for large volumetric data.
"""

from ..lazy_utils import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(__name__, {
    "get_or_compute_best_params": ".gridsearch",
    "gridsearch_watershed_params": ".gridsearch",
    "run_unet_prediction": ".unet_prediction",
})
