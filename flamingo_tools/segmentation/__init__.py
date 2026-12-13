"""This module implements the functionality to run instance segmentation and detection for large volumetric data.
"""

from ..lazy_utils import lazy_exports

_EXPORTS = {
    "best_combination": ".gridsearch",
    "get_or_compute_best_params": ".gridsearch",
    "grid_edges": ".gridsearch",
    "gridsearch_watershed_params": ".gridsearch",
    "load_gridsearch_results": ".gridsearch",
    "scores_at": ".gridsearch",
    "search_setting": ".gridsearch",
    "run_unet_prediction": ".unet_prediction",
}
__getattr__, __dir__ = lazy_exports(__name__, _EXPORTS)
