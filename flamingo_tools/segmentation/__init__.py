"""This module implements the functionality to run instance segmentation and detection for large volumetric data.
"""

from ..lazy_utils import lazy_exports

_EXPORTS = {
    "animal_delta": ".gridsearch",
    "best_combination": ".gridsearch",
    "get_or_compute_best_params": ".gridsearch",
    "grid_edges": ".gridsearch",
    "gridsearch_table": ".gridsearch",
    "gridsearch_watershed_params": ".gridsearch",
    "leave_one_group_out": ".gridsearch",
    "load_gridsearch_results": ".gridsearch",
    "plateau": ".gridsearch",
    "read_sources": ".gridsearch",
    "scores_at": ".gridsearch",
    "search_setting": ".gridsearch",
    "select_combination": ".gridsearch",
    "source_delta": ".gridsearch",
    "run_unet_prediction": ".unet_prediction",
}
__getattr__, __dir__ = lazy_exports(__name__, _EXPORTS)
