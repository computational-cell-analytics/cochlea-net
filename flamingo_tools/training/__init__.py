"""Functionality for model training.
"""

from ..lazy_utils import lazy_exports

_EXPORTS = {
    "get_3d_model": ".utils",
    "get_supervised_loader": ".utils",
    "mean_teacher_training": ".mean_teacher",
}
__getattr__, __dir__ = lazy_exports(__name__, _EXPORTS)
