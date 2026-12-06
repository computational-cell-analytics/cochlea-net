"""Functionality for model training.
"""

from ..lazy_utils import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(__name__, {
    "get_3d_model": ".utils",
    "get_supervised_loader": ".utils",
    "mean_teacher_training": ".mean_teacher",
})
