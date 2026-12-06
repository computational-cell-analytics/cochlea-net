"""Post-processing of segmentations: component labeling, tonotopic mapping, object measures, IHC morphology
and block extraction.
"""

from ..lazy_utils import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(__name__, {
    "filter_segmentation": ".label_components",
})
