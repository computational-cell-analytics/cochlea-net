"""Post-processing of segmentations: component labeling, tonotopic mapping, object measures, IHC morphology
and block extraction.
"""

from ..lazy_utils import lazy_exports

_EXPORTS = {
    "filter_segmentation": ".label_components",
}
__getattr__, __dir__ = lazy_exports(__name__, _EXPORTS)
