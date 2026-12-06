"""Export image data, segmentations, synapse detections and tonotopic maps, e.g. for overview images.

Each export reads a volume at one or more lower resolutions and optionally crops it. It writes TIF files, a zarr
container (`export_lower_resolution` with `ome_zarr`) or CSV point tables (`export_synapses` with `points`).
Each export has two functions:
- a path function, e.g. `export_lower_resolution`, for a tif file or a zarr/n5 container, local or on S3.
- a cochlea function, e.g. `export_lower_resolution_cochlea`, for a channel of a cochlea in a MoBIE project.

The command line interface is `flamingo_tools.export_data`.
"""
from ..lazy_utils import lazy_exports

_EXPORTS = {
    "export_frequency": ".frequency", "export_frequency_cochlea": ".frequency",
    "export_lower_resolution": ".lower_resolution", "export_lower_resolution_cochlea": ".lower_resolution",
    "export_marker": ".marker", "export_marker_cochlea": ".marker",
    "export_subtypes": ".subtypes", "export_subtypes_cochlea": ".subtypes",
    "export_synapses": ".synapses", "export_synapses_cochlea": ".synapses",
}
__getattr__, __dir__ = lazy_exports(__name__, _EXPORTS)
# The package page lists the export functions, and pdoc documents no submodule of this package.
__all__ = list(_EXPORTS)
