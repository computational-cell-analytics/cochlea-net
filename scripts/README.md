# Scripts

The `flamingo_tools.*` commands cover the processing pipeline: data conversion, segmentation, detection, component labeling, tonotopic mapping, SGN density and export.
See [the documentation](../doc/documentation.md) for these commands. The scripts in this folder cover training, evaluation, analysis and figures.

| Folder | Content |
|---|---|
| `analysis/` | Analysis tables: the main table of a cochlea, the SGN subtypes, edits of the central path and statistics of the training data, see [analysis](../doc/analysis.md). |
| `annotation/` | Tools for the correction of IHC and SGN annotations, see [README](annotation/README.md) and [annotation](../doc/annotation.md). |
| `baselines/` | Segmentation baselines (Cellpose, micro-sam, Stardist and others) and their evaluation, see [README](baselines/README.md). |
| `bioimageio/` | Export of the published models to BioImage.IO and a visual check of the published models. |
| `data_transfer/` | Transfers from and to the raw-data share and a check of n5 containers, see [data transfer](../doc/data_transfer.md). |
| `export_data/` | Export of image data and segmentations at given positions, see [export data](../doc/export_data.md). |
| `figures/` | The figures of the paper and of later analyses, see [paper figures](../doc/paper_figures.md). |
| `ihc_postprocessing/` | Evaluation of the IHC row correction and the IHC count, see [README](ihc_postprocessing/README.md). |
| `intensity_annotation/` | napari tools to set the marker thresholds of a stain. |
| `la-vision/` | The OTOF expression analysis of the LaVision data. |
| `measurements/` | Evaluation of marker and subtype annotations, synapse measurements and colocalization. |
| `prediction/` | U-Net prediction with custom block shapes, the watershed parameter search, the MoBIE import and a check of the input normalization. |
| `sgn_detection/` | SGN detection for low-resolution LaVision data. |
| `synapse_marker_detection/` | Training and export of the synapse detection model, see [synapse models](../doc/synapse_models.md). |
| `training/` | Training of the U-Nets and build of the training data sets, see [README](training/README.md). |
| `validation/` | Evaluation of the SGN, IHC and synapse models against the test annotations. |

## Troubleshooting an n5 input

If a prediction fails with `'Group' object has no attribute 'shape'`, the key points to a
directory without valid array metadata. This happens when a container was copied incompletely.
Check the container with:
```
python data_transfer/check_n5_container.py /path/to/volume.n5 -k setup0/timepoint0/s0
```
The script reports the structure, the chunk files that are truncated or absent, and whether the
installed readers can open the format at all. It exits non-zero when it finds a problem.
