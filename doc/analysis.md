# Methods for the analysis of a segmented cochlea

This document shows the analysis of one segmented cochlea.

- Run the `python scripts/...` commands from the root of the repository.
- With `--s3`, a command reads the data from the S3 bucket. Paths such as `M_AMD_N162_L/tables/SGN_v2/default.tsv` are then relative to the bucket.
- Without `--s3`, give the local path, for example in a local MoBIE project.

## Labeling components

`flamingo_tools.label_components` finds the connected components of a segmentation table.
The labeling of SGN components usually needs no tuning:
```bash
flamingo_tools.label_components -i M_AMD_N162_L/tables/SGN_v2/default.tsv -o M_AMD_N162_L_v2.tsv --s3
```

- Add `--napari` to show the components in napari.
- Add `--cell_type ihc` for an IHC segmentation.

The labeling of IHC components often needs tuning of `--max_edge_distance` and `--min_component_length`.
The example below shows this iterative process.

### Example

Start with the default parameters and show the result in napari:
```bash
flamingo_tools.label_components --input M_AMD_N162_L/tables/IHC_v4b/default.tsv --napari --s3 -o M_AMD_N162_L_v4b.tsv --cell_type ihc
```
![Step1](img/component_label_ihc_01.png)
Most IHCs are segmented correctly, but there are gaps between the labeled components:
- The gap between component 2 (light blue) and component 3 (light violet) is small.
- The section between component 3 and component 4 (dark violet) is segmented, but it is not part of a connected component.

Increase `--max_edge_distance` (default 30 micrometer) to close these gaps.
A value of 50 or 70 micrometer usually gives a good result.

```bash
flamingo_tools.label_components --input M_AMD_N162_L/tables/IHC_v4b/default.tsv --napari --s3 -o M_AMD_N162_L_v4b.tsv --cell_type ihc --max_edge_distance 70 --force
```
![Step2](img/component_label_ihc_02.png)
The gap between component 2 and component 3 is closed.
Components 2, 3, and 4 and the section between components 3 and 4 are now one component.

Some IHC instances at the top and at the bottom of the main component are isolated. The white and grey overlay shows them.
These groups have too few IHCs for a connected component.
Decrease `--min_component_length` (default 50 instances) to include them.
The minimum value is 2. An estimate of the number of IHCs helps to keep the result clear.
```bash
flamingo_tools.label_components --input M_AMD_N162_L/tables/IHC_v4b/default.tsv --napari --s3 -o M_AMD_N162_L_v4b.tsv --cell_type ihc --max_edge_distance 70 --min_component_length 20 --force
```
![Step3](img/component_label_ihc_03.png)
The IHC spiral consists of components 1, 4, and 5.
Move the pointer over a component in napari to see its label.

Add the list of components with `-c` to show the number of IHCs.
The order of the components 4, 1, and 5 is not important here, but the tonotopic mapping needs the order of the components in the cochlea.
```bash
flamingo_tools.label_components --input M_AMD_N162_L/tables/IHC_v4b/default.tsv --s3 -o M_AMD_N162_L_v4b.tsv --cell_type ihc --max_edge_distance 70 --min_component_length 20 -c 4 1 5 --force
```
Output in the terminal:
```
Total IHCs: 926
Component 4 has 21 instances.
Component 1 has 511 instances.
Component 5 has 21 instances.
Custom component(s) have 553 IHCs.
```
The selected components can contain other structures than IHCs.
Examine the components in MoBIE to make sure that they contain only IHCs.

### IHC row correction

`correct_ihc_row` in `flamingo_tools.postprocessing.ihc_morphology` corrects the instances of an IHC row in a
segmentation volume. It uses the morphology of the row: each IHC has a tip at both ends of its long axis, and the
IHCs sit side by side along the row. The function merges the parts of one cell, splits merged cells at the neck
between them and removes protrusions.

- The function works on a crop or a window of the segmentation, not on a whole cochlea.
- There is no command line interface.
- The function needs the central path of the row in pixels, in (z, y, x) order, in the frame of the window.
- The label ids of the window must be consecutive.

The example takes the path of a refined IHC row. `table` is a segmentation table with component labels, for
example the output of `flamingo_tools.label_components`. `components` lists the row components in the order of
the cochlea. `refine_ihc_row` links one path per component in this order and returns the path in micrometer, in
(x, y, z) order, sampled at 1 micrometer. One path through the union of the components can miss a part of a row
with gaps. `window` holds the segmentation in a box that starts at `start` (pixels, (z, y, x) order).
```python
import numpy as np
from skimage.segmentation import relabel_sequential
from flamingo_tools.postprocessing.ihc_morphology import correct_ihc_row, ihc_row_reference
from flamingo_tools.postprocessing.label_components import refine_ihc_row

voxel_size = 0.38
table, path, _ = refine_ihc_row(table, components, min_size=5000, max_path_deviation=15.0, merge_components=True)
row_ids = table.loc[table["component_labels"] == 1, "label_id"].values
window = relabel_sequential(np.where(np.isin(window, row_ids), window, 0))[0]
path = path[:, ::-1] / voxel_size - start
reference = ihc_row_reference([window], path, voxel_size)
labels, report, tips = correct_ihc_row(window, path, reference, voxel_size)
```
If another turn of the row passes near the window, use only the part of the path at the window. The evaluation
scripts keep 60 micrometer of the path beyond the row cells of the window.

`report` has one row per input instance with its class and its action (keep, merge, split, repartition or
remove). The column `review` marks the instances to check. The
[IHC post-processing documentation](ihc_postprocessing.md) shows the analysis behind the defaults, and how the
evaluation scripts cut the windows.

### IHC row quality

`ihc_row_quality` in `flamingo_tools.postprocessing.ihc_quality` estimates the segmentation errors of an IHC row
from its tables, without the image or the segmentation. It compares each row instance with its neighbours along the
row path (`linked_row_path`):
- a large or a small instance is a merge or a fragment;
- a gap between two row instances counts the cells that fit in it as missed;
- an instance near the row but outside the row components is an extra instance;
- with the ellipsoid table, a short, round or tilted instance gets the class 'shape'.

The function returns one row per instance with its class, and one row per window along the path with the error
counts. Cells that are missing at the ends of the row are not found.

`find_crop_centers_quality` finds crops for new training data. A crop is centered on a row instance. It is a
candidate if 15-50% of its row instances are merged, fragment or shape instances, if it holds at least 15 row
instances, and if its gaps miss at most 2 cells. So the crops show a moderate number of suspected errors: not a
correct part of the row, not a part with mostly wrong instances, and not a large gap. The crops with the most
flagged instances come first, and they do not overlap each other or the existing crops.

The ellipsoid table comes from the feature set 'ellipsoid' of the object measures (30-70 s per cochlea from S3):
```python
import pandas as pd
from flamingo_tools.postprocessing.measurements import compute_object_measures
from flamingo_tools.postprocessing.ihc_quality import find_crop_centers_quality, ihc_row_quality
from flamingo_tools.s3_utils import default_table_path, read_table

cochlea, segmentation, components = "M_AMD_000126_L", "IHC_v11", [1]
table_path = default_table_path(cochlea, segmentation, s3=True)
seg_path = f"{cochlea}/images/ome-zarr/{segmentation}.ome.zarr"
compute_object_measures(seg_path, seg_path, table_path, "ellipsoids.tsv", image_key="s0", segmentation_key="s0",
                        feature_set="ellipsoid", component_list=components, s3=True)
objects, windows = ihc_row_quality(read_table(table_path, s3=True), components,
                                   pd.read_csv("ellipsoids.tsv", sep="\t"))
# The crop size is in micrometer, in (x, y, z) order.
crops = find_crop_centers_quality(objects, n_crops=6, crop_size=(97.28, 194.56, 194.56))
```
`scripts/ihc_postprocessing/row_quality.py` at the tag `ihc-count-postprocessing-record` validates the measure on the annotated
training crops, and it extracts the crops of `find_crop_centers_quality` with an issue table for
`flamingo_tools.correct_annotation` (section 12 of the README of that folder, at the same tag).

## Tonotopic mapping

`flamingo_tools.tonotopic_mapping` assigns a frequency to each instance of a segmentation table.
The frequency comes from the Greenwood function, and its parameters are different for mouse and gerbil.
Set the animal with `--animal` (`mouse` or `gerbil`, default `mouse`).
If the segmentation has more than one connected component, give the components with `-c` in their order in the cochlea.
```bash
flamingo_tools.tonotopic_mapping -i M_AMD_N162_L_v4b.tsv --cell_type ihc --animal mouse -c 4 1 5
```
The input is the table from the component labeling.
The command adds new columns and does not change the existing columns.
Without `-o`, the command overwrites the input table.

`--path_method` selects the method that finds the central path through the segmentation:
- `edt_refined` is the default for SGNs. It moves the path to the center of the cross-sections of Rosenthal's canal.
- `graph` is the default for IHCs. It follows the row of cells.
- `edt` is the method of the CochleaNet paper. Use it to reproduce the mapping of the paper.

Across the local cochleae, the `edt_refined` path is 3 % shorter than the `edt` path (median).
For single cochleae, the difference is between 8 % shorter and 37 % longer.
Thus the run length and the frequency are different for the two methods.
Map all cochleae of a cohort with the same method. Do not mix the results of the two methods in one analysis.

The run length of an IHC segmentation with more than one component has changed.
The command now measures each component of the component list over its full length.
Before, it measured only the section between the nodes that connect a component to its neighbors.
This gave a run length that was too short, in one case by a factor of two.

## Intensity annotation

The analysis of optogenetic therapy and of SGN subtypes uses the intensity of stains in each SGN instance.
The evaluation uses the full cochlea, but manual thresholds on subvolumes are sufficient.
The thresholds of the subvolumes apply to the full cochlea.
The process has four steps:

1) Extract equidistant crops along the segmentation.
2) Calculate the object measures of the stains for each instance of the segmentation.
3) Threshold the crops manually to classify the instances as positive or negative.
4) Apply the thresholds to the full cochlea.

### 1 - Extraction of regions of interest (ROI) blocks

The blocks give the thresholds for positive and negative instances.

Create a JSON file with the parameters of the block extraction:
```bash
flamingo_tools.json_extract_blocks -o M_AMD_N162_L.json -d M_AMD_N162_L -i PV SGN_v2 --cell_type sgn -c 1 -n 6 --roi_halo 256 256 64 -s SGN_v2
```
Find the crop centers and extract the blocks with this JSON file:
```bash
# data on the S3 bucket
flamingo_tools.extract_blocks --json_info M_AMD_N162_L.json --find_centers -o <output_dir> --s3
# data in a local MoBIE project
flamingo_tools.extract_blocks --json_info M_AMD_N162_L.json --find_centers -o <output_dir> --mobie_dir <mobie_project_dir>
```
`--find_centers` finds coordinates at equal distances along the center of Rosenthal's canal (SGN) or along the IHC segmentation.
It writes the coordinates as `crop_centers` into the JSON file and replaces the crop centers that the file has.
An entry with crop centers must have an `n_blocks` equal to their number, because other crop centers were set by hand.
Otherwise the command stops before it changes the file.
Then the command extracts one block for each crop center and image channel of the JSON file.

#### Step-by-Step
You can also do the two parts one after the other.
Without `-o`, the command only writes the crop centers into the JSON file:
```bash
flamingo_tools.extract_blocks --json_info M_AMD_N162_L.json --find_centers --s3
```
Without `--find_centers`, the command only extracts the blocks at the crop centers of the JSON file:
```bash
flamingo_tools.extract_blocks --json_info M_AMD_N162_L.json -o <output_dir> --s3
```
To extract one block, give the image data and the center coordinate in micrometer:
```bash
flamingo_tools.extract_blocks --input M_AMD_N162_L/images/ome-zarr/SGN_v2.ome.zarr -o crop.tif -c x y z --s3
```

### 2 - Calculation of object measures

Calculate the intensity of the stain in each SGN instance before the thresholding in napari.
`flamingo_tools.object_measures` accepts the JSON file of the block extraction as input.
The location of the output depends on the arguments:
- With `--mobie_dir`, the command writes the tables into the local MoBIE project, as `<mobie_project>/<cochlea>/tables/<seg_name>/<stain>_<seg_name>_object-measures.tsv`.
- With an output directory `-o`, the command writes `<cochlea>_<stain>_<seg_name>_object-measures.tsv` into this directory.
- Without `--json_info`, give one output file for each image path with `-o`.

```bash
# write the tables into the local MoBIE project
flamingo_tools.object_measures --mobie_dir <mobie_dir> --json_info M_AMD_N162_L.json

# read the data from the S3 bucket and write the tables into an output directory
flamingo_tools.object_measures -o <output_dir> --json_info M_AMD_N162_L.json --s3

# calculate the PV object measures without a JSON file
flamingo_tools.object_measures -o M-AMD-N162-L_PV_SGN-v2_object-measures.tsv \
    -i M_AMD_N162_L/images/ome-zarr/PV.ome.zarr \
    --seg_table M_AMD_N162_L/tables/SGN_v2/default.tsv \
    --seg_path M_AMD_N162_L/images/ome-zarr/SGN_v2.ome.zarr \
    --s3
```

Without `--json_info`, the command measures the instances of component 1, or of the components of `-c`.
`--all_instances` measures every instance of the table. Select the components later with the column `component_labels` of the table.

`--bg_mask` calculates the object measures with a background mask.
A parameter file can also enable the background mask with `"use_bg_mask": "yes"` in its `object_measures` section.
The command calculates the background mask on the fly and does not save it, unless `--bg_cache_paths` gives a location:
- With `--json_info`, a directory receives one mask for each image channel.
- Explicit paths need one path for each image channel. Without `--json_info`, give one path for each image path.

The next run then uses the saved masks again.

The command reads the image through a cache of up to 1 GiB of decompressed chunks, and the segmentation through a cache of up to 0.5 GiB.
Each thread also holds about 0.5 GiB for the background sphere of its object, so a job needs about 1.5 to 2.5 GiB more memory.
The caches make the measures faster, because neighbouring objects read mostly the same chunks.

The background sphere is centered on the object, also at the border of the volume.
A block of the background mask starts at a multiple of the scale factor.
Tables that `--bg_mask` calculated before this change differ slightly:
- The sphere was offset by 1 voxel. At the border of the volume, its center was the center of the clipped box.
- The mask was offset by half a block.
- For voxels that are not cubes, the sphere used the y voxel size on all axes. This does not change tables with cubic voxels, such as all tables with 0.38 µm voxels.

The parameter file gives the paths of the images, the segmentation, and the table.
Use `-i`, `--seg_path` and `--seg_table` only to override these paths. Then give one image path for each channel.
The parameter file in this example enables the background mask:
```bash
flamingo_tools.object_measures \
    --json_info reproducibility/processing/M_LR_000144_L_SGN.json \
    --bg_cache_paths bg_masks \
    -o . --s3
```


#### 2a - For subtype analysis
Use the script `scripts/measurements/sgn_subtype_ratio.py` to calculate the ratio of subtype stains to a reference stain, for example the ratio of Calb1 and Ntng1 to PV.
Before you run the script, add the parameters of the cochlea to `flamingo_tools/postprocessing/sgn_subtype_utils.py`.
This makes the process reproducible.

### 3 - Manual intensity thresholding
The annotation needs these crops:
- GFP: the crops of PV, GFP, and SGN.
- Alphatag: the crops of Vglut3, Alphatag, IHC, and optionally Otof.

The names of the crop files must have the format `<cochlea>_crop_xxx-yyy-zzz_<image_channel>.tif`.
Start the annotation tool in napari with the common prefix `<cochlea>_crop_xxx-yyy-zzz` of all crops.
The tool selects the GFP or the Alphatag scenario from the stain files with this prefix.

`--meas_table` is the directory with the object-measures tables of the channels, for example `<mobie_project>/<cochlea>/tables/<seg_name>`.
The tool finds the table of each channel by its file name prefix, for example `Alphatag_IHC-v11_object-measures-bg-mask.tsv` or `Otof_IHC-v11_object-measures-bg-mask.tsv`.
```bash
python scripts/intensity_annotation/intensity_annotation.py --meas_table <object_measures_dir> --prefix <common_prefix>
```
In the Alphatag scenario, the thresholding has two steps:
1) Threshold the Alphatag expression.
2) If the Otof crop is present, select Otof in the channel selection box at the top right of the napari window. Then threshold Otof.

The histogram, the threshold slider, and the visible image layer follow the selected channel.

For each crop and channel, the analysis needs two segmentations. Each segmentation divides the instances into two groups with a threshold:
1) The first segmentation separates the clearly negative instances from all instances that can be positive.
Its name is `<cochlea>_crop_<crop-coords>_<stain>_allWeakPositiveIncluded_<suffix>.tif`.
2) The second segmentation separates the clearly positive instances from all instances that can be negative.
Its name is `<cochlea>_crop_<crop-coords>_<stain>_allNegativeExcluded_<suffix>.tif`.

Note: You can select the suffix freely. The other parts of the name are necessary.

The next step calculates the threshold as a mean value between the two groups: the clearly negative and the clearly positive instances.

### 4 - Analysing the marker annotation
Put the thresholding files of one annotator into one directory.
Give this directory with the argument `-a, --annotation_dirs`.
If more than one annotator annotated the same crops, give one directory for each annotator.
The script searches all directories for the annotations of the given cochleae.
An annotator does not have to annotate every crop.
The script writes a summary of the intensities of all crops and annotators to `<cochlea>_<stain>_<seg_name>_annotations.tsv`.

```bash
python scripts/measurements/eval_marker_annotations.py -c M_LR_000143_L \
    -o <output_dir> -t <threshold_dir> \
    -a <annotation_dir>/Results{LR,AMD,EK} \
    --seg_name SGN_v2 --marker_name GFP --s3
```
This command is equal to the command above, but it gives the input paths explicitly:
```bash
python scripts/measurements/eval_marker_annotations.py -c M_LR_000143_L \
    -o <output_dir> -t <threshold_dir> \
    -a <annotation_dir>/Results{LR,AMD,EK} \
    --seg_data M_LR_000143_L/images/ome-zarr/SGN_v2.ome.zarr \
    --seg_table M_LR_000143_L/tables/SGN_v2/default.tsv \
    --meas_table M_LR_000143_L/tables/SGN_v2/GFP_SGN-v2_object-measures.tsv \
    --seg_name SGN_v2 --marker_name GFP --s3
```
The script can also read local data.
If the paths have the structure of the previous command, `--mobie_dir` is sufficient:
```bash
python scripts/measurements/eval_marker_annotations.py -c M_LR_000143_L \
    -o <output_dir> -t <threshold_dir> \
    -a <annotation_dir>/Results{LR,AMD,EK} \
    --mobie_dir <local_mobie_dir> \
    --seg_name SGN_v2 --marker_name GFP
```
Without an output directory, the script writes the table to `<mobie_project>/<cochlea>/tables/<seg_name>/<marker_name>_<seg_name>.tsv`.

`--column` selects the column of the measurement table for the threshold.
`--bg_mask` reads the object measures that use a background mask.
The threshold rule does not change: the threshold is the value between the clearly positive and the clearly negative population, measured on the selected column.

`-t, --threshold_save_dir` saves the thresholds as `<cochlea>_<stain>_<seg_name>.json`.
For each crop, this file contains:
- `median_intensity`: the threshold averaged over all annotators.
- `annotator_intensities`: the threshold of each annotator.

The annotator name is the name of the annotation directory, for example `ResultsAMD`.

#### Variability between annotators
`--variance` evaluates how much the marker assignment depends on the annotator.
The script applies the thresholds of each annotator to the full cochlea. This gives one scenario for each annotator.
The script compares these scenarios with each other and with the `median` scenario.
The `median` scenario uses the thresholds averaged over all annotators.
If an annotator has no threshold for a crop, the scenario of this annotator does not include the crop.

The script saves the result as `<cochlea>_<stain>_<seg_name>_variance.json` in the threshold directory.
Without a threshold directory, the script uses the output directory.
The file contains:
- the percentage of positive and negative instances for each scenario,
- the variance of these percentages over all annotators,
- the values for each crop.

### 4a - Subtype analysis
The subtype analysis works like the marker annotation:
```bash
python scripts/measurements/eval_subtype_annotations.py -c M_LR_N152_L \
    -o <output_dir> -t <threshold_dir> \
    -a <annotation_dir>/Results{LR,AMD,EK} \
    --s3
```
The script processes the cochlea for each subtype stain in the `COCHLEAE` dictionary of `flamingo_tools/postprocessing/sgn_subtype_utils.py`.
`--variance` writes one threshold variance file for each stain, `<cochlea>_<stain>_<seg_name>_variance.json`.
The file has the same format as the file of the marker annotation.

A custom threshold in `CUSTOM_THRESHOLDS` can override the annotations of a stain.
The `median` scenario then still uses the annotated thresholds, so that the comparison stays between the annotators.
The item `custom_thresholds` records this case.

#### Variability of the subtypes
A pair of stains gives a subtype, see `STAIN_TO_TYPE` in `flamingo_tools/postprocessing/sgn_subtype_utils.py`.
To evaluate the variability of the subtypes, give the directory with the threshold variance files to `scripts/analysis/assign_subtypes.py`:
```bash
python scripts/analysis/assign_subtypes.py -c M_LR_N152_L -o <output_dir> --variance <variance_dir>
```
The script searches the directory for the default file name of each subtype stain of the cochlea.
For the files that it finds, the script applies the thresholds of each annotator to the full cochlea again.
Then it assigns the subtypes for this annotator only.

The script saves the result as `<cochlea>_subtypes_variance.json`. The file contains:
- the number and the percentage of instances for each subtype and annotator,
- the variance of the percentages over all annotators,
- the difference to the `median` scenario.

An annotator must annotate all stains of a pair. The script skips other annotators and shows a warning.


### 4b - Regenerating the OTOF marker labels
The per-crop thresholds of the four cochleae `M_AMD_OTOF27_L`, `M_AMD_OTOF27_R`, `M_AMD_OTOF28_L` and `M_AMD_OTOF28_R` are stored.
Thus the script can regenerate their marker labels without the annotation files.
The script `scripts/measurements/regenerate_otof_MAMDOTOF27_28_thresholds.py` contains two threshold sets and applies one of them.
Both sets threshold the `mean` of the object measures, but of different tables.

| set | argument | table |
|---|---|---|
| annotator | `--local_annotator` | `Otof_IHC-v11_object-measures-bg-mask.tsv` |
| optimal | `--local_optimal` | `Otof_IHC-v11_object-measures.tsv` |

The annotator set uses the value between the clearly positive and the clearly negative population of each crop, averaged over both annotators.
`get_crop_parameters` applies the same rule to an annotated crop.
Thus each value of this set comes from the annotations, and this set is the reference.

The optimal set comes from a leave-one-instance-out sweep on the plain `mean`, with a weight of three for each positive instance.
This set agrees slightly better with the annotated calls, but it does not come from a rule that you can apply by hand.

```bash
python scripts/measurements/regenerate_otof_MAMDOTOF27_28_thresholds.py \
    --local_annotator --s3 -o <output_dir>
```
The fraction of positive IHCs:

| cochlea | annotator | optimal |
|---|---|---|
| M_AMD_OTOF27_L | 16.34 % | 17.10 % |
| M_AMD_OTOF27_R | 0.00 % | 0.00 % |
| M_AMD_OTOF28_L | 33.99 % | 37.92 % |
| M_AMD_OTOF28_R | 17.61 % | 17.92 % |

The assignment uses the same principle as step 4:
- The script maps each crop center to the `length_fraction` of the cochlea.
- Each crop sets the threshold of a band. The band ends at the middle of the distance to the neighbor crop.

The mapping uses only the instances of the connected components.
An instance outside of these components has the placeholder length fraction 0. This value would move the crop positions toward the start of the cochlea.
Thus the segmentation table must have the columns `component_labels` and `length_fraction`.
The component labeling and the tonotopic mapping add these columns.
An instance with a `length_fraction` of exactly 0 or 1 is between the bands and stays unassigned. This applies to a few instances in each cochlea.

`M_AMD_OTOF27_R` is an untreated control.
The thresholds of its crops are above all measured values, so the full cochlea is negative.
The same applies to the crop `0397-0162-0613` of `M_AMD_OTOF28_R`.

For each cochlea, the script writes:
- `<cochlea>_Otof_IHC-v11.tsv` with the assignment in the column `marker_labels`,
- a JSON file with the thresholds and the counts for each band,
- a plot of the `mean` over the length fraction, with one threshold line for each band.

The labels are 1 for a positive instance and 2 for a negative instance.
An instance outside the components or without an object measure has the label 0.

Note on the object measures: a table that `--bg_mask` calculated before the fix of `_normalize_background` is not correct.
Its median has no background subtraction.
Each other statistic has the subtraction of its own background statistic, not of one background level.
Calculate such a table again before you threshold it.

### Example for standard output table

Limit the segmentation table to the instances of specific components to make the analysis easier.
These are one component, or more than one component if the cochlea is broken.
Keep the other entries, because they can be necessary for a later analysis.
For this reason, `scripts/analysis/create_main_table.py` creates a separate table with the main parameters.
It uses the `default.tsv` segmentation table and the object measures.

#### Changes for the main table
The main table:
- adds the column `volume[µm³]`, which is the column `n_pixels` multiplied by the voxel volume.
- renames the column `offset` of the segmentation table to `dist_from_center[µm]` for SGNs. This column contains the distance from the center to Rosenthal's canal.
- includes the mean intensity in each cell, if you give a table with object measures.

The calculation of the background-subtracted mean intensity takes a long time.
Test the script without it first.

#### Not yet included
The main table does not include the columns of the colocalization thresholding.
The scripts `scripts/measurements/eval_marker_annotations.py` and `scripts/measurements/eval_subtype_annotations.py` add these columns separately (see above):
- `marker_labels` for GFP and rbOtof,
- `marker_<stain>` for the subtypes,
- `subtype_label` for the subtype analysis.

#### Example
These commands process the cochlea `M_LR_000153_L` of the publication:

```bash
# label components
flamingo_tools.label_components -i MLR153L_default.tsv -o MLR153L_labeled.tsv --cell_type sgn -c 1 2 3

# tonotopic mapping
flamingo_tools.tonotopic_mapping -i MLR153L_labeled.tsv -o MLR153L_tonotopic.tsv --cell_type sgn -c 1 2 3 --animal mouse

# create a JSON file as input for the next steps
flamingo_tools.json_extract_blocks -o M_LR_000153_L.json -d M_LR_000153_L -i PV CR GFP SGN_v2 --cell_type sgn -c 1 2 3 -n 6 --roi_halo 256 256 64 -s SGN_v2

# object measures without a background mask
flamingo_tools.object_measures -o . --json_info M_LR_000153_L.json --s3

# object measures with a background mask
flamingo_tools.object_measures -o . --json_info M_LR_000153_L.json --s3 --bg_mask

# explicit paths for one stain (PV) with a background mask
flamingo_tools.object_measures -o M-LR-000153-L_PV_SGN-v2_object-measures-bg-mask.tsv --image_paths M_LR_000153_L/images/ome-zarr/PV.ome.zarr --seg_table M_LR_000153_L/tables/SGN_v2/default.tsv --seg_path M_LR_000153_L/images/ome-zarr/SGN_v2.ome.zarr -c 1 2 3 --bg_mask --s3

# main table with object measures
python scripts/analysis/create_main_table.py --input MLR153L_tonotopic.tsv \
    --json_info M_LR_000153_L.json \
    --meas_tables M-LR-000153-L_GFP_SGN-v2_object-measures-bg-mask.tsv M-LR-000153-L_PV_SGN-v2_object-measures.tsv M-LR-000153-L_GFP_SGN-v2_object-measures.tsv M-LR-000153-L_CR_SGN-v2_object-measures.tsv \
    --output MLR153L_filtered.tsv
```

## Synapse colocalization

`scripts/measurements/synapse_colocalization.py` compares the synapses of a co-stain with the synapses of a reference stain.
The co-stain is the test stain, for example Homer1, Bsn, or RibA. The reference stain is usually CtBP2.
The input tables are the synapse detections that are mapped to the IHCs, with the coordinates `x`, `y`, `z` in micrometer and the column `matched_ihc`.
The script matches the synapses one to one. `--max_dist` sets the maximum distance of a match (default 2 micrometer).

The test stain takes the role of the detections and the reference stain takes the role of the ground truth:
- `recall` is the fraction of reference synapses with a test partner.
- `precision` is the fraction of test synapses with a reference partner.
- `accuracy` is TP / (TP + FP + FN), because point matching has no true negatives.

Give `--ihc_table` to use only the synapses of valid IHCs.
`-c` selects the valid IHCs by their value in `--ihc_column` (default `component_labels`).
Without `--ihc_table`, the script uses all synapses, also the synapses of instances outside the IHC components.

### Example

The cochlea `M_AMD_000117_L` has the stains CtBP2 and Homer1.
The IHC_v11 table on the bucket has the component labels of the `IHC_v11` entry of `reproducibility/processing/M_AMD_000117_L_IHC.json`, and the valid IHCs are component 1.
All three tables are on the bucket, so give the bucket paths and `--s3`:
```bash
python scripts/measurements/synapse_colocalization.py \
    -r M_AMD_000117_L/tables/synapse_v3_ihc_v11/default.tsv \
    -t M_AMD_000117_L/tables/Homer1_synapse_v3_ihc_v11/default.tsv \
    --ihc_table M_AMD_000117_L/tables/IHC_v11/default.tsv -c 1 \
    -o M_AMD_000117_L_Homer1_colocalization.json \
    --ihc_counts M_AMD_000117_L_Homer1_ihc_counts.tsv --s3
```
The script writes the result to the JSON file and to the terminal:
```
"n_synapses_reference": 7675,
"n_synapses_test": 14695,
"n_ihcs": 583,
"n_ihcs_reference": 510,
"n_ihcs_test": 551,
"n_ihcs_shared": 510,
"tp": 7150,
"fp": 7545,
"fn": 525,
"precision": 0.487,
"recall": 0.932,
"f1-score": 0.639,
"accuracy": 0.47
```
93 % of the CtBP2 synapses have a Homer1 partner, but only 49 % of the Homer1 synapses have a CtBP2 partner.
- `n_ihcs` is the number of valid IHCs.
- `n_ihcs_reference` and `n_ihcs_test` are the numbers of IHCs with at least one synapse of the stain.
- `n_ihcs_shared` is the number of IHCs with synapses of both stains.

The table of `--ihc_counts` has one row for each valid IHC, also for an IHC without synapses.
Its columns are `label_id`, `n_reference`, `n_test`, and `n_matched`.
A matched pair counts for the IHC of its reference synapse.

### RibA and CTBP2 of M_LR_000215_R

The older tables of `M_LR_000215_R` mark the valid IHCs with the column `is_ihc`:
```bash
python scripts/measurements/synapse_colocalization.py \
    -r M_LR_000215_R/tables/CTBP2_synapse_v3_ihc_v4b/default.tsv \
    -t M_LR_000215_R/tables/RibA_synapse_v3_ihc_v4b/default.tsv \
    --ihc_table M_LR_000215_R/tables/IHC_v4b/default.tsv --ihc_column is_ihc -c 1 \
    -o M_LR_000215_R_RibA_colocalization.json --s3
```
The result has 486 valid IHCs, 6701 CTBP2 synapses, 3371 RibA synapses, and 3119 matched pairs.
Thus, 92.5 % of the RibA synapses and 46.5 % of the CTBP2 synapses colocalize.
The docstring of `fig_06d` in `scripts/figures/plot_fig6.py` (at the tag `1.0.0`) has the same numbers, but with the two stains swapped.

## Synapse intensity

`flamingo_tools.spot_intensity` measures the stain intensity at each spot of a synapse table.
The table needs the positions `x`, `y`, `z` in micrometer.
Give one or more image channels. Each channel adds the columns `<channel>_<measure>`.

The signal of a spot is the mean of the 3 x 3 x 3 voxels around the spot voxel.
`--signal_halo` sets the halo of this cube in voxels: 0 uses the spot voxel only, and 2 uses the 5 x 5 x 5 voxels.
The spot voxel is the detection position, a maximum of the detection heatmap.
It is not always the brightest voxel of the stain.

Each spot also has a core and a background shell.
Both are ellipsoids with (x, y, z) semi-axes in micrometer, because the spots are longer along z.
- The core has the semi-axes 0.8, 0.8, 1.0 µm (`--core_radius`).
- The shell lies between 2.5, 2.5, 3.0 µm and 4.5, 4.5, 5.0 µm (`--background_radii`).
- The shell leaves out the cores of the other spots of the same table, because synapses are dense.

These defaults come from `M_AMD_000117_L`, with 1550 CtBP2 and 2808 Homer1 spots in 30 blocks along the IHC row.
The core is the half width at half maximum of the median spot profile.
At the inner shell radius, the profile is within about 10 % of its plateau.
A change of the shell by 0.5 µm changes the median background by less than 4 %.

| Measure | Type | Definition |
|---|---|---|
| `signal` | absolute | Mean of the 3 x 3 x 3 voxels around the spot voxel (`--signal_halo`) |
| `mean` | absolute | Mean in the core |
| `integrated` | absolute | Sum of (intensity - background) in the core |
| `background` | absolute | Median in the shell |
| `noise` | absolute | 1.4826 x the median absolute deviation in the shell |
| `net_signal` | absolute | `signal` - `background` |
| `ratio` | relative | `signal` / `background` |
| `snr` | relative | (`signal` - `background`) / `noise` |
| `n_saturated` | quality | Voxels of the core or the signal cube at the maximum of the data type, for example 65535 |

The columns `nn_distance` (distance to the nearest other spot in µm), `n_core_voxels` and `n_background_voxels` do not depend on the channel.
`noise` is the noise of one voxel, also when `signal` is the mean of several voxels.
A spot with `n_saturated` > 0 has a clipped `signal`, `mean` and `integrated`.

The integrated intensity is the input for a later estimate of merged synapses.
Two synapses closer than the resolution give one spot with about twice the integrated intensity.

### Example

Measure the CtBP2 and the Homer1 spots of `M_AMD_000117_L` in both stains.
`--s3_table` and `--s3_images` read the spot table and the images from the bucket:
```bash
flamingo_tools.spot_intensity \
    -t M_AMD_000117_L/tables/synapse_v11_ihc_v11b/default.tsv --s3_table \
    -i M_AMD_000117_L/images/ome-zarr/CTBP2.ome.zarr M_AMD_000117_L/images/ome-zarr/Homer1.ome.zarr --s3_images \
    -o CTBP2_spots.tsv
flamingo_tools.spot_intensity \
    -t M_AMD_000117_L/tables/Homer1_synapse_v11_ihc_v11b/default.tsv --s3_table \
    -i M_AMD_000117_L/images/ome-zarr/CTBP2.ome.zarr M_AMD_000117_L/images/ome-zarr/Homer1.ome.zarr --s3_images \
    -o Homer1_spots.tsv
```
Each block of the image is read once, so a whole cochlea takes a few minutes.

Then compare the stains with `flamingo_tools.stain_comparison`.
The reference and the test stain have the same roles as in the synapse colocalization:
```bash
flamingo_tools.stain_comparison \
    -r CTBP2_spots.tsv -t Homer1_spots.tsv --reference_channel CTBP2 --test_channel Homer1 \
    --ihc_table M_AMD_000117_L/tables/IHC_v11b/default.tsv -c 1 --s3 -o <out-dir>
```
Compare each cochlea with its own valid IHCs.
For example, `M_AMD_N179_L` uses `IHC_v11b` with the components 1 to 5, and `M_AMD_N179_R` uses the components 1 to 4 (see `reproducibility/processing`).

The output folder holds:
- `<name>_matched.tsv` for each stain, with the columns `matched` and `partner_id`.
- `intensity_summary.tsv`, with the quantiles of each measure for all, matched and unmatched spots.
- `sweep.tsv`, with the counts and scores after a threshold on the test stain (`--sweep_measure`, default `snr`).
  Each threshold matches the remaining spots again.
  Spots without a value, for example at the end of the stack, are kept at every threshold. `n_missing` counts them.
- `summary.json`, with the matching scores, the medians and the fraction of saturated spots.
  It also records the names and the channels of the comparison.

### Spot-intensity tables on S3

`--id_column spot_id` writes only the spot id and the measures, without the positions.
This is the layout of an object-measures table.

The S3 spot-intensity tables use this layout.
They are in the table folder of the synapse source, next to `default.tsv`, with the name `<stain>_<source>_spot-intensity.tsv`.
The underscores of the source name become hyphens, for example `CTBP2_synapse-v3-ihc-v11_spot-intensity.tsv`.
`scripts/figures/data.py` (`get_synapse_table`) reads them.
For example, measure the synapses of `M_AMD_000126_L`:
```bash
flamingo_tools.spot_intensity \
    -t M_AMD_000126_L/tables/synapse_v3_ihc_v11/default.tsv --s3_table \
    -i M_AMD_000126_L/images/ome-zarr/CTBP2.ome.zarr --s3_images --id_column spot_id \
    -o CTBP2_synapse-v3-ihc-v11_spot-intensity.tsv
```

The background of a spot is local, so it differs from the background of the object measures of SGNs and IHCs.
There, the background is the median of the tissue outside the segmented cells within 75 µm of the object.
The shell of a spot leaves out only the cores of the detected spots.
In a dense synapse row, it also holds the stain of the IHC, undetected spots and the edges of neighboring spots.
Thus `net_signal` is a local contrast.

### Synapse intensity check

`scripts/figures/plot_mwfls.py` compares the synapse count of each cochlea with its CtBP2 spot intensity.
The check shows if a weak stain can explain a low synapse count.
It uses the synapses that count for an IHC: a synapse counts if it is at most 3 µm from its matched IHC.
The mean of a measure is the mean over these synapses of one cochlea.

Each check has two panels:
- The left panel shows the mean of one measure per cochlea, grouped by cohort.
- The right panel shows the mean number of synapses per IHC against the same mean, with the literature range.

There is one check per measure of the spot-intensity table.
In the axis titles, `bg` is the `background` of the spot, the median of its local shell.

| Output file | Measure | Axis title | Meaning |
|---|---|---|---|
| `synapse_intensity_check_net_signal` | `net_signal` = `signal` - `background` | Mean CtBP2 signal - bg (a.u.) | Local contrast in gray values. This is the synapse intensity of `plot_mwfls.py`. |
| `synapse_intensity_check_signal` | `signal` | Mean CtBP2 raw signal (a.u.) | Stain at the spot without a background correction. Compare it with `net_signal` to find if a difference comes from the spot or from the background. |
| `synapse_intensity_check_snr` | `snr` = (`signal` - `background`) / `noise` | Mean CtBP2 SNR | Contrast in units of the voxel noise of the shell. |
| `synapse_intensity_check_ratio` | `ratio` = `signal` / `background` | Mean CtBP2 signal / bg | Relative contrast. A value of 1 means no contrast. |

`sgn_intensity_check` and `ihc_intensity_check` use the PV and VGlut3 object measures with the background mask.
Their intensity is the median of the object minus the median of the regional background, see above.
Thus the synapse values are not comparable with the SGN and IHC values.

### Synapse model of the MWfLS panels

`--synapse_model` of `plot_mwfls.py` selects the synapse detections of the main panels:
- `v3` (default): the sources of `SYNAPSE_DICT`, `synapse_v3_ihc_v11` on `IHC_v11`.
- `v12`: the v12-ens detections `synapse_v12_ihc_v11b`. They count for the IHCs of `IHC_v11b`, so the IHC counts also come from `IHC_v11b`. The supplement then shows the v12 synapses as a third model generation.
- `v12_pp1`: `v12` on the post-processed IHC segmentation `IHC_v11b_pp1`, with the synapses `synapse_v12_ihc_v11b_pp1`. The post-processing corrects merged and split IHCs in the row, see [the IHC post-processing documentation](ihc_postprocessing.md#whole-cochleae-and-versioned-sources). The supplement shows the post-processed row and its synapses next to their base, with the tick label `+pp1`. The IHC accuracy is the score of the 12 IHC test planes. The synapse accuracy has no `+pp1` position, because the synapse test crops do not test the IHC post-processing.

`IHC_v11b` and `IHC_v11b_pp1` have VGlut3 object measures on S3.
Write the output to a separate folder, so that it does not replace the v3 panels:
```bash
python plot_mwfls.py -f <plots_synapse_v12> --synapse_model v12
python plot_mwfls.py -f <plots_ihc_pp1> --synapse_model v12_pp1
```

Each run without `--manuscript` also writes the 03b variants `_all_cochleae`.
They have no outlier, so every cochlea is part of the cohort mean.

### Manuscript panels

`--manuscript` plots only the panels of the manuscript draft and Table 3, see `MANUSCRIPT_OUTPUTS`.
Do not use it together with `--synapse_model`.
The main panels use the current models for both cohorts: `SGN_v3`, `IHC_v11b_pp1` and `synapse_v12_ihc_v11b_pp1`.
Thus the iDISCO+ cohort also uses `SGN_v3`, and not the `SGN_v2` of `SGN_VERSION`.
The supplement compares the CochleaNet models with the current models, see `MANUSCRIPT_MODELS`.
The tick labels are `published` and `adapted`, the names of the manuscript text, because the version names do not fit between the ticks.
The count panel rotates them by 45 degrees (`MANUSCRIPT_COUNT_TICK_ROTATION`), because they do not fit there horizontally.
The synapse accuracy of `adapted` is the score of v12-ens, because the synapse test crops do not test the IHC post-processing.
```bash
python plot_mwfls.py -f <plots_manuscript> --manuscript
```

### Synapse model comparison

`scripts/figures/plot_synapse_models.py` compares the synapses of v3, v11 and v12-ens on the whole MWfLS and iDISCO cochleae.
A whole cochlea has no ground truth, so the comparison shows differences and plausibility, not accuracy.
The reference model is v3 on `IHC_v11`, and the new model is v12-ens on `IHC_v11b`.
The new-spot SNR needs the CtBP2 spot-intensity tables of `synapse_v12_ihc_v11b` on S3.

| Output file | Content |
|---|---|
| `synapse_counts_by_model` | Synapses per IHC of each cochlea for v3, v11 and v12, with a gray line per cochlea. `_outlier` marks the cochleae of `OUTLIER_DICT`. |
| `synapse_coverage` | One axis per cochlea: the rolling mean of the synapses per IHC (11 IHCs) along the cochlea, v3 in gray and v12 in the cohort color. The ticks below 0 mark the IHCs without a synapse. A stretch of ticks of only v12 can be a missing part of the v12 prediction. |
| `synapse_overlap` | The share of the v3 synapses that v12 keeps, and the share of the v12 synapses without a v3 partner. The match is one to one, within 1 µm, over all detections of both tables. |
| `synapse_new_spot_snr` | The CtBP2 SNR of the v12 synapses with a v3 partner (gray) and without one (cohort color). The dashed line is SNR 3. |
| `synapse_model_comparison.tsv` | One row per cochlea with all values of the panels, the longest run of IHCs without a synapse, and its length fractions. |

```bash
python plot_synapse_models.py -f <plots_synapse_v12>
```

### IHC post-processing comparison

`scripts/figures/plot_ihc_postprocessing.py` compares the IHC rows and the synapses per IHC before and after the IHC post-processing pp1 on the whole MWfLS and iDISCO cochleae.
The base is `IHC_v11b` with the v12 synapses, and the post-processed row is `IHC_v11b_pp1` with the same v12 detections, matched again.
The CochleaNet models (`IHC_v11`, synapses v3) are the third generation of the count panel.
A whole cochlea has no ground truth, so the comparison shows differences and plausibility.
The accuracy on the IHC test planes is in `supp_01b` of `plot_mwfls.py --synapse_model v12_pp1`.

| Output file | Content |
|---|---|
| `ihc_pp1_counts_by_version` | IHC count of v11, v11b and `+pp1` (`IHC_v11b_pp1`) and synapses per IHC of v3, v12 and `+pp1` (`synapse_v12_ihc_v11b_pp1`), with a gray line per cochlea. The open symbols are the counts of the post-processing records: the row plus the gap cells, for v11b and `+pp1`. `_outlier` marks the cochleae of `OUTLIER_DICT`. |
| `ihc_pp1_size_classes` | The share of the row IHCs with the size of a merge (`merged`) and of a fragment (`fragment`), from `ihc_row_quality` with its default ranges and row path. |
| `ihc_pp1_synapse_spread` | The sample SD of the synapses per IHC, the share of IHCs without a synapse, and the share of IHCs with more than 2 times the median of the 21 nearest IHCs by length fraction. |
| `ihc_pp1_synapse_coverage` | One axis per cochlea: the rolling mean of the synapses per IHC (11 IHCs) along the cochlea, v11b in gray and v11b-pp1 in the cohort color, see `synapse_coverage`. |
| `ihc_pp1_corrections` | The action of the correction for each base row IHC (`changes.tsv`), and the share of the base row IHCs in doubtful windows (`windows.tsv`), with the number of doubtful windows. |
| `ihc_pp1_comparison.tsv` | One row per cochlea with all values of the panels and the counts of the records. |

The gap cells are model misses: they are in the count of a cochlea, but not in the denominator of the synapses per IHC.
The count panels of `plot_mwfls.py` use the row IHCs of every version.

```bash
python plot_ihc_postprocessing.py -f <plots_ihc_pp1>
```

## Synapse crops

`reproducibility/block_extraction` has crops for the stains CTBP2, Homer1 and Vglut3 and the IHC segmentation.
The crops are 256 voxels (97 µm) on each side.
- `M_AMD_N179_L_IHC_synapses.json` and `M_AMD_N179_R_IHC_synapses.json` have six crops each at equidistant positions along the IHC row, with `IHC_v11b` and the valid components of the cochlea.
- `M_AMD_000117_L_IHC_synapses.json` has six crops at equidistant positions along the IHC row of `IHC_v11`:
  ```bash
  flamingo_tools.json_extract_blocks -o M_AMD_000117_L_IHC_synapses.json -d M_AMD_000117_L \
      -i CTBP2 Homer1 Vglut3 IHC_v11 -s IHC_v11 --cell_type ihc -c 1 -n 6 --roi_halo 128 128 128
  flamingo_tools.extract_blocks --json_info M_AMD_000117_L_IHC_synapses.json --find_centers --s3
  ```
  The crop centers come from `IHC_v11`.
  The file crops `IHC_v11b` at these centers, so that the crops stay comparable with the earlier `IHC_v11` crops.
  Do not use `--find_centers` for this file.
- `M_AMD_000117_L_IHC_synapses_homer1-excess.json` has three crops at the IHCs with the most Homer1 spots without a CtBP2 partner.
  The crops come from the comparison of `synapse_v3_ihc_v11` and `Homer1_synapse_v3_ihc_v11`, and do not overlap.
  The file crops `IHC_v11b` at these centers.
  For new crops, add these options to the `stain_comparison` command above:
  ```bash
  --crop_json M_AMD_000117_L_IHC_synapses_homer1-excess.json --n_crops 3 --dataset_name M_AMD_000117_L \
  --image_channel CTBP2 Homer1 Vglut3 IHC_v11b --segmentation_channel IHC_v11b --roi_halo 128 128 128
  ```
  Keep the two files apart. `--find_centers` replaces the crop centers of every entry in a file.
- `M_AMD_000126_L_IHC_synapses.json` to `M_AMD_000137_R_IHC_synapses.json` (126, 127 and 137, left and right) have three crops each along the IHC row of `IHC_v11b`.
  The crops are at the length fractions 0.85 (base), 0.5 (mid) and 0.15 (apex), in this order, and hold CTBP2, Vglut3 and `IHC_v11b`, but not Homer1.
  The key `length_fraction` records the positions. No tool reads it.
  Do not use `--find_centers` for these files, because it replaces the crop centers.

Extract the crops with `flamingo_tools.extract_blocks`.
`--point_tables` also writes the spots of each crop as a napari points file (CSV), named after the table.
- A value with a path separator or a file extension is a local TSV file, for example a `<name>_matched.tsv` of `stain_comparison`.
- A plain name is a table of the MoBIE project, for example `synapse_v11_ihc_v11b`.
  Each entry uses the table `<cochlea>/tables/<name>/default.tsv` of its cochlea, from the S3 bucket with `--s3`, else from `--mobie_dir`.
  The table has all detections of the cochlea, also the detections at IHCs outside the valid components.
```bash
flamingo_tools.extract_blocks --json_info reproducibility/block_extraction/M_AMD_000117_L_IHC_synapses.json \
    -o <out-dir> --s3 --point_tables <comparison-dir>/CTBP2_spots_matched.tsv <comparison-dir>/Homer1_spots_matched.tsv \
    synapse_v11_ihc_v11b Homer1_synapse_v11_ihc_v11b
```
The columns `axis-0`, `axis-1`, `axis-2` are the ZYX position in voxels of the crop.
The other columns of the table, for example `matched` and `Homer1_snr`, become point properties in napari.
An existing crop is kept unless you give `-f`.
A crop at the border of the volume is clipped to the volume.

## Export of overview images

`flamingo_tools.export_data` exports the data and the results of the analysis at a lower resolution, for example as overview images.
For example, export the SGN segmentation with the marker labels of the intensity annotation, and the frequency of each SGN:
```bash
flamingo_tools.export_data marker -c G_EK_000049_R --channels SGN_v2 -o <output_folder> -s 3 --s3
flamingo_tools.export_data frequency -c G_EK_000049_R --segmentation SGN_v2 -o <output_folder> -s 3 --s3
```
See the [export documentation](export_data.md) for all exports and more examples.

## Upload the tables to the S3 bucket

Copy the tables of the analysis to the S3 bucket with `rclone`.
See [Data transfer from/to the S3 bucket](https://github.com/computational-cell-analytics/slurm-workflows/blob/main/doc/hpc_02_data_transfer.md#data-transfer-fromto-the-s3-bucket) in slurm-workflows for the setup of `rclone`.
```bash
# segmentation table with the component labels, see Labeling components
rclone --progress copyto M_AMD_N162_L_v2.tsv cochlea-lightsheet:cochlea-lightsheet/M_AMD_N162_L/tables/SGN_v2/default.tsv
# object measures: the name on the bucket has no cochlea prefix
rclone --progress copyto M-AMD-N162-L_PV_SGN-v2_object-measures.tsv cochlea-lightsheet:cochlea-lightsheet/M_AMD_N162_L/tables/SGN_v2/PV_SGN-v2_object-measures.tsv
```

**Upload a segmentation table only if you made it from the current table on the bucket. Otherwise, you delete the columns of a later analysis, for example `marker_labels`.**
