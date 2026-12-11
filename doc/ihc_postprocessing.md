# IHC row correction

IHC_v11 merges neighbouring IHCs and splits single IHCs into an upper and a lower part. Then the IHC count of a
row is wrong. `correct_ihc_row` in `flamingo_tools/postprocessing/ihc_morphology.py` corrects the instances of an
IHC row with the morphology of the IHCs. This page summarizes the analysis behind it: the data, the validation on
the training crops and the verification on the IHC test planes.

The full record of this analysis, its scripts and its result tables are at the tag
`ihc-count-postprocessing-record` (`scripts/ihc_postprocessing`, README sections 1-13). The
[analysis documentation](analysis.md#ihc-row-correction) shows how to call the correction. The last section
describes the correction of whole cochleae; [`scripts/ihc_postprocessing`](../scripts/ihc_postprocessing/README.md)
holds its scripts and results.

## The method

- Each IHC has a tip at both ends of its long axis, and the IHCs sit side by side along the row.
  `find_ihc_tips_path` finds the tips as peaks of the height profile along the smoothed row path. Each voxel
  moves along the local axis onto the central line (its foot point), so a leaning cell keeps both tips.
- `ihc_row_reference` estimates the typical IHC of a window from the cells with one top and one bottom tip.
- `correct_ihc_row` merges the parts of one cell, splits the other instances at the neck between their tip cells,
  and trims the protrusions of normal cells. It returns the corrected labels and a report with the class and the
  action of each input instance.
- The row path must follow the row. Use the path of `refine_ihc_row`: one path per row component, linked in the
  order of the component list. One path through the union of the components can miss a part of a row with gaps.

`correct_ihc_row` works on a window of a segmentation. `correct_ihc_cochlea` applies it to a whole row (see
"Whole cochleae and versioned sources").

## The data

The reference is the refined annotation of the IHC_v11 training crops (2026-11-02): 76 crops of 11 animals with
1140 complete IHCs. The test cochleae M_LR_000226/227 are excluded. The standard IHC (`results/standard_ihc.tsv`,
medians):

| species | crops | IHCs | volume (um^3) | semi-axes a / b / c (um) | length along the axis (um) | spacing (um) |
|---|---|---|---|---|---|---|
| gerbil | 32 | 200 | 2100 | 14.52 / 7.23 / 5.34 | 29.70 | 10.50 |
| mouse | 44 | 940 | 1826 | 14.14 / 6.70 / 5.01 | 28.09 | 8.77 |

The correction uses sizes and lengths relative to the typical IHC of the window. These relative features do not
depend on the position along the cochlea. The limits of `correct_ihc_row` are percentiles of these features.

## Results

Training crops (F1 at IoU 0.5; MAE is the mean absolute count error per crop, in cells; 95% CI from resampling
the animals). The synthetic inputs are made from the annotation, and the settings come from the other animals (out
of fold). The real inputs are the IHC_v11 output with the archived IHC row (`refined_5000`).

| input | species | crops | F1 before -> after | MAE before -> after |
|---|---|---|---|---|
| synthetic merges and splits, annotated path | gerbil | 32 | 0.689 -> 0.904 | 1.11 -> 0.67 |
| synthetic merges and splits, annotated path | mouse | 44 | 0.769 -> 0.935 | 1.64 -> 0.62 |
| all touching cells merged, S3 row path | mouse | 42 | 0.028 -> 0.765 | 23.57 -> 2.33 |
| real IHC_v11 output, IHC_v11 val crops | mouse | 5 | 0.853 -> 0.921 | 2.00 -> 0.60 |
| real IHC_v11 output, IHC_v11 train crops | mouse | 34 | 0.825 -> 0.926 | 1.97 -> 0.65 |
| real IHC_v11 output, all crops | gerbil | 9 | 0.934 -> 0.942 | 0.22 -> 0.44 |

IHC test planes of `scripts/validation/IHCs/run_evaluation.py` (12 planes, 320 points, matching tolerance 5 px):

| variant | TP | FP | FN | F1 | objects - points |
|---|---|---|---|---|---|
| published IHC_v11 rows | 263 | 19 | 57 | 0.874 | -38 |
| refined rows (`refined_5000`) | 263 | 16 | 57 | 0.878 | -41 |
| refined rows + `correct_ihc_row` | 268 | 16 | 52 | 0.887 | -36 |

## Findings

- On mouse crops with real IHC_v11 output, the correction reduces the absolute count error per crop by two thirds.
  On the IHC_v11 val crops, the change is -1.40 cells per crop [-2.00, -0.50].
- The summed count error is near zero before and after the correction, because too many and too few cells cancel
  over the crops. Report the count error per crop.
- Gerbil (one animal with IHC_v11 output): the F1 goes up a little, but the count does not improve. Without the
  correction, 7 of 9 gerbil crops already have the exact count.
- On the test planes, the correction splits 5 merges. 31 of the 52 missed points are model misses: no row object
  is near them. Post-processing cannot add these cells.
- The IHC_v11 train crop `M226L_Vglut3_0516-1274-1078` overlaps the test plane 226L z485. Its annotation labels
  only 3 of the 13 cells in the overlap, and the model misses 10 of them. This is a problem of the model
  evaluation, not of the post-processing.

## Limits and open items

- The boundaries between touching cells are not exact: at IoU 0.75, the F1 is much lower.
- The S3 row path is not at the cell centers. It costs up to 6 F1 points against the path through the annotated
  cells.
- The results of single crops are sensitive to small changes of the path. Compare variants with paired deltas over
  many crops.
- The module defaults come from all 76 crops, so the real-output evaluation is in sample for the settings. The
  synthetic validation is out of fold.
- The reference annotations have known defects (missing cells, cut tips, nucleus holes). A napari tool to fix them
  is the next step. After the fix, rerun the analysis.
- Open: `filter_ihc_by_path_deviation` measures the distance to the sparse nodes of the graph path, not to the
  path sampled at 1 um.

## Whole cochleae and versioned sources

`flamingo_tools/postprocessing/ihc_cochlea_correction.py` corrects the IHC row of a whole cochlea and writes the
result as a new segmentation source. The method `pp1` (method C1, 2026-12-08) has these parts:

- Windows (`plan_windows`): the position of a row instance is its anchor projected onto the 1 um row path. A window
  owns the instances whose position is in its core of 120 um. It holds the instances of the core and of a halo of
  30 um on both sides. The window box is the bounding box of these instances plus 5 um. The path of the window is
  the core and halo plus 60 um on both sides.
- Correction (`correct_window`): `correct_ihc_row` with the settings of the method file
  `reproducibility/postprocessing/pp1_method.json`. These are percentiles of the complete annotated cells of the
  set D, relative to the reference IHC of the window.
- Stitch (`stitch_windows`): only the voxels of the owned instances are written, so each voxel has one writer. New
  labels get ids above the base maximum. An output label stands for the base label that gives most of its voxels.
  If two windows decide differently about one label, the owner window decides.
- Reference report (`check_references`): a window is doubtful if its reference is unreliable (support below 5, no
  supported window within 300 um), or if its reference IHC is larger than 1.25 times the median of its 4
  neighbours. A check that replaced such references (C1r) made the F1 worse on D, so the report does not change
  the correction.
- Versioned source (`version_patches`, `write_label_patches`, `update_pyramid`, `version_table`): a removed row
  label keeps its voxels and its id, with component 0. Only the s0 chunks that change are written. The coarser
  levels are computed again where they sample a changed chunk, with the order 0 rule of `mobie.add_segmentation`
  (`downscale_indices`). The table measures the changed labels with the rules of the MoBIE table: the inclusive
  bounding box, and the centroid as the anchor, or the deepest voxel if the centroid is outside the label.
- Synapses: the version only relabels or removes base voxels. So the base synapse table holds every detection
  within 3 um of a version voxel, and a new match of this table (`map_and_filter_detections`) gives the synapses
  of the version.
- Count: the corrected row plus the gap cells between neighbours of one row component (`ihc_row_quality`). The gap
  cells are model misses. They are not in the denominator of the synapses per IHC, because the synapse detection
  misses the gaps too.

Results for IHC_v11b (F1 at IoU 0.5 on the annotated crops, mean over the animals with a 95% CI; the test planes
of `run_evaluation.py`):

| data | before | after C1 |
|---|---|---|
| D: 94 crops, 13 animals, settings of the other animals | 0.879 [0.825, 0.930] | 0.942 [0.919, 0.963] |
| V: 18 crops, 8 animals, settings of all D animals | 0.821 [0.730, 0.907] | 0.901 [0.834, 0.960] |
| T: 12 test planes, 320 points (key `v11b_pp1` of `IHC_3D.json`) | 0.884 | 0.891 |

- Most remaining errors on the test planes are model misses (29 of 49 missed points after C1). A post-processing
  cannot add these cells.
- In the 28 rows of the application, the count changes by a median +0.5% per row (-5.0% to +5.9%). The flagged
  instances of `ihc_row_quality` go from 4,325 to 1,763.
- In the 9 cochleae with a synapse version, the mean synapses per IHC changes little (12.04 -> 12.07, mean of the
  cochlea means). The cells without a synapse go from 405 to 139, and the cells above 2 times the local median
  from 219 to 67.

Post-processed versions on S3 (a name is never reused; a new method or new settings get a new suffix):

| version | base | cochleae | records |
|---|---|---|---|
| `IHC_v11b_pp1` | `IHC_v11b` | the 29 cochleae with an IHC_v11b processing entry | `reproducibility/postprocessing/<cochlea>_IHC_v11b_pp1.json` |
| `synapse_v12_ihc_v11b_pp1` | `synapse_v12_ihc_v11b` | the 6 MWfLS cochleae and M_LR_000226/227 | `reproducibility/postprocessing/<cochlea>_synapse_v12_ihc_v11b_pp1.json` |

The record files name the code commit of the build. Master merges by squash, so these commits are reachable
through the tag `ihc-count-postprocessing-record`.

The [IHC post-processing comparison](analysis.md#ihc-post-processing-comparison) shows the effect of `IHC_v11b_pp1` on
the whole MWfLS and iDISCO cochleae.
