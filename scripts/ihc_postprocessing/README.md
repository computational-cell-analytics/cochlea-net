# IHC count analysis of the IHC row correction

This is the full record of the analysis behind `flamingo_tools.postprocessing.ihc_morphology`: the recognition of
IHCs by their morphology, and the merge and split of IHC row instances with it. The work was done on the branch
`ihc_segmentation_mwfls` from 2026-10-29 to 2026-11-10 (record: tag `ihc-segmentation-mwfls-record`). The branch
`ihc_row_correction` (2026-11-16) separates it from that branch and adds the count analysis on the training crops.
`doc/ihc_postprocessing.md` is the summary. Section 12 validates the row quality from the tables
(`flamingo_tools.postprocessing.ihc_quality`).
Section 14 is step 0 of the IHC count post-processing (2026-12-07): the data freeze, the frozen endpoints and
the baseline of the raw IHC rows. Section 15 is step 1: a count from the segmentation table alone (not adopted).
Section 16 is step 2: the 3D correction of a whole cochlea (`flamingo_tools.postprocessing.ihc_cochlea_correction`).
Section 17 is the review of steps 0-2. Section 18 is step 3: the corrected segmentation as a versioned source, with
the registry of the post-processed versions. Section 19 is step 4: the synapses of the versioned source.

Run the scripts of this folder from this folder. Every number in this record comes from a file in `results/` or
from the output folders in section 11. The only exception is the earlier runs that section 6 names for the
rejected variants.

## 1. Question

IHC_v11 merges neighbouring IHCs and splits single IHCs into an upper and a lower part. Then the number of IHCs
in a row is wrong. The questions were:
- Q1: Which features describe a correct IHC instance, and how much do they vary between crops, species and
  positions along the cochlea?
- Q2: Can these features find the cells in a merged or split row, without a neural network?
- Q3: Does a correction with these features make the IHC count of the IHC_v11 output more accurate, on validation
  data and on the test data of `scripts/validation/IHCs/run_evaluation.py`?

## 2. Decision and implementation

Decision (2026-11-16): the IHC tips and the side-by-side order of the IHCs along the row path find the cells.
`correct_ihc_row` corrects a window of the IHC_v11 output with them. On the mouse crops, it reduces the absolute
count error per crop by about two thirds, and it makes the count of the test planes a little more accurate
(sections 7 and 8). On the gerbil crops (one animal with IHC_v11 output), the count does not improve. The
correction cannot add cells that the model misses.

Implementation in `flamingo_tools/postprocessing/ihc_morphology.py`:
- `row_frame`: smooths the row path (moving average, half width `PATH_SMOOTHING` 10 um), measures the instances
  along it and estimates the local long axis at each path point from the typical row instances within
  `AXIS_WINDOW` (15 um).
- `foot_points`: moves each voxel along the local axis onto the central line.
- `find_ihc_tips_path`: finds the tips as protrusions of the height profile along the path.
  `find_ihc_tips_height` is the baseline with one axis per crop.
- `ihc_row_reference`: estimates the typical IHC of a crop (size, length along the axis, width along the path,
  axis).
- `correct_ihc_row`: merges, splits and trims the row instances. It returns the corrected labels, a report with
  the class and the action of each input instance, and the tips.

`flamingo_tools.postprocessing.measurements` has the feature set 'ellipsoid' (semi-axes a >= b >= c and the main axis of the
moment ellipsoid). The shape analysis uses it for the standard IHC.

The correction is not part of a CLI or of the S3 tables. It works on a window of a segmentation. The evaluation
scripts cut the windows around the row crossings of a region (`common.correct_region`). The row path is the path
of `refine_ihc_row` (`common.row_path`): one path per row component, linked in the order of the component list,
as in the tonotopic mapping. One path through the union of the components can miss a part of a row with gaps: in
M_AMD_N142_R, it passed 435 um from the cells of crop `0818-1353-0331`, and the correction failed there.

## 3. Data

Since step 0 of the IHC count post-processing (2026-12-07, section 14), `common.gt_crops` reads the frozen split of
the IHC_v12 training data (`results/crop_split.tsv`), and the scripts use the IHC row of the model version of each
cochlea. Sections 5-8, 12 and 13 describe the runs on the data below. Their numbers come from the scripts at
commit `7ba9b70`; a rerun with the current scripts uses the new crops.

The reference is the refined annotations of the IHC_v11 training crops:
`~/Documents/lightsheet-cochlea/IHC_v11_training_data_refined` (state of 2026-11-02).
- `scripts/training/2026-11_refine_ihc_training_data.py` made them from `IHC_v11_training_data`, at tag
  `ihc-segmentation-mwfls-record` (`8a1aa3e`). The folder has its own `README.md`, and `changes.tsv`
  lists every change.
- The changes: 18 fixes from Martin's comments, 17 label ids that marked two cells split into connected
  components, and ids above uint32 replaced. The micro-sam changes of 2026-11-03 were reverted on 2026-11-05.
- The folders `train` and `val` follow the IHC_v11 split (`DATASETS["IHC_v11"]` in
  `scripts/training/export_training_data.py`).

The analysis uses the 76 crops whose name gives the crop center (`common.gt_crops`):

| species | crops (train / val) | animals | complete IHCs (train / val) |
|---|---|---|---|
| gerbil | 32 (25 / 7) | 2 (G_EK_000233, G_LR_000234) | 200 (156 / 44) |
| mouse | 44 (39 / 5) | 9 | 940 (819 / 121) |

- A cell is a connected component of an annotation label with 5000 px or more (`annotation_cells`). The count
  rule applies the same limit to the output instances. A complete IHC does not touch the crop border.
- The left and right cochlea of one animal are one group (G_LR_000234 L and R).
- Excluded (13 crops):
  - 3 crops of M_LR_000171 (HCAT): the name gives no crop center;
  - 4 empty crops of G_EK_000233_L;
  - 4 crops of M_LR_000226_L: a test cochlea (and the names give no crop center in um);
  - 2 crops of M_AMD_OTOF1_L: the names give no crop center.
- The test cochleae M_LR_000226/227 of `run_evaluation.py` are excluded by name (`TEST_COCHLEAE`).

## 4. Methods

**Ellipsoid features.** The semi-axes and the main axis come from the second moments of the voxels. The bounding
box of the table cannot give the main axis: its error is about 15 degree.

**Path frame.** The path through the instance centers zigzags at the IHC spacing, so it is smoothed first. Without
the smoothing, the local axis deviated by up to 79 degree. The local axis comes from the size-weighted axis tensor
of the typical row instances (0.6-1.4 of the reference size, axis not along the path) within 15 um.

**Foot points.** Each voxel moves along the local axis onto the central line. The two tips of a leaning cell then
share one foot point. A frame with the axis perpendicular to the path paired the top and bottom tips of
neighbours: in G-LR-234-R `0909`, 1 of 14 cells was correct, with foot points 14 of 14.

**Tips.** The height profile of a side holds the extreme height at each foot point. A tip is a peak of the profile
with a prominence of 1 um, at least 4.5 um from the next tip of the side, at most 45 degree from the local axis,
and at 0.25-1.0 of the reference length from the central line. A tip on the crop border is a cut face and is
dropped. The tips of the two sides pair if their foot points are at most 4.5 um apart. A pair or a single tip is
one tip cell.

**Typical IHC (`ihc_row_reference`).** A preliminary IHC comes from the volume-weighted median size, iterated over
0.5-1.5 times the size. If the row columns are more than 1.5 times longer than the typical instance, the instances
are upper and lower parts, and the size is scaled. Then the size and the path width are the medians of the
tip-verified single cells (one top and one bottom tip of the same cell). In a crop with few cells, the sizes alone
often gave a merge of 2-3 cells or a half cell: 74 of 228 simulated inputs before this rule, 14 of 404 after it.

**Correction (`correct_ihc_row`).**
1. Remove instances and pieces of less than 100 voxels.
2. Merge touching row instances at the same foot position (less than 0.4 of the reference path width apart), up
   to `max_cell_size`. Two short instances merge only if they are stacked along the axis.
3. Classify each instance:
   - `off_row`: 15 um or more from the path. A short one is removed first.
   - `normal`: the shape of an annotated IHC (at most one tip per side, size, width, length, elongation and axis
     angle in the ranges of section 5). It stays unchanged.
   - `border`: touches the crop border, at most one tip per side, not too large. It stays unchanged.
   - `uncertain`: all other row instances.
4. Split the union of the uncertain instances into connected components. A component with tip cells is split in
   1D along the foot points. The boundary between two cells is the neck (minimum of the column length) in the
   middle half between their tip centers. A cell below 0.4 of the reference size loses its tips, and two cells
   without a neck of 1 um merge if they fit into `max_cell_size`. A cell above `max_cell_size` is split by its
   size and its extent along the path. This adds the cells without tips.
5. Trim each normal cell to a disk of `max_radius_factor` times the reference width around its center, in the
   plane perpendicular to the local axis. This removes protrusions.
6. Each output label keeps its largest piece. The other pieces go to the label that they touch most.

## 5. Standard IHC and parameters

`results/standard_ihc.tsv` holds the percentiles of each feature per species and tonotopic third. The medians:

| species | IHCs | volume (um^3) | semi-axes a / b / c (um) | elongation a/b | length along the axis (um) | tip distance top / bottom (um) | spacing (um) |
|---|---|---|---|---|---|---|---|
| gerbil | 200 | 2100 | 14.52 / 7.23 / 5.34 | 1.98 | 29.70 | 14.74 / 14.62 | 10.50 |
| mouse | 940 | 1826 | 14.14 / 6.70 / 5.01 | 2.08 | 28.09 | 14.21 / 13.64 | 8.77 |

- Sizes and lengths are relative to the typical IHC of the crop. The relative features do not depend on the
  tonotopy. In mouse (42 crops with a known position), no feature has |Spearman rho| above 0.26 with the length
  fraction. In gerbil (9 crops of one cochlea), the absolute sizes decrease towards the base (volume -0.59, length
  -0.60), the relative ones do not (n_rel 0.02).
- The tips are symmetric in gerbil (a tip on the better side of the crop for 100% of the cells, on the other side
  for 99%). In mouse, the better side of the crop has a tip for 93% of the cells, the other side for 75%.

Parameters of `correct_ihc_row` and how they were set. "All" means all 76 crops, "out of fold" that the
validation in section 6 uses the value of the other animals.

| parameter | default | source |
|---|---|---|
| `max_cell_size` | 1.37 | p99 of the size relative to the crop reference; out of fold |
| `max_cell_width` | 1.39 | p98.5 of the path width; out of fold |
| `max_length_axis` | 1.18 | p99 of the length along the axis; out of fold |
| `elongation` | 1.19-3.02 | p1-p99 of a/b; out of fold |
| `max_radius_factor` | 1.0 | p99 of the trim radius (p98 of the voxel distances); out of fold |
| `min_cell_width` | 0.7 | set by hand: below the p1 of 0.78 (mouse) and 0.85 (gerbil), above a half cell |
| `max_axis_angle` | 30 deg | set by hand at a gap: 97.8% of the IHCs have 20 deg or less, 1.6% more than 30 deg |
| `min_cell_size` | 0.4 | set by hand; 0.5 and 0.6 changed nothing |
| `min_neck_depth` | 1.0 um | about p5 of the necks between annotated neighbours (15 crops) |
| `max_part_distance` | 0.4 | set on the MWfLS crops: neighbours 0.6 or more apart, parts of one cell 0.35 or less |
| tip prominence / spacing | 1.0 / 4.5 um | grid on all crops (section 6) |
| `TIP_DISTANCE` | 0.25-1.0 | p1-p99 is 0.28-0.81; the upper limit has a margin for paths off the cell centers (MWfLS) |
| `PATH_SMOOTHING` / `AXIS_WINDOW` | 10 / 15 um | set by hand |

The defaults of commit `6da9236` are the all-animal values of the refined annotations, rounded to 2 decimals.
Before, `max_cell_size` was 1.38 and `max_radius_factor` 1.01 (annotations of 2026-10-31). The change does not
change any result of the test planes.

## 6. Validation on the training crops: synthetic inputs, out of fold

`shape_analysis.py` (steps `tips` and `partition`) corrects inputs that are made from the annotation, so every
error is known. The settings of `correct_ihc_row` for the crops of one animal come from the annotated IHCs of the
other animals (`correction_settings`). The scenarios:
- `identity`: the annotation itself. The correction must keep it.
- `simulated`: the annotation with simulated errors: runs of 2-3 neighbours merged (probability 0.3) and single
  cells cut in half (probability 0.2), seeds 0-2, with the reference IHC estimated from the input.
- `union`: the connected components of all annotated cells, so touching cells are one instance. The reference IHC
  comes from the annotation (oracle).
- `union_selfref`: the same input, with the reference IHC estimated from the simulated input of seed 0.
- Path `gt`: the path through the annotated cells. Path `s3`: the S3 row path of the cochlea (`common.row_path`),
  as in production. The `s3` scenarios have fewer crops: G_LR_000234 and M_AMD_OTOF2_L have no S3 row.

Scores: F1 at IoU 0.5, the mean over the crops of the mean over the seeds. 'count error' is the summed output
count minus the summed annotated count, relative to the annotated count. The count rule of section 3 applies to
both. 'MAE' is the mean absolute count error per crop, in cells. The 95% CIs come from resampling the animals.
Gerbil has 2 animals, so it has no CI. All 76 crops, out of fold (`results/summary.tsv`, split `all`):

| scenario | path | species | crops | F1 input -> corrected | count error input -> corrected | MAE input -> corrected |
|---|---|---|---|---|---|---|
| identity | gt | gerbil | 32 | 1.000 -> 0.999 | +0.000 -> +0.003 | 0.00 -> 0.03 |
| identity | gt | mouse | 44 | 1.000 -> 0.992 [0.985, 0.998] | +0.000 -> +0.001 [-0.008, 0.010] | 0.00 -> 0.25 |
| simulated | gt | gerbil | 32 | 0.689 -> 0.904 | -0.103 -> +0.037 | 1.11 -> 0.67 |
| simulated | gt | mouse | 44 | 0.769 -> 0.935 [0.918, 0.952] | -0.066 -> -0.015 [-0.023, -0.006] | 1.64 -> 0.62 |
| simulated | s3 | gerbil | 9 | 0.699 -> 0.831 | -0.156 -> +0.090 | 2.11 -> 1.44 |
| simulated | s3 | mouse | 42 | 0.785 -> 0.938 [0.928, 0.952] | -0.128 -> -0.015 [-0.027, -0.001] | 3.17 -> 0.81 |
| union | gt | gerbil | 32 | 0.108 -> 0.922 | -0.813 -> -0.081 | 8.81 -> 0.94 |
| union | gt | mouse | 44 | 0.027 -> 0.813 [0.773, 0.857] | -0.950 -> -0.096 [-0.130, -0.066] | 23.80 -> 2.55 |
| union_selfref | gt | gerbil | 32 | 0.108 -> 0.867 | -0.813 -> -0.040 | 8.81 -> 1.25 |
| union_selfref | gt | mouse | 44 | 0.027 -> 0.800 [0.754, 0.853] | -0.950 -> -0.094 [-0.128, -0.069] | 23.80 -> 2.59 |
| union_selfref | s3 | gerbil | 9 | 0.168 -> 0.770 | -0.787 -> +0.000 | 10.67 -> 2.00 |
| union_selfref | s3 | mouse | 42 | 0.028 -> 0.765 [0.720, 0.826] | -0.949 -> -0.090 [-0.132, -0.058] | 23.57 -> 2.33 |

Findings:
- The correction keeps a correct input. On the annotation itself, the count changes by 0.3% or less. In mouse,
  18% of the crops get a different count (0.25 cells per crop).
- Simulated merges and splits: the absolute count error per crop goes down by 40% (gerbil) and 62% (mouse).
- The union of all annotated cells is the hardest input: every cell must come from its tips. The correction finds
  most cells (F1 0.77-0.92), and the count stays up to 10% too low.
- The S3 row path costs up to 6 F1 points against the path through the annotated cells. Paired on the same crops:
  `union_selfref` mouse -0.037 [-0.078, -0.005] (42 crops), gerbil -0.061 (9 crops); `simulated` mouse +0.002
  [-0.009, 0.013], gerbil -0.050.
- The val crops of IHC_v11 give the same picture (split `val` in `results/summary.tsv`), for example
  `union_selfref`/`gt` mouse 0.866 [0.839, 0.907] (5 crops).
- At IoU 0.75, the F1 is much lower (column `f1_75`, `union` mouse 0.49): the cells are found, but the boundaries
  between touching cells are not exact.
- The estimated reference IHC is outside 0.7-1.5 of the annotated reference in 14 of 406 inputs (log of the
  `partition` step).

Tip detection on all crops (`tips/grid.tsv`, fraction of the 1140 complete annotated IHCs):

| detector | prominence / spacing (um) | one tip cell | no tip | more than one | one paired tip cell |
|---|---|---|---|---|---|
| path (default) | 1.0 / 4.5 | 0.905 | 0.022 | 0.034 | 0.721 |
| height (best) | 2.0 / 4.5 | 0.689 | 0.052 | 0.116 | 0.496 |

Decisions and rejected variants. These runs used the unrefined annotations of 2026-10-29 to 2026-10-31 and were
not repeated. The record is the archived handoff
`~/Documents/MWfLS/handoff_archive/handoff_ihc_segmentation_mwfls_2026-11-05.md` (sections 7, 9 and 11), with the
outputs in `~/Documents/lightsheet-cochlea/ihc_quality/tips/point4` and `ihc_quality/point5_2026-10-31`.
- Path tips against height tips and k-means (the size-based partition of 2026-10-29), `union`, val crops: F1 0.85,
  0.83 and 0.77. On simulated mouse merges, k-means was better at first (val 0.96 against 0.91), because the
  simulated merges are exact multiples of real cells. After the fixes of point 5, the tips reached 0.946 against
  0.957.
- The partition is 1D along the foot points, with the boundary at the neck. A partition by the nearest tip segment
  (F1 0.44-0.71 on the mouse union) and a seeded watershed on the distance transform (about 0.45) were worse.
  Touching mouse IHCs have no clear necks in the distance transform.
- Side weighting: in mouse, one side of a crop has tips for more cells (section 5). The weighted variants (pair
  centers from the better side, dropping unpaired tips of the weaker side, protecting cells with a tip on the
  better side) lowered the `union` F1 of the val crops: mouse 0.838 against 0.859, gerbil 0.900 against 0.914. Both
  sides keep the same weight.
- A guard on the size fallback (fallback only with 5 or more confident instances) fixed 2 gerbil crops with a half
  cell as the estimated reference, but it lowered the `union` F1 on crops with a correct reference (G_EK `1257`,
  `0593`). It was dropped.
- `min_cell_size` 0.5 or 0.6 instead of 0.4 changed nothing on the simulated errors.
- Tip growth from the signal, to restore cut tips of the annotation, is not used: it grew a rim on intact cells.

## 7. Validation on the training crops: real IHC_v11 output

Step 0 (section 14) replaced `evaluate_crops.py`. This section is the record of its version at commit `7ba9b70`
(`results/evaluation_crops*.tsv`).

`evaluate_crops.py` corrected the S3 IHC_v11 segmentation in the box of each annotated crop and scored it against
the annotation, with the count rule and the F1 of section 6. The variants are those of the test planes
(section 8). The row of a cochlea comes from its processing file in `reproducibility/processing`; for the files
with `refine_row`, `refined_5000` is the archived row. The correction uses the module defaults.

48 crops of 8 animals have IHC_v11 output with a row: the 7 mouse training cochleae and G_EK_000233_L. 28 crops have
no IHC_v11 row and are skipped (23 of G_LR_000234, 3 of M_LR_000249_R, 2 of M_AMD_OTOF2_L). IHC_v11 trained on the
train crops, so only the 6 val crops are fair for the model output. The correction itself did not see these crops.

`results/evaluation_crops_summary.tsv`, `refined_5000` without and with the correction:

| split | species | crops (animals) | TP | FP | FN | F1 | count error | MAE | exact crops | change of the absolute count error per crop |
|---|---|---|---|---|---|---|---|---|---|---|
| val | mouse | 5 (4) | 116 -> 123 | 21 -> 9 | 19 -> 12 | 0.853 -> 0.921 | +2 -> -3 (135 cells) | 2.00 -> 0.60 | 0.20 -> 0.60 | -1.40 [-2.00, -0.50] |
| val | gerbil | 1 (1) | 8 -> 8 | 3 -> 4 | 3 -> 3 | 0.727 -> 0.696 | +0 -> +1 (11 cells) | 0.00 -> 1.00 | 1.00 -> 0.00 | +1.00 |
| train | mouse | 34 (7) | 710 -> 789 | 155 -> 59 | 146 -> 67 | 0.825 -> 0.926 | +9 -> -8 (856 cells) | 1.97 -> 0.65 | 0.29 -> 0.65 | -1.32 [-1.78, -0.97] |
| train | gerbil | 8 (1) | 106 -> 106 | 5 -> 2 | 5 -> 5 | 0.955 -> 0.968 | +0 -> -3 (111 cells) | 0.25 -> 0.38 | 0.75 -> 0.62 | +0.12 |

Findings:
- Mouse: the correction raises the F1 from 0.83-0.85 to 0.92-0.93, and the absolute count error per crop goes down
  by two thirds. The gain is the same on the val crops and on the train crops.
- The summed count error is small before and after the correction (mouse +1.1% and -1.1%), because too many and too
  few cells cancel over the crops. Only the error per crop shows the gain.
- Gerbil (one cochlea): the F1 goes up a little, but the count does not improve. Without the correction, the count
  is already exact in 7 of 9 crops. In the val crop G_EK `1257`, the correction gives 12 cells for 11. The
  annotation of this crop has known defects (cut tips, the boundary between cells 3 and 4).
- The crops are on the row, so the row filter removes few objects: 6 FP over all crops (`objects` against
  `components`). `components` and `refined_5000` give the same scores in mouse. In gerbil, `refined_5000` removes
  1 FP more.
- No correction window failed.

## 8. Verification on the test planes

`evaluate_planes.py` scores the 12 consensus planes of `run_evaluation.py` (cochleae M_LR_000226/227, 320 points,
matching tolerance 5 px). The `components` variant replays the published IHC_v11 rows (`PUBLISHED_ROWS`) and
gives the scores of `reproducibility/model_accuracy/IHC_3D.json`; the script checks this. `results/evaluation_planes.tsv`:

| variant | TP | FP | FN | precision | recall | F1 | objects - points | FN: model miss / merge |
|---|---|---|---|---|---|---|---|---|
| components (published) | 263 | 19 | 57 | 0.933 | 0.822 | 0.874 | -38 | 31 / 26 |
| components + correction | 268 | 17 | 52 | 0.940 | 0.838 | 0.886 | -35 | 31 / 21 |
| refined_1000 | 263 | 19 | 57 | 0.933 | 0.822 | 0.874 | -38 | 31 / 26 |
| refined_5000 | 263 | 16 | 57 | 0.943 | 0.822 | 0.878 | -41 | 31 / 26 |
| refined_5000 + correction | 268 | 16 | 52 | 0.944 | 0.838 | 0.887 | -36 | 31 / 21 |
| refined_10000 | 262 | 14 | 58 | 0.949 | 0.819 | 0.879 | -44 | 31 / 27 |

- A missed point (FN) is a model miss if no row object is within the matching tolerance, else it is part of a
  merge. In the published rows, every plane has fewer objects than points.
- The correction splits 5 merges (226R z859: 2, 227L z1346, 227L z772, 226L z1200), so TP goes up by 5. The FP
  stay about the same (`components` 19 -> 17, `refined_5000` 16 -> 16). The correction cannot add the 31 model
  misses (13 in 226L z485).
- A larger `min_size` of `refine_ihc_row` removes FP and TP. 5000 is the IHC_v11 default since 2026-11-11.
- Records: the branch record of 2026-11-05 has FP 17 (`refined_5000` + correction) and 18 (`components` +
  correction). The differences come from the `refine_ihc_row` of master (226_L: 654 instead of 648 row
  instances) and from the row path of `common.row_path` (227R z1178). The defaults of `6da9236` change nothing.
- The S3 tables of the test cochleae got new rows on 2026-11-11. The script replays the published rows from the S3
  instances, so the S3 component labels do not matter.

Overlap of the IHC_v11 training data with the test planes. The M226L crop names give the crop center in pixels,
in (z, y, x) order (`doc/data/IHC_v11.tsv`).
- The train crop `M226L_Vglut3_0516-1274-1078` (z 484-548) holds 13 of the 35 points of 226L z485. The model misses
  10 of these 13 cells. The annotation of the crop labels only 3 of the 13 cells (z 485-495). The overlap did not
  make the plane easier. The missing annotations are a probable cause of the misses.
- The val crop `M226L_Vglut3_2216-0850-1675` (z 2168-2264) holds 3 of the 7 points of 226L z2214.
- This is a problem of the model evaluation, not of the post-processing. The analyses of sections 5-7 do not use
  M226L (`TEST_COCHLEAE`).

## 9. Limits and open items

- The correction cannot add cells that the model misses: 31 of the 52 FN of the test planes.
- The boundaries between touching cells are not exact (F1 at IoU 0.75, section 6).
- The S3 row path costs up to 6 F1 points (section 6). The path is not at the cell centers.
- The results of single crops are sensitive to small path changes. A new sampling of the same S3 path (points moved
  by 0.5 um or less) changed the F1 of single crops in the `s3` scenarios by up to 0.10, and the mean F1 of mouse by
  0.003 or less. Compare variants with the paired deltas over many crops (`--baseline`), not on single crops.
- The module defaults come from all 76 crops. The real-output evaluation (section 7) uses them on crops of the
  same animals, so it is in sample for the settings. Section 6 is out of fold.
- Gerbil: 2 animals in section 6, and 1 animal with IHC_v11 output (section 7). The gerbil numbers have no CI.
- A window with only 1-3 complete row instances gives no reliable typical IHC.
- The reference annotations have known defects: missing cells (N97-L `0632`, N97-L `0216`, N142-R `0875`, MOTOF1L
  `0580`), cut tips (`0797`, `1157`, `0868`, `0478`, `0758`, `1257`, `0572`), nucleus holes (249-R `0800`, M226L
  `2021`), the boundary between cells 3 and 4 of G_EK `1257`, and the missing cells of M226L `0516` (section 8). A
  napari tool to fix them is the next step. After the fix, rerun all three scripts.
- Open: `filter_ihc_by_path_deviation` measures the distance to the sparse nodes of the graph path, not to the path
  sampled at 1 um. A fix changes the replays of G_LR_000233_R and G_LR_000234_R.
- The correction is not in a CLI and not in the S3 tables.

## 10. Cases from the MWfLS test crops

The MWfLS crops of `~/Documents/MWfLS/ihc_crops` are no reference. They were a testing ground for rules that the
training crops did not show. 55 of 56 comment cases of Martin pass (`2026-10_ihc_mwfls_crops.py -p` at tag
`ihc-segmentation-mwfls-record`). The cases behind the rules:
- 127_L `0826`: most objects are upper or lower parts of a cell, so the size-only reference was too small
  (21.7k px instead of about 30-37k). 1385 and 1541 are the parts of one cell and sit at one position along the
  path. A trim with the too small reference removed up to 94% of a cell, so only normal cells are trimmed.
- 126_R `0448`: the IHC_v9 path is not at the cell centers. An upper tip distance of 0.85 misses Martin's tips,
  so the limit is 1.0. At the end of a component, the column length is a slope without a neck. 1748 and 1751 are
  two parts of one cell.
- 126_R `1086`: short fragments of two neighbouring cells sit at about the same position. They must not merge, so
  two short instances merge only if they are stacked along the axis. 1140 gives 3 cells instead of 2 (not tuned).
- 126_R `0751`, label 191: a short fragment with the size of a cell, but not its axis.
- The neighbour spacing of the MWfLS cells (0.6 or more of the reference width) against the parts of one cell
  (0.35 or less) sets `max_part_distance` 0.4.

## 11. Rerun

Environment: the `cochlea-net` micromamba env. Set `PYTHONPATH` to the checkout if the editable install points
to another clone. The scripts read S3 (the tables and the IHC segmentations).

```bash
cd scripts/ihc_postprocessing
# Step 0 (section 14): the frozen split, the test-plane overlap and set C (about 10 min), then the baseline of the
# IHC rows on D and V (about 1 h) and the shape files (about 20 min).
python freeze_data.py
python evaluate_crops.py -o <output folder>
python shape_files.py -o <shape folder>
# Step 1 (section 15): the candidates on D (about 15 min), the one-time V check, and the reference rules after the
# V failure (about 5 min). develop reads baseline_crops.tsv of step 0 and the shape files.
python estimate_count.py develop -o <output folder>
python estimate_count.py validate -o <output folder>
python estimate_count.py reference -o <output folder>
# Shape of the annotated IHCs and the out-of-fold validation (about 2 h, 3 worker processes of a few GB).
# The steps: reference (3 min), tips (40 min), partition (about 1 h, needs tips/gt_cells.tsv), standard.
python shape_analysis.py -o ~/Documents/lightsheet-cochlea/ihc_quality/count_analysis_2026-11
# Test planes (about 10 min with the cache).
python evaluate_planes.py -o ~/Documents/lightsheet-cochlea/ihc_postprocessing/count_analysis_2026-11 \
    --cache ~/Documents/lightsheet-cochlea/ihc_postprocessing/cache
# Row quality from the tables (section 12, about 15 min): gt_objects.tsv of the reference step, then the validation
# and the crop candidates. The steps compute the missing ellipsoid tables (30-70 s per cochlea).
python shape_analysis.py -o <output folder> -s reference
python row_quality.py -o <output folder> --exclude <block-extraction JSONs of the MWfLS correction crops>
# New IHC training crops of the PELCOfHC1/2 cochleae (section 12, about 3 min). The second run (2026-12-03) had
# --cochleae M_AMD_N140_L M_AMD_N140_R M_AMD_N142_L M_AMD_N75_R. Each run overwrites candidates.tsv.
python row_quality.py -o <crop root>/row_quality -s candidates extract \
    --cochleae M_AMD_N142_R M_AMD_N75_L --segmentation IHC_v11b --n_crops 6 \
    --crop_root <crop root>
# Feedback of the corrected crops (section 13, about 1 h; the step borders takes most of it).
python annotation_feedback.py --root <crop root>
python annotation_feedback.py --root <crop root> -s artifacts --suffix _annotations_clean
```

Do not run the shape analysis and the crop evaluation at the same time on a 32 GB machine.

The run of 2026-11-16 reproduces `tips/grid.tsv`, `tips/gt_cells.tsv`, `tips/gt_references.tsv`,
`tips/partition.tsv` (path `gt`) and `standard_ihc.tsv` of the branch run in
`~/Documents/lightsheet-cochlea/ihc_quality/refined_2026-11-02`. In `gt_objects.tsv`, only the column
`path_distance` changed, because of the row path of `common.row_path`.

| script | output | in `results/` |
|---|---|---|
| `shape_analysis.py` | `gt_objects.tsv`, `tips/{grid,gt_cells,gt_references,partition}.tsv`, `standard_ihc.tsv`, `summary.tsv` | `standard_ihc.tsv`, `summary.tsv` |
| `freeze_data.py` | `results/crop_split.tsv`, `results/plane_overlap.tsv`, `results/set_c.tsv` | all three |
| `evaluate_crops.py` | `baseline_{crops,cells,summary}.tsv`, `identity_{crops,summary}.tsv`, `unannotated_row_instances.tsv`, cached S3 boxes | `baseline_summary.tsv`, `identity_summary.tsv`, `unannotated_row_instances.tsv` (the files `evaluation_crops*.tsv` are the record of section 7) |
| `shape_files.py` | `reference_cells.tsv`, `cochleae.tsv` | none |
| `correct_cochlea.py` | `settings.json`, `tip_grid.tsv`, `ellipsoid/*.tsv`, `corrections/*`, `whole/*`, `step2_*.tsv`, the earlier stitch versions in `before_stitch_fix/` and `stitch_v2/`; `row_cells_*.tsv` and `cochleae.tsv` in the shape folder | `step2_choice.json`, `step2_{settings,screen,screen_recall,summary,decision,strata,subset_check,efficiency,consistency_summary,row_quality,identity_summary,instance_cases,comment_cases}.tsv`, `step2_validation_{summary,decision,strata}.tsv`, `step2_validation_stitch2_{summary,decision}.tsv` |
| `estimate_count.py` | `step1_{crops,synthetic_crops,cases,validation_crops,reference_rules_crops}.tsv` and the files of the next column | `step1_choice.json`, `step1_{reference_check,reference_check_animals,summary,decision,strata,synthetic,b4_bands}.tsv`, `step1_validation_{summary,strata}.tsv`, `step1_{reference_rules,reference_failed_crop,size_variance,collapse}.tsv` |
| `evaluate_planes.py` | `evaluation_planes.tsv`, `planes_IHC_v11/*+correct.tif` | `evaluation_planes.tsv` |
| `row_quality.py` | `ellipsoid/*.tsv`, `validation_{crops,objects}.tsv`, `<cochlea>_{objects,windows}.tsv`, `candidates.tsv`; extract: the crops, `crops.tsv` and `issues.tsv` in `<crop_root>/<cochlea>` | `validation_crops.tsv` as `row_quality_crops.tsv` |
| `annotation_feedback.py` | `<crop root>/feedback`: `flags_*.tsv`, `correction_*.tsv`, `proposal_items.tsv`, `borders_*.tsv`, `artifacts_*.tsv`, `log_*.tsv`, `artifacts_fixed.tsv`; `<crop>_annotations_clean.tif` | `flags_summary.tsv`, `correction_crops.tsv` as `feedback_*.tsv` |

Inputs:
- the refined training crops (section 3);
- the consensus annotations of the test planes:
  `~/Documents/lightsheet-cochlea/final_submission/evaluation_data_standardized/IHC_evaluation/consensus`;
- the processing files of the training cochleae in `reproducibility/processing` (IHC_v11 rows) and the IHC_v4b
  rows in `reproducibility/training_crops` (S3 row path and tonotopy of the shape analysis);
- `reproducibility/model_accuracy/IHC_3D.json` (check of the published test rows);
- the block-extraction JSONs of the 12 MWfLS correction crops (`--exclude` of `row_quality.py`: the row quality
  candidates do not overlap them). The default of `--exclude` is the IHC training crops in
  `reproducibility/training_crops`.

## 12. Row quality from the tables

`ihc_row_quality` (`flamingo_tools/postprocessing/ihc_quality.py`) estimates the errors of an IHC row from the
segmentation table and the ellipsoid table, without the image. It was point 3 of the IHC task list (2026-10-29),
and the record of that run is at tag `ihc-segmentation-mwfls-record`. `row_quality.py` validates it on the
training crops, and it finds and extracts new training crops with `find_crop_centers_quality`.

Method:
- The row instances are ordered along the row path (`linked_row_path`). Each instance is compared with the median
  of its 21 nearest row instances, because the IHC size follows the tonotopy.
- Classes, in this order: 'off_row' (more than 15 um from the path), 'merged' and 'fragment' (relative size
  outside 0.58-1.42), 'shape' (relative main-axis length outside 0.70-1.23, elongation below 1.19, or main axis
  more than 30 degree from the mean axis of 3 neighbours on each side), 'extra' (an instance with 1000 pixels or
  more within 15 um of the path, but outside the row components).
- A gap between two row instances counts the cells that fit in it at the median spacing as missed.
- The ranges are the 1st-99th percentiles of the complete annotated IHCs (`gt_objects.tsv`, the defaults of
  `ihc_row_quality`). The validation takes them from the other animals (one animal out, `quality_settings`). The
  defaults of the 2026-10-29 run were 0.55 and 0.69, from the annotations before the refinement.

Validation: an S3 object inside a crop is correct if the nearest annotated IHC is within 3 um and has 0.75-1.33
of its size. An annotated IHC with no S3 object within 5 um is missed. The rows are the IHC_v4b rows of the
annotation sources and the IHC_v11 row of G_EK_000233_L (`shape_analysis.ROWS`). Run of 2026-12-01
(`results/row_quality_crops.tsv`):

| crops | S3 objects | wrong | annotated IHCs missed | flags | flagged | precision | recall | Spearman per crop (counts / rates) |
|---|---|---|---|---|---|---|---|---|
| all (51) | 983 | 331 | 98 | size | 237 | 0.87 | 0.63 | 0.92 / 0.88 |
| all (51) | 983 | 331 | 98 | size + shape | 347 | 0.79 | 0.83 | 0.91 / 0.85 |
| IHC_v11 val (6) | 137 | 35 | 4 | size | 28 | 0.86 | 0.69 | 0.99 / 0.93 |
| IHC_v11 val (6) | 137 | 35 | 4 | size + shape | 47 | 0.66 | 0.89 | 0.94 / 0.83 |

Fraction of wrong objects per class (size + shape, all crops): fragment 0.99 (137 objects), merged 0.69 (90),
shape 0.61 (110), off_row 1.00 (10), normal 0.08 (630).

The run of 2026-11-02 took one path through the union of the row components (`ihc_row_path`). The port
reproduces its tables exactly with that path. The linked path adds the crop M-AMD-N142-R `0818-1353-0331`
(the union path passed 435 um from its cells, so the crop was skipped) and changes one flag or gap count in two
other crops. Precision and recall do not change.

Limits:
- A missing end of the row is invisible: the gaps are only counted between row instances.
- The bounding box of the table gives no main axis (about 15 degree error, AUC 0.38 for its shape index). The
  shape classes need the ellipsoid table.
- 'merged' holds real merges and large single cells, so its precision is the lowest of the size classes.

### New training crops

`find_crop_centers_quality` selects crops with a moderate number of suspected errors. A crop is centered on a row
instance and has the size of the training crops (`--halo 128 256 256`, 97 x 195 x 195 um). It is a candidate if:
- 15-50% of its row instances are 'merged', 'fragment' or 'shape' (`--flag_range`);
- it holds at least 15 row instances (`--min_row`);
- its gaps miss at most 2 cells (`--max_missed`);
- it is inside the volume and does not overlap a crop of `--exclude`.

The crops with the most flagged instances come first. The first version took the 100 um windows with the most
errors. On the IHC_v11b row of M_AMD_N142_R, the top windows were two row gaps (22 and 41 missed cells), not
merges or splits. So the window rule is replaced. The MWfLS `candidates.tsv` of the validation run of
2026-12-01 still comes from the window rule.

The extract step writes `reproducibility/block_extraction/<cochlea>_IHC_row_quality.json` and extracts the image
and the segmentation crops from S3. `crops.tsv` lists the counts and the flagged label ids of each crop.
`issues.tsv` is an `--issues` table for `flamingo_tools.correct_annotation`, with one row per flagged instance
(reason `quality_<class>`, position = a voxel of the instance next to its anchor). If the block-extraction
file of a cochlea holds other crops, the step stops before it writes anything, because annotation sessions
can use the crop and issue tables; `--overwrite` replaces them.

Runs on the IHC_v11b rows of the PELCOfHC cochleae (min_size 5000), with `--n_crops 6` and the crops in
`<crop_root>/<cochlea>`:
- 2026-12-01: N142_R and N75_L, away from their IHC_v11 training crops (N142_R: 6, N75_L: 3).
- 2026-12-03: N140_L, N140_R, N142_L and N75_R. These cochleae have no training crops.

| cochlea | row instances | merged / fragment / shape | missed | crops | flagged per crop | path fraction |
|---|---|---|---|---|---|---|
| M_AMD_N142_R | 610 | 41 / 54 / 39 | 85 | 5 | 3-16 of 17-33 | 0.04-0.93 |
| M_AMD_N75_L | 580 | 47 / 41 / 25 | 17 | 6 | 5-12 of 15-33 | 0.15-0.77 |
| M_AMD_N140_L | 635 | 25 / 18 / 23 | 11 | 6 | 5-13 of 15-30 | 0.03-0.55 |
| M_AMD_N140_R | 643 | 38 / 47 / 39 | 0 | 6 | 10-18 of 26-36 | 0.18-0.79 |
| M_AMD_N142_L | 561 | 45 / 48 / 32 | 4 | 6 | 10-14 of 24-36 | 0.05-0.78 |
| M_AMD_N75_R | 508 | 75 / 44 / 42 | 47 | 6 | 5-18 of 15-41 | 0.08-0.68 |

Most flagged instances of N142_R and N75_L are in the first half of the path (N142_R 0-0.5, N75_L 0.17-0.5). The
old training crops of N142_R cover most of this part, so only 5 crops fit. N140_L has the fewest flags: 5 of its 6
crops have 5 flagged instances.

`correct_annotation` check without the GUI (`prepare_correction`) on the 11 crops: the position check finds the
crops on S3, and the base is the S3 IHC_v11b crop, voxel-identical to the extracted segmentation. With
`-a <crop>_IHC-v11b.tif --edit_annotation --reference none`, the items are the same. Each of the 83 issue rows
becomes an item. The crop detectors also flag 77 of them; 6 come from the issue table only. A crop has 4-21 items.
The same check on the 24 crops of 2026-12-03: the position check finds each crop on S3, and the base is
voxel-identical to the extracted segmentation. Each of the 264 issue rows becomes an item, 31 come from the issue
table only, and a crop has 5-22 items.
`--region` needs the S3 position: with it, the proposed cells come from the S3 IHC models (IHC_v11b, IHC_v11,
IHC_v4b and their row correction); with `--reference none`, the positions have no candidate (since 2026-12-02, a
missing cell without voxels; before, a typical IHC shape).

## 13. Feedback of the corrected PELCOfHC crops

Martin corrected the 11 crops of section 12 with `correct_annotation` (S3 base IHC_v11b, `issues.tsv`), first
round of 2026-12-02. `annotation_feedback.py` compares each annotation with its S3 crop. The tool-side findings are
in [scripts/annotation/README.md](../annotation/README.md).

### Did the flagged issues come true?

An S3 object is changed if the annotation splits it, merges it with another object, removes it, or keeps less than
0.7 of it (IoU). 319 S3 objects (`feedback/flags_summary.tsv`):

| class | interior: changed / objects | at the crop border: changed / objects |
|---|---|---|
| merged | 24 / 26 | 8 / 8 |
| fragment | 34 / 34 | 2 / 3 |
| shape | 8 / 11 | 3 / 4 |
| extra | 7 / 7 | 1 / 1 |
| normal | 7 / 174 | 1 / 45 |

- The flags came true: 73 of 78 interior flags (precision 0.94, recall 0.87), and 14 of 16 at the crop border.
- All 8 'extra' objects were a piece of a row cell. The annotation merged each of them into the cell; none was
  debris or a missing cell.
- Not changed: 'merged' 748 (n_rel 1.70) and 876 (1.63, crop 0513); 'shape' at 34-35 degree or with a_rel 1.34.
- The changed 'normal' objects are partners of a fragment: 3 with n_rel 1.06-1.34 gave a part to the fragment
  next to them, 4 with n_rel 0.67-0.80 took one.
- Edge effects: the table measures the whole S3 object, so a flag holds also for an object that the crop cuts.
  The crop-based steps are blind there: the `size` and `short` detectors skip border cells, and `correct_ihc_row`
  keeps a border cell (class 'border') if it is single.

The merge and split groups (`feedback/flags_groups.tsv`) follow the summed table n_rel:

| group | groups | summed n_rel | rule |
|---|---|---|---|
| merge (several S3 objects, one cell) | 25 | 0.51-1.16 | about 1 cell |
| repartition (border moved) | 9 | 1.63-4.99 | 2 cells or more |
| split (one S3 object, several cells) | 26 | 1.54-3.88 | round(n_rel) cells in 24 of 26 |

The table rolling median matches the annotated cells: the median annotated cell is 0.90-1.11 of it per crop (0513:
1.11). The size reference needs no change.

Rejected rule: a table-only partner of a fragment (the nearest row instance along the path within one spacing,
'merge' if both together have at most 1.4, else 'repartition', and a normal partner flagged). The nearest instance
was the annotated partner for only 20 of 43 merged fragments, and on the 11 crops the interior precision fell from
0.94 to 0.83 for a recall from 0.87 to 0.89. The tables have no contact information; the touching partner needs the
segmentation (`correct_ihc_row`).

### `correct_ihc_row` on the corrected crops

The step `correction` runs `correct_ihc_row` on each S3 crop in the frame of the correction tool
(`annotation_row_path`, `ihc_row_reference` of the crop) and matches the cells at IoU >= 0.5
(`feedback/correction_crops.tsv`):

| | TP | objects | annotated cells | F1 |
|---|---|---|---|---|
| S3 IHC_v11b | 267 | 319 | 323 | 0.832 |
| + `correct_ihc_row` | 289 | 311 | 323 | 0.912 |

- 10 of 11 crops improve; 0513 gets worse (0.806 -> 0.700). In 0513, many row cells are 9-13 um from the path,
  and the uncertain cells there have no tips, so the partition places the borders by size.
- 24 interior cells stay wrong: 20 have the right count but a shifted border (IoU 0.4-0.5), 4 are merged. 9 of them
  are in 0513. 4 more are border cells that the class 'border' keeps.

Not adopted: a pair rule in `correct_ihc_row` (a 'normal' instance that touches a short row instance becomes
'uncertain' if both together have 1.5 of the reference size or more, for the pairs 702/703 and 856/857). On the 11
crops it adds 1 TP of 323 (F1 0.912 -> 0.916, only in 0513; 1.4 gives the same, 1.6 nothing). The check on the
training crops and the test planes (sections 7 and 8) could not run: S3 was not reachable on 2026-12-03. The gain is
too small to change the post-processing without that check.

For a post-processing of a whole cochlea, the crop border must not cut the row: correct the row in blocks with a
halo of one cell length (30 um) along the row, and keep the cells whose center is inside the block. Then no cell
is of the class 'border'.

### Image cues at the split borders

`feedback/borders_interfaces.tsv`: the median Vglut3 intensity (Gaussian sigma 1 px) on the face contacts of two
labels, relative to the median of the cell cores (3 px or more inside):

| border | pairs | 10% | median | 90% |
|---|---|---|---|---|
| true border between annotated cells | 301 | 0.75 | 0.93 | 1.10 |
| annotated split of an S3 object | 44 | 0.71 | 0.89 | 1.11 |
| false border inside one annotated cell | 29 | 0.57 | 0.97 | 1.14 |

The ranges overlap, so the intensity does not tell a split border from a false border. A seeded watershed of
the 38 split S3 objects, with the annotated cell cores (60% of the depth) as seeds, assigns the voxels to the right
cell (`feedback/borders_watershed.tsv`, median / mean):
- image (inverted): 0.92 / 0.89;
- distance transform of the object: 0.93 / 0.92;
- nearest seed, no elevation: 0.98 / 0.97.

The image makes the border worse than the plain geometry, as in the earlier rounds of the annotation tool
(round 4: no image cue separates cells). The usable cues are the size (summed n_rel) and the row geometry (tips and
necks along the path). So the automation of the easy steps is the correction of `correct_ihc_row`, as a
proposal of the correction tool. The step `proposal` checks the partition proposals of `issues.detect` on the S3
crops (`feedback/proposal_items.tsv`): 82 row items in 50 groups. Cells with an IoU of 0.8 or more with an
annotated cell: 28 of 98 proposed cells, 11 of 101 S3 cells; 0.5 or more: 79 and 51. 21 of the 82 proposals are
right in all their cells. So most proposals give the right count, and the user moves the borders.

### Artifacts in the annotations

The step `artifacts` on the tool output (`feedback/artifacts_*_annotations.tsv`):
- stray pieces: label 401 of 0998 (7 pieces of 87, 11, 6 and 1 voxels, at the crop border, where the cleanup after
  a fill keeps pieces), label 82 of 0768 (3 voxels), label 1 of 0768 (1 voxel);
- debris of gap proposals: label 881 of 0513 (1 voxel) and label 934 of 0589 (861 voxels, median intensity 450 =
  the background, the cells about 1900);
- 571 background islands of 1-66 voxels (median 1) between two cells; the S3 crops have 0-6;
- small labels of 7-453 voxels at the crop border are S3 cells that the crop cuts, not artifacts.

The step `clean` writes `<crop>_annotations_clean.tif` with the export cleanup of the tool
(`clean_changed_labels`; list in `feedback/artifacts_fixed.tsv`): 550 islands (1044 voxels) filled, the 9 stray
pieces given to the touching cell or the background, and the labels 881 and 934 removed. In the cleaned copies, no
label has a stray piece, and 3 islands of 1-2 voxels next to unchanged cells remain. The tool output stays as it
is.

## 14. Step 0 of the IHC count post-processing: data freeze, endpoints, baseline

The IHC count post-processing (started 2026-12-07) makes a corrected IHC count and corrected synapses per IHC for
whole cochleae. Step 0 freezes the data sets, the endpoints and the decision rules before any method work. It
also measures the raw IHC rows (comparator B0) on the sets D and V. The later steps reuse `endpoints.py` and
`common.production_row` without changes.

### Data freeze

`freeze_data.py` writes `results/crop_split.tsv`, one row per crop of the IHC_v12 training data (123 crops):

| set | crops | animals | origin | gerbil crops | use |
|---|---|---|---|---|---|
| D | 94 | 13 | 66 IHC_v11 train, 28 PELCOfHC | 25 | tuning, one animal left out |
| V | 18 | 8 | 12 IHC_v11 val, 6 PELCOfHC | 7 | one confirmation per frozen method |
| T | 3 | 1 | crops of the test cochlea M_LR_000226_L | 0 | defect check and shape files only |
| excluded | 8 | | 4 empty crops of G_EK_000233_L, 1 of M_LR_000226_L; 3 crops of M_LR_000171_R (no position) | | |

- Positions: `flamingo_tools.annotation.crop_reference.locate_crop` finds all 115 crops in the S3 Vglut3. The name
  gives the center in um (111 crops), the center in pixels in (z, y, x) order (3 M_LR_000226_L crops) or the end
  of the export box (M_AMD_OTOF1_L 0580).
- Model version per cochlea: the IHC_v11b entry of the processing file, else the last entry. 16 of the 17 D/V
  cochleae use IHC_v11b. G_LR_000234_R uses IHC_v10 (no IHC_v11b on S3).
- `in_sample`: the model weights saw the crop. IHC_v11b has the IHC_v11 weights, so the IHC_v11 train crops are
  in sample. The IHC_v10 training set has no crop of G_LR_000234.
- Row replays (`common.production_row`): the replay of the processing entry gives the S3 row for 16 of 17
  cochleae. For G_LR_000234_R, 6 instances are only in the S3 row and 3 only in the replay, all at the
  path-deviation limit (20 um). The scripts use the S3 row there (`common.ROW_REPLAY`).
- Synapse detections: the unfiltered S3 `synapse_v3` tables come from runs without a detection mask, so they
  cover the whole volume. The tables before 2026-01-07 store pixels; the scripts multiply them by 0.38. The
  alignment check: the median distance from the row anchors to the nearest detection must be 15 um or less
  (4.6-10.7 um for 13 cochleae). No usable table:
  - G_LR_000234_L: 70.9 um; no unit and axis order fits the volume;
  - G_LR_000234_R and M_AMD_OTOF2_L: no table;
  - M_AMD_OTOF1_L: only the filtered pair table.
- `results/plane_overlap.tsv`: crop 0516 holds 13 of the 35 points of the test plane 226L z485, and crop 2216
  holds 3 of the 7 points of plane z2214. Step 5 reports T with and without these points.
- `results/set_c.tsv`: set C, the 5 basal crops of M_AMD_000126_R (length fraction 0.81-0.91) with the viable
  IHC_v11 ids that Martin listed. Use: find row instances that are not IHCs. The IHCs there are only partly
  segmented, so they are no shape reference.

### Endpoints and decision rules

`endpoints.py` holds the frozen definitions (2026-12-07):
- Count convention: project the reference centroids (cells with 5000 px or more) and the output anchors onto the
  1 um row path. Count both in the same interval: the runs of the path inside the crop box, each shortened by
  half the median spacing of the species at both ends (mouse 8.77 um, gerbil 10.50 um).
- Cochlea count: signed relative error per animal, sum(output) / sum(reference) - 1.
- Local count: absolute count error per crop, per 10 reference cells.
- Instances: F1 at IoU 0.5 (0.75 secondary) after the size rule. A label covers a cell if it holds 30% or more
  of the cell. A merge is a label that covers two or more complete cells. A split is a complete cell that two or
  more labels cover. Both are given per 10 complete cells. The cause of a missed complete cell (best IoU 0.5 or
  less) is model miss, row filter, merge, split or boundary.
- Synapses: `map_and_filter_detections` (3 um) assigns the same detections to the reference cells and to the
  row labels. Eligible cells E are complete cells whose 3 um shell is inside the crop. The output cells are the
  row labels whose largest overlap is an E cell. Measures: the relative error of the mean synapses per IHC, and
  the cells with more than 25 synapses.
- Decision rules: the unit is the animal (mean per animal, 2000 animal bootstraps with seed 0, no CI below 3
  animals, sign test). Primary endpoint: step 1 the local count, step 2 the F1 at IoU 0.5. Margin
  (`endpoints.MARGIN`): no stratum may get worse by more than 0.25 cells per 10 reference cells (local count),
  2 percentage points (absolute bias), 0.01 (F1) or 2% (absolute synapse error). V passes if its primary delta
  has the sign of D and no stratum exceeds the margin. Never tune on V.

### Baseline of the raw rows

`evaluate_crops.py`, variant `row` (the production row, no correction); `results/baseline_summary.tsv`. Mean over
the animals, 95% CI:

| set | crops | animals | reference cells | bias | local count | F1 | F1 at 0.75 | merges | splits | synapse error |
|---|---|---|---|---|---|---|---|---|---|---|
| D | 94 | 13 | 1852 | +0.022 [-0.001, 0.043] | 0.74 [0.46, 1.04] | 0.879 [0.825, 0.930] | 0.735 | 0.48 | 0.55 | -0.020 [-0.045, 0.008] |
| V | 18 | 8 | 350 | -0.022 [-0.073, 0.025] | 0.80 [0.51, 1.08] | 0.821 [0.730, 0.907] | 0.678 | 0.74 | 0.51 | +0.048 [-0.023, 0.133] |

- Absolute bias: D 0.038, V 0.056. Absolute synapse error: D 0.093, V 0.108.
- Re-run of 2026-12-08 with the new reference of the V crop M_AMD_000112_L 0572 (section 15): only this crop
  changed. Its interval count (29), F1, merges and splits stay; the V synapse error moves from +0.048 to +0.049.
- Strata (local count, F1):
  - IHC_v11 origin: D 0.70, 0.884; V 0.69, 0.834.
  - PELCOfHC: D 1.31, 0.838; V 1.05, 0.832. These crops were selected for 15-50% flagged instances; merges 0.95
    and splits 1.07 per 10 complete cells on D (IHC_v11 train crops: 0.36 and 0.51).
  - Gerbil (2 animals, no CI): D 0.55, 0.961; V 0.82, 0.835.
  - IHC_v10 (G_LR_000234_R, 1 animal): bias +0.092 on D, +0.077 on V.
  - In sample on D: 0.70, 0.887; out of sample on D: 1.19, 0.858.
- The variant `objects` (all S3 instances; the count uses the anchors within 15 um of the row path) has a D bias
  of +0.047, a local count of 0.85 and an F1 of 0.874. The row filter removes a part of this excess.
- Missed complete cells: D 220 of 1628 (merge 185, split 28, boundary 7), V 45 of 311 (merge 43, split 1,
  boundary 1). No cell is a model miss or a row filter miss. So, in the crops, a post-processing can reach all
  missed cells, and merges are the main cause. The crops sit where the model found the row; on the test planes,
  31 of 52 FN were model misses (section 8).
- Synapses: the mean synapses per IHC agree (D 9.65 reference, 9.45 output; V 8.43, 8.37), but the output has
  more cells with more than 25 synapses (D 32 against 6, V 6 against 1). Merged labels make this tail. The
  synapse endpoint covers 68 D crops (10 animals) and 12 V crops (7 animals).
- The worst crops: M_AMD_000088_R 0735 (F1 0.24; 0.27-0.29 with IHC_v11 in section 7), M_AMD_000088_R 0176
  (0.43), M_AMD_N142_R 0875 (0.48, twisted row) and M_AMD_000112_L 0572 (V, 0.54). In-sample crops are not
  free of errors.

### Identity control and unannotated row instances

- Count convention: the reference centroids as the output give a count error of 0 in all 112 D and V crops.
- `correct_ihc_row` (module defaults) on the annotations, with the production row path cut to the crop:
  - false corrections (complete cells with a best IoU below 0.9): D 66 of 1628 (4.1%) in 22 crops, V 20 of 311
    (6.4%) in 4 crops;
  - all V false corrections are in the PELCOfHC crops (13.7%); the IHC_v11 val crops have none; gerbil 2 of 156
    on D;
  - most false corrections: N142-R 0513 (9, D), N140-R 0652 (9, V), N142-R 0768 (7, V);
  - mean absolute change of the interval count: D 0.16, V 0.17 cells per crop.
- Unannotated row instances (`results/unannotated_row_instances.tsv`): row instances in the interval with 5000
  voxels or more in the crop and less than 10% of them on annotated cells. There are 5, each in a different crop
  (G_LR_000234_R 0918 and 1344, M_AMD_000088_R 1106, M_AMD_N89_L 0537, M_AMD_N140_L 0281). Before 2026-12-08,
  instance 199 of M_AMD_000112_L 0572 was the sixth; the new reference of this crop (section 15) puts 86% of it
  on a cell, so it is a piece of an IHC.
  - Martin checked the two G_LR_000234_R crops: their annotations are complete.
  - Decision (Martin, 2026-12-07): after the check of the training data, the annotations are a credible
    reference. So the 5 instances are row instances that are not IHCs, as are the row instances that overlap no
    annotation. Steps 1 and 2 use them, with set C, as examples of row instances to remove.
  - The crops N97-L 0632 and 0216, N142-R 0875, OTOF1L 0580 and M226L 0516 had known missing cells. They have
    no unannotated row instance now: the corrections added these cells.
- M226L 0516 (set T): every row instance with 5000 voxels or more lies on annotated cells. The plane z485 is the
  second slice of the crop. There, the crop has 4 cells and the IHC_v11b row 5 labels, against 13 plane points
  in the crop box. So the crop misses cells that the model also misses.

### Set C

`results/set_c.tsv`: Martin listed 18 viable IHC_v11 ids (13 IHCs, 1 probable IHC, 2 partial cells, the halves
1704 and 1705 of one cell).
- 5 of the 18 are not in the IHC_v11b row: 1377 and 1609 (IHCs), 1608 and 1610 (partial), 1704 (half).
- 47 IHC_v11b row instances have 5000 voxels or more in a C crop. 13 match a listed id. 34 match no listed id
  (30 hold mostly an unlisted IHC_v11 id, 4 mostly IHC_v11 background). They are the candidates for row
  instances that are not IHCs. Crop `0633` (top4) has 10 of them and no listed id.

### Shape files

`shape_files.py` writes `reference_cells.tsv` (one row per annotated cell of the D, V and T crops, with the
`border` flag, the ellipsoid, the tips and the position on the tonotopic path of the production row) and
`cochleae.tsv` (one row per cochlea of these crops). State of 2026-12-07: 2428 cells (1950 complete) in 115
crops. The output folder has a README with the columns and the limits.

## 15. Step 1 of the IHC count post-processing: table-only count (not adopted)

Step 1 (2026-12-07 to 2026-12-08) asked if a count from `default.tsv` alone beats the raw row count B0 by the
frozen rules of section 14. It does on D, but not on V. Martin closed step 1 with B0 (2026-12-08): the table
alone is not sufficient, and step 2 uses the segmentation. `estimate_count.py` is the record. The package has no
table-only count. `ihc_row_quality` has a new optional argument `path`, for the production path of a refined row.

### Method

- First pass: `ihc_row_quality` with the production path (`common.production_row`), without ellipsoids.
- Reference size of a row instance: the median size of the first-pass 'normal' instances within 150 um along the
  path (fewer than 5: the plain rolling median). The classes are recomputed with it.
- Local spacing: the median gap between neighbouring normal instances within 150 um.
- `size_range`: the 1st-99th percentile of the size of the complete D cells of the other animals, relative to
  the median cell of their crop (all D: 0.649-1.424).
- Validation: one animal left out on D (13 animals). The band w of B4 comes from the other animals (0.1 in 11
  of 13 folds).

| candidate | rule |
|---|---|
| B0 | 1 per row instance (step 0) |
| B1 | the summed n_rel of the row instances and of the 'extra' objects within 15 um, rounded per stretch |
| B3 | the path length divided by the local spacing, from the first to the last row instance, rounded per stretch |
| B2 | normal 1, merged round(n_rel), a run of fragments closer than one spacing round(summed n_rel) (can be 0), off_row 0; plus gap cells between the counted units: max(0, round(gap / spacing - (n_left + n_right) / 2)) |
| B4 | B2, but a flagged unit whose summed n_rel is within w of a half integer is dropped, so the gap rule counts its cells |

Checks before the selection:
- B0 equals the step 0 count in all 94 D crops and all 18 V crops.
- Gate: the median complete annotated cell is 0.904-1.077 of the reference at the crop, per animal
  (`results/step1_reference_check_animals.tsv`).

### Result on D (out of fold)

`results/step1_summary.tsv` and `results/step1_decision.tsv`. Mean over 13 animals, 95% CI:

| candidate | bias | local count | paired delta against B0 | strata beyond the margin | passes |
|---|---|---|---|---|---|
| B0 | +0.022 [-0.001, 0.043] | 0.74 [0.46, 1.04] | | | |
| B1 | -0.003 [-0.018, 0.019] | 0.46 [0.28, 0.67] | -0.28 [-0.51, -0.06] | 0 | yes |
| B3 | -0.028 [-0.051, -0.010] | 0.63 [0.49, 0.77] | -0.11 [-0.42, 0.23] | 1 | no |
| B2 | +0.019 [0.005, 0.035] | 0.43 [0.31, 0.57] | -0.31 [-0.53, -0.10] | 0 | yes |
| B4 | +0.005 [-0.011, 0.020] | 0.37 [0.26, 0.46] | -0.37 [-0.64, -0.12] | 0 | yes |

- B2 and B4 against B1: -0.03 [-0.17, 0.11] and -0.09 [-0.25, 0.05]. So the rule "the simplest passing
  candidate" selects B1.
- Synthetic scenarios (`results/step1_synthetic.tsv`, local count; bias in brackets):

| scenario | B0 | B1 | B3 | B2 | B4 |
|---|---|---|---|---|---|
| identity (annotation spliced into the S3 row) | 0.03 (+0.4%) | 0.36 (-1.2%) | 0.66 (-2.1%) | 0.35 (+2.4%) | 0.37 (+1.5%) |
| simulated merges and splits, seeds 0-2 | 0.88 (-5.7%) | 0.69 (+1.3%) | 0.87 (-1.3%) | 0.81 (+4.7%) | 0.81 (+3.4%) |
| deletion of 1-3 row instances, seeds 0-2 | 1.43 (-8.4%) | 1.35 (-10.5%) | 0.81 (-2.7%) | 0.59 (+2.1%) | 0.54 (+0.7%) |

- The gap term: the D crops have no model miss, so D can only charge false gap cells (B2: 53 in the intervals,
  for 1852 reference cells). Annotated mouse neighbours are 1.5 spacings or more apart in 1.0-1.5% of the gaps.
  The deletion scenario shows that B2 and B4 recover removed cells, and B1 does not. In whole rows, the B2 gap
  term adds 5-158 cells per D/V cochlea (G_EK_000233_L 158, N97_L 96, N142_R 89).
- Martin (2026-12-07): if B1 is adopted, report the gap cells apart from it. The synapse detection mask also
  misses the gaps, so a denominator of synapses per IHC must not include gap cells.
- Cases (`step1_cases.tsv`): the 3 unannotated D row instances are fragments (n_rel 0.20-0.42); B2 counts them
  as 0. Of the 34 set C row instances on no listed id, 23 are 'normal' or 'merged' in the table. So the table
  does not find row instances that are not IHCs, except small fragments.

### V (once): B1 fails

`results/step1_validation_*.tsv`: local count B0 0.80, B1 0.95; paired delta +0.15 [-0.62, +1.36] (D: -0.28).
5 of 8 animals improve, 1 gets worse, 2 do not change. 5 stratum rows exceed the margin (all, IHC_v11 val,
mouse, IHC_v11b, out of sample). The cause is one crop, M_AMD_000112_L 0572, the only V crop of its animal:
B0 31, B1 43, reference 29.

New reference of this crop (Martin, 2026-12-08): the old annotation held many partial cells. The edited
annotation (`common.REFERENCE_OVERRIDES`; the IHC_v12 training data are not changed) has 30 cells (28 complete),
median 36,000 voxels (old: 29,500). No new cell has an IoU of 0.9 with an old cell. The reference count in the
interval stays 29, so V fails again (re-run). Step 0 and the shape files were re-run with it. Only this crop
changed. In the V baseline, only the synapse error moves (+0.048 to +0.049).

Diagnosis against the new reference: 14 of the 30 cells are split over two or more IHC_v11b instances. The row
instances hold 97% of the cell voxels; the pieces outside the row (126, 192, 234; below the row minimum size)
hold about 1%. Many 'normal' instances are half cells (42-67% of a cell), and single complete cells are 'merged'
(115: n_rel 1.95, IoU 0.99). The local reference is 0.57 of the reference within 500 um. So over this stretch,
half cells set the median, and every relative size is too large.

### Reference rules after the failure

`estimate_count.py reference`, B1 with other reference sizes; `results/step1_reference_rules.tsv` (D, out of
fold) and `results/step1_reference_failed_crop.tsv` (crop 0572, a diagnosis, no selection):

| reference | local count on D | paired delta against B0 | strata beyond the margin | crop 0572 (reference 29) |
|---|---|---|---|---|
| local, 150 um (B1) | 0.46 [0.28, 0.67] | -0.28 [-0.51, -0.06] | 0 | 43 |
| plain rolling median | 0.56 | -0.18 [-0.38, -0.00] | 0 | 40 |
| normal instances within 500 um | 0.81 | +0.08 [-0.19, 0.39] | 3 | 28 |
| cochlea median | 1.83 | +1.09 [0.73, 1.41] | 8 | 24 |
| species median of the annotated cells | 2.43 | +1.70 [1.34, 2.08] | 9 | 31 |
| tonotopic model (quadratic in the length fraction) | 2.36 | +1.62 [1.14, 2.14] | 9 | 28 |
| cochlea median times the tonotopic profile | 1.55 | +0.81 [0.44, 1.20] | 9 | 22 |
| guard: max(local, 0.8 x the 500 um reference) | 0.45 [0.30, 0.62] | -0.29 [-0.52, -0.07] | 0 | 33 |
| guard with 0.9 | 0.48 | -0.26 [-0.47, -0.06] | 0 | 30 |
| oracle: median annotated cell of the crop | 0.59 [0.45, 0.78] | -0.15 [-0.50, 0.18] | 2 | 28 |

- The oracle is worse than the local reference on D (gerbil 1.18 against 0.53). B1 sums segmentation voxels, so
  its reference must be the size of a whole cell in the segmentation, which differs from the annotated size per
  cochlea.
- A general or tonotopic size fails, because the IHC size varies too much (`results/step1_size_variance.tsv`,
  complete annotated cells of D and V). Mouse: animal medians 25,700-39,600 voxels; SD of the log size 0.16
  between animals, 0.33 between the crops of one animal, 0.15 between the cells of one crop; along the row 26,100
  (length fraction 0-0.2), 41,000 (0.4-0.6) and 25,000 (0.8-1.0). Gerbil: animal medians 37,400 and 46,300.
- The one-sided guard is neutral on D (D has no collapse: the local reference is 0.73-2.96 of the 500 um
  reference at the crops; crop 0572: 0.57). A two-sided guard is worse (2 strata beyond the margin). The guard
  came from the V failure, so V cannot confirm it, and the test planes cannot test a table-only count.
- Collapse check of 72 rows (`results/step1_collapse.tsv`; LaVision-M03 has no processing entry): the local
  reference is below 0.8 of the 500 um reference for a median 3.8% of the row instances in the IHC_v11b rows
  (up to 21.8%, M_LR_000226_L), and 10.6% in the IHC_v4b rows (up to 27.8%, M_AMD_N162_R). The guard changes
  the B1 count of a whole row by up to -6% (IHC_v11b) and -16% (IHC_v4b).

### Consequences for step 2

- Size alone cannot tell a stretch of half cells from a stretch of small cells. The 3D correction must decide
  merges and splits from the segmentation (tips, contacts), as the to-do plans.
- The collapse flag (local reference below 0.8 of the 500 um reference) marks the stretches where partial cells
  are the majority. It is a screen candidate for step 2, together with the flags of `ihc_row_quality`.
- The gap cells (B2 rule) are the model misses of the count. Step 2 adds them to the corrected row cells. They
  are not part of a denominator of synapses per IHC.

## 16. Step 2 of the IHC count post-processing: 3D correction of a whole cochlea

Step 2 (2026-12-08) runs `correct_ihc_row` on whole rows through the production path. The package module
`flamingo_tools.postprocessing.ihc_cochlea_correction` plans windows along the row path, corrects each window
and stitches the windows into one label set. `correct_cochlea.py` derives the settings per fold, screens the rows,
scores the variants on the GT crops cut from the whole-row output, and runs the whole rows. The algorithm of
`correct_ihc_row` is not changed (Martin, 2026-12-08). Only its percentile settings and its tip settings come from
the fold. Result: the full-row correction C1 passes on D and on V. The frozen rule picks the screened variant C2b
by a small margin; Martin adopted C1 (2026-12-08). Step 3 is to write it as `IHC_v11b_pp1`.

### Method

- Windows: the position of a row instance is its anchor projected onto the 1 um production path. A window owns
  the instances whose position is in its core, and it holds the instances of the core and of a halo of 30 um on
  both sides (one cell length). The window box is the bounding box of these instances + 5 um; the path stretch is
  the context +- 60 um. Only the voxels of the owned instances are written, so each voxel has one writer.
  - C1 (full row): cores of 120 um.
  - C2 (screened): a core of 15 um around each flagged instance. Cores with overlapping halos merge; a core above
    120 um splits at its largest gap.
  - C2b: C2 with cores of at least 120 um.
- Stitch (`stitch_windows`): new labels get global ids above the base maximum. The component of an output label
  is the component of the base label that gives most of its voxels. Each output label of a window stands for one
  base label: for its own id if the window gives it most of the voxels of that base label, else for the base label
  that gives most of its voxels. If the window does not own that base label, the voxels go to the output label
  that holds most of the base label after its owner window. Chains resolve; two labels that go to each other
  become one label with the smaller id. If a window gives the id of a base label that it does not own to a piece
  of its own, that piece gets a new id.
- Screen: the `ihc_row_quality` classes merged, fragment, shape and off_row (ellipsoids of the row instances, the
  production path and its components, the size and axis ranges of the fold), or the collapse flag of section 15.
- Gap cells: only between neighbours on the same path component and the same table component
  (`linked_row_path(..., return_components=True)`, `ihc_row_quality(path_components=...)`). A link of
  `linked_row_path` between seed components that `refine_ihc_row` merged is never a gap (Martin, 2026-12-08).
  The step 1 gap counts did not separate them: G_EK_000233_L has 57 gap cells now (step 1: 158), M_AMD_N97_L 41
  (96), M_AMD_N142_R 10 (89).
- Settings per fold (one D animal left out; V and MWfLS use all D animals; `results/step2_settings.tsv`):
  `shape_analysis.correction_settings` on the complete D cells of the other animals, and the tip detector setting
  with the most "one tip per cell" in the tip grid of their crops. All 14 folds select the default tips
  (prominence 1.0, spacing 4.5). All D: max_cell_size 1.39, max_cell_width 1.45, max_length_axis 1.18,
  elongation 1.19-3.11, max_radius_factor 1.02, tip distance 0.31-1.0 (the upper limit is fixed).
- Development on D: only the windows whose box meets a crop box (+ the synapse halo) run. The placement is that of
  the whole row. Check: the crop scores of the whole-row runs equal those of these runs in all 94 D crops, for C1
  and C2b (`results/step2_subset_check.tsv`, 188 of 188).
- The frozen decision rules are in the to-do (2026-12-08, before the D run; `correct_cochlea.decide`): rule 1
  against C0 (F1 delta CI above 0, no stratum beyond the margin on the local count, |bias|, F1, |synapse error|);
  rule 2 "no accuracy loss" of the screened variant against C1 (no stratum beyond the margin).

### Screen

`results/step2_screen.tsv` (23 rows: 17 D/V cochleae, 6 MWfLS cochleae; all-D ranges): the screen flags 10-49%
of the row instances (median 27%). Ellipsoids and screen take 28-60 s per row. On the IHC_v11-origin D crops
(`results/step2_screen_recall.tsv`; 66 crops, 1188 row instances), 175 instances are wrong (best IoU 0.5 or less):
the screen flags 96% of them (precision 53%), and a C2 window owns all of them. C2 windows own 60% of the
instances in these crops, C2b windows 75%.

### Result on D (out of fold)

`results/step2_summary.tsv`, `results/step2_decision.tsv`, `results/step2_strata.tsv`. Mean over 13 animals,
95% CI:

| variant | bias | local count | F1 (IoU 0.5) | merges | splits | synapse error | F1 delta against C0 |
|---|---|---|---|---|---|---|---|
| C0 | +0.022 [-0.001, 0.043] | 0.74 [0.46, 1.04] | 0.879 [0.825, 0.930] | 0.48 | 0.55 | -0.020 | |
| C1 | -0.010 [-0.021, -0.000] | 0.23 [0.14, 0.30] | 0.942 [0.919, 0.963] | 0.26 | 0.27 | -0.003 | +0.062 [0.026, 0.106] |
| C2 | -0.011 [-0.022, -0.001] | 0.25 [0.16, 0.33] | 0.944 [0.923, 0.965] | 0.27 | 0.29 | -0.000 | +0.065 [0.026, 0.111] |
| C2b | -0.011 [-0.022, -0.002] | 0.22 [0.13, 0.31] | 0.948 [0.925, 0.967] | 0.26 | 0.29 | -0.002 | +0.068 [0.030, 0.114] |

- C0 equals the step 0 row scores in all 94 crops.
- Rule 1: C1, C2 and C2b pass (no stratum beyond the margin). C1 improves the F1 in 52 crops and lowers it in 12
  (false splits, for example M_AMD_N153_L 0478 and 1197; M_AMD_N97_L 1263: 1.0 to 0.67; M_AMD_OTOF2_L 1020: 1.0
  to 0.95).
- Rule 2: C2 fails against C1 in 2 strata, PELCOfHC (28 crops, 3 animals) and out of sample (38 crops, the same
  3 animals). It exceeds the margin of the |synapse error|: +0.021 [0.006, 0.044]. C2b passes: +0.0199
  [0.009, 0.038] against the margin 0.02. C2 and C2b are worse than C1 in all 3 PELCOfHC animals (mean |synapse
  error| C1 / C2 / C2b: N75 0.001 / 0.046 / 0.039, N142 0.012 / 0.018 / 0.021, N140 0.029 / 0.041 / 0.042). All
  other strata and endpoints are within the margin. The F1 of C2b against C1: +0.006 [-0.002, 0.017].
- Choice of the rule (`results/step2_choice.json`, `rule_choice`): C2b.
- Adopted (Martin, 2026-12-08; `choice`, `correct_cochlea.ADOPTED`): C1. C2b passes rule 2 by 0.00006, and the
  stitch fixes changed the rule result by more than that (next section). C2b saves no time on the whole rows when
  the screen is counted (section "Whole rows"). C1 is simpler and needs no screen.

### Stitch: two decisions about one label

Two windows can decide differently about one label: the owner of a label and the window that holds it in its
halo. The stitch had three versions. The D decision ran again after each fix:

| stitch | rule 2, PELCOfHC: |synapse error| against C1 | choice of the rule |
|---|---|---|
| 1: each window result is written as it comes | C2 +0.018 | C2 |
| 2: the voxels that a window gives to a label that it does not own follow that label | C2 +0.022, C2b +0.021 | C1 |
| 3 (final): the identity rule of the method, also for reused ids | C2 +0.021, C2b +0.0199 | C2b |

- Version 1 left small remnants. G_EK_000233_L, C2: window 43 owns label 925 and merges it into 924; window 44
  owns 924, splits it and gives 3 voxels to 925. The output kept a label 925 of 3 voxels, which broke the row
  quality of the corrected row. M_AMD_N142_R, C2: window 21 splits the neighbour 938 (owned by window 22) into
  new labels and gives 1 voxel of its owned label 951 to one of them. The D runs held 1-6 output labels below
  5000 voxels per cochlea (mostly C2, which has more window borders).
- Version 2 did not see a reused id: `correct_ihc_row` can give the id of a merged neighbour to a piece of another
  cell (M_AMD_000127_L, C2, label 1497). The stitch then joined that piece with the cell of the same id in the
  owner window. In 2 V crops, this merged two cells: M_AMD_000112_L 0572 label 118 (50,642 voxels; final stitch
  27,574 + 23,068) and M_AMD_N142_L 1038 label 802 (93,604 voxels; 42,289 + 51,315).
- `test_stitch_foreign_targets` covers five cases: a merge into a neighbour with a repartition, a split of a
  neighbour, the reuse of a merged id for a piece of a neighbour, the reuse of a foreign id for a piece of the
  window, and a mutual merge.
- The stitch versions changed the rule 2 result by more than its distance to the margin. So the rule cannot
  separate C2b and C1.
- The outputs of versions 1 and 2 are in `before_stitch_fix/` and `stitch_v2/` of the step 2 output folder
  (`correct_cochlea.DEFAULT_OUTPUT`).

### Whole rows

`results/step2_efficiency.tsv`, `results/step2_consistency_summary.tsv`, `results/step2_row_quality.tsv`
(23 rows, final stitch, 3 worker processes, S3 reads; median and range over the rows):

| | C1 | C2b |
|---|---|---|
| windows | 48 (38-88) | 80 (46-115) |
| owned row instances | 100% | 83% (37-100%) |
| wall time | 112 s (78-192) | 103 s (49-192) |
| sum of read / correction time over the windows | 39 s / 290 s | 40 s / 262 s |
| stored s0 chunks read, unique (fraction of the stored chunks) | 860 (68%) | 781 (57%) |
| reads per unique chunk (halo) | 1.83 | 2.42 |
| stitch | 0.5 s | 0.6 s |

- Ellipsoids and screen add 40 s per row to C2b (median, 28-60 s). For the 23 rows: C1 45 min, C2b 42 min +
  16 min screen. C2b with the screen is faster than C1 on 4 rows with few flags (G_LR_000234_L: 95 s against
  131 s) and slower on 19 rows. So the screen saves no time at a flag fraction of 25-50%. The wall times vary
  between runs: the C1 run of stitch version 2 took 42 min (median 103 s per row) with the same windows.
- Changed voxels per row (C1): median 1.8 million (0.26-5.7 million).
- Window consistency (`results/step2_consistency_summary.tsv`): a halo label has the same action and number of
  outputs in its neighbour window as in its owner window for 87% of 7112 labels (C1) and 84% of 10,144 (C2b). The
  owner decides; the halo result is not written.
- Row quality of the corrected row (C1, sum of 23 rows): flagged instances 3901 to 1565; row instances 14,404 to
  14,122 (-2.0%); gap cells 346 to 547; count (row + gap cells) 14,750 to 14,669 (-0.5%). Per row, the count
  changes by a median +0.55% (-19% to +5.7%). The largest change is G_LR_000234_R (IHC_v10, 161 fragments): 839
  to 663 row instances, 35 fragments. The gap cells increase because removed fragments and merged pieces open
  gaps (G_EK_000233_L: 13 removed fragments, n_rel 0.17-0.48, 57 to 84 gap cells). C2b: 14,148 row instances,
  1613 flagged, count 14,695.
- The gap cells stay apart from the row cells: the synapse detection mask misses the gaps too, so a denominator of
  synapses per IHC must not include them.
- Shape files: `row_cells_<cochlea>_<version>.tsv` for the 23 rows (14,404 row instances; 55.7% typical: class
  'normal' and one top and one bottom tip in C1). `cochleae.tsv` now has 24 cochleae and the column `row_cells`.

### Identity control and cases

- Identity control through the production path (`results/step2_identity_summary.tsv`): the annotated cells of a
  D crop replace the row voxels in the crop box; the C1 windows that meet the crop run with the fold settings.
  False corrections (complete cells with a best IoU below 0.9): 49 of 1628 (3.0%); step 0 (crop only, module
  defaults): 66 (4.1%).
- Unannotated row instances (`results/step2_instance_cases.tsv`, 5, all flagged as fragments): C1 removes 2
  (n_rel 0.16 and 0.29) and merges 1 into a neighbour (0.20). It splits 1 between its two neighbours (M_AMD_N89_L
  0537, label 326 to 325 and 328; C2b merges it) and repartitions 1 (0.50).
- Set C (126_R): of the 34 row instances on no listed id, C1 keeps 4, merges 10 into a neighbour, removes 1,
  repartitions 10 and splits 9. Of the 4 background instances, it merges 2 and repartitions 2. Of the 11 listed
  IHCs, it keeps 5, repartitions 4 and splits 2. So the correction does not find the row instances that are not
  IHCs. No clear cue, so no new variant (scope of Martin, 2026-12-08).
- MWfLS comment cases (`results/step2_comment_cases.tsv`; copied from `scripts/training/2026-10_ihc_mwfls_crops.py`
  at tag `ihc-segmentation-mwfls-record`, without the IHC_v9 cases): of 30 cases, 4 do not translate (their voxels
  are not in the IHC_v11b row, so the base row already has no such instance). C1: 16 pass, 10 fail. The C1
  failures are cell numbers off by one in merged clusters (126_L 407 and 126_R 1140: 3 for 2; 127_L 1377: 3
  for 4), unbalanced parts (126_L 385/393, 1127/1128; 126_R 1750/1992/1993), the tips of the second 126_R 0448
  case, the axis case 126_R 0751 and the kept case 126_R 1132 (94% of the voxels, limit 95%). C2b: 15 pass; it
  also fails 126_R 0293 958/1280 (2 cells for 3). The final stitch changes no C1 case result.

### V: C1 passes (scored twice)

`results/step2_validation_*.tsv`, all-D settings, the C1 windows that meet the 18 V crops. V was scored with
stitch version 2 and once more with the final stitch (Martin, 2026-12-08: a bug fix found on D and on the whole
rows, not a tuning step; the method and the settings did not change). The scores of stitch version 2 are in
`results/step2_validation_stitch2_*.tsv`.

| variant | bias | local count | F1 | merges | splits | synapse error |
|---|---|---|---|---|---|---|
| C0 | -0.022 [-0.073, 0.025] | 0.80 [0.51, 1.08] | 0.821 [0.730, 0.907] | 0.74 | 0.51 | +0.049 |
| C1, stitch version 2 | -0.065 [-0.109, -0.027] | 0.64 [0.27, 1.09] | 0.898 [0.829, 0.959] | 0.73 | 0.43 | +0.088 |
| C1, final stitch | -0.057 [-0.096, -0.020] | 0.56 [0.20, 0.96] | 0.901 [0.834, 0.960] | 0.68 | 0.43 | +0.078 |

- Final stitch: F1 delta +0.080 [0.029, 0.138] (stitch version 2: +0.077 [0.029, 0.131]). 6 of 8 animals
  improve, none gets worse. No stratum exceeds the margin (all crops: |bias| +0.000, |synapse error| -0.030). So
  V passes.
- The final stitch changes 3 V crops. M_AMD_000112_L 0572: 23 to 24 row instances in the count interval
  (reference 29), merges 8 to 7, F1 0.76 to 0.79. M_AMD_N142_L 1038: 23 to 24 (reference 24), synapse error
  +0.062 to 0.000. M_AMD_N75_L 0444: the same voxels change, with another partition; 26 to 27 (reference 27),
  the matches do not change.
- M_AMD_000112_L 0572 (the failure crop of section 15): count +2 to -5 (reference 29), merges 5 to 7, F1 0.54 to
  0.79. This crop gives most of the negative V bias. One of its four windows has a reference IHC of 53,600 voxels
  and a length axis of 14 um (the other three: 35,000-39,000 voxels, 21-22 um; median annotated cell 36,000
  voxels). That is a possible cause of the extra merges; it is not tested (V is not for tuning).

### Consequences for step 3

- Method: C1 with the all-D settings (`results/step2_settings.tsv`, fold `all_D`) and the windows of this section.
  The screen is not part of the method; it stays a quality report.
- `IHC_v11b_pp1` gets the patches of `correct_ihc_cochlea`: about 1.8 million changed voxels per row.
- The count of a cochlea is the corrected row plus the gap cells, reported apart.

## 17. Review of steps 0-2 and the check of the window references (C1r, not adopted)

A review of steps 0-2 (2026-12-08) checked the code, the use of the IHC cues in the count, and the scientific value
of the method. It found two code defects (F2, F3) and two report gaps (F5); these are fixed. It also found that a
window takes its reference IHC from its own instances only (F1). The check of these references across windows (C1r)
fails on D and is not adopted. C1 stays the method of step 3.

### Review

- Cues of the correction: size, length and width relative to the window reference, the axis field of the
  neighbours, the tips, the necks, the stacked halves, the contact and the path distance. Not used: the regular
  spacing in the partition, the apical-basal polarity of the cell, the image and the U-Net outputs.
- Axis (complete annotated D/V cells): the long axis tilts out of the plane normal to the smoothed path by a median
  of 6.3 deg (gerbil) and 7.1 deg (mouse), 95th percentile 17.8 and 27.6 deg. The angle to the axis field of the
  neighbours is smaller: median 3.2 and 4.4 deg, 95th percentile 11.4 and 15.5 deg. `_axis_field` uses the
  neighbour field, which is the stronger cue. Orthogonality to the path can help only where a stretch has no
  typical instance.
- Residual merges after C1 (output labels on 2 or more complete cells): 84 (D 62, V 22). 80 come from instances
  that `correct_ihc_row` classes 'uncertain'. So the correction finds these components, but it places the
  boundaries or the cell number wrong.
- Spacing: the nearest-neighbour spacing relative to the crop median has a CV of 6.3% (gerbil) and 9.1% (mouse);
  the volume has 10% and 15%. The spacing is the most regular property of the row, and the partition does not use
  it.
- Count: C1 lowers the count in the crop intervals by about 3.5% (D 1888 to 1823, V 350 to 336). The rule margin
  uses the |bias| per animal, so it does not show a shift of one sign.
- Venues, ranked: a spacing and phase prior in `_partition_along_path`; an unbiased count reference (one point per
  IHC in random stretches of the MWfLS rows); the orthogonality prior as a fallback; image cues (the nucleus, the
  apical-basal width profile); a watershed of the U-Net predictions.

### Fixes

- F2 `stitch_windows`: if the owner window removes a label and another window gives voxels to it, these voxels now
  go to the main output of their own base label. Before, the output kept a label made only of these voxels. Two new
  cases in `test_stitch_foreign_targets`.
- F3 `_cores`: the last core edge was lost if the largest path position was a multiple of the block length, and
  the last instance had no owner. New case in `test_plan_windows`.
- F5 reports: `endpoints.summarize` reports `bias_pooled` (sum of the outputs / sum of the references - 1).
  `endpoints.stratum_deltas` and the decision tables report the signed deltas `bias_delta` and
  `synapse_error_delta`. The frozen rules do not change. The step `summaries` writes the step 2 tables again from
  the saved crop scores; the decisions do not change.
  - C1 against C0: D signed bias -0.032, signed synapse error +0.017; V -0.034, +0.029.
  - Pooled bias: D C0 +0.019, C1 -0.016; V C0 0.000, C1 -0.040.
- Checks: with these fixes, C1 equals the step 2 C1 in all 94 D crops and in the row counts of all 23 rows.

### C1r: method

- Pass 1, `window_reference`: the reference of each window (`ihc_row_reference`) and its support, the number of
  single cells with one top and one bottom tip (`ihc_row_reference` returns it as 'support').
- `check_references`: the reference of a window is replaced by the median of the 4 nearest other supported
  windows (support 5 or more) if its support is below 5, or if its n_pixels, length_axis or length_path is outside
  0.8-1.25 times that median. The axis stays local. A window without support and with no supported window within
  300 um is 'unreliable'. The thresholds were declared before the run, from the window-to-window spread of the
  step 2 whole rows (5-95% range 0.83-1.16).
- Pass 2: `correct_ihc_row` with the checked reference (`correct_ihc_cochlea(..., reference_check=True)`).
- `correct_cochlea.py` steps `reference_develop`, `reference_whole` and `reference_cases`; tables
  `results/step2r_*.tsv`.

### C1r: result on D (out of fold)

`results/step2r_summary.tsv`, `results/step2r_decision.tsv`, `results/step2r_strata.tsv`,
`results/step2r_cell_changes.tsv`. Mean over 13 animals:

| variant | bias | pooled bias | local count | F1 (IoU 0.5) | merges | splits | synapse error |
|---|---|---|---|---|---|---|---|
| C0 | +0.022 | +0.019 | 0.74 | 0.879 | 0.48 | 0.55 | -0.020 |
| C1 | -0.010 | -0.016 | 0.23 | 0.942 | 0.26 | 0.27 | -0.003 |
| C1r | -0.016 | -0.022 | 0.27 | 0.943 | 0.31 | 0.27 | +0.006 |

- C1r against C0 passes rule 1: F1 +0.063 [0.025, 0.108].
- C1r against C1 fails rule 2: F1 +0.001 [-0.010, 0.012], and 2 strata exceed the F1 margin (PELCOfHC -0.015, out
  of sample -0.012). Complete cells: 8 fixed, 20 broken.
- 10 crops change, 6 better and 4 worse. The large losses: M_AMD_N75_R 0220 (F1 0.82 to 0.57, count 16 to 12,
  reference 21), M_AMD_N75_R 0821 (0.83 to 0.61) and M_AMD_N89_L 0537 (0.91 to 0.73, 16 to 12). In their windows,
  the own reference is small (12,500-21,000 voxels), and the check puts the neighbour median (27,700-35,000). The
  annotated cells are small there: 14,800 voxels and 14.8 um in N75_R 0220 (length fraction 0.58), 19,600 voxels
  and 12.5 um in N89_L 0537 (0.93).

### Window references against the annotated cells

306 windows meet a D crop. The table compares the own reference and the neighbour median with the median
annotated cell of the crop:

| windows | own reference closer than the neighbour median (volume) |
|---|---|
| all (306) | 51% |
| own reference 0.5-0.8 of the neighbour median (16) | 12 of 16 |
| own reference above 1.25 of the neighbour median (6) | 1 of 6 |
| replaced, support 0-1 (6) | 2 of 6 |

- A small window reference is mostly a real local change of the cell size. A large one is mostly wrong (a merged
  pair as the reference, as in the V crop 0572). The cell size changes along the row more than the window-to-window
  spread suggested.
- An asymmetric rule would fit 6 D windows, and no clean set is left to test it: the 0572 failure on V motivated
  the check, and T is for step 5. So no such rule is proposed.
- A narrow version (the neighbour reference only in the unreliable windows) has no support either. Two D crops lie
  in unreliable windows, both at the basal end of a mouse row: M_AMD_N89_L 0537 (C1r loss) and M_AMD_N97_L 1263
  (C1r gain, F1 0.67 to 1.00). The distant median comes from mid-row cells, and the basal mouse cells are smaller
  (annotated: 18,800 voxels at length fraction 0.9-1.0, 26,000-41,000 elsewhere).

### C1r: whole rows and cases

`results/step2r_row_quality.tsv`, `results/step2r_references.tsv`, `results/step2r_window_cases.tsv` (23 rows,
fold settings):

- Replaced references: 249 of 1144 windows (22%) with 2768 owned instances; 174 for a support below 5 and 75 for a
  ratio. Unreliable: 28 windows in 7 rows with 299 instances. In M_AMD_000126_R, windows 0-9 (the basal stretch
  of set C, 113 instances) have no supported window within 240-1080 um.
- Count (row + gap cells): C1 14,669, C1r 14,671; per row -2.4% to +2.2% (median +0.2%). Labels below 5000 voxels:
  C1 10, C1r 0.
- The small labels go by deletion, not by repair. In G_LR_000234_R window 50 (IHC_v10), the own reference is 4,691
  voxels. C1 splits 4 instances into 8 pieces of 2,400-4,500 voxels. With the neighbour reference (27,700 voxels),
  C1r removes 8 of the 9 owned instances. Neither result is right.
- Run time: the reference pass adds 3868 s over all windows, about half of the correction time.
- Subset runs against whole-row runs: 188 of 188 D crops equal (C1 and C1r).
- MWfLS comment cases (`results/step2r_comment_cases.tsv`): C1 16 pass, C1r 15 (new failure: M_AMD_000127_L
  1406/1407, 4 cells for 3).
- Set C (`results/step2r_instance_cases.tsv`; M_AMD_000126_R, in the unreliable windows): C1r keeps 8 of the 11
  listed IHCs (C1: 5) and removes 4 of the 38 other row instances (C1: 1). Where no local reference is valid, the
  distant reference helps, but most of the instances that are not IHCs stay.
- Diagnostic only, because this crop motivated C1r (`results/step2r_diagnostic_crop.tsv`): V crop M_AMD_000112_L
  0572 in the whole-row run (fold settings), C1 count 24 and F1 0.79, C1r 26 and 0.93 (reference 29). Its window
  27 has support 0 and an own reference of 53,600 voxels and 14.2 um (neighbour median 39,000 voxels, 24.4 um).

### Consequences

- C1 stays the method of step 3 (section 16).
- Proposal (Martin decides): step 3 runs `check_references` on the references of the C1 windows as a report only.
  This needs no extra pass and does not change the correction. The unreliable windows, and the replaced windows
  with a larger own reference, mark row stretches with a doubtful count (for example the basal stretch of
  M_AMD_000126_R).

## 18. Step 3 of the IHC count post-processing: the versioned segmentation IHC_v11b_pp1

Martin's decisions (2026-12-09):
- The check of the window references is a report only.
- A row label that C1 removes keeps its voxels and its id, with component 0.
- The record of a version is a separate file, `reproducibility/postprocessing/<cochlea>_<version>.json`. The
  processing parameter files do not change.
- The doubtful flag is only in the report tables. `default.tsv` keeps the columns of the base table.

### Method

`version_source.py`, steps `correct`, `pyramid_rule`, `build`, `check`, `upload` and `record`:

```
python version_source.py correct -o <output folder>
python version_source.py pyramid_rule -o <output folder> --cochleae <cochlea> [<cochlea> ...]
python version_source.py build -o <output folder> --cochleae <cochlea>
python version_source.py check -o <output folder> --cochleae <cochlea>
python version_source.py record -o <output folder> --cochleae <cochlea>
python version_source.py upload -o <output folder> --cochleae <cochlea> [--confirm]
```

- Correction: C1 (`correct_ihc_cochlea`, full row, section 16) with the settings of all D animals, on the 23 rows.
- Reference report: `check_references` on the references that the C1 windows used. It needs no extra pass, and the
  correction does not change. A window is `doubtful` if one of these applies:
  - it is unreliable: support below 5, and no supported window within 300 um;
  - its own n_pixels is above 1.25 times the median of its 4 neighbours.

  A smaller own reference is not doubtful, because it is mostly a real local change of the cell size (section 17).
- Version patches (`version_patches`): the patches that set the voxels of a removed label to 0 are dropped. All
  other patches stay, also the voxels that a removed label gives to a neighbour.
- Chunks: `write_label_patches` writes only the s0 chunks whose content changes. `update_pyramid` recomputes the
  chunks of s1-s6 that sample a changed chunk of the previous level, and writes them only if they change. A chunk
  with only zeros is deleted, as in the base.
- Pyramid rule (`downscale_indices`): `mobie.add_segmentation` builds each level from the previous level with
  `ResizedSource(order=0)` of bioimage-py, chunk by chunk. A coarse index i samples the fine coordinate
  i * n_in / n_out. The frame of a chunk starts one index before its first coordinate. In this frame, the coordinate
  is accumulated index by index and then rounded half up. A direct rounding of i * n_in / n_out differs from the
  stored levels near k + 0.5 (M_AMD_000126_R s1: 339 voxels). `downscale_indices` reproduces all stored chunks of
  s1-s6 of M_AMD_000126_R, M_AMD_000117_L and M_AMD_000127_L (`results/step3_pyramid_rule.tsv`).
- Table (`version_table`): a label without a changed voxel keeps its base row. The other labels are measured in
  the version with the rules of the MoBIE table (`measure_label`):
  - the bounding box with the inclusive maximum;
  - the anchor is the centroid, or the deepest voxel of the label (the maximum of its distance transform) if the
    centroid falls outside the label. This applies to 233 of the 2341 unchanged labels of M_AMD_000126_R.

  The component is that of the correction, 0 for a removed label, and that of the base for the other labels.
- Table folder `tables/<version>/`:
  - `default.tsv`: the MoBIE table, with the 12 columns of the base table;
  - `changes.tsv`: one row per row label of the base, with window, class, action and output ids;
  - `windows.tsv`: one row per window, with core, reference report (`doubtful`), owned instances and length
    fractions.
- Checks (`check`, `results/step3_check.tsv`):
  - every chunk file that the build did not write is byte-identical to the base, at all levels;
  - every chunk with a patch is the base chunk with the version patches;
  - all levels of the version follow the pyramid rule;
  - the name and `maxId` in the metadata;
  - the table against a scan of all s0 chunks: the labels, sizes and boxes, and the anchors with the MoBIE rule;
  - the row (the components of the processing entry) equals the C1 row;
  - the removed labels have component 0.
- Record (`record`): `reproducibility/postprocessing/<cochlea>_<version>.json` with the base, the method, the
  settings, the code commit and the counts. The step refuses a build from uncommitted code, or one without a passed
  check.

### Pilot M_AMD_000126_R

`results/step3_build.tsv`, `results/step3_check.tsv`:

- Row labels: keep 409, split 119, repartition 82, merge 81, remove 8. Row 699 -> 672, gap cells 30 -> 66, count
  (row + gap cells) 729 -> 738.
- Labels: 2703 in the version, 2722 in the base. 93 base ids are gone (80 merged, 13 split). 74 ids are new
  (2723-2800; 4 ids of the stitch counter have no voxels). `maxId` is 2800.
- Voxels: 5,179,702 relabeled and 17,054 set to background (trimmed). The 60,430 voxels of the 8 removed labels keep
  their id. No patch writes into the base background, so the new foreground is a subset of the base foreground.
  Step 4 needs this.
- Written chunks: s0 586 of 2983, s1 229 of 1069, s2 111 of 405, s3 48 of 160, s4 22 of 42, s5 9 of 12, s6 2 of 2.
  The build takes 30 s, the check 100 s.
- All 15 checks pass.
- Doubtful: 10 of 56 windows, all unreliable, with 113 of the 699 row instances. They form one stretch at length
  fraction 0.84-1.00, the basal stretch of set C.
- Upload (2026-12-09, with Martin's OK): the source and its table folder are in the bucket (`rclone check`: 4683 and
  3 matching files). The `dataset.json` of the bucket has the new source and its view; no other entry changed.

### Whole rows

`results/step3_row_quality.tsv`, `results/step3_references.tsv`, `results/step3_doubtful.tsv`,
`results/step3_regression.tsv`; C1 with the all-D settings on the 23 rows:

- Regression: the 6 MWfLS rows (all-D settings in step 2r too) have the same patches and the same window references
  as the C1 runs of step 2r.
- Count (row + gap cells): 14,751 -> 14,678 (row 14,404 -> 14,123, gap cells 347 -> 555); per row -19.2% to +5.7%,
  median +0.5%. G_LR_000234_R (IHC_v10) gives the -19.2% (section 16); it has no IHC_v11b base and gets no
  version. 17 rows have the step 2 count. The other 6 are D/V rows that step 2 ran with the fold settings (F6);
  they differ by 1-4 cells, 14,678 against 14,669 in all.
- Removed row labels: 146, of which 90 in G_LR_000234_R. Labels below 5000 voxels: 10.
- Run time: 2913 s for the 23 rows (3 workers), 127 s per row.
- Doubtful windows: 56 of 1144, in 18 rows, with 635 of the 14,404 row instances (4.4%) and 508 output cells:
  - 28 unreliable windows in 7 rows, with 299 instances. These are the unreliable windows of step 2r.
  - 28 windows with an own reference above 1.25 times the neighbour median (median 1.38, range 1.25-3.78), with
    336 instances.
- Doubtful row fraction: 16.2% in M_AMD_000126_R, 13.6% in M_AMD_N89_L (length fraction 0.90-1.00 and two mid
  stretches), 9.3% in G_LR_000234_R; at most 7.5% in the other rows, and none in 5 rows.

### Registry of the post-processed versions

A name is never reused. A new method or new settings get a new suffix.

| version | base | method | record | cochleae | date |
|---|---|---|---|---|---|
| `IHC_v11b_pp1` | `IHC_v11b` | C1 with the all-D settings (sections 16 and 18), reference report only | `reproducibility/postprocessing/<cochlea>_IHC_v11b_pp1.json` | every cochlea with an IHC_v11b processing entry (29, on S3): M_AMD_000126_R (pilot, 2026-12-09), the other 28 in section 21 | 2026-12-09, 2026-12-10 |
| `synapse_v12_ihc_v11b_pp1` | `synapse_v12_ihc_v11b` | the base detections matched again to `IHC_v11b_pp1` (section 19) | `reproducibility/postprocessing/<cochlea>_synapse_v12_ihc_v11b_pp1.json` | the 10 cochleae with `synapse_v12_ihc_v11b` (on S3): M_AMD_000126_R (pilot), the other 5 MWfLS cochleae and M_LR_000226/227 (section 21) | 2026-12-09, 2026-12-10 |

## 19. Step 4 of the IHC count post-processing: the synapses of IHC_v11b_pp1

Martin's decisions (2026-12-09):
- The whole-cochlea checks use the 6 MWfLS cochleae. Only M_AMD_000126_R goes to S3. The other 5 get a local build
  of the version (step 3 code) and stay local until step 5. M_LR_000226/227 stay out: they are test cochleae and have
  no correction.
- The preparation for IHC_v12 (the detections outside the IHC_v11b mask) moves to step 6. No IHC_v12 cochlea exists.
- The tail of the synapse count in the whole-cochlea reports is relative: a cell with more than 2 times the median
  count of its 21 nearest row cells. The crop endpoint of steps 0-2 keeps `endpoints.MANY_SYNAPSES` (25).

### Method

`synapse_version.py`, steps `match`, `check`, `analyse`, `upload`, `readers` and `record`, in the output folder of
step 3:

```
python version_source.py build -o <output folder> --cochleae <cochlea> [<cochlea> ...]
python version_source.py check -o <output folder> --cochleae <cochlea> [<cochlea> ...]
python synapse_version.py match -o <output folder> [--cochleae <cochlea> ...]
python synapse_version.py check -o <output folder> [--cochleae <cochlea> ...]
python synapse_version.py analyse -o <output folder> [--cochleae <cochlea> ...]
python synapse_version.py upload -o <output folder> --cochleae <cochlea> [--confirm]
python synapse_version.py readers -o <output folder> --cochleae <cochlea>
python synapse_version.py record -o <output folder> --cochleae <cochlea>
```

- No new detection. The version only relabels or removes base voxels, so its foreground is a subset of the base
  foreground. Thus the base table `synapse_v12_ihc_v11b/default.tsv` (every detection within 3 um of a base voxel)
  holds every detection within 3 um of a version voxel. `match` matches the base table again to the s0 labels of the
  version with the production rule (`map_and_filter_detections`, nearest voxel, 3 um). The table keeps the columns,
  the order and the 4 decimals of the base table.
- The to-do planned an incremental match (a merge remaps the ids; the other changes are matched again in their
  windows). It is not necessary: the full match takes 13-28 s per cochlea.
- Spot intensity: the rows of the base table `CTBP2_synapse-v12-ihc-v11b_spot-intensity.tsv` for the kept spots, as
  `CTBP2_synapse-v12-ihc-v11b-pp1_spot-intensity.tsv`. The measures depend only on the spot position and the CTBP2
  image. The shell of a spot leaves out the cores of all base spots.
- Checks (`check`, `results/step4_check.tsv`):
  1. the match of the base table to the base volume gives the base table (ids equal, distances within 1e-4 um);
  2. the version has no foreground voxel where the base has background, on every chunk that the build wrote (the
     other chunks are byte-identical, step 3 check);
  3. the spots of the version are base spots at the same position;
  4. no distance gets shorter, and a spot drops out only if its base label lost voxels;
  5. a spot of a label without a changed voxel keeps its label and its distance;
  6. every matched id is a label of the version table;
  7. the spot-intensity rows are the base rows.
- Analysis (`analyse`): the row cells of the base and of the version, and the synapses that count for them
  (`counted_synapses`, `add_synapses_per_ihc` of `scripts/figures/data.py`). Gap cells are not in the
  denominator. The relative size `n_rel` comes from `ihc_row_quality` on the production path of the base. The length
  fraction comes from the tonotopic path of the base (`shape_files.tonotopic_path`), so both versions have the same
  bins. Typical cells: the base cells of the shape files with the class normal and one top and one bottom tip.
- `readers`: `get_mapped_table` and `get_synapse_table` on the uploaded sources (the figure readers; needs the
  `IHC_v11b_pp1` entry in `util.COCHLEA_DICT`).
- `record`: `reproducibility/postprocessing/<cochlea>_synapse_v12_ihc_v11b_pp1.json`. It refuses a match from
  uncommitted code or without a passed check.

### Result

`results/step4_{match,check,summary,bins,transitions,typical,readers}.tsv`; the cells in
`<output folder>/step4_cells.tsv`.

- Local builds of 126_L, 127_L, 127_R, 137_L and 137_R: all 15 step 3 checks pass (`results/step3_check.tsv`).
- Match: 1 of 46,248 detections drops out (137_R); 5,515 change their IHC. All 7 checks pass in all 6
  cochleae.
- Row (6 cochleae): 3583 -> 3599 cells; 39,552 -> 39,491 synapses. Per detection: 38,644 stay with their row cell,
  5,515 go to another row cell, 170 leave the row (removed labels, component 0), 266 come into the row (pieces that
  the correction merged into a row cell), 1,652 stay outside the row.
- Synapses per IHC, base -> version:

  | cochlea | cells | mean | SD | no synapse | > 2x local | > 25 | rho with n_rel |
  |---|---|---|---|---|---|---|---|
  | M_AMD_000126_L | 589 -> 599 | 11.15 -> 10.97 | 6.8 -> 4.8 | 29 -> 6 | 20 -> 2 | 15 -> 3 | 0.44 -> 0.23 |
  | M_AMD_000126_R | 699 -> 672 | 12.68 -> 13.19 | 11.1 -> 8.2 | 132 -> 55 | 42 -> 8 | 68 -> 40 | 0.39 -> 0.23 |
  | M_AMD_000127_L | 540 -> 542 | 12.61 -> 12.55 | 9.8 -> 7.9 | 52 -> 29 | 32 -> 17 | 49 -> 32 | 0.37 -> 0.25 |
  | M_AMD_000127_R | 527 -> 506 | 9.32 -> 9.71 | 6.6 -> 5.3 | 59 -> 25 | 31 -> 7 | 9 -> 2 | 0.37 -> 0.22 |
  | M_AMD_000137_L | 602 -> 640 | 6.05 -> 5.69 | 4.6 -> 3.8 | 65 -> 45 | 49 -> 22 | 3 -> 0 | 0.30 -> 0.11 |
  | M_AMD_000137_R | 626 -> 640 | 13.98 -> 13.59 | 10.1 -> 5.7 | 54 -> 14 | 34 -> 3 | 46 -> 12 | 0.41 -> 0.22 |

  - The mean changes by -5.9% to +4.2% per cochlea; the mean of the 6 cochleae is 10.97 -> 10.95.
  - The cells above 2 times the local median go from 208 (5.8%) to 59 (1.6%), the rate of the typical cells.
  - The correlation with the absolute size (n_pixels) is lower in 5 cochleae and higher in 127_R (0.70 -> 0.77).
    The absolute size follows the tonotopy.
- Tonotopic bins (0.1 of the length fraction, `step4_bins.tsv`): the median absolute change of the mean is 0.43
  synapses per IHC, the largest 4.1. The 7 bins with a change above 2 also change their cell count by 7-15 cells:
  the correction splits or merges cells there, and the synapses stay.
- Doubtful windows (step 3): 126_R 113 -> 71 cells with 1.3 -> 2.0 synapses per IHC (the basal stretch, lf 0.84-1.00);
  the other cochleae have 10-23 cells in doubtful windows.
- Synapse limit (`step4_typical.tsv`, 1,686 typical base cells): mean 11.6, 95th percentile 22, 99th percentile 29.
  Above 20: 7.7% (126_R 17.9%, 127_L 22.4%); above 25: 2.0%; above 2 times the local median: 1.7% (0-2.9% per
  cochlea). A fixed limit of 20 marks mostly normal cells where the mean is high (126_R lf 0.1-0.5, 127_L lf 0.2-0.5:
  17.6-24.7 synapses per IHC in the version). The relative limit separates the merges best: base 5.8% against 1.7%.
- Pilot M_AMD_000126_R on S3 (2026-12-09, with Martin's OK): the table folder (2 files) and the spot source in the
  `dataset.json`; no other entry changed. The readers on the uploaded sources give the local counts: 672 cells,
  8,864 synapses, 13.19 synapses per IHC, no synapse without a CTBP2 signal.

## 20. Step 5 of the IHC count post-processing, part T: the frozen test of C1 on IHC_v11b

Martin's decisions (2026-12-09):
- This round covers the test set T only. The application of steps 3 and 4 to the other IHC_v11b cochleae follows
  after Martin has seen the T result. No upload in this round.
- T gets a pass/fail rule. The rule is committed with the code before the one T run.
- The comparison of the table-only count with the 3D correction per 100 um stretch is dropped: step 1 was not
  adopted.

### Data

- Planes (primary): the 12 consensus planes of `run_evaluation.py` (M_LR_000226_L/R, M_LR_000227_L/R; 2 animals,
  320 points, matching tolerance 5 px).
  - C0: the IHC_v11b production row (`common.production_row`). It must give the key `v11b` of
    `reproducibility/model_accuracy/IHC_3D.json` in each plane (gate 1).
  - C1: the whole-row correction with the settings of all D animals, the method of `IHC_v11b_pp1`. The C1 planes
    from the patches must equal the planes of the local version, masked to component 1 (gate 2).
- Crops (description only): the 3 crops of set T (M226L 0516, 2021, 2216). They are IHC_v11 train crops, so they
  are in sample for the weights. They hold 11 complete cells. `synapse_v3` covers them.
- Whole rows (consistency, no ground truth): C1 on the 4 test rows, local versions `IHC_v11b_pp1` (the 15 checks of
  step 3), the re-match of the S3 tables `synapse_v12_ihc_v11b` (the 7 checks of step 4), and synapses per IHC
  before and after.

### Rule (frozen 2026-12-09, before the run)

- Unit: the plane. T has 2 animals, so there is no animal CI.
- Primary: the pooled F1 at the plane points (summed TP, FP and FN, the measure of IHC_3D.json), C1 - C0.
- Model misses: points without a C0 row object within 5 px. C1 adds no foreground, so it cannot reach them.
- Adjusted count bias of a variant: sum(n_objects - (n_points - misses_C0)) / sum(n_points - misses_C0).
- T passes if:
  1. the pooled F1 delta is above 0;
  2. |adjusted bias C1| <= |adjusted bias C0| + 0.02 (the margin of step 0);
  3. no cochlea (pooled over its planes) loses more than 0.01 F1.
- Description, not part of the rule: a 95% CI of the pooled F1 delta from 2000 plane bootstraps (seed 0), a sign
  test over the planes, the unadjusted bias, the causes of the missed points (model miss, merge), the points in the
  doubtful windows of step 3, and a sensitivity check without the 16 points in the T crop boxes
  (`results/plane_overlap.tsv`). This check removes these points and the plane objects whose centroid lies in a
  crop box.
- If T fails, step 5 stops, and Martin decides.

### Method

`frozen_test.py`:

```
python frozen_test.py whole      # C1, local versions and synapse tables of the 4 test rows, checks of steps 3/4
python frozen_test.py planes     # C0 and C1 in the 12 planes, gates 1 and 2
python frozen_test.py crops      # the crop endpoints of steps 0-2 in the 3 T crops
python frozen_test.py synapses   # synapses per IHC of the 4 test rows (synapse_version.analyse)
python frozen_test.py decide     # the rule
python frozen_test.py key        # the key v11b_pp1 of IHC_3D.json
```

- `whole` uses the functions of `version_source.py` and `synapse_version.py` per cochlea, with the output folder of
  step 3. Its tables are `results/step5_T_*.tsv`. The step 3 and step 4 tables do not change.
- The C1 planes are in `<output folder>/planes_IHC_v11b_pp1/` (with the C0 planes), for a review in napari.
- `key` writes the C1 scores in the format of `run_evaluation.py`. The version of the test cochleae is local, so
  `run_evaluation.py` can read it only after an upload.
- The synapse tables of `synapses` have the prefix `step5_T_synapse`. The first run used `step5_T`, and its summary
  replaced the plane summary of `decide`. The re-run of `synapses` and `decide` gives the same decision.

### Result: T fails rule 3 in the frozen measure (2026-12-09)

Code commit 9a0f650 (frozen before the run). `results/step5_T_*.tsv` and `results/step5_T_choice.json`; the planes
(C0 and C1) in `<output folder>/planes_IHC_v11b_pp1/`.

- Gates: C0 gives the key `v11b` of IHC_3D.json in all 12 planes. The C1 planes from the patches equal the planes
  of the local versions in all 12 planes.
- Pooled over the 12 planes (320 points):

  | variant | TP | FP | FN | precision | recall | F1 | FN model miss / merge | bias | adjusted bias |
  |---|---|---|---|---|---|---|---|---|---|
  | C0 (= `v11b`) | 267 | 17 | 53 | 0.940 | 0.834 | 0.884 | 29 / 24 | -11.2% | -2.4% |
  | C1 | 271 | 17 | 49 | 0.941 | 0.847 | 0.891 | 29 / 20 | -10.0% | -1.0% |

- Rule:
  1. pooled F1 delta +0.0073: pass;
  2. |adjusted bias| 2.4% -> 1.0%: pass;
  3. F1 per cochlea: 226_L 0.734 -> 0.754, 226_R 0.936 -> 0.951, 227_L 0.910 -> 0.916, 227_R 0.945 -> 0.932
     (-0.0128): **fail**.
  So T fails in the frozen measure. Step 5 stopped, and Martin decided (amendment below).
- Description: plane bootstrap CI of the F1 delta [-0.004, +0.020]; 4 planes better, 1 worse, 7 equal (sign test
  p = 0.375). Without the 16 points in the T crop boxes (304 points): F1 0.902 -> 0.909 (+0.0075 [-0.004, +0.021]),
  and the same rule result. No plane point lies in a doubtful window.
- The 227_R loss: plane z1178, 2 new FP objects of 4 and 12 pixels (median plane object about 760 pixels), TP
  unchanged (33). They are the smaller parts of 2 splits (window 12, class 'uncertain'). The base labels 137 and
  139 have 2.2 and 2.1 times the median row size, so they are probably merges. C1 splits them into 1.43 + 0.74 and
  1.59 + 0.55 times the median, and the small parts touch the plane with their ends. The plane cannot show if the
  splits are right. Over all planes, C0 and C1 both have 17 FP, 4 of them below 50 pixels.
- Crops (3, in sample for the weights): C1 equals C0 in the count, the F1 (1.0, 1.0, 0.8) and the merges; the mean
  synapses per IHC of crop 2021 change from 13.00 to 13.25 (4 cells).
- Whole rows (no ground truth; the 15 + 7 checks pass in all 4 rows):

  | cochlea | count (row + gap) | flagged | doubtful | synapses | mean | SD | no synapse | > 2x local | > 25 | rho with n_rel |
  |---|---|---|---|---|---|---|---|---|---|---|
  | M_LR_000226_L | 630 -> 601 | 253 -> 50 | 2 windows, 5.0% | 8667 | 13.91 -> 15.21 | 10.1 -> 4.6 | 100 -> 5 | 37 -> 5 | 56 -> 18 | 0.55 -> 0.46 |
  | M_LR_000226_R | 643 -> 644 | 46 -> 23 | 0 | 8247 | 13.03 -> 13.07 | 4.9 -> 4.4 | 17 -> 10 | 8 -> 5 | 7 -> 0 | 0.24 -> 0.19 |
  | M_LR_000227_L | 620 -> 645 | 63 -> 10 | 0 | 8861 | 14.29 -> 13.85 | 5.7 -> 3.6 | 14 -> 0 | 2 -> 1 | 33 -> 1 | 0.31 -> 0.24 |
  | M_LR_000227_R | 637 -> 637 | 35 -> 5 | 0 | 8910 | 14.01 -> 14.01 | 4.9 -> 4.1 | 15 -> 5 | 6 -> 5 | 13 -> 2 | 0.28 -> 0.21 |

  - The row synapses do not change. 36 detections leave the row, 53 come in, and 2,724 go to another row cell.
  - 226_L: the base row has many fragments (253 flagged instances, 100 cells without a synapse). C1 removes 53 row
    instances (623 -> 570), so the mean goes up by 9.3%. The planes do not test this drop: the 3 planes of 226_L
    change by one object (frozen measure 63 -> 62, amended measure 61 -> 62, against 59 points without model
    misses).

### Amendment: plane artifacts (Martin, 2026-12-09, after the result)

- Labels 704 and 705 have 19,480 and 26,043 voxels in 3D (0.55 and 0.74 times the row median, above the
  `min_size` 5000 of the row). The plane z1178 is the last slice of 705 and the first slice of 704, so the plane
  shows only 4 and 12 pixels.
- The plane measure has no size threshold: `compute_matches_for_annotated_slice` and `run_evaluation.py` count every
  label in the plane. All keys of IHC_3D.json count such slivers, `v11b` too.
- 7 objects below 50 pixels match a point in C0 and in C1. A size filter before the matching would remove these
  true positives.
- Martin's decision: an object with fewer than 50 pixels in the plane that matches no point is an artifact. It is no
  FP and no object (`frozen_test.ARTIFACT_SIZE`, column `fp_artifact`). The rule applies to C0 and C1 alike. 50 pixels
  is the gap in the data: the unmatched objects of T have 2-49 or 75 and more pixels (median plane object about 760
  pixels). The frozen rule decides on this amended measure. The frozen measure stays in the tables (column
  `measure`). The amendment came after the result. A read-only check before the decision showed the same rule
  result for every threshold of 20-80 pixels.
- The key `v11b_pp1` of IHC_3D.json uses the standard measure, so it is comparable to the other keys: precision
  0.941, recall 0.847, F1 0.891 (`v11b`: 0.940, 0.834, 0.884).

Result in the amended measure (`fp_artifact`: C0 4, C1 4, among them 704 and 705):

| variant | TP | FP | FN | precision | recall | F1 | adjusted bias |
|---|---|---|---|---|---|---|---|
| C0 | 267 | 13 | 53 | 0.954 | 0.834 | 0.890 | -3.8% |
| C1 | 271 | 13 | 49 | 0.954 | 0.847 | 0.897 | -2.4% |

- Rules: 1 F1 delta +0.0074 (pass); 2 |adjusted bias| 3.8% -> 2.4% (pass); 3 F1 per cochlea 226_L 0.745 -> 0.754,
  226_R 0.943 -> 0.958, 227_L 0.915 -> 0.921, 227_R 0.945 -> 0.945 (pass). **T passes.**
- Description: plane bootstrap CI of the F1 delta [0.000, +0.017]; 3 planes better, 0 worse, 9 equal (sign test
  p = 0.25). Without the 16 overlap points: F1 0.908 -> 0.916.
- Per cochlea, the adjusted bias of 226_L moves away from 0 (+3.4% -> +5.1%); the rule uses the pooled bias.

## 21. Step 5 of the IHC count post-processing, part A: the application of IHC_v11b_pp1

Martin's decisions (2026-12-10, after T):
- Every cochlea with an IHC_v11b processing entry gets `IHC_v11b_pp1`: 28 cochleae besides the pilot. C1 runs on
  the 3 rows without a correction (M_AMD_000117_L, M_AMD_N179_L, M_AMD_N179_R). The other rows use their C1 run of
  step 3 (`correct`). G_LR_000234_R stays out (IHC_v10).
- Synapse versions only where `synapse_v12_ihc_v11b` is on S3: the 5 other MWfLS cochleae and the 4 T cochleae.
  M_AMD_000117_L and M_AMD_N179_L/R have only v11 and v3 tables (CTBP2 and Homer1). They get no synapse version.
- The figure readers select the version with `plot_mwfls.py --synapse_model v12_pp1`. `SYNAPSE_DICT` does not
  change.

### Method

`apply_version.py`, in the output folder of step 3:

```
python apply_version.py correct              # C1 on the rows without a correction; row counts, doubtful windows
python apply_version.py build                # the versions and the 15 checks of step 3
python apply_version.py synapses             # the synapse versions, the 7 checks of step 4, the step 4 analysis
python apply_version.py upload [--confirm]   # per cochlea the version, then its synapse version
python apply_version.py readers              # S3 tables = local tables; figure readers = local counts
python apply_version.py record               # the record files
```

- The script calls the functions of `version_source.py` and `synapse_version.py` per cochlea. Its tables are
  `results/step5_A_*.tsv`. The tables of steps 3, 4 and 5T do not change.
- The versions of the 4 T cochleae (`frozen_test.py whole`, commit 9a0f650) are the tested versions. They get the
  checks again, but no new build and no new match. The build code did not change after 9a0f650. A further check
  confirms that their S3 base synapse tables did not change after the match.
- The 5 MWfLS versions of step 4 ran with uncommitted code. They are built and matched again at a commit. Their
  patches, `maxId` and written chunks equal the step 4 builds.
- Upload pre-flight (new in `version_source.upload` and `synapse_version.upload`): before the copy, a repair preview
  of the bucket may register no source but the version itself. Otherwise the upload stops before it copies
  anything. Before this change, a refused registration (`check_repair`) left unregistered data in the bucket.
- G_LR_000234_L has 3 data folders without a source: `tables/IHC_v5`, `tables/IHC_v6` and `tables/SGN_v2_DA`. Each
  is a segmentation table without a volume in the bucket. The repair skips such a folder, because a MoBIE
  segmentation needs image data. So the 3 folders stay unlisted, and the repair registers only `IHC_v11b_pp1`.

### Result

Builds and checks (`results/step5_A_{build,check}.tsv`): 24 builds at 5f338b4, the 4 T builds of 9a0f650. All 15
checks pass in all 28 cochleae.

Count (row + gap cells), `results/step5_A_{row_quality,doubtful}.tsv`:

| cochlea | row | gap cells | count | change | flagged | removed | doubtful windows |
|---|---|---|---|---|---|---|---|
| G_EK_000233_L | 871 -> 831 | 57 -> 84 | 928 -> 915 | -1.4% | 179 -> 111 | 13 | 7 / 88, 7.5% |
| G_LR_000234_L | 727 -> 701 | 20 -> 26 | 747 -> 727 | -2.7% | 59 -> 30 | 5 | 0 / 67 |
| M_AMD_000088_R | 603 -> 564 | 9 -> 19 | 612 -> 583 | -4.7% | 243 -> 43 | 1 | 1 / 43, 1.3% |
| M_AMD_000112_L | 507 -> 495 | 2 -> 13 | 509 -> 508 | -0.2% | 230 -> 54 | 1 | 3 / 38, 6.3% |
| M_AMD_000117_L | 577 -> 548 | 12 -> 34 | 589 -> 582 | -1.2% | 270 -> 109 | 4 | 3 / 45, 7.8% |
| M_AMD_000126_L | 589 -> 599 | 16 -> 27 | 605 -> 626 | +3.5% | 145 -> 41 | 2 | 1 / 46, 2.7% |
| M_AMD_000127_L | 540 -> 542 | 8 -> 9 | 548 -> 551 | +0.5% | 175 -> 49 | 2 | 1 / 42, 3.9% |
| M_AMD_000127_R | 527 -> 506 | 9 -> 21 | 536 -> 527 | -1.7% | 221 -> 78 | 2 | 2 / 38, 3.6% |
| M_AMD_000137_L | 602 -> 640 | 14 -> 11 | 616 -> 651 | +5.7% | 158 -> 67 | 0 | 1 / 48, 1.7% |
| M_AMD_000137_R | 626 -> 640 | 11 -> 27 | 637 -> 667 | +4.7% | 207 -> 85 | 7 | 2 / 51, 3.5% |
| M_AMD_N140_L | 635 -> 642 | 4 -> 9 | 639 -> 651 | +1.9% | 65 -> 32 | 1 | 1 / 50, 2.7% |
| M_AMD_N140_R | 643 -> 613 | 0 -> 9 | 643 -> 622 | -3.3% | 122 -> 29 | 0 | 0 / 46 |
| M_AMD_N142_L | 561 -> 566 | 4 -> 9 | 565 -> 575 | +1.8% | 125 -> 22 | 0 | 0 / 43 |
| M_AMD_N142_R | 610 -> 594 | 10 -> 17 | 620 -> 611 | -1.5% | 138 -> 46 | 3 | 3 / 50, 5.4% |
| M_AMD_N153_L | 628 -> 661 | 14 -> 9 | 642 -> 670 | +4.4% | 108 -> 49 | 0 | 0 / 46 |
| M_AMD_N179_L | 421 -> 428 | 69 -> 91 | 490 -> 519 | +5.9% | 275 -> 193 | 0 | 8 / 43, 15.2% |
| M_AMD_N179_R | 567 -> 574 | 32 -> 39 | 599 -> 613 | +2.3% | 104 -> 44 | 2 | 0 / 50 |
| M_AMD_N75_L | 580 -> 602 | 10 -> 11 | 590 -> 613 | +3.9% | 120 -> 50 | 0 | 0 / 45 |
| M_AMD_N75_R | 508 -> 530 | 29 -> 35 | 537 -> 565 | +5.2% | 149 -> 64 | 1 | 1 / 42, 2.0% |
| M_AMD_N89_L | 640 -> 638 | 27 -> 43 | 667 -> 681 | +2.1% | 258 -> 128 | 1 | 8 / 48, 13.6% |
| M_AMD_N97_L | 620 -> 574 | 41 -> 54 | 661 -> 628 | -5.0% | 182 -> 56 | 8 | 5 / 50, 4.4% |
| M_AMD_OTOF1_L | 596 -> 594 | 10 -> 15 | 606 -> 609 | +0.5% | 176 -> 134 | 1 | 3 / 46, 6.9% |
| M_AMD_OTOF2_L | 634 -> 636 | 4 -> 9 | 638 -> 645 | +1.1% | 107 -> 97 | 0 | 1 / 48, 2.4% |
| M_LR_000226_L | 623 -> 570 | 7 -> 31 | 630 -> 601 | -4.6% | 253 -> 50 | 3 | 2 / 43, 5.0% |
| M_LR_000226_R | 633 -> 631 | 10 -> 13 | 643 -> 644 | +0.2% | 46 -> 23 | 0 | 0 / 49 |
| M_LR_000227_L | 620 -> 640 | 0 -> 5 | 620 -> 645 | +4.0% | 63 -> 10 | 0 | 0 / 47 |
| M_LR_000227_R | 636 -> 636 | 1 -> 1 | 637 -> 637 | +0.0% | 35 -> 5 | 0 | 0 / 48 |
| M_LR_000249_R | 619 -> 620 | 13 -> 13 | 632 -> 633 | +0.2% | 112 -> 64 | 0 | 2 / 48, 3.4% |

- 28 rows: count 17,386 -> 17,499 (row 16,943 -> 16,815, gap cells 443 -> 684). Per row, the median change is +0.5%
  (-5.0% to +5.9%). Flagged instances (`ihc_row_quality`): 4,325 -> 1,763. Removed row labels: 57.
- Doubtful windows: 55 of 1,348 in 19 rows, with 584 of the 16,943 row instances (3.4%). The largest fractions are
  M_AMD_N179_L 15.2% (8 windows, 6 unreliable) and M_AMD_N89_L 13.6% (as in section 18).
- The 3 new rows: M_AMD_000117_L 589 -> 582, M_AMD_N179_L 490 -> 519, M_AMD_N179_R 599 -> 613. M_AMD_N179_L has the
  weakest base row (275 of 421 instances flagged, 69 gap cells), and 193 stay flagged.
- The OTOF cochleae keep most of their flags (176 -> 134, 107 -> 97; 24% and 9% fewer). M_AMD_N179_L loses 30%,
  G_EK_000233_L 38%, and the other 24 rows 43-86%.

Synapses per IHC (`results/step5_A_synapse_{check,summary,bins,transitions}.tsv`; all 7 checks of step 4 pass in the
9 cochleae; the step 4 and step 5T numbers repeat):

| cochlea | cells | row synapses | mean | SD | no synapse | > 2x local | rho with n_rel |
|---|---|---|---|---|---|---|---|
| M_AMD_000126_L | 589 -> 599 | 6570 -> 6570 | 11.15 -> 10.97 | 6.8 -> 4.8 | 29 -> 6 | 20 -> 2 | 0.44 -> 0.23 |
| M_AMD_000127_L | 540 -> 542 | 6809 -> 6804 | 12.61 -> 12.55 | 9.8 -> 7.9 | 52 -> 29 | 32 -> 17 | 0.37 -> 0.25 |
| M_AMD_000127_R | 527 -> 506 | 4914 -> 4914 | 9.32 -> 9.71 | 6.6 -> 5.3 | 59 -> 25 | 31 -> 7 | 0.37 -> 0.22 |
| M_AMD_000137_L | 602 -> 640 | 3642 -> 3642 | 6.05 -> 5.69 | 4.6 -> 3.8 | 65 -> 45 | 49 -> 22 | 0.29 -> 0.11 |
| M_AMD_000137_R | 626 -> 640 | 8753 -> 8697 | 13.98 -> 13.59 | 10.1 -> 5.7 | 54 -> 14 | 34 -> 3 | 0.41 -> 0.22 |
| M_LR_000226_L | 623 -> 570 | 8667 -> 8667 | 13.91 -> 15.21 | 10.1 -> 4.6 | 100 -> 5 | 37 -> 5 | 0.55 -> 0.46 |
| M_LR_000226_R | 633 -> 631 | 8247 -> 8247 | 13.03 -> 13.07 | 4.9 -> 4.4 | 17 -> 10 | 8 -> 5 | 0.24 -> 0.19 |
| M_LR_000227_L | 620 -> 640 | 8861 -> 8861 | 14.29 -> 13.85 | 5.7 -> 3.6 | 14 -> 0 | 2 -> 1 | 0.31 -> 0.24 |
| M_LR_000227_R | 636 -> 636 | 8910 -> 8910 | 14.01 -> 14.01 | 4.9 -> 4.1 | 15 -> 5 | 6 -> 5 | 0.28 -> 0.21 |

- 9 cochleae: cells 5,396 -> 5,404, row synapses 65,373 -> 65,312; cells without a synapse 405 -> 139; cells above
  2 times the local median 219 -> 67. The mean of the 9 cochlea means is 12.04 -> 12.07. The SD is lower in all 9.

Upload (2026-12-10, Martin's go; `results/step5_A_upload.tsv`):
- 28 IHC versions (image data and table folder) and 9 synapse table folders: `rclone check` shows 0 differences in
  all 65 folders (74,635 files).
- Each S3 `dataset.json` gets only the expected sources (`IHC_v11b_pp1`, and `synapse_v12_ihc_v11b_pp1` for the 9
  cochleae) and their views. No other entry changes. The pre-flight added nothing in any cochlea.

Readers (`results/step5_A_readers.tsv`, `results/step5_A_synapse_readers.tsv`):
- The S3 table of each of the 29 versions (pilot included) equals the local table.
- `get_mapped_table` gives the C1 row in the 10 cochleae of the figure registry. These counts are the
  `IHC_v11b_pp1` entries of `util.VALUE_DICT`: 126_L 599, 126_R 672, 127_L 542, 127_R 506, 137_L 640, 137_R 640,
  226_L 570, 226_R 631, 227_L 640, 227_R 636.
- `get_synapse_table` gives the local synapses per IHC in the 9 cochleae, and every counted synapse has a CTBP2
  signal.
- New reader entries:
  - `util.COCHLEA_DICT`: `IHC_v11b_pp1` with the components of `IHC_v11b` (127_R: [1, 2, 3, 4, 5]);
  - `plot_mwfls.SYNAPSE_MODELS["v12_pp1"]` (`--synapse_model v12_pp1`): `IHC_v11b_pp1` and
    `synapse_v12_ihc_v11b_pp1`. The supplement keeps the model generations of `v12`, because a post-processing is
    no model;
  - `scripts/validation/IHCs/run_evaluation.py`: `IHC_v11b_pp1` for the 4 T cochleae.
- The other 18 cochleae have no figure entry, so they get no reader entry.

Records: `reproducibility/postprocessing/<cochlea>_IHC_v11b_pp1.json` (28) and
`<cochlea>_synapse_v12_ihc_v11b_pp1.json` (9). The records of the T cochleae name the commit 9a0f650; the
others name 5f338b4 (IHC) and 0c16ac2 (synapses).
