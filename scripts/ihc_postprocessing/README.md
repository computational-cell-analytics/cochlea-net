# IHC count post-processing

The IHC count post-processing corrects the merged and split IHCs of an IHC row in a whole cochlea. The output is a
new segmentation source `<base>_pp1` (for example `IHC_v11b_pp1`) and its synapse table
`synapse_v12_<base>_pp1`, both on S3. The figure readers use them for the corrected IHC count and the synapses per
IHC.

This folder keeps only the code for the check of a new base (step 6, IHC_v12) and for the shape files. The full
step log of steps 0-5 (2026-12-07 to 2026-12-10), the removed scripts and all result tables are at the tag
`ihc-count-postprocessing-record`. The record files name commits that only this tag reaches. The earlier analysis
of `correct_ihc_row` (the former sections 1-13 of this README) is at the same tag.
[`doc/ihc_postprocessing.md`](../../doc/ihc_postprocessing.md) describes the method.

Run the scripts from this folder, in the `cochlea-net` environment.

## Method pp1

- C1: `flamingo_tools.postprocessing.ihc_cochlea_correction.correct_ihc_cochlea` corrects the row in windows of
  120 um along the 1 um row path, with a halo of 30 um. Each window runs `correct_ihc_row`. Each voxel has one
  writer, and the stitch joins the window outputs into one label set.
- The row is the production row of the processing entry of the base (`common.production_row`).
- The settings are in [`reproducibility/postprocessing/pp1_method.json`](../../reproducibility/postprocessing/pp1_method.json).
  They come from the complete annotated cells of the set D (step 2, fold `all_D`). They are relative to the
  reference IHC of each window, so they do not depend on the model. `test_postprocessing_records.py` checks that
  every `*_pp1.json` record has these settings.
- A row label that C1 removes keeps its voxels and its id, with component 0. The count of a cochlea is the
  corrected row plus the gap cells. Report the gap cells apart: they are not in the denominator of the synapses
  per IHC.
- The reference report (`check_references`) marks windows with a doubtful count. It does not change the
  correction.
- The synapse version is the base synapse table, matched again to the version (`map_and_filter_detections`, 3 um).
  This is exact, because the foreground of the version is a subset of the base foreground (check 2 of
  `synapse_version.check_cochlea`).
- A name is never reused. A new method or new settings get a new suffix and a new method file.
- Code fix of 2026-12-10, after the C1 runs of steps 2-5: `_partition_along_path` interpolates the column length
  at a path point without a foot point. Before, such a point had the column length 0, which is a false neck. The
  fix does not change the result: C1 on the windows of the D and V crops (IHC_v11b, 333 windows of 16 cochleae)
  gives the same voxels. Only 5 of 569 partitions had an empty path point. So the name stays pp1.

## Results of steps 0-5 (IHC_v11b)

The sets of the frozen split (`results/crop_split.tsv`; positions verified in the S3 Vglut3):

| set | crops | animals | use |
|---|---|---|---|
| D | 94 | 13 | development, one animal left out; part of the IHC_v12 training data |
| V | 18 | 8 | one confirmation per frozen method (score only with Martin's OK) |
| T | 3 crops, 12 planes | 2 | the test cochleae M_LR_000226/227: the planes of `run_evaluation.py` |

| step | date | result | decision |
|---|---|---|---|
| 0 | 2026-12-07 | Data freeze, frozen endpoints (`endpoints.py`), baseline of the raw rows C0: F1 D 0.879, V 0.821; local count error D 0.74, V 0.80 cells per 10 cells | |
| 1 | 2026-12-08 | Count from the table alone: passes D (local count 0.74 -> 0.46), fails V (0.80 -> 0.95; crop M_AMD_000112_L 0572 of half cells) | not adopted |
| 2 | 2026-12-08 | 3D correction of whole rows. C1 (full row): F1 D 0.879 -> 0.942 (+0.062 [0.026, 0.106]), V 0.821 -> 0.901 (+0.080 [0.029, 0.138]), no stratum beyond the margin. The screened C2b passed rule 2 by 0.00006 | C1 (simpler, no screen) |
| 2r | 2026-12-08 | Check of the window references (C1r): fails against C1 on D (2 strata beyond the F1 margin) | report only (doubtful windows) |
| 3 | 2026-12-09 | Versioned source `IHC_v11b_pp1`: patches of the changed s0 chunks, pyramid with the order 0 rule of `mobie`, 15 checks; pilot M_AMD_000126_R on S3 | |
| 4 | 2026-12-09 | `synapse_v12_ihc_v11b_pp1` by re-match, 7 checks. MWfLS: mean synapses per IHC 10.97 -> 10.95; cells above 2 times the local median 5.8% -> 1.6% | |
| 5 T | 2026-12-09 | 12 planes, 320 points: F1 0.884 -> 0.891; fails rule 3 (227_R -0.013, two slivers of 4 and 12 pixels). Amendment: an unmatched object below 50 pixels in the plane is an artifact. Then F1 0.890 -> 0.897, all 3 rules pass. Key `v11b_pp1` of `IHC_3D.json` | pass (amended) |
| 5 A | 2026-12-10 | 29 cochleae with IHC_v11b: count (row + gap cells) of the 28 new rows 17,386 -> 17,499 (row 16,943 -> 16,815, gap cells 443 -> 684), median +0.5% per row; 9 synapse versions; uploaded, readers checked | applied |

Kept references for step 6 (`results/`):
- `step2_validation_summary.tsv`: C0 and C1 on V for IHC_v11b. Step 2 scored the 2 V crops of G_LR_000234_R on
  IHC_v10.
- `T_IHC_v11b_pp1_{planes,summary,decision}.tsv`: T for IHC_v11b. `frozen_test.py --base IHC_v11b --key v11b`
  reproduces these files.
- `crop_split.tsv`, `plane_overlap.tsv` (the plane points in the T crop boxes) and `standard_ihc.tsv` (the
  standard IHC of `doc/ihc_postprocessing.md` and `flamingo_tools/annotation/issues.py`).

## Step 6: the check on IHC_v12

D is part of the IHC_v12 training data, so only V and T are fair.

Before step 6:
- IHC_v12 on S3 for the V cochleae and the 4 T cochleae: the segmentation, its table and a processing entry with
  the row components (`reproducibility/processing/<cochlea>_IHC.json`).
- The key of IHC_v12 in `reproducibility/model_accuracy/IHC_3D.json` (`scripts/validation/IHCs/run_evaluation.py`).
  It is the gate of C0 in T.
- For the synapse versions: `synapse_v12_ihc_v12` on S3. The detections must cover the IHC_v12 mask; this is a
  detection run, not a part of this code.

```
# V (once, with Martin's OK): C0 and C1 on the V crops, the V rule.
python correct_cochlea.py validate --base IHC_v12 -o <output folder>

# T: the versions of the 4 test cochleae (local), then the planes and the frozen rule.
python apply_version.py correct --base IHC_v12 --cochleae M_LR_000226_L M_LR_000226_R M_LR_000227_L M_LR_000227_R
python apply_version.py build --base IHC_v12 --cochleae M_LR_000226_L M_LR_000226_R M_LR_000227_L M_LR_000227_R
python frozen_test.py planes --base IHC_v12 --key v12 -o <output folder>
python frozen_test.py decide --base IHC_v12 --key v12 -o <output folder>
python frozen_test.py key --base IHC_v12 --key v12 -o <output folder>

# Application, after Martin's go: all cochleae with an IHC_v12 processing entry.
python apply_version.py correct --base IHC_v12
python apply_version.py build --base IHC_v12
python apply_version.py synapses --base IHC_v12
python apply_version.py upload --base IHC_v12              # prints the commands
python apply_version.py upload --base IHC_v12 --confirm    # only with Martin's OK
python apply_version.py readers --base IHC_v12
python apply_version.py record --base IHC_v12              # needs a build and a match at a commit
```

- The V rule: the F1 delta of C1 against C0 is positive, and no stratum exceeds the margin of `endpoints.MARGIN`.
- The T rule (frozen 2026-12-09, amended measure): the pooled F1 delta is positive, the adjusted count bias of C1
  is not worse than that of C0 by more than 0.02, and the F1 of no cochlea drops by more than 0.01. Two gates stop
  the planes step: C0 must give the key of the base, and the C1 planes must equal the local versions.
- Run times for IHC_v11b: C1 about 2 min per row (3 worker processes, S3 reads), build and check about 2 min,
  match 15-30 s.
- Then update the readers (`util.COCHLEA_DICT`, `util.VALUE_DICT`, `plot_mwfls.SYNAPSE_MODELS`,
  `run_evaluation.py`); `apply_version.py readers` prints the counts.

## Outputs and records

- Local output folder: `version_source.version_output(<base>)`. It holds the base copies (`base/`), the versions in
  the bucket layout (`mobie/`), the corrections (`corrections/`), the row counts and window reports (`correct/`),
  the build files and the synapse work files.
- S3, per cochlea:
  - `images/ome-zarr/<base>_pp1.ome.zarr`;
  - `tables/<base>_pp1/`: `default.tsv` (the MoBIE table, the columns of the base table), `changes.tsv` (one row
    per row label of the base: window, class, action, output ids) and `windows.tsv` (one row per window: core,
    reference report with `doubtful`, owned instances, length fractions). The `windows.tsv` files of
    `IHC_v11b_pp1` also have the column `replaced` of the removed reference check;
  - `tables/synapse_v12_<base>_pp1/`: `default.tsv` and the CTBP2 spot-intensity rows of the kept spots.
- Records: `reproducibility/postprocessing/<cochlea>_<source>.json` (base, method, method file, settings, code
  commit, counts). The step `record` refuses a build or a match from uncommitted code, and a version without a
  passed check.
- Result tables: `results/<base>_pp1_*.tsv` (application), `results/T_<base>_pp1_*.tsv` (T) and
  `results/validation_<base>_*.tsv` (V).

## Files

| file | content |
|---|---|
| `common.py` | method file, frozen crops, production rows, tonotopic path, S3 reads, result tables |
| `endpoints.py` | the frozen crop endpoints and decision rules of step 0 |
| `correct_cochlea.py` | C1 on a row (`run_cochlea`), the row classes, the crop scores; CLI `validate` |
| `version_source.py` | correct, build, check, upload and record of a version |
| `synapse_version.py` | match, check, summary, upload, readers and record of a synapse version |
| `apply_version.py` | CLI of the application |
| `frozen_test.py` | CLI of T |
| `shape_files.py` | CLI of the shape files |

## Shape files

`shape_files.py` prepares the analysis of the IHC shape along the tonotopic axis (a later PR). The output folder
has a README with the columns.
- `reference`: `reference_cells.tsv` (the annotated cells of the D, V and T crops, with ellipsoid, tips and path
  position) and `cochleae.tsv`.
- `rows`: `row_cells_<cochlea>_<segmentation>.tsv` (the base row instances with their class and the C1 correction
  of `IHC_v11b_pp1`) for the cochleae with a saved correction, and the extended `cochleae.tsv`. An existing file
  stays without `--overwrite`.
- The files of step 2 (23 rows) have the columns `collapse_ratio`, `collapse` and `flagged` of the removed step 1
  screen. For the D/V rows, their correction columns come from the fold settings. A rebuild uses the C1 corrections
  of `IHC_v11b_pp1` (all-D settings) and has no step 1 columns. For M_AMD_000126_R, the rebuild equals the step 2
  file in all other columns.

## After step 6

Remove the check code: `frozen_test.py`, `endpoints.py`, `correct_cochlea.validate` with the crop scores
(`score_crop`, `evaluate_set`, `read_box`, `synapse_detections`), the crop helpers of `common.py`, and
`results/crop_split.tsv`, `plane_overlap.tsv`, `step2_validation_summary.tsv` and the T and V tables. Keep
`standard_ihc.tsv` while `flamingo_tools/annotation/issues.py` and the documentation cite it. `shape_files.py` goes
with the shape PR. The application (`apply_version.py`, `version_source.py`, `synapse_version.py`, `run_cochlea`)
stays while new bases get a version.
