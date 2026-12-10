# Synapse detection models

This file records the training recipe, the decisions and the settings of every synapse detection
model. The revision scripts and reports that it summarizes are at the tag `revision-record`, in the
folder `to-do_revision/`.

## Network training

`scripts/synapse_marker_detection/train_synapse_detection.py` trains the v11 recipe by default
since 2026-10-28:

- heatmap only, with `DetectionLoss` (mean squared error) as loss and as validation metric;
- `MinPointSampler(1, 0.8)`: a patch needs two annotations, or it passes with probability 0.2;
- fixed validation patches, seeded by `--random_state`;
- the fixed target: every isolated annotation has a peak of 4, and an annotation up to 3 sigma
  outside the patch keeps its Gaussian;
- a cosine learning rate schedule from 1e-4 to zero over 3e4 iterations. Use `latest.pt`;
- the `train_val_split.json` of the data folder. For `v11`, the val crops are the consensus
  crops apex1 and base1. For `v12_train_data`, see "v12".

The patch shape is 40 x 112 x 112 and the batch size is 32. One run takes about 5.7 A100 hours.
`scripts/synapse_marker_detection/train_synapse_detection.sbatch` trains one seed. The arguments
`<WORK_DIR> v11 v11-<i> 42` give the seeds v11-1 to v11-3. The training data
`training_data/synapses/training_data/v11` holds the 29 crops of `v7`, which is stated to equal
`v5` and `v6`, and the two consensus val crops. The model, the loaders, the loss and the trainer
are in `flamingo_tools/synapse_detection/training.py`. The raw input needs no normalization,
because the U-Net starts with an InstanceNorm (`TestModelNormalization`).

**Retrain v3, v5 or v6-1 with `--legacy_recipe`.** It restores the unweighted mean squared error
over every output channel as the validation metric, redrawn validation patches, no sampler
without `--use_flow`, the old target and the plateau schedule over 1e5 iterations. Add
`--use_flow` for the heatmap and flow model of v5. The training jobs of these runs pass the flags.
They are in `to-do_revision/scripts_synapses/` at the tag `revision-record`.

**Retrain v7 to v10 from the snapshot.** Their options are removed. Check out the tag
`synapse-detection-investigation` for v7 and v10, and commit `4da9e70` for the masks of v8 and
v9. The tag also holds the full, dated record of the investigation. "Network variation" below is
its summary.

## v12

### Summary

From 2026-12-04, the synapse network is **v12-ens** at the setting **(0.15, 1)**, with one
threshold for all cohorts. v12-ens is the mean of the heatmaps of `latest.pt` of v12-1 to v12-3,
in one file: `trained_models/Synapses/synapse_detection_v12-ens.pt`. The reasons:

- v12 closes the MWfLS gap of v11. At (0.5, 1), the MWfLS test F1 is 0.865 (v11-2-latest 0.627)
  and the test v11 F1 is 0.908 (v11-2-latest 0.907).
- The ensemble is better than each seed in both domains: +0.015 F1 against v12-1 (95 % interval
  +0.004 to +0.035). It removes single-seed failures, e.g. 0.662 to 0.845 on 127_R base 0341.
- The ensemble removes the choice of a seed. The seed differences are inside the bootstrap
  interval, so the choice of one seed is arbitrary.
- The cluster run gives exactly the local counts (rule E1), so the export and the loading are
  correct.
- The threshold comes from the val crops (rule E2). Every val domain is within 0.01 of its best
  F1 from 0.09 to 0.23, but not at 0.5. The test crops agree in direction (at 0.15: F1 0.888,
  MWfLS 0.871, test v11 0.912), but they took no part in the selection.
- The cost: the prediction takes about three times longer, and each run must give the threshold
  0.15, see "Network application".

### Data and training

v12 (2026-12-01) adds 12 of the 18 MWfLS crops with the manual annotations of 2026-11-30 (one
annotator, Imaris spots on CTBP2) to the v11 data. On the 18 crops, v11-2 `latest.pt` has F1 0.50
at (0.5, 1) with the IHC filter (v3: 0.62), against 0.907 on test v11. The gap is recall: 80 % of
the missed synapses have a heatmap maximum below 0.05, so no threshold can close it. The crops must
go into the training data. The val crops must also contain MWfLS crops, because the selected
threshold follows the val data.

The data folders are `$ROOT/training_data/synapses/v12_train_data` and `v12_test_data`, built by
`scripts/training/2026-12_build_synapse_training_data_v12.py`:

| Split | Folder | Crops | Points | Content |
|---|---|---:|---:|---|
| train | `v12_train_data` | 38 | 7996 | the 29 v11 train crops; MWfLS 126_R, 137_L, 137_R |
| val | `v12_train_data` | 5 | 939 | consensus apex1, base1 (416); MWfLS 126_L (523) |
| test | `v12_test_data` | 10 | 1730 | test v11 (733); MWfLS 127_L, 127_R (997) |

- The MWfLS crops are split by animal, because the L and R ears of one animal share the stain and
  the preparation. 127 is the test animal. 126_L is the MWfLS val ear, so the consensus and the
  MWfLS val points have a similar weight in the gridsearch.
- 137_L is a train crop, although its CTBP2 contrast is low (1.30 to 1.39). v3 and v11-2 find 8 of
  its 340 points.
- The manual annotations stay as they are, after a visual check of the v11 false positives.
- Every crop has a standard name, `<cochlea>_crop_<part>_CTBP2` (for the v11 crops the
  `Standardized` name of `doc/data/synapses_v5.tsv`). The images and labels are byte copies.
  `doc/data/records/training_data_synapses_v12.tsv` maps each name to the original name. Each
  data folder has a README, `crops.tsv` and `changes.tsv`.
- The consensus labels are those of v11 (1,149 points). An older copy with 1,133 points exists;
  the build script stops if the consensus point counts differ (val 416, test 733).

Training: `scripts/synapse_marker_detection/train_synapse_v12.sbatch` (the v11 recipe, seeds v12-1
to v12-3). Evaluation: `scripts/validation/synapses/evaluate_synapse_v12.sbatch` (rules 1 and 2
below).

### The v12 decision rules

The rules were fixed on 2026-12-01, before the results:

1. Select the setting of each seed with the gridsearch on the 5 v12 val crops (TP, FP and FN
   summed over the crops, IHC filter).
2. Score the v12 test crops at (0.5, 1) and at the selected setting, and v11-2-latest and v3 at
   (0.5, 1) on the same crops. Report test v11 and MWfLS test separately.
3. v12 replaces v11-2 as the standard network if:
   1. the seed mean of the MWfLS test F1 at (0.5, 1) is higher than the F1 of v11-2-latest;
   2. the seed mean of the test v11 F1 at (0.5, 1) is at least 0.897 (v11-2-latest 0.907 - 0.01);
   3. no seed has a test v11 F1 below 0.883 (the worst v11 seed).
4. Choose the released seed by its val F1.

### The v12 result

`evaluate_synapse_v12.sbatch` ran on 2026-12-03. The baselines reproduce test v11: v11-2-latest
0.907, v3 0.876. F1 at (0.5, 1):

| Run | all | MWfLS test | test v11 |
|---|---:|---:|---:|
| v11-2-latest | 0.761 | 0.627 | 0.907 |
| v3 | 0.779 | 0.705 | 0.876 |
| v12-1-latest | 0.868 | 0.842 | 0.903 |
| v12-2-latest | 0.862 | 0.833 | 0.901 |
| v12-3-latest | 0.867 | 0.844 | 0.899 |
| v12 mean ensemble (local, see below) | 0.883 | 0.865 | 0.908 |

- Rules 3.1 to 3.3 pass:
  - The MWfLS test mean of the seeds is 0.840 (v11-2-latest 0.627).
  - The test v11 mean is 0.901 (at least 0.897).
  - The worst seed on test v11 is 0.899 (at least 0.883).
- Rule 4 chooses v12-1 (val F1 0.884; v12-3 0.878, v12-2 0.876).
- The seeds select (0.10, 1), (0.10, 1) and (0.30, 1). As for v11, the thresholds do not agree.
- The runs `<seed>-latest-val` use the selected setting, with the same weights. For v12-1, the
  selected setting gives MWfLS test +0.016 and test v11 -0.006 (apex2: 0 to 13 FP).
- The seed differences on the test crops are smaller than the paired crop bootstrap interval
  (about +-0.02).

### The v12 mean ensemble

After the v12 result, the three seeds were combined on the stored test heatmaps
(`predictions.zarr` of the `<seed>-latest` runs). This used the peak detection, IHC filter and
matching of `prediction.py` and `run_evaluation.py`. The seed rows reproduce `synapses.json` for
all 30 pairs of seed and crop.

- The mean of the three heatmaps gives F1 0.883 at (0.5, 1). This is +0.015 against v12-1 (95 %
  bootstrap interval +0.004 to +0.035).
  - MWfLS test: 0.865 (TP 833, FP 96, FN 164).
  - Test v11: 0.908 (TP 620, FP 13, FN 113).
  - It is better than each seed in both domains.
  - On the crop 127_R base 0341, v12-1 gets 0.662 and the ensemble 0.845.
- A 2-of-3 vote of the detections gives no gain (+0.001). The seeds miss the same synapses, and a
  vote only removes detections. The union of the detections gives 0.890 at 0.5, but 0.866 on
  test v11 at 0.1.
- For a single seed, the MWfLS test F1 rises up to the lowest threshold of the grid (0.05). The
  test v11 F1 is flat from 0.2 to 0.6. The ensemble makes the threshold less important: on MWfLS,
  0.1 instead of 0.5 gives +0.006 (-0.005 to +0.018).

**This is a selection on the test crops.** Four combinations were scored on them: the mean heatmap
at 11 thresholds from 0.05 to 0.9, and a 2-of-3 vote, a 3-of-3 vote and the union of the
detections (within 1 um) at 0.1 and 0.5. The mean ensemble was chosen, because it is the standard
ensemble and 0.5 is the production threshold. The union has a higher F1 at 0.5, but its gain
depends on the threshold. So the rules E1 and E2 below check the ensemble again.

Decision (Martin, 2026-12-04): the v12 candidate is the mean ensemble of `latest.pt` of v12-1 to
v12-3 at (0.5, 1), with one threshold for all cohorts. After rule E2, the threshold changed to
0.15, see "The ensemble result".

- `export_ensemble` (`flamingo_tools.model_utils`) writes the ensemble as one `MeanEnsemble`
  file, `trained_models/Synapses/synapse_detection_v12-ens.pt`.
- `load_model_from_path` loads it like a single model, so the prediction code needs no change.
- The prediction takes about three times longer.

#### The ensemble rules

The rules were fixed on 2026-12-04, before the cluster results
(`scripts/validation/synapses/evaluate_synapse_v12_ensemble.sbatch`). The job prints a verdict for
each rule.

- **E1**: the run `v12-ens` on the cluster reproduces the local counts on the test crops at
  (0.5, 1): TP 1453, FP 109, FN 277 (F1 0.883), to within 0.002 F1.
- **E2**: keep (0.5, 1) if the val F1 at (0.5, 1) is within 0.01 of the best val F1. Check this
  on all 5 val crops, on the 2 consensus crops and on the 3 MWfLS crops (grid from 0.01). If a
  check fails, report it before a change of the setting.

E1 checks the implementation, not the model. The prediction gives each member of the
`MeanEnsemble` the same blocks and halo as a single seed, so the ensemble heatmap is the mean of
the stored seed heatmaps. Only the float rounding differs (GPU, order of the sum). If E1 fails, the
export or the loading has a bug. A difference of 0.002 F1 is about 3 to 7 changed detections of
1562.

E2 is the only check of the setting outside the test crops, because the val crops took no part in
the ensemble decision.

- The check is per domain, because a single seed prefers a low threshold on MWfLS and a higher one
  on iDISCO, and the decision is one threshold for all cohorts.
- The margin 0.01 is the margin of rule 3.2. It is smaller than the bootstrap interval of the seed
  differences (about +-0.02).
- E2 can fail. On the 5 val crops, v12-1 alone fails it: 0.868 at 0.5, the best is 0.884 at 0.10.
  v12-2 (0.009 below its best) and v12-3 (0.002 below) pass.
- The grid ends at 1.5, because the val F1 of each seed falls from 0.3 on (0.83 to 0.85 at 1.5).
- A failed check does not change the setting by itself. Each val domain has only 2 or 3 crops, and
  the single seeds selected different thresholds (0.10 to 0.30) on the same crops.

### The ensemble result

`evaluate_synapse_v12_ensemble.sbatch` ran on 2026-12-04 (11 min on one A100).

- **E1 passes.** On the test crops at (0.5, 1), the run `v12-ens` gives TP 1453, FP 109, FN 277
  (F1 0.883). These are exactly the local counts.
- **E2 fails** on all 5 val crops and on the MWfLS val crops:

| Val crops | Best F1 (threshold) | F1 at 0.5 | F1 at 0.15 | E2 at 0.5 |
|---|---|---:|---:|---|
| all 5 | 0.897 (0.14) | 0.885 | 0.896 | FAIL, 0.012 below |
| consensus apex1, base1 | 0.924 (0.14) | 0.919 | 0.923 | pass, 0.005 below |
| MWfLS 126_L | 0.883 (0.07) | 0.857 | 0.875 | FAIL, 0.026 below |

- All three checks pass from 0.09 to 0.23.
- A check on the test crops, not a selection: 0.15 instead of 0.5 gives F1 0.888 (TP 1495, FP 143,
  FN 235), +0.005 (paired crop bootstrap, -0.002 to +0.011). MWfLS test: 0.871, +0.006 (-0.005 to
  +0.016). Test v11: 0.912, +0.004 (-0.001 to +0.009). The direction agrees with the val crops, and
  each interval includes 0.

Decision (Martin, 2026-12-04): v12-ens replaces v11-2 as the standard network, at (0.15, 1) for
all cohorts. 0.15 is a round value in the band where all three val checks pass, next to the best
threshold of all val crops (0.14).

**Whole-cochlea runs.** Next, apply `synapse_detection_v12-ens.pt` to the iDISCO
(M_LR_000226/227) and MWfLS (M_AMD_000126/127/137) cochleae at (0.15, 1). M_LR_000227_R and the
test animal 127 have no crop in the v12 train or val data. These runs have no ground truth and no
rule. They show the runtime, and the coverage check of "Network application" shows missing parts
of the prediction. The v11 `apply_synapses` tasks took up to 3 min, so a 20 min limit is enough
for the ensemble.

### The whole-cochlea result

The runs of 2026-12-04 wrote the S3 source `synapse_v12_ihc_v11b` for the 4 iDISCO and the 6 MWfLS
cochleae. The synapses are matched to `IHC_v11b`. slurm-workflows #37 gives `synapse_v12` the
threshold 0.15.

`scripts/figures/plot_synapse_models.py` compares v12 with v3 on `IHC_v11` and v11 on `IHC_v11b`,
see doc/analysis.md, "Synapse model comparison". The values are the mean +/- SD over the cochleae.
A synapse counts if it is at most 3 um from an IHC of the mapped IHC row.

| Value | MWfLS v3 | MWfLS v11 | MWfLS v12 | iDISCO v3 | iDISCO v11 | iDISCO v12 |
|---|---:|---:|---:|---:|---:|---:|
| Synapses per IHC | 5.81 +/- 3.55 | 5.03 +/- 2.64 | 10.97 +/- 2.89 | 13.05 +/- 0.66 | 12.90 +/- 0.57 | 13.81 +/- 0.55 |
| IHCs without a synapse | 36 +/- 24 % | 41 +/- 29 % | 11 +/- 5 % | 6 +/- 7 % | 7 +/- 7 % | 6 +/- 7 % |

The match of the v12 and the v3 detections is one to one, within 1 um:

| Value | MWfLS | iDISCO |
|---|---:|---:|
| v3 synapses that v12 keeps | 95 +/- 3 % | 97 +/- 1 % |
| v12 synapses without a v3 partner | 53 +/- 26 % | 9 +/- 2 % |
| Median CtBP2 SNR, shared / added synapses | 5.7 / 4.4 | 4.5 / 4.2 |
| Added synapses with SNR < 3 | 23 +/- 14 % | 33 +/- 13 % |

- **v12 keeps the v3 synapses and adds synapses.** In MWfLS, the synapses per IHC almost double.
  In iDISCO, they increase by 6 %. This agrees with the test crops, where v12 closes the MWfLS
  recall gap.
- **The added synapses have contrast.** The SNR comes from the CtBP2 spot-intensity tables
  (`CTBP2_synapse-v12-ihc-v11b_spot-intensity.tsv`). In iDISCO, the added and the shared synapses
  have the same SNR. In MWfLS, the added synapses are dimmer, but their median SNR per cochlea is
  3.3 to 6.2. This is no proof that they are synapses.
- **MWfLS is below the literature in the basal half.** Without M_AMD_000137_L, the MWfLS mean per
  length-fraction bin is 14.4 synapses per IHC in the apical half (Meyer et al. 2009: 14.0) and 9.7
  in the basal half (Meyer: 12.4, iDISCO: 14.6).
- **M_AMD_000137_L** goes from 0.42 (v3) to 6.05 synapses per IHC. 94 % of its v12 synapses have
  no v3 partner, and its CtBP2 `net_signal` is the lowest of all cochleae (83, the other MWfLS
  cochleae 186 to 308). Crops of 137_L are in the v12 training data. It stays in
  `OUTLIER_DICT["synapse"]`. The v12 plots show both variants.
- **No part of the prediction is missing.** In all 10 cochleae, the largest group of v3 synapses
  without a v12 detection within 5 um has 61 synapses in a box of 49 x 35 x 65 um (126_R). This is
  the size of a few IHCs, not of a prediction block. The longest stretches of IHCs without a synapse:
  - 126_R, length fraction 0.94 to 0.99: 36 adjacent IHCs. v11 has the same stretch (49 IHCs), and
    v3 has no synapse at 70 % of the IHCs from 0.8 on. No model detects synapses there. Compare
    the stretch with the image.
  - 226_R, length fraction 0.97 to 1.0: 4 IHCs with 5 to 7 v3 synapses and no v12 detection, at
    the basal end of the cochlea.
- **IHCs with more than 25 synapses are merged IHCs.** They are 2 to 10 % of the IHCs of a cochlea,
  also in iDISCO. They are 2 to 3 times the median IHC size, and the synapse count follows the IHC
  size (r = 0.6 to 0.85).

The test-set accuracy of v12-ens at (0.15, 1) is in `reproducibility/model_accuracy/synapses.json`
as `v12-ens-t015-md1`: the 4 test v11 crops, P 0.964, R 0.865, F1 0.912. The counts come from the
local rescoring of the stored test heatmaps (the rows `mean-heatmap` at 0.15), because the cluster
run scored only 0.5. At 0.5, the rescoring gives exactly the cluster counts (rule E1).

## Network application
Potentially relevant for a new synapse network.

The standard network is v12-ens, `synapse_detection_v12-ens.pt`, at (0.15, 1), see "v12".
Production still applies v3 (`get_model("Synapses")` and `synapse_v3` in slurm-workflows) until
the open items below are done. `flamingo_tools.model_utils.get_default_detection_settings` holds
the defaults of v3, the BioImage.IO model: threshold 0.5, `min_distance` 1. The `detect_synapses`
template of slurm-workflows passes the threshold 0.5 for v3 and keeps the default `min_distance`,
so v3 also detects with `min_distance` 1 since 2026-10-28.

**Apply v12-ens like any other model file.** `load_model_from_path` builds the `MeanEnsemble`, and
`model_utils.model_out_channels` reads the output channels of its members. So `--checkpoint_path` of
`flamingo_tools.run_detection`, `--model_synapse` of `prediction.py` and the gridsearch take the
file as it is. There are four differences to a single network:

- Give the threshold 0.15. The default of `run_detection` is the v3 default 0.5.
- The loading needs a flamingo-tools version with `flamingo_tools.model_utils.MeanEnsemble`.
- The prediction takes about three times longer.
- `get_model("Synapses")` and `--model_type Synapses` give v3. There is no BioImage.IO entry for
  v12-ens.

```bash
MODEL=<ROOT>/trained_models/Synapses/synapse_detection_v12-ens.pt
# Mask, prediction and detection in one process. Add --s3_mask for a segmentation on the S3 bucket.
flamingo_tools.run_detection -i <image> -k <input_key> -o <output_folder> --checkpoint_path "$MODEL" \
    --mask_path <IHC segmentation> --threshold 0.15
# The same as three stages: '--stage mask', then '--stage predict --checkpoint_path "$MODEL"' as a
# Slurm array, then '--stage detect --threshold 0.15'. The threshold belongs to the detect stage.
```

In slurm-workflows, add the model to `models.Synapses` of the project settings, e.g.
`"synapse_v12": "<ROOT>/trained_models/Synapses/synapse_detection_v12-ens.pt"`, and set
`"synapse_version": "synapse_v12"` in the parameter file of the cochlea. Since slurm-workflows #37,
the `detect_synapses` template takes the threshold of the model version: 0.15 for `synapse_v12`,
else 0.5. The job parameter `synapse_threshold` overrides it.

The volume can be masked based on an IHC segmentation, which can be local or on the S3 bucket.
`build_ihc_mask` dilates the segmentation by 4 voxels at `s4`, which is 64 voxels at full
resolution, so the mask does not cut off synapses at the border of the IHC segmentation.

**Use the three-stage workflow for a whole cochlea.** `run_synapse_prediction_preprocess_slurm`,
`run_synapse_prediction_slurm` and `run_synapse_detection_slurm` split the work into a
preprocessing job, a prediction array and a detection job. The slurm-workflows templates
`mask_synapses`, `apply_synapses` and `detect_synapses` call them, and the detection job starts
only if every array task succeeded. `marker_detection` runs the same stages in one job. It skips
the prediction when `predictions.zarr` already holds a `prediction` array, so a rerun after an
interrupted job detects the maxima in an incomplete prediction.

**Check the coverage of a whole-cochlea result.** The first `G_LR_000302_R` result covered only
part of the helix and still looked complete. For each IHC, compute the distance to the nearest
detection, and plot it along the helix. A long stretch of IHCs without a near detection shows a
missing part of the prediction. Poor CtBP2 contrast gives a similar pattern, so compare the stretch
with the image. The revision scripts for this check (`check_coverage.py`, `verify_prediction.py`)
are in `to-do_revision/scripts_syn_gerbil/` at the tag `revision-record`.


## Post-processing

* transfer synapse detection to MoBIE
* transfer to S3 bucket

### Calculate synapses near IHC components
This script reads the information of `synapse_per_ihc_utils.py`:
```bash
OUT_DIR=/mnt/vast-nhr/projects/nim00007/data/moser/cochlea-lightsheet/predictions/synapses/ihc_counts_v11/
python ~/flamingo-tools/scripts/measurements/measure_synapses.py -c <cochlea1> <cochlea2> ... -o "$OUT_DIR"
```

### Add `syn_per_IHC` to segmentation table
The column `syn_per_IHC` is read by some plot functions for figure 3. It has to be added to the segmentation table and needs to be uploaded to the S3 bucket.
```bash
python ~/flamingo-tools/scripts/synapse_marker_detection/add_synapse_per_ihc.py -c <cochlea> -o .
```
will produce a segmentation table in the current directory. It can be transferred to S3 with:
```bash
COCHLEA=G_LR_000302_R
rclone copyto "$COCHLEA"_v11_syn-per-ihc.tsv cochlea-lightsheet:cochlea-lightsheet/"$COCHLEA"/tables/IHC_v11/default.tsv
```

## Network variation

### Final state (2026-10-28)

The investigation is closed. Decision (Martin, 2026-10-28):

- The v11 recipe is the training default, see "Network training".
- v11-2 `latest.pt` is the standard network (until 2026-12-04, see "v12").
- Production detects at threshold 0.5 and `min_distance` 1. The values are in
  `flamingo_tools.model_utils.get_default_detection_settings`.

Test v11 (4 crops, 733 points), F1. `cons` is the setting that the gridsearch selects on the
consensus val crops:

| Model | (0.5, 2) | (0.5, 1) | `cons` |
|---|---:|---:|---|
| v5, v5-rep1 to v5-rep4, `best.pt` | 0.840 to 0.878, mean 0.861 | | 0.835 to 0.890, mean 0.868 |
| v7-latest | 0.881 | | (0.35, 1), 0.896 |
| v10 | 0.873 | | (0.15, 1), 0.901 |
| v11-1-latest | 0.882 | 0.894 | (0.10, 1), 0.883 |
| v11-2-latest | 0.889 | 0.907 | (0.20, 1), 0.908 |
| v11-3-latest | 0.888 | 0.902 | (0.10, 1), 0.900 |

### What was tried

F1 on the six consensus crops at (0.5, 2), from `reproducibility/model_accuracy/synapses.json`:

| Version | Change | F1 | Verdict |
|---|---|---:|---|
| v3, v3-1 to v3-7 | the released heatmap model and its seed replicates | 0.782 to 0.872 (IHC v4) | the seed spread is larger than every later recipe change |
| v5 | flow channels and the `MinPointSampler` | 0.886 (`v5-ihc11`) | v7 matches it without flow, so the gain probably comes from the sampler |
| v7 | heatmap only, `DetectionLoss` as metric, fixed val patches, the sampler | 0.876, latest 0.886 | the base of v8 to v11 |
| v8 | loss only in cubes of half width 16 around the annotations | 0.712 (P 0.627) | failed |
| v9 | loss without cubes around the unannotated CTBP2 spots | 0.875 | no gain |
| v10 | target sigma 0.7 instead of 1 | 0.877 | no gain at (0.5, 2) |
| v11-1 to v11-3 | fixed target, cosine schedule over 3e4 iterations, consensus val crops | see above | the standard |

### Key findings

1. **Close pairs limit the recall.** For 94 % of the false negatives of v7-latest, the matching
   gave a detection within 3 um to a neighbour. 42 % of the consensus points have a neighbour
   within 2 um. The IHC filter removes no true positive, so IHC context (as input or as loss
   mask) cannot help. A narrower target (v10) does not separate the pairs. `min_distance` 1
   instead of 2 helps every model by about 0.01 F1.
2. **The loss masks fail.** The test crops are 35 to 78 % zero from the reslicing. The cube mask
   of v8 removes the negative supervision at the borders between tissue and zero, and v8 fires
   there. The masked metric could not see it. The candidate mask of v9 changes nothing.
3. **The target of every model up to v10 depends on the patch.** `CsvHeatmapTransform` smoothed
   with the `nearest` mode and divided by the patch maximum, so in 80 to 85 % of the patches the
   peaks are 2.28 instead of 4. In 92 % of the patches, an annotation just outside the patch lost
   its Gaussian. The fixed target of v11 removes both defects.
4. **The plateau schedule collapses early.** Every run from v5 to v10 reached the floor of
   1.22e-8 within 100 to 200 of 1,000 epochs, so about 86 % of the iterations did nothing.
   `latest.pt` was never worse than `best.pt`. The cosine schedule over 3e4 iterations takes 5.6
   times less training.
5. **The old val crops are not representative.** In 20 of the 29 training crops, and in all three
   old val crops, the labels mark close pairs 2 to 3 times less often than the consensus. A
   selection on them chose too high a threshold (v3 and v5: -0.019 F1 on average). The new split
   uses the consensus crops apex1 and base1 (416 points) as val crops and apex2, mid1, mid2 and
   base2 (733 points) as test v11.
6. **The selection must filter by the IHCs.** A radius filter around the annotations hides the
   false positives far from them and selects too low a threshold (v9: -0.09 F1). The gridsearch
   now filters by the distance to the IHCs, as the evaluation does (`--ihc_dir`).
7. **The models are at human level.** Against the points that the other two annotators agree on,
   a held-out annotator gets F1 0.871 to 0.916 (mean 0.901), and v7-latest 0.897 to 0.918. The
   paired crop bootstrap of a model difference is about +-0.01.
8. **v11 has a small seed spread.** At (0.5, 2) on test v11, the v5 seeds have SD 0.016 (worst
   0.840) and the v11 seeds SD 0.004 (worst 0.882). Three seeds cannot prove a smaller spread.
9. **`min_distance` 1 gives the gain of the selection, the low threshold does not.** The v11 seeds
   select (0.10, 1), (0.20, 1) and (0.10, 1). At threshold 0.5, `min_distance` 1 gains +0.007 to
   +0.013 on the val crops and +0.012 to +0.018 on the test crops. The low threshold adds false
   positives that the two val crops do not show (v11-1 on base2: 37 at (0.10, 1), 3 at (0.5, 2)).
10. **Block shape and halo matter, the normalization does not.** Predict with
    `PREDICTION_BLOCK_SHAPE` and `PREDICTION_HALO`.

### v3 seed replicates (Figure 2c)

v3-1 to v3-7 repeat the v3 recipe on the v3 data and split (`--random_state 42`). The weight
initialization and the patch order are not seeded, so the runs differ only in these. v3-1 to v3-4
train for 1e5 iterations, v3-5 to v3-7 for 1e4. Scores on the six consensus crops at threshold 0.5,
IHC v4:

| Model | Checkpoint | Best val loss | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| v3 | not recorded | not recorded | 0.927 | 0.799 | 0.858 |
| v3-1 | epoch 750 | 0.000124 | 0.950 | 0.664 | 0.782 |
| v3-2 | epoch 380 | 0.000112 | 0.979 | 0.665 | 0.792 |
| v3-3-best | epoch 848 | 0.000136 | 0.974 | 0.761 | 0.854 |
| v3-4 | epoch 134 | 0.000146 | 0.973 | 0.789 | 0.872 |
| v3-5-epoch71 | epoch 71, exported while the job ran | 0.000161 | 0.969 | 0.719 | 0.826 |
| v3-6 | epoch 99 | 0.000143 | 0.967 | 0.746 | 0.842 |
| v3-7 | epoch 43 | 0.000151 | 0.914 | 0.715 | 0.802 |

- Figure 2c shows the five models with the best test F1: `v3-4`, `v3`, `v3-3-best`, `v3-6` and
  `v3-5-epoch71` (`ACCURACY_MODEL_SETS` in `scripts/figures/paper_cochleanet_figures.py`). Their
  F1 standard deviation (population) is 0.0155. This value depends on the selection: over all
  eight models it is 0.0313.
- v3-7 has no entry in `synapses.json`. Its scores come from the seed report at the tag.
- The validation loss does not rank the detectors (Spearman rho 0.39, p = 0.38, n = 7). v3-2 has
  the lowest loss and F1 0.792. v3-4 has a higher loss and the best F1.

### The v11 decision rules

The rules were fixed before the results:

1. Select the setting with the gridsearch on the consensus val crops.
2. Score test v11 at the selected setting and at the median setting of the three seeds.
3. Baseline: v5, v5-rep1 to v5-rep4, v7 and v7-latest at their `cons` setting: mean 0.874,
   worst 0.835.
4. Make the recipe the default if the mean is at least the baseline mean minus 0.01, no seed is
   below the worst baseline seed, and the selected thresholds agree.
5. Choose the released seed by its val F1.

Rules 4.1 (mean 0.897) and 4.2 (worst 0.883) pass. Rule 4.3 fails on the threshold, but all three
seeds select `min_distance` 1. Production therefore uses (0.5, 1): every seed is within 0.008 of
its best val F1 there, at a precision of 0.97 or more. Rule 5 chooses v11-2 (val F1 0.925, then
v11-3 0.916 and v11-1 0.909).

### Reproduction

```bash
ROOT=/mnt/vast-nhr/projects/nim00007/data/moser/cochlea-lightsheet
DATA=$ROOT/training_data/synapses
IHC=$ROOT/trained_models/IHC/v11_cochlea_distance_unet_IHC_supervised_2026-07-20
# Train with the v11 recipe on the v11 data folder and its split.
python scripts/synapse_marker_detection/train_synapse_detection.py -m <name> --random_state 42 -s <save_root>
# Select the setting on the consensus val crops. --ihc_dir holds <crop>_ihc/segmentation.zarr.
python scripts/validation/synapses/gridsearch_detection_params.py -m <checkpoint>/latest.pt \
    --ihc_dir $ROOT/predictions/val_synapses/production_2026-09-25/v7
# Score test v11 once, at the production setting. Use a new output root for every run.
OUT=$ROOT/predictions/val_synapses/production_<date>/<name>
python scripts/validation/synapses/prediction.py -o $OUT -i $DATA/test_data/v11/images \
    --model_synapse <checkpoint>/latest.pt --model_ihc $IHC
python scripts/validation/synapses/run_evaluation.py -p $OUT -o reproducibility/model_accuracy/ \
    -c $DATA/test_data/v11/images -r $ROOT/AnnotatedImageCrops/Synapses_2026-04/consensus_annotation
```

A registered version scores with `prediction.py -v <version>` and `run_evaluation.py -v <version>`.

### Gotchas

- `synapses.json` has two IHC eras. The entries written before 2026-09-24 were filtered against
  IHC v4. Compare only the `-ihc11` keys and v7 or later. The plain `v3` and `v5` keys stay on
  IHC v4 for Figure 2c and Supplementary Figure 2.
- Every `synapses.json` entry written before 2026-10-28 used `min_distance` 2. The entries do not
  store the setting.
- The `v11-*` entries score the six consensus crops, which include the v11 val crops apex1 and
  base1. Compare v11 with earlier models on the four test v11 crops only.
- `run_evaluation.py` refuses to replace an entry without `--overwrite`. `prediction.py` skips a
  crop that already has a prediction.
- The pickled exports (`synapse_detection_v*.pt` up to v10, `synapse_detection_model_*.pt`) fail
  in torch_em 0.10.7 and later. Use an env with torch_em 0.10.6 or earlier, or a trainer
  checkpoint.
- Use `consensus_annotation/` (1,149 points) as reference, not `test_data/v5/labels` (1,133
  consensus points). 1,123 of the 1,149 points lie within 3 um of the IHCs.
- The checkpoint folders `v5-f1` to `v5-f4` are seed replicates (`v5-rep1` to `v5-rep4`). The
  exports `synapse_detection_model_v5-f{1..4}.pt` should be the fold models `v5-fold1..4/best.pt`,
  but on the cluster they gave heatmaps identical to `v5-rep1` to `v5-rep4`. Compare them before
  you score a fold model again.
- Do not switch the branch of the cluster checkout while a job runs.
- Never select a setting on the test crops, and never on the old val crops.

### Open items

- Compare (0.15, 1) with (0.15, 2) on one whole cochlea (`syn_per_IHC`). Predict it with v12-ens
  and keep `predictions.zarr` (`--no-cleanup` in slurm-workflows). Then run only the detection stage,
  once per `min_distance`. The template has no `min_distance` and overwrites the tables in the
  same folder: copy the tables of the first run aside, and call
  `run_synapse_detection_slurm(..., min_distance=2)` by hand for the second.
- Copy the v11 checkpoints to `trained_models/Synapses/synapse_detection_v11-<i>[-latest].pt`, the
  paths of `PREDICTION_DICT`.
- Record the runtime of the whole-cochlea v12 runs of 2026-12-04, and compare it with the 10 min
  limit of `apply_synapses` for mouse.
- `IHC_v11b` has no VGlut3 object measures on S3. Measure them for the MWfLS cochleae, so that
  `plot_mwfls.py --synapse_model v12` can also plot the IHC intensity.
- A detection-level validation metric. The voxelwise MSE does not rank detectors (Spearman rho
  0.39), but with the cosine schedule `latest.pt` does not depend on it.
- `v6-1` has no IHC v11 score. That the `v7` data equals the `v5` data is not shown.

### Settings of every model version

Common to every run up to v10: patch shape 40 × 112 × 112, batch size 32, learning rate 1e-4
with the torch_em `ReduceLROnPlateau` (factor 0.5, patience 5 epochs, see "Key findings"), 3,200
training and 160 validation samples per epoch, no augmentation, a Gaussian target of peak 4 and
sigma 1 voxel (v10: 0.7) divided by its patch maximum, and three validation crops. v11 differs
as given in its row. The `synapses.json` entries of the production
pipeline use threshold 0.5, `min_distance` 2, the IHC filter at 3 um and matching at 3 um on the
six consensus test crops.

| Version | Data | Output | Loss / validation metric | Sampler | Loss mask | Validation patches | Iterations | Export | Evaluation |
|---|---|---|---|---|---|---|---|---|---|
| v3 | `v3`, 15 crops | heatmap | MSE / MSE | none (passed, but dropped by the old upstream) | none | redrawn | 1e5 | not recorded | `v3`: production, IHC v4 (legacy pipeline: threshold 1.3); `v3-ihc11`: IHC v11 |
| v3_05t | v3 checkpoint | | | | | | | | old per-version pipeline at threshold 0.5 |
| v3-1 … v3-4 | `v3` | heatmap | MSE / MSE | none | none | redrawn | 1e5 | `best.pt` (epochs 750, 380, 848, 134) | production, IHC v4 |
| v3-3-best | v3-3 | | | | | | | `best.pt`, epoch 848 | production, IHC v4 |
| v3-5, v3-6, v3-7 | `v3` | heatmap | MSE / MSE | none | none | redrawn | 1e4 | v3-5: epoch 71 (`v3-5-epoch71`); v3-6: best, epoch 99; v3-7: best, epoch 43 | production, IHC v4; v3-7 not in `synapses.json` |
| v3-flow-1 | `v3` | heatmap + flow | MSE + 0.1 flow / MSE over 5 channels | `MinPointSampler(1)` | none | redrawn | 1e5 | best and latest | not scored |
| v4 | `v4`, 20 crops | heatmap + flow | upstream, not recorded in detail | `MinPointSampler(1)`, probably applied | none | redrawn | 1e5 | not recorded | legacy pipeline, IHC v4, never rescored |
| v5 | `v5`, 29 crops | heatmap + flow | MSE + 0.1 flow / MSE over 5 channels | `MinPointSampler(1)`; last 21 voxels per axis not trained | none | redrawn | 1e5 | `best.pt` | `v5`: legacy pipeline at 0.5, IHC v4; `v5-ihc11`: production, IHC v11 |
| v5_05t | v5 checkpoint | | | | | | | | old per-version pipeline at threshold 0.5 |
| v5-f1 … v5-f4 | `v5`, four other splits: the exports are `v5-fold1..4/best.pt` | heatmap + flow | as v5 | as v5 | none | redrawn | 1e5 | `best.pt` (epochs 31, 698, 681, 64) | `run_detection` at 0.5, IHC v4; `v5-f0` has the counts of v5 |
| v5-rep1 … v5-rep4 | `v5`, the v5 split; checkpoint folders `v5-f1..4` | heatmap + flow | as v5 | as v5 | none | redrawn | 1e5 | `best.pt` (epochs 278, 13, 109, 28) and `latest.pt` | test v11 only, at (0.5, 2) and `cons` (2026-10-26, in the snapshot) |
| v6-1 | `v6` = v5 data | heatmap | MSE / MSE | none | none | redrawn | 1e5 | not recorded | not scored |
| v7 | `v7` | heatmap | `DetectionLoss` / the same | `MinPointSampler(1)` | none | fixed, seed 42 | 1e5 | `best.pt` and `latest.pt` | production, IHC v11 |
| v8 | `v8` | heatmap | masked `DetectionLoss` / the same | `MinPointSampler(0)` | cubes of half width 16 around the annotations; last 33 voxels per axis not trained; commit `4da9e70` | fixed, seed 42 | 1e5 | `best.pt` and `latest.pt` | production, IHC v11 |
| v9 | `v7` | heatmap | masked `DetectionLoss` / the same | `MinPointSampler(1)` | cubes of half width 3 around the unannotated candidates, percentile 10; commit `4da9e70` | fixed, seed 42, other draws than v7 | 1e5 | `best.pt` and `latest.pt` | production, IHC v11 |
| v10 | `v7` | heatmap, target sigma 0.7 | `DetectionLoss` / the same | `MinPointSampler(1)` | none | fixed, seed 42, other draws than v7 | 1e5 | `best.pt` and `latest.pt` | production, IHC v11 |
| v11-1 … v11-3 | `v11` = `v7` + 2 consensus val crops; split file, the 3 old val crops train | heatmap, fixed target | `DetectionLoss` / the same | `MinPointSampler(1)` | none | fixed, seed 42 | 3e4, cosine learning rate | `best.pt` and `latest.pt` | production, IHC v11; selected on the consensus val crops: (0.10, 1), (0.20, 1), (0.10, 1); released: v11-2 `latest.pt` at (0.5, 1) |
| v12-1 … v12-3 | `v12_train_data`: the v11 train crops + 9 MWfLS crops; 5 val crops (2 consensus, 3 MWfLS) | heatmap, fixed target | `DetectionLoss` / the same | `MinPointSampler(1)` | none | fixed, seed 42 | 3e4, cosine learning rate | `best.pt` and `latest.pt` | v12 test crops, IHC v11; selected on the v12 val crops: (0.10, 1), (0.10, 1), (0.30, 1); released: the mean ensemble `v12-ens` of the three `latest.pt` at (0.15, 1) |

`MinPointSampler(k)` accepts a patch with more than `k` annotations, and otherwise with
probability 0.2. v7 to v10 standardize the raw input, which is a no-op for this network; whether
the earlier runs did is irrelevant for the same reason. Gaps and conflicts in the record:

- The v3 split is 13/2 in the original 2025-06-15 script and 12/3 in the later notes.
- The v4 training date and its export are not recorded, and v4 was never rescored with the
  production settings.
- `v5_05t` (F1 0.888) and `v5` (0.871) are both at threshold 0.5. The cause of the difference is
  not recorded.
- The plain `v3-3` export (0.851) is not documented. `v3-3-best` is the epoch 848 `best.pt`.
- The commands of the v5 folds and of the v5 replicates are not recorded. The val crops of each
  run are in its checkpoint, in `init["val_dataset"]`.
- The thresholds behind `v5_f1val_threshold` and `v5_train_threshold` in
  `scripts/figures/segmentation_accuracy.py` are not recorded.
- That the `v7` and `v8` data folders equal the v5/v6 data is stated, but not shown.
- `v6-1` has no score.

