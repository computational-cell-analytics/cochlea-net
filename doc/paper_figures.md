# Paper figure records

`scripts/figures/paper_cochleanet_figures.py` draws the panels of the CochleaNet paper. This file
records the facts behind some panels that the code and the files in `reproducibility/` do not
show. The revision scripts that produced these values are at the tag `revision-record`, in the
folder `to-do_revision/`.

## Figure 2c: seed replicates

### SGN

`v2-1` to `v2-4` in `reproducibility/model_accuracy/SGN_3D.json` are four `SGN_v2` networks that
differ only in the training seed. Their `split.json` files are identical. The networks are
`trained_models/SGN/v2-<i>_cochlea_distance_unet_SGN_supervised`. They segmented the five
validation cochleae `M_AMD_000058_L`, `M_LR_000169_R`, `M_LR_000226_L`, `M_LR_000227_L` and
`M_LR_000227_R`. `scripts/validation/SGNs/run_evaluation.py` scored them.

| Key | Precision | Recall | F1 |
|---|---:|---:|---:|
| `v2` (released) | 0.887 | 0.880 | 0.884 |
| `v2-1` | 0.849 | 0.915 | 0.881 |
| `v2-2` | 0.845 | 0.918 | 0.880 |
| `v2-3` | 0.867 | 0.920 | 0.893 |
| `v2-4` | 0.857 | 0.919 | 0.887 |

- `M_LR_000227_L` needs `max_edge_distance=45` for the component labeling, not the default 30. At
  30, the helix breaks into two components for `v2-1` and `v2-3`, and the evaluation counts one
  part as false negatives. The replicate segmentations are not on S3, and no processing JSON
  records this value.
- On `M_AMD_000058_L`, the cell count of the replicates differs by 11 %, against 1 to 2 % on the
  other cochleae. Its cells are smaller (median 8,842 voxels, against 12,572 on `M_LR_000226_L`).
  The F1 differs by only 0.032, so quote the F1 and not the count for this cochlea.

### Synapses

See "v3 seed replicates (Figure 2c)" in `doc/synapse_models.md`. The standard deviation of the
panel is over the five best of eight models.

## Figure 5: wild-type gerbils

| Cochlea | SGN count | IHC count | IHCs with synapses | IHCs without synapses | Synapses per IHC, zeros excluded |
|---|---:|---:|---:|---:|---:|
| `G_EK_000233_L` | 18,541 | 1,018 | 950 | 68 | 17.418 |
| `G_LR_000301_L` | 22,284 | 946 | 422 | 524 | 8.600 |
| `G_LR_000301_R` | 21,801 | 1,074 | 778 | 296 | 17.407 |
| `G_LR_000302_R` | 23,717 | 930 | 775 | 155 | 13.166 |

- The synapse panel of 5C uses only the IHCs with at least one synapse within 3 um. The figure
  legend or the Methods must state this rule.
- The synapse panel leaves out `G_LR_000301_L`. Its CtBP2 contrast is low in large parts of the
  helix, so 55 % of its IHCs have no synapse, and the mean stays low after the rule. Block-wise
  normalization and a lower threshold did not recover the detections. The SGN and IHC panels
  keep it.
- The synapse panel pools 2,503 IHCs of the other three cochleae, with a mean of 16.098 synapses
  per IHC.
- The per-IHC synapse tables are `predictions/synapses/ihc_counts_v11/ihc_count_<cochlea>.tsv` on
  the cluster (`util.SYNAPSE_DIR_ROOT`). They are not in the repository.

`G_LR_000301_L` was processed in 2026-08 outside slurm-workflows: `SGN_v2` on PV, and `IHC_v11` on
Vglut3 with a mask dilated by one more iteration. Its tables are not on S3, and there is no
processing JSON in `reproducibility/processing/`. `util.VALUE_DICT` holds its counts, with IHC
components 1 to 13.

## Figure 3: M29 Type II SGNs

A rescue merged PV-derived SGNs into the CR/Ntng1 segmentation of M29 L and R. It is not in the
paper, and no panel reads its output.
