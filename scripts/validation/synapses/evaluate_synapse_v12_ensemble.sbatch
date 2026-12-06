#!/bin/bash
#SBATCH --job-name=synapse-eval-v12-ens
#SBATCH -t 01:00:00             # took 11 min on 2026-12-04
#SBATCH -p grete:shared
#SBATCH -G A100:1
#SBATCH -A nim00007
#SBATCH -c 8
#SBATCH --mem 32G

# The rules E1 and E2 of "The v12 mean ensemble" in doc/synapse_models.md, which also gives their reasons: the mean of
# the heatmaps of latest.pt of v12-1 to v12-3 at the candidate setting (0.5, 1). Run it after
# evaluate_synapse_v12.sbatch, because it reuses the IHC links of that job.
# 1. Export the three seeds to one MeanEnsemble file, $ENSEMBLE. An existing file is kept.
# 2. Rule E2: the gridsearch on the v12 val crops, with all 5 crops, the 2 consensus crops (idisco) and the 3 MWfLS
#    crops (mwfls). The grid starts at 0.01, because the MWfLS F1 of a single seed rises up to the old lower end 0.05.
# 3. Rule E1: score the 10 test crops at (0.5, 1) as run v12-ens. The local rescoring of the seed heatmaps gave
#    TP 1453, FP 109, FN 277 (F1 0.883).
# The job prints "Rule E1: ..." and "Rule E2 ...: ..." lines with pass or FAIL. The run of 2026-12-04 passed E1 and
# failed E2 on all val crops and on mwfls, see "The ensemble result" in doc/synapse_models.md.
# Outputs in $OUT: split_{idisco,mwfls}.json, gridsearch_v12-ens{,_idisco,_mwfls}.tsv, synapses.json and
# scores_by_domain.tsv. Every step reads the code from $SCRIPT_REPO, so do not switch its branch while the job runs.

source ~/.bashrc
micromamba activate cochlea-net || exit 1

SCRIPT_REPO=${SCRIPT_REPO:-$HOME/cochlea-net}
export PYTHONPATH="$SCRIPT_REPO:$PYTHONPATH"
ROOT=/mnt/vast-nhr/projects/nim00007/data/moser/cochlea-lightsheet
DATA=$ROOT/training_data/synapses
TRAIN=$DATA/v12_train_data
TEST=$DATA/v12_test_data
IHC=$ROOT/trained_models/IHC/v11_cochlea_distance_unet_IHC_supervised_2026-07-20
# Holds synapse_detection_<name>/latest.pt for v12-1 to v12-3.
CKPT=${CKPT:-/mnt/lustre-grete/usr/u15000/checkpoints}
ENSEMBLE=$ROOT/trained_models/Synapses/synapse_detection_v12-ens.pt
# <crop>_ihc links to the IHC_v11 output of the 5 val and 10 test crops, made by evaluate_synapse_v12.sbatch.
IHC_LINKS=$ROOT/predictions/val_synapses/v12_2026-12/ihc
OUT=$ROOT/predictions/val_synapses/v12-ens_2026-12
SEEDS=(v12-1 v12-2 v12-3)

N_LINKS=$(find "$IHC_LINKS" -maxdepth 1 -name "*_ihc" | wc -l)
[ "$N_LINKS" -eq 15 ] || { echo "$N_LINKS IHC links in $IHC_LINKS, expected 15. Run evaluate_synapse_v12.sbatch."; exit 1; }
# run_evaluation.py refuses an existing key, so a second run would fail only after the GPU work.
[ ! -e "$OUT/synapses.json" ] || { echo "$OUT/synapses.json exists. Set a new OUT."; exit 1; }
mkdir -p "$OUT"

if [ ! -f "$ENSEMBLE" ]; then
	MEMBERS=()
	for NAME in "${SEEDS[@]}"; do
		MEMBERS+=("$CKPT/synapse_detection_$NAME/latest.pt")
		[ -f "${MEMBERS[-1]}" ] || { echo "Missing the checkpoint of $NAME."; exit 1; }
	done
	# The temporary file keeps a partial export of a killed job from passing as $ENSEMBLE in the next run.
	python -c 'import sys; from flamingo_tools.model_utils import export_ensemble; export_ensemble(sys.argv[2:], sys.argv[1])' \
		"$ENSEMBLE.tmp" "${MEMBERS[@]}" || exit 1
	mv "$ENSEMBLE.tmp" "$ENSEMBLE" || exit 1
	echo "Exported $ENSEMBLE"
fi
md5sum "$ENSEMBLE"

python - "$ENSEMBLE" "$TRAIN" "$IHC_LINKS" "$OUT" <<'EOF' || exit 1
import json
import os
import sys

import numpy as np

from flamingo_tools.synapse_detection.gridsearch import gridsearch_detection_params

model, train, ihc_links, out = sys.argv[1:]
with open(os.path.join(train, "train_val_split.json")) as f:
    val = json.load(f)["val"]
splits = {"": os.path.join(train, "train_val_split.json")}
for domain, prefix, n_expected in (("idisco", "M-LR-", 2), ("mwfls", "M-AMD-", 3)):
    names = [name for name in val if name.startswith(prefix)]
    assert len(names) == n_expected, (domain, names)
    splits[f"_{domain}"] = os.path.join(out, f"split_{domain}.json")
    with open(splits[f"_{domain}"], "w") as f:
        json.dump({"val": names}, f, indent=1)

thresholds = np.round(np.arange(0.01, 1.505, 0.01), 2)
for suffix, split in splits.items():
    print(f"Gridsearch on {split}")
    threshold, min_distance, scores = gridsearch_detection_params(
        model, ihc_links, json_val_path=split, image_dir=os.path.join(train, "images"),
        label_dir=os.path.join(train, "labels"), thresholds=thresholds,
    )
    scores.to_csv(os.path.join(out, f"gridsearch_v12-ens{suffix}.tsv"), sep="\t")
    f1 = scores["f1"]
    at_production = f1[(f1.index.get_level_values("min_distance") == 1)
                       & np.isclose(f1.index.get_level_values("threshold"), 0.5)].item()
    verdict = "pass" if f1.max() - at_production <= 0.01 else "FAIL"
    print(f"Rule E2 {suffix or '_all'}: best F1 {f1.max():.3f} at ({threshold:.2f}, {min_distance}), "
          f"F1 {at_production:.3f} at (0.50, 1): {verdict}")
EOF

RUN=$OUT/v12-ens
mkdir -p "$RUN"
ln -sfn "$IHC_LINKS"/*_ihc "$RUN"/
python "$SCRIPT_REPO"/scripts/validation/synapses/prediction.py -o "$RUN" -i "$TEST/images" \
	--model_synapse "$ENSEMBLE" --model_ihc "$IHC" --threshold 0.5 --min_distance 1 || exit 1
python "$SCRIPT_REPO"/scripts/validation/synapses/run_evaluation.py -p "$RUN" -c "$TEST/images" -r "$TEST/labels" \
	-o "$OUT" || exit 1
python "$SCRIPT_REPO"/scripts/validation/synapses/scores_by_domain.py "$OUT/synapses.json" "$TEST/crops.tsv" \
	"$OUT/scores_by_domain.tsv" || exit 1

python - "$OUT/scores_by_domain.tsv" <<'EOF'
import sys

import pandas as pd

row = pd.read_csv(sys.argv[1], sep="\t").set_index(["run", "domain"]).loc[("v12-ens", "all")]
# The f1-score column is rounded to 3 decimals, so compute F1 from the counts.
cluster = 2 * row.tp / (2 * row.tp + row.fp + row.fn)
local = 2 * 1453 / (2 * 1453 + 109 + 277)
verdict = "pass" if abs(cluster - local) <= 0.002 else "FAIL"
print(f"Rule E1: TP {row.tp:.0f}, FP {row.fp:.0f}, FN {row.fn:.0f}, F1 {cluster:.4f} (local {local:.4f}): {verdict}")
EOF
