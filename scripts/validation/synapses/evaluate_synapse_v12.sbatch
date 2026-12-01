#!/bin/bash
#SBATCH --job-name=synapse-eval-v12
#SBATCH -t 02:00:00             # the v11 evaluation took 8 min for a third of these predictions
#SBATCH -p grete:shared
#SBATCH -G A100:1
#SBATCH -A nim00007
#SBATCH -c 8
#SBATCH --mem 32G

# The v12 evaluation of "v12" in doc/synapse_models.md, for latest.pt of the three seeds v12-1..3. Run it after
# train_synapse_v12.sbatch.
# 1. Select threshold and min_distance with the gridsearch on the 5 val crops of v12_train_data (TP, FP and FN
#    summed over the crops, filtered by the IHC segmentation as in the evaluation).
# 2. Score the 10 crops of v12_test_data at the production setting (0.5, 1) and at the selected setting.
# 3. Score v11-2-latest and v3 at (0.5, 1) on the same crops (runs v11-2-latest-v12test and v3-v12test). The
#    suffix keeps the keys apart from the v3 and v11-2-latest keys of reproducibility/model_accuracy/synapses.json.
# Outputs in $OUT: gridsearch_<seed>.txt (the full score table), selected_settings.txt, synapses.json (the counts
# per crop, one key per run folder) and scores_by_domain.tsv (test v11 = consensus crops, MWfLS test = 127 L and R).
# Check: on test v11, v11-2-latest-v12test and v3-v12test must give F1 0.907 and 0.876, the keys v11-2-latest-md1
# and v3-ihc11-md1 of reproducibility/model_accuracy/synapses.json.
# Every step reads the code from $SCRIPT_REPO, so do not switch its branch while the job runs.

source ~/.bashrc
micromamba activate cochlea-net || exit 1

SCRIPT_REPO=${SCRIPT_REPO:-$HOME/cochlea-net}
export PYTHONPATH="$SCRIPT_REPO:$PYTHONPATH"
ROOT=/mnt/vast-nhr/projects/nim00007/data/moser/cochlea-lightsheet
DATA=$ROOT/training_data/synapses
TRAIN=$DATA/v12_train_data
TEST=$DATA/v12_test_data
IHC=$ROOT/trained_models/IHC/v11_cochlea_distance_unet_IHC_supervised_2026-07-20
# Holds synapse_detection_<name>/latest.pt for v11-2 and v12-1 to v12-3.
CKPT=${CKPT:-/mnt/lustre-grete/usr/u15000/checkpoints}
V3=$ROOT/trained_models/Synapses/synapse_detection_model_v3.pt
OUT=$ROOT/predictions/val_synapses/v12_2026-12
# The IHC_v11 output of the val and test crops under their original names. The links give them the v12 names, so
# that the gridsearch and prediction.py do not segment the IHCs again.
IHC_CONSENSUS=$ROOT/predictions/val_synapses/production_2026-09-25/v7
IHC_MWFLS=$ROOT/predictions/val_synapses/mwfls_manual_2026-11-30/ihc
IHC_LINKS=$OUT/ihc
SEEDS=(v12-1 v12-2 v12-3)

for NAME in "${SEEDS[@]}"; do
	[ -f "$CKPT/synapse_detection_$NAME/latest.pt" ] || { echo "Missing the checkpoint of $NAME."; exit 1; }
done
# run_evaluation.py refuses an existing key, so a second run would fail only after the GPU work.
[ ! -e "$OUT/synapses.json" ] || { echo "$OUT/synapses.json exists. Set a new OUT."; exit 1; }

mkdir -p "$IHC_LINKS"
# The first four columns of crops.tsv are Original, Name, Split and Source.
tail -q -n +2 "$TRAIN/crops.tsv" "$TEST/crops.tsv" | while IFS=$'\t' read -r ORIGINAL NAME SPLIT SOURCE _; do
	[ "$SPLIT" = train ] && continue
	case "$SOURCE" in
		consensus_2026-04) SRC=$IHC_CONSENSUS/${ORIGINAL}_ihc ;;
		mwfls_2026-11-30) SRC=$IHC_MWFLS/${ORIGINAL}_ihc ;;
		*) echo "No IHC segmentation for $NAME ($SOURCE)."; exit 1 ;;
	esac
	# The gridsearch reads segmentation.zarr. Without predictions.zarr/prediction, prediction.py segments the IHCs
	# again and writes through the link into the shared folder.
	for FILE in segmentation.zarr predictions.zarr/prediction; do
		[ -d "$SRC/$FILE" ] || { echo "Missing $SRC/$FILE."; exit 1; }
	done
	ln -sfn "$SRC" "$IHC_LINKS/${NAME}_ihc"
done || exit 1
N_LINKS=$(find "$IHC_LINKS" -maxdepth 1 -name "*_ihc" | wc -l)
[ "$N_LINKS" -eq 15 ] || { echo "$N_LINKS IHC links, expected 15 (5 val and 10 test crops)."; exit 1; }

# Prints "<threshold> <min_distance>" of the best val F1. Arguments: checkpoint, seed name.
select_setting() {
	python -m flamingo_tools.synapse_detection.gridsearch -m "$1" -s "$TRAIN/train_val_split.json" \
		-i "$TRAIN/images" -l "$TRAIN/labels" --ihc_dir "$IHC_LINKS" | tee "$OUT/gridsearch_$2.txt" |
		sed -n 's/^Best: threshold \([0-9.]*\), min_distance \([0-9]*\).*/\1 \2/p'
}

# Predicts and scores the test crops. Arguments: run name, model, threshold, min_distance.
score() {
	local RUN="$OUT/$1"
	mkdir -p "$RUN"
	ln -sfn "$IHC_LINKS"/*_ihc "$RUN"/
	python "$SCRIPT_REPO"/scripts/validation/synapses/prediction.py -o "$RUN" -i "$TEST/images" \
		--model_synapse "$2" --model_ihc "$IHC" --threshold "$3" --min_distance "$4" || exit 1
	python "$SCRIPT_REPO"/scripts/validation/synapses/run_evaluation.py -p "$RUN" -c "$TEST/images" -r "$TEST/labels" \
		-o "$OUT" || exit 1
}

score v11-2-latest-v12test "$CKPT/synapse_detection_v11-2/latest.pt" 0.5 1
score v3-v12test "$V3" 0.5 1
for NAME in "${SEEDS[@]}"; do
	MODEL=$CKPT/synapse_detection_$NAME/latest.pt
	read -r T MD < <(select_setting "$MODEL" "$NAME")
	[ -n "$MD" ] || { echo "The gridsearch gave no setting for $NAME."; exit 1; }
	echo "$NAME val $T $MD" | tee -a "$OUT/selected_settings.txt"
	score "$NAME-latest" "$MODEL" 0.5 1
	score "$NAME-latest-val" "$MODEL" "$T" "$MD"
done

python - "$OUT/synapses.json" "$TEST/crops.tsv" "$OUT/scores_by_domain.tsv" <<'EOF'
import json
import os
import sys

import pandas as pd

from flamingo_tools.validation import compute_scores_from_counts

scores_path, crops_path, out_path = sys.argv[1:]
domains = {"consensus_2026-04": "test_v11", "mwfls_2026-11-30": "mwfls_test"}
crops = pd.read_csv(crops_path, sep="\t")
domain = dict(zip(crops.Name, crops.Source.map(domains)))
rows = []
with open(scores_path) as f:
    entries = json.load(f)
for run, entry in entries.items():
    counts = pd.DataFrame({key: entry[key] for key in ("crops", "tp", "fp", "fn")})
    counts["domain"] = [domain[os.path.splitext(name)[0]] for name in counts.crops]
    for name, group in [("all", counts)] + list(counts.groupby("domain")):
        tp, fp, fn = (int(group[key].sum()) for key in ("tp", "fp", "fn"))
        scores = compute_scores_from_counts(tp, fp, fn)
        rows.append({"run": run, "domain": name, "tp": tp, "fp": fp, "fn": fn, **scores})
table = pd.DataFrame(rows)
table.to_csv(out_path, sep="\t", index=False)
print(table.round(3).to_string(index=False))
EOF
