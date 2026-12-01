#!/bin/bash
#SBATCH --job-name=train_synapse-detection_v12
#SBATCH -t 08:00:00             # 3e4 iterations, about 5.7 A100 hours
#SBATCH --mail-type=FAIL
#SBATCH --array=1-3

#SBATCH -p grete:shared         # the partition
#SBATCH -G A100:1               # For requesting 1 A100 GPU.
#SBATCH -A nim00007
#SBATCH -c 8
#SBATCH --mem 16G               # about 7 GB used by v11

source ~/.bashrc
micromamba activate cochlea-net || exit 1

# Print out some info.
echo "Submitting job with sbatch from directory: ${SLURM_SUBMIT_DIR}"
echo "Home directory: ${HOME}"
echo "Working directory: $PWD"
echo "Current node: ${SLURM_NODELIST}"

SCRIPT_REPO=${SCRIPT_REPO:-$HOME/cochlea-net}
# train_synapse_detection.py writes to $SAVE_ROOT/checkpoints/synapse_detection_v12-<i>.
SAVE_ROOT=${SAVE_ROOT:-/mnt/lustre-grete/usr/u15000/checkpoints}
DATA=/mnt/vast-nhr/projects/nim00007/data/moser/cochlea-lightsheet/training_data/synapses
SPLIT=$DATA/v12_train_data/train_val_split.json
[ -f "$SPLIT" ] || { echo "Missing $SPLIT, upload v12_train_data first (see v12 in doc/synapse_models.md)."; exit 1; }

# Three seed replicates of the v11 recipe on the v12 data: the v11 crops and the MWfLS crops, split by animal.
# The split has 38 train and 5 val crops. Weight init and patch order are not seeded, so the array tasks differ
# only in these. Use latest.pt.
python "$SCRIPT_REPO"/scripts/synapse_marker_detection/train_synapse_detection.py -i $DATA -v v12_train_data \
    -m v12-$SLURM_ARRAY_TASK_ID --random_state 42 -s $SAVE_ROOT --split $SPLIT
