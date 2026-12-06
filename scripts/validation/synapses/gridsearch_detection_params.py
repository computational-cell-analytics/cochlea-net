"""Select the synapse detection threshold and min_distance on the validation crops of a training run.

The defaults are the v11 training data on the cluster.
"""
import argparse
import os

from flamingo_tools.synapse_detection.gridsearch import gridsearch_detection_params

COCHLEA_DIR = "/mnt/vast-nhr/projects/nim00007/data/moser/cochlea-lightsheet"
DATA_ROOT = os.path.join(COCHLEA_DIR, "training_data/synapses/training_data/v11")


def main():
    parser = argparse.ArgumentParser(
        description="Select the synapse detection threshold and min_distance on the validation crops."
    )
    parser.add_argument("-m", "--model", required=True, help="The model file or trainer checkpoint.")
    parser.add_argument("-s", "--split", default=os.path.join(DATA_ROOT, "train_val_split.json"),
                        help="The train_val_split*.json of the training run. Default: the split of the v11 data.")
    parser.add_argument("-i", "--image_dir", default=os.path.join(DATA_ROOT, "images"))
    parser.add_argument("-l", "--label_dir", default=os.path.join(DATA_ROOT, "labels"))
    parser.add_argument("--ihc_dir", required=True,
                        help="Folder with <crop>_ihc/segmentation.zarr for each crop, as prediction.py writes "
                             "it. Filters the detections by their distance to the IHCs, as the evaluation does.")
    parser.add_argument("--thresholds", type=float, nargs="+", default=None,
                        help="The heatmap thresholds to compare. Default: 0.05 to 2.95 in steps of 0.05.")
    args = parser.parse_args()
    gridsearch_detection_params(
        args.model, args.ihc_dir, image_dir=args.image_dir, label_dir=args.label_dir, json_val_path=args.split,
        thresholds=args.thresholds,
    )


if __name__ == "__main__":
    main()
