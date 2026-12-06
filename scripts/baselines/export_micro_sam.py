"""Export a fine-tuned micro-sam checkpoint for the micro-sam-finetuned baselines.

The README of this folder gives the commands for the IHC and the SGN model.
"""
import argparse
import os
import urllib.request

from micro_sam.instance_segmentation import get_predictor_and_decoder
from micro_sam.training.training import export_instance_segmentation_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--checkpoint", required=True,
                        help="The training checkpoint ('best.pt'), or a URL to download it from.")
    parser.add_argument("-o", "--output", required=True, help="The path of the exported model.")
    parser.add_argument("--model_type", default="vit_b_lm", help="The micro-sam model type of the checkpoint.")
    args = parser.parse_args()

    checkpoint_path = args.checkpoint
    if checkpoint_path.startswith(("http://", "https://")):
        checkpoint_path = os.path.splitext(args.output)[0] + "_checkpoint.pt"
        if not os.path.exists(checkpoint_path):
            urllib.request.urlretrieve(args.checkpoint, checkpoint_path)

    export_instance_segmentation_model(checkpoint_path, args.output, model_type=args.model_type)
    # Load the export like the micro-sam-finetuned_apply scripts do.
    get_predictor_and_decoder(model_type=args.model_type, checkpoint_path=args.output)
    print("Exported and loaded:", args.output)


if __name__ == "__main__":
    main()
