"""Train a 3D U-Net with mean-teacher training, for domain adaptation or semi-supervised learning.

- Unsupervised domain adaptation: give the domain folders and `--source_checkpoint`.
- Semi-supervised learning: give the domain folders and the supervised folders.
- Supervised domain adaptation: give all three.

The README of this folder lists the arguments of the former runs.
"""
import argparse
import os
from glob import glob

import torch
from torch_em.util import load_model

from flamingo_tools.training import mean_teacher_training
from train_distance_unet import get_image_and_label_paths


def get_domain_paths(train_folders, val_folders, n_val):
    train_paths = sorted(path for folder in train_folders for path in glob(os.path.join(folder, "*.tif")))
    if val_folders:
        val_paths = sorted(path for folder in val_folders for path in glob(os.path.join(folder, "*.tif")))
    else:
        train_paths, val_paths = train_paths[:-n_val], train_paths[-n_val:]
    if not train_paths or not val_paths:
        raise ValueError(f"The domain data needs train and val tifs, found {len(train_paths)} and {len(val_paths)}.")
    return train_paths, val_paths


def get_supervised_paths(folders):
    image_paths, label_paths = [], []
    for folder in folders:
        images, labels, _ = get_image_and_label_paths(folder)
        image_paths.extend(images)
        label_paths.extend(labels)
    return image_paths, label_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="The name of the checkpoint.")
    parser.add_argument("--domain_train", nargs="+", default=None,
                        help="Folders with the unlabeled tifs of the target domain. Required for training.")
    parser.add_argument("--domain_val", nargs="+", default=None,
                        help="Folders with the unlabeled validation tifs of the target domain. "
                             "By default, the last --n_domain_val tifs of --domain_train are the validation data.")
    parser.add_argument("--n_domain_val", type=int, default=1,
                        help="The number of --domain_train tifs for validation, if --domain_val is not given.")
    parser.add_argument("--supervised_train", nargs="+", default=None,
                        help="Folders with tifs and their '<name>_annotations.tif' labels, searched recursively.")
    parser.add_argument("--supervised_val", nargs="+", default=None,
                        help="Folders with the supervised validation data, in the layout of --supervised_train.")
    parser.add_argument("--source_checkpoint", default=None,
                        help="The checkpoint of the source model. Without it, the training starts from scratch "
                             "and needs supervised data.")
    parser.add_argument("--save_root", default=None, help="The folder for the 'checkpoints' folder.")
    parser.add_argument("--patch_shape", type=int, nargs=3, default=[64, 128, 128])
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--n_iterations", type=int, default=25000)
    parser.add_argument("--n_samples_train", type=int, default=1000)
    parser.add_argument("--n_samples_val", type=int, default=80)
    parser.add_argument("--export_path", default=None,
                        help="Export the teacher model of the trained checkpoint to this path, instead of training.")
    args = parser.parse_args()

    if args.export_path is not None:
        checkpoint = os.path.join(args.save_root or "", "checkpoints", args.name)
        torch.save(load_model(checkpoint, state_key="teacher"), args.export_path)
        return

    if args.domain_train is None:
        parser.error("Training needs --domain_train.")
    if (args.supervised_train is None) != (args.supervised_val is None):
        parser.error("Give both --supervised_train and --supervised_val, or neither.")
    if args.source_checkpoint is None and args.supervised_train is None:
        parser.error("Training from scratch needs supervised data.")

    domain_train, domain_val = get_domain_paths(args.domain_train, args.domain_val, args.n_domain_val)
    supervised = {}
    if args.supervised_train is not None:
        train_images, train_labels = get_supervised_paths(args.supervised_train)
        val_images, val_labels = get_supervised_paths(args.supervised_val)
        supervised = dict(
            supervised_train_image_paths=train_images, supervised_train_label_paths=train_labels,
            supervised_val_image_paths=val_images, supervised_val_label_paths=val_labels,
        )

    mean_teacher_training(
        name=args.name,
        unsupervised_train_paths=domain_train,
        unsupervised_val_paths=domain_val,
        patch_shape=tuple(args.patch_shape),
        save_root=args.save_root,
        source_checkpoint=args.source_checkpoint,
        batch_size=args.batch_size,
        n_iterations=args.n_iterations,
        n_samples_train=args.n_samples_train,
        n_samples_val=args.n_samples_val,
        **supervised,
    )


if __name__ == "__main__":
    main()
