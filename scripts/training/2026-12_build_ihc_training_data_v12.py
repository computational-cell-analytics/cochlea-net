"""Build IHC_v12_training_data: the IHC_v11 training data and the PELCOfHC crops, with a fixed split.

The script copies the crops byte for byte. Each crop keeps the split of its source:
- IHC_v11_training_data_finalized: the split of the IHC_v11 checkpoint (75 train, 14 val);
- IHC_training_data_PELCOfHC: one random crop per cochlea in val (28 train, 6 val).
Thus IHC_v11 and IHC_v12 do not train on the 20 val crops. train_distance_unet.py takes the split from the folders
train and val of its root.

Outputs in TARGET: the folders train and val, and crops.tsv. The script also writes doc/data/IHC_v12.tsv with the
columns Original, Standardized, Dataset and Crop_center; scripts/analysis/analyze_training_data.py adds the
measures. The README.md of TARGET is written by hand and stays.

Usage: python 2026-12_build_ihc_training_data_v12.py [-f]
"""
import argparse
import importlib.util
import itertools
import os
import re
import shutil
import sys
from collections import Counter

import numpy as np
import pandas as pd
import tifffile

from flamingo_tools.analysis.training_data_utils import check_overlapping_crops

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
ROOT = os.path.expanduser("~/Documents/lightsheet-cochlea")
SOURCES = [os.path.join(ROOT, "IHC_v11_training_data_finalized"), os.path.join(ROOT, "IHC_training_data_PELCOfHC")]
TARGET = os.path.join(ROOT, "IHC_v12_training_data")
DOC_TABLE = os.path.join(REPO, "doc", "data", "IHC_v12.tsv")
TRAINING_SCRIPT = os.path.join(REPO, "scripts", "training", "train_distance_unet.py")

SPLITS = {"train": 103, "val": 20}
VOXEL_SIZE = 0.38
# The center in the name is in micrometer in (x, y, z) order, with two exceptions
# (flamingo_tools/annotation/crop_reference.py): the M226L crops give s0 pixels in (z, y, x) order, and the MOTOF1L
# crop 0580 holds the last 330 slices of its 512 box. These cochleae have only train crops, so the overlap check never
# compares their boxes.
CENTER_PATTERN = re.compile(r"_crop_(\d{4})-(\d{4})-(\d{4})")


def crop_list():
    crops = []
    for source in SOURCES:
        table = pd.read_csv(os.path.join(source, "crops.tsv"), sep="\t")
        for name, split, n_ihc in zip(table["Name"], table["Split"], table["n_IHC"]):
            folder = os.path.join(source, split)
            crops.append({
                "Name": name, "Cochlea": name.split("_")[0], "Source": os.path.basename(source), "Split": split,
                "n_IHC": n_ihc, "image": os.path.join(folder, f"{name}.tif"),
                "label": os.path.join(folder, f"{name}_annotations.tif"),
            })
    return crops


def check_crops(crops):
    counts = dict(Counter(crop["Split"] for crop in crops))
    if counts != SPLITS:
        raise ValueError(f"Split sizes {counts}, expected {SPLITS}.")
    names = [crop["Name"] for crop in crops]
    if len(set(names)) != len(names) or any("annotations" in name for name in names) or "annotations" in TARGET:
        raise ValueError("The names are not unique, or a name or the target path contains 'annotations'.")
    for crop in crops:
        with tifffile.TiffFile(crop["image"]) as image, tifffile.TiffFile(crop["label"]) as label:
            crop["shape"] = image.series[0].shape
            if label.series[0].shape != crop["shape"]:
                raise ValueError(f"{crop['Name']}: image {crop['shape']}, label {label.series[0].shape}.")


def check_overlaps(crops):
    """No val crop overlaps a train crop of its cochlea."""
    boxes = []
    for crop in crops:
        match = CENTER_PATTERN.search(crop["Name"])
        if match:
            size = np.array(crop["shape"][::-1]) * VOXEL_SIZE
            boxes.append((crop, [float(v) for v in match.groups()], size))
    for (crop, center, size), (other, center_other, size_other) in itertools.combinations(boxes, 2):
        if crop["Cochlea"] != other["Cochlea"] or crop["Split"] == other["Split"]:
            continue
        if check_overlapping_crops(center, center_other, (size + size_other) / 2):
            raise ValueError(f"{crop['Name']} ({crop['Split']}) overlaps {other['Name']} ({other['Split']}).")


def check_training_split(crops):
    sys.path.insert(0, os.path.dirname(TRAINING_SCRIPT))
    spec = importlib.util.spec_from_file_location("train_distance_unet", TRAINING_SCRIPT)
    training = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(training)
    for split in SPLITS:
        images, _ = training.get_split_paths(TARGET, split)
        found = sorted(os.path.basename(path)[:-len(".tif")] for path in images)
        expected = sorted(crop["Name"] for crop in crops if crop["Split"] == split)
        if found != expected:
            raise ValueError(f"The training script finds {len(found)} {split} crops, expected {len(expected)}.")


def build(crops, force):
    split_dirs = [os.path.join(TARGET, split) for split in SPLITS]
    if any(os.path.exists(path) for path in split_dirs):
        if not force:
            raise FileExistsError(f"{TARGET} holds split folders. Use -f to replace them.")
        for path in split_dirs:
            shutil.rmtree(path)
    for path in split_dirs:
        os.makedirs(path)
    for crop in crops:
        for path in (crop["image"], crop["label"]):
            target = os.path.join(TARGET, crop["Split"], os.path.basename(path))
            shutil.copy2(path, target)
            if os.path.getsize(target) != os.path.getsize(path):
                raise OSError(f"Copy of {path} is incomplete.")

    table = pd.DataFrame(crops)[["Name", "Cochlea", "Source", "Split", "n_IHC"]].sort_values(["Split", "Name"])
    table.to_csv(os.path.join(TARGET, "crops.tsv"), sep="\t", index=False)
    centers = ["-".join(match.groups()) if (match := CENTER_PATTERN.search(name)) else "unknown"
               for name in table["Name"]]
    doc = pd.DataFrame({"Original": table["Name"], "Standardized": table["Name"], "Dataset": table["Split"],
                        "Crop_center": centers})
    doc.to_csv(DOC_TABLE, sep="\t", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-f", "--force", action="store_true", help="Replace the split folders and tables.")
    args = parser.parse_args()

    crops = crop_list()
    check_crops(crops)
    check_overlaps(crops)
    build(crops, args.force)
    check_training_split(crops)
    for split in SPLITS:
        subset = [crop for crop in crops if crop["Split"] == split]
        sources = dict(Counter(crop["Source"] for crop in subset))
        print(f"{split}: {len(subset)} crops, {sum(crop['n_IHC'] for crop in subset)} IHCs, {sources}")
    print(f"Next: python scripts/analysis/analyze_training_data.py -i {DOC_TABLE} -d {TARGET}")


if __name__ == "__main__":
    main()
