"""Build the synapse training data v12: the crops of v11 and the 18 manually annotated MWfLS crops, with standard names.

The script copies the crops byte for byte. It does not change an image or a label. The sources under ROOT:
- train_data: the 29 training crops of v11, identical to the cluster folder training_data/synapses/training_data/v11;
- test_data/images: the images of the 6 consensus crops;
- consensus_annotation: the labels of the 6 consensus crops (1,149 consensus points), a copy of the cluster folder
  AnnotatedImageCrops/Synapses_2026-04/consensus_annotation. test_data/labels is an older copy with 1,133 points;
- mwfls_manual_2026-11-30: the 18 MWfLS crops with the manual annotations of 2026-11-30 and summary.tsv.

The split:
- the v11 crops keep the v11 split: train, val = consensus apex1 and base1, test = consensus apex2, mid1, mid2, base2;
- the MWfLS crops are split by animal: M-AMD-000127-L and -R test, M-AMD-000126-L val, the other crops train.

The name: the 'Standardized' name of doc/data/synapses_v5.tsv. An MWfLS crop gets the marker '_CTBP2'.

Outputs: ROOT/v12_train_data (train and val crops, train_val_split.json) and ROOT/v12_test_data (test crops), each with
images, labels, crops.tsv and changes.tsv. The crops table of both folders also goes to
doc/data/records/training_data_synapses_v12.tsv. The README.md of each folder is written by hand and stays.

Usage: python 2026-12_build_synapse_training_data_v12.py -r <synapse_training_data folder> [-f]
"""
import argparse
import filecmp
import json
import os
import re
import shutil
from collections import Counter
from glob import glob

import numpy as np
import pandas as pd
import zarr

from flamingo_tools.synapse_detection.detection_dataset import read_csv_points

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
NAME_TABLE = os.path.join(REPO, "doc", "data", "synapses_v5.tsv")
CROP_TABLE = os.path.join(REPO, "doc", "data", "records", "training_data_synapses_v12.tsv")

V11, CONSENSUS, MWFLS = "v11_train", "consensus_2026-04", "mwfls_2026-11-30"
SOURCES = {
    V11: ("train_data/images", "train_data/labels"),
    CONSENSUS: ("test_data/images", "consensus_annotation"),
    MWFLS: ("mwfls_manual_2026-11-30/images", "mwfls_manual_2026-11-30/labels"),
}
MWFLS_SUMMARY = "mwfls_manual_2026-11-30/summary.tsv"
TARGETS = {"train": "v12_train_data", "val": "v12_train_data", "test": "v12_test_data"}
SPLITS = {"train": 38, "val": 5, "test": 10}

CONSENSUS_SPLIT = {
    "MLR226L_Vglut3Ctbp2_apex1_p50-140": "val",
    "MLR226L_Vglut3Ctbp2_base1_reslice_p122-256": "val",
    "MLR226L_Vglut3Ctbp2_apex2_p1-134": "test",
    "MLR226L_Vglut3Ctbp2_base2_p40-130": "test",
    "MLR226L_Vglut3Ctbp2_mid1_resliced_p70-185": "test",
    "MLR226L_Vglut3Ctbp2_mid2_p65-195": "test",
}
# The consensus points per split. The older copy of the consensus labels has 409 (val) and 724 (test).
CONSENSUS_POINTS = {"val": 416, "test": 733}

# The L and R ears of one animal share the stain and the preparation, so the MWfLS test animal is not in train or val.
MWFLS_SPLIT = {"M-AMD-000127-L": "test", "M-AMD-000127-R": "test", "M-AMD-000126-L": "val"}
MWFLS_REASONS = {
    "test": "new MWfLS crop; animal 127 is the MWfLS test animal",
    "val": "new MWfLS crop; 126_L is the MWfLS val ear",
    "train": "new MWfLS crop; train",
}

MARKER = "_CTBP2"
NAME_PATTERN = re.compile(r"^[A-Z]+-[A-Z]+-[0-9A-Z]+-[LR]_crop_[0-9a-z-]+" + MARKER + "$")
CENTER_PATTERN = re.compile(r"_crop_(\d{4}-\d{4}-\d{4})" + MARKER + "$")
POSITION_PATTERN = re.compile(r"_crop_(apex|mid|base)\d?" + MARKER + "$")
# Imaris puts a spot outside the image on the center of the first or last voxel layer (coordinate 0.5 or shape - 0.5).
BORDER_TOLERANCE = 1e-3

CHANGE_COLUMNS = ["name", "original", "split", "step", "source", "reason"]
CROP_COLUMNS = ["Original", "Name", "Split", "Source", "Cochlea", "Position", "Crop_center", "Shape_zyx",
                "Shape_ihc_zyx", "n_points", "n_rows", "n_IHC", "n_border_points"]


def crop_list(root):
    standard = pd.read_csv(NAME_TABLE, sep="\t", dtype=str).set_index("Original")
    crops = []

    image_dir, label_dir = SOURCES[V11]
    for image in sorted(glob(os.path.join(root, image_dir, "*.zarr"))):
        original = os.path.splitext(os.path.basename(image))[0]
        crops.append({"original": original, "name": standard.at[original, "Standardized"], "split": "train",
                      "source": V11, "crop_center": standard.at[original, "Crop_center"]})

    for original, split in CONSENSUS_SPLIT.items():
        crops.append({"original": original, "name": standard.at[original, "Standardized"], "split": split,
                      "source": CONSENSUS, "crop_center": standard.at[original, "Crop_center"]})

    summary = pd.read_csv(os.path.join(root, MWFLS_SUMMARY), sep="\t")
    for row in summary.itertuples():
        name = f"{row.name}{MARKER}"
        crops.append({"original": row.name, "name": name, "split": MWFLS_SPLIT.get(cochlea(name), "train"),
                      "source": MWFLS, "crop_center": CENTER_PATTERN.search(name).group(1),
                      "position": row.position, "n_ihc": row.n_ihcs, "n_synapses": row.n_synapses})

    for crop in crops:
        image_dir, label_dir = SOURCES[crop["source"]]
        crop["image"] = os.path.join(root, image_dir, f"{crop['original']}.zarr")
        crop["label"] = os.path.join(root, label_dir, f"{crop['original']}.csv")
        if "position" not in crop:
            match = POSITION_PATTERN.search(crop["name"])
            crop["position"] = match.group(1) if match else ""
    return crops


def cochlea(name):
    return name.split("_crop_")[0]


def same_files(source, target):
    """True if the file or folder `target` is a byte copy of `source`."""
    if os.path.isfile(source):
        return filecmp.cmp(source, target, shallow=False)
    files = sorted(os.path.relpath(os.path.join(d, f), source) for d, _, fs in os.walk(source) for f in fs)
    copies = sorted(os.path.relpath(os.path.join(d, f), target) for d, _, fs in os.walk(target) for f in fs)
    return files == copies and all(
        filecmp.cmp(os.path.join(source, f), os.path.join(target, f), shallow=False) for f in files
    )


def copy_crop(crop, root):
    target = os.path.join(root, TARGETS[crop["split"]])
    image = os.path.join(target, "images", f"{crop['name']}.zarr")
    label = os.path.join(target, "labels", f"{crop['name']}.csv")
    shutil.copytree(crop["image"], image)
    shutil.copy2(crop["label"], label)
    if not (same_files(crop["image"], image) and same_files(crop["label"], label)):
        raise ValueError(f"{crop['name']}: the copy differs from the source.")
    return image, label


def crop_row(crop, image, label):
    group = zarr.open(image, mode="r")
    keys = set(group.array_keys())
    if "raw" not in keys:
        raise ValueError(f"{crop['name']}: no 'raw' array.")
    if crop["split"] != "train" and "raw_ihc" not in keys:
        raise ValueError(f"{crop['name']}: no 'raw_ihc' array; the evaluation segments the IHCs from it.")
    shape = group["raw"].shape
    points = read_csv_points(label)
    border = (points <= 0.5 + BORDER_TOLERANCE) | (points >= np.array(shape) - 0.5 - BORDER_TOLERANCE)
    return {
        "Original": crop["original"], "Name": crop["name"], "Split": crop["split"], "Source": crop["source"],
        "Cochlea": cochlea(crop["name"]), "Position": crop["position"], "Crop_center": crop["crop_center"],
        "Shape_zyx": str(tuple(shape)),
        "Shape_ihc_zyx": str(tuple(group["raw_ihc"].shape)) if "raw_ihc" in keys else "",
        "n_points": len(points), "n_rows": len(pd.read_csv(label)), "n_IHC": crop.get("n_ihc"),
        "n_border_points": int(border.any(axis=1).sum()),
    }


def change_rows(crop):
    rows = []
    if crop["source"] == MWFLS:
        rows.append({"step": "add", "reason": MWFLS_REASONS[crop["split"]]})
    if crop["name"] != crop["original"]:
        reason = "standard name: the crop name and the marker _CTBP2" if crop["source"] == MWFLS else \
            "standard name (doc/data/synapses_v5.tsv)"
        rows.append({"step": "rename", "reason": reason})
    keys = {"name": crop["name"], "original": crop["original"], "split": crop["split"], "source": crop["source"]}
    return [{**keys, **row} for row in rows]


def check_set(crops, table, root):
    names = [crop["name"] for crop in crops]
    if len(set(names)) != len(names):
        raise ValueError("The names are not unique.")
    wrong = [name for name in names if not NAME_PATTERN.match(name)]
    if wrong:
        raise ValueError(f"Names without the standard pattern: {wrong}")
    counts = Counter(crop["split"] for crop in crops)
    if dict(counts) != SPLITS:
        raise ValueError(f"Split sizes {dict(counts)}, expected {SPLITS}.")

    # The animal is the cochlea ID without the side.
    test_animals = {ear[:-2] for ear, split in MWFLS_SPLIT.items() if split == "test"}
    leaks = [c["name"] for c in crops if c["split"] != "test" and cochlea(c["name"])[:-2] in test_animals]
    if leaks:
        raise ValueError(f"Crops of the MWfLS test animal outside the test split: {leaks}")

    consensus = table[table.Source == CONSENSUS].groupby("Split").n_points.sum().to_dict()
    if consensus != CONSENSUS_POINTS:
        raise ValueError(f"Consensus points {consensus}, expected {CONSENSUS_POINTS}. Is the label copy outdated?")
    for crop, row in zip(crops, table.itertuples()):
        if crop["source"] == MWFLS and row.n_points != crop["n_synapses"]:
            raise ValueError(f"{crop['name']}: {row.n_points} points, summary.tsv has {crop['n_synapses']}.")

    # The data discovery of train_synapse_detection.py: every zarr in images and every CSV in labels, and the names
    # of train_val_split.json.
    for folder in set(TARGETS.values()):
        expected = sum(n for split, n in SPLITS.items() if TARGETS[split] == folder)
        images = sorted(glob(os.path.join(root, folder, "images", "*.zarr")))
        labels = sorted(glob(os.path.join(root, folder, "labels", "*.csv")))
        if len(images) != expected or len(labels) != expected:
            raise ValueError(f"{folder}: {len(images)} images and {len(labels)} labels, expected {expected}.")
    train_dir = os.path.join(root, TARGETS["train"])
    with open(os.path.join(train_dir, "train_val_split.json")) as f:
        split = json.load(f)
    listed = split["train"] + split["val"]
    stems = {os.path.splitext(os.path.basename(p))[0] for p in glob(os.path.join(train_dir, "images", "*.zarr"))}
    if len(listed) != len(set(listed)) or set(listed) != stems:
        raise ValueError("train_val_split.json does not list each crop of the train folder once.")
    for name in listed:
        for path in (os.path.join(train_dir, "images", f"{name}.zarr"),
                     os.path.join(train_dir, "labels", f"{name}.csv")):
            if not os.path.exists(path):
                raise ValueError(f"Missing {path}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-r", "--root", required=True, help="The synapse_training_data folder with the sources.")
    parser.add_argument("-f", "--force", action="store_true", help="Replace the images, labels and tables.")
    args = parser.parse_args()
    root = args.root

    folders = sorted(set(TARGETS.values()))
    data_dirs = [os.path.join(root, folder, sub) for folder in folders for sub in ("images", "labels")]
    if any(os.path.exists(path) for path in data_dirs):
        if not args.force:
            raise FileExistsError(f"{root} holds v12 data. Use -f to replace it.")
        for path in data_dirs:
            shutil.rmtree(path, ignore_errors=True)
    for path in data_dirs:
        os.makedirs(path)

    crops = crop_list(root)
    rows, changes = [], []
    for k, crop in enumerate(crops, start=1):
        image, label = copy_crop(crop, root)
        rows.append(crop_row(crop, image, label))
        changes += change_rows(crop)
        print(f"{k}/{len(crops)} {crop['split']:5} {crop['name']}: {rows[-1]['n_points']} points", flush=True)
    table = pd.DataFrame(rows, columns=CROP_COLUMNS).astype({"n_IHC": "Int64"})
    changes = pd.DataFrame(changes, columns=CHANGE_COLUMNS)

    split = {s: sorted(c["name"] for c in crops if c["split"] == s) for s in ("train", "val")}
    with open(os.path.join(root, TARGETS["train"], "train_val_split.json"), "w") as f:
        json.dump(split, f, indent="\t", separators=(",", ": "))
        f.write("\n")
    check_set(crops, table, root)

    table = table.sort_values(["Split", "Name"])
    for folder in sorted(set(TARGETS.values())):
        splits = [s for s, f in TARGETS.items() if f == folder]
        table[table.Split.isin(splits)].to_csv(os.path.join(root, folder, "crops.tsv"), sep="\t", index=False)
        changes[changes.split.isin(splits)].to_csv(os.path.join(root, folder, "changes.tsv"), sep="\t", index=False)
    table.to_csv(CROP_TABLE, sep="\t", index=False)

    summary = table.groupby(["Split", "Source"]).agg(crops=("Name", "size"), points=("n_points", "sum"))
    print(summary.to_string())
    print(f"{len(crops)} crops, {len(changes)} changes. Tables in {root} and {CROP_TABLE}.")


if __name__ == "__main__":
    main()
