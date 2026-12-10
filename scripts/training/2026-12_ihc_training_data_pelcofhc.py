"""Build IHC_training_data_PELCOfHC, the IHC training crops of the PELCOfHC row-quality corrections.

Martin corrected the row-quality crops of M_AMD_N140_L/R, M_AMD_N142_L/R and M_AMD_N75_L/R with
flamingo_tools.correct_annotation (scripts/ihc_postprocessing/README.md, sections 12 and 13, at the tag
ihc-count-postprocessing-record). The reference of a crop is the file that he saw last, in this order:
- `_clean_final`: his hand edit of the cleaned copy (parent: `_clean`);
- `_edit`: his hand edit of the tool output (parent: the tool output);
- `_clean`: the cleaned copy of a round-1 session (annotation_feedback.py, at the same tag);
- the tool output.

Stages:
- replay: replay each session with the current fill and cleanup (scripts/annotation/replay_session.py). A session
  without an export cleanup (round 1) gets it as the current export does. The replays go to REPLAYED, and
  check.tsv lists the voxels that the current code changes in the final annotations.
- build: the replay, then the voxels that a hand edit changed relative to its parent file (the hand edit wins),
  then the cleanup and the checks of the IHC_v11 training data (2026-11_finalize_ihc_training_data.py). The crops
  of VAL go to val. Outputs in TARGET: the folders train and val, crops.tsv (also to
  CROP_TABLE), changes.tsv and review.tsv (the changes to check in napari). The README.md of TARGET is written by
  hand and stays.
- review: napari with the image, the reference and the final annotation of one crop, and its review points.

Usage:
    python 2026-12_ihc_training_data_pelcofhc.py --stage replay [--workers 4]
    python 2026-12_ihc_training_data_pelcofhc.py --stage build [-f] [--workers 4]
    python 2026-12_ihc_training_data_pelcofhc.py --stage review --crop <name>
"""
import argparse
import glob
import importlib.util
import json
import os
import re
import shutil
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage

from flamingo_tools.analysis.training_data_utils import check_overlapping_crops
from flamingo_tools.annotation.controller import Settings
from flamingo_tools.annotation.dataset_cleanup import (
    clean_changed_labels, fill_enclosed_background, fill_plane_holes, remap_high_ids, remove_particles,
)
from flamingo_tools.annotation.ids import restore
from flamingo_tools.annotation.session import Session, array_sha1
from flamingo_tools.cpu_utils import available_cpus

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
ROOT = os.path.expanduser("~/Documents/lightsheet-cochlea")
SOURCE = os.path.join(ROOT, "ihc_annotations")
REPLAYED = os.path.join(SOURCE, "replayed")
TARGET = os.path.join(ROOT, "IHC_training_data_PELCOfHC")
IHC_V11 = os.path.join(ROOT, "IHC_v11_training_data_finalized")
CROP_TABLE = os.path.join(REPO, "doc", "data", "records", "training_data_IHC_PELCOfHC.tsv")
COHORTS = os.path.join(REPO, "reproducibility", "cohorts.json")

# Martin revisits this crop; its annotation is in progress (`_annotations_wip.tif`).
EXCLUDE = {"M-AMD-N140-L_crop_0688-1227-0948_Vglut3"}
REFERENCES = ("_clean_final", "_edit", "_clean", "")
HAND_EDIT_PARENT = {"_clean_final": "_clean", "_edit": ""}
SPLITS = {"train": 28, "val": 6}
# One crop per cochlea, drawn on 2026-12-06 with random.Random(42) from the sorted names. The set is fixed: IHC_v12
# keeps this split, and a new draw after a new crop would move val crops into train.
VAL = {
    "M-AMD-N140-L_crop_0281-0404-0377_Vglut3",
    "M-AMD-N140-R_crop_0652-0968-0287_Vglut3",
    "M-AMD-N142-L_crop_1038-0760-1065_Vglut3",
    "M-AMD-N142-R_crop_0768-1181-0098_Vglut3",
    "M-AMD-N75-L_crop_0444-1157-0953_Vglut3",
    "M-AMD-N75-R_crop_0227-1148-0614_Vglut3",
}
VOXEL_SIZE = 0.38
# A difference to the reference with fewer voxels is in review.tsv only if it adds or removes a label, or if it
# holds a conflict.
MIN_REVIEW_SIZE = 50
FULL = np.ones((3, 3, 3), dtype=bool)

CHANGE_COLUMNS = ["name", "split", "step", "before_id", "after_id", "n_voxels", "z", "y", "x", "reason"]
REVIEW_COLUMNS = ["name", "split", "reference_id", "final_id", "n_voxels", "z", "y", "x", "cause", "n_conflict",
                  "note"]


def load_module(path, name):
    sys.path.insert(0, os.path.dirname(path))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FINALIZE = load_module(os.path.join(REPO, "scripts", "training", "2026-11_finalize_ihc_training_data.py"),
                       "finalize_ihc_training_data")
REPLAY = load_module(os.path.join(REPO, "scripts", "annotation", "replay_session.py"), "replay_session")


def cohort_of(cochlea):
    with open(COHORTS) as f:
        protocols = json.load(f)["axes"]["protocol"]
    return next(name for name, cohort in protocols.items() if cochlea in cohort["cochleae"])


def crop_list():
    """The corrected crops with their reference files and splits."""
    crops = []
    for state_path in sorted(glob.glob(os.path.join(SOURCE, "M_AMD_*", "*_session", "state.json"))):
        session = os.path.dirname(state_path)
        name = os.path.basename(session)[:-len("_session")]
        if name in EXCLUDE:
            continue
        folder = os.path.dirname(session)
        with open(state_path) as f:
            state = json.load(f)

        def path(suffix):
            return os.path.join(folder, f"{name}_annotations{suffix}.tif")

        reference = next(suffix for suffix in REFERENCES if os.path.exists(path(suffix)))
        cochlea = os.path.basename(folder)
        crops.append({
            "name": name, "cochlea": cochlea, "cohort": cohort_of(cochlea), "session": session,
            "image": os.path.join(folder, f"{name}.tif"), "tool": path(""),
            "reference_suffix": reference.lstrip("_") or "tool", "reference": path(reference),
            "hand": reference in HAND_EDIT_PARENT, "parent": path(HAND_EDIT_PARENT.get(reference, reference)),
            "export_patch": any(entry["action"] == "export_cleanup" for entry in state["patches"]),
            "n_patches": len(state["patches"]),
            "replayed": os.path.join(REPLAYED, f"{name}_annotations_replayed.tif"),
        })
    for crop in crops:
        crop["split"] = "val" if crop["name"] in VAL else "train"
    counts = Counter(crop["split"] for crop in crops)
    val_cochleae = Counter(crop["cochlea"] for crop in crops if crop["split"] == "val")
    if dict(counts) != SPLITS or set(val_cochleae.values()) != {1}:
        raise ValueError(f"Split sizes {dict(counts)}, expected {SPLITS}, with one val crop per cochlea.")
    return crops


def pair_counts(before, after, mask, limit=None):
    """The (before id, after id, voxels, center) of the voxels in mask, the largest first."""
    coords = np.nonzero(mask)
    if not len(coords[0]):
        return []
    keys = before[coords].astype("int64") * (int(after.max()) + 1) + after[coords]
    keys, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    centers = [np.bincount(inverse, weights=c) / counts for c in coords]
    rows = [(int(key // (int(after.max()) + 1)), int(key % (int(after.max()) + 1)), int(n),
             tuple(int(round(c[k])) for c in centers)) for k, (key, n) in enumerate(zip(keys, counts))]
    return sorted(rows, key=lambda row: -row[2])[:limit]


def pair_text(pairs, limit=10):
    text = "; ".join(f"{a}->{b} {n}" for a, b, n, _ in pairs[:limit])
    return text + (f"; +{len(pairs) - limit} pairs" if len(pairs) > limit else "")


# Stage replay.


def replay_crop(crop):
    with open(os.path.join(crop["session"], "state.json")) as f:
        state = json.load(f)
    base = REPLAY.session_base(crop["session"], state)
    session = Session.open(crop["session"], array_sha1(base))
    labels, stored, original = REPLAY.replay(base, session)
    if not crop["export_patch"]:
        settings = Settings(**{f.name: state["settings"][f.name] for f in fields(Settings)
                               if f.name in state["settings"]})
        changed = sorted({int(label_id) for entry in state["patches"] for label_id in entry["delta"]})
        new_ids = [label_id for label_id in changed if label_id >= len(original)]
        labels = clean_changed_labels(labels, changed, new_ids, min_size=settings.split_size,
                                      voxel_size=settings.voxel_size)[0]
    tool = tifffile.imread(crop["tool"])
    if not np.array_equal(restore(stored, original), tool):
        raise ValueError(f"{crop['name']}: the stored session does not give the tool output.")
    replayed = restore(labels, original)
    if replayed.max() > FINALIZE.ID_LIMIT:
        raise ValueError(f"{crop['name']}: largest ID {replayed.max()}.")
    replayed = replayed.astype("uint32")
    tifffile.imwrite(crop["replayed"], replayed, compression="zlib")

    parent = tifffile.imread(crop["parent"])
    parent_ids, replayed_ids = set(np.unique(parent).tolist()), set(np.unique(replayed).tolist())
    pairs = pair_counts(parent, replayed, replayed != parent)
    print(f"{crop['name']}: {sum(n for _, _, n, _ in pairs)} voxels differ from the parent file.", flush=True)
    return {
        "Name": crop["name"], "Cochlea": crop["cochlea"], "Reference": crop["reference_suffix"],
        "Parent": os.path.basename(crop["parent"])[len(crop["name"]):],
        "Export_patch": crop["export_patch"], "n_patches": crop["n_patches"],
        "replay_vs_tool": int((replayed != tool).sum()), "replay_vs_parent": sum(n for _, _, n, _ in pairs),
        "labels_removed": ",".join(map(str, sorted(parent_ids - replayed_ids))),
        "labels_added": ",".join(map(str, sorted(replayed_ids - parent_ids))),
        "changes": pair_text(pairs),
    }


def stage_replay(crops, workers):
    os.makedirs(REPLAYED, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(replay_crop, crops))
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(REPLAYED, "check.tsv"), sep="\t", index=False)
    print(table.drop(columns="changes").to_string())


# Stage build.


def check_overlaps(crops):
    """No crop overlaps another crop of its cochlea, here or in the IHC_v11 training data."""
    def center(name):
        return [float(v) for v in re.search(r"crop_(\d{4})-(\d{4})-(\d{4})", name).groups()]

    boxes = []
    for crop in crops:
        with tifffile.TiffFile(crop["image"]) as f:
            boxes.append((crop["name"], center(crop["name"]), np.array(f.series[0].shape[::-1]) * VOXEL_SIZE))
    existing = pd.read_csv(os.path.join(IHC_V11, "crops.tsv"), sep="\t")
    for name, shape in zip(existing["Name"], existing["Shape_zyx"]):
        if "_crop_" in name:
            shape_xyz = np.array([int(v) for v in shape.strip("()").split(",")][::-1])
            boxes.append((name, center(name), shape_xyz * VOXEL_SIZE))
    for k, (name, c, size) in enumerate(boxes[:len(crops)]):
        for other, c_other, size_other in boxes[k + 1:]:
            same_cochlea = name.split("_crop_")[0] == other.split("_crop_")[0]
            if same_cochlea and check_overlapping_crops(c, c_other, (size + size_other) / 2):
                raise ValueError(f"{name} overlaps {other}.")


def review_rows(crop, reference, final, merged, conflict):
    """The 26-connected pieces of the difference to the reference, per pair of ids, for a check in napari."""
    diff = final != reference
    coords = np.nonzero(diff)
    if not len(coords[0]):
        return []
    reference_ids, final_ids = set(np.unique(reference).tolist()), set(np.unique(final).tolist())
    keys = reference[coords].astype("int64") * (int(final.max()) + 1) + final[coords]
    by_merge = (merged != reference)[coords]
    by_conflict = conflict[coords]
    rows = []
    for key in np.unique(keys):
        reference_id, final_id = int(key // (int(final.max()) + 1)), int(key % (int(final.max()) + 1))
        select = np.flatnonzero(keys == key)
        points = np.stack([c[select] for c in coords], axis=1)
        start = points.min(axis=0)
        mask = np.zeros(points.max(axis=0) - start + 1, dtype=bool)
        mask[tuple((points - start).T)] = True
        pieces, _ = ndimage.label(mask, FULL)
        piece_of = pieces[tuple((points - start).T)]
        notes = []
        if reference_id and reference_id not in final_ids:
            notes.append(f"label {reference_id} removed")
        if final_id and final_id not in reference_ids:
            notes.append(f"new label {final_id}")
        for piece_id in np.unique(piece_of):
            members = select[piece_of == piece_id]
            n_conflict = int(by_conflict[members].sum())
            if len(members) < MIN_REVIEW_SIZE and not notes and not n_conflict:
                continue
            center = [int(round(c[members].mean())) for c in coords]
            cause = "replay" if by_merge[members].mean() > 0.5 else "training cleanup"
            rows.append({"name": crop["name"], "split": crop["split"], "reference_id": reference_id,
                         "final_id": final_id, "n_voxels": len(members), **dict(zip("zyx", center)),
                         "cause": cause, "n_conflict": n_conflict, "note": "; ".join(notes)})
    return rows


def build_crop(crop):
    name = crop["name"]
    replayed = tifffile.imread(crop["replayed"])
    reference = tifffile.imread(crop["reference"])
    parent = tifffile.imread(crop["parent"]) if crop["hand"] else reference
    with tifffile.TiffFile(crop["image"]) as f:
        image_shape = tuple(f.series[0].shape)

    delta = reference != parent
    conflict = delta & (replayed != parent) & (replayed != reference)
    merged = replayed.copy()
    merged[delta] = reference[delta]
    replay_mask = (replayed != parent) & ~delta
    replay_reason = "current fill and cleanup of the correction tool (replay of the session)"
    if not crop["export_patch"]:
        replay_reason += ", with the export cleanup"
    rows = [{"step": "replay", "before_id": a, "after_id": b, "n_voxels": n, **dict(zip("zyx", center)),
             "reason": replay_reason} for a, b, n, center in pair_counts(parent, replayed, replay_mask)]
    rows += [{"step": "conflict", "before_id": a, "after_id": b, "n_voxels": n, **dict(zip("zyx", center)),
              "reason": f"the replay gives {a}, the hand edit {b}; the hand edit stays"}
             for a, b, n, center in pair_counts(replayed, reference, conflict)]

    curated, remapped = remap_high_ids(merged, FINALIZE.ID_LIMIT)
    if remapped:
        raise ValueError(f"{name}: IDs above {FINALIZE.ID_LIMIT}.")
    cleaned, particles = remove_particles(curated, FINALIZE.MIN_PARTICLE_SIZE, FINALIZE.MIN_BORDER_SIZE)
    holes_3d, _ = fill_enclosed_background(cleaned, FINALIZE.MAX_ISLAND)
    holes_2d, _ = fill_plane_holes(holes_3d, FINALIZE.MAX_PLANE_HOLE)
    final, _ = fill_enclosed_background(holes_2d, FINALIZE.MAX_ISLAND)
    FINALIZE.check_annotation(name, final, image_shape)

    for record in particles:
        if record["kind"] == "piece":
            kind = f"face-connected piece with less than {FINALIZE.MIN_PARTICLE_SIZE} voxels"
        elif record["at_border"]:
            kind = f"label at the crop border with less than {FINALIZE.MIN_BORDER_SIZE} voxels"
        else:
            kind = f"label inside the crop with less than {FINALIZE.MIN_PARTICLE_SIZE} voxels"
        where = "removed" if record["target"] == 0 else "to the touching label"
        rows.append({"step": "particle", "before_id": record["label_id"], "after_id": record["target"],
                     "n_voxels": record["n_voxels"], **dict(zip("zyx", record["center"])),
                     "reason": f"particle ({kind}), {where}"})
    for step, before, after, reason in [
        ("hole_3d", cleaned, holes_3d, "background enclosed in 3D"),
        ("hole_2d", holes_3d, holes_2d, f"plane holes of at most {FINALIZE.MAX_PLANE_HOLE} pixels"),
        ("hole_3d", holes_2d, final, "background enclosed in 3D after the plane holes"),
    ]:
        for label_id, n_voxels, center in FINALIZE.filled_by_label(before, after):
            rows.append({"step": step, "before_id": 0, "after_id": label_id, "n_voxels": n_voxels,
                         **dict(zip("zyx", center)), "reason": reason})
    for row in rows:
        row.update(name=name, split=crop["split"])

    target_dir = os.path.join(TARGET, crop["split"])
    shutil.copyfile(crop["image"], os.path.join(target_dir, f"{name}.tif"))
    tifffile.imwrite(os.path.join(target_dir, f"{name}_annotations.tif"), final, compression="zlib")

    volume = Counter()
    for row in rows:
        volume[row["step"]] += row["n_voxels"]
    parts = [f"replay {volume['replay']} vox"]
    if crop["hand"]:
        parts.append(f"hand edit {int(delta.sum())} vox")
    if volume["conflict"]:
        parts.append(f"conflicts {volume['conflict']} vox")
    if particles:
        parts.append(f"{len(particles)} particles ({volume['particle']} vox)")
    for step, text in [("hole_3d", "3D holes"), ("hole_2d", "plane holes")]:
        if volume[step]:
            parts.append(f"{text} {volume[step]} vox")
    table_row = {
        "Name": name, "Cochlea": crop["cochlea"], "Cohort": crop["cohort"], "Split": crop["split"],
        "Reference": crop["reference_suffix"], "Export_patch": crop["export_patch"],
        "n_IHC_reference": len(np.unique(reference)) - 1, "n_IHC": len(np.unique(final)) - 1,
        "n_voxels_changed": int((final != reference).sum()), "replay_voxels": volume["replay"],
        "hand_voxels": int(delta.sum()), "conflict_voxels": int(conflict.sum()), "Changes": "; ".join(parts),
    }
    review = review_rows(crop, reference, final, merged, conflict)
    print(f"{name} ({crop['split']}): {table_row['n_IHC_reference']} -> {table_row['n_IHC']} IHCs; "
          f"{table_row['Changes']}; {len(review)} review items", flush=True)
    return rows, review, table_row


def check_set(crops):
    names = [crop["name"] for crop in crops]
    if len(set(names)) != len(names) or any("annotations" in name for name in names) or "annotations" in TARGET:
        raise ValueError("The names are not unique, or a name or the target path contains 'annotations'.")
    training = load_module(FINALIZE.TRAINING_SCRIPT, "train_distance_unet")
    images, labels, _ = training.get_image_and_label_paths(TARGET)
    if len(images) != len(crops) or len(labels) != len(crops):
        raise ValueError(f"The training script finds {len(images)} images, expected {len(crops)}.")


def stage_build(crops, workers, force):
    missing = [crop["name"] for crop in crops if not os.path.exists(crop["replayed"])]
    if missing:
        raise FileNotFoundError(f"No replay of {', '.join(missing)}. Run the stage replay first.")
    check_overlaps(crops)
    split_dirs = [os.path.join(TARGET, split) for split in SPLITS]
    if any(os.path.exists(path) for path in split_dirs):
        if not force:
            raise FileExistsError(f"{TARGET} holds split folders. Use -f to replace them.")
        for path in split_dirs:
            shutil.rmtree(path)
    for path in split_dirs:
        os.makedirs(path)

    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(build_crop, crops))
    check_set(crops)

    changes = [row for rows, _, _ in results for row in rows]
    integers = ["before_id", "after_id", "n_voxels", "z", "y", "x"]
    pd.DataFrame(changes, columns=CHANGE_COLUMNS).astype(dict.fromkeys(integers, "Int64")).to_csv(
        os.path.join(TARGET, "changes.tsv"), sep="\t", index=False)
    review = pd.DataFrame([row for _, rows, _ in results for row in rows], columns=REVIEW_COLUMNS)
    review.sort_values("n_voxels", ascending=False).to_csv(os.path.join(TARGET, "review.tsv"), sep="\t", index=False)
    table = pd.DataFrame([row for _, _, row in results]).sort_values(["Split", "Name"])
    table.to_csv(os.path.join(TARGET, "crops.tsv"), sep="\t", index=False)
    table.to_csv(CROP_TABLE, sep="\t", index=False)
    print(f"{len(crops)} crops, {len(changes)} changes, {len(review)} review items. Tables in {TARGET} and "
          f"{CROP_TABLE}.")


# Stage review.


def stage_review(crops, name):
    import napari

    crop = next(crop for crop in crops if crop["name"] == name)
    final = tifffile.imread(os.path.join(TARGET, crop["split"], f"{name}_annotations.tif"))
    reference = tifffile.imread(crop["reference"])
    review = pd.read_csv(os.path.join(TARGET, "review.tsv"), sep="\t")
    review = review[review["name"] == name]
    print(review.drop(columns=["name", "split"]).to_string(index=False))

    viewer = napari.Viewer()
    viewer.add_image(tifffile.imread(crop["image"]), name="Vglut3", contrast_limits=(0, 3000))
    viewer.add_labels(reference, name=f"reference ({crop['reference_suffix']})")
    viewer.add_labels(final, name="final")
    viewer.add_labels((final != reference).astype("uint8"), name="difference", visible=False)
    if len(review):
        viewer.add_points(review[["z", "y", "x"]].to_numpy(), name="review", size=12, symbol="ring",
                          face_color="yellow")
    napari.run()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=["replay", "build", "review"])
    parser.add_argument("--workers", type=int, default=min(4, available_cpus()),
                        help="Crops in parallel.")
    parser.add_argument("-f", "--force", action="store_true", help="Replace the split folders and tables.")
    parser.add_argument("--crop", help="The crop of the stage review.")
    args = parser.parse_args()

    crops = crop_list()
    if args.stage == "replay":
        stage_replay(crops, args.workers)
    elif args.stage == "build":
        stage_build(crops, args.workers, args.force)
    else:
        stage_review(crops, args.crop)


if __name__ == "__main__":
    main()
