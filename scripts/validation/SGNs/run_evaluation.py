import argparse
import os
from glob import glob
from typing import List, Optional

import pandas as pd
from flamingo_tools.json_utils import check_new_key, update_json
from flamingo_tools.validation import (
    _parse_annotation_path, compute_scores_for_annotated_slice, compute_scores_from_counts,
    fetch_data_for_evaluation,
)

ROOT = "/mnt/vast-nhr/projects/nim00007/data/moser/cochlea-lightsheet/AnnotatedImageCrops/F1ValidationSGNs/final_annotations"  # noqa
ANNOTATION_FOLDERS = ["final_consensus_annotations"]
MATCHING_TOLERANCE = 5

# The MoBIE dataset name differs from the cochlea name parsed from the annotation file.
MOBIE_NAMES = {"M_LR_000169_R": "M_LR_000169_R_fused"}

COMPONENT_DICT = {
    "SGN_v2": {
        "M_AMD_000058_L": [1],
        "M_LR_000169_R": [1],
        "M_LR_000226_L": [1],
        "M_LR_000227_L": [1],
        "M_LR_000227_R": [1],
    },
    "SGN_v2-1": {
        "M_AMD_000058_L": [1],
        "M_LR_000169_R": [1],
        "M_LR_000226_L": [1],
        "M_LR_000227_L": [1],
        "M_LR_000227_R": [1],
    },
    "SGN_v2-2": {
        "M_AMD_000058_L": [1],
        "M_LR_000169_R": [1],
        "M_LR_000226_L": [1],
        "M_LR_000227_L": [1],
        "M_LR_000227_R": [1],
    },
    "SGN_v2-3": {
        "M_AMD_000058_L": [1],
        "M_LR_000169_R": [1],
        "M_LR_000226_L": [1],
        "M_LR_000227_L": [1],
        "M_LR_000227_R": [1],
    },
    "SGN_v2-4": {
        "M_AMD_000058_L": [1],
        "M_LR_000169_R": [1],
        "M_LR_000226_L": [1],
        "M_LR_000227_L": [1],
        "M_LR_000227_R": [1],
    },
    "SGN_v3": {
        "M_AMD_000058_L": [1],
        "M_LR_000169_R": [1],
        "M_LR_000226_L": [1],
        "M_LR_000227_L": [1],
        "M_LR_000227_R": [1],
    },
}


def run_evaluation(
    root: str,
    annotation_folders: List[str],
    output_file: Optional[str],
    cache_folder: Optional[str],
    segmentation_name: str,
    local_root: Optional[str] = None,
    cochleae: Optional[List[str]] = None,
    overwrite: bool = False,
) -> None:
    """Evaluate an SGN segmentation against the manual annotations of thin validation slices.

    The annotated slices are thin slabs of a full cochlea volume. A network applied to such a
    slab cannot reach its full accuracy, so the segmentation is taken from the full 3D volume
    on S3 instead.

    Args:
        root: Root directory with the annotation folders.
        annotation_folders: Folders with the annotations in CSV format, relative to root.
        output_file: Optional path of the accuracy JSON file.
        cache_folder: Optional folder for caching the downloaded segmentation slices.
        segmentation_name: Name of the segmentation in the S3 bucket.
        local_root: Optional root of a local pipeline output tree, laid out as
            '<local_root>/<cochlea>/<segmentation_name>'. If given, the segmentation and the
            component labels are read from there and nothing is read from S3.
        cochleae: Optional cochleae to evaluate. The slices of other cochleae are left out, e.g.
            to compare two segmentations on the cochleae that both of them cover. Each JSON entry lists
            its crops.
        overwrite: Replace an existing entry of the accuracy JSON file.
    """
    version_key = "_".join(segmentation_name.split("_")[1:])
    check_new_key(output_file, version_key, overwrite)

    slices = []
    for folder in annotation_folders:
        annotator = "consensus" if "consensus" in folder else folder[len("Annotations"):]
        for annotation_path in sorted(glob(os.path.join(root, folder, "*.csv"))):
            cochlea, slice_id = _parse_annotation_path(annotation_path)
            if cochleae is None or cochlea in cochleae:
                slices.append((annotator, annotation_path, cochlea, slice_id))
    if cochleae is not None:
        missing = sorted(set(cochleae) - {cochlea for _, _, cochlea, _ in slices})
        if missing:
            raise ValueError(f"No annotated slice for the cochleae {missing}.")

    results = {
        "annotator": [],
        "cochlea": [],
        "slice": [],
        "tp": [],
        "fp": [],
        "fn": [],
        "name": [],
    }

    if cache_folder is not None:
        os.makedirs(cache_folder, exist_ok=True)

    for annotator, annotation_path, cochlea, slice_id in slices:
        print(annotation_path)
        component = COMPONENT_DICT.get(segmentation_name, {}).get(cochlea, [1])

        # The local tree is keyed by the plain cochlea name, so MOBIE_NAMES only applies to S3.
        segmentation_folder = None
        if local_root is not None:
            segmentation_folder = os.path.join(local_root, cochlea, segmentation_name)
            if not os.path.isdir(segmentation_folder):
                raise FileNotFoundError(segmentation_folder)

        print(f"Run evaluation for {annotator}, {cochlea}, z={slice_id}")
        segmentation, annotations = fetch_data_for_evaluation(
            annotation_path, components_for_postprocessing=component,
            seg_name=segmentation_name,
            cochlea=None if local_root is not None else MOBIE_NAMES.get(cochlea),
            cache_path=None if cache_folder is None else os.path.join(cache_folder, f"{cochlea}_{slice_id}.tif"),
            segmentation_folder=segmentation_folder,
        )
        print(f"Evaluating segmentation with shape {segmentation.shape}")
        scores = compute_scores_for_annotated_slice(
            segmentation, annotations, matching_tolerance=MATCHING_TOLERANCE
        )
        results["annotator"].append(annotator)
        results["name"].append(os.path.splitext(os.path.basename(annotation_path))[0])
        results["cochlea"].append(cochlea)
        results["slice"].append(slice_id)
        results["tp"].append(scores["tp"])
        results["fp"].append(scores["fp"])
        results["fn"].append(scores["fn"])

    table = pd.DataFrame(results)
    scores = compute_scores_from_counts(int(table.tp.sum()), int(table.fp.sum()), int(table.fn.sum()))

    print("All results:")
    print(table)
    print("Evaluation:")
    print("Precision:", scores["precision"])
    print("Recall:", scores["recall"])
    print("F1-Score:", scores["f1-score"])

    if output_file is not None:
        update_json({version_key: {
            "crops": table["name"].tolist(),
            "tp": [int(v) for v in table["tp"]],
            "fp": [int(v) for v in table["fp"]],
            "fn": [int(v) for v in table["fn"]],
            **scores,
        }}, output_file)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate an SGN segmentation against the manual annotations of validation slices.")
    parser.add_argument("-i", "--input", default=ROOT,
                        help="Root directory with the annotation folders.")
    parser.add_argument("--folders", default=ANNOTATION_FOLDERS, nargs="+",
                        help="Folders with the annotations in CSV format, relative to the input directory.")
    parser.add_argument("-o", "--output_dir", type=str, default=None,
                        help="Optional directory to save the accuracy JSON file (SGN_3D.json).")
    parser.add_argument("--segmentation_name", default="SGN_v2",
                        help="Name of the segmentation in the S3 bucket.")
    parser.add_argument("--cache_folder", default=None,
                        help="Optional folder for caching the downloaded segmentation slices. "
                        "The cache file names do not contain the segmentation name, so use a "
                        "separate folder per segmentation.")
    parser.add_argument("--local_root", default=None,
                        help="Optional root of a local pipeline output tree, laid out as "
                        "'<local_root>/<cochlea>/<segmentation_name>' and holding "
                        "segmentation.zarr and default_components.tsv. Reads nothing from S3.")
    parser.add_argument("--cochleae", nargs="+", default=None,
                        help="Optional cochleae to evaluate, e.g. M_LR_000226_L. The slices of the other "
                        "cochleae are left out.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace an existing entry of SGN_3D.json. Without it, an existing entry is an error.")
    args = parser.parse_args()

    output_file = None
    if args.output_dir is not None:
        output_file = os.path.join(args.output_dir, "SGN_3D.json")

    run_evaluation(args.input, args.folders, output_file, args.cache_folder, args.segmentation_name,
                   local_root=args.local_root, cochleae=args.cochleae, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
