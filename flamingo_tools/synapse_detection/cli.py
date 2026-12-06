"""@private
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from flamingo_tools.s3_utils import read_table
from flamingo_tools.synapse_detection.spot_intensity import (
    DEFAULT_BACKGROUND_RADII, DEFAULT_CORE_RADIUS, DEFAULT_SIGNAL_HALO, spot_intensity_table,
)
from flamingo_tools.synapse_detection.stain_comparison import (
    COORDINATES, compare_stains, select_excess_ihcs, write_crop_json,
)


def _file_prefix(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def spot_intensity():
    """The console script flamingo_tools.spot_intensity."""
    parser = argparse.ArgumentParser(
        description="Measure the stain intensity at synapse detections: the signal, the core mean and the "
        "integrated intensity, and the local background with the ratio and the signal-to-noise ratio."
    )
    parser.add_argument("-t", "--table", required=True, help="Spot table with 'x', 'y', 'z' in micrometer.")
    parser.add_argument("-i", "--image_paths", required=True, nargs="+",
                        help="Image volumes, e.g. M_AMD_000117_L/images/ome-zarr/CTBP2.ome.zarr.")
    parser.add_argument("-o", "--output", required=True, help="Output TSV file.")
    parser.add_argument("--channel_names", nargs="+", default=None,
                        help="Column prefixes for the channels. Default: the image file names.")
    parser.add_argument("--id_column", default=None,
                        help="Write only this column of the spot table, e.g. spot_id, and the measures. "
                        "Default: write all columns of the spot table.")
    parser.add_argument("-k", "--input_key", default="s0", help="Key of the image data. Default: s0")
    parser.add_argument("--voxel_size", type=float, nargs=3, default=[0.38, 0.38, 0.38],
                        help="Voxel size in micrometer (x, y, z).")
    parser.add_argument("--signal_halo", type=int, default=DEFAULT_SIGNAL_HALO,
                        help="Halo in voxels around the spot voxel for the signal: 0 = spot voxel only, "
                        f"1 = 3 x 3 x 3 voxels. Default: {DEFAULT_SIGNAL_HALO}")
    parser.add_argument("--core_radius", type=float, nargs=3, default=list(DEFAULT_CORE_RADIUS),
                        help="Semi-axes of the core ellipsoid in micrometer (x, y, z).")
    parser.add_argument("--background_radii", type=float, nargs=6,
                        default=[r for radius in DEFAULT_BACKGROUND_RADII for r in radius],
                        help="Inner and outer semi-axes of the background shell in micrometer "
                        "(x_in, y_in, z_in, x_out, y_out, z_out).")
    parser.add_argument("--n_threads", type=int, default=None, help="Number of threads.")
    parser.add_argument("--s3_images", action="store_true", help="Read the images from the S3 bucket.")
    parser.add_argument("--s3_table", action="store_true", help="Read the spot table from the S3 bucket.")
    parser.add_argument("--s3_credentials", default=None,
                        help="Input file containing S3 credentials. "
                        "Optional if AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY were exported.")
    parser.add_argument("--s3_bucket_name", default=None, help="S3 bucket name. Optional if BUCKET_NAME was exported.")
    parser.add_argument("--s3_service_endpoint", default=None,
                        help="S3 service endpoint. Optional if SERVICE_ENDPOINT was exported.")
    args = parser.parse_args()

    spot_intensity_table(
        table_path=args.table, image_paths=args.image_paths, output_path=args.output,
        channel_names=args.channel_names, id_column=args.id_column, input_key=args.input_key,
        voxel_size=args.voxel_size,
        s3_images=args.s3_images, s3_table=args.s3_table, s3_credentials=args.s3_credentials,
        s3_bucket_name=args.s3_bucket_name, s3_service_endpoint=args.s3_service_endpoint,
        signal_halo=args.signal_halo, core_radius=args.core_radius,
        background_radii=(args.background_radii[:3], args.background_radii[3:]),
        n_threads=args.n_threads,
    )


def stain_comparison():
    """The console script flamingo_tools.stain_comparison."""
    parser = argparse.ArgumentParser(
        description="Compare the spots of a test stain (e.g. Homer1) with a reference stain (e.g. CtBP2): match "
        "status, intensity summary and a threshold sweep on the test stain. The input tables come from "
        "flamingo_tools.spot_intensity."
    )
    parser.add_argument("-r", "--reference", required=True, help="Spot intensity table of the reference stain.")
    parser.add_argument("-t", "--test", required=True, help="Spot intensity table of the test stain.")
    parser.add_argument("--reference_channel", required=True, help="Channel of the reference stain, e.g. CTBP2.")
    parser.add_argument("--test_channel", required=True, help="Channel of the test stain, e.g. Homer1.")
    parser.add_argument("-o", "--output_folder", required=True, help="Output folder.")
    parser.add_argument("--max_dist", type=float, default=2.0,
                        help="Maximum distance in micrometer for a match between two spots. Default: 2")
    parser.add_argument("--sweep_measure", default="snr",
                        help="Measure of the test channel for the threshold sweep. Default: snr")
    parser.add_argument("--thresholds", type=float, nargs="+", default=None,
                        help="Thresholds of the sweep. Default: the 0 to 95 %% quantiles in steps of 5 %%.")
    parser.add_argument("--ihc_table", default=None,
                        help="IHC table for the selection of valid IHCs. Without it, all spots are compared.")
    parser.add_argument("--ihc_column", default="component_labels",
                        help="Column of the IHC table for the selection. Default: component_labels")
    parser.add_argument("-c", "--components", type=int, nargs="+", default=[1],
                        help="Values of '--ihc_column' that select the valid IHCs. Default: 1")
    parser.add_argument("--s3", action="store_true", help="Read the IHC table from the S3 bucket.")
    parser.add_argument("--s3_credentials", default=None,
                        help="Input file containing S3 credentials. "
                        "Optional if AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY were exported.")
    parser.add_argument("--s3_bucket_name", default=None, help="S3 bucket name. Optional if BUCKET_NAME was exported.")
    parser.add_argument("--s3_service_endpoint", default=None,
                        help="S3 service endpoint. Optional if SERVICE_ENDPOINT was exported.")

    crops = parser.add_argument_group(
        "crops", "Write a block-extraction JSON file with crops at the IHCs with the most unmatched test spots."
    )
    crops.add_argument("--crop_json", default=None, help="Output JSON file for flamingo_tools.extract_blocks.")
    crops.add_argument("--n_crops", type=int, default=3, help="Number of crops. Default: 3")
    crops.add_argument("--dataset_name", default=None, help="Name of the cochlea.")
    crops.add_argument("--image_channel", nargs="+", default=None, help="Channels to crop.")
    crops.add_argument("--segmentation_channel", default=None, help="Segmentation channel.")
    crops.add_argument("--roi_halo", type=int, nargs=3, default=[128, 128, 128],
                       help="Halo around the crop center in voxels (x, y, z). Default: 128 128 128")
    crops.add_argument("--voxel_size", type=float, nargs=3, default=[0.38, 0.38, 0.38],
                       help="Voxel size in micrometer (x, y, z).")
    crops.add_argument("-f", "--force", action="store_true", help="Overwrite an existing crop JSON file.")
    args = parser.parse_args()

    if args.crop_json is not None and (args.ihc_table is None or args.dataset_name is None or not args.image_channel):
        parser.error("--crop_json requires --ihc_table, --dataset_name and --image_channel.")

    ihc_table, valid_ihcs = None, None
    if args.ihc_table is not None:
        ihc_table = read_table(
            args.ihc_table, args.s3, bucket_name=args.s3_bucket_name,
            service_endpoint=args.s3_service_endpoint, credential_file=args.s3_credentials,
        )
        valid_ihcs = ihc_table.label_id[ihc_table[args.ihc_column].isin(args.components)].astype(int).tolist()

    result = compare_stains(
        reference=pd.read_csv(args.reference, sep="\t"),
        test=pd.read_csv(args.test, sep="\t"),
        reference_channel=args.reference_channel,
        test_channel=args.test_channel,
        output_folder=args.output_folder,
        reference_name=_file_prefix(args.reference),
        test_name=_file_prefix(args.test),
        valid_ihcs=valid_ihcs,
        max_dist=args.max_dist,
        sweep_measure=args.sweep_measure,
        thresholds=args.thresholds,
    )
    print(json.dumps({key: value for key, value in result["summary"].items() if key != "median"}, indent=2))

    if args.crop_json is not None:
        crop_extent = 2 * np.asarray(args.roi_halo) * np.asarray(args.voxel_size)
        selected = select_excess_ihcs(result["test"], ihc_table, n_ihcs=args.n_crops, crop_extent=crop_extent)
        print("Crops at the IHCs with the most unmatched test spots:")
        print(selected.to_string(index=False))
        write_crop_json(
            args.crop_json, selected[COORDINATES].to_numpy(), dataset_name=args.dataset_name,
            image_channel=args.image_channel, roi_halo=args.roi_halo,
            segmentation_channel=args.segmentation_channel, force_overwrite=args.force,
        )
