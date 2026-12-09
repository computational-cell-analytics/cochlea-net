"""@private
"""
import argparse
import os

import pandas as pd

from .label_components import label_components_json_wrapper, label_components_single
from .cochlea_mapping import CENTRAL_PATH_METHODS, equidistant_centers_json_wrapper, tonotopic_mapping_json_wrapper
from flamingo_tools.cli_utils import check_mode_options
from flamingo_tools.json_utils import export_dictionary_as_json
from flamingo_tools.postprocessing.measurements import object_measures_json_wrapper
from flamingo_tools.postprocessing.extract_block_utils import extract_block_json_wrapper
from flamingo_tools.s3_utils import MOBIE_FOLDER, split_table_path
from flamingo_tools.analysis.central_path_utils import export_central_paths
from flamingo_tools.analysis.density_utils import calc_sgn_density

# Shared by the two commands that find a central path, so the two cannot drift apart.
PATH_METHOD_HELP = ("Method for finding the central path through the segmentation. "
                    "Default: 'edt_refined' for sgn, 'graph' for ihc. "
                    "'edt' is the method that was used for the CochleaNet paper.")


# The modes of extract_blocks, as named in its error messages.
_INPUT = "--input"
_EXTRACT = "--json_info without --find_centers"
_CENTERS = "--json_info --find_centers"
_CENTERS_ONLY = "--json_info --find_centers without --output"
_CENTER_OPTIONS = ("n_blocks", "cell_type", "component_list", "include_gap", "path_method")


def _is_table_source(value: str) -> bool:
    """A value of --point_tables without a path separator and without a file extension names a MoBIE table."""
    return os.path.basename(value) == value and not os.path.splitext(value)[1]


def extract_blocks():
    parser = argparse.ArgumentParser(
        description="Extract region of interest (ROI) blocks around center coordinates. "
        "'--input' extracts one block from image data. '--json_info' extracts one block for each crop center "
        "and image channel of a block parameter file, see flamingo_tools.json_extract_blocks.")

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("-i", "--input", type=str, default=None,
                        help="Input path to image data in n5/ome-zarr/TIF format. "
                        "Extracts one block around '--coords'.")
    source.add_argument("--json_info", type=str, default=None,
                        help="JSON file with block parameters. The paths of the image data are derived from the "
                        "'dataset_name' and 'image_channel' of each entry.")
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="Output directory, or output file for one block. "
                        "Optional only for '--json_info --find_centers', which then only updates the JSON file.")

    # options for one block
    parser.add_argument("-c", "--coords", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                        help="Center of the block in micrometer. Required for '--input'.")
    parser.add_argument("--roi_halo", type=int, nargs=3, default=[128, 128, 64], metavar=("X", "Y", "Z"),
                        help="ROI halo around the center in voxels, for '--input'. "
                        "Each entry of a JSON file has its own. Default: 128 128 64")
    parser.add_argument("--dataset_name", type=str, default=None,
                        help="Name of dataset/cochlea, e.g. M_AMD_N75_L, for '--input'. Used as prefix in output name.")
    parser.add_argument("--image_channel", type=str, default=None,
                        help="Name of image channel/stain, e.g. PV, for '--input'. Used as suffix in output name.")

    # options for the JSON file
    parser.add_argument("--mobie_dir", type=str, default=MOBIE_FOLDER,
                        help="Directory containing MoBIE project, for '--json_info'.")
    parser.add_argument("--find_centers", action="store_true",
                        help="Find equidistant crop centers along the central path of the 'segmentation_channel' of "
                        "each entry and write them into the JSON file before the extraction. This replaces the crop "
                        "centers of every entry. If the number of crop centers of an entry differs from its "
                        "'n_blocks', the crop centers were set by hand, and the command stops before the file "
                        "changes.")
    parser.add_argument("-n", "--n_blocks", type=int, default=6,
                        help="Number of blocks, for '--find_centers'. Default: 6")
    parser.add_argument("--cell_type", type=str, default="sgn", choices=["sgn", "ihc"],
                        help="Cell type of segmentation, for '--find_centers'. Default: sgn")
    parser.add_argument("--component_list", type=int, nargs="+", default=[1],
                        help="List of connected components, for '--find_centers'. Default: 1")
    parser.add_argument("--include_gap", action="store_true",
                        help="Include the distance between different components for calculating the run length, "
                        "for '--find_centers'. Use the same setting as for the tonotopic mapping of the cochlea.")
    parser.add_argument("--path_method", type=str, default=None, choices=sorted(CENTRAL_PATH_METHODS),
                        help=PATH_METHOD_HELP + " For '--find_centers'.")

    # options for the extraction
    parser.add_argument("-k", "--input_key", type=str, default="s0",
                        help="Input key for data in input file with n5/OME-ZARR format. Default: s0")
    parser.add_argument("--output_key", type=str, default=None,
                        help="Output key for data in output file with n5 format. Default: TIF file.")
    parser.add_argument("-v", "--voxel_size", type=float, nargs="+", default=[0.38, 0.38, 0.38],
                        help="Voxel size of input in micrometer. A value in the JSON file wins. "
                        "Default: 0.38 0.38 0.38")
    parser.add_argument("--point_tables", type=str, nargs="+", default=None,
                        help="Point tables with 'x', 'y', 'z' in micrometer, e.g. synapse detections. "
                        "The points of each crop are saved as a napari points file (CSV), named after the table. "
                        "A value with a path separator or a file extension is a local TSV file. "
                        "For '--json_info', a plain name, e.g. synapse_v11_ihc_v11b, is the table "
                        "<cochlea>/tables/<name>/default.tsv of each entry, from the S3 bucket or '--mobie_dir'.")
    parser.add_argument("-f", "--force", action="store_true", help="Forcefully overwrite output.")

    # options for S3 bucket
    parser.add_argument("--s3", action="store_true", help="Flag for using S3 bucket.")
    parser.add_argument("--s3_credentials", type=str, default=None,
                        help="Input file containing S3 credentials. "
                        "Optional if AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY were exported.")
    parser.add_argument("--s3_bucket_name", type=str, default=None,
                        help="S3 bucket name. Optional if BUCKET_NAME was exported.")
    parser.add_argument("--s3_service_endpoint", type=str, default=None,
                        help="S3 service endpoint. Optional if SERVICE_ENDPOINT was exported.")

    args = parser.parse_args()

    if args.input is not None:
        mode = _INPUT
    elif not args.find_centers:
        mode = _EXTRACT
    elif args.output is None:
        mode = _CENTERS_ONLY
    else:
        mode = _CENTERS
    extraction_modes = {_INPUT, _EXTRACT, _CENTERS}
    check_mode_options(parser, args, mode, {
        **dict.fromkeys(["coords", "roi_halo", "dataset_name", "image_channel"], {_INPUT}),
        "mobie_dir": {_EXTRACT, _CENTERS, _CENTERS_ONLY},
        **dict.fromkeys(["find_centers", *_CENTER_OPTIONS], {_CENTERS, _CENTERS_ONLY}),
        **dict.fromkeys(["input_key", "output_key", "voxel_size", "point_tables", "force"], extraction_modes),
    })
    if mode == _INPUT and args.coords is None:
        parser.error("the following arguments are required: -c/--coords")
    if mode != _CENTERS_ONLY and args.output is None:
        parser.error("the following arguments are required: -o/--output")

    point_tables, point_sources = None, None
    if args.point_tables is not None:
        paths = [value for value in args.point_tables if not _is_table_source(value)]
        point_sources = [value for value in args.point_tables if _is_table_source(value)]
        if point_sources and mode == _INPUT:
            parser.error(f"The table names {point_sources} of --point_tables require --json_info. "
                         "Give a local TSV file for --input.")
        file_names = [os.path.splitext(os.path.basename(path))[0] for path in paths]
        names = file_names + point_sources
        if len(set(names)) != len(names):
            parser.error(f"The point tables name the CSV files, so their names must differ, got {names}.")
        point_tables = {name: pd.read_csv(path, sep="\t") for name, path in zip(file_names, paths)} or None

    s3_options = dict(
        s3=args.s3,
        s3_credentials=args.s3_credentials,
        s3_bucket_name=args.s3_bucket_name,
        s3_service_endpoint=args.s3_service_endpoint,
    )
    block_options = dict(
        input_key=args.input_key,
        output_key=args.output_key,
        voxel_size=args.voxel_size,
        point_tables=point_tables,
        point_sources=point_sources or None,
        force=args.force,
        **s3_options,
    )

    if mode == _INPUT:
        extract_block_json_wrapper(
            output_path=args.output, input_path=args.input, coords=args.coords, roi_halo=args.roi_halo,
            dataset_name=args.dataset_name, image_channel=args.image_channel, **block_options,
        )
        return

    if args.find_centers:
        center_options = {dest: getattr(args, dest) for dest in _CENTER_OPTIONS}
        # The command rewrites the file, so an option the user typed must win over the file.
        # An option left at its default must not, because most block extraction files record
        # n_blocks, cell_type and component_list.
        overrides = {dest: value for dest, value in center_options.items() if value != parser.get_default(dest)}
        equidistant_centers_json_wrapper(
            json_file=args.json_info, mobie_dir=args.mobie_dir, overrides=overrides, **center_options, **s3_options,
        )
    if args.output is not None:
        extract_block_json_wrapper(
            output_path=args.output, json_file=args.json_info, mobie_dir=args.mobie_dir, **block_options,
        )


def json_extract_blocks():
    parser = argparse.ArgumentParser(
        description="Create the JSON file with block parameters for flamingo_tools.extract_blocks. "
        "Next step: flamingo_tools.extract_blocks --json_info <file> --find_centers -o <output_dir>")

    parser.add_argument("-o", "--output", type=str, required=True,
                        help="Output path for JSON dictionary.")
    parser.add_argument("-d", "--dataset_name", type=str, required=True, help="Dataset name.")
    parser.add_argument("-i", "--image_channel", type=str, required=True, nargs="+",
                        help="Input image channel(s), e.g. PV, SGN_v2.")
    parser.add_argument("-s", "--segmentation_channel", type=str, required=True,
                        help="Segmentation channel for finding the crop centers with "
                        "flamingo_tools.extract_blocks --find_centers.")
    parser.add_argument("--cell_type", type=str, default="sgn", choices=["sgn", "ihc"],
                        help="Cell type of segmentation. Default: sgn")
    parser.add_argument("-c", "--component_list", type=int, nargs="+", default=[1],
                        help="List of connected components.")
    parser.add_argument('-n', "--n_blocks", type=int, default=6,
                        help="Number of blocks to extract. Default: 6")
    parser.add_argument("--include_gap", action="store_true",
                        help="Include the distance between different components for calculating the run length. "
                        "Use the same setting as for the tonotopic mapping of the cochlea.")
    parser.add_argument("--roi_halo", type=int, nargs=3, default=[256, 256, 64], metavar=("X", "Y", "Z"),
                        help="ROI halo around each crop center in voxels. "
                        "Cropped mask has twice the size. Default: 256 256 64")
    parser.add_argument("-f", "--force", action="store_true", help="Forcefully overwrite output.")

    args = parser.parse_args()
    args_dict = vars(args)

    export_dictionary_as_json(
        output_path=args_dict.pop("output"),
        force_overwrite=args_dict.pop("force"),
        param_dict=args_dict,
    )


def label_components():
    parser = argparse.ArgumentParser(
        description="Script to label segmentation using a segmentation table and graph connected components.")

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("-i", "--input", type=str, default=None,
                        help="Input path to segmentation table.")
    source.add_argument("--json_info", type=str, default=None,
                        help="JSON file with parameters for label_components. "
                        "The segmentation table of an entry is derived from its 'dataset_name' "
                        "and 'segmentation_channel'.")
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="Output path for segmentation table. Default: Overwrite input table.")
    parser.add_argument("--mobie_dir", type=str, default=MOBIE_FOLDER,
                        help="Directory containing MoBIE project. Only used for '--json_info'.")
    parser.add_argument("-f", "--force", action="store_true", help="Forcefully overwrite output.")
    parser.add_argument("-a", "--archive", type=str, default=None,
                        help="Save the parameters to a processing parameter file, see reproducibility/README.md. "
                        "A directory receives the file <dataset_name>_<SGN|IHC>.json. The entry of the same cochlea "
                        "and segmentation gets the new 'label_components' section and 'component_list'. Another "
                        "segmentation is added as a new entry. With --input, the table path must be "
                        "<cochlea>/tables/<segmentation>/default.tsv.")

    # options for post-processing
    parser.add_argument("--cell_type", type=str, default="sgn", choices=["sgn", "ihc"],
                        help="Cell type of segmentation. Default: sgn")
    parser.add_argument("--min_size", type=int, default=1000,
                        help="Minimal number of pixels for filtering small instances. Default: 1000")
    parser.add_argument("--min_component_length", type=int, default=50,
                        help="Minimal length for filtering out connected components. Default: 50")
    parser.add_argument(
        "--max_edge_distance", type=float, default=30,
        help="Maximal distance in micrometer between points to create edges for connected components. Default: 30",
    )
    parser.add_argument("-c", "--components", type=int, nargs="+", default=[1], help="List of connected components.")
    parser.add_argument("--napari", action="store_true",
                        help="Use napari image viewer for visualizing labeled components. A prompt after the view "
                        "asks for the components in the order of the cochlea. Ctrl+C at a prompt aborts the run "
                        "before anything is written.")
    parser.add_argument("--scale_factor", type=int, default=20,
                        help="Scale factor for down-scaling data for visualization in Napari. Default: 20")

    # options for path deviation filtering (IHC only)
    parser.add_argument(
        "--path_file", type=str, default=None,
        help="Output path for the central IHC path that the run used: the path of the refined row, of the "
             "deviation filter, or else the path through the components. Requires --cell_type ihc. Default: None",
    )
    parser.add_argument(
        "--max_path_deviation", type=float, default=None,
        help="Max deviation in µm from the central IHC path. "
             "Instances farther than this are removed (component_labels=0). Requires --cell_type ihc. Default: None",
    )
    parser.add_argument(
        "--refine_row", action="store_true",
        help="Refine the IHC row. The components of --components, in the order of the cochlea, guide the "
             "central path. Each instance with at least --min_size pixels within --max_path_deviation µm of the "
             "path (default 15) joins the row. The row splits into components 1, 2, ... in the order of the "
             "path at gaps larger than --max_edge_distance, and components with less than "
             "--min_component_length instances are dropped. Requires --cell_type ihc. With --napari, a prompt "
             "after the view asks for the row components.",
    )
    parser.add_argument(
        "--merge_components", action="store_true",
        help="Make the refined IHC row one component (label 1) and drop no row instance. Requires --refine_row "
             "or --napari. With --napari, a prompt after the view asks for it when the refinement drops row "
             "instances.",
    )

    # options for S3 bucket
    parser.add_argument("--s3", action="store_true", help="Flag for using S3 bucket.")
    parser.add_argument("--s3_credentials", type=str, default=None,
                        help="Input file containing S3 credentials. "
                        "Optional if AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY were exported.")
    parser.add_argument("--s3_bucket_name", type=str, default=None,
                        help="S3 bucket name. Optional if BUCKET_NAME was exported.")
    parser.add_argument("--s3_service_endpoint", type=str, default=None,
                        help="S3 service endpoint. Optional if SERVICE_ENDPOINT was exported.")

    args = parser.parse_args()

    shared = dict(
        cell_type=args.cell_type,
        component_list=args.components,
        max_edge_distance=args.max_edge_distance,
        min_component_length=args.min_component_length,
        min_size=args.min_size,
        force_overwrite=args.force,
        s3=args.s3,
        s3_credentials=args.s3_credentials,
        s3_bucket_name=args.s3_bucket_name,
        s3_service_endpoint=args.s3_service_endpoint,
        use_napari=args.napari,
        scale_factor=args.scale_factor,
        max_path_deviation=args.max_path_deviation,
        refine_row=args.refine_row,
        merge_components=args.merge_components,
        archive=args.archive,
    )

    if args.json_info is None:
        dataset_name, segmentation_channel = None, None
        if args.archive is not None:
            layout = split_table_path(args.input)
            if layout is None:
                parser.error("--archive with --input requires the table path <cochlea>/tables/<seg>/default.tsv.")
            dataset_name, segmentation_channel = layout
        label_components_single(
            table_path=args.input, out_path=args.output, path_file=args.path_file,
            dataset_name=dataset_name, segmentation_channel=segmentation_channel, **shared,
        )
    else:
        label_components_json_wrapper(
            json_file=args.json_info, out_path=args.output, mobie_dir=args.mobie_dir,
            path_file=args.path_file, **shared,
        )


def object_measures():
    parser = argparse.ArgumentParser(
        description="Script to compute object measures for different stainings.")

    parser.add_argument("-o", "--output", type=str, nargs="+", default=[],
                        help="Output path(s). Either directory or specific file(s).")
    parser.add_argument("-i", "--image_paths", type=str, nargs="+", default=None,
                        help="Input path to one or multiple image channels in ome.zarr format.")
    parser.add_argument("--seg_table", type=str, default=None,
                        help="Input path to segmentation table.")
    parser.add_argument("--seg_path", type=str, default=None,
                        help="Input path to segmentation channel in ome.zarr format.")
    parser.add_argument("-f", "--force", action="store_true", help="Forcefully overwrite output.")
    parser.add_argument("--mobie_dir", type=str, default=MOBIE_FOLDER,
                        help="Directory containing MoBIE project. Only used for '--json_info'.")

    # options for object measures
    parser.add_argument("--json_info", type=str, default=None,
                        help="JSON file with parameters for object_measures.")
    components = parser.add_mutually_exclusive_group()
    components.add_argument("-c", "--components", type=int, nargs="+", default=[1], help="List of components.")
    components.add_argument("--all_instances", action="store_true",
                            help="Measure every instance of the table, also outside the components, e.g. "
                            "component 0. Select the components later with the column 'component_labels'. "
                            "Not with '--json_info', whose entries give the components.")
    parser.add_argument("-v", "--voxel_size", type=float, nargs="+", default=[0.38, 0.38, 0.38],
                        help="Voxel size of input in micrometer. Default: 0.38 0.38 0.38")
    parser.add_argument("--bg_mask", action="store_true", help="Use background mask for calculating object measures.")
    parser.add_argument("--bg_cache_paths", type=str, nargs="+", default=[],
                        help="Cache path(s) for background mask in zarr format. Either directory or specific file(s).")

    # options for S3 bucket
    parser.add_argument("--s3", action="store_true", help="Flag for using S3 bucket.")
    parser.add_argument("--s3_credentials", type=str, default=None,
                        help="Input file containing S3 credentials. "
                        "Optional if AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY were exported.")
    parser.add_argument("--s3_bucket_name", type=str, default=None,
                        help="S3 bucket name. Optional if BUCKET_NAME was exported.")
    parser.add_argument("--s3_service_endpoint", type=str, default=None,
                        help="S3 service endpoint. Optional if SERVICE_ENDPOINT was exported.")

    args = parser.parse_args()
    if args.all_instances and args.json_info is not None:
        parser.error("--all_instances does not work with --json_info, whose entries give the components.")

    object_measures_json_wrapper(
        out_paths=args.output,
        image_paths=args.image_paths,
        table_path=args.seg_table,
        seg_path=args.seg_path,
        force_overwrite=args.force,
        mobie_dir=args.mobie_dir,
        json_file=args.json_info,
        component_list=[] if args.all_instances else args.components,
        voxel_size=args.voxel_size,
        use_bg_mask=args.bg_mask,
        bg_cache_paths=args.bg_cache_paths,
        s3=args.s3,
        s3_credentials=args.s3_credentials,
        s3_bucket_name=args.s3_bucket_name,
        s3_service_endpoint=args.s3_service_endpoint,
    )


def tonotopic_mapping():
    parser = argparse.ArgumentParser(
        description="Assign tonotopic frequencies to the instances of a segmentation table.")

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("-i", "--input", type=str, default=None,
                        help="Input path to segmentation table.")
    source.add_argument("--json_info", type=str, default=None,
                        help="JSON file with dataset information.")
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="Output path for segmentation table. Default: Overwrite input table.")
    parser.add_argument("-f", "--force", action="store_true", help="Forcefully overwrite output.")

    # options for tonotopic mapping
    parser.add_argument("--mobie_dir", type=str, default=MOBIE_FOLDER,
                        help="Directory containing MoBIE project. Only used for '--json_info'.")
    parser.add_argument("--central_spots_path", type=str, default=None,
                        help="Dataframe containing spots of the central path of the segmentation.")
    parser.add_argument("--animal", type=str, default="mouse",
                        help="Animal type to be used for frequency mapping. Either 'mouse' or 'gerbil'.")
    parser.add_argument("--otof", action="store_true", help="Use frequency mapping for OTOF cochleae.")
    parser.add_argument("--apex_position", type=str, default="apex_higher",
                        help="Position of the apex. 'apex_higher' sets the apex to the end of the central path "
                        "with the higher y-value. Another value sets it to the end with the lower y-value. "
                        "Default: apex_higher")

    # options for post-processing
    parser.add_argument("--cell_type", type=str, default="sgn",
                        help="Cell type of segmentation. Either 'sgn' or 'ihc'.")
    parser.add_argument(
        "-c", "--components", type=int, nargs="+", default=[1],
        help="List of connected components. The order has to match the order within the cochlear volume.",
    )
    parser.add_argument("--include_gap", action="store_true",
                        help="Include gaps between components for calculating the length of the central path.")
    parser.add_argument("--path_method", type=str, default=None, choices=sorted(CENTRAL_PATH_METHODS),
                        help=PATH_METHOD_HELP)

    # options for S3 bucket
    parser.add_argument("--s3", action="store_true", help="Flag for using S3 bucket.")
    parser.add_argument("--s3_credentials", type=str, default=None,
                        help="Input file containing S3 credentials."
                        "Optional if AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY were exported.")
    parser.add_argument("--s3_bucket_name", type=str, default=None,
                        help="S3 bucket name. Optional if BUCKET_NAME was exported.")
    parser.add_argument("--s3_service_endpoint", type=str, default=None,
                        help="S3 service endpoint. Optional if SERVICE_ENDPOINT was exported.")

    args = parser.parse_args()

    tonotopic_mapping_json_wrapper(
        table_path=args.input,
        out_path=args.output,
        json_file=args.json_info,
        mobie_dir=args.mobie_dir,
        central_spots_path=args.central_spots_path,
        force_overwrite=args.force,
        animal=args.animal,
        otof=args.otof,
        apex_position=args.apex_position,
        cell_type=args.cell_type,
        component_list=args.components,
        include_gap=args.include_gap,
        path_method=args.path_method,
        s3=args.s3,
        s3_credentials=args.s3_credentials,
        s3_bucket_name=args.s3_bucket_name,
        s3_service_endpoint=args.s3_service_endpoint,
    )


def central_path_tifs():
    parser = argparse.ArgumentParser(
        description="Export the central paths v1 ('edt') and v2 ('edt_refined') through Rosenthal's canal "
        "as TIF files for napari: <cochlea>_<seg>_seg.tif, <cochlea>_<seg>_intensity.tif, "
        "<cochlea>_<seg>_path-v1.tif and <cochlea>_<seg>_path-v2.tif, for example "
        "M-AMD-000126-L_SGN-v2_path-v1.tif. Each name part has dashes in place of underscores. "
        "<seg> comes from a table path <cochlea>/tables/<seg>/default.tsv or a file name "
        "<cochlea>_<SGN|IHC>_<version>.tsv. Without a version, the names leave out <seg>.")

    parser.add_argument("-i", "--input", type=str, required=True, help="Input path to SGN segmentation table.")
    parser.add_argument("-o", "--output_dir", type=str, required=True, help="Output directory for the TIF files.")
    parser.add_argument("-f", "--force", action="store_true", help="Forcefully overwrite output.")
    parser.add_argument("-c", "--components", type=int, nargs="+", default=[1], help="List of connected components.")
    parser.add_argument("--cochlea", type=str, default=None,
                        help="Cochlea part of the output file names. Default: The cochlea of a table path "
                        "<cochlea>/tables/<seg>/default.tsv or of a file name <cochlea>_<SGN|IHC>_<version>.tsv, "
                        "or else the file name of the table. Give it to split a file name <cochlea>_<seg>.tsv "
                        "with a prefixed <seg>, such as PV_SGN_v2.")
    parser.add_argument("--scale_factor", type=int, default=10,
                        help="Scale factor of the output grid in micrometer per voxel. The central paths always "
                        "use the 10 µm default of the path methods. Default: 10")
    parser.add_argument("--napari", action="store_true",
                        help="Use napari image viewer for visualizing the central paths.")

    # options for S3 bucket
    parser.add_argument("--s3", action="store_true", help="Flag for using S3 bucket.")
    parser.add_argument("--s3_credentials", type=str, default=None,
                        help="Input file containing S3 credentials. "
                        "Optional if AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY were exported.")
    parser.add_argument("--s3_bucket_name", type=str, default=None,
                        help="S3 bucket name. Optional if BUCKET_NAME was exported.")
    parser.add_argument("--s3_service_endpoint", type=str, default=None,
                        help="S3 service endpoint. Optional if SERVICE_ENDPOINT was exported.")

    args = parser.parse_args()
    if args.scale_factor < 1:
        parser.error("--scale_factor must be at least 1.")

    export_central_paths(
        table_path=args.input,
        output_dir=args.output_dir,
        component_list=args.components,
        cochlea=args.cochlea,
        scale_factor=args.scale_factor,
        use_napari=args.napari,
        force_overwrite=args.force,
        s3=args.s3,
        s3_credentials=args.s3_credentials,
        s3_bucket_name=args.s3_bucket_name,
        s3_service_endpoint=args.s3_service_endpoint,
    )


def sgn_density():
    parser = argparse.ArgumentParser(
        description="Compute SGN density at one or more positions along the Rosenthal's Canal."
    )

    parser.add_argument("-i", "--input", type=str, default=None,
                        help="Input path to SGN segmentation table (TSV). Must contain length_fraction column "
                        "(produced by flamingo_tools.tonotopic_mapping). "
                        "Optional when --json_input is supplied.")
    parser.add_argument("-j", "--json_input", type=str, default=None,
                        help="Input JSON file with metadata information(dataset_name, image_channel, "
                        "segmentation_channel, …). When --input is absent the table path "
                        "is derived from dataset_name and segmentation_channel via --mobie_dir.")
    parser.add_argument("-o", "--output", type=str, required=True,
                        help="Output path for JSON file with density results.")
    parser.add_argument("--json_output", type=str, default=None,
                        help="Optional output path for block-extraction JSON compatible with "
                        "flamingo_tools.extract_blocks --json_info. "
                        "Contains crop_centers derived from the density bounding boxes.")
    parser.add_argument("-f", "--force", action="store_true", help="Forcefully overwrite output.")
    parser.add_argument(
        "-p", "--positions", type=str, nargs="+", default=["apex", "mid", "base"],
        help="Cochlear positions to evaluate. Use preset names ('apex', 'mid', 'base') or "
        "floats in [0, 1]. Default: apex mid base",
    )
    parser.add_argument(
        "--slice_thickness", type=float, default=10.0,
        help="Total thickness of the horizontal slice in µm. Default: 10.0",
    )
    parser.add_argument(
        "--run_length_tolerance", type=float, default=0.1,
        help="Maximum allowed length_fraction difference to include an SGN instance. "
        "Reduces contamination from other cochlear turns. Default: 0.1",
    )
    parser.add_argument(
        "--no_cluster_filter", action="store_true",
        help="Do not restrict the slice to one turn of the Rosenthal's canal. By default the "
        "instances are clustered and only the cluster belonging to the requested position is "
        "kept, so that a slice cutting two turns does not measure the blank space between them.",
    )
    parser.add_argument(
        "--max_edge_distance", type=float, default=40.0,
        help="Maximum distance in µm between two SGN instances of one cluster. Default: 40.0",
    )
    parser.add_argument(
        "--min_cluster_size", type=int, default=10,
        help="Minimum number of SGN instances a cluster needs to be selectable. Smaller clusters "
        "are treated as fragments. Default: 10",
    )
    parser.add_argument(
        "-c", "--component_label", type=int, nargs="+", default=None,
        help="Component label(s) of the main Rosenthal's Canal component. When omitted, falls "
        "back to the 'component_list' entry of --json_input if present, otherwise to 1.",
    )
    parser.add_argument(
        "--axis", type=str, default="z", choices=["x", "y", "z"],
        help="Volume axis perpendicular to the slice plane. Default: z",
    )
    parser.add_argument(
        "--length_fraction_column", type=str, default="length_fraction",
        help="Column name for the run-length fraction in the table. Default: length_fraction",
    )
    parser.add_argument(
        "--mode", type=str, default="2d", choices=["2d", "3d"],
        help="Density mode: '2d' computes density per cross-sectional area (SGN/µm²); "
        "'3d' computes density per convex-hull volume (SGN/µm³). Default: 2d",
    )
    parser.add_argument(
        "--roi_halo", type=int, nargs=3, default=None, metavar=("X", "Y", "Z"),
        help="ROI halo in pixels [x y z] for the block-extraction JSON output, applied to all "
        "positions. Overrides the value from --json_input. "
        "If omitted, the halo is computed automatically from each position's bounding box.",
    )
    parser.add_argument(
        "--voxel_size", type=float, nargs="+", default=[0.38, 0.38, 0.38],
        help="Voxel size in µm used to convert bounding box extents to pixels when "
        "computing the automatic roi_halo. Provide 1 value (isotropic) or 3 values (x y z). "
        "Default: 0.38 0.38 0.38",
    )
    parser.add_argument(
        "--mobie_dir", type=str, default=None,
        help="Local MoBIE project directory used to locate the table when --json_input is given "
        "and --input is absent. Default: Current directory",
    )
    parser.add_argument(
        "--seg_path", type=str, default=None,
        help="Path to the SGN segmentation volume (local TIF, N5/Zarr, or S3 OME-ZARR). "
        "When omitted and --json_input is given, the path is derived automatically as "
        "<dataset_name>/images/ome-zarr/<segmentation_channel>.ome.zarr. "
        "Only used when --min_overlap_fraction, --min_overlap_volume, or --crop_output is set.",
    )
    parser.add_argument(
        "--seg_key", type=str, default="s0",
        help="Internal key for N5/Zarr/OME-ZARR segmentation (default: s0).",
    )
    parser.add_argument(
        "--min_overlap_fraction", type=float, default=None,
        help="Minimum fraction of an SGN's voxels (n_pixels) that must lie within the "
        "slice sub-volume to count the instance. Range (0, 1]. "
        "Default: None (no segmentation-based filtering). "
        "Whether --seg_path is a pre-extracted crop or a full volume is detected automatically.",
    )
    parser.add_argument(
        "--min_overlap_volume", type=float, default=None,
        help="Minimum volume[µm³] of an SGN's voxels (n_pixels) that must lie within the "
        "slice sub-volume to count the instance. "
        "Default: None (no segmentation-based filtering). "
        "Whether --seg_path is a pre-extracted crop or a full volume is detected automatically.",
    )
    parser.add_argument(
        "--crop_output", type=str, default=None,
        help="Output directory for extracting image crops (segmentation and optional --img_path "
        "volumes) at each computed density position, using the standard crop naming scheme. "
        "Default: None (no crops extracted).",
    )
    parser.add_argument(
        "--img_path", type=str, nargs="+", default=None,
        help="Additional image volume path(s) (local or S3 OME-Zarr) to crop at each density "
        "position, alongside the segmentation. Only used when --crop_output is given.",
    )

    # options for S3 bucket
    parser.add_argument("--s3", action="store_true", help="Flag for using S3 bucket.")
    parser.add_argument("--s3_credentials", type=str, default=None,
                        help="Input file containing S3 credentials. "
                        "Optional if AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY were exported.")
    parser.add_argument("--s3_bucket_name", type=str, default=None,
                        help="S3 bucket name. Optional if BUCKET_NAME was exported.")
    parser.add_argument("--s3_service_endpoint", type=str, default=None,
                        help="S3 service endpoint. Optional if SERVICE_ENDPOINT was exported.")

    args = parser.parse_args()

    if args.input is None and args.json_input is None:
        parser.error("Provide --input or --json_input.")

    calc_sgn_density(
        output=args.output,
        seg_table_path=args.input,
        json_input=args.json_input,
        json_output=args.json_output,
        force_overwrite=args.force,
        positions=args.positions,
        slice_thickness=args.slice_thickness,
        run_length_tolerance=args.run_length_tolerance,
        cluster_filter=not args.no_cluster_filter,
        max_edge_distance=args.max_edge_distance,
        min_cluster_size=args.min_cluster_size,
        component_list=args.component_label,
        axis=args.axis,
        length_fraction_column=args.length_fraction_column,
        density_mode=args.mode,
        roi_halo=args.roi_halo,
        voxel_size=args.voxel_size,
        mobie_dir=args.mobie_dir,
        seg_path=args.seg_path,
        seg_key=args.seg_key,
        min_overlap_fraction=args.min_overlap_fraction,
        min_overlap_volume=args.min_overlap_volume,
        crop_output=args.crop_output,
        img_paths=args.img_path,
        s3=args.s3,
        s3_credentials=args.s3_credentials,
        s3_bucket_name=args.s3_bucket_name,
        s3_service_endpoint=args.s3_service_endpoint,
    )
