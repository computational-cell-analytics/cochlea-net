import argparse

from flamingo_tools.segmentation.gridsearch import (
    DEFAULT_FG_THRESHOLD, DEFAULT_GRID_SEARCH_VALUES, DEFAULT_MIN_SIZE, DEFAULT_REFERENCE, get_or_compute_best_params,
    read_sources,
)


def main():
    parser = argparse.ArgumentParser(
        description="Find watershed parameters that maximise symmetric best-Dice on a validation set for IHCs. "
                    "The parameters 'center_distance_threshold', 'boundary_distance_threshold', "
                    "and 'distance_smoothing' are optimized during the process. "
                    "Images whose annotation has no object are skipped. "
                    "The best parameters are saved to '--params_file', with the grid, min_size and fg_threshold. "
                    "If this file exists for the same search, the script loads it and does not search again. "
                    "With '--sources', the best combination must also beat a reference combination on new sources."
    )
    parser.add_argument("-i", "--input", required=True,
                        help="The folder with the validation tifs and their '<name>_annotations.tif' labels.")
    parser.add_argument("-m", "--model", required=True)
    parser.add_argument("-o", "--output_folder", type=str, default=None,
                        help="The folder for the scores per image. An interrupted search resumes, and a search with "
                             "more parameter values computes only the new combinations. Use one folder per model; a "
                             "folder with results of another min_size or fg_threshold raises an error.")
    parser.add_argument("--params_file", type=str, default=None,
                        help="The JSON file of the best parameters. Default: '<model>_best_params.json' next to "
                             "the model, e.g. 'best_best_params.json' for 'best.pt'. The slurm-workflows deployment "
                             "reads this default file. Give another path to search a model on another validation "
                             "set, e.g. IHC_v11 on the IHC_v12 val crops. An existing file of the same search "
                             "stops the search; a file of another search (grid, min_size, fg_threshold) raises an "
                             "error.")
    parser.add_argument("-b", "--block_shape", default=None, type=int, nargs=3)
    parser.add_argument("--halo", default=None, type=int, nargs=3)
    parser.add_argument("--center_distance_threshold", nargs="+", default=None, type=float,
                        help="The threshold applied to the distance center predictions to derive seeds.")
    parser.add_argument("--boundary_distance_threshold", nargs="+", default=None, type=float,
                        help="The threshold applied to the boundary predictions to derive seeds.")
    parser.add_argument("--distance_smoothing", nargs="+", default=None, type=float,
                        help="The sigma value for smoothing the distance predictions with a gaussian kernel.")
    parser.add_argument("--fg_threshold", default=DEFAULT_FG_THRESHOLD, type=float,
                        help="The threshold applied to the foreground prediction for deriving the watershed mask.")
    parser.add_argument("--min_size", default=DEFAULT_MIN_SIZE, type=int,
                        help=f"The minimal object size of the watershed. Default: {DEFAULT_MIN_SIZE}, the min_size of "
                             "the production IHC segment jobs. Searches before 2026-12-13 used 0.")
    parser.add_argument("--sources", default=None,
                        help="A TSV file with the columns 'crop' (the image name without '.tif'), 'source' and "
                             "'animal'. It turns on the selection against '--reference': the params file gets the "
                             "best combination only if it beats the reference on new sources (leave one source out, "
                             "95%% interval of the gain above 0). Else it gets the reference.")
    parser.add_argument("--reference", default=None, type=float, nargs=3,
                        metavar=("CENTER", "BOUNDARY", "SMOOTHING"),
                        help="The reference combination of the selection. It must be in the grid. Default: "
                             f"{'/'.join(f'{value:g}' for value in DEFAULT_REFERENCE.values())}, the IHC default "
                             "of the slurm-workflows deployment. Needs '--sources'.")

    args = parser.parse_args()
    if args.reference is not None and args.sources is None:
        parser.error("--reference needs --sources.")

    grid_search_values = dict(DEFAULT_GRID_SEARCH_VALUES)
    for name in ("center_distance_threshold", "boundary_distance_threshold", "distance_smoothing"):
        if getattr(args, name) is not None:
            grid_search_values[name] = getattr(args, name)

    get_or_compute_best_params(
        args.model,
        args.input,
        grid_search_values=grid_search_values,
        params_path=args.params_file,
        result_dir=args.output_folder,
        block_shape=None if args.block_shape is None else tuple(args.block_shape),
        halo=None if args.halo is None else tuple(args.halo),
        fg_threshold=args.fg_threshold,
        min_size=args.min_size,
        sources=None if args.sources is None else read_sources(args.sources),
        reference=None if args.reference is None else dict(zip(DEFAULT_REFERENCE, args.reference)),
    )


if __name__ == "__main__":
    main()
