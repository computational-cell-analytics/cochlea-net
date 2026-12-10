import argparse

from flamingo_tools.segmentation.gridsearch import DEFAULT_GRID_SEARCH_VALUES, get_or_compute_best_params


def main():
    parser = argparse.ArgumentParser(
        description="Find watershed parameters that maximise symmetric best-Dice on a validation set for IHCs. "
                    "The parameters 'center_distance_threshold', 'boundary_distance_threshold', "
                    "and 'distance_smoothing' are optimized during the process. "
                    "Images whose annotation has no object are skipped. "
                    "The best parameters are saved next to the model as '<model>_best_params.json'. "
                    "If this file exists, the script loads it and does not search again."
    )
    parser.add_argument("-i", "--input", required=True,
                        help="The folder with the validation tifs and their '<name>_annotations.tif' labels.")
    parser.add_argument("-m", "--model", required=True)
    parser.add_argument("-o", "--output_folder", type=str, default=None,
                        help="The folder for the scores per image, which let an interrupted search resume.")
    parser.add_argument("-b", "--block_shape", default=None, type=int, nargs=3)
    parser.add_argument("--halo", default=None, type=int, nargs=3)
    parser.add_argument("--center_distance_threshold", nargs="+", default=None, type=float,
                        help="The threshold applied to the distance center predictions to derive seeds.")
    parser.add_argument("--boundary_distance_threshold", nargs="+", default=None, type=float,
                        help="The threshold applied to the boundary predictions to derive seeds.")
    parser.add_argument("--distance_smoothing", nargs="+", default=None, type=float,
                        help="The sigma value for smoothing the distance predictions with a gaussian kernel.")
    parser.add_argument("--fg_threshold", default=0.5, type=float,
                        help="The threshold applied to the foreground prediction for deriving the watershed mask.")

    args = parser.parse_args()

    grid_search_values = dict(DEFAULT_GRID_SEARCH_VALUES)
    for name in ("center_distance_threshold", "boundary_distance_threshold", "distance_smoothing"):
        if getattr(args, name) is not None:
            grid_search_values[name] = getattr(args, name)

    get_or_compute_best_params(
        args.model,
        args.input,
        grid_search_values=grid_search_values,
        result_dir=args.output_folder,
        block_shape=None if args.block_shape is None else tuple(args.block_shape),
        halo=None if args.halo is None else tuple(args.halo),
        fg_threshold=args.fg_threshold,
    )


if __name__ == "__main__":
    main()
