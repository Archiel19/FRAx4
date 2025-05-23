import argparse
import json
import os

from src.DatasetBuilder import DatasetBuilder


def main(args):
    if not os.path.isfile(args.config_path):
        raise Exception(f"Cannot read dataset configuration from {args.config_path}")

    if args.num_workers < 0:
        raise Exception("Number of workers should be greater than or equal to 0")

    root_dir = os.path.abspath(args.output)
    os.makedirs(root_dir, exist_ok=True)
    with open(args.config_path) as f:
        config = json.load(f)

    # Flatten LULC subclass dictionary
    config["seg_classes"]["all_subclasses"] = []
    for subclass_list in config["seg_classes"]["subclasses"].values():
        config["seg_classes"]["all_subclasses"].extend(subclass_list)

    if args.sheet_name is not None:
        print("Printing a single sheet: num_workers will be ignored")

    builder = DatasetBuilder(config)
    builder.build_dataset(
        root_dir=root_dir,
        historical_styles=args.hist_styles,
        historical_maps=args.hist_maps,
        historical_labels=args.hist_labels,
        historical_labels_color=args.hist_labels_color,
        modern_maps=args.mod_maps,
        modern_labels=args.mod_labels,
        overwrite=args.overwrite,
        sheet_name=args.sheet_name,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Download FRAx4 dataset")
    parser.add_argument(
        "--config_path", default="./dataset/dataset_config.json",
        help="Path to configuration file (default: ./dataset/dataset_config.json)",
    )
    parser.add_argument(
        "--output", default="FRAx4",
        help="Output directory path (default: FRAx4)"
    )
    parser.add_argument(
        "--hist_styles", nargs="+",
        default=["Cassini", "Etat-Major", "SCAN50"],
        choices=["Cassini", "Etat-Major", "SCAN50"],
        help="Styles of historical maps to print, including modern maps in historical style if '--mod-maps' is enabled",
    )
    historical_parser = parser.add_argument_group("Historical map printing options")
    historical_parser.add_argument(
        "--hist_maps", action="store_true",
        help="Print historical maps"
    )
    historical_parser.add_argument(
        "--hist_labels", action="store_true",
        help="Print encoded historical labels",
    )
    historical_parser.add_argument(
        "--hist_labels_color", action="store_true",
        help="Print visible historical labels in RGB",
    )
    modern_parser = parser.add_argument_group("Modern map printing options")
    modern_parser.add_argument(
        "--mod_maps", action="store_true",
        help="Print modern maps adapted to each historical style",
    )
    modern_parser.add_argument(
        "--mod_labels", action="store_true",
        help="Print encoded modern labels"
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Overwrite existing dataset if not generating for the first time",
    )
    parser.add_argument(
        "--sheet_name", type=str, default=None,
        help="If only printing a single sheet, name of the sheet to print (default: None)",
    )
    parser.add_argument(
        "--num_workers", type=int, default=0,
        help="Number of workers to use for printing (default: 0 = main process only)",
    )
    args = parser.parse_args()
    main(args)
