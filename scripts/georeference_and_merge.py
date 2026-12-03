import argparse
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from georeference import georeference_tile, load_crs_and_extents
from osgeo import gdal
from qgis.core import QgsApplication
from tqdm import tqdm

QgsApplication.setPrefixPath(os.environ.get("QGIS_PREFIX_PATH", sys.prefix), True)
qgs = QgsApplication([], False)
qgs.initQgis()

import processing
from processing.core.Processing import Processing

Processing.initialize()

gdal.PushErrorHandler("CPLQuietErrorHandler")


def merge_tiles(input_paths, output_path):
    processing.run(
        "gdal:merge",
        {
            "PCT": False,
            "SEPARATE": False,
            "NODATA_INPUT": None,
            "NODATA_OUTPUT": None,
            "OPTIONS": "",
            "EXTRA": "",
            "DATA_TYPE": 0,
            "INPUT": input_paths,
            "OUTPUT": output_path,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Georeference predictions")
    parser.add_argument("--output_dir", default="../output", help="Path to segmentation testing output directory.")
    parser.add_argument(
        "--dataset_dir",
        default="../dataset/FRAx4",
        help="Path to dataset directory, containing settings.json and tile_extents.csv.",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=["Forest"],
        help="Names of the output images that will be georeferenced and merged.",
    )
    parser.add_argument(
        "--ext",
        nargs="+",
        default=["png"],
        help="Original file extensions of the images that will be georeferenced. One for each target.",
    )
    args = parser.parse_args()

    if len(args.targets) != len(args.ext):
        raise RuntimeError("Length of '--ext' and '--targets' should match.")
    
    args.output_dir = os.path.abspath(args.output_dir)
    args.dataset_dir = os.path.abspath(args.dataset_dir)

    if not os.path.exists(args.output_dir):
        raise FileNotFoundError(f"{args.output_dir} is not a directory")

    crs, extents = load_crs_and_extents(args.dataset_dir)

    for target in args.targets:
        last_sheet_name = None
        sheet_tiles = []
        full_sheets = []
        density_dir = os.path.join(args.output_dir, f"{target}_density")
        os.makedirs(density_dir, exist_ok=True)

        for row in tqdm(extents):
            tile_name = row[0]
            extent = list(map(float, row[1:]))
            sheet_name = tile_name.split("_")[0]

            # Merge sheet tiles
            if sheet_name != last_sheet_name:
                if sheet_tiles:
                    merged_sheet_path = os.path.join(density_dir, f"{last_sheet_name}_{target}.tif")
                    tqdm.write(f"Merging tiles for sheet {last_sheet_name}")
                    merge_tiles(sheet_tiles, merged_sheet_path)
                    full_sheets.append(merged_sheet_path)
                last_sheet_name = sheet_name
                sheet_tiles = []

            # Georeference tile
            in_path = os.path.join(args.output_dir, "figures", tile_name, f"{target}.png")
            out_path = os.path.join(args.output_dir, "figures", tile_name, f"{target}.tif")
            if not os.path.exists(in_path):
                tqdm.write(f"File {in_path} does not exist. Skipping...")
                continue
            if os.path.exists(out_path):
                tqdm.write(f"File {out_path} already exists. Skipping...")
                continue
            georeference_tile(in_path, out_path, extent, crs)
            sheet_tiles.append(out_path)

        # Last sheet
        if sheet_tiles:
            merged_sheet_path = os.path.join(density_dir, f"{last_sheet_name}_{target}.tif")
            tqdm.write(f"Merging tiles for sheet {sheet_name}")
            merge_tiles(sheet_tiles, merged_sheet_path)
            full_sheets.append(merged_sheet_path)

        # Merge all sheets
        tqdm.write("Merging all sheets...")
        full_out_path = os.path.join(density_dir, f"France_{target}.tif")
        merge_tiles(full_sheets, full_out_path)
        tqdm.write(f"Done with {target}")
