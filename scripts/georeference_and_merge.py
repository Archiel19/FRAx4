import argparse
import csv
import json
import os

import numpy as np
import processing
import rasterio
from osgeo import gdal
from PIL import Image
from processing.core.Processing import Processing
from qgis.core import QgsApplication
from tqdm import tqdm

# Initialize QGIS Application
os.environ["QT_QPA_PLATFORM"] = "offscreen"
qgs = QgsApplication([], False)
qgs.initQgis()
Processing.initialize()

gdal.PushErrorHandler("CPLQuietErrorHandler")


def georeference_tile(in_path, out_path, extent, crs):
    img = np.array(Image.open(in_path))
    height, width, channels = img.shape
    transform = rasterio.transform.from_bounds(*extent, width=width, height=height)
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        dtype=img.dtype,
        count=channels,
        transform=transform,
        crs={"init": crs},
        compress="LZW",
        tiled=True,
        blockxsize=256,
        blockysize=256,
    ) as dst:
        dst.write(np.transpose(img, (2, 0, 1)))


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


def load_crs_and_extents(dataset_dir):
    coord_path = os.path.join(dataset_dir, "tile_extents.csv")
    config_path = os.path.join(dataset_dir, "settings.json")

    if not os.path.isfile(coord_path):
        raise FileNotFoundError(f"Missing tile_extents.csv at {coord_path}")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Missing settings.json at {config_path}")

    with open(config_path, "r") as f:
        config = json.load(f)
        crs = config["qgis"]["crs"]

    with open(coord_path, "r") as f:
        reader = csv.reader(f)
        next(reader, None)  # skip header
        extents = list(reader)

    return crs, extents


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Georeference predictions")
    parser.add_argument(
        "--output_dir", default="../output", help="Path to segmentation testing output directory."
    )
    parser.add_argument(
        "--dataset_dir",
        default="../dataset/FRAx4",
        help="Path to dataset directory, containing settings.json and tile_extents.csv.",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=["Forest"],
        help="Class names of the output density images that will be georeferenced and merged.",
    )
    args = parser.parse_args()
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
