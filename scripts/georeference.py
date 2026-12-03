import argparse
import csv
import json
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from osgeo import gdal, osr
from qgis.core import QgsApplication
from tqdm import tqdm

QgsApplication.setPrefixPath(os.environ.get("QGIS_PREFIX_PATH", sys.prefix), True)
qgs = QgsApplication([], False)
qgs.initQgis()

gdal.PushErrorHandler("CPLQuietErrorHandler")
gdal.DontUseExceptions()


def georeference_tile(in_path, out_path, extent, crs):
    src = gdal.Open(in_path, gdal.GA_ReadOnly)
    if src is None:
        raise RuntimeError(f"Unable to open image {in_path}")

    west, south, east, north = extent
    transform = (west, (east - west) / src.RasterXSize, 0, north, 0, -(north - south) / src.RasterYSize)
    spatial_ref = osr.SpatialReference()
    if spatial_ref.SetFromUserInput(crs) != 0:
        raise ValueError(f"Unable to parse CRS {crs}")

    driver = gdal.GetDriverByName("GTiff")
    dst = driver.CreateCopy(
        out_path,
        src,
        options=["COMPRESS=LZW", "TILED=YES", "BLOCKXSIZE=256", "BLOCKYSIZE=256"],
    )
    if dst is None:
        raise RuntimeError(f"Unable to create georeferenced image {out_path}")
    try:
        if dst.SetGeoTransform(transform) != 0:
            raise RuntimeError(f"Unable to set geotransform for {out_path}")
        if dst.SetProjection(spatial_ref.ExportToWkt()) != 0:
            raise RuntimeError(f"Unable to set CRS for {out_path}")
        dst.FlushCache()
    finally:
        dst = None
        src = None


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
        help="Class names of the output density images that will be georeferenced.",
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

    for target, ext in zip(args.targets, args.ext):
        for row in tqdm(extents):
            tile_name = row[0]
            extent = list(map(float, row[1:]))
            sheet_name = tile_name.split("_")[0]

            # Georeference tile
            in_path = os.path.join(args.output_dir, "figures", tile_name, f"{target}.{ext}")
            out_path = os.path.join(args.output_dir, "figures", tile_name, f"{target}.tif")
            if not os.path.exists(in_path):
                tqdm.write(f"File {in_path} does not exist. Skipping...")
                continue
            if os.path.exists(out_path):
                tqdm.write(f"File {out_path} already exists. Skipping...")
                continue
            georeference_tile(in_path, out_path, extent, crs)
