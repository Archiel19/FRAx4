import json
import os
import re
import shutil
import tarfile
import urllib.request
from glob import glob
from typing import List

import processing
import py7zr
from processing.core.Processing import Processing
from qgis.core import QgsApplication
from tqdm import tqdm

# Initialize QGIS Application
os.environ["QT_QPA_PLATFORM"] = "offscreen"
qgs = QgsApplication([], False)
qgs.initQgis()
Processing.initialize()

"""
This script depends on a configuration file to specify the URLs where the annotations should
be downloaded from, as well as the name of the output directory and other things.
"""
CONFIG_PATH = os.path.abspath("download_config.json")


def download_cassini(config: dict):
    """Downloads and extracts the original manual Cassini annotations by GeoHistoricalData.

    Only performs the operation is at least one of the annotation layers is not
    found in the output directory specified in the config file.

    Args:
        config (dict): config file content.
    """
    cass_config = config["Cassini"]
    save_dir = os.path.abspath(cass_config["save_dir"])
    os.makedirs(save_dir, exist_ok=True)

    for layer in tqdm(cass_config["layers"]):
        if not os.path.exists(os.path.join(save_dir, f"{layer}.{cass_config['layer_ext']}")):
            zip_name = os.path.join(save_dir, os.path.basename(cass_config["url"]))
            if not os.path.exists(zip_name):
                urllib.request.urlretrieve(cass_config["url"], filename=zip_name)

            with tarfile.open(zip_name) as archive:
                archive.extractall(save_dir)
            break


def download_dept_source_paths(em_config: dict, dept_source: str, dept_code: str) -> List[str]:
    """Downloads and extracts all the relevant LULC layers for the specified department
    from the online IGN État-Major annotations source.

    Args:
        em_config (dict): État-Major config file content.
        dept_source (str): online source of the department data.
        dept_code (str): department code, used to define the local filenames.

    Returns:
        List[str]: paths of all the local files corresponding to the department.
    """
    # Download if necessary
    save_dir = os.path.abspath(em_config["save_dir"])
    zip_name = os.path.join(save_dir, os.path.basename(dept_source))
    if not os.path.exists(zip_name):
        source_url = f"{em_config['url']}/{dept_source}"
        tqdm.write(f"Downloading {source_url}")
        urllib.request.urlretrieve(source_url, filename=zip_name)

    # Extract
    def relevant(name):
        return (
            em_config["annot_key"] in name
            and "md5" not in name
            and any(prefix in name for prefix in em_config["layers"].values())
        )

    # Iterates over the compressed file and extracts only the relevant layers
    dept_source_paths = []
    with py7zr.SevenZipFile(zip_name, "r") as archive:
        archive.reset()
        filenames = archive.readall().items()
        for filename, bin_data in filenames:
            if relevant(filename):
                save_path = os.path.join(save_dir, f"{dept_code}_{os.path.basename(filename)}")
                with open(save_path, "wb") as target:
                    shutil.copyfileobj(bin_data, target)
                if filename.endswith(".shp"):
                    dept_source_paths.append(save_path)

    os.remove(zip_name)
    return dept_source_paths


def download_em(config: dict):
    """Downloads, extracts and merges the original IGN État-Major annotations.

    The annotations are provided as separate per-department 7z files. They are
    only downloaded if at least one of the layers is not found in the output
    directory specified in the config file.

    Then, the per-department layers are merged into a single nation-wide layer for
    each class.

    Args:
        config (dict): config file content.
    """
    em_config = config["Etat-Major"]
    save_dir = os.path.abspath(em_config["save_dir"])
    os.makedirs(save_dir, exist_ok=True)

    missing_layers = set()
    for layer in em_config["layers"]:
        if not os.path.exists(os.path.join(save_dir, f"{layer}.{em_config['layer_ext']}")):
            missing_layers.add(layer)
    if not missing_layers:
        return

    # Two possible missing layer scenarios:
    # - Layer hasn't been merged, but the per-department data is available locally
    # - The layer per-department data is not available locally (and hence the
    #   layer hasn't been merged either)

    # Accumulate filepaths for merging
    layer_paths = {layer: [] for layer in em_config["layers"]}
    for dept_source in tqdm(em_config["department_sources"]):
        # Check if per-department data is locally available
        dept_code = re.search(r"D\d{3}", dept_source).group(0)
        dept_source_paths = [
            os.path.join(save_dir, filename)
            for filename in os.listdir(save_dir)
            if str(dept_code) in filename and "shp" in filename
        ]
        if not dept_source_paths:
            # Downloads ALL the layers for the missing department
            dept_source_paths = download_dept_source_paths(em_config, dept_source, dept_code)

        # Append per-department layers to list of all layers
        for class_name, prefix in em_config["layers"].items():
            layer_paths[class_name].extend([path for path in dept_source_paths if prefix in path])

    # Merge department layers per LULC class to get layers covering the whole country
    for layer, paths in tqdm(layer_paths.items()):
        tqdm.write(f"Merging {layer}...")
        if layer in missing_layers:
            parameters = {
                "LAYERS": paths,
                "CRS": config["crs"],
                "OUTPUT": os.path.join(save_dir, layer),
            }
            processing.run("qgis:mergevectorlayers", parameters)
        for path in paths:
            for file in glob(f"{os.path.splitext(path)[0]}.*"):
                os.remove(file)


if __name__ == "__main__":
    # Set up urllib to avoid access restrictions
    opener = urllib.request.build_opener()
    opener.addheaders = [("User-Agent", "Mozilla/5.0")]
    urllib.request.install_opener(opener)

    # Read data sources configuration
    with open(CONFIG_PATH) as f:
        config = json.load(f)
    download_cassini(config)
    download_em(config)
