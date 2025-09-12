import csv
import json
import math
import os
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List

import geojson
from PIL import Image
from src.MapPrinter import MapPrinter
from src.utils import Extent, get_extent, pix_to_coord, subdivide_extent
from torchvision.transforms import InterpolationMode, Resize
from tqdm import tqdm


def print_tile_slice(
    builder: "DatasetBuilder",
    style: str,
    tile_names: List[str],
    **print_tile_kwargs,
):
    """Prints a slice of map tiles for a historical map collection name (style).
    
    DatasetBuilder method defined as a root-level function for use with Python
    multiprocessing. The types of content to print are packaged in print_tile_kwargs.

    Args:
        builder (DatasetBuilder): DatasetBuilder instantiated with the desired dataset settings.
        style (str): historical map collection name.
        tile_names (List[str]): series of map tile names to print.
    """
    mapPrinter = MapPrinter(builder.config)
    for tile_name in tqdm(tile_names, desc=f"{style.title()} tiles"):
        tqdm.write(tile_name)
        builder._print_tile(mapPrinter, style, tile_name, **print_tile_kwargs)


class DatasetBuilder:
    """Creates the Segmenting France Across Four Centuries (FRAx4) dataset.
    
    In general, prints the dataset tiles from the map layers of a QGIS project.
    -   The tile coordinates are computed by subdividing the sheet coordinates of
        a map sheet mosaic with a minimum tile size constraint (in pixels).
    -   The map layers are grouped by map collection ("style"). For FRAx4, the 
        collections are: Cassini, Etat-Major, SCAN50, Plan IGN (modern maps).
    
    Can print five types of content for each historical map style:
    -   Historical maps
    -   Historical labels (test sheets only)
    -   Historical labels in color (test sheets only)
    -   Modern labels
    -   Modern maps (= modern labels colorized in historical map style)
    
    The project, map sheet mosaic, minimum tile size, target map layers,
    test sheet names and other settings are read from the config.
    """
    def __init__(self, config: dict):
        self.config = config
        self.all_historical_styles = config["historical_styles"]
        self.modern_style = config["modern_style"]
        self.raster_ext = config["save_ext"]["raster"]
        self.labels_ext = config["save_ext"]["labels"]
        self.tile_extents = self.determine_tile_extents(
            coordinate_file=self.config["coordinate_file"],
            id_key=self.config["sheet_id_key"],
            min_tile_side_px=config["datasets"]["min_side_px"],
            outer=config["overlap_sheets"]
        )
        
    def determine_tile_extents(
        self,
        coordinate_file: str,
        id_key: str,
        min_tile_side_px: int,
        outer: bool
    ) -> Dict[str, Extent]:
        """Converts map sheet vertex coordinates to vertical and horizontal tile extents.
        
        Map sheet polygons are slightly irregular quadrilaterals. For each 
        map sheet, this function extracts the xmin, ymin, xmax, ymax coordinates 
        of a rectangle inscribed in the sheet, or of a rectangle that inscribes 
        the sheet if "outer" is True.
        
        Then, it subdivides the sheets into tiles respecting a minimum size constraint
        in pixels.

        Args:
            coordinate_file (str): geojson containing the vertex coordinates of each map sheet.
            id_key (str): name of the field containing the sheet identifier.
            min_tile_side_px (int): minimum side of the tiles, in pixels.
            outer (bool): if True, the rectangle will inscribe the sheet. If 
                False, the rectangle will be inscribed in the sheet.

        Returns:
            Dict[str, Extent]: mapping between sheet identifiers and sheet extents
        """
        with open(coordinate_file, "r") as f:
            sheets = geojson.load(f)
            sheets = sorted(
                sheets["features"],
                key=lambda feat: feat["properties"][id_key],
            )

        min_tile_side_m = pix_to_coord(
            length_px=min_tile_side_px,
            scale=self.config["datasets"]["printing_scale"],
            ppi=self.config["qgis"]["ppi"],
        )

        tile_extents = {}
        for sheet in sheets:
            coords = list(geojson.utils.coords(sheet["geometry"]))
            sheet_name = re.sub("\W", "", sheet["properties"][id_key])
            extent = get_extent(coords, outer)
            sub_extents, sub_x, sub_y = subdivide_extent(extent, min_tile_side_m)
            strlen_x = len(str(sub_x))
            strlen_y = len(str(sub_y))

            def get_filename(i: int, j: int) -> str:
                return f"{sheet_name}_{str(i).zfill(strlen_y)}_{str(j).zfill(strlen_x)}"

            subext_iter = iter(sub_extents)
            for i in range(sub_y):
                for j in range(sub_x):
                    tile_extents[get_filename(i, j)] = next(subext_iter)
        return tile_extents


    def build_dataset(
        self,
        root_dir: str,
        historical_styles: List[str],
        historical_maps: bool,
        historical_labels: bool,
        historical_labels_color: bool,
        modern_maps: bool,
        modern_labels: bool,
        overwrite: bool,
        sheet_name: str = None,
        num_workers: int = 0,
    ):
        """Starts dataset creation process.

        Args:
            root_dir (str): directory where the dataset will be created.
            historical_styles (List[str]): historical styles to print.
            historical_maps (bool): whether or not to print historical map tiles.
            historical_labels (bool): "" encoded historical map labels (test sheets only).
            historical_labels_color (bool): "" historical map labels in color (test sheets only).
            modern_maps (bool): "" modern map labels colorized with historical map colors.
            modern_labels (bool): "" encoded modern map labels.
            overwrite (bool): whether or not to overwrite already existing tiles.
            sheet_name (str, optional): if only printing one sheet, name of the sheet to print.
                Useful for debugging. Defaults to None.
            num_workers (int, optional): number of simultaneous printing processes.
                Each process prints a subset of map sheets. Defaults to 0 (main process only).
        """
        with open(os.path.join(root_dir, "settings.json"), "w", encoding="utf-8") as f:
            json.dump(self.config, f, ensure_ascii=False, indent=4)
        with open(os.path.join(root_dir, "tile_extents.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["tile", "west", "south", "east", "north"])
            for tile_name, extent in self.tile_extents.items():
                writer.writerow([tile_name, extent.xmin, extent.ymin, extent.xmax, extent.ymax])

        common_kwargs = dict(
            historical_maps=historical_maps,
            historical_labels=historical_labels,
            historical_labels_color=historical_labels_color,
            modern_maps=modern_maps,
            modern_labels=modern_labels,
        )
        dir_builder = DirectoryBuilder(
            config=self.config,
            root_dir=root_dir,
            historical_styles=historical_styles,
            **common_kwargs,
        )

        print_tile_kwargs = dict(
            out_dirs=dir_builder.create_out_dirs(),
            overwrite=overwrite,
            **common_kwargs
        )

        # Dispatch
        if num_workers == 0 or sheet_name is not None:
            mapPrinter = MapPrinter(self.config)

        for style in historical_styles:
            if sheet_name is not None:  # Print a single map sheet
                self._print_sheet(mapPrinter, style, sheet_name, **print_tile_kwargs)
            elif num_workers == 0:
                for tile_name in tqdm(self.tile_extents, desc=f"{style.title()} tiles"):
                    tqdm.write(tile_name)
                    self._print_tile(mapPrinter, style, tile_name, **print_tile_kwargs)
            else:
                self._submit_jobs(style, num_workers, **print_tile_kwargs)

    def _submit_jobs(self, style: str, num_workers: int, **print_tile_kwargs):
        """Submits concurrent printing processes for the target historical style.

        Divides the total number of map tiles among all the processes.

        Args:
            style (str): historical map collection name.
            num_workers (int): number of concurrent printing processes.
        """
        tile_names = list(self.tile_extents.keys())
        chunk_size = math.ceil(len(tile_names) / num_workers)

        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            for w in range(num_workers):
                sl = slice(w * chunk_size, min((w + 1) * chunk_size, len(tile_names)))
                executor.submit(
                    print_tile_slice,
                    builder=self,
                    style=style,
                    tile_names=tile_names[sl],
                    **print_tile_kwargs,
                )

    def _print_sheet(self, printer: MapPrinter, style: str, sheet_name: str, **print_tile_kwargs):
        """Prints the tiles of a map sheet for the target historical style.
        
        The types of content to print are packaged in print_tile_kwargs.

        Args:
            printer (MapPrinter): printer linked to a specific QGIS project instance.
            style (str): historical map collection name.
            sheet_name (str): target sheet name.
        """
        tile_names = [tile for tile in self.tile_extents if sheet_name in tile]
        for tile_name in  tqdm(tile_names, desc=f"{style.title()} tiles for sheet {sheet_name}"):
            extent = self.tile_extents[tile_name]
            self._print_tile(printer, style, tile_name, extent, **print_tile_kwargs)

    def _print_tile(
        self,
        printer: MapPrinter,
        style: str,
        filename: str,
        **kwargs
    ):
        """Prints the specified types of content for a single map tile.
        
        The types of content to print are packaged in kwargs.

        Args:
            printer (MapPrinter): printer linked to a specific QGIS project instance.
            style (str): historical map collection name.
            filename (str): base output tile filename.
            subext (Extent): tile extent coordinates.
        """
        hist_labels_available = (
            "labels" in self.config["datasets"][style]
            and filename.split("_")[0] in self.config["test_sheets"]
        )
        
        common_opts = dict(
            printer=printer,
            out_dirs=kwargs.get('out_dirs'),
            style=style,
            filename=filename,
            subext=self.tile_extents[filename],
            overwrite=kwargs.get('overwrite'),
        )
        
        hist_maps = kwargs.get('historical_maps')
        hist_labels = kwargs.get('historical_labels')
        hist_labels_color = kwargs.get('historical_labels_color')
        mod_maps = kwargs.get('modern_maps')
        mod_labels = kwargs.get('modern_labels')
        
        if hist_maps:
            self._print_historical_map_tile(
                labels_available=hist_labels_available,
                **common_opts
            )
        
        if hist_labels_available and (hist_labels or hist_labels_color):
            self._print_labels_tile(
                print_encoded=hist_labels,
                print_colored=hist_labels_color,
                modern=False,
                **common_opts,
            )
        
        if mod_maps or mod_labels:
            self._print_labels_tile(
                print_encoded=mod_labels,
                print_colored=mod_maps,
                modern=True,
                **common_opts
            )

    def _need_raw_labels(out_dir: dict, filename: str, overwrite: bool) -> bool:
        """Whether it is necessary to print the raw binary per-class labels.
        
        Does not cover the cases where the download was interrupted abruptly and:
        - At least one of the raw labels is truncated
        - At least one of the raw labels is not the same size as the others
        
        This usually results in an Exception. In this case, it is necessary to
        manually delete all the raw labels for the offending tile before resuming
        the download.

        Args:
            out_dir (dict): output directory where the raw_labels directories
                can be found.
            filename (str): base tile filename.
            overwrite (bool): whether or not to overwrite the raw labels for the
                tile, if they already exist.
        """
        if overwrite:
            return True
        for layer in out_dir["raw_labels"].values():
            out_path = os.path.join(layer, filename)
            if not os.path.isfile(out_path):
                return True
        return False

    def _need_image(path: str, overwrite: bool) -> bool:
        """Whether it is necessary to print the image.
        
        Does not cover the cases where the download was interrupted abruptly and:
        - The image is truncated
        - The image is not properly resized

        Args:
            path (str): image path.
            overwrite (bool): whether or not to overwrite the image, if it
                already exists.
        """
        return overwrite or not os.path.isfile(path)

    def _print_historical_map_tile(
        self,
        printer: MapPrinter,
        out_dirs: dict,
        style: str,
        filename: str,
        subext: Extent,
        overwrite: bool,
        labels_available: bool,
    ):
        """Prints a historical map tile.

        Args:
            printer (MapPrinter): printer linked to a specific QGIS project instance.
            out_dirs (dict): output directory hierarchy.
            style (str): historical map collection name.
            filename (str): base output tile filename.
            subext (Extent): tile extent coordinates.
            overwrite (bool): whether or not to overwrite the tile, if it already exists.
            labels_available (bool): whether or not labels are available for the tile.
        """
        out_dirs_hist = out_dirs[style]["historical"]
        filename_raster = f"{filename}.{self.raster_ext}"

        out_path_map = os.path.join(out_dirs_hist["raster"], filename_raster)
        if DatasetBuilder._need_image(out_path_map, overwrite):
            printer.print_map(
                extent=subext,
                style=style,
                scale=self.config["datasets"]["printing_scale"],
                out_path=out_path_map,
            )

        # Duplicate labeled patches in a separate directory
        if labels_available:
            out_path_labeled_map = os.path.join(out_dirs_hist["raster_labeled"], filename_raster)
            if DatasetBuilder._need_image(out_path_labeled_map, overwrite):
                shutil.copy(out_path_map, out_path_labeled_map)

    def _print_labels_tile(
        self,
        printer: MapPrinter,
        out_dirs: dict,
        style: str,
        filename: str,
        subext: Extent,
        print_encoded: bool,
        print_colored: bool,
        overwrite: bool,
        modern: bool,
    ):
        """Prints labels tiles, encoded and/or in color.
        
        First, prints raw labels as a binary mask for each segmentation
        class. Then, processes and merges raw binary mask labels into a final 
        encoded and/or colored labels tile. Encoded labels contain values in the
        range [0, ..., num_classes - 1], with 0 being the background class.

        Args:
            printer (MapPrinter): printer linked to a specific QGIS project instance.
            out_dirs (dict): output directory hierarchy.
            style (str): historical map collection name.
            filename (str): base output tile filename.
            subext (Extent): tile extent coordinates.
            print_encoded (bool): whether or not to print the encoded labels.
            print_colored (bool): whether or not to print the colored labels.
            overwrite (bool): whether or not to overwrite the tiles, if they already exist.
            modern (bool): whether the labels are for modern or historical maps.
        """
        map_type = "modern" if modern else "historical"
        out_subdirs = out_dirs[style][map_type]
        filename_labels = f"{filename}.{self.labels_ext}"
        filename_raster = f"{filename}.{self.raster_ext}"
        out_path_encoded = (
            os.path.join(out_subdirs["labels"], filename_labels) if print_encoded else ""
        )

        colored_key = "raster" if modern else "labels_colored"
        out_path_colored = (
            os.path.join(out_subdirs[colored_key], filename_raster) if print_colored else ""
        )
        need_encoded = print_encoded and DatasetBuilder._need_image(out_path_encoded, overwrite)
        need_colored = print_colored and DatasetBuilder._need_image(out_path_colored, overwrite)

        if not (need_encoded or need_colored):
            return

        # Print raw labels first, with one image per LULC class
        printing_style = self.modern_style if modern else style
        mod_scale = self.config["datasets"][style]["modern"]["printing_scale"]
        hist_scale = self.config["datasets"]["printing_scale"]
        printing_scale = mod_scale if modern else hist_scale
        if DatasetBuilder._need_raw_labels(out_subdirs, filename_labels, overwrite):
            printer.print_labels(
                extent=subext,
                style=printing_style,
                scale=printing_scale,
                out_dirs=out_subdirs["raw_labels"],
                filename=filename,
            )

        # Derive encoded and/or colored labels
        printer.merge_labels(
            in_dir=out_subdirs["raw_labels"],
            style=style,
            filename=filename,
            modern=modern,
            out_path_encoded=out_path_encoded,
            out_path_colored=out_path_colored,
        )

        if modern:
            DatasetBuilder._resize_modern(out_path_colored, out_path_encoded)

    def _resize_modern(path_colored: str, path_encoded: str):
        """Resizes a modern map/label tile to match the historical tile size.
        
        Requires a reference historical tile to set the resize dimensions.
        
        Modern maps/labels are printed at a different scale than historical maps,
        because by modifying the scale of the modern maps we can regulate the level
        of detail of their geographical features. But this also changes the size 
        of the tile images, hence the need to resize.

        Args:
            path_colored (str): modern map tile path.
            path_encoded (str): modern labels tile path.

        Raises:
            Exception: if a reference historical tile is not found.
        """
        historical_path = path_colored.replace("modern", "historical")
        if not os.path.isfile(historical_path):
            raise Exception(
                "A reference historical map image is required to ensure modern "
                f"and historical map tiles have the same size, but {historical_path} "
                "does not exist. Generate historical maps first so that modern maps"
                "can be resized appropriately."
            )

        w, h = Image.open(historical_path).size
        for path, interpolation in zip(
            (path_colored, path_encoded),
            (InterpolationMode.BILINEAR, InterpolationMode.NEAREST_EXACT),
        ):
            if not path:
                continue
            modern_img = Image.open(path)
            modern_w, modern_h = modern_img.size
            if modern_w != w or modern_h != h:
                resized = Resize(size=(h, w), interpolation=interpolation)(modern_img)
                resized.save(path, mode=modern_img.mode)


class DirectoryBuilder:
    """Defines the directory hierarchy of the Segmenting France Across Four Centuries (FRAx4) dataset.
    
    Avoids creating unnecessary subdirectories, according to the types of content 
    to print (see `DatasetBuilder`). The default hierarchy, including all content 
    types, follows the structure:
    
    <root dir>/
    ├─ <style 1>/
    │  ├─ historical/
    │  │  ├─ raster/
    │  │  ├─ raster_labeled/
    │  │  ├─ labels/
    │  │  ├─ labels_colored/
    │  ├─ modern/
    │  │  ├─ raster/
    │  │  ├─ labels/
    ...
    
    """
    def __init__(
        self,
        config: dict,
        root_dir: str,
        historical_styles: List[str],
        historical_maps: bool,
        historical_labels: bool,
        historical_labels_color: bool,
        modern_maps: bool,
        modern_labels: bool,
    ):
        self.config = config
        self.root_dir = root_dir
        self.historical_styles = historical_styles
        self.lulc_subclasses = self.config["seg_classes"]["all_subclasses"]
        self.dirs_to_create = {
            "historical": {
                "raster": historical_maps,
                "raster_labeled": historical_maps,
                "labels": historical_labels,
                "labels_colored": historical_labels_color,
            },
            "modern": {
                "raster": modern_maps,
                "labels": modern_labels
            },
        }

    def create_dirs_recursive(root_dir: dict):
        """Creates directory hierarchy recursively from a dictionary. 

        Args:
            root_dir (dict): dictionary mapping the directory hierarchy to
                specific directory paths.
        """
        for val in root_dir.values():
            if isinstance(val, dict):
                DirectoryBuilder.create_dirs_recursive(val)
            else:
                os.makedirs(val, exist_ok=True)

    def create_out_dirs(self) -> dict:
        """Creates output directory hierarchy for the dataset.

        Returns:
            dict: dictionary mapping the directory hierarchy to
                specific directory paths.
        """
        dirs = dict()
        for style in self.historical_styles:
            dirs[style] = dict()
            for map_type in self.dirs_to_create:
                map_type_subdirs = self.dirs_to_create[map_type]
                if not any(map_type_subdirs.values()):
                    continue

                dirs[style][map_type] = dict()
                if self._needs_raw_labels(map_type, style):
                    self._add_raw_labels_dir(dirs, map_type, style)

                for content_type in map_type_subdirs:
                    if self._should_create(content_type, map_type, style):
                        dirs[style][map_type][content_type] = os.path.join(
                            self.root_dir, style, map_type, content_type
                        )

        DirectoryBuilder.create_dirs_recursive(dirs)
        return dirs

    def _should_create(self, content_type: str, map_type: str, style: str) -> bool:
        """Whether the content type subdirectory should be created.
        
        Deals with the special case of the historical labels not being available
        for a specific historical map collection.

        Args:
            content_type (str): type of content that the subdirectory is for.
            map_type (str): "modern" or "historical".
            style (str): historical map collection name.
        """
        return self.dirs_to_create[map_type][content_type] and not (
            map_type == "historical" and "label" in content_type
            and not self._hist_labels_available(style)
        )

    def _hist_labels_available(self, style: str) -> bool:
        return "labels" in self.config["datasets"][style]

    def _needs_raw_labels(self, map_type: str, style: str) -> bool:
        """Whether the raw label subdirectories should be created.

        Args:
            map_type (str): "modern" or "historical".
            style (str): historical map collection name.
        """
        content = self.dirs_to_create[map_type]
        if map_type == "historical":
            return self._hist_labels_available(style) and (
                content["labels"] or content["labels_colored"]
            )
        if map_type == "modern":
            return any(content.values())

    def _add_raw_labels_dir(self, dirs: dict, map_type: str, style: str):
        """Adds raw label subdirectories to main hierarchy.
        
        Creates one subdirectory per segmentation class.

        Args:
            dirs (dict): main directory hierarchy (will be modified).
            map_type (str): "modern" or "historical".
            style (str): historical map collection name.
        """
        if map_type == "historical":
            key = style
        elif map_type == "modern":
            key = str(self.config["datasets"][style][map_type]["printing_scale"])

        dirs[style][map_type]["raw_labels"] = {
            layer: os.path.join(self.root_dir, "raw_labels", map_type, key, layer)
            for layer in self.lulc_subclasses
        }
