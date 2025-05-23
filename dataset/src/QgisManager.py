import os
import shutil
import urllib
import urllib.request
from typing import List, Optional, Tuple

from osgeo import gdal
from PIL import Image
from PyQt5.QtCore import QRectF
from PyQt5.QtGui import QColor
from qgis.core import (
    QgsApplication,
    QgsCoordinateReferenceSystem,
    QgsLayerTreeGroup,
    QgsLayoutExporter,
    QgsLayoutItemMap,
    QgsLayoutSize,
    QgsPrintLayout,
    QgsProject,
    QgsRectangle,
    QgsUnitTypes,
    QgsVectorLayer,
)
from src.utils import Extent, pix_to_coord
from tqdm import tqdm

gdal.PushErrorHandler("CPLQuietErrorHandler")


class QgisManager:
    """Manages image printing from the QGIS project containing the target maps and label annotations.

    If necessary, downloads manual annotation data and reloads local layers to
    fix broken paths, according to the config.

    Assumes the layers for each map collection are structured as follows:

    [<collection name>]
    ├─ <collection name>    <-- map layer (only required for historical maps)
    ├─ [Annotations]        <-- annotation layers
    │  ├─ <class 1>
    │  ├─ <class 2>
    │  ├─ <class 3>
    │  ├─ ...

    Example:
    [Cassini]
    ├─ Cassini
    ├─ [Annotations]
    │  ├─ roads_clean_topology
    │  ├─ hydrography_network
    │  ├─ hydrography_areas
    │  ├─ cities_and_domains
    │  ├─ forests_processed

    [] denotes a LayerGroup. The names of the per-class annotation layers do
    not matter, as they are interpreted according to the configuration.
    """

    def __init__(self, config: dict):
        self.config = config
        os.environ["QT_QPA_PLATFORM"] = "offscreen"  # Disable GUI
        self.qgs = QgsApplication([], False)
        self.qgs.initQgis()

        # Fetch QGIS project
        tqdm.write(f"Opening project {self.config['project_name']}...")
        self.project = QgsProject.instance()
        self.project.read(self.config["project_name"])
        self.project.setCrs(QgsCoordinateReferenceSystem(self.config["crs"]))

        # Set sources for local annotations
        # Downloads sources if not found locally
        for style in config["local_layer_sources"]:
            self._download_annotations_for_style(style)
            settings = config["local_layer_sources"][style]
            tqdm.write(f"Setting sources for local {style} annotations...")
            self._set_local_sources(
                style=style,
                layer_names=settings["layers"],
                source_path=settings["save_path"],
                source_ext=settings["layer_ext"],
            )

        # Print layer availability
        for layer in QgsProject.instance().mapLayers().items():
            if not layer[1].isValid():
                tqdm.write(f"{layer[1].name()} - Unavailable")

        # Create a temporary print layout
        self.layout = QgsPrintLayout(self.project)
        self.layout.initializeDefaults()
        self.page = self.layout.pageCollection().page(0)

        # Add a map
        self.qgis_map = QgsLayoutItemMap(self.layout)
        self.qgis_map.setBackgroundColor(QColor(0, 0, 0))
        self.layout.addLayoutItem(self.qgis_map)

        # Image export settings
        self.exporter = QgsLayoutExporter(self.layout)
        self.settings = QgsLayoutExporter.ImageExportSettings()
        self.settings.dpi = self.config["ppi"]
        self.settings.pages = [0]
        self.settings.cropToContent = True

    def __del__(self):
        self.qgs.exit()

    def _download_annotations_for_style(self, style: str):
        """Downloads the manual annotations for the indicated style.

        Will only download if at least one of the layers relying on local data is missing.

        Args:
            style (str): target map collection.
        """
        style_config = self.config["local_layer_sources"][style]
        save_path = os.path.abspath(style_config["save_path"])
        os.makedirs(save_path, exist_ok=True)

        for layer in style_config["layers"]:
            if not os.path.exists(
                os.path.join(save_path, f"{layer}.{style_config['layer_ext']}")
            ):
                zip_name = os.path.join(save_path, f"{os.path.basename(save_path)}.zip")
                if not os.path.exists(zip_name):
                    tqdm.write(f"Downloading sources for local {style} annotations...")
                    urllib.request.urlretrieve(
                        url=style_config["url"], filename=zip_name
                    )
                    tqdm.write("Done")

                shutil.unpack_archive(zip_name, os.path.dirname(save_path))
                break

    def _set_local_sources(
        self, style: str, layer_names: List[str], source_path: str, source_ext: str
    ):
        """Fixes broken paths for annotation layers loaded from local sources.

        New layers are created if the annotation layers are not found in the project.
        No renaming is performed: the name of the layers loaded into the project
        will match the raw sources.

        Args:
            style (str): map collection that the sources are for.
            layer_names (List[str]): layers whose sources will be set.
            source_path (str): name of the directory where the layer sources can be found.
            source_ext (str): file extension of the layer sources.
        """

        def source_path_func(layer_name):
            return os.path.join(source_path, f"{layer_name}.{source_ext}")

        updated = False
        for layer_name in tqdm(layer_names):
            found_layer = self._find_layer_in_group(style, layer_name)
            new_data_source = source_path_func(layer_name)
            if found_layer is None:  # Create new layer
                new_layer = QgsVectorLayer(new_data_source, layer_name, "ogr")
                self.project.addMapLayer(new_layer, False)
                group = self.project.layerTreeRoot().findGroup(style)
                subgroup = group.findGroup("Annotations")
                if subgroup is None:
                    subgroup = group.addGroup("Annotations")
                subgroup.addLayer(new_layer)
                updated = True
            elif not found_layer.isValid():  # Set layer source
                found_layer.setDataSource(
                    new_data_source,
                    found_layer.name(),
                    found_layer.providerType(),
                    found_layer.dataProvider().ProviderOptions(),
                )
                updated = True
        if updated:
            self.project.write()

    def _find_layer_in_group(self, group: str, layer_name: str) -> Optional[QgsVectorLayer]:
        """Searches for the specified layer only within the indicated group.

        Args:
            group (str): target layer group.
            layer_name (str): target layer name.

        Returns:
            Optional[QgsVectorLayer]: found layer, or None if the layer was not
                found in the group.
        """
        group = self.project.layerTreeRoot().findGroup(group)

        def find_recursive(group: QgsLayerTreeGroup):
            for child in group.children():
                if isinstance(child, QgsLayerTreeGroup):
                    found = find_recursive(child)
                    if found is not None:
                        return found
                else:
                    if child.name() == layer_name:
                        return child.layer()
            return None

        return find_recursive(group)

    def get_w_and_h(extent: Extent, scale: float) -> Tuple[float, float]:
        """Returns the width and height of the target map section in millimeters.

        Args:
            extent (Extent): vertical and horizontal coordinates of the section to be printed.
            scale (float): scale used to print the map.

        Returns:
            Tuple[float, float]: width and height of the resulting map image in
                millimeters, for the set PPI.
        """
        M_TO_MM = 1000
        w = (extent.xmax - extent.xmin) * M_TO_MM / scale
        h = (extent.ymax - extent.ymin) * M_TO_MM / scale
        return w, h

    def print_map_extent(
        self, extent: Extent, style: str, layer_name: str, scale: float, out_path: str
    ):
        """Save a portion of a map layer as an image.

        Possibly duplicate layer names are disambiguated by the map style
        they are associated with.

        Args:
            extent (Extent): vertical and horizontal coordinates of the section to be printed.
            style (str): map collection name, used for disambiguation in the
                case of duplicate layer names within the project.
            layer_name (str): name of the map layer to print.
            scale (float): printing scale, will affect the size of the printed image.
            out_path (str): path where the image will be saved.
        """
        # QGIS prints a white border for some reason, so we print a bit extra and then crop it
        # Add 1 px margin to extent, bottom and right
        one_px = pix_to_coord(1, scale, self.config["ppi"])
        padded_extent = Extent(
            extent.xmin, extent.ymin - one_px, extent.xmax + one_px, extent.ymax
        )
        width_mm, height_mm = QgisManager.get_w_and_h(padded_extent, scale)
        layers = [self._find_layer_in_group(style, layer_name)]
        self.qgis_map.attemptSetSceneRect(QRectF(0, 0, width_mm, height_mm))
        self.qgis_map.setExtent(QgsRectangle(*padded_extent))
        self.page.setPageSize(
            QgsLayoutSize(width_mm, height_mm, QgsUnitTypes.LayoutMillimeters)
        )
        self.qgis_map.setLayers(layers)
        self.exporter.exportToImage(out_path, self.settings)

        # Crop border generated by qgis
        img = Image.open(out_path)
        w, h = img.size
        img.crop((0, 0, w - 1, h - 1)).save(out_path, mode=img.mode)
