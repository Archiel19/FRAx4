import os

import numpy as np
import src.MapPrinterProcessors as MapPrinterProcessors
from PIL import Image
from src.QgisManager import QgisManager
from src.utils import Extent


class MapPrinter:
    """Opens a QGIS project and provides map and label printing functionality.

    Labels are initially printed as separate binary masks for each segmentation
    subclass. The binary masks may be processed using the operations defined in
    MapPrinterProcessors before merging them into a final encoded label.

    The subclasses of each segmentation class, label colors, layering order,
    QGIS layer names and other settings are read from the config.
    """

    def __init__(self, config: dict):
        self.manager = QgisManager(config["qgis"])
        self.config = config
        self.label_ext = config["save_ext"]["labels"]
        self.all_subclasses = config["seg_classes"]["all_subclasses"]
        self.bg_color = [255, 255, 255]

    def print_map(self, extent: Extent, style: str, scale: float, out_path: str):
        """Prints a section of a map, defined by vertical and horizontal coordinate extents.

        Args:
            extent (Extent): vertical and horizontal coordinate extents of the section to be printed.
            style (str): map collection name.
            scale (float): printing scale.
            out_path (str): path where the image will be saved.
        """
        self.manager.print_map_extent(
            extent=extent, style=style, layer_name=style, scale=scale, out_path=out_path
        )

    def print_labels(
        self, extent: Extent, style: str, scale: float, out_dirs: dict, filename: str
    ):
        """Prints raw labels for a section of a map, defined by vertical and horizontal coordinate extents.

        Produces one binary image for each segmentation subclass for the target section of the map.

        Args:
            extent (Extent): vertical and horizontal coordinate extents of the section to be printed.
            style (str): map collection name.
            scale (float): printing scale.
            out_dirs (dict): raw labels directory hierarchy, with one subdirectory per subclass.
            filename (str): base output filename.
        """
        # Print a binary mask for each LULC subclass
        for subclass in self.all_subclasses:
            layer_name = self.config["datasets"][style]["labels"]["sources"][subclass]
            out_path = os.path.join(out_dirs[subclass], f"{filename}.{self.label_ext}")
            self.manager.print_map_extent(
                extent=extent,
                style=style,
                layer_name=layer_name,
                scale=scale,
                out_path=out_path,
            )

            # Generate binary mask from interpolated image
            mask = np.array(Image.open(out_path))[..., :3].mean(axis=2)
            mask = np.where(mask > (mask.max() / 2.0), 1, 0)
            Image.fromarray(mask.astype(np.uint8), mode="L").save(out_path)

    def merge_labels(
        self,
        in_dir: str,
        style: str,
        filename: str,
        modern: bool,
        out_path_colored: str = "",
        out_path_encoded: str = "",
    ):
        """Processes and merges raw binary labels into a final encoded and/or colored labels image.

        Processing operations are implemented in MapPrinterProcessors.py.

        Args:
            in_dir (str): raw labels directory.
            style (str): map collection name.
            filename (str): base input filename.
            out_path_colored (str, optional): path where colored labels will be saved.
                If blank, no colored labels will be produced. Defaults to "".
            out_path_encoded (str, optional): path where encoded labels will be saved.
                If blank, no encoded labels will be produced. Defaults to "".
            modern (bool, optional): whether the labels are for modern or historical maps.
        """
        # Get width and height of a raw subclass label for reference
        a_subclass = self.all_subclasses[0]
        w, h = Image.open(os.path.join(in_dir[a_subclass], f"{filename}.{self.label_ext}")).size

        gt_encoded = np.zeros((h, w), dtype=np.uint8)
        gt_color = np.full((h, w, 3), self.bg_color, dtype=np.uint8)
        if modern:
            class_colors = self.config["datasets"][style]["class_colors"]
        else:
            class_colors = self.config["seg_classes"]["class_colors"]

        for label_value, lulc_class in enumerate(self.config["seg_classes"]["order"]):
            for subclass in self.config["seg_classes"]["subclasses"][lulc_class]:
                img_path = os.path.join(
                    in_dir[subclass], f"{filename}.{self.label_ext}"
                )
                img = np.array(Image.open(img_path))
                processing_fn = self._get_processing_fn(style, subclass, modern)
                
                img = processing_fn.pre(img)
                gt_encoded = np.where(img == 0, gt_encoded, label_value + 1)
                gt_color[img.astype(bool)] = class_colors[lulc_class]
                img, fill_value, fill_color = processing_fn.post(img)

                if fill_value is not None:
                    gt_encoded = np.where(img == 0, gt_encoded, fill_value)
                if fill_color is not None:
                    gt_color[img.astype(bool)] = fill_color
        if out_path_colored:
            Image.fromarray(gt_color, mode="RGB").save(
                out_path_colored, optimize=True, quality=95
            )
        if out_path_encoded:
            Image.fromarray(gt_encoded, mode="L").save(out_path_encoded)

    def _get_processing_fn(
        self, style: str, subclass: str, modern: bool
    ) -> MapPrinterProcessors.Operation:
        """Returns a MapPrinterProcessors.Operation based on the config.

        MapPrinterProcessors.Operation provides pre() and post() methods to be
        applied before and after layering a subclass on the final merged label image.

        Args:
            style (str): historical map collection name.
            subclass (str): segmentation subclass name.
            modern (bool): whether the processing is for modern or historical labels.
        """
        proc_key = "modern" if modern else "labels"
        processing_config = self.config["datasets"][style][proc_key]["processing"]
        if subclass not in processing_config:
            return MapPrinterProcessors.Identity()

        op_dict = processing_config[subclass].copy()
        op_name = op_dict.pop("operation")
        op_name_camel = "".join(word.title() for word in op_name.split("_"))
        return getattr(MapPrinterProcessors, op_name_camel)(**op_dict)
