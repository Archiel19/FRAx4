# Creating a dataset

You can create your own historical map dataset using the code in this folder. You should follow four steps:
1. Create a **QGIS project** following the structure detailed in the `data` folder [README](data/README.md). You can start from [FRAx4](data/FRAx4.qgz) and modify it as needed.
2. Prepare a **GeoJSON** file with the **map sheet coordinates** of your collection, or just some rectangles covering the target area. FRAx4 uses an adaptation of the [Cassini sheet mosaic](data/cassini_sheet_mosaic.geojson).
>[!TIP]
> Use separate rectangles to define dataset splits.
3. Adjust **[`dataset_config.json`](./dataset_config.json)** so that all the layers in the QGIS project are interpreted correctly.
4. Run **`generate_dataset.py`** as explained in [Building from scratch](../README.md#build-from-scratch).

## Dataset configuration

Here are some explanations of the less intuitive fields in `dataset_config.json`:

- `save_ext`: extensions used to save the raster map images and the labels.
- `historical_styles`: names of the historical map collections in the QGIS project.
- `modern_style`: name of the modern style in the QGIS project.
- `coordinate_file`: path to the GeoJSON with rectangles covering the target dataset area, for example map sheet coordinates.
- `overlap_sheets`: the map sheets in the coordinate file are adjusted to be parallel to the equator. This is done by taking either the rectangle that inscribes, or the one that is inscribed, in the "crooked" map sheet. If `overlap_sheets` is `false`, the inscribed rectangle is taken, which removes some area but prevents overlaps between map sheets.
- `sheet_id_key`: name of the feature property field in the GeoJSON that will be used to name the dataset tiles. For example, *"feuille"* in the [Cassini sheet mosaic](data/cassini_sheet_mosaic.geojson).
- `test_sheets`: ID keys of the map sheets of the test partition. This field is used to isolate them in their own subdirectory, and to indicate that historical ground truth labels have to be generated for them.
- `qgis`: settings to load local-only layers automatically into the QGIS project, downloading them first if needed.
- `seg_classes`:
  - `order`: classes will be layered in this order to produce ground truth labels.
  - `subclasses`: for each target segmentation class, this field indicates the names of the layers in the QGIS project that compose it. For example, separate polygon and line layers can be merged to define the *hydrography* class with seas, lakes, rivers and canals.
- `datasets`:
  - `printing_scale`: common printing scale for all historical map collections.
  - `min_side_px`: minimum side length of a dataset tile, in pixels. Tiles are rectangular.
  - `Plan IGN`: label sources for the modern map collection. The name of this field should change if the name of the modern map collection changes.
  - `Cassini/Etat-Major/SCAN50`: specific settings for each historical map collection, including the adjustments to be made to the modern maps for style matching (in `class_colors` and `modern`).
    - `labels`: historical label source names and optional processing operations to be applied to each layer source. The available processing operations can be found in [MapPrinterProcessors](src/MapPrinterProcessors.py). Feel free to implement your own.