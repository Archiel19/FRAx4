# Data sources
The files contained in this directory are only required to build the dataset from scratch.

## QGIS project - FRAx4.qgz

The dataset is built based on the map layers contained in a QGIS project, structured in a specific way.

### Structure
Each map collection is contained inside a LayerGroup. A nested LayerGroup contains the per-class annotations.

    [<collection name>]
    ├─ <collection name>    <-- map layer (historical maps only)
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


### Layer sources

Some layers are served online using a known protocol (WMS/WFS/TMS...), others had to be downloaded and extracted manually before adding them to the project. We adopt the following structure to identify the map layer sources:
> \<source url>, [\<protocol> | File] - `layer or file name` (*\<provider>*)

Here, *File* refers to a manually downloaded and extracted layer. The annotation layer sources follow a similar format.

#### Map layers
- **Cassini**: https://geohistoricaldata.org/geoserver/cassini-ehess/wms, WMS - `CASSINI` (*[EHESS/CRH](http://cassini.ehess.fr/), accessed through [GeoHistoricalData](https://geohistoricaldata.org)*)
- **État-Major**: https://data.geopf.fr/wms-r/wms?VERSION=1.3.0, WMS - `GEOGRAPHICALGRIDSYSTEMS.ETATMAJOR40` (*[IGN Géoservices](https://geoservices.ign.fr)*)
- **SCAN50**: https://data.geopf.fr/wms-r/wms?VERSION=1.3.0, WMS - `GEOGRAPHICALGRIDSYSTEMS.MAPS.SCAN50.1950` (*[IGN Géoservices](https://geoservices.ign.fr)*)
- **Plan IGN**: https://data.geopf.fr/tms/1.0.0/PLAN.IGN/{z}/{x}/{y}.pbf TMS - `PLAN.IGN` (*[IGN Géoservices](https://geoservices.ign.fr)*)

#### Annotation layers
- **Cassini**: two separate sources (both accessed through *[GeoHistoricalData](https://geohistoricaldata.org)*):
  - https://geohistoricaldata.org/geoserver/cassini-vectors/wfs
    - WFS - `cassini-vectors:france_cassini_forets` (*[Vallauri, D. et al.](https://hal.science/hal-01267936 "Vallauri, D., Grel, A., Granier, E., Dupouey, J.L.: Les forêts de Cassini. Analyse quantitative et comparaison avec les forêts actuelles. Rapport Technique, WWF (2012)")*)
  - https://geohistoricaldata.org/data/cassini.tar.gz (*[Perret, J. et al.](https://doi.org/10.1038/sdata.2015.48 "Perret, J., Gribaudi, M., Barthelemy, M.: Roads and cities of 18th century France. Scientific data 2(1), 1–7 (2015)."), dataset: [Perret, J. et al.](https://doi.org/10.7910/DVN/28674 "Perret, J., Gribaudi, M., Barthelemy, M., Abadie, N., Baciocchi, S., Bertelli, C., Bonin, O., Bordin, P., Costes, B., Cristofoli, P., et al.: The 18th Century Cassini Roads and Cities Dataset. Harvard Dataverse 5 (2015).")*)
    - File - `cities_and_domains`
    - File - `hydrography_areas`
    - File - `hydrography_network`
    - File - `roads_clean_topology`
  
  We manually corrected and completed the annotations. The final version can be found [here](https://www.dropbox.com/scl/fi/b8se1fdi95r7029gzbbdb/cassini_gt_FRAx4.zip?rlkey=mom2rgwjrjenndqr5ztql6pp7&st=3n61xzvm&dl=0).

- **État-Major**: https://data.geopf.fr/telechargement/download/BDCARTO-EM/<dept\>/<dept\>.7z (*[IGN Géoservices](https://geoservices.ign.fr)*)
  - File - `C_1_2_OCS_ANCIEN_SANS_BATI`
  - File - `C_2_1_BATIMENT`
  - File - `B_1_TRONCON_DE_ROUTE`
  - File - `B_3_TRONCON_DE_COURS_D_EAU`

  The data is provided as separate archives for each department of France. The sources are listed in https://geoservices.ign.fr/bdcarto-em, but the download links follow the pattern shown above.
  
  We manually merged, corrected and completed the annotations, including the addition of a surface hydrology layer for our test set. The final version can be found [here](https://www.dropbox.com/scl/fi/puuxos9s8p5gbzrz610ts/etat-major_gt_FRAx4.zip?rlkey=2ytmb86oi7t5n3hym1zc9ta3l&st=md3r1wy9&dl=0).


- **SCAN50**: we found no annotations for these maps.
- **Plan IGN**: annotations are derived from the vectorized map layers, by isolating the geographical features that belong to each class using the style files in `qgis_styles`.

## Map sheet mosaic

The Cassini map sheet vertex coordinates were downloaded from the GeoHistoricalData portal. Dataset tiles are obtained by subdividing each map sheet with a minimum tile size constraint (in pixels).

- **Cassini sheet mosaic**: https://geohistoricaldata.org/geoserver/cassini-ehess/wfs, WFS - `cassini-vectors:france_cassini_table_assemblage` (*[GeoHistoricalData](https://geohistoricaldata.org)*)

## Original annotations
The original Cassini and État-Major annotations can be downloaded by running:
```
python3 download_original_annotations.py
```
This script requires QGIS, so set up the environment as instructed in [Conda with QGIS](../../README.md#conda-with-qgis).

Note that the État-Major data sources are those that were available in April 2024.
