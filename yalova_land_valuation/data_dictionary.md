# Data Dictionary — Yalova Land Parcel Valuation System

**Course:** CME434 — Geographic Information Systems (Department of Computer Engineering, Karabük University)  
**Supervisor:** Dr. Öğr. Üyesi Sohaib K. M. Abujayyab  
**Group Members:** `[Student 1 Name (ID)]`, `[Student 2 Name (ID)]`, `[Student 3 Name (ID)]`, `[Student 4 Name (ID)]`  
**Study Area:** Yalova Province, Türkiye (`FAO/GAUL/2015/level1`, `ADM1_NAME = Yalova`)  
**Sample Size:** 303 unique land (`Satılık Arsa`) listings across 6 districts  
**Collection Final Date:** 2026-12-20  
**Primary Coordinate Reference Systems:** `EPSG:4326` (WGS84, geographic degrees) and `EPSG:32635` (WGS84 / UTM Zone 35N, meters)

---

## 1. Repository Files & Privacy Policy

| File Path | Format / CRS | Records / Columns | Visibility | Description |
| :--- | :--- | :--- | :--- | :--- |
| `data/raw/value_points.csv` | CSV (`EPSG:4326`) | 303 rows × 14 cols | **Private (`.gitignore`)** | Raw manual listing table including `ilan_no` and `url`. |
| `data/processed/value_points.geojson` | GeoJSON (`EPSG:4326`) | 303 points | Review before publish | Vector point layer in WGS84 (strip `ilan_no`/`url` before public release). |
| `data/processed/value_points.gpkg` | GeoPackage (`EPSG:32635`) | 303 points × 30 cols | Review before publish | Joined spatial regression point layer (strip `ilan_no`/`url` before public release). |
| `data/processed/value_points.shp` | ESRI Shapefile (`EPSG:32635`) | 303 points × 30 cols | Review before publish | Shapefile export (note DBF 10-character field-name truncation in Section 7). |
| `data/processed/regression_dataset.csv` | CSV (tabular + `x`, `y`) | 303 rows × 30 cols | Review before publish | Base spatial regression table (14 raw + 2 projected + 14 raster features). |
| `data/processed/regression_dataset_enriched.csv` | CSV (tabular + `x`, `y`) | 303 rows (Phase 4) | Review before publish | Enriched dataset with Phase 4 local 330 m buffer and engineered features. |
| `data/processed/oof_predictions_private.csv` | CSV | 303 rows (Phase 4) | **Private (`.gitignore`)** | Out-of-fold error audit containing `ilan_no` for outlier inspection. |
| `data/rasters/yalova_*_30m.tif` | GeoTIFF (`EPSG:32635`, `float32`, LZW) | 14 base (+ 4 Phase 4) | Public | Local 30 m feature rasters enabling standalone backend inference (no runtime APIs). |

> **Privacy & Compliance Notice:** All listings were collected manually from publicly visible `sahibinden.com` listings; automated scraping tools were not used, and **no seller names or phone numbers** were recorded. In public GitHub and Zenodo releases, `ilan_no` and `url` must be removed and retained exclusively in the private report appendix.

---

## 2. Listing Attributes (`value_points.csv` & Base Table — 14 Columns)

| Column Name | Type | Unit / Allowed Values | Source | Date / Period | Resolution / Notes | Visibility |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ilan_no` | String / ID | Numeric listing ID | Manual (`sahibinden.com`) | Up to 2026-12-20 | Unique identifier (0 duplicates across 303 rows). | **Private** |
| `ilan_tarihi` | Date | `YYYY-MM-DD` | Manual (`sahibinden.com`) | Active listings up to 2026-12-20 | Date the listing was published/updated on the portal. | Public |
| `url` | String | Full HTTP(S) URL | Manual (`sahibinden.com`) | Up to 2026-12-20 | Listing reference link; retained only in private appendix. | **Private** |
| `ilce` | Categorical | `Merkez`, `Çiftlikköy`, `Çınarcık`, `Altınova`, `Armutlu`, `Termal` | Manual (`sahibinden.com`) | Up to 2026-12-20 | District counts: Merkez (80), Çiftlikköy (61), Çınarcık (50), Altınova (45), Armutlu (37), Termal (30). | Public |
| `imar_durumu` | Categorical | `Konut`, `Ticari`, `Tarla`, `Villa`, `Turizm`, `Sanayi`, `Zeytinlik`, `Bağ & Bahçe`, `Diğer` | Manual (`sahibinden.com`) | Up to 2026-12-20 | Zoning / land-use status declared in the listing. | Public |
| `area_m2` | Float | Square meters ($\text{m}^2$) | Manual (`sahibinden.com`) | Up to 2026-12-20 | Parcel area; cleaned of locale separators during preprocessing. | Public |
| `price_tl` | Float | Turkish Lira (TL) | Manual (`sahibinden.com`) | Up to 2026-12-20 | Asking total price. **Excluded from ML features** to prevent target leakage. | Public |
| `unit_tl_m2` | Float | $\text{TL/m}^2$ | Derived (`price_tl / area_m2`) | Up to 2026-12-20 | **Model target variable (label)**; modeled as `log1p(unit_tl_m2)`. | Public (Target) |
| `kaks_emsal` | String / Numeric | Floor area ratio (e.g., `0.30`, `0.75`) or `Belirtilmemiş` | Manual (`sahibinden.com`) | Up to 2026-12-20 | KAKS / Emsal building coefficient; raw text kept in base table. | Public |
| `gabari` | String / Numeric | Max building height (m), `Serbest`, or `Belirtilmemiş` | Manual (`sahibinden.com`) | Up to 2026-12-20 | Maximum permissible building height; raw text kept in base table. | Public |
| `tapu_durumu` | Categorical | `Müstakil Tapulu`, `Hisseli Tapu`, `Tahsis`, `Belirtilmemiş` | Manual (`sahibinden.com`) | Up to 2026-12-20 | Title deed status. | Public |
| `kimden` | Categorical | `Sahibinden`, `Emlak Ofisinden`, `İnşaat Firmasından`, `Bankadan` | Manual (`sahibinden.com`) | Up to 2026-12-20 | Listing poster category (role only; no personal identifiers). | Public |
| `latitude` | Float | Decimal degrees (°N) | Manual (Google Maps pin from listing map) | Up to 2026-12-20 | WGS84 (`EPSG:4326`), validated inside Yalova bounds (`40–41°N`). | Public |
| `longitude` | Float | Decimal degrees (°E) | Manual (Google Maps pin from listing map) | Up to 2026-12-20 | WGS84 (`EPSG:4326`), validated inside Yalova bounds (`28.5–29.7°E`). | Public |

---

## 3. Projected Spatial Coordinates (Phase 3 — 2 Columns)

| Column Name | Type | Unit | Source / Derivation | CRS | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `x` | Float | Meters (Easting) | Projected from (`longitude`, `latitude`) via GeoPandas | `EPSG:32635` | Used for raster sampling, Spatial Block CV (`KMeans`), Moran's I, and grid alignment. |
| `y` | Float | Meters (Northing) | Projected from (`longitude`, `latitude`) via GeoPandas | `EPSG:32635` | Used for raster sampling, Spatial Block CV (`KMeans`), Moran's I, and grid alignment. |

---

## 4. Remote-Sensing Features — Google Earth Engine (7 Raster Layers)

All GEE layers were clipped to the Yalova provincial boundary (`FAO/GAUL/2015/level1`), cast to `float32`, and exported as GeoTIFFs at **30 m** spatial resolution in **`EPSG:32635`**.

| Column Name | Raster File (`data/rasters/`) | Description / Formula | Unit / Range | Source Dataset (GEE Asset) | Temporal Coverage | Resolution (Native → Export) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ndvi` | `yalova_ndvi_30m.tif` | Normalized Difference Vegetation Index: $(B8 - B4)/(B8 + B4)$ (median composite, cloud < 10%) | Index ($-1$ to $+1$) | `COPERNICUS/S2_SR_HARMONIZED` (232 images) | 2026-06-01 to 2026-12-20 | 10 m → 30 m |
| `ndbi` | `yalova_ndbi_30m.tif` | Normalized Difference Built-up Index: $(B11 - B8)/(B11 + B8)$ (median composite, cloud < 10%) | Index ($-1$ to $+1$) | `COPERNICUS/S2_SR_HARMONIZED` (232 images) | 2026-06-01 to 2026-12-20 | 10 m / 20 m → 30 m |
| `mndwi` | `yalova_mndwi_30m.tif` | Modified Normalized Difference Water Index: $(B3 - B11)/(B3 + B11)$ (median composite, cloud < 10%) | Index ($-1$ to $+1$) | `COPERNICUS/S2_SR_HARMONIZED` (232 images) | 2026-06-01 to 2026-12-20 | 10 m / 20 m → 30 m |
| `viirs` | `yalova_viirs_30m.tif` | Median nighttime radiance (`avg_rad` band; proxy for urban economic activity) | $\text{nW}\cdot\text{cm}^{-2}\cdot\text{sr}^{-1}$ | `NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG` | 2025-01-01 to 2026-12-20 | ~500 m → 30 m |
| `elevation` | `yalova_elevation_30m.tif` | Terrain elevation above mean sea level (`elevation` band) | Meters (m) | `USGS/SRTMGL1_003` | Static DEM | 30 m → 30 m |
| `slope` | `yalova_slope_30m.tif` | Terrain steepness computed via `ee.Terrain.slope(elevation)` | Degrees (°) | Derived from `USGS/SRTMGL1_003` | Static DEM | 30 m → 30 m |
| `landcover` | `yalova_landcover_30m.tif` | Discrete land-cover classification (`Map` band; treated as categorical; class `50` = Built-up) | Categorical code (ESA classes) | `ESA/WorldCover/v200` | 2021 product | 10 m → 30 m |

---

## 5. Accessibility & GIS Features — OpenStreetMap (7 Distance Rasters)

Generated locally by `make_osm_rasters.py` using `osmnx`, `rasterio.features.rasterize`, and `scipy.ndimage.distance_transform_edt`. Each raster stores Euclidean distance in meters to the nearest mapped feature, aligned pixel-for-pixel to `yalova_ndvi_30m.tif` (**30 m**, **`EPSG:32635`**, `compress=lzw`, `nodata=NaN`).

| Column Name | Raster File (`data/rasters/`) | Description | Unit | Source / OSM Filter Tags | Extraction Date | Resolution |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `dist_city_center` | `yalova_dist_city_center_30m.tif` | Distance to Yalova Merkez municipal center point (`40.6549°N, 29.2842°E`) | Meters (m) | Local Euclidean calculation | December 2026 | 30 m |
| `dist_main_roads` | `yalova_dist_main_roads_30m.tif` | Distance to nearest major road | Meters (m) | OpenStreetMap (`highway`: `motorway`, `trunk`, `primary`, `secondary`) | December 2026 | 30 m |
| `dist_public_transport` | `yalova_dist_public_transport_30m.tif` | Distance to nearest bus stop, transit platform, or ferry terminal | Meters (m) | OpenStreetMap (`highway=bus_stop`, `public_transport=platform`, `amenity=ferry_terminal`) | December 2026 | 30 m |
| `dist_schools` | `yalova_dist_schools_30m.tif` | Distance to nearest school | Meters (m) | OpenStreetMap (`amenity=school`) | December 2026 | 30 m |
| `dist_hospitals` | `yalova_dist_hospitals_30m.tif` | Distance to nearest hospital, clinic, or healthcare centre | Meters (m) | OpenStreetMap (`amenity`: `hospital`, `clinic`; `healthcare=centre`) | December 2026 | 30 m |
| `dist_parks` | `yalova_dist_parks_30m.tif` | Distance to nearest park, garden, or playground | Meters (m) | OpenStreetMap (`leisure`: `park`, `garden`, `playground`) | December 2026 | 30 m |
| `dist_coast` | `yalova_dist_coast_30m.tif` | Distance to nearest coastline (Sea of Marmara) | Meters (m) | OpenStreetMap (`natural=coastline`) | December 2026 | 30 m |

---

## 6. Derived & Local Neighborhood Features (Phase 4 — `regression_dataset_enriched.csv`)

Created locally during modeling (`phase4_train_models.py`) without external API calls, so every raster-derived feature remains computable across the full 30 m Yalova prediction grid and inside the standalone web DSS.

| Column Name | Type | Derivation / Formula | Associated Raster / Base Column | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `ndvi_buf330m` | Float | Moving-window mean (`11 × 11` px = `330 m × 330 m`, `uniform_filter`) | `yalova_ndvi_buf330m_30m.tif` | Surrounding neighborhood greenness |
| `ndbi_buf330m` | Float | Moving-window mean (`11 × 11` px = `330 m × 330 m`) | `yalova_ndbi_buf330m_30m.tif` | Surrounding built-up intensity |
| `viirs_buf330m` | Float | Moving-window mean (`11 × 11` px = `330 m × 330 m`) | `yalova_viirs_buf330m_30m.tif` | Smoothed urban illumination context |
| `builtup_share330m` | Float (`0`–`1`) | Fraction of pixels with ESA WorldCover class `50` in `330 m × 330 m` window | `yalova_builtup_share330m_30m.tif` | Local built-up share around each parcel |
| `kaks_emsal_num` | Float | Parsed numeric value from `kaks_emsal` (`0 < v ≤ 10`; else `NaN`) | `kaks_emsal` | Continuous FAR feature (also used in what-if scenarios) |
| `has_emsal` | Binary (`0`/`1`) | `1` if `kaks_emsal_num` is present, else `0` | `kaks_emsal` | Missingness indicator for zoning detail |
| `gabari_num` | Float | Parsed numeric height (m) from `gabari` (`0 < v ≤ 100`; else `NaN`) | `gabari` | Continuous height limit feature |
| `has_gabari` | Binary (`0`/`1`) | `1` if `gabari_num` is present, else `0` | `gabari` | Missingness indicator for height detail |
| `log_area_m2` | Float | `log1p(area_m2)` | `area_m2` | Reduces skewness in parcel area |
| `log_dist_*` (7 cols) | Float | `log1p(dist_*)` for all 7 OSM distance columns | `dist_*` | Captures diminishing marginal effect of distance |
| `is_imarli` | Binary (`0`/`1`) | `1` if `imar_durumu` ∈ `{Konut, Villa, Ticari, Sanayi, Turizm}` | `imar_durumu` | Flags buildable / zoned land parcels |
| `is_mustakil` | Binary (`0`/`1`) | `1` if `tapu_durumu == "Müstakil Tapulu"` | `tapu_durumu` | Flags individual (independent) title deeds |
| `built_minus_veg` | Float | `ndbi - ndvi` | `ndbi`, `ndvi` | Urban-vs-vegetation contrast index |

---

## 7. ESRI Shapefile Truncated Field Name Mapping (`value_points.shp`)

Because the DBF format restricts attribute names to 10 characters, `value_points.shp` truncates eight column names. Use `value_points.gpkg` or `regression_dataset.csv` for full column names.

| Full Name (`.gpkg` / `.csv`) | Truncated Name (`.shp`) |
| :--- | :--- |
| `ilan_tarihi` | `ilan_tarih` (stored as String) |
| `imar_durumu` | `imar_durum` |
| `tapu_durumu` | `tapu_durum` |
| `dist_city_center` | `dist_city_` |
| `dist_hospitals` | `dist_hospi` |
| `dist_main_roads` | `dist_main_` |
| `dist_public_transport` | `dist_publi` |
| `dist_schools` | `dist_schoo` |

---

## 8. Data Quality & Spatial Autocorrelation Summary

* **Completeness & Uniqueness:** 303 total entries, 303 unique `ilan_no` values (0 duplicates), 303 valid coordinates within Yalova province boundaries.
* **Numeric Normalization:** Raw CSV exports contained locale-specific Arabic thousand/decimal separators (`٬`, `٫`) and the currency symbol (`₺`) in `area_m2`, `price_tl`, and `unit_tl_m2`. These were stripped and parsed to standard `float` values in `run_moran.py` before saving the cleaned `value_points.gpkg` and `regression_dataset.csv`.
* **Missing-Value Handling:** Missing zoning regulations (`Belirtilmemiş`) and any numeric gaps are handled inside the ML pipeline via `SimpleImputer` (`median` for numeric features, `most_frequent` for categorical features) to prevent data leakage across cross-validation folds.
* **Global Spatial Autocorrelation (`log1p(unit_tl_m2)`, KNN `k = 6`, row-standardized):** Global Moran's $I = 0.6062$, simulated $p = 0.0010$, $z = 20.0590$ — confirming strong positive spatial clustering and motivating spatial block cross-validation.