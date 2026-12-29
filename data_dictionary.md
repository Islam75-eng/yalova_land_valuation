# Data Dictionary — RexGeo (`v2.0.0`): Yalova Land Parcel Valuation System

**Product:** `RexGeo` (`v2.0.0`)  
**Official Project Title:** A GIS and ML-Based Land Parcel Valuation System for Decision Support  
**Course & University:** CME434 — Geographic Information Systems, Department of Computer Engineering, Karabük University  
**Group:** `rex`  
**Students:** Eslam Magdi Radi Galal (`2210213613`), Fathi Abdelrahman Abdelrahman Ahmed (`2210213551`)  
**Supervisor:** Dr. Öğr. Üyesi Sohaib K. M. Abujayyab  
**Study Area:** Yalova Province, Türkiye (6 districts: Merkez, Çiftlikköy, Çınarcık, Altınova, Armutlu, Termal; OSM land-only boundary `787.67 km²`; rasterized 30 m grid `788.85 km²` / `876,495` valid cells)  
**Sample Size & Date Window:** `N = 302` audited bare-land listings (`2026-11-21` to `2026-12-28`)  
**Coordinate Reference Systems:** `EPSG:4326` (WGS84, geographic degrees) and `EPSG:32635` (WGS84 / UTM Zone 35N, meters)  
**Public Links:** [GitHub](https://github.com/Islam75-eng/yalova_land_valuation) | [Live Web App](https://yalovalandvaluation-nt2dpvfmcvpw6hqkd4mrns.streamlit.app) | [Zenodo DOI `10.5281/zenodo.25748087`](https://doi.org/10.5281/zenodo.25748087)

This metadata document follows the **GIS Metadata IDLQ Framework**: **I**nventory, **D**ata Definitions, Data **L**ineage, and Data **Q**uality.

---

## 1. Inventory (Repository Files & Privacy Classification)

| Path | Format / CRS | Dimensions / Records | Visibility | Role / Description |
| :--- | :--- | :--- | :--- | :--- |
| `data/raw/value_points_v2.csv` | CSV (`EPSG:4326`) | 302 rows × 14 cols | **Private (`.gitignore`)** | Raw audited manual listing table including `ilan_no`, `url`, and `kimden`. |
| `data/raw/value_points.csv` | CSV (`EPSG:4326`) | 303 rows × 14 cols | **Private (`.gitignore`)** | Frozen `v1.0.0` raw listing table (preserved locally for audit history). |
| `data/rasters_v2_raw/` | GeoTIFF (raw GEE exports) | 12 raw rasters | **Private (`.gitignore`)** | Unclipped raw GEE `v2.1.0` exports prior to grid alignment & masking. |
| `private_report/` | DOCX / MD / CSV / PNG / PDF | Local deliverables | **Private (`.gitignore`)** | Final Report `v2.0.0`, audit logs, ID mappings, and 302-listing private appendix. |
| `backups/` & `cache/` | Local artifacts / OSMnx cache | Local only | **Private (`.gitignore`)** | Excluded from version control and Zenodo releases. |
| `data/processed/public_listings_v2.csv` | CSV (`EPSG:4326`) | 302 rows × 11 cols | **Public** | Anonymized listings (`L001–L302`) for map display, filtering, and Fair-Price Check. Zero `ilan_no`, `url`, `kimden`. |
| `data/processed/regression_dataset_v2.csv` | CSV (`EPSG:4326` + `EPSG:32635`) | 302 rows × 62 cols | **Public (Runtime Required)** | Loaded at runtime by `src/dss_engine_v2.py` (L1125) for anonymized parcel context, OOD/retraining baseline, and SHAP reference. Contains **zero** `ilan_no`, `url`, `kimden`, or `price_tl`. |
| `data/templates/template_upload.csv` | CSV (`EPSG:4326`) | 5 sample rows × 11 cols | **Public** | Ready-to-use `Upload & Retrain` schema template (`U001–U005`); zero private columns required. |
| `data/vectors/yalova_province_osm.geojson` | GeoJSON (`EPSG:4326`) | 1 MultiPolygon/Polygon | **Public** | Land-only Yalova boundary dissolved from 6 official OSM district polygons (`787.67 km²`). |
| `data/vectors/yalova_province_osm_32635.gpkg` | GeoPackage (`EPSG:32635`) | 1 feature (`787.67 km²`) | **Public** | Projected land-only province mask used for raster clipping and area checks. |
| `data/vectors/yalova_districts_osm.gpkg` | GeoPackage (`EPSG:32635`) | 6 features (`ilce_osm`) | **Public** | Official OSM `admin_level=6` district polygons for zonal stats, LODO, and map hovers. |
| `data/rasters_v2/yalova_v2_*.tif` | GeoTIFF (`EPSG:32635`, `float32`, LZW) | 28 aligned layers (17 active) | **Public** | Unified 30 m grid (`1,105 × 2,187`, `876,495` valid land pixels, `nodata=NaN`). 17 layers are sampled at runtime by `RexGeo v2.0.0`. |
| `outputs/v2/rasters/yalova_v2_*.tif` | GeoTIFF (`EPSG:32635`, `float32`, LZW) | 7 output surfaces | **Public** | Full-province 30 m predicted `Konut`/`Tarla` price, Price Index, CQR bounds/ratio, and 5-NN OOD surfaces. |
| `models/v2/` | Joblib + JSON | 3 bundles + 1 metadata JSON | **Public (Frozen)** | Production `CatBoost_Default (Native_CTR1)` model, single-tree bundle, 80% CQR bundle, and `model_metadata_v2.json`. |
| `outputs/v2/*.csv`, `*.json` | CSV / JSON | 17 analytic artifacts | **Public** | Model comparison (18 models), LODO, Moran's I, SHAP, VIF, feature contract, raster audit, and sanity checks. |
| `outputs/v2/figures/*.png` | PNG (300 DPI) | 11 figures & maps | **Public** | Spatial autocorrelation, modeling diagnostics, SHAP plots, and 4 Yalova cartographic maps. |
| `data/rasters/`, `models/`, `dss_utils.py` | Frozen `v1.0.0` artifacts | Legacy baseline | **Public (Frozen)** | Preserved unmodified for `v1.0.0` Zenodo DOI reproducibility. |

> **Privacy & Compliance Notice:** Listings were compiled manually from publicly visible listings on a major Turkish real-estate portal without automated scraping. **No seller names or phone numbers** were ever collected. Private identifiers (`ilan_no`, `url`, `kimden`) are excluded from GitHub and Zenodo and retained strictly in the local Private Report Appendix.

---

## 2. Data Definitions

### 2.1 Cleaned Listing Dataset (`N = 302`, `2026-11-21` to `2026-12-28`)

**District Distribution (`ilce`):** Merkez (`80`), Çiftlikköy (`59`), Çınarcık (`51`), Altınova (`47`), Armutlu (`36`), Termal (`29`).  
**Zoning Distribution (`imar_durumu`):** Konut (`112`), Tarla (`73`), Villa (`55`), Ticari (`21`), Diğer (`15`), Zeytinlik (`11`), Bağ & Bahçe (`10`), Sanayi (`4`), Turizm (`1`).  
**Title Deed Distribution (`tapu_durumu`):** Müstakil Tapulu (`275`), Hisseli Tapu (`23`), Belirtilmemiş (`4`).

| Column | Type | Unit / Domain | Date / Source | Public / Private | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `listing_id` | String | `L001`–`L302` | Derived anonymization key | **Public** | Deterministic anonymized ID; replaces `ilan_no` in all public files. |
| `ilan_no` | String | Numeric portal ID | Manual (`2026-11-21`–`2026-12-28`) | **Private** | Unique identifier (`302/302` unique); stripped from all public artifacts. |
| `url` | String | Full HTTP(S) URL | Manual (`2026-11-21`–`2026-12-28`) | **Private** | Reference link retained only in Private Report Appendix. |
| `kimden` | Categorical | Poster role | Manual (`2026-11-21`–`2026-12-28`) | **Private / Excluded** | Excluded from both public CSVs and all ML features (governance rule). |
| `ilan_tarihi` | Date | `YYYY-MM-DD` | `2026-11-21` to `2026-12-28` | **Public** (`public_listings_v2.csv`) | Listing publication/update date. |
| `ilce` | Categorical | 6 Yalova districts | Manual + OSM PiP check | **Public** (non-predictor) | Excluded from tabular ML predictors to enable honest spatial/LODO evaluation. |
| `imar_durumu` | Categorical | 9 zoning classes | Manual | **Public (Feature)** | Categorical predictor (`Native_CTR1`). |
| `tapu_durumu` | Categorical | `Müstakil Tapulu`, `Hisseli Tapu`, `Belirtilmemiş` | Manual | **Public (Feature)** | Categorical predictor (`Native_CTR1`). |
| `area_m2` | Float | m² | Manual (locale-normalized) | **Public** | Raw parcel area; modeled via `log_area_m2 = log1p(area_m2)`. |
| `price_tl` | Float | Turkish Lira (TL) | Manual (locale-normalized) | **Public** (`public_listings_v2.csv` only) | **Strictly excluded** from `regression_dataset_v2.csv` and ML features to prevent target leakage. |
| `unit_tl_m2` | Float | TL/m² | Derived (`price_tl / area_m2`) | **Public (Target)** | Primary target; modeled as `log_unit_tl_m2 = log1p(unit_tl_m2)`. Max arithmetic diff vs `price_tl / area_m2` is `0.005 TL/m²`. |
| `kaks_emsal` / `kaks_emsal_num` | String / Float | FAR ratio or `NaN` | Manual parsed (`0 < v ≤ 10`) | **Public (Feature)** | Paired with binary indicator `has_emsal`. |
| `gabari` / `gabari_num` | String / Float | Max height (m) or `NaN` | Manual parsed (`0 < v ≤ 100`) | **Public (Feature)** | Paired with binary indicator `has_gabari`. |
| `is_imarli` | Binary (`0`/`1`) | Developable flag | Derived + `Diğer` audit | **Public (Feature)** | `1` for `{Konut, Villa, Ticari, Sanayi, Turizm}` plus **11/15 `Diğer`** listings with verified buildable evidence (`kaks_emsal`, `gabari`, or title evidence); `4/15` remained `0`. |
| `is_mustakil` | Binary (`0`/`1`) | Independent deed flag | Derived (`tapu_durumu`) | **Public (Feature)** | `1` if `tapu_durumu == "Müstakil Tapulu"`. |
| `latitude`, `longitude` | Float | Decimal degrees | Manual pin (`EPSG:4326`) | **Public** (non-predictor) | Validated inside Yalova study area; excluded from ML features. |
| `x`, `y` | Float | Meters (`EPSG:32635`) | Projected from lat/lon | **Public** (non-predictor) | Reserved strictly for Spatial Block CV, Moran's I, and explicit spatial benchmark models. |

### 2.2 All 17 Active Spatial Input Layers (`data/rasters_v2/`, `EPSG:32635`, `30 m`)

Every active raster shares identical grid geometry: shape `(1105, 2187)`, transform `(30.0, 0.0, 650670.0, 0.0, -30.0, 4513350.0)`, `dtype=float32`, `nodata=NaN`, `compress=lzw`, and **`876,495` valid pixels** (`0` mask discrepancies).

| # | Model Feature | GeoTIFF File (`data/rasters_v2/`) | Transform | Unit / Range | Source Dataset | Collection / Imagery Dates | Native → Grid |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `ndvi_buf330m` | `yalova_v2_ndvi_buf330m_30m.tif` | None | Index (`−1` to `+1`) | `COPERNICUS/S2_SR_HARMONIZED` + Cloud Score+ (11×11 px NaN-aware focal mean) | Jun–Oct 2026 | 10 m → 30 m |
| 2 | `ndbi_buf330m` | `yalova_v2_ndbi_buf330m_30m.tif` | None | Index (`−1` to `+1`) | `COPERNICUS/S2_SR_HARMONIZED` + Cloud Score+ (11×11 px NaN-aware focal mean) | Jun–Oct 2026 | 10/20 m → 30 m |
| 3 | `mndwi` | `yalova_v2_mndwi_30m.tif` | None | Index (`−1` to `+1`) | `COPERNICUS/S2_SR_HARMONIZED` + Cloud Score+ (`(B3−B11)/(B3+B11)`) | Jun–Oct 2026 | 10/20 m → 30 m |
| 4 | `log_viirs_buf330m` | `yalova_v2_viirs_buf330m_30m.tif` | `log1p` | $\text{nW}\cdot\text{cm}^{-2}\cdot\text{sr}^{-1}$ | `NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG` (bilinear resample + 330 m focal mean) | 2025–2026 | ~500 m → 30 m |
| 5 | `elevation` | `yalova_v2_elevation_30m.tif` | None | Meters (m) | `USGS/SRTMGL1_003` (DEM) | Static DEM | 30 m → 30 m |
| 6 | `slope` | `yalova_v2_slope_30m.tif` | None | Degrees (°) | `ee.Terrain.slope` from `USGS/SRTMGL1_003` | Static DEM | 30 m → 30 m |
| 7 | `builtup_share330m` | `yalova_v2_builtup_share330m_30m.tif` | None | Fraction (`0`–`1`) | ESA WorldCover `v200` built-up fraction (11×11 px NaN-aware focal mean) | 2021 product | 10 m → 30 m |
| 8 | `builtup_prob2026` | `yalova_v2_builtup_prob2026_30m.tif` | None | Probability (`0`–`1`) | Google Dynamic World V1 `built` probability composite | 2026 | 10 m → 30 m |
| 9 | `landcover` | `yalova_v2_landcover_30m.tif` | Categorical | ESA class code | `ESA/WorldCover/v200` (`10, 20, 30, 40, 50, 60, 80, 90`; nearest-neighbor) | 2021 product | 10 m → 30 m |
| 10 | `log_dist_city_center` | `yalova_v2_dist_city_center_30m.tif` | `log1p` | Meters (m) | Local EDT to Yalova Merkez (`40.6549°N, 29.2842°E`), +5 km padded | Dec 2026 | Vector → 30 m |
| 11 | `log_dist_main_roads` | `yalova_v2_dist_main_roads_30m.tif` | `log1p` | Meters (m) | OSM `highway={motorway, trunk, primary, secondary}`, +5 km padded EDT | Dec 2026 | Vector → 30 m |
| 12 | `log_dist_public_transport` | `yalova_v2_dist_public_transport_30m.tif` | `log1p` | Meters (m) | OSM `highway=bus_stop`, `public_transport=platform`, `amenity=bus_station`, +5 km padded | Dec 2026 | Vector → 30 m |
| 13 | `log_dist_schools` | `yalova_v2_dist_schools_30m.tif` | `log1p` | Meters (m) | OSM `amenity=school`, +5 km padded EDT | Dec 2026 | Vector → 30 m |
| 14 | `log_dist_hospitals` | `yalova_v2_dist_hospitals_30m.tif` | `log1p` | Meters (m) | OSM `amenity/healthcare={hospital, clinic, centre}`, +5 km padded EDT | Dec 2026 | Vector → 30 m |
| 15 | `log_dist_parks` | `yalova_v2_dist_parks_30m.tif` | `log1p` | Meters (m) | OSM `leisure={park, garden, playground}`, +5 km padded EDT | Dec 2026 | Vector → 30 m |
| 16 | `log_dist_coast` | `yalova_v2_dist_coast_30m.tif` | `log1p` | Meters (m) | OSM `natural=coastline`, +5 km padded EDT | Dec 2026 | Vector → 30 m |
| 17 | `log_commercial_density_500m` | `yalova_v2_commercial_density_500m_30m.tif` | `log1p` | POI count / 500 m disk | OSM `shop`, commercial `amenity`/`landuse` via FFT circular disk (`r = 17 px`), +5 km padded | Dec 2026 | Vector → 30 m |

*Note:* `data/rasters_v2/` also stores **11 additional aligned diagnostic/candidate GeoTIFFs** (`28` total) generated during Step 2 ablation and feature selection: `ndvi`, `ndbi`, `viirs`, `builtup_frac30m`, `tree_frac30m`, `crop_frac30m`, `water_frac30m`, `dist_sea`, `dist_ferry_terminal`, `dist_highway_primary`, and `dist_commercial_poi`. All 11 are verified aligned with `0` NaNs on `N=302` listings but excluded from the locked 26-feature production contract.

### 2.3 Locked 26-Feature Production Contract (`S5_Greedy_Forward_From_Tier1`)

Source: [`outputs/v2/selected_features_v2.json`](outputs/v2/selected_features_v2.json) and [`outputs/v2/feature_vif_clean_v2.csv`](outputs/v2/feature_vif_clean_v2.csv).  
**Max VIF (23 numeric features):** **`20.37`** (`ndvi_buf330m`; Tier-1 core max VIF `20.36`). Higher-VIF candidate set `S4_Core_plus_WinnersOnly` (`max_vif = 55.72`) was rejected by the `< 30.0` VIF cap.

- **Numeric Features (23):** `ndvi_buf330m` (VIF `20.37`), `ndbi_buf330m` (`13.04`), `builtup_share330m` (`4.68`), `log_viirs_buf330m` (`4.47`), `builtup_prob2026` (`2.88`), `log_dist_public_transport` (`2.86`), `log_dist_city_center` (`2.83`), `log_dist_coast` (`2.79`), `log_dist_parks` (`2.78`), `is_imarli` (`2.72`), `elevation` (`2.70`), `log_dist_schools` (`2.52`), `log_dist_hospitals` (`2.38`), `log_area_m2` (`2.34`), `has_emsal` (`2.13`), `mndwi` (`2.07`), `log_commercial_density_500m` (`1.88`, Tier-2 greedy winner), `has_gabari` (`1.83`), `slope` (`1.62`), `kaks_emsal_num` (`1.40`), `log_dist_main_roads` (`1.40`), `gabari_num` (`1.36`), `is_mustakil` (`1.09`).
- **Categorical Features (3):** `imar_durumu`, `tapu_durumu`, `landcover` (native CatBoost ordered target statistics with `max_ctr_complexity=1`).
- **Explicitly Excluded Columns & Reasons:**
  - *Coordinates & spatial IDs:* `x`, `y` (reserved strictly for Spatial Block CV, Moran's I, and explicit spatial models), `latitude`, `longitude`, `ilce`, `listing_id`.
  - *Private / leakage columns:* `ilan_no`, `url`, `kimden`, `price_tl`.
  - *Redundant / collinear copies:* raw non-log copies (`area_m2`, `viirs`, `viirs_buf330m`, `dist_*`, `commercial_density_500m`), `log_viirs` (`r = 0.9997` with `log_viirs_buf330m`), `dist_sea` & `log_dist_sea` (`r = 0.9988` with `dist_coast`), `built_minus_veg` & `built_minus_veg_buf330m` (exact linear combos, `VIF = ∞`).
  - *Dropped Tier-2 candidates (failed Pass A or greedy RMSE gain):* `builtup_frac30m`, `tree_frac30m`, `crop_frac30m`, `water_frac30m`, `log_dist_ferry_terminal`, `log_dist_highway_primary`, `log_dist_commercial_poi`, `ndvi`, `ndbi`.

### 2.4 Phase 4 Output 30 m GeoTIFFs (`outputs/v2/rasters/`, `EPSG:32635`, `float32`, LZW)

All 7 rasters have shape `(1105, 2187)`, **`876,495` valid pixels** (`788.85 km²`), `nodata=NaN`, and evaluate a standardized `575 m²`, `Müstakil Tapulu` reference parcel (`Konut` primary; `Tarla` counterfactual) with global Duan smearing `1.017994` (`outputs/v2/phase4_raster_audit_v2.json`).

| File (`outputs/v2/rasters/`) | Description | Unit | Min | Q1 | Median | Q3 | P95 | Max | Mean | Size (MB) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yalova_v2_predicted_price_konut_30m.tif` | Predicted `Konut` 575 m² | TL/m² | 1,960.4 | 4,576.1 | **6,264.7** | 8,355.3 | 15,532.4 | 24,660.7 | 7,166.6 | 3.195 |
| `yalova_v2_price_index_konut_30m.tif` | Price Index (`Konut`, Median = 100) | Index | 31.3 | 73.0 | **100.0** | 133.4 | 247.9 | 393.6 | 114.4 | 3.197 |
| `yalova_v2_predicted_price_tarla_30m.tif` | Predicted `Tarla` 575 m² (counterfactual) | TL/m² | 815.9 | 1,930.4 | **2,707.3** | 3,939.9 | 9,151.2 | 15,264.9 | 3,483.0 | 3.242 |
| `yalova_v2_cqr_p10_30m.tif` | 80% CQR Lower Bound (P10) | TL/m² | 663.2 | 1,277.4 | **1,926.5** | 3,886.4 | 7,821.7 | 9,647.3 | 2,885.6 | 3.011 |
| `yalova_v2_cqr_p90_30m.tif` | 80% CQR Upper Bound (P90) | TL/m² | 6,848.9 | 8,283.9 | **10,381.6** | 13,285.3 | 24,924.2 | 38,516.9 | 12,021.9 | 2.828 |
| `yalova_v2_cqr_uncertainty_ratio_30m.tif` | Relative Uncertainty (`P90 / P10`) | Ratio | 1.71 | 3.40 | **5.17** | 7.41 | 9.71 | 13.02 | 5.51 | 3.155 |
| `yalova_v2_ood_distance_30m.tif` | Mean 5-NN Distance (std. 23-feat) | Std. dist. | 1.28 | 3.02 | **3.60** | 4.09 | 5.03 | 9.80 | 3.60 | 3.274 |

*Note:* The `Konut / Tarla` zoning premium ratio is computed dynamically as `pred_konut_tl / pred_tarla_tl` (min `1.39`, Q1 `2.08`, median **`2.28`**, Q3 `2.40`, P95 `2.52`, max `2.72`, `100.0%` > 1.0).

---

## 3. Data Lineage

1. **Raw Collection & Bare-Land Audit (`v1.0.0 → v2.0.0`):** `303` raw listings audited manually (`−12` removed: 8 non-bare/anomalous ads, 1 cross-zoning duplicate, 2 closed sea pins, 1 replaced sea pin; `+11` added verified bare-land/commercial listings; `19` coastal pins corrected) → **`N = 302`** verified records (`data/raw/value_points_v2.csv`).
2. **Official Boundary Construction (`scripts/step2_fetch_yalova_boundary.py`):** Fetched all 6 OSM `admin_level=6` district polygons and dissolved them into the land-only Yalova boundary (`787.67 km²`), excluding maritime territorial waters from the raw OSM `admin_level=4` polygon.
3. **GEE `v2.1.0` & OSM Raster Stack (`scripts/step2_build_rasters_v2.py`, `scripts/make_osm_rasters_v2.py`):** Aligned 12 GEE exports + `dist_sea` onto the unified `EPSG:32635` 30 m grid (`30 m` coastal buffer, excludes sea pixels `water_frac > 0.5 & elevation <= 2.0` and `water_frac >= 0.95`), then generated +5 km padded OSM distance layers, 500 m commercial density, and NaN-aware 330 m buffers (**28 aligned GeoTIFFs**).
4. **Dataset Construction & Anonymization (`scripts/step2c_build_dataset_v2.py`):** Sampled all 28 rasters (`302 × 28 = 8,456` cells, `0` NaNs), normalized locale numbers, audited `Diğer → is_imarli` (`11/15` refined), excluded `kimden`/`ilan_no`/`url`, and exported anonymized `public_listings_v2.csv` and `regression_dataset_v2.csv`.
5. **Spatial Audit & Feature Selection (`scripts/step2c_spatial_audit_and_ablation_v2.py`, `scripts/step2d_feature_selection_v2.py`):** Computed Moran's I / LISA, ran ablations (`dist_coast` beat `dist_sea`; dropping `x, y` improved generalization), and locked the 26-feature contract (`max_vif = 20.37`).
6. **Modeling, Uncertainty & Mapping (`scripts/phase3_train_models_v2.py`, `scripts/phase4_generate_maps_v2.py`):** Trained 18 models across 4 CV protocols, selected `CatBoost_Default (Native_CTR1)`, calibrated 80% CQR (`54.64% → 83.44%`), fit 5-NN OOD thresholds, verified SHAP additivity (`max abs err = 3.55e-15`), and exported all 7 full-province 30 m GeoTIFFs.
7. **Deployment & Release Audit (`app.py`, `src/dss_engine_v2.py`, `scripts/phase6_release_audit_v2.py`):** Standalone offline DSS serving windowed reads, privacy-safe exports, and session-only retraining, verified by automated privacy/security/size checks.

---

## 4. Data Quality Summary

| Quality Dimension | Result | Evidence |
| :--- | :--- | :--- |
| **Completeness & Uniqueness** | `302/302` unique `ilan_no`, `302/302` valid dates (`2026-11-21`–`2026-12-28`), `302/302` valid coordinates, `0/8,456` raster NaNs | `private_report/audit_v2/audit_summary_v2.json`, `outputs/v2/feature_schema_v2.json` |
| **Arithmetic Consistency** | `302/302` rows match `price_tl / area_m2` within max diff `0.005 TL/m²` (tol `1.0 TL/m²`) | `audit_summary_v2.json` |
| **Positional Accuracy** | `301/302` inside OSM land polygon; `1` elevated coastal cliff parcel (`11.08 m` outside polygon) preserved by refined 30 m land mask; `25/25` old GAUL-clipped parcels recovered (`22` Armutlu, `3` Merkez); `4` border-district PiP differences logged | `audit_summary_v2.json` |
| **Spatial Alignment** | `28/28` input rasters & `7/7` output rasters share identical `EPSG:32635`, `(1105, 2187)` shape, transform, and `876,495`-pixel valid mask (`0` diff pixels) | `phase4_raster_audit_v2.json` |
| **Unseen Landcover Check** | Unseen raster codes `60` (0.58%) and `90` (0.06%) total `0.64%` of province pixels; max prediction shift vs seen-code median is `4.59%` (all finite, `P10 < P90`) | `phase3_sanity_check_v2.json` |
| **Spatial Autocorrelation** | Raw `log1p(unit_tl_m2)` Moran's `I = 0.6887` (`z = 22.7281`, `p = 0.001`, `k=6`); `k=4: 0.6952`, `k=8: 0.6602`; LISA `HH=60, LL=56, HL=2, LH=3, ns=181`; `CatBoost_Default` residual `I = 0.1896` (`−72.47%`) | `spatial_autocorrelation_v2.json`, `residual_moran_v2.csv` |
| **Leakage & Privacy Controls** | `price_tl` excluded from modeling & `regression_dataset_v2.csv`; `ilan_no`, `url`, `kimden` stripped from all public artifacts; imputation & smearing fitted inside CV folds | `scripts/phase6_release_audit_v2.py` |
