# RexGeo (`v2.0.0`) — A GIS and ML-Based Land Parcel Valuation System for Decision Support

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25748087.svg)](https://doi.org/10.5281/zenodo.25748087)
[![Live App](https://img.shields.io/badge/Streamlit-Live_Web_GIS_DSS-0D9488?logo=streamlit&logoColor=white)](https://yalovalandvaluation-nt2dpvfmcvpw6hqkd4mrns.streamlit.app)
[![Release](https://img.shields.io/badge/Release-v2.0.0-0B192C)](https://github.com/Islam75-eng/yalova_land_valuation/releases/tag/v2.0.0)
[![CRS](https://img.shields.io/badge/CRS-EPSG%3A32635_(30_m)-1E3A5F)](data_dictionary.md)

- **Course & University:** CME434 — Geographic Information Systems, Department of Computer Engineering, Karabük University
- **Group:** `rex`
- **Students:**
  - Eslam Magdi Radi Galal (`2210213613`)
  - Fathi Abdelrahman Abdelrahman Ahmed (`2210213551`)
- **Supervisor:** Dr. Öğr. Üyesi Sohaib K. M. Abujayyab
- **Study Area:** Yalova Province, Türkiye (6 districts: Merkez, Çiftlikköy, Çınarcık, Altınova, Armutlu, Termal; 30 m grid, `EPSG:32635`)
- **Submission Date:** December 2026
- **GitHub Repository:** [https://github.com/Islam75-eng/yalova_land_valuation](https://github.com/Islam75-eng/yalova_land_valuation)
- **Live Hosted Web App (Streamlit):** [https://yalovalandvaluation-nt2dpvfmcvpw6hqkd4mrns.streamlit.app](https://yalovalandvaluation-nt2dpvfmcvpw6hqkd4mrns.streamlit.app)
- **Zenodo Archive (`v2.0.0` DOI):** `10.5281/zenodo.25748087` — [https://doi.org/10.5281/zenodo.25748087](https://doi.org/10.5281/zenodo.25748087) *(All-versions Concept DOI: [`10.5281/zenodo.25463670`](https://doi.org/10.5281/zenodo.25463670); legacy `v1.0.0`: [`10.5281/zenodo.25463671`](https://doi.org/10.5281/zenodo.25463671))*

---

## What's New in `v2.0.0`

**RexGeo `v2.0.0`** upgrades every layer of the pipeline—data governance, boundary accuracy, remote-sensing feature stack, spatial validation, uncertainty quantification, and the interactive Decision Support System:

- **Audited Bare-Land Dataset (`N = 302`):** Cleaned manually collected public real-estate listings (`2026-11-21` to `2026-12-28`) to remove non-bare/anomalous ads, cross-zoning duplicates, and sea-pin errors while refining `Diğer → is_imarli` (`11/15` refined) and strictly excluding `kimden`, `ilan_no`, and `url` from modeling and public releases.
- **High-Resolution OSM Land-Only Boundary (`787.67 km²`):** Dissolved the 6 official OSM `admin_level=6` district polygons to eliminate maritime territorial water artifacts and recover all `25/25` coastal parcels in Armutlu (`22`) and Merkez (`3`) previously clipped by the legacy FAO/GAUL mask.
- **GEE `v2.1.0` + Expanded OSM Feature Stack (28 Aligned 30 m Rasters, 17 Active in Model):** Integrated Sentinel-2 Cloud Score+ composites (Jun–Oct 2026), Dynamic World `builtup_prob2026`, bilinear NOAA VIIRS nighttime lights, USGS SRTM DEM/slope, ESA WorldCover `v200`, `+5 km` padded OSM accessibility distances, `500 m` commercial POI density, and NaN-aware `330 m` buffers—achieving **0 NaNs across `302 × 28 = 8,456` raster lookups**.
- **Principled Feature Selection (`S5_Greedy_Forward_From_Tier1`):** Removed raw duplicate transforms, `dist_sea` redundancy, and explicit `(x, y)` coordinates from tabular predictors; locked **26 features** (23 numeric + 3 categorical; `max_vif = 20.37`).
- **Winning Model — `CatBoost_Default (Native_CTR1)`:** Evaluated 18 models across 4 cross-validation protocols (`P1` Spatial Block, `P2` 1,500 m Buffer, `P3` Leave-One-District-Out, `P4` Random). `CatBoost Native_CTR1` (`max_ctr_complexity=1`) achieved the best spatial generalization and lowest residual spatial autocorrelation (**−72.47%**).
- **Calibrated Uncertainty & Applicability Domain:** Added **80% Conformalized Quantile Regression (CQR)** intervals (`54.64% → 83.44%` empirical OOF coverage) and **5-NN Out-of-Distribution (OOD)** distance tiers (`93.12%` In-Domain across Yalova).
- **Zoning Premium Surface:** Generated paired 30 m `Konut` and `Tarla` counterfactual surfaces (`575 m²`, `Müstakil Tapulu`), mapping a province-wide median **`×2.28`** (`2.277`) zoning premium.
- **RexGeo Executive Web GIS DSS (8 Pages):** Rebuilt `app.py` on a low-RAM windowed GeoTIFF backend (`src/dss_engine_v2.py`) with keyless Esri/OSM basemaps, offline vector fallback, local TreeSHAP decomposition, and session-only `Upload & Retrain` candidate staging.

---

## Apples-to-Apples Benchmark (`v1.0.0` vs `v2.0.0`, `n = 302`)

Source: [`outputs/v2/phase3_sanity_check_v2.json`](outputs/v2/phase3_sanity_check_v2.json) and [`outputs/v2/model_comparison_v2.csv`](outputs/v2/model_comparison_v2.csv). Target modeled as `log1p(unit_tl_m2)` with bounded Duan smearing back-transformation (`v2.0.0` global factor: `1.017994`; P1 fold mean: `1.01607`).

| Metric (Spatial Block CV, `n = 302`) | `v1.0.0` (LightGBM) | `v2.0.0` (`CatBoost Native_CTR1`) | Change (`v2 − v1`) | Relative Change |
| :--- | :---: | :---: | :---: | :---: |
| **`R²_log`** | `0.6265` | **`0.7740`** | **`+0.1475`** | **`+23.54%`** |
| **`RMSE_log`** | — | **`0.4706`** | — | — |
| **`R²_TL`** | `0.3402` | **`0.5387`** | **`+0.1985`** | **`+58.35%`** |
| **`RMSE_TL` (TL/m²)** | `5,562.0` | **`4,824.2`** | **`−737.8`** | **`−13.26%`** |
| **`MAE_TL` (TL/m²)** | `3,625.9` | **`3,057.5`** | **`−568.4`** | **`−15.68%`** |
| **`MedAE_TL` (TL/m²)** | — | **`1,713.1`** | — | — |
| **`MAPE` (%)** | `50.64%` | **`39.97%`** | **`−10.67 pp`** | **`−21.07%`** |
| **`WAPE` (%)** | — | **`30.90%`** | — | — |
| **Residual Moran's I** (`k=6`) | — | **`0.1896`** *(from raw `0.6887`)* | **`−0.4991`** | **`−72.47%`** |

### Multi-Protocol Spatial Validation (`CatBoost_Default`, `v2.0.0`)

| Protocol | Description | `R²_log` | `RMSE_log` | `R²_TL` | `RMSE_TL` (TL/m²) | `MAE_TL` (TL/m²) | `MedAE_TL` (TL/m²) | `MAPE` (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P1` Spatial Block** | 5-fold KMeans spatial blocks (`GroupKFold`) | **0.7740** | **0.4706** | **0.5387** | **4,824.2** | **3,057.5** | **1,713.1** | **39.97%** |
| **`P2` Buffer 1,500 m** | Spatial block CV dropping train pts ≤ 1,500 m | 0.7680 | 0.4767 | 0.5207 | 4,917.3 | 3,105.4 | 1,676.9 | 40.06% |
| **`P3` LODO** | 6-fold Leave-One-District-Out | 0.7564 | 0.4886 | 0.4898 | 5,073.4 | 3,267.8 | 1,774.7 | 42.18% |
| **`P4` Random CV** | Non-spatial 5-fold CV *(optimistic ref.)* | 0.8079 | 0.4338 | 0.5940 | 4,525.7 | 2,815.1 | 1,574.8 | 36.59% |

- **Spatial Over-optimism Gap `ΔR² (P4 − P1)`:** **`0.0339`** (`0.8079 − 0.7740`), confirming that engineered spatial context features leave minimal leakage between random and spatial block splits.
- **Global Spatial Autocorrelation (`outputs/v2/spatial_autocorrelation_v2.json`):** Raw `log1p(unit_tl_m2)` Moran's `I = 0.6887` (`z = 22.7281`, `p = 0.001`, `k = 6`, 999 permutations; `v1.0.0` was `0.6062`). Residual Moran's I drops to **`0.1896`** (`−72.47%`) for `CatBoost_Default`.

---

## CQR Uncertainty, OOD Applicability & 30 m Mapping Summary

Source: [`outputs/v2/phase4_raster_audit_v2.json`](outputs/v2/phase4_raster_audit_v2.json), [`models/v2/model_metadata_v2.json`](models/v2/model_metadata_v2.json), and [`outputs/v2/district_zonal_stats_v2.csv`](outputs/v2/district_zonal_stats_v2.csv).

- **Valid Raster Footprint:** **`876,495` valid 30 m land cells** (`788.85 km²`, shape `1,105 × 2,187`, `EPSG:32635`, `float32`, LZW, 0 mask discrepancies across all 17 input rasters).
- **80% CQR Calibration:** Improved empirical OOF coverage from **`54.64%`** (uncalibrated) to **`83.44%`** (global `q_hat = 0.2497`; fold mean `0.2688 ± 0.0556`), with `100.0%` OOF (`302/302`) and **`99.9994%`** raster point-in-interval parity (`876,490 / 876,495` cells).
- **5-NN OOD Applicability Domain:** Standardized 23-feature distance thresholds `P95 = 4.8341` and `P99 = 6.1811`. Across Yalova: **`93.12%` In-Domain** (`816,205` px), **`6.69%` Moderate OOD** (`58,644` px), and **`0.19%` High OOD** (`1,646` px), concentrated in forested upland interiors.
- **Zoning Premium (`Konut / Tarla`, `575 m²`, `Müstakil Tapulu`):** Province-wide median `Konut` = **`6,264.7 TL/m²`** vs `Tarla` = **`2,707.3 TL/m²`**, giving a median **`×2.28`** (`2.277`) zoning premium (`100.0%` of valid cells > 1.0).

### Per-District 30 m Zonal Statistics (`outputs/v2/district_zonal_stats_v2.csv`)

| District | Area (km²) | Valid 30 m Cells | `Konut` Median (TL/m²) | `Konut` Mean (TL/m²) | `Konut` P90 (TL/m²) | Median Index | % Area > Index 150 | `Tarla` Median (TL/m²) | Zoning Premium | CQR P90/P10 Median | In-Domain (%) | Mod/High OOD (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Merkez** | 148.82 | 165,355 | 5,668.9 | 7,384.2 | 13,983.5 | 90.49 | 23.71% | 2,414.8 | ×2.31 | 3.94 | 97.05% | 2.96% |
| **Çiftlikköy** | 143.17 | 159,075 | 5,634.2 | 7,209.3 | 13,096.8 | 89.93 | 22.67% | 2,382.9 | ×2.31 | 3.96 | 98.04% | 1.96% |
| **Çınarcık** | 161.86 | 179,846 | 6,841.1 | 7,051.3 | 11,255.3 | 109.20 | 18.66% | 2,875.0 | ×2.34 | 6.21 | 84.74% | 15.27% |
| **Altınova** | 110.51 | 122,792 | 6,249.9 | 8,361.3 | 16,755.9 | 99.76 | 33.76% | 2,837.3 | ×2.13 | 3.95 | 98.17% | 1.82% |
| **Armutlu** | 171.34 | 190,378 | 6,869.6 | 6,681.3 | 9,037.5 | 109.66 | 8.28% | 3,009.9 | ×2.23 | 7.33 | 91.74% | 8.27% |
| **Termal** | 48.26 | 53,623 | 5,187.9 | 5,920.5 | 8,884.0 | 82.81 | 7.82% | 2,184.4 | ×2.31 | 4.65 | 90.84% | 9.15% |
| **All Yalova** | **788.85** | **876,495** | **6,264.7** | **7,166.6** | **12,762.5** | **100.00** | **19.49%** | **2,707.3** | **×2.28** | **5.17** | **93.12%** | **6.88%** |

---

## Key Visual Previews

| Predicted `Konut` Price (30 m, TL/m²) | Relative Price Index (`Median = 100`) |
| :---: | :---: |
| ![Yalova v2 Predicted Price Map](outputs/v2/figures/yalova_v2_predicted_price_map.png) | ![Yalova v2 Price Index Map](outputs/v2/figures/yalova_v2_price_index_map.png) |

| 80% CQR Uncertainty & 5-NN OOD Applicability | Global TreeSHAP Summary (`v2.0.0`) |
| :---: | :---: |
| ![Yalova v2 Uncertainty and OOD Map](outputs/v2/figures/yalova_v2_uncertainty_ood_map.png) | ![Yalova v2 SHAP Summary](outputs/v2/figures/shap_summary_v2.png) |

---

## RexGeo Web GIS DSS (8 Pages) & 100% Offline Architecture

[`app.py`](app.py) powered by [`src/dss_engine_v2.py`](src/dss_engine_v2.py) delivers 8 executive pages:

1. **Overview** — Branded hero with real Yalova SVG geometry, key KPIs, workflow summary, and quick-launch navigation cards.
2. **Interactive Map** — Click anywhere in Yalova or select an anonymized listing (`L001–L302`) for instant windowed GeoTIFF sampling across all 17 active 30 m rasters, predicted `TL/m²`, 80% CQR range, OOD tier, zoning premium, and local TreeSHAP drivers.
3. **Fair-Price Check (`±15%` + 80% CQR + Local TreeSHAP)** — Classifies asking prices as `Underpriced (< −15%)`, `Fair (−15% to +15%)`, or `Overpriced (> +15%)` alongside calibrated `[P10, P90]` bounds and local attribution.
4. **Search & Filter** — Multi-criteria filtering by budget, parcel area, district, zoning, Fair-Price class, and 80% CQR status with best-value ranking and privacy-safe CSV/GeoJSON exports.
5. **What-If Simulator** — Offline counterfactual modeling for zoning (`Konut`/`Tarla`/etc.), title deed, area, FAR (`kaks_emsal`), height (`gabari`), and hypothetical new transit station / park / road shocks.
6. **30 m Spatial Maps** — Interactive WGS84 overlays for predicted `Konut` price, Price Index (`Median = 100`), CQR relative uncertainty (`P90/P10`), 5-NN OOD distance, and `Konut / Tarla` zoning premium, plus per-district zonal analytics.
7. **Diagnostics** — Embedded `v1.0.0` vs `v2.0.0` apples-to-apples benchmark, 18-model multi-protocol CV table, Residual Moran's I reduction, Leave-One-District-Out (LODO) chart, and global TreeSHAP importance.
8. **Upload & Retrain (Candidate Staging)** — Upload new CSV/GeoJSON matching [`data/templates/template_upload.csv`](data/templates/template_upload.csv), validate schema & Yalova bounds, strip private columns automatically, sample all 17 local rasters offline, and benchmark a session-only retrained CatBoost candidate without overwriting frozen `models/v2/` artifacts.

- **100% Standalone Offline Backend:** Windowed single-pixel GeoTIFF reads (`rasterio.windows.Window`), local `CatBoost` + CQR + `TreeExplainer` inference, and offline vector fallback when basemap tiles are disabled—**zero runtime external API calls** (no GEE, Google Maps, or Overpass APIs). Optional online basemaps use keyless Esri Light Gray / World Imagery and OpenStreetMap tiles.
- **Non-Causal Caveat & Appraisal Disclaimer:** SHAP attributions and What-If simulations reflect **associational model sensitivity**, not causal market effects. All outputs are indicative decision support only and do **not** constitute an official licensed real-estate appraisal.

---

## Privacy & Open-Science Governance

- **Strictly Excluded from GitHub & Zenodo (`.gitignore`):** `data/raw/`, `data/rasters_v2_raw/`, `private_report/`, `backups/`, `cache/`, and legacy private v1 files (`oof_predictions_private.csv`, `value_points.*`, `regression_dataset.csv`, `regression_dataset_enriched.csv`).
- **No Source Identifiers Published:** Raw listing IDs (`ilan_no`), portal URLs (`url`), and poster roles (`kimden`) are excluded from public datasets, public documentation, and all trained ML features; they are preserved exclusively in the **Private Report Appendix** for academic verification.
- **Anonymized Runtime Data:** Only anonymized records (`L001–L302`) are published in [`data/processed/public_listings_v2.csv`](data/processed/public_listings_v2.csv) and [`data/processed/regression_dataset_v2.csv`](data/processed/regression_dataset_v2.csv) (zero `ilan_no`, `url`, `kimden`, or `price_tl`).

---

## Repository Structure

```text
yalova_land_valuation/
├── app.py                              # RexGeo v2.0.0 Streamlit Web GIS DSS (8 pages)
├── src/
│   ├── dss_engine_v2.py                # Standalone offline raster sampler, CQR/OOD, SHAP, What-If & retrain engine
│   └── model_wrappers_v2.py            # Pickled CatBoost Native_CTR1 & model wrapper definitions
├── models/v2/                          # Frozen v2.0.0 CatBoost, CQR bundle & metadata JSON
├── data/
│   ├── processed/
│   │   ├── public_listings_v2.csv      # Anonymized v2.0.0 listings (L001–L302)
│   │   └── regression_dataset_v2.csv   # Runtime anonymized modeling features (0 private cols, 0 price_tl)
│   ├── rasters_v2/                     # 28 aligned 30 m GeoTIFFs (EPSG:32635; 17 active in model)
│   ├── vectors/                        # OSM land-only Yalova province & 6-district polygons
│   └── templates/template_upload.csv   # Ready-to-use Upload & Retrain test template
├── outputs/v2/
│   ├── rasters/                        # 7 Phase 4 output 30 m GeoTIFFs (Konut, Tarla, Index, CQR, OOD)
│   ├── figures/                        # 11 publication-grade 300-DPI figures & maps
│   └── *.csv, *.json                   # Model benchmarks, LODO, Moran's I, SHAP, feature contract & audits
├── scripts/                            # Reproducible v2.0.0 pipeline scripts (boundary → audit)
├── data_dictionary.md                  # Authoritative v2.0.0 GIS Metadata (IDLQ framework)
├── requirements.txt                    # Cross-platform Python dependencies (Streamlit Cloud ready)
└── dss_utils.py, models/, data/rasters/ # Frozen legacy v1.0.0 artifacts (preserved for DOI reproducibility)
```

---

## Local Reproduction Steps

### 1. Run the RexGeo Web GIS DSS Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

### 2. Full `v2.0.0` Pipeline Script Sequence

*(Data acquisition scripts referencing `data/raw/` require the private local CSV; all downstream scripts run against anonymized artifacts.)*

1. `scripts/step2_fetch_yalova_boundary.py` — Fetch & dissolve 6 OSM district boundaries (`787.67 km²`).
2. `scripts/step2_audit_v2_data.py` — Automated schema, coordinate, duplicate, and boundary audit.
3. `scripts/step2_build_rasters_v2.py` — Align 12 GEE `v2.1.0` exports + `dist_sea` onto unified 30 m grid.
4. `scripts/make_osm_rasters_v2.py` — Generate +5 km padded OSM accessibility, commercial density, and 330 m buffers (28 total GeoTIFFs).
5. `scripts/step2c_build_dataset_v2.py` — Sample all 28 rasters (`0` NaNs), refine `Diğer → is_imarli`, export anonymized CSVs.
6. `scripts/step2c_spatial_audit_and_ablation_v2.py` — Moran's I, LISA clusters, and ablation suite.
7. `scripts/step2d_feature_selection_v2.py` — VIF pruning & locked 26-feature contract (`selected_features_v2.json`).
8. `scripts/phase3_train_models_v2.py` — 18-model multi-protocol CV, CQR calibration, 5-NN OOD, SHAP & diagnostics.
9. `scripts/phase3_pre_phase4_sanity_check.py` — Apples-to-apples `v1.0.0` vs `v2.0.0`, landcover & CQR parity audit.
10. `scripts/phase4_generate_maps_v2.py` — Generate 7 full-province 30 m GeoTIFFs, district zonal stats & 4 cartographic maps.
11. `scripts/phase5_smoke_test_dss_v2.py` — End-to-end DSS backend & UI smoke tests.
12. `scripts/phase6_release_audit_v2.py` — Automated privacy, security, template, `.gitignore` & file-size release audit.
