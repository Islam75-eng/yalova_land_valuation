# A GIS and ML-Based Land Parcel Valuation System for Decision Support

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25463671.svg)](https://doi.org/10.5281/zenodo.25463671)

- **Course:** CME434 — Geographic Information Systems, Department of Computer Engineering, Karabük University
- **Group:** `rex`
- **Students:**
  - Eslam Magdi Radi Galal (`2210213613`)
  - Fathi (`2210213551`)
- **Supervisor:** Dr. Öğr. Üyesi Sohaib K. M. Abujayyab
- **Study Area:** Yalova Province, Türkiye (6 districts: Merkez, Çiftlikköy, Çınarcık, Altınova, Armutlu, Termal; 30 m grid, `EPSG:32635`)
- **Submission Date:** December 2026
- **GitHub Repository:** [https://github.com/Islam75-eng/yalova_land_valuation](https://github.com/Islam75-eng/yalova_land_valuation)
- **Hosted Web GIS App:** [https://yalovalandvaluation-nt2dpvfmcvpw6hqkd4mrns.streamlit.app](https://yalovalandvaluation-nt2dpvfmcvpw6hqkd4mrns.streamlit.app)
- **Zenodo Archive (DOI):** `10.5281/zenodo.25463671` — [https://doi.org/10.5281/zenodo.25463671](https://doi.org/10.5281/zenodo.25463671)

---

## Project Overview

This project delivers an end-to-end, 100% standalone GIS and Machine Learning Decision Support System (DSS) for land parcel valuation in Yalova Province. It integrates **14 base 30 m GeoTIFF rasters** (7 Google Earth Engine remote-sensing layers + 7 OpenStreetMap accessibility distance layers), **4 local 330 m neighborhood buffer rasters**, and parcel attributes across **303 manually collected `Satılık Arsa` listings** to predict land unit prices (`TL/m²`), map 30 m valuation and price-index surfaces (`Median = 100`), explain predictions via SHAP, and simulate offline What-If scenarios.

---

## Verified Pipeline & Modeling Results

### 1. Spatial Autocorrelation (`run_moran.py`)
- **Global Moran's I** (`log1p(unit_tl_m2)`, KNN `k = 6`, row-standardized): **`I = 0.6062`**, **`p = 0.0010`**, **`z = 20.0590`** — confirming strong positive spatial clustering and motivating **Spatial Block Cross-Validation** (`KMeans = 5`, `GroupKFold`) over random splitting.

### 2. Model Comparison — Nested 5-Fold Spatial Block CV (`phase4_train_models.py`)
Target modeled as `log1p(unit_tl_m2)` with bounded Duan smearing back-transformation (`smearing_factor = 1.0489`).

| Model | Default R² (log) | Tuned Spatial CV R² (log) | Tuned Spatial CV RMSE (TL/m²) | Tuned MAE (TL/m²) | Random CV R² (log) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (`v1.0.0`, Selected)** | 0.5841 | **0.6180 ± 0.0454** | **9,531.0** | **4,058.9** | 0.7027 |
| RandomForest | 0.5932 | 0.5965 ± 0.1170 | 9,627.9 | 4,098.5 | 0.6987 |
| XGBoost | 0.4770 | 0.5899 ± 0.0829 | 9,714.9 | 4,112.6 | 0.7086 |
| ExtraTrees | 0.6042 | 0.5668 ± 0.2814 | 9,550.1 | 4,030.3 | 0.6414 |
| Ridge Baseline | 0.4914 | 0.5218 ± 0.3108 | 9,857.4 | 4,880.4 | 0.7072 |
| Ensemble (LGBM+ET+RF) | — | 0.6135 | 9,527.2 | 3,997.5 | — |

- **Out-of-Fold Sensitivity Check (`n = 303` vs `n = 302`):**
  - All 303 parcels: `R² (log) = 0.6212`, `R² (TL) = 0.1861`, `RMSE = 9,531.0 TL/m²`, `MAE = 4,058.9 TL/m²`, `MAPE = 50.77%`.
  - Excluding a single extreme `20 m²` micro-parcel outlier (`150,000 TL/m²` actual vs `15,160.8 TL/m²` predicted; `n = 302`): `R² (log) = 0.6265`, `R² (TL) = 0.3402`, `RMSE = 5,562.0 TL/m²` (**−41.6% RMSE**), `MAE = 3,625.9 TL/m²`, `MAPE = 50.64%`.

### 3. Top 5 Global SHAP Drivers (`mean |SHAP|` in `log1p TL/m²`)
1. `area_m2` — **0.1659**
2. `is_imarli` (buildable / zoned indicator) — **0.1641**
3. `log_area_m2` — **0.1349**
4. `viirs_buf330m` (330 m nighttime radiance) — **0.1167**
5. `elevation` — **0.1008**

### 4. 30 m Land Value & Price Index Surfaces (`phase5_generate_maps.py`)
Computed across **937,320 valid land pixels** in `EPSG:32635` using standardized parcel defaults:
- **`data/rasters/yalova_predicted_price_30m.tif` (`TL/m²`):** Min `2,984.09` | Q1 `4,727.00` | Median **`6,638.46`** | Q3 `8,775.91` | P95 `14,144.21` | Max `22,909.60`
- **`data/rasters/yalova_price_index_30m.tif` (`Median = 100`):** Min `44.95` | Q1 `71.21` | Median **`100.00`** | Q3 `132.20` | P95 `213.06` | Max `345.10`

---

## Interactive Web GIS Decision Support System (`app.py`, `dss_utils.py`)

1. **Interactive Map & Instant Valuation:** Click anywhere in Yalova for sub-0.1 s offline sampling of all 20 local 30 m GeoTIFFs + anonymized listing markers (`L001`–`L303`).
2. **Fair-Price Check (`±15%` + SHAP):** Classifies parcels as `Underpriced (< −15%)`, `Fair (−15% to +15%)`, or `Overpriced (> +15%)` with Top 3 `TreeExplainer` SHAP drivers.
3. **Search & Filter:** Filter by budget, parcel area (`area_m2`), zoning (`imar_durumu`), district, and Fair-Price class with best-value ranking on the map.
4. **What-If Scenario Simulator:** Offline FAR (`kaks_emsal`), zoning, and hypothetical new public transport station or park impact simulation.
5. **Land Price Index Map:** Downsampled WGS84-reprojected 30 m overlays with opacity control and legend (`Study-Area Median = 100`).
6. **Upload & Retrain:** Upload new CSV/GeoJSON matching `data/templates/template_upload.csv`, run column & coordinate validation, extract local rasters offline, retrain with Spatial Block CV, and compare Before vs After metrics with model version & date.
7. **Privacy-Safe Exports:** Download valuation and filtered results as `CSV` or `GeoJSON` (strictly excluding `ilan_no`, `url`, and `kimden`).

---

## Privacy, Architecture & Disclaimer

- **100% Standalone Offline Backend:** Runtime valuation, raster sampling, SHAP explanation, What-If distance recomputation, and retraining run entirely locally using `data/rasters/*.tif`, `models/best_model.joblib`, and `models/model_metadata.json` — **zero** runtime calls to Google Earth Engine, Google Maps API, or OSM/Overpass APIs. Online Folium basemap tiles are optional and can be toggled off for full offline operation.
- **Data Privacy:** Raw listing URLs, `İlan No` (`ilan_no`), `kimden` source labels, and `data/processed/oof_predictions_private.csv` are **intentionally excluded from GitHub and Zenodo** via `.gitignore` for privacy and placed solely in the Private Report Appendix. Only anonymized records (`data/processed/public_listings.csv`, IDs `L001`–`L303`) are included publicly. No seller names or phone numbers were ever collected.
- **Disclaimer:** All model outputs are indicative machine-learning guidance only and do **not** constitute an official licensed real-estate appraisal.

---

## Quick Start (Run Locally)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch the Streamlit DSS web app
streamlit run app.py
```

---

## Key Project Files

- `app.py` — Streamlit + Folium Decision Support System web interface
- `dss_utils.py` — Offline GeoTIFF sampler, feature engineering, LightGBM prediction, SHAP, What-If simulator, Spatial CV retraining, and privacy-safe CSV/GeoJSON export utilities
- `data_dictionary.md` — Full feature, raster, CRS, resolution, and privacy documentation
- `phase4_train_models.py` — Spatial Block CV training, hyperparameter tuning, and SHAP diagnostics
- `phase5_generate_maps.py` — 30 m predicted price and price index GeoTIFF/PNG generator
- `models/best_model.joblib` & `models/model_metadata.json` — Trained `v1.0.0` LightGBM pipeline and metadata
- `data/processed/public_listings.csv` — Anonymized public listings (`L001`–`L303`)
- `data/processed/model_comparison.csv` — Spatial CV & Random CV model benchmark table
- `data/templates/template_upload.csv` — Upload template for offline retraining
- `requirements.txt` — Cross-platform Python dependencies (Streamlit Community Cloud ready)
