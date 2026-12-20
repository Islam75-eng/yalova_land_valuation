# A GIS and ML-Based Land Parcel Valuation System for Decision Support

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25463671.svg)](https://doi.org/10.5281/zenodo.25463671)

- **Course:** CME434 — Geographic Information Systems, Department of Computer Engineering, Karabük University
- **Group:** `rex`
- **Students:**
  - Eslam Magdi Radi Galal (`2210213613`)
  - Fathi (`2210213551`)
- **Supervisor:** Dr. Öğr. Üyesi Sohaib K. M. Abujayyab
- **Study Area:** Yalova Province, Türkiye (30 m spatial grid, `EPSG:32635` / UTM Zone 35N)
- **Repository:** [https://github.com/Islam75-eng/yalova_land_valuation](https://github.com/Islam75-eng/yalova_land_valuation)
- **Hosted Web App:** [https://yalovalandvaluation-nt2dpvfmcvpw6hqkd4mrns.streamlit.app](https://yalovalandvaluation-nt2dpvfmcvpw6hqkd4mrns.streamlit.app)
- **Zenodo Archive (DOI):** `10.5281/zenodo.25463671` ([https://doi.org/10.5281/zenodo.25463671](https://doi.org/10.5281/zenodo.25463671))

---

## Project Overview

This project builds an end-to-end, standalone GIS and Machine Learning Decision Support System (DSS) for land parcel valuation in Yalova Province. The system integrates 14 base geospatial and remote-sensing rasters (topography, Sentinel-2 spectral indices, VIIRS nighttime lights, ESA WorldCover, and Euclidean distances to key urban amenities) with 4 local 330 m neighborhood buffer rasters and parcel attributes to predict land unit prices (`TL/m²`), generate 30 m valuation and price-index surfaces, and support transparent decision-making via SHAP explainability and offline What-If scenario simulation.

---

## End-to-End Pipeline Summary

1. **Geospatial Data Preparation (30 m Grid, `EPSG:32635`):**
   - 14 base GeoTIFFs: Elevation, Slope, NDVI, NDBI, MNDWI, VIIRS Nighttime Lights, ESA WorldCover, and Euclidean distances to City Center, Coast, Hospitals, Main Roads, Parks, Public Transport, and Schools.
   - 4 local 330 m (11×11 pixel) neighborhood buffer GeoTIFFs computed offline: `ndvi_buf330m`, `ndbi_buf330m`, `viirs_buf330m`, and `builtup_share330m`.
2. **Spatial Exploratory Analysis (`run_moran.py`, `phase3_spatial_regression.py`):**
   - Confirmed spatial autocorrelation (Global Moran's I) and benchmarked OLS, Spatial Lag, and Spatial Error models.
3. **ML Training & Spatial Block Validation (`phase4_train_models.py`):**
   - Target transformation: `log1p(unit_tl_m2)` with bounded Duan smearing back-transformation (`smearing_factor = 1.0489`).
   - Validation: Nested 5-fold Spatial Block Cross-Validation (`KMeans=5`, `GroupKFold`) to prevent spatial leakage.
   - Selected production model (`v1.0.0`): **LightGBM** (`Spatial CV R² (log) = 0.6180`, `RMSE = 9,531 TL/m²`, `MAE = 4,059 TL/m²`, `N = 303`).
4. **30 m Raster Surface Generation (`phase5_generate_maps.py`):**
   - Vectorized chunked prediction across 937,320 valid land pixels producing `yalova_predicted_price_30m.tif` (median `6,638.5 TL/m²`) and `yalova_price_index_30m.tif` (`Study-Area Median = 100`).
5. **Interactive Decision Support Web App (`app.py`, `dss_utils.py`):**
   - **Interactive Map & Instant Valuation:** Sub-0.1 s offline sampling of all 20 local GeoTIFFs on click + anonymized listing markers.
   - **Fair-Price Check (±15% + SHAP):** Classifies parcels as `Underpriced (< -15%)`, `Fair (-15% to +15%)`, or `Overpriced (> +15%)` with Top 3 `TreeExplainer` SHAP drivers.
   - **Search & Filter:** Budget, area, zoning, district, and Fair-Price filtering with best-value ranking.
   - **What-If Scenario Simulator:** Offline FAR (`kaks_emsal`), zoning, and hypothetical new public transport station / park impact analysis.
   - **Land Price Index Map:** Downsampled WGS84-reprojected 30 m overlays with opacity control and legend (`Median = 100`).
   - **Upload & Retrain:** CSV/GeoJSON upload matching `data/templates/template_upload.csv`, local raster extraction, offline Spatial Block CV retraining, and Before vs After comparison without overwriting `v1.0.0` baseline unless explicitly confirmed.
   - **Privacy-Safe Exports:** CSV and GeoJSON downloads across workflows.

---

## Privacy & Architecture Notice

- **100% Standalone Offline Backend:** Runtime valuation, raster sampling, SHAP explanation, What-If distance recomputation, and retraining run entirely locally using `data/rasters/*.tif`, `models/best_model.joblib`, and `models/model_metadata.json` — **zero** runtime calls to Google Earth Engine, Google Maps API, or OSM/Overpass APIs. Online Folium basemap tiles are optional and can be toggled off for full offline operation.
- **Data Privacy:** Raw listing scrapes, `ilan_no`, `url`, seller contact/source info, and `data/processed/oof_predictions_private.csv` are excluded via `.gitignore` and never loaded, logged, displayed, or exported by the web application. Only anonymized listing records (`data/processed/public_listings.csv`, IDs `L001`–`L303`) are used.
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
- `dss_utils.py` — Offline GeoTIFF sampler, feature engineering, LightGBM prediction, SHAP, What-If simulator, Spatial CV retraining, and CSV/GeoJSON export utilities
- `phase4_train_models.py` — Spatial Block CV training, hyperparameter tuning, and SHAP diagnostics
- `phase5_generate_maps.py` — 30 m predicted price and price index GeoTIFF/PNG generator
- `models/best_model.joblib` & `models/model_metadata.json` — Trained `v1.0.0` LightGBM pipeline and metadata
- `data/processed/public_listings.csv` — Anonymized public listings (`L001`–`L303`)
- `data/templates/template_upload.csv` — Upload template for offline retraining
- `requirements.txt` — Cross-platform Python dependencies (Linux cloud-ready)
