"""
Core GIS, ML Valuation, SHAP Explainability, What-If Simulation,
Offline Spatial-CV Retraining, and Privacy-Safe Export Utilities
for the Yalova Land Parcel Valuation DSS.

100% standalone offline backend: uses only local GeoTIFFs,
models/best_model.joblib, models/model_metadata.json, and
data/processed/public_listings.csv (anonymized IDs L001..L303).
"""

from __future__ import annotations

import base64
import datetime
import io
import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from PIL import Image
from pyproj import Transformer
import rasterio
from rasterio.crs import CRS
from rasterio.warp import Resampling, calculate_default_transform, reproject
from rasterio.windows import Window
import shap
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from lightgbm import LGBMRegressor

# ============================================================
# 1. Project Identity, Paths & Constants
# ============================================================
PROJECT_TITLE = "A GIS and ML-Based Land Parcel Valuation System for Decision Support"
GROUP_NAME = "rex"
STUDENTS = [
    "Eslam Magdi Radi Galal (2210213613)",
    "Fathi (2210213551)",
]
SUPERVISOR = "Dr. Öğr. Üyesi Sohaib K. M. Abujayyab"
COURSE = "CME434 — Geographic Information Systems, Karabük University"
DISCLAIMER_TEXT = (
    "Disclaimer: All valuations, Fair-Price classifications, SHAP explanations, and "
    "What-If scenario outputs are indicative machine-learning guidance only and do NOT "
    "constitute an official licensed real-estate appraisal or legal/investment advice."
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RASTERS_DIR = os.path.join(BASE_DIR, "data", "rasters")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PUBLIC_LISTINGS_PATH = os.path.join(BASE_DIR, "data", "processed", "public_listings.csv")
TEMPLATE_PATH = os.path.join(BASE_DIR, "data", "templates", "template_upload.csv")
MODEL_PATH = os.path.join(MODELS_DIR, "best_model.joblib")
METADATA_PATH = os.path.join(MODELS_DIR, "model_metadata.json")

# 14 base + 4 local 330m buffer rasters used as ML features
FEATURE_RASTER_FILES: Dict[str, str] = {
    "elevation": "yalova_elevation_30m.tif",
    "slope": "yalova_slope_30m.tif",
    "ndvi": "yalova_ndvi_30m.tif",
    "ndbi": "yalova_ndbi_30m.tif",
    "mndwi": "yalova_mndwi_30m.tif",
    "viirs": "yalova_viirs_30m.tif",
    "landcover": "yalova_landcover_30m.tif",
    "dist_city_center": "yalova_dist_city_center_30m.tif",
    "dist_coast": "yalova_dist_coast_30m.tif",
    "dist_hospitals": "yalova_dist_hospitals_30m.tif",
    "dist_main_roads": "yalova_dist_main_roads_30m.tif",
    "dist_parks": "yalova_dist_parks_30m.tif",
    "dist_public_transport": "yalova_dist_public_transport_30m.tif",
    "dist_schools": "yalova_dist_schools_30m.tif",
    "ndvi_buf330m": "yalova_ndvi_buf330m_30m.tif",
    "ndbi_buf330m": "yalova_ndbi_buf330m_30m.tif",
    "viirs_buf330m": "yalova_viirs_buf330m_30m.tif",
    "builtup_share330m": "yalova_builtup_share330m_30m.tif",
}

# Phase 5 surface rasters
OUTPUT_RASTER_FILES: Dict[str, str] = {
    "predicted_price": "yalova_predicted_price_30m.tif",
    "price_index": "yalova_price_index_30m.tif",
}

ALL_RASTER_FILES: Dict[str, str] = {**FEATURE_RASTER_FILES, **OUTPUT_RASTER_FILES}

DIST_COLS: List[str] = [
    "dist_city_center",
    "dist_coast",
    "dist_hospitals",
    "dist_main_roads",
    "dist_parks",
    "dist_public_transport",
    "dist_schools",
]

IMARLI_SET = {"Konut", "Villa", "Ticari", "Sanayi", "Turizm"}

IMAR_OPTIONS = [
    "Konut",
    "Villa",
    "Ticari",
    "Sanayi",
    "Turizm",
    "Tarla",
    "Bağ & Bahçe",
    "Zeytinlik",
    "Diğer",
]

TAPU_OPTIONS = [
    "Müstakil Tapulu",
    "Hisseli Tapu",
    "Belirtilmemiş",
]

LANDCOVER_LABELS: Dict[str, str] = {
    "10": "Tree cover (10)",
    "20": "Shrubland (20)",
    "30": "Grassland (30)",
    "40": "Cropland (40)",
    "50": "Built-up (50)",
    "60": "Bare / sparse (60)",
    "70": "Snow & ice (70)",
    "80": "Permanent water (80)",
    "90": "Herbaceous wetland (90)",
    "95": "Mangroves (95)",
    "100": "Moss & lichen (100)",
}

FEATURE_LABELS: Dict[str, str] = {
    "area_m2": "Parcel Area (m²)",
    "log_area_m2": "Log Parcel Area",
    "kaks_emsal_num": "FAR / Emsal (KAKS)",
    "has_emsal": "Has Emsal Specified",
    "gabari_num": "Max Building Height (Gabari)",
    "has_gabari": "Has Gabari Specified",
    "is_imarli": "Zoned / Developable (İmarlı)",
    "is_mustakil": "Independent Title (Müstakil Tapu)",
    "built_minus_veg": "Built-up minus Vegetation (NDBI - NDVI)",
    "elevation": "Elevation (m)",
    "slope": "Terrain Slope (°)",
    "ndvi": "Vegetation Index (NDVI)",
    "ndbi": "Built-up Index (NDBI)",
    "mndwi": "Water Index (MNDWI)",
    "viirs": "Nighttime Lights (VIIRS)",
    "dist_city_center": "Distance to City Center (m)",
    "dist_coast": "Distance to Coast (m)",
    "dist_hospitals": "Distance to Hospitals (m)",
    "dist_main_roads": "Distance to Main Roads (m)",
    "dist_parks": "Distance to Parks (m)",
    "dist_public_transport": "Distance to Public Transport (m)",
    "dist_schools": "Distance to Schools (m)",
    "log_dist_city_center": "Log Dist. to City Center",
    "log_dist_coast": "Log Dist. to Coast",
    "log_dist_hospitals": "Log Dist. to Hospitals",
    "log_dist_main_roads": "Log Dist. to Main Roads",
    "log_dist_parks": "Log Dist. to Parks",
    "log_dist_public_transport": "Log Dist. to Public Transport",
    "log_dist_schools": "Log Dist. to Schools",
    "ndvi_buf330m": "330 m Avg Vegetation (NDVI)",
    "ndbi_buf330m": "330 m Avg Built-up (NDBI)",
    "viirs_buf330m": "330 m Avg Nighttime Lights",
    "builtup_share330m": "330 m Built-up Share",
    "x": "UTM Easting (X)",
    "y": "UTM Northing (Y)",
    "imar_durumu": "Zoning Status (İmar)",
    "tapu_durumu": "Title Deed (Tapu)",
    "kimden": "Listing Source (Standardized)",
    "landcover": "ESA Land Cover Class",
}

# Columns strictly prohibited from UI display, logs, or downloads
FORBIDDEN_COLUMNS = {
    "ilan_no",
    "url",
    "link",
    "ilan_url",
    "kimden",
    "seller",
    "satici",
    "phone",
    "telefon",
    "ilan_sahibi",
}

# Yalova approximate center in WGS84
YALOVA_CENTER = (40.635, 29.265)

# Coordinate transformers (EPSG:4326 <-> EPSG:32635)
_TO_UTM35 = Transformer.from_crs("EPSG:4326", "EPSG:32635", always_xy=True)
_TO_WGS84 = Transformer.from_crs("EPSG:32635", "EPSG:4326", always_xy=True)


# ============================================================
# 2. Coordinate & Feature Helpers (Exact Phase 4 Parity)
# ============================================================
def latlon_to_utm35(lat: float, lon: float) -> Tuple[float, float]:
    """Convert WGS84 (lat, lon) to EPSG:32635 (x, y) meters."""
    x, y = _TO_UTM35.transform(float(lon), float(lat))
    return float(x), float(y)


def utm35_to_latlon(x: float, y: float) -> Tuple[float, float]:
    """Convert EPSG:32635 (x, y) meters to WGS84 (lat, lon)."""
    lon, lat = _TO_WGS84.transform(float(x), float(y))
    return float(lat), float(lon)


def parse_building_param(val: Any, max_reasonable: float = 200.0) -> float:
    """Exact parser from phase4_train_models.py for kaks_emsal and gabari."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    try:
        if pd.isna(val):
            return np.nan
    except Exception:
        pass
    s = str(val).strip()
    if s == "" or s.lower() in {
        "belirtilmemiş",
        "belirtilmemis",
        "nan",
        "none",
        "-",
        "yok",
        "serbest",
        "bilinmiyor",
    }:
        return np.nan
    s = s.replace("٬", "").replace("٫", ".").replace(" ", "")
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".")
    elif "," in s:
        s = s.replace(",", ".")
    s = re.sub(r"[^0-9.]", "", s)
    try:
        num = float(s)
        if 0 < num <= max_reasonable:
            return num
        return np.nan
    except Exception:
        return np.nan


def to_clean_object_series(s: pd.Series) -> pd.Series:
    """Exact categorical cleaner from phase4_train_models.py."""
    out = []
    for v in s:
        if pd.isna(v):
            out.append(np.nan)
        else:
            txt = str(v).strip()
            out.append(np.nan if txt == "" or txt.lower() in {"nan", "none", "<na>"} else txt)
    return pd.Series(out, index=s.index, dtype=object)


def backtransform(pred_log: np.ndarray | float, smear: float = 1.0) -> np.ndarray | float:
    """Exact log1p target inversion with Duan smearing factor."""
    arr = np.asarray(pred_log, dtype=np.float64)
    res = np.maximum(np.exp(np.clip(arr, -5.0, 15.0)) * float(smear) - 1.0, 0.0)
    if np.ndim(pred_log) == 0:
        return float(res)
    return res


def classify_fair_price(diff_pct: float) -> str:
    """Classify asking vs predicted price difference using ±15% threshold."""
    if not np.isfinite(diff_pct):
        return "Unknown"
    if diff_pct < -15.0:
        return "Underpriced (< -15%)"
    if diff_pct > 15.0:
        return "Overpriced (> +15%)"
    return "Fair (-15% to +15%)"


def fair_price_color(label: str) -> str:
    if label.startswith("Underpriced"):
        return "#16a34a"  # green
    if label.startswith("Overpriced"):
        return "#dc2626"  # red
    return "#2563eb"      # blue


def format_landcover(val: Any) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "N/A"
    try:
        code = str(int(round(float(val))))
        return LANDCOVER_LABELS.get(code, f"Class {code}")
    except Exception:
        return str(val)


def sanitize_export_df(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly drop any privacy-sensitive columns before UI display or export."""
    drop_cols = [c for c in df.columns if c.strip().lower() in FORBIDDEN_COLUMNS]
    return df.drop(columns=drop_cols, errors="ignore").copy()


# ============================================================
# 3. Fast Local GeoTIFF Sampler (< 0.02s per point)
# ============================================================
class RasterSampler:
    """Keeps open rasterio handles to all 20 local GeoTIFFs for sub-20ms point sampling."""

    def __init__(self, rasters_dir: str = RASTERS_DIR):
        self.rasters_dir = rasters_dir
        self.datasets: Dict[str, rasterio.DatasetReader] = {}
        self.missing_files: List[str] = []
        for key, fname in ALL_RASTER_FILES.items():
            path = os.path.join(rasters_dir, fname)
            if os.path.exists(path):
                self.datasets[key] = rasterio.open(path)
            else:
                self.missing_files.append(fname)

        if "elevation" not in self.datasets:
            raise FileNotFoundError(
                f"Required base raster yalova_elevation_30m.tif not found in {rasters_dir}"
            )

        ref = self.datasets["elevation"]
        self.crs = ref.crs
        self.bounds = ref.bounds
        self.shape = (ref.height, ref.width)
        self.transform = ref.transform

        # Compute WGS84 bounding box from all 4 UTM corners
        corners_utm = [
            (self.bounds.left, self.bounds.bottom),
            (self.bounds.left, self.bounds.top),
            (self.bounds.right, self.bounds.bottom),
            (self.bounds.right, self.bounds.top),
        ]
        corners_ll = [utm35_to_latlon(cx, cy) for cx, cy in corners_utm]
        lats = [p[0] for p in corners_ll]
        lons = [p[1] for p in corners_ll]
        self.wgs84_bounds = [[min(lats), min(lons)], [max(lats), max(lons)]]

    def close(self) -> None:
        for ds in self.datasets.values():
            try:
                ds.close()
            except Exception:
                pass
        self.datasets.clear()

    def is_within_bounds_utm(self, x: float, y: float) -> bool:
        return (
            self.bounds.left <= x <= self.bounds.right
            and self.bounds.bottom <= y <= self.bounds.top
        )

    def sample_point_utm(self, x: float, y: float) -> Tuple[Dict[str, float], bool]:
        """Sample all 20 local GeoTIFFs at a single EPSG:32635 (x, y) point."""
        values: Dict[str, float] = {}
        if not self.is_within_bounds_utm(x, y):
            for key in ALL_RASTER_FILES:
                values[key] = np.nan
            return values, False

        row, col = self.datasets["elevation"].index(x, y)
        if row < 0 or row >= self.shape[0] or col < 0 or col >= self.shape[1]:
            for key in ALL_RASTER_FILES:
                values[key] = np.nan
            return values, False

        win = Window(col, row, 1, 1)
        for key, ds in self.datasets.items():
            try:
                raw = float(ds.read(1, window=win)[0, 0])
                nodata = ds.nodata
                if not np.isfinite(raw) or (nodata is not None and not np.isnan(nodata) and raw == nodata):
                    values[key] = np.nan
                else:
                    values[key] = raw
            except Exception:
                values[key] = np.nan

        in_study_area = np.isfinite(values.get("elevation", np.nan))
        return values, bool(in_study_area)

    def sample_point_latlon(self, lat: float, lon: float) -> Tuple[Dict[str, float], float, float, bool]:
        """Sample all 20 local GeoTIFFs at WGS84 (lat, lon). Returns (vals, x, y, in_study_area)."""
        x, y = latlon_to_utm35(lat, lon)
        vals, in_area = self.sample_point_utm(x, y)
        return vals, x, y, in_area

    def sample_points_batch_utm(
        self, xs: np.ndarray, ys: np.ndarray, keys: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """Fast batch sampling of multiple EPSG:32635 points across feature rasters."""
        keys = keys or list(FEATURE_RASTER_FILES.keys())
        coords = list(zip(np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)))
        out: Dict[str, List[float]] = {}
        for key in keys:
            ds = self.datasets.get(key)
            if ds is None:
                out[key] = [np.nan] * len(coords)
                continue
            nodata = ds.nodata
            vals = []
            for v in ds.sample(coords):
                val = float(v[0])
                if not np.isfinite(val) or (nodata is not None and not np.isnan(nodata) and val == nodata):
                    vals.append(np.nan)
                else:
                    vals.append(val)
            out[key] = vals
        return pd.DataFrame(out)


# ============================================================
# 4. Model & Data Loading
# ============================================================
def load_baseline_model_and_metadata() -> Tuple[Any, Dict[str, Any]]:
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    pipe = joblib.load(MODEL_PATH)
    return pipe, metadata


def load_public_listings() -> pd.DataFrame:
    df = pd.read_csv(PUBLIC_LISTINGS_PATH)
    return sanitize_export_df(df)


# ============================================================
# 5. Feature Engineering & Prediction
# ============================================================
def build_feature_row(
    lat: float,
    lon: float,
    raster_vals: Dict[str, float],
    parcel_params: Dict[str, Any],
    metadata: Dict[str, Any],
    x: Optional[float] = None,
    y: Optional[float] = None,
) -> pd.DataFrame:
    """
    Build a 1-row DataFrame matching the exact feature engineering and column order
    of phase4_train_models.py and models/model_metadata.json.
    """
    defaults = metadata["default_values"]
    feature_cols = metadata["feature_cols"]

    if x is None or y is None:
        x, y = latlon_to_utm35(lat, lon)

    area_m2 = float(parcel_params.get("area_m2", defaults["area_m2"]))
    log_area_m2 = float(np.log1p(max(area_m2, 0.0)))

    raw_emsal = parcel_params.get("kaks_emsal", None)
    kaks_emsal_num = parse_building_param(raw_emsal, max_reasonable=10.0)
    has_emsal = 1.0 if np.isfinite(kaks_emsal_num) else 0.0

    raw_gabari = parcel_params.get("gabari", None)
    gabari_num = parse_building_param(raw_gabari, max_reasonable=100.0)
    has_gabari = 1.0 if np.isfinite(gabari_num) else 0.0

    imar_durumu = str(parcel_params.get("imar_durumu") or defaults["imar_durumu"]).strip()
    tapu_durumu = str(parcel_params.get("tapu_durumu") or defaults["tapu_durumu"]).strip()
    # Standardized source value (never exposed in UI)
    kimden = str(defaults.get("kimden", "Emlak Ofisinden"))

    is_imarli = 1.0 if imar_durumu in IMARLI_SET else 0.0
    is_mustakil = 1.0 if tapu_durumu == "Müstakil Tapulu" else 0.0

    ndvi = float(raster_vals.get("ndvi", np.nan))
    ndbi = float(raster_vals.get("ndbi", np.nan))
    built_minus_veg = (ndbi - ndvi) if (np.isfinite(ndbi) and np.isfinite(ndvi)) else np.nan

    lc_val = raster_vals.get("landcover", np.nan)
    if lc_val is not None and np.isfinite(lc_val):
        landcover = str(int(round(float(lc_val))))
    else:
        landcover = np.nan

    row: Dict[str, Any] = {
        "area_m2": area_m2,
        "log_area_m2": log_area_m2,
        "kaks_emsal_num": kaks_emsal_num,
        "has_emsal": has_emsal,
        "gabari_num": gabari_num,
        "has_gabari": has_gabari,
        "is_imarli": is_imarli,
        "is_mustakil": is_mustakil,
        "built_minus_veg": built_minus_veg,
        "elevation": float(raster_vals.get("elevation", np.nan)),
        "slope": float(raster_vals.get("slope", np.nan)),
        "ndvi": ndvi,
        "ndbi": ndbi,
        "mndwi": float(raster_vals.get("mndwi", np.nan)),
        "viirs": float(raster_vals.get("viirs", np.nan)),
        "ndvi_buf330m": float(raster_vals.get("ndvi_buf330m", np.nan)),
        "ndbi_buf330m": float(raster_vals.get("ndbi_buf330m", np.nan)),
        "viirs_buf330m": float(raster_vals.get("viirs_buf330m", np.nan)),
        "builtup_share330m": float(raster_vals.get("builtup_share330m", np.nan)),
        "x": float(x),
        "y": float(y),
        "imar_durumu": imar_durumu,
        "tapu_durumu": tapu_durumu,
        "kimden": kimden,
        "landcover": landcover,
    }

    for dcol in DIST_COLS:
        dval = float(raster_vals.get(dcol, np.nan))
        row[dcol] = dval
        row[f"log_{dcol}"] = float(np.log1p(max(dval, 0.0))) if np.isfinite(dval) else np.nan

    return pd.DataFrame([row], columns=feature_cols)


def prepare_features_dataframe(df: pd.DataFrame, metadata: Dict[str, Any]) -> pd.DataFrame:
    """
    Prepare a multi-row DataFrame (e.g., public_listings.csv or uploaded dataset)
    with exact Phase 4 feature engineering and column order.
    """
    work = df.copy()
    defaults = metadata["default_values"]
    feature_cols = metadata["feature_cols"]
    cat_cols = metadata["cat_cols"]

    # Ensure coordinates
    if ("x" not in work.columns or work["x"].isna().any()) and {"latitude", "longitude"}.issubset(work.columns):
        xs, ys = _TO_UTM35.transform(work["longitude"].astype(float).values, work["latitude"].astype(float).values)
        work["x"] = xs
        work["y"] = ys

    work["area_m2"] = pd.to_numeric(work["area_m2"], errors="coerce")
    work["log_area_m2"] = np.log1p(np.clip(work["area_m2"].values, 0.0, None))

    if "kaks_emsal_num" not in work.columns:
        if "kaks_emsal" in work.columns:
            work["kaks_emsal_num"] = work["kaks_emsal"].apply(lambda v: parse_building_param(v, max_reasonable=10.0))
        else:
            work["kaks_emsal_num"] = np.nan
    work["has_emsal"] = work["kaks_emsal_num"].notna().astype(float)

    if "gabari_num" not in work.columns:
        if "gabari" in work.columns:
            work["gabari_num"] = work["gabari"].apply(lambda v: parse_building_param(v, max_reasonable=100.0))
        else:
            work["gabari_num"] = np.nan
    work["has_gabari"] = work["gabari_num"].notna().astype(float)

    if "imar_durumu" not in work.columns:
        work["imar_durumu"] = defaults["imar_durumu"]
    work["is_imarli"] = work["imar_durumu"].astype(str).str.strip().isin(IMARLI_SET).astype(float)

    if "tapu_durumu" not in work.columns:
        work["tapu_durumu"] = defaults["tapu_durumu"]
    work["is_mustakil"] = (work["tapu_durumu"].astype(str).str.strip() == "Müstakil Tapulu").astype(float)

    if "kimden" not in work.columns:
        work["kimden"] = str(defaults.get("kimden", "Emlak Ofisinden"))

    if "ndbi" in work.columns and "ndvi" in work.columns:
        work["built_minus_veg"] = pd.to_numeric(work["ndbi"], errors="coerce") - pd.to_numeric(work["ndvi"], errors="coerce")
    else:
        work["built_minus_veg"] = np.nan

    for dcol in DIST_COLS:
        if dcol not in work.columns:
            work[dcol] = np.nan
        work[dcol] = pd.to_numeric(work[dcol], errors="coerce")
        work[f"log_{dcol}"] = np.log1p(np.clip(work[dcol].values, 0.0, None))

    if "landcover" in work.columns:
        lc_num = pd.to_numeric(work["landcover"], errors="coerce")
        work["landcover"] = lc_num.round().astype("Int64").astype(str).replace("<NA>", np.nan)
    else:
        work["landcover"] = np.nan

    for c in feature_cols:
        if c not in work.columns:
            work[c] = np.nan

    for cc in cat_cols:
        work[cc] = to_clean_object_series(work[cc])

    return work[feature_cols].copy()


def predict_tl_m2(X_df: pd.DataFrame, pipe: Any, metadata: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Run pipeline prediction and invert log1p with smearing_factor."""
    pred_log = np.asarray(pipe.predict(X_df), dtype=np.float64)
    smear = float(metadata.get("smearing_factor", 1.0))
    pred_tl = np.asarray(backtransform(pred_log, smear=smear), dtype=np.float64)
    return pred_tl, pred_log


def enrich_listings_with_predictions(
    pub_df: pd.DataFrame, pipe: Any, metadata: Dict[str, Any]
) -> pd.DataFrame:
    """Attach predicted_tl_m2, diff_pct, and fair_price_class to anonymized listings."""
    clean = sanitize_export_df(pub_df)
    X = prepare_features_dataframe(clean, metadata)
    pred_tl, _ = predict_tl_m2(X, pipe, metadata)

    out = clean.copy()
    out["pred_tl_m2"] = np.round(pred_tl, 2)
    out["pred_total_tl"] = np.round(pred_tl * out["area_m2"].astype(float), 0)
    out["diff_pct"] = np.round(
        ((out["unit_tl_m2"].astype(float) - out["pred_tl_m2"]) / np.maximum(out["pred_tl_m2"], 1.0)) * 100.0,
        2,
    )
    out["fair_price_class"] = [classify_fair_price(v) for v in out["diff_pct"].values]
    return sanitize_export_df(out)


# ============================================================
# 6. SHAP Local Explanation (TreeExplainer + Safe Fallback)
# ============================================================
def _friendly_feature_name(raw_name: str) -> str:
    clean = raw_name.replace("num__", "").replace("cat__", "")
    if clean in FEATURE_LABELS:
        return FEATURE_LABELS[clean]
    for prefix, label in [
        ("imar_durumu_", "Zoning"),
        ("tapu_durumu_", "Title Deed"),
        ("landcover_", "Land Cover"),
        ("kimden_", "Listing Source"),
    ]:
        if clean.startswith(prefix):
            val = clean[len(prefix):]
            if prefix == "landcover_":
                val = LANDCOVER_LABELS.get(val, f"Class {val}")
            return f"{label}: {val}"
    return clean


def get_top_shap_drivers(
    X_row: pd.DataFrame, pipe: Any, top_k: int = 3
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Compute top-k SHAP drivers for a single parcel row using TreeExplainer,
    with a safe fallback to global feature importances if needed.
    Returns (drivers_list, method_used).
    """
    prep = pipe.named_steps["prep"]
    model = pipe.named_steps["model"]
    X_tr = np.asarray(prep.transform(X_row), dtype=float)
    feat_names = list(prep.get_feature_names_out())

    try:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_tr)
        if isinstance(sv, list):
            sv = sv[0]
        sv_1d = np.asarray(sv, dtype=float).ravel()

        # Group one-hot features and exclude standardized kimden from user display
        grouped: Dict[str, float] = {}
        for fname, val in zip(feat_names, sv_1d):
            clean = fname.replace("num__", "").replace("cat__", "")
            if clean.startswith("kimden"):
                continue
            label = _friendly_feature_name(fname)
            # Collapse log_dist_* and dist_* into a single readable distance driver
            if clean.startswith("log_dist_"):
                base_key = clean[4:]
                label = FEATURE_LABELS.get(base_key, base_key)
            elif clean == "log_area_m2":
                label = FEATURE_LABELS["area_m2"]
            grouped[label] = grouped.get(label, 0.0) + float(val)

        ranked = sorted(grouped.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
        drivers = []
        for label, s_val in ranked:
            pct_effect = (math.exp(np.clip(s_val, -2.5, 2.5)) - 1.0) * 100.0
            drivers.append(
                {
                    "feature": label,
                    "shap_log": round(s_val, 4),
                    "pct_impact": round(pct_effect, 1),
                    "direction": "Increases value" if s_val >= 0 else "Decreases value",
                }
            )
        return drivers, "TreeExplainer"
    except Exception:
        # Safe fallback using model feature_importances_
        importances = getattr(model, "feature_importances_", None)
        if importances is None:
            return [], "Unavailable"
        grouped = {}
        for fname, imp in zip(feat_names, importances):
            clean = fname.replace("num__", "").replace("cat__", "")
            if clean.startswith("kimden"):
                continue
            label = _friendly_feature_name(fname)
            grouped[label] = grouped.get(label, 0.0) + float(imp)
        total = sum(grouped.values()) or 1.0
        ranked = sorted(grouped.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        drivers = [
            {
                "feature": label,
                "shap_log": round(imp / total, 4),
                "pct_impact": round((imp / total) * 100.0, 1),
                "direction": "Key global driver (fallback)",
            }
            for label, imp in ranked
        ]
        return drivers, "Feature Importance Fallback"


# ============================================================
# 7. What-If Scenario Simulator (100% Offline)
# ============================================================
def run_what_if_scenario(
    base_lat: float,
    base_lon: float,
    base_rasters: Dict[str, float],
    base_params: Dict[str, Any],
    pipe: Any,
    metadata: Dict[str, Any],
    new_kaks_emsal: Optional[Any] = None,
    new_imar_durumu: Optional[str] = None,
    new_transport_latlon: Optional[Tuple[float, float]] = None,
    new_park_latlon: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """
    Simulate hypothetical parcel / infrastructure changes offline:
      New Dist = min(Old Dist, Euclidean Dist to New Facility in EPSG:32635)
    """
    x, y = latlon_to_utm35(base_lat, base_lon)

    X_before = build_feature_row(base_lat, base_lon, base_rasters, base_params, metadata, x=x, y=y)
    pred_before_arr, _ = predict_tl_m2(X_before, pipe, metadata)
    pred_before = float(pred_before_arr[0])

    after_rasters = dict(base_rasters)
    after_params = dict(base_params)
    changes: List[str] = []

    if new_kaks_emsal is not None and str(new_kaks_emsal) != str(base_params.get("kaks_emsal")):
        after_params["kaks_emsal"] = new_kaks_emsal
        changes.append(f"FAR/Emsal: {base_params.get('kaks_emsal', 'Unspecified')} → {new_kaks_emsal}")

    if new_imar_durumu is not None and new_imar_durumu != base_params.get("imar_durumu"):
        after_params["imar_durumu"] = new_imar_durumu
        changes.append(f"Zoning: {base_params.get('imar_durumu')} → {new_imar_durumu}")

    transport_dist_info = None
    if new_transport_latlon is not None:
        tx, ty = latlon_to_utm35(new_transport_latlon[0], new_transport_latlon[1])
        d_to_new = float(math.hypot(x - tx, y - ty))
        old_d = float(base_rasters.get("dist_public_transport", np.nan))
        new_d = min(old_d, d_to_new) if np.isfinite(old_d) else d_to_new
        after_rasters["dist_public_transport"] = new_d
        transport_dist_info = {"old_m": old_d, "to_new_m": d_to_new, "new_m": new_d}
        changes.append(f"Dist. to Public Transport: {old_d:,.0f} m → {new_d:,.0f} m")

    park_dist_info = None
    if new_park_latlon is not None:
        px, py = latlon_to_utm35(new_park_latlon[0], new_park_latlon[1])
        d_to_new = float(math.hypot(x - px, y - py))
        old_d = float(base_rasters.get("dist_parks", np.nan))
        new_d = min(old_d, d_to_new) if np.isfinite(old_d) else d_to_new
        after_rasters["dist_parks"] = new_d
        park_dist_info = {"old_m": old_d, "to_new_m": d_to_new, "new_m": new_d}
        changes.append(f"Dist. to Park: {old_d:,.0f} m → {new_d:,.0f} m")

    X_after = build_feature_row(base_lat, base_lon, after_rasters, after_params, metadata, x=x, y=y)
    pred_after_arr, _ = predict_tl_m2(X_after, pipe, metadata)
    pred_after = float(pred_after_arr[0])

    delta_tl = pred_after - pred_before
    pct_change = (delta_tl / max(pred_before, 1.0)) * 100.0
    area_m2 = float(after_params.get("area_m2", metadata["default_values"]["area_m2"]))

    return {
        "pred_before_tl_m2": round(pred_before, 2),
        "pred_after_tl_m2": round(pred_after, 2),
        "delta_tl_m2": round(delta_tl, 2),
        "pct_change": round(pct_change, 2),
        "total_before_tl": round(pred_before * area_m2, 0),
        "total_after_tl": round(pred_after * area_m2, 0),
        "delta_total_tl": round(delta_tl * area_m2, 0),
        "changes": changes,
        "transport_dist_info": transport_dist_info,
        "park_dist_info": park_dist_info,
        "X_before": X_before,
        "X_after": X_after,
    }


# ============================================================
# 8. Lightweight Reprojected Raster Overlays for Folium
# ============================================================
def _reproject_downsampled_to_wgs84(
    tif_path: str, max_dim: int = 700
) -> Tuple[np.ndarray, List[List[float]]]:
    """Read a GeoTIFF downsampled and reproject to EPSG:4326 for crisp Folium alignment."""
    dst_crs = CRS.from_epsg(4326)
    with rasterio.open(tif_path) as src:
        scale = min(1.0, max_dim / max(src.width, src.height))
        out_h = max(1, int(round(src.height * scale)))
        out_w = max(1, int(round(src.width * scale)))

        arr = src.read(1, out_shape=(out_h, out_w), resampling=Resampling.bilinear).astype(np.float32)
        nodata = src.nodata
        if nodata is not None and not np.isnan(nodata):
            arr[arr == nodata] = np.nan

        src_transform = src.transform * src.transform.scale(
            src.width / float(out_w), src.height / float(out_h)
        )

        dst_transform, dst_w, dst_h = calculate_default_transform(
            src.crs, dst_crs, out_w, out_h, *src.bounds
        )
        dst_arr = np.full((dst_h, dst_w), np.nan, dtype=np.float32)
        reproject(
            source=arr,
            destination=dst_arr,
            src_transform=src_transform,
            src_crs=src.crs,
            src_nodata=np.nan,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

        west = dst_transform.c
        north = dst_transform.f
        east = west + dst_w * dst_transform.a
        south = north + dst_h * dst_transform.e
        bounds = [[float(south), float(west)], [float(north), float(east)]]
        return dst_arr, bounds


def array_to_png_data_uri(
    arr: np.ndarray, cmap_name: str, vmin: float, vmax: float, vcenter: Optional[float] = None
) -> str:
    """Convert a 2D float array with NaNs into a transparent base64 PNG data URI."""
    cmap = plt.get_cmap(cmap_name)
    valid = np.isfinite(arr)
    if vcenter is not None and vmin < vcenter < vmax:
        norm = TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)
    else:
        norm = plt.Normalize(vmin=vmin, vmax=vmax)

    safe_arr = np.where(valid, arr, vmin)
    rgba = (cmap(norm(safe_arr)) * 255).astype(np.uint8)
    rgba[~valid, 3] = 0

    img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_raster_overlay(layer_type: str = "price_index", max_dim: int = 700) -> Dict[str, Any]:
    """
    Build a lightweight PNG data-URI overlay and legend metadata for either
    'predicted_price' or 'price_index' from the local Phase 5 GeoTIFFs.
    """
    fname = OUTPUT_RASTER_FILES[layer_type]
    tif_path = os.path.join(RASTERS_DIR, fname)
    arr, bounds = _reproject_downsampled_to_wgs84(tif_path, max_dim=max_dim)
    vals = arr[np.isfinite(arr)]
    p2, p50, p98 = [float(v) for v in np.percentile(vals, [2, 50, 98])]

    if layer_type == "price_index":
        vmin = min(p2, 95.0)
        vmax = max(p98, 105.0)
        uri = array_to_png_data_uri(arr, "RdYlBu_r", vmin=vmin, vmax=vmax, vcenter=100.0)
        return {
            "data_uri": uri,
            "bounds": bounds,
            "vmin": round(vmin, 1),
            "vcenter": 100.0,
            "vmax": round(vmax, 1),
            "median": round(p50, 1),
            "min": round(float(np.min(vals)), 1),
            "max": round(float(np.max(vals)), 1),
            "label": "Relative Land Price Index (Median = 100)",
        }
    else:
        uri = array_to_png_data_uri(arr, "YlOrRd", vmin=p2, vmax=p98, vcenter=None)
        return {
            "data_uri": uri,
            "bounds": bounds,
            "vmin": round(p2, 0),
            "vcenter": None,
            "vmax": round(p98, 0),
            "median": round(p50, 0),
            "min": round(float(np.min(vals)), 0),
            "max": round(float(np.max(vals)), 0),
            "label": "Predicted Land Price (TL/m²)",
        }


def build_session_model_overlay(
    pipe: Any, metadata: Dict[str, Any], stride: int = 6
) -> Dict[str, Any]:
    """
    Generate a fast downsampled (~180m) WGS84 Price Index overlay for a
    newly retrained session model without touching the v1.0.0 GeoTIFFs on disk.
    """
    ref_path = os.path.join(RASTERS_DIR, FEATURE_RASTER_FILES["elevation"])
    with rasterio.open(ref_path) as src:
        out_h = max(1, src.height // stride)
        out_w = max(1, src.width // stride)
        ref_crs = src.crs
        ref_bounds = src.bounds
        ref_transform = src.transform * src.transform.scale(
            src.width / float(out_w), src.height / float(out_h)
        )

    grids: Dict[str, np.ndarray] = {}
    for key, fname in FEATURE_RASTER_FILES.items():
        with rasterio.open(os.path.join(RASTERS_DIR, fname)) as ds:
            resamp = Resampling.nearest if key == "landcover" else Resampling.bilinear
            arr = ds.read(1, out_shape=(out_h, out_w), resampling=resamp).astype(np.float32)
            nodata = ds.nodata
            if nodata is not None and not np.isnan(nodata):
                arr[arr == nodata] = np.nan
            grids[key] = arr

    valid_mask = np.isfinite(grids["elevation"])
    r_idx, c_idx = np.where(valid_mask)
    n = r_idx.size
    defaults = metadata["default_values"]
    feature_cols = metadata["feature_cols"]

    x_coords = ref_transform.c + (c_idx + 0.5) * ref_transform.a
    y_coords = ref_transform.f + (r_idx + 0.5) * ref_transform.e

    data: Dict[str, Any] = {
        "area_m2": np.full(n, float(defaults["area_m2"]), dtype=np.float32),
        "log_area_m2": np.full(n, float(defaults["log_area_m2"]), dtype=np.float32),
        "kaks_emsal_num": np.full(n, float(defaults["kaks_emsal_num"]), dtype=np.float32),
        "has_emsal": np.full(n, float(defaults["has_emsal"]), dtype=np.float32),
        "gabari_num": np.full(n, float(defaults["gabari_num"]), dtype=np.float32),
        "has_gabari": np.full(n, float(defaults["has_gabari"]), dtype=np.float32),
        "is_imarli": np.full(n, float(defaults["is_imarli"]), dtype=np.float32),
        "is_mustakil": np.full(n, float(defaults["is_mustakil"]), dtype=np.float32),
        "elevation": grids["elevation"][r_idx, c_idx],
        "slope": grids["slope"][r_idx, c_idx],
        "ndvi": grids["ndvi"][r_idx, c_idx],
        "ndbi": grids["ndbi"][r_idx, c_idx],
        "mndwi": grids["mndwi"][r_idx, c_idx],
        "viirs": grids["viirs"][r_idx, c_idx],
        "ndvi_buf330m": grids["ndvi_buf330m"][r_idx, c_idx],
        "ndbi_buf330m": grids["ndbi_buf330m"][r_idx, c_idx],
        "viirs_buf330m": grids["viirs_buf330m"][r_idx, c_idx],
        "builtup_share330m": grids["builtup_share330m"][r_idx, c_idx],
        "x": x_coords,
        "y": y_coords,
        "imar_durumu": np.full(n, str(defaults["imar_durumu"]), dtype=object),
        "tapu_durumu": np.full(n, str(defaults["tapu_durumu"]), dtype=object),
        "kimden": np.full(n, str(defaults.get("kimden", "Emlak Ofisinden")), dtype=object),
    }
    data["built_minus_veg"] = data["ndbi"] - data["ndvi"]
    for dcol in DIST_COLS:
        dvals = grids[dcol][r_idx, c_idx]
        data[dcol] = dvals
        data[f"log_{dcol}"] = np.log1p(np.clip(dvals, 0.0, None))

    lc_raw = grids["landcover"][r_idx, c_idx]
    lc_str = np.full(n, np.nan, dtype=object)
    lc_fin = np.isfinite(lc_raw)
    if np.any(lc_fin):
        lc_str[lc_fin] = np.rint(lc_raw[lc_fin]).astype(np.int64).astype(str)
    data["landcover"] = lc_str

    X_grid = pd.DataFrame(data, columns=feature_cols)
    pred_tl, _ = predict_tl_m2(X_grid, pipe, metadata)

    med = float(np.nanmedian(pred_tl))
    idx_2d = np.full((out_h, out_w), np.nan, dtype=np.float32)
    idx_2d[r_idx, c_idx] = (pred_tl / max(med, 1.0)) * 100.0

    dst_crs = CRS.from_epsg(4326)
    dst_transform, dst_w, dst_h = calculate_default_transform(
        ref_crs, dst_crs, out_w, out_h, *ref_bounds
    )
    dst_arr = np.full((dst_h, dst_w), np.nan, dtype=np.float32)
    reproject(
        source=idx_2d,
        destination=dst_arr,
        src_transform=ref_transform,
        src_crs=ref_crs,
        src_nodata=np.nan,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    west = dst_transform.c
    north = dst_transform.f
    east = west + dst_w * dst_transform.a
    south = north + dst_h * dst_transform.e
    bounds = [[float(south), float(west)], [float(north), float(east)]]

    vals = dst_arr[np.isfinite(dst_arr)]
    p2, p98 = [float(v) for v in np.percentile(vals, [2, 98])]
    vmin, vmax = min(p2, 95.0), max(p98, 105.0)
    uri = array_to_png_data_uri(dst_arr, "RdYlBu_r", vmin=vmin, vmax=vmax, vcenter=100.0)
    return {
        "data_uri": uri,
        "bounds": bounds,
        "vmin": round(vmin, 1),
        "vcenter": 100.0,
        "vmax": round(vmax, 1),
        "median": round(med, 0),
        "label": f"Session Preview Price Index (Median = 100 ≈ {med:,.0f} TL/m²)",
    }


# ============================================================
# 9. Upload Parsing, Validation & Offline Spatial-CV Retraining
# ============================================================
def parse_uploaded_file(file_bytes: bytes, filename: str) -> Tuple[Optional[pd.DataFrame], List[str], List[str]]:
    """
    Parse uploaded CSV or GeoJSON, strip private columns, and validate schema & coordinates.
    Returns (df_or_None, errors, warnings).
    """
    errors: List[str] = []
    warnings_list: List[str] = []
    lower = filename.lower()

    try:
        if lower.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(file_bytes))
        elif lower.endswith(".geojson") or lower.endswith(".json"):
            gj = json.loads(file_bytes.decode("utf-8"))
            if gj.get("type") != "FeatureCollection" or "features" not in gj:
                return None, ["GeoJSON must be a valid FeatureCollection with a 'features' list."], []
            rows = []
            for feat in gj["features"]:
                props = dict(feat.get("properties") or {})
                geom = feat.get("geometry") or {}
                if geom.get("type") == "Point" and isinstance(geom.get("coordinates"), (list, tuple)) and len(geom["coordinates"]) >= 2:
                    props.setdefault("longitude", geom["coordinates"][0])
                    props.setdefault("latitude", geom["coordinates"][1])
                rows.append(props)
            df = pd.DataFrame(rows)
        else:
            return None, ["Unsupported file format. Please upload a .csv or .geojson file."], []
    except Exception as exc:
        return None, [f"Failed to parse uploaded file: {exc}"], []

    if df.empty:
        return None, ["Uploaded file contains zero rows."], []

    # Privacy enforcement
    found_private = [c for c in df.columns if c.strip().lower() in FORBIDDEN_COLUMNS]
    if found_private:
        df = sanitize_export_df(df)
        warnings_list.append(
            f"Privacy filter automatically removed sensitive column(s): {', '.join(found_private)}."
        )

    # Required columns
    required_base = {"latitude", "longitude", "area_m2"}
    missing_base = required_base - set(df.columns)
    if missing_base:
        errors.append(f"Missing required column(s): {', '.join(sorted(missing_base))}.")

    if "unit_tl_m2" not in df.columns and "price_tl" not in df.columns:
        errors.append("File must include either 'unit_tl_m2' or 'price_tl' (to compute TL/m²).")

    if errors:
        return None, errors, warnings_list

    # Numeric coercion & validation
    for col in ["latitude", "longitude", "area_m2"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if "price_tl" in df.columns:
        df["price_tl"] = pd.to_numeric(df["price_tl"], errors="coerce")
    if "unit_tl_m2" in df.columns:
        df["unit_tl_m2"] = pd.to_numeric(df["unit_tl_m2"], errors="coerce")
    else:
        df["unit_tl_m2"] = np.nan

    # Fill unit_tl_m2 from price_tl / area_m2 where missing
    if "price_tl" in df.columns:
        need_unit = df["unit_tl_m2"].isna() & df["price_tl"].notna() & (df["area_m2"] > 0)
        df.loc[need_unit, "unit_tl_m2"] = df.loc[need_unit, "price_tl"] / df.loc[need_unit, "area_m2"]
    else:
        df["price_tl"] = df["unit_tl_m2"] * df["area_m2"]

    bad_coords = df["latitude"].isna() | df["longitude"].isna()
    bad_vals = (df["area_m2"].isna()) | (df["area_m2"] <= 0) | (df["unit_tl_m2"].isna()) | (df["unit_tl_m2"] <= 0)

    if bad_coords.any():
        warnings_list.append(f"Dropped {int(bad_coords.sum())} row(s) with invalid/missing latitude or longitude.")
    if bad_vals.any():
        warnings_list.append(f"Dropped {int(bad_vals.sum())} row(s) with non-positive/missing area_m2 or unit_tl_m2.")

    df = df[~(bad_coords | bad_vals)].copy().reset_index(drop=True)
    if df.empty:
        return None, ["No valid rows remain after coordinate and numeric validation."], warnings_list

    # Check Yalova bounding box (generous margin)
    in_yalova = (
        df["latitude"].between(40.40, 40.80) & df["longitude"].between(28.75, 29.70)
    )
    if not in_yalova.all():
        n_out = int((~in_yalova).sum())
        if n_out == len(df):
            return None, [
                "All uploaded coordinates fall outside the Yalova study area "
                "(expected lat 40.40–40.80, lon 28.75–29.70). Check if lat/lon are swapped."
            ], warnings_list
        warnings_list.append(
            f"Dropped {n_out} row(s) whose coordinates fall outside the Yalova study area."
        )
        df = df[in_yalova].copy().reset_index(drop=True)

    # Ensure listing_id and optional categorical defaults
    if "listing_id" not in df.columns:
        df["listing_id"] = [f"U{i+1:03d}" for i in range(len(df))]
    if "ilce" not in df.columns:
        df["ilce"] = "Uploaded"
    if "imar_durumu" not in df.columns:
        df["imar_durumu"] = "Konut"
    if "tapu_durumu" not in df.columns:
        df["tapu_durumu"] = "Müstakil Tapulu"
    if "kaks_emsal" not in df.columns:
        df["kaks_emsal"] = "Belirtilmemiş"
    if "gabari" not in df.columns:
        df["gabari"] = "Belirtilmemiş"

    return df, [], warnings_list


def retrain_offline_spatial_cv(
    uploaded_df: pd.DataFrame,
    base_listings_df: pd.DataFrame,
    sampler: RasterSampler,
    baseline_metadata: Dict[str, Any],
    merge_with_baseline: bool = True,
) -> Dict[str, Any]:
    """
    Extract missing raster features locally from data/rasters/,
    retrain LightGBM offline using Spatial Block CV (KMeans=5, GroupKFold=5),
    and return the new session pipeline, metadata, and Before vs After metrics.
    """
    up = uploaded_df.copy()
    xs, ys = _TO_UTM35.transform(up["longitude"].astype(float).values, up["latitude"].astype(float).values)
    up["x"] = xs
    up["y"] = ys

    # Sample all 18 local feature rasters for uploaded rows
    sampled = sampler.sample_points_batch_utm(xs, ys, keys=list(FEATURE_RASTER_FILES.keys()))
    for col in sampled.columns:
        if col not in up.columns or up[col].isna().all():
            up[col] = sampled[col].values
        else:
            up[col] = pd.to_numeric(up[col], errors="coerce").fillna(sampled[col])

    if merge_with_baseline:
        combined = pd.concat([sanitize_export_df(base_listings_df), up], ignore_index=True)
    else:
        combined = up.copy()

    combined = combined.dropna(subset=["unit_tl_m2", "x", "y", "area_m2"]).copy()
    combined = combined[(combined["unit_tl_m2"] > 0) & (combined["area_m2"] > 0)].reset_index(drop=True)

    if len(combined) < 15:
        raise ValueError("At least 15 valid parcels are required for 5-fold Spatial Block CV.")

    X = prepare_features_dataframe(combined, baseline_metadata)
    y_raw = combined["unit_tl_m2"].astype(float).values
    y_log = np.log1p(y_raw)

    # Spatial Block CV (KMeans=5, GroupKFold=5) matching Phase 4
    xy_scaled = StandardScaler().fit_transform(combined[["x", "y"]].values)
    n_blocks = min(5, len(combined) // 3)
    kmeans = KMeans(n_clusters=n_blocks, random_state=42, n_init=20)
    spatial_groups = kmeans.fit_predict(xy_scaled)
    gkf = GroupKFold(n_splits=n_blocks)
    splits = list(gkf.split(X, y_log, groups=spatial_groups))

    num_cols = baseline_metadata["num_cols"]
    cat_cols = baseline_metadata["cat_cols"]

    # Extract LightGBM hyperparameters from baseline metadata
    bp = baseline_metadata.get("best_params", {})
    lgbm_params = {
        k.replace("model__", ""): v
        for k, v in bp.items()
        if k.startswith("model__")
    }
    lgbm_params.update({"random_state": 42, "n_jobs": -1, "verbose": -1})

    def _make_pipe() -> Pipeline:
        prep = ColumnTransformer(
            transformers=[
                ("num", Pipeline([("imp", SimpleImputer(strategy="median"))]), num_cols),
                (
                    "cat",
                    Pipeline(
                        [
                            ("imp", SimpleImputer(strategy="most_frequent")),
                            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                        ]
                    ),
                    cat_cols,
                ),
            ],
            remainder="drop",
        )
        return Pipeline([("prep", prep), ("model", LGBMRegressor(**lgbm_params))])

    oof_log = np.zeros(len(X), dtype=np.float64)
    oof_tl = np.zeros(len(X), dtype=np.float64)

    for tr, va in splits:
        fold_pipe = _make_pipe()
        fold_pipe.fit(X.iloc[tr], y_log[tr])
        tr_pred = fold_pipe.predict(X.iloc[tr])
        resid_tr = np.clip(y_log[tr] - tr_pred, -4.0, 4.0)
        smear_fold = float(np.clip(np.mean(np.exp(resid_tr)), 0.85, 1.35))
        va_pred = fold_pipe.predict(X.iloc[va])
        oof_log[va] = va_pred
        oof_tl[va] = backtransform(va_pred, smear=smear_fold)

    r2_log = float(r2_score(y_log, oof_log))
    r2_tl = float(r2_score(y_raw, oof_tl))
    rmse_tl = float(root_mean_squared_error(y_raw, oof_tl))
    mae_tl = float(mean_absolute_error(y_raw, oof_tl))
    mape_pct = float(np.mean(np.abs((y_raw - oof_tl) / np.maximum(y_raw, 1e-6))) * 100.0)

    # Fit final session pipeline on all combined rows
    final_pipe = _make_pipe()
    final_pipe.fit(X, y_log)
    final_resid = np.clip(y_log - final_pipe.predict(X), -4.0, 4.0)
    final_smear = float(np.clip(np.mean(np.exp(final_resid)), 0.85, 1.35))

    today_str = datetime.date.today().isoformat()
    new_meta = json.loads(json.dumps(baseline_metadata))
    new_meta["model_version"] = "v1.1.0-session"
    new_meta["training_date"] = today_str
    new_meta["n_samples"] = int(len(combined))
    new_meta["smearing_factor"] = final_smear
    new_meta["metrics"] = {
        **baseline_metadata.get("metrics", {}),
        "Tuned_R2_log": round(r2_log, 4),
        "Tuned_R2_TL": round(r2_tl, 4),
        "Tuned_RMSE_TL": round(rmse_tl, 1),
        "Tuned_MAE_TL": round(mae_tl, 1),
        "Tuned_MAPE_pct": round(mape_pct, 2),
    }

    base_m = baseline_metadata.get("metrics", {})
    comparison_df = pd.DataFrame(
        [
            {
                "Stage": "Before (Baseline)",
                "Model Version": baseline_metadata.get("model_version", "v1.0.0"),
                "Date": baseline_metadata.get("training_date", ""),
                "Samples (N)": baseline_metadata.get("n_samples", len(base_listings_df)),
                "Spatial CV R² (log)": base_m.get("Tuned_R2_log"),
                "Spatial CV R² (TL/m²)": base_m.get("Tuned_R2_TL"),
                "Spatial CV RMSE (TL/m²)": base_m.get("Tuned_RMSE_TL"),
                "Spatial CV MAE (TL/m²)": base_m.get("Tuned_MAE_TL"),
            },
            {
                "Stage": "After (Retrained)",
                "Model Version": new_meta["model_version"],
                "Date": today_str,
                "Samples (N)": int(len(combined)),
                "Spatial CV R² (log)": round(r2_log, 4),
                "Spatial CV R² (TL/m²)": round(r2_tl, 4),
                "Spatial CV RMSE (TL/m²)": round(rmse_tl, 1),
                "Spatial CV MAE (TL/m²)": round(mae_tl, 1),
            },
        ]
    )

    return {
        "pipeline": final_pipe,
        "metadata": new_meta,
        "combined_df": sanitize_export_df(combined),
        "comparison_df": comparison_df,
    }


def save_model_as_baseline(pipe: Any, metadata: Dict[str, Any]) -> None:
    """Explicitly overwrite baseline model files only after user confirmation."""
    meta_to_save = dict(metadata)
    if str(meta_to_save.get("model_version", "")).endswith("-session"):
        meta_to_save["model_version"] = "v1.1.0"
    joblib.dump(pipe, MODEL_PATH)
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(meta_to_save, f, ensure_ascii=False, indent=2)


# ============================================================
# 10. Privacy-Safe CSV & GeoJSON Export Helpers
# ============================================================
def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    clean = sanitize_export_df(df)
    return clean.to_csv(index=False).encode("utf-8-sig")


def df_to_geojson_bytes(
    df: pd.DataFrame, lat_col: str = "latitude", lon_col: str = "longitude"
) -> bytes:
    clean = sanitize_export_df(df)
    features = []
    for _, row in clean.iterrows():
        lat = row.get(lat_col)
        lon = row.get(lon_col)
        if pd.isna(lat) or pd.isna(lon):
            continue
        props: Dict[str, Any] = {}
        for col, val in row.items():
            if col in (lat_col, lon_col):
                continue
            if pd.isna(val):
                props[col] = None
            elif isinstance(val, (np.integer,)):
                props[col] = int(val)
            elif isinstance(val, (np.floating,)):
                props[col] = float(val) if np.isfinite(val) else None
            elif isinstance(val, (np.bool_,)):
                props[col] = bool(val)
            else:
                props[col] = val
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [float(lon), float(lat)],
                },
                "properties": props,
            }
        )
    fc = {"type": "FeatureCollection", "features": features}
    return json.dumps(fc, ensure_ascii=False, indent=2).encode("utf-8")
