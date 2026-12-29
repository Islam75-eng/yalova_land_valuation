"""
Production Standalone Offline GIS & ML Backend Engine (v2.0.0)
for the Yalova Land Parcel Valuation Decision Support System.

Course: CME434 — Geographic Information Systems, Karabük University
Group: rex | Students: Eslam Magdi Radi Galal (2210213613), Fathi Abdelrahman Abdelrahman Ahmed (2210213551)
Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab

Strict Guardrails:
  - 100% real local v2.0.0 models, 30 m GeoTIFFs, vectors, and outputs.
  - Zero runtime network/API calls (GEE, Google Maps, OSM).
  - Privacy-safe: strips `ilan_no`, `url`, `kimden`, and related fields everywhere.
  - Low-RAM: single-pixel windowed rasterio reads (<20 ms warm), never loads
    all 17 full-resolution rasters into memory simultaneously.
  - Does NOT modify frozen v1.0.0 artifacts or models/v2/ on disk.
"""

from __future__ import annotations

import base64
import datetime
import io
import json
import math
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import folium
from folium.plugins import Fullscreen, MiniMap
import geopandas as gpd
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd
from PIL import Image
from pyproj import Transformer
import rasterio
from rasterio.crs import CRS
from rasterio.warp import Resampling, calculate_default_transform, reproject
from rasterio.windows import Window
from shapely.geometry import Point
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

# Ensure repo root is importable so pickled classes under src.model_wrappers_v2 deserialize cleanly
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.model_wrappers_v2 import CatBoostNativeWrapper, YalovaSingleModelWrapperV2

# =============================================================================
# 1. Project Identity, Paths & v2.0.0 Constants
# =============================================================================
PROJECT_TITLE = (
    "A GIS and ML-Based Land Parcel Valuation System for Decision Support (v2.0.0)"
)
COURSE = (
    "CME434 — Geographic Information Systems, Department of Computer Engineering, "
    "Karabük University"
)
GROUP_NAME = "rex"
STUDENTS = [
    "Eslam Magdi Radi Galal (2210213613)",
    "Fathi Abdelrahman Abdelrahman Ahmed (2210213551)",
]
SUPERVISOR = "Dr. Öğr. Üyesi Sohaib K. M. Abujayyab"
DISCLAIMER_TEXT = (
    "Guidance-Only Appraisal Disclaimer: All valuations, 80% CQR intervals, OOD "
    "applicability tiers, Fair-Price verdicts, SHAP explanations, and What-If "
    "scenario outputs are indicative machine-learning decision support only and "
    "do NOT constitute an official licensed real-estate appraisal, valuation report, "
    "or legal/investment advice."
)

# Directories & Artifact Paths
MODELS_V2_DIR = os.path.join(ROOT_DIR, "models", "v2")
BEST_MODEL_V2_PATH = os.path.join(MODELS_V2_DIR, "best_model_v2.joblib")
CQR_BUNDLE_V2_PATH = os.path.join(MODELS_V2_DIR, "cqr_uncertainty_v2.joblib")
META_V2_PATH = os.path.join(MODELS_V2_DIR, "model_metadata_v2.json")

RASTERS_V2_DIR = os.path.join(ROOT_DIR, "data", "rasters_v2")
OUTPUTS_V2_DIR = os.path.join(ROOT_DIR, "outputs", "v2")
OUT_RASTERS_V2_DIR = os.path.join(OUTPUTS_V2_DIR, "rasters")
OUT_FIGURES_V2_DIR = os.path.join(OUTPUTS_V2_DIR, "figures")

SELECTED_FEATURES_V2_PATH = os.path.join(OUTPUTS_V2_DIR, "selected_features_v2.json")
DISTRICT_ZONAL_STATS_V2_PATH = os.path.join(OUTPUTS_V2_DIR, "district_zonal_stats_v2.csv")
MODEL_COMPARISON_V2_PATH = os.path.join(OUTPUTS_V2_DIR, "model_comparison_v2.csv")
OOF_PUBLIC_V2_PATH = os.path.join(OUTPUTS_V2_DIR, "oof_predictions_public_v2.csv")
LODO_DISTRICT_V2_PATH = os.path.join(OUTPUTS_V2_DIR, "lodo_per_district_v2.csv")
RESIDUAL_MORAN_V2_PATH = os.path.join(OUTPUTS_V2_DIR, "residual_moran_v2.csv")
SHAP_IMPORTANCE_V2_PATH = os.path.join(OUTPUTS_V2_DIR, "shap_importance_v2.csv")
PHASE3_SANITY_V2_PATH = os.path.join(OUTPUTS_V2_DIR, "phase3_sanity_check_v2.json")
PHASE4_AUDIT_V2_PATH = os.path.join(OUTPUTS_V2_DIR, "phase4_raster_audit_v2.json")

PUBLIC_LISTINGS_V2_PATH = os.path.join(
    ROOT_DIR, "data", "processed", "public_listings_v2.csv"
)
REGRESSION_DATASET_V2_PATH = os.path.join(
    ROOT_DIR, "data", "processed", "regression_dataset_v2.csv"
)
VECTORS_DIR = os.path.join(ROOT_DIR, "data", "vectors")
PROVINCE_GEOJSON_PATH = os.path.join(VECTORS_DIR, "yalova_province_osm.geojson")
DISTRICTS_GPKG_PATH = os.path.join(VECTORS_DIR, "yalova_districts_osm.gpkg")
TEMPLATE_PATH = os.path.join(ROOT_DIR, "data", "templates", "template_upload.csv")

# Standardized Reference Metrics (Phase 3 / Phase 4 v2.0.0)
PROVINCE_MEDIAN_KONUT_TL = 6264.74
GLOBAL_DUAN_SMEARING_DEFAULT = 1.017994
OOD_P95 = 4.8341
OOD_P99 = 6.1811
YALOVA_CENTER = (40.635, 29.265)
DISTRICT_ORDER = ["Merkez", "Çiftlikköy", "Çınarcık", "Altınova", "Armutlu", "Termal"]

# Keyless Public Basemap & Label Tile URLs (Zero API Keys, Zero CartoDB)
ESRI_LIGHT_GRAY_BASE_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/"
    "World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}"
)
ESRI_WORLD_IMAGERY_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/"
    "World_Imagery/MapServer/tile/{z}/{y}/{x}"
)
OSM_STANDARD_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
ESRI_LIGHT_GRAY_REF_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/"
    "World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}"
)

# Privacy Blocklist (case-insensitive column stripping)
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

# Parcel Categorical Domain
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

# Human-readable labels for all 26 v2.0.0 model features (selected_features_v2.json)
FEATURE_LABELS: Dict[str, str] = {
    "log_area_m2": "Parcel Area (log m²)",
    "kaks_emsal_num": "FAR / Emsal (KAKS)",
    "has_emsal": "Has Emsal Specified",
    "gabari_num": "Max Building Height (Gabari, m)",
    "has_gabari": "Has Gabari Specified",
    "is_imarli": "Zoned / Developable (İmarlı)",
    "is_mustakil": "Independent Title (Müstakil Tapu)",
    "ndvi_buf330m": "330 m Vegetation Index (NDVI)",
    "ndbi_buf330m": "330 m Built-up Index (NDBI)",
    "mndwi": "Water Index (MNDWI)",
    "log_viirs_buf330m": "330 m Nighttime Lights (log VIIRS)",
    "elevation": "Elevation (m)",
    "slope": "Terrain Slope (°)",
    "builtup_share330m": "330 m Built-up Share",
    "builtup_prob2026": "2026 Built-up Probability",
    "log_dist_city_center": "Dist. to City Center (log m)",
    "log_dist_main_roads": "Dist. to Main Roads (log m)",
    "log_dist_public_transport": "Dist. to Public Transport (log m)",
    "log_dist_schools": "Dist. to Schools (log m)",
    "log_dist_hospitals": "Dist. to Hospitals (log m)",
    "log_dist_parks": "Dist. to Parks (log m)",
    "log_dist_coast": "Dist. to Coast (log m)",
    "log_commercial_density_500m": "500 m Commercial Density (log)",
    "imar_durumu": "Zoning Status (İmar)",
    "tapu_durumu": "Title Deed (Tapu)",
    "landcover": "ESA WorldCover Class",
}

# Exact 17 spatial input rasters from scripts/phase4_generate_maps_v2.py
# Mapping: model_feature_name -> (filename, apply_log1p, apply_tiny_noise_clip)
SPATIAL_RASTER_MAP: Dict[str, Tuple[str, bool, bool]] = {
    # Non-log numeric (7)
    "ndvi_buf330m": ("yalova_v2_ndvi_buf330m_30m.tif", False, False),
    "ndbi_buf330m": ("yalova_v2_ndbi_buf330m_30m.tif", False, False),
    "mndwi": ("yalova_v2_mndwi_30m.tif", False, False),
    "elevation": ("yalova_v2_elevation_30m.tif", False, False),
    "slope": ("yalova_v2_slope_30m.tif", False, False),
    "builtup_share330m": ("yalova_v2_builtup_share330m_30m.tif", False, True),
    "builtup_prob2026": ("yalova_v2_builtup_prob2026_30m.tif", False, True),
    # Log1p-transformed numeric (9)
    "log_viirs_buf330m": ("yalova_v2_viirs_buf330m_30m.tif", True, True),
    "log_dist_city_center": ("yalova_v2_dist_city_center_30m.tif", True, True),
    "log_dist_main_roads": ("yalova_v2_dist_main_roads_30m.tif", True, True),
    "log_dist_public_transport": ("yalova_v2_dist_public_transport_30m.tif", True, True),
    "log_dist_schools": ("yalova_v2_dist_schools_30m.tif", True, True),
    "log_dist_hospitals": ("yalova_v2_dist_hospitals_30m.tif", True, True),
    "log_dist_parks": ("yalova_v2_dist_parks_30m.tif", True, True),
    "log_dist_coast": ("yalova_v2_dist_coast_30m.tif", True, True),
    "log_commercial_density_500m": ("yalova_v2_commercial_density_500m_30m.tif", True, True),
    # Categorical (1)
    "landcover": ("yalova_v2_landcover_30m.tif", False, False),
}

# Raw spatial column name -> model feature name (inverse lookup helper)
RAW_SPATIAL_KEY_MAP: Dict[str, str] = {
    "ndvi_buf330m": "ndvi_buf330m",
    "ndbi_buf330m": "ndbi_buf330m",
    "mndwi": "mndwi",
    "elevation": "elevation",
    "slope": "slope",
    "builtup_share330m": "builtup_share330m",
    "builtup_prob2026": "builtup_prob2026",
    "viirs_buf330m": "log_viirs_buf330m",
    "dist_city_center": "log_dist_city_center",
    "dist_main_roads": "log_dist_main_roads",
    "dist_public_transport": "log_dist_public_transport",
    "dist_schools": "log_dist_schools",
    "dist_hospitals": "log_dist_hospitals",
    "dist_parks": "log_dist_parks",
    "dist_coast": "log_dist_coast",
    "commercial_density_500m": "log_commercial_density_500m",
    "landcover": "landcover",
}

MODEL_TO_RAW_SPATIAL_KEY: Dict[str, str] = {v: k for k, v in RAW_SPATIAL_KEY_MAP.items()}

# Precomputed v2.0.0 30 m surface rasters under outputs/v2/rasters/
PRECOMPUTED_SURFACE_RASTERS: Dict[str, str] = {
    "pred_konut_tl": "yalova_v2_predicted_price_konut_30m.tif",
    "pred_tarla_tl": "yalova_v2_predicted_price_tarla_30m.tif",
    "price_index": "yalova_v2_price_index_konut_30m.tif",
    "cqr_p10_tl": "yalova_v2_cqr_p10_30m.tif",
    "cqr_p90_tl": "yalova_v2_cqr_p90_30m.tif",
    "cqr_ratio": "yalova_v2_cqr_uncertainty_ratio_30m.tif",
    "ood_dist": "yalova_v2_ood_distance_30m.tif",
}

OVERLAY_LAYER_OPTIONS: Dict[str, str] = {
    "predicted_price": "Predicted Konut Price (TL/m²)",
    "price_index": "Price Index (Median = 100)",
    "cqr_ratio": "CQR Uncertainty Ratio (P90 / P10)",
    "ood_tiers": "OOD Applicability Tiers",
    "zoning_premium": "Zoning Premium (Konut / Tarla)",
}

PUBLICATION_MAP_FIGURES: List[Tuple[str, str]] = [
    ("Predicted Konut Price (30 m)", "yalova_v2_predicted_price_map.png"),
    ("Relative Land Price Index (Median = 100)", "yalova_v2_price_index_map.png"),
    ("CQR Uncertainty & OOD Applicability", "yalova_v2_uncertainty_ood_map.png"),
    ("Zoning Premium (Konut / Tarla)", "yalova_v2_zoning_premium_map.png"),
]

PUBLICATION_DIAGNOSTIC_FIGURES: List[Tuple[str, str]] = [
    ("Model Comparison (Spatial CV)", "model_comparison_v2.png"),
    ("Model Diagnostics (Residuals & Calibration)", "model_diagnostics_v2.png"),
    ("Residual Moran's I Reduction", "residual_moran_comparison_v2.png"),
    ("Spatial Autocorrelation (Moran & LISA)", "moran_lisa_v2.png"),
    ("LODO Per-District Performance", "lodo_district_performance_v2.png"),
    ("Global TreeSHAP Importance Bar", "shap_importance_bar_v2.png"),
    ("Global TreeSHAP Summary Beeswarm", "shap_summary_v2.png"),
]

# Coordinate transformers (EPSG:4326 <-> EPSG:32635)
_TO_UTM35 = Transformer.from_crs("EPSG:4326", "EPSG:32635", always_xy=True)
_TO_WGS84 = Transformer.from_crs("EPSG:32635", "EPSG:4326", always_xy=True)


# =============================================================================
# 2. Core Helpers (Coordinates, Parsing, Transforms, Privacy)
# =============================================================================
def latlon_to_utm35(lat: float, lon: float) -> Tuple[float, float]:
    """Convert WGS84 (lat, lon) to EPSG:32635 (x, y) meters."""
    x, y = _TO_UTM35.transform(float(lon), float(lat))
    return float(x), float(y)


def utm35_to_latlon(x: float, y: float) -> Tuple[float, float]:
    """Convert EPSG:32635 (x, y) meters to WGS84 (lat, lon)."""
    lon, lat = _TO_WGS84.transform(float(x), float(y))
    return float(lat), float(lon)


def sanitize_export_df(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly drop any privacy-sensitive columns before UI display, logs, or downloads."""
    drop_cols = [c for c in df.columns if str(c).strip().lower() in FORBIDDEN_COLUMNS]
    return df.drop(columns=drop_cols, errors="ignore").copy()


def assert_no_forbidden_columns(df: pd.DataFrame) -> None:
    """Raise AssertionError if any forbidden privacy column is present."""
    found = [c for c in df.columns if str(c).strip().lower() in FORBIDDEN_COLUMNS]
    if found:
        raise AssertionError(f"Privacy violation: forbidden columns present: {found}")


def parse_building_param(val: Any, max_reasonable: float = 200.0) -> float:
    """Parse numeric building parameter (kaks_emsal or gabari), handling Turkish strings."""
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


def clean_landcover_code(val: Any) -> str:
    """Cast ESA WorldCover value to a clean integer string (e.g., '10', never '10.0')."""
    if val is None:
        return "MISSING"
    if isinstance(val, str):
        s = val.strip()
        if s == "" or s.lower() in {"nan", "none", "<na>", "missing"}:
            return "MISSING"
        try:
            return str(int(round(float(s))))
        except Exception:
            return s
    try:
        f = float(val)
        if not np.isfinite(f):
            return "MISSING"
        return str(int(round(f)))
    except Exception:
        return "MISSING"


def format_landcover(val: Any) -> str:
    code = clean_landcover_code(val)
    if code == "MISSING":
        return "N/A"
    return LANDCOVER_LABELS.get(code, f"Class {code}")


def log_to_tl_v2(
    pred_log: np.ndarray | float, smear: float = GLOBAL_DUAN_SMEARING_DEFAULT
) -> np.ndarray | float:
    """Exact Phase 3/4 v2.0.0 back-transformation with global Duan smearing."""
    arr = np.asarray(pred_log, dtype=np.float64)
    res = np.maximum(np.expm1(np.clip(arr, -5.0, 15.0)) * float(smear), 1.0)
    if np.ndim(pred_log) == 0:
        return float(res)
    return res


def classify_ood_tier(
    ood_dist: float, p95: float = OOD_P95, p99: float = OOD_P99
) -> Tuple[str, str]:
    """Return (ood_tier_label, badge_hex_color) for a mean 5-NN distance."""
    if not np.isfinite(ood_dist):
        return "Unknown", "#64748b"
    if ood_dist <= float(p95):
        return "In-Domain", "#15803d"
    if ood_dist <= float(p99):
        return "Moderate OOD", "#d97706"
    return "High Extrapolation", "#dc2626"


def classify_fair_price(diff_pct: float) -> str:
    """Standard ±15% Fair-Price threshold classification."""
    if not np.isfinite(diff_pct):
        return "Unknown"
    if diff_pct < -15.0:
        return "Underpriced (< -15%)"
    if diff_pct > 15.0:
        return "Overpriced (> +15%)"
    return "Fair (-15% to +15%)"


def classify_cqr_status(asking_tl_m2: float, p10_tl: float, p90_tl: float) -> str:
    """Classify asking TL/m² relative to the calibrated 80% CQR band."""
    if not (np.isfinite(asking_tl_m2) and np.isfinite(p10_tl) and np.isfinite(p90_tl)):
        return "Unknown"
    if asking_tl_m2 < p10_tl:
        return "Below P10 (Strong Bargain Signal)"
    if asking_tl_m2 > p90_tl:
        return "Above P90 (Premium / Outlier Price)"
    return "Inside 80% CQR Band"


def fair_price_color(label: str) -> str:
    if label.startswith("Underpriced"):
        return "#10b981"
    if label.startswith("Overpriced"):
        return "#ef4444"
    return "#f59e0b"


def cqr_status_color(label: str) -> str:
    if label.startswith("Below P10"):
        return "#0f766e"
    if label.startswith("Above P90"):
        return "#b91c1c"
    return "#2563eb"


def transform_spatial_value(model_feat: str, raw_val: float) -> Any:
    """Apply exact v2.0.0 transform (tiny-noise clip + log1p or clean landcover cast)."""
    _, apply_log1p, clip_tiny = SPATIAL_RASTER_MAP[model_feat]
    if model_feat == "landcover":
        return clean_landcover_code(raw_val)
    if raw_val is None or not np.isfinite(raw_val):
        return np.nan
    v = float(raw_val)
    if clip_tiny and abs(v) < 1e-7:
        v = 0.0
    if apply_log1p:
        return float(np.log1p(max(v, 0.0)))
    return v


# =============================================================================
# 3. Artifact, Table & Vector Loaders
# =============================================================================
def load_model_bundle_v2() -> Tuple[Any, Any, Dict[str, Any], Dict[str, Any]]:
    """Load frozen v2.0.0 model, CQR+OOD bundle, metadata, and selected feature contract."""
    if ROOT_DIR not in sys.path:
        sys.path.insert(0, ROOT_DIR)
    with open(META_V2_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    with open(SELECTED_FEATURES_V2_PATH, "r", encoding="utf-8") as f:
        selected_features = json.load(f)
    model = joblib.load(BEST_MODEL_V2_PATH)
    cqr_bundle = joblib.load(CQR_BUNDLE_V2_PATH)
    return model, cqr_bundle, metadata, selected_features


def load_diagnostics_tables_v2() -> Dict[str, Any]:
    """Load real Phase 3/4 evaluation tables and JSON audit summaries."""
    out: Dict[str, Any] = {
        "district_zonal_stats": pd.read_csv(DISTRICT_ZONAL_STATS_V2_PATH),
        "model_comparison": pd.read_csv(MODEL_COMPARISON_V2_PATH),
        "oof_public": sanitize_export_df(pd.read_csv(OOF_PUBLIC_V2_PATH)),
        "lodo_district": pd.read_csv(LODO_DISTRICT_V2_PATH),
        "residual_moran": pd.read_csv(RESIDUAL_MORAN_V2_PATH),
        "shap_importance": pd.read_csv(SHAP_IMPORTANCE_V2_PATH),
    }
    with open(PHASE3_SANITY_V2_PATH, "r", encoding="utf-8") as f:
        out["phase3_sanity"] = json.load(f)
    with open(PHASE4_AUDIT_V2_PATH, "r", encoding="utf-8") as f:
        out["phase4_audit"] = json.load(f)
    return out


def load_vectors_wgs84() -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Load OSM province and 6-district polygons in EPSG:4326, merged with zonal stats & listing counts."""
    prov = gpd.read_file(PROVINCE_GEOJSON_PATH)
    if prov.crs is None or prov.crs.to_epsg() != 4326:
        prov = prov.to_crs("EPSG:4326")
    prov = prov.copy()
    prov["geometry"] = prov["geometry"].simplify(0.0004, preserve_topology=True)

    dist = gpd.read_file(DISTRICTS_GPKG_PATH)
    if dist.crs is None or dist.crs.to_epsg() != 4326:
        dist = dist.to_crs("EPSG:4326")
    dist = dist.copy()
    dist["geometry"] = dist["geometry"].simplify(0.0004, preserve_topology=True)

    if os.path.isfile(DISTRICT_ZONAL_STATS_V2_PATH):
        zonal = pd.read_csv(DISTRICT_ZONAL_STATS_V2_PATH)
        zonal_sub = zonal[zonal["district"] != "All Yalova"].copy()
        dist = dist.merge(
            zonal_sub, left_on="ilce_osm", right_on="district", how="left"
        )

    if os.path.isfile(PUBLIC_LISTINGS_V2_PATH):
        pub_counts = (
            pd.read_csv(PUBLIC_LISTINGS_V2_PATH, usecols=["ilce"])["ilce"]
            .value_counts()
            .rename_axis("ilce_osm")
            .reset_index(name="n_listings")
        )
        dist = dist.merge(pub_counts, on="ilce_osm", how="left")
        dist["n_listings"] = dist["n_listings"].fillna(0).astype(int)
    else:
        dist["n_listings"] = 0

    return prov, dist


def _round_geojson_coords(obj: Any, precision: int = 5) -> Any:
    if isinstance(obj, list):
        if obj and isinstance(obj[0], (int, float)):
            return [round(float(v), precision) for v in obj]
        return [_round_geojson_coords(item, precision) for item in obj]
    return obj


def prepare_map_geometries_v2(
    prov_gdf: Optional[gpd.GeoDataFrame] = None,
    dist_gdf: Optional[gpd.GeoDataFrame] = None,
) -> Dict[str, Any]:
    """Build lightweight pre-serialized WGS84 GeoJSON payloads (<40 KB for 6 districts)."""
    if prov_gdf is None or dist_gdf is None:
        p_load, d_load = load_vectors_wgs84()
        prov_gdf = p_load if prov_gdf is None else prov_gdf
        dist_gdf = d_load if dist_gdf is None else dist_gdf

    prov_features = []
    for _, row in prov_gdf.iterrows():
        if row.geometry is None or row.geometry.is_empty:
            continue
        geom = row.geometry.__geo_interface__
        prov_features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": geom["type"],
                    "coordinates": _round_geojson_coords(geom["coordinates"], 5),
                },
                "properties": {},
            }
        )
    province_geojson = {"type": "FeatureCollection", "features": prov_features}

    dist_features = []
    for _, row in dist_gdf.iterrows():
        if row.geometry is None or row.geometry.is_empty:
            continue
        geom = row.geometry.__geo_interface__
        med_tl = row.get("pred_median_tl", np.nan)
        idx_val = row.get("price_index_median", np.nan)
        in_dom = row.get("pct_in_domain", np.nan)
        n_lst = int(row.get("n_listings", 0)) if pd.notna(row.get("n_listings", 0)) else 0
        dist_features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": geom["type"],
                    "coordinates": _round_geojson_coords(geom["coordinates"], 5),
                },
                "properties": {
                    "ilce_osm": str(row.get("ilce_osm", row.get("district", "Yalova"))),
                    "pred_median_fmt": f"{float(med_tl):,.0f} TL/m²" if pd.notna(med_tl) else "N/A",
                    "price_index_fmt": f"{float(idx_val):.1f}" if pd.notna(idx_val) else "N/A",
                    "n_listings_fmt": f"{n_lst}",
                    "pct_in_domain_fmt": f"{float(in_dom):.1f}%" if pd.notna(in_dom) else "N/A",
                },
            }
        )
    districts_geojson = {"type": "FeatureCollection", "features": dist_features}
    districts_json_bytes = json.dumps(districts_geojson, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    return {
        "province_geojson": province_geojson,
        "districts_geojson": districts_geojson,
        "districts_geojson_kb": round(len(districts_json_bytes) / 1024.0, 2),
        "n_districts": len(dist_features),
    }


def _build_map_css(use_online_tiles: bool) -> str:
    offline_bg_css = (
        ""
        if use_online_tiles
        else ".leaflet-container { background: #eef2f6 !important; }"
    )
    return f"""
    <style>
      {offline_bg_css}
      .leaflet-interactive {{
        transition: fill-opacity 150ms ease, stroke-width 150ms ease, stroke-opacity 150ms ease;
      }}
      .leaflet-control-layers {{
        background: rgba(255, 255, 255, 0.94) !important;
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        border: 1px solid rgba(15, 23, 42, 0.12) !important;
        border-radius: 10px !important;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.12) !important;
        padding: 8px 11px !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
        font-size: 12px !important;
        color: #0f172a !important;
      }}
      .leaflet-control-layers-expanded label {{
        margin-bottom: 3px !important;
        font-weight: 500;
        color: #1e293b !important;
        cursor: pointer;
      }}
      .leaflet-control-layers-separator {{
        border-top: 1px solid rgba(15, 23, 42, 0.10) !important;
        margin: 6px 0 !important;
      }}
      .leaflet-control-zoom,
      .leaflet-control-fullscreen {{
        border: 1px solid rgba(15, 23, 42, 0.12) !important;
        border-radius: 8px !important;
        overflow: hidden;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.10) !important;
      }}
      .leaflet-control-zoom a,
      .leaflet-control-fullscreen a {{
        background: rgba(255, 255, 255, 0.94) !important;
        color: #0f172a !important;
      }}
      .leaflet-control-scale-line {{
        background: rgba(255, 255, 255, 0.88) !important;
        border-color: #334155 !important;
        color: #0f172a !important;
        font-weight: 600 !important;
        font-size: 10px !important;
        border-radius: 0 0 3px 3px;
      }}
      .leaflet-control-minimap {{
        border: 2px solid rgba(255, 255, 255, 0.95) !important;
        border-radius: 8px !important;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.18) !important;
      }}
      .leaflet-tooltip.yalova-district-tooltip {{
        background: rgba(255, 255, 255, 0.92) !important;
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(15, 118, 110, 0.25) !important;
        border-radius: 10px !important;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14) !important;
        color: #0f172a !important;
        padding: 8px 11px !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
        font-size: 12px !important;
        line-height: 1.45 !important;
      }}
      .leaflet-tooltip.yalova-district-tooltip::before {{
        border-top-color: rgba(255, 255, 255, 0.92) !important;
      }}
      .yalova-floating-legend {{
        position: fixed;
        bottom: 36px;
        left: 10px;
        z-index: 900;
        background: rgba(255, 255, 255, 0.94);
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        border: 1px solid rgba(15, 23, 42, 0.12);
        border-radius: 10px;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.12);
        padding: 8px 11px;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        font-size: 11px;
        line-height: 1.38;
        color: #0f172a;
        max-width: 220px;
        pointer-events: none;
      }}
      .yalova-legend-title {{
        font-weight: 700;
        font-size: 10.5px;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #334155;
        margin-bottom: 4px;
      }}
      .yalova-legend-row {{
        display: flex;
        align-items: center;
        gap: 6px;
        margin: 2px 0;
        color: #1e293b;
        font-weight: 500;
      }}
      .yalova-legend-dot {{
        width: 9px;
        height: 9px;
        border-radius: 50%;
        border: 1.2px solid #ffffff;
        box-shadow: 0 0 0 1px rgba(15, 23, 42, 0.22);
        flex-shrink: 0;
      }}
    </style>
    """


def _build_floating_legend_html(
    include_listings: bool,
    overlay_info: Optional[Dict[str, Any]],
) -> str:
    sections: List[str] = []
    if include_listings:
        sections.append(
            "<div class='yalova-legend-title'>Value Class (±15%)</div>"
            "<div class='yalova-legend-row'><span class='yalova-legend-dot' style='background:#10b981;'></span>Underpriced (&lt; −15%)</div>"
            "<div class='yalova-legend-row'><span class='yalova-legend-dot' style='background:#f59e0b;'></span>Fair (−15% to +15%)</div>"
            "<div class='yalova-legend-row'><span class='yalova-legend-dot' style='background:#ef4444;'></span>Overpriced (&gt; +15%)</div>"
        )

    if overlay_info is not None:
        sep = (
            "<div style='border-top:1px solid rgba(15,23,42,0.1);margin:6px 0 5px;'></div>"
            if sections
            else ""
        )
        title = overlay_info.get("label", "30 m Overlay")
        if overlay_info.get("legend_type") == "discrete":
            items = "".join(
                f"<div class='yalova-legend-row'>"
                f"<span style='width:10px;height:10px;border-radius:2px;background:{col};"
                f"display:inline-block;flex-shrink:0;'></span>{lbl}</div>"
                for lbl, col in overlay_info.get("legend_items", [])
            )
            sections.append(f"{sep}<div class='yalova-legend-title'>{title}</div>{items}")
        elif overlay_info.get("legend_type") == "diverging":
            sections.append(
                f"{sep}<div class='yalova-legend-title'>{title}</div>"
                f"<div style='height:8px;width:100%;border-radius:4px;margin:3px 0 2px;"
                f"background:{overlay_info['gradient_css']};'></div>"
                f"<div style='display:flex;justify-content:space-between;font-size:9.5px;color:#475569;font-weight:600;'>"
                f"<span>{overlay_info['vmin']:,.0f}</span><span>100</span><span>{overlay_info['vmax']:,.0f}</span></div>"
            )
        else:
            unit = overlay_info.get("unit", "")
            fmt = ",.0f" if unit == "TL/m²" else ",.2f"
            sections.append(
                f"{sep}<div class='yalova-legend-title'>{title}</div>"
                f"<div style='height:8px;width:100%;border-radius:4px;margin:3px 0 2px;"
                f"background:{overlay_info['gradient_css']};'></div>"
                f"<div style='display:flex;justify-content:space-between;font-size:9.5px;color:#475569;font-weight:600;'>"
                f"<span>{overlay_info['vmin']:{fmt}}</span>"
                f"<span>{overlay_info['vmax']:{fmt}} {unit}</span></div>"
            )

    if not sections:
        return ""
    return f"<div class='yalova-floating-legend'>{''.join(sections)}</div>"


def build_yalova_map_v2(
    center: Tuple[float, float] = YALOVA_CENTER,
    zoom: int = 11,
    use_online_tiles: bool = True,
    map_geometries: Optional[Dict[str, Any]] = None,
    listings_df: Optional[pd.DataFrame] = None,
    show_listings: bool = True,
    show_districts: bool = True,
    overlay_info: Optional[Dict[str, Any]] = None,
    overlay_opacity: float = 0.65,
    selected_point: Optional[Tuple[float, float]] = None,
    selected_point_tooltip: Optional[str] = None,
    active_districts: Optional[List[str]] = None,
    show_layer_control: bool = True,
    layer_control_collapsed: bool = False,
    show_minimap: bool = True,
    minimap_minimized: bool = False,
    show_legend: bool = True,
    extra_markers: Optional[List[Dict[str, Any]]] = None,
) -> folium.Map:
    """Build a fast, keyless, canvas-accelerated interactive Folium map for Yalova v2.0.0."""
    geoms = map_geometries if map_geometries is not None else prepare_map_geometries_v2()

    m = folium.Map(
        location=[float(center[0]), float(center[1])],
        zoom_start=int(zoom),
        tiles=None,
        prefer_canvas=True,
        control_scale=True,
    )

    # Custom panes enforce strict visual + click priority
    folium.map.CustomPane("offline_base_pane", z_index=380, pointer_events=False).add_to(m)
    folium.map.CustomPane("districts_pane", z_index=420, pointer_events=True).add_to(m)
    folium.map.CustomPane("labels_pane", z_index=480, pointer_events=False).add_to(m)
    folium.map.CustomPane("listings_pane", z_index=520, pointer_events=True).add_to(m)
    folium.map.CustomPane("focus_pane", z_index=620, pointer_events=True).add_to(m)

    # Keyless basemaps (Online) OR neutral offline vector base (Offline)
    if use_online_tiles:
        folium.TileLayer(
            tiles=ESRI_LIGHT_GRAY_BASE_URL,
            attr="Esri, HERE, Garmin, © OpenStreetMap",
            name="🗺️ Light Gray Canvas",
            overlay=False,
            control=True,
            show=True,
            max_zoom=16,
        ).add_to(m)
        folium.TileLayer(
            tiles=ESRI_WORLD_IMAGERY_URL,
            attr="Esri, Maxar, Earthstar Geographics",
            name="🛰️ Satellite Imagery",
            overlay=False,
            control=True,
            show=False,
            max_zoom=18,
        ).add_to(m)
        folium.TileLayer(
            tiles=OSM_STANDARD_URL,
            attr="© OpenStreetMap contributors",
            name="🌍 OpenStreetMap",
            overlay=False,
            control=True,
            show=False,
            max_zoom=19,
        ).add_to(m)
    else:
        folium.GeoJson(
            data=geoms["province_geojson"],
            name="Yalova Land Mask (Offline)",
            overlay=False,
            control=False,
            show=True,
            pane="offline_base_pane",
            style_function=lambda _: {
                "fillColor": "#f8fafc",
                "color": "#64748b",
                "weight": 1.35,
                "opacity": 0.85,
                "fillOpacity": 0.90,
            },
        ).add_to(m)

    # Optional 30 m Raster Surface overlay (sits in default overlayPane zIndex=400)
    if overlay_info is not None:
        folium.raster_layers.ImageOverlay(
            image=overlay_info["data_uri"],
            bounds=overlay_info["bounds"],
            opacity=float(overlay_opacity),
            name=f"🌡️ {overlay_info['label']}",
            overlay=True,
            control=True,
            show=True,
            interactive=False,
            cross_origin=False,
        ).add_to(m)

    # Interactive 6-District polygon layer (hover tooltip, NO blocking popup)
    if show_districts and geoms.get("districts_geojson"):
        active_set = {str(d).strip() for d in (active_districts or []) if d}

        def _district_style(feature: Dict[str, Any]) -> Dict[str, Any]:
            dname = str((feature.get("properties") or {}).get("ilce_osm", ""))
            if dname in active_set:
                return {
                    "fillColor": "#0ea5e9",
                    "fillOpacity": 0.09,
                    "color": "#0284c7",
                    "weight": 2.0,
                    "opacity": 0.90,
                }
            return {
                "fillColor": "#0ea5e9",
                "fillOpacity": 0.02,
                "color": "#64748b",
                "weight": 1.2,
                "opacity": 0.65,
            }

        def _district_highlight(_feature: Dict[str, Any]) -> Dict[str, Any]:
            return {
                "fillColor": "#14b8a6",
                "fillOpacity": 0.18,
                "color": "#0f766e",
                "weight": 2.4,
                "opacity": 0.95,
            }

        tooltip = folium.GeoJsonTooltip(
            fields=[
                "ilce_osm",
                "pred_median_fmt",
                "price_index_fmt",
                "n_listings_fmt",
                "pct_in_domain_fmt",
            ],
            aliases=[
                "District",
                "Median Konut",
                "Price Index",
                "Listings (n)",
                "In-Domain",
            ],
            sticky=True,
            labels=True,
            class_name="yalova-district-tooltip",
        )
        folium.GeoJson(
            data=geoms["districts_geojson"],
            name="🏛️ Yalova Districts (Hover)",
            overlay=True,
            control=True,
            show=True,
            pane="districts_pane",
            zoom_on_click=False,
            style_function=_district_style,
            highlight_function=_district_highlight,
            tooltip=tooltip,
        ).add_to(m)

    # Keyless Place Labels overlay (non-blocking pointer-events: none)
    if use_online_tiles:
        folium.TileLayer(
            tiles=ESRI_LIGHT_GRAY_REF_URL,
            attr="Esri",
            name="🏷️ Place Labels",
            overlay=True,
            control=True,
            show=True,
            max_zoom=16,
            pane="labels_pane",
        ).add_to(m)

    # Listings CircleMarkers (higher pane zIndex=520)
    has_listings = listings_df is not None and not listings_df.empty
    if has_listings:
        clean_df = sanitize_export_df(listings_df).dropna(subset=["latitude", "longitude"])
        fg = folium.FeatureGroup(
            name="📍 Listings (Value Class)",
            overlay=True,
            control=True,
            show=bool(show_listings),
        )
        for _, r in clean_df.iterrows():
            fp = str(r.get("fair_price_class", "Fair (-15% to +15%)"))
            col = fair_price_color(fp)
            ood_t = str(r.get("ood_tier", "In-Domain"))
            lid = r.get("listing_id", "")
            ilce = r.get("ilce", "")
            imar = r.get("imar_durumu", "N/A")
            area_val = float(r.get("area_m2", np.nan)) if pd.notna(r.get("area_m2", np.nan)) else np.nan
            ask_val = float(r.get("unit_tl_m2", np.nan)) if pd.notna(r.get("unit_tl_m2", np.nan)) else np.nan
            pred_val = float(r.get("pred_tl_m2", np.nan)) if pd.notna(r.get("pred_tl_m2", np.nan)) else np.nan
            diff_val = float(r.get("diff_pct", np.nan)) if pd.notna(r.get("diff_pct", np.nan)) else np.nan
            p10_val = float(r.get("p10_cqr_tl", np.nan)) if pd.notna(r.get("p10_cqr_tl", np.nan)) else np.nan
            p90_val = float(r.get("p90_cqr_tl", np.nan)) if pd.notna(r.get("p90_cqr_tl", np.nan)) else np.nan

            area_str = f"{area_val:,.0f} m²" if np.isfinite(area_val) else "N/A"
            ask_str = f"{ask_val:,.0f} TL/m²" if np.isfinite(ask_val) else "N/A"
            pred_str = f"{pred_val:,.0f} TL/m²" if np.isfinite(pred_val) else "N/A"
            diff_str = f"{diff_val:+.1f}%" if np.isfinite(diff_val) else "N/A"
            cqr_str = f"{p10_val:,.0f} – {p90_val:,.0f}" if (np.isfinite(p10_val) and np.isfinite(p90_val)) else "N/A"

            popup_html = (
                f"<div style='font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;"
                f"font-size:12px;min-width:215px;line-height:1.45;color:#0f172a;'>"
                f"<b>Listing {lid}</b> ({ilce})<br>"
                f"Zoning: <b>{imar}</b> | Area: <b>{area_str}</b><br>"
                f"Asking: <b>{ask_str}</b><br>"
                f"Pred: <b>{pred_str}</b> ({diff_str})<br>"
                f"80% CQR: <b>{cqr_str}</b><br>"
                f"OOD: <b>{ood_t}</b><br>"
                f"<span style='color:{col};font-weight:700;'>{fp}</span>"
                f"</div>"
            )
            folium.CircleMarker(
                location=[float(r["latitude"]), float(r["longitude"])],
                radius=5.2,
                color="#ffffff",
                weight=1.2,
                opacity=0.95,
                fill=True,
                fill_color=col,
                fill_opacity=0.88,
                pane="listings_pane",
                popup=folium.Popup(popup_html, max_width=270),
                tooltip=f"{lid} | {ilce} | {imar} | {ask_str} ({diff_str})",
            ).add_to(fg)
        fg.add_to(m)

    # Extra markers & connecting dashed lines (e.g. What-If facility pins)
    if extra_markers:
        for item in extra_markers:
            lat_e, lon_e = float(item["lat"]), float(item["lon"])
            color_e = str(item.get("color", "#7c3aed"))
            label_e = str(item.get("tooltip", "Marker"))
            line_from = item.get("line_from")
            if line_from is not None:
                folium.PolyLine(
                    locations=[[float(line_from[0]), float(line_from[1])], [lat_e, lon_e]],
                    color=color_e,
                    weight=2.2,
                    dash_array="6,6",
                    opacity=0.9,
                    pane="focus_pane",
                ).add_to(m)
            folium.CircleMarker(
                location=[lat_e, lon_e],
                radius=7.5,
                color="#ffffff",
                weight=2.0,
                opacity=1.0,
                fill=True,
                fill_color=color_e,
                fill_opacity=0.95,
                pane="focus_pane",
                tooltip=label_e,
            ).add_to(m)

    # Dual-ring luxury focus marker for selected coordinate (top pane zIndex=620)
    if selected_point is not None:
        slat, slon = float(selected_point[0]), float(selected_point[1])
        folium.CircleMarker(
            location=[slat, slon],
            radius=14,
            color="#0284c7",
            weight=1.5,
            opacity=0.85,
            fill=True,
            fill_color="#0ea5e9",
            fill_opacity=0.22,
            interactive=False,
            pane="focus_pane",
        ).add_to(m)
        folium.CircleMarker(
            location=[slat, slon],
            radius=6,
            color="#ffffff",
            weight=2.2,
            opacity=1.0,
            fill=True,
            fill_color="#0284c7",
            fill_opacity=0.95,
            pane="focus_pane",
            tooltip=selected_point_tooltip or f"Selected Point ({slat:.5f}, {slon:.5f})",
        ).add_to(m)

    # Cartographic chrome: Fullscreen + MiniMap (online only) + LayerControl
    Fullscreen(
        position="topleft",
        title="Fullscreen Map",
        title_cancel="Exit Fullscreen",
        force_separate_button=True,
    ).add_to(m)

    if use_online_tiles and show_minimap:
        minimap_tiles = folium.TileLayer(
            tiles=OSM_STANDARD_URL,
            attr="© OpenStreetMap contributors",
            max_zoom=19,
        )
        MiniMap(
            tile_layer=minimap_tiles,
            toggle_display=True,
            minimized=bool(minimap_minimized),
            position="bottomright",
            width=155,
            height=115,
            zoom_level_offset=-4,
        ).add_to(m)

    if show_layer_control:
        folium.LayerControl(
            position="topright",
            collapsed=bool(layer_control_collapsed),
            autoZIndex=False,
        ).add_to(m)

    # Inject refined CSS and optional floating bottom-left legend card
    m.get_root().header.add_child(folium.Element(_build_map_css(use_online_tiles)))
    if show_legend:
        legend_html = _build_floating_legend_html(
            include_listings=bool(has_listings and show_listings),
            overlay_info=overlay_info,
        )
        if legend_html:
            m.get_root().html.add_child(folium.Element(legend_html))

    return m


def load_public_listings_v2() -> pd.DataFrame:
    """Merge anonymized public_listings_v2.csv with regression_dataset_v2.csv (L001–L302)."""
    pub = sanitize_export_df(pd.read_csv(PUBLIC_LISTINGS_V2_PATH))
    reg = sanitize_export_df(pd.read_csv(REGRESSION_DATASET_V2_PATH))

    extra_cols = [c for c in reg.columns if c not in pub.columns or c == "listing_id"]
    merged = pub.merge(reg[extra_cols], on="listing_id", how="inner")
    if "landcover" in merged.columns:
        merged["landcover"] = merged["landcover"].apply(clean_landcover_code)

    merged = sanitize_export_df(merged)
    assert_no_forbidden_columns(merged)
    return merged


# =============================================================================
# 4. Fast Low-RAM On-Demand Raster Sampler (<20 ms warm per point)
# =============================================================================
class RasterSamplerV2:
    """Holds lightweight rasterio dataset handles for single-pixel windowed sampling.

    Never reads full 1105×2187 arrays into RAM simultaneously.
    """

    def __init__(
        self,
        input_rasters_dir: str = RASTERS_V2_DIR,
        output_rasters_dir: str = OUT_RASTERS_V2_DIR,
        districts_gdf_wgs84: Optional[gpd.GeoDataFrame] = None,
    ) -> None:
        self.input_rasters_dir = input_rasters_dir
        self.output_rasters_dir = output_rasters_dir
        self.input_datasets: Dict[str, rasterio.DatasetReader] = {}
        self.output_datasets: Dict[str, rasterio.DatasetReader] = {}
        self.missing_files: List[str] = []

        for feat, (fname, _, _) in SPATIAL_RASTER_MAP.items():
            path = os.path.join(input_rasters_dir, fname)
            if os.path.isfile(path):
                self.input_datasets[feat] = rasterio.open(path)
            else:
                self.missing_files.append(path)

        for key, fname in PRECOMPUTED_SURFACE_RASTERS.items():
            path = os.path.join(output_rasters_dir, fname)
            if os.path.isfile(path):
                self.output_datasets[key] = rasterio.open(path)
            else:
                self.missing_files.append(path)

        if "elevation" not in self.input_datasets:
            raise FileNotFoundError(
                f"Required base raster yalova_v2_elevation_30m.tif not found in {input_rasters_dir}"
            )

        ref = self.input_datasets["elevation"]
        self.crs = ref.crs
        self.bounds = ref.bounds
        self.shape = (ref.height, ref.width)
        self.transform = ref.transform

        # WGS84 bounding box from all 4 UTM corners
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

        if districts_gdf_wgs84 is not None:
            self.districts_gdf = districts_gdf_wgs84
        else:
            try:
                _, dist_gdf = load_vectors_wgs84()
                self.districts_gdf = dist_gdf
            except Exception:
                self.districts_gdf = None

    def close(self) -> None:
        for ds in list(self.input_datasets.values()) + list(self.output_datasets.values()):
            try:
                ds.close()
            except Exception:
                pass
        self.input_datasets.clear()
        self.output_datasets.clear()

    def _read_single_pixel(self, ds: rasterio.DatasetReader, row: int, col: int) -> float:
        try:
            win = Window(col, row, 1, 1)
            raw = float(ds.read(1, window=win)[0, 0])
            nodata = ds.nodata
            if not np.isfinite(raw):
                return np.nan
            if nodata is not None and not np.isnan(nodata) and np.isclose(raw, float(nodata), atol=1e-3):
                return np.nan
            return raw
        except Exception:
            return np.nan

    def lookup_district(self, lat: float, lon: float) -> str:
        if self.districts_gdf is None or self.districts_gdf.empty:
            return "Yalova"
        pt = Point(float(lon), float(lat))
        for _, row in self.districts_gdf.iterrows():
            geom = row.geometry
            if geom is not None and geom.contains(pt):
                return str(row.get("ilce_osm", row.get("district", "Yalova")))
        # Nearest-polygon fallback for coastal edge pixels
        best_name = "Yalova"
        best_dist = float("inf")
        for _, row in self.districts_gdf.iterrows():
            geom = row.geometry
            if geom is None:
                continue
            d = geom.distance(pt)
            if d < best_dist:
                best_dist = d
                best_name = str(row.get("ilce_osm", row.get("district", "Yalova")))
        return best_name

    def sample_point_offline(self, lat: float, lon: float) -> Dict[str, Any]:
        """Sample all 17 input rasters + 7 precomputed surfaces at (lat, lon) offline."""
        t0 = time.perf_counter()
        x_utm, y_utm = latlon_to_utm35(lat, lon)

        empty_raw = {raw_k: np.nan for raw_k in RAW_SPATIAL_KEY_MAP}
        empty_model = {m_k: (np.nan if m_k != "landcover" else "MISSING") for m_k in SPATIAL_RASTER_MAP}
        empty_surf = {k: np.nan for k in PRECOMPUTED_SURFACE_RASTERS}
        empty_surf["zoning_premium"] = np.nan

        if not (
            self.bounds.left <= x_utm <= self.bounds.right
            and self.bounds.bottom <= y_utm <= self.bounds.top
        ):
            return {
                "valid": False,
                "reason": "Outside Yalova 30 m raster bounds.",
                "lat": float(lat),
                "lon": float(lon),
                "x_utm": x_utm,
                "y_utm": y_utm,
                "row": None,
                "col": None,
                "district": "Outside Bounds",
                "raw_spatial": empty_raw,
                "model_spatial": empty_model,
                "precomputed_surfaces": empty_surf,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        row, col = self.input_datasets["elevation"].index(x_utm, y_utm)
        if row < 0 or row >= self.shape[0] or col < 0 or col >= self.shape[1]:
            return {
                "valid": False,
                "reason": "Pixel index outside Yalova raster grid.",
                "lat": float(lat),
                "lon": float(lon),
                "x_utm": x_utm,
                "y_utm": y_utm,
                "row": int(row),
                "col": int(col),
                "district": "Outside Bounds",
                "raw_spatial": empty_raw,
                "model_spatial": empty_model,
                "precomputed_surfaces": empty_surf,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        raw_spatial: Dict[str, float] = {}
        model_spatial: Dict[str, Any] = {}
        for m_feat, ds in self.input_datasets.items():
            val = self._read_single_pixel(ds, row, col)
            raw_key = MODEL_TO_RAW_SPATIAL_KEY[m_feat]
            raw_spatial[raw_key] = val
            model_spatial[m_feat] = transform_spatial_value(m_feat, val)

        precomputed: Dict[str, float] = {}
        for skey, ds in self.output_datasets.items():
            precomputed[skey] = self._read_single_pixel(ds, row, col)

        pk = precomputed.get("pred_konut_tl", np.nan)
        pt = precomputed.get("pred_tarla_tl", np.nan)
        precomputed["zoning_premium"] = (
            float(pk / pt) if (np.isfinite(pk) and np.isfinite(pt) and pt > 0) else np.nan
        )

        elev = raw_spatial.get("elevation", np.nan)
        lc = raw_spatial.get("landcover", np.nan)
        valid = bool(np.isfinite(elev) and np.isfinite(lc))
        reason = (
            ""
            if valid
            else "Selected point falls on sea / NoData outside the OSM-clipped Yalova land mask."
        )
        district = self.lookup_district(lat, lon) if valid else "Outside Land Mask"
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "valid": valid,
            "reason": reason,
            "lat": float(lat),
            "lon": float(lon),
            "x_utm": x_utm,
            "y_utm": y_utm,
            "row": int(row),
            "col": int(col),
            "district": district,
            "raw_spatial": raw_spatial,
            "model_spatial": model_spatial,
            "precomputed_surfaces": precomputed,
            "elapsed_ms": round(elapsed_ms, 2),
        }

    def sample_points_batch_utm(
        self, xs: np.ndarray, ys: np.ndarray
    ) -> pd.DataFrame:
        """Batch-sample all 17 input rasters at EPSG:32635 (x, y) arrays.

        Returns both raw spatial columns and transformed model columns.
        """
        coords = list(zip(np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)))
        out: Dict[str, List[Any]] = {}
        for m_feat, ds in self.input_datasets.items():
            raw_key = MODEL_TO_RAW_SPATIAL_KEY[m_feat]
            nodata = ds.nodata
            raw_vals: List[float] = []
            model_vals: List[Any] = []
            for v in ds.sample(coords):
                val = float(v[0])
                if not np.isfinite(val) or (
                    nodata is not None
                    and not np.isnan(nodata)
                    and np.isclose(val, float(nodata), atol=1e-3)
                ):
                    raw_vals.append(np.nan)
                    model_vals.append("MISSING" if m_feat == "landcover" else np.nan)
                else:
                    raw_vals.append(val)
                    model_vals.append(transform_spatial_value(m_feat, val))
            out[raw_key] = raw_vals
            out[m_feat] = model_vals
        return pd.DataFrame(out)


# Module-level singleton helper for standalone scripts
_DEFAULT_SAMPLER: Optional[RasterSamplerV2] = None


def sample_point_offline(
    lat: float, lon: float, sampler: Optional[RasterSamplerV2] = None
) -> Dict[str, Any]:
    """Convenience wrapper for fast on-demand offline point sampling."""
    global _DEFAULT_SAMPLER
    if sampler is None:
        if _DEFAULT_SAMPLER is None:
            _DEFAULT_SAMPLER = RasterSamplerV2()
        sampler = _DEFAULT_SAMPLER
    return sampler.sample_point_offline(lat, lon)


# =============================================================================
# 5. Exact v2.0.0 Feature Building & Unified Inference
# =============================================================================
def build_feature_row_v2(
    spatial_input: Dict[str, Any],
    parcel_params: Dict[str, Any],
    metadata: Dict[str, Any],
) -> pd.DataFrame:
    """Build a 1-row DataFrame in exact metadata['feature_cols'] order (26 features).

    Accepts either a `sample_point_offline()` output dict (uses `raw_spatial`),
    or a flat `raw_spatial` dict (containing raw distances / viirs / etc.),
    or a listing row dict.
    """
    feature_cols: List[str] = list(metadata["feature_cols"])
    defaults = metadata["default_values"]

    raw_src = (
        spatial_input["raw_spatial"]
        if isinstance(spatial_input, dict) and "raw_spatial" in spatial_input
        else spatial_input
    )

    area_m2 = float(parcel_params.get("area_m2", 575.0))
    area_m2 = max(area_m2, 1.0)
    log_area_m2 = float(np.log1p(area_m2))

    imar_durumu = str(
        parcel_params.get("imar_durumu") or defaults.get("imar_durumu", "Konut")
    ).strip()
    tapu_durumu = str(
        parcel_params.get("tapu_durumu") or defaults.get("tapu_durumu", "Müstakil Tapulu")
    ).strip()
    is_imarli = 1.0 if imar_durumu in IMARLI_SET else 0.0
    is_mustakil = 1.0 if tapu_durumu == "Müstakil Tapulu" else 0.0

    # Support either raw strings or pre-parsed numeric values for emsal/gabari
    if "kaks_emsal_num" in parcel_params and parcel_params["kaks_emsal_num"] is not None:
        kaks_emsal_num = float(parcel_params["kaks_emsal_num"]) if np.isfinite(float(parcel_params["kaks_emsal_num"])) else np.nan
    else:
        kaks_emsal_num = parse_building_param(parcel_params.get("kaks_emsal"), max_reasonable=10.0)
    has_emsal = 1.0 if np.isfinite(kaks_emsal_num) else 0.0

    if "gabari_num" in parcel_params and parcel_params["gabari_num"] is not None:
        gabari_num = float(parcel_params["gabari_num"]) if np.isfinite(float(parcel_params["gabari_num"])) else np.nan
    else:
        gabari_num = parse_building_param(parcel_params.get("gabari"), max_reasonable=100.0)
    has_gabari = 1.0 if np.isfinite(gabari_num) else 0.0

    row: Dict[str, Any] = {
        "log_area_m2": log_area_m2,
        "kaks_emsal_num": kaks_emsal_num,
        "has_emsal": has_emsal,
        "gabari_num": gabari_num,
        "has_gabari": has_gabari,
        "is_imarli": is_imarli,
        "is_mustakil": is_mustakil,
        "imar_durumu": imar_durumu,
        "tapu_durumu": tapu_durumu,
    }

    for m_feat in SPATIAL_RASTER_MAP:
        raw_key = MODEL_TO_RAW_SPATIAL_KEY[m_feat]
        if raw_key in raw_src and raw_src[raw_key] is not None:
            raw_val = raw_src[raw_key]
            if m_feat == "landcover":
                row[m_feat] = clean_landcover_code(raw_val)
            else:
                try:
                    rv = float(raw_val)
                except Exception:
                    rv = np.nan
                row[m_feat] = transform_spatial_value(m_feat, rv)
        elif m_feat in raw_src and raw_src[m_feat] is not None:
            # Already transformed fallback (e.g. if caller passed model_spatial dict)
            if m_feat == "landcover":
                row[m_feat] = clean_landcover_code(raw_src[m_feat])
            else:
                try:
                    row[m_feat] = float(raw_src[m_feat])
                except Exception:
                    row[m_feat] = np.nan
        else:
            row[m_feat] = "MISSING" if m_feat == "landcover" else np.nan

    return pd.DataFrame([row], columns=feature_cols)


def prepare_features_df_v2(df: pd.DataFrame, metadata: Dict[str, Any]) -> pd.DataFrame:
    """Prepare a multi-row DataFrame matching exact v2.0.0 feature schema & transforms."""
    work = df.copy()
    feature_cols: List[str] = list(metadata["feature_cols"])
    num_cols: List[str] = list(metadata["num_cols"])
    cat_cols: List[str] = list(metadata["cat_cols"])

    if "area_m2" in work.columns:
        area_num = pd.to_numeric(work["area_m2"], errors="coerce")
        work["log_area_m2"] = np.log1p(np.clip(area_num.values, 0.0, None))
    elif "log_area_m2" in work.columns:
        work["log_area_m2"] = pd.to_numeric(work["log_area_m2"], errors="coerce")

    if "kaks_emsal_num" not in work.columns:
        if "kaks_emsal" in work.columns:
            work["kaks_emsal_num"] = work["kaks_emsal"].apply(
                lambda v: parse_building_param(v, max_reasonable=10.0)
            )
        else:
            work["kaks_emsal_num"] = np.nan
    else:
        work["kaks_emsal_num"] = pd.to_numeric(work["kaks_emsal_num"], errors="coerce")
    work["has_emsal"] = work["kaks_emsal_num"].notna().astype(float)

    if "gabari_num" not in work.columns:
        if "gabari" in work.columns:
            work["gabari_num"] = work["gabari"].apply(
                lambda v: parse_building_param(v, max_reasonable=100.0)
            )
        else:
            work["gabari_num"] = np.nan
    else:
        work["gabari_num"] = pd.to_numeric(work["gabari_num"], errors="coerce")
    work["has_gabari"] = work["gabari_num"].notna().astype(float)

    if "imar_durumu" not in work.columns:
        work["imar_durumu"] = "Konut"
    work["imar_durumu"] = work["imar_durumu"].fillna("Konut").astype(str).str.strip()
    work["is_imarli"] = work["imar_durumu"].isin(IMARLI_SET).astype(float)

    if "tapu_durumu" not in work.columns:
        work["tapu_durumu"] = "Müstakil Tapulu"
    work["tapu_durumu"] = work["tapu_durumu"].fillna("Müstakil Tapulu").astype(str).str.strip()
    work["is_mustakil"] = (work["tapu_durumu"] == "Müstakil Tapulu").astype(float)

    for m_feat, (_, apply_log1p, clip_tiny) in SPATIAL_RASTER_MAP.items():
        raw_key = MODEL_TO_RAW_SPATIAL_KEY[m_feat]
        if m_feat == "landcover":
            if "landcover" in work.columns:
                work["landcover"] = work["landcover"].apply(clean_landcover_code)
            else:
                work["landcover"] = "MISSING"
        elif m_feat in work.columns:
            vals = pd.to_numeric(work[m_feat], errors="coerce").to_numpy(dtype=np.float64)
            if clip_tiny and not apply_log1p:
                vals = np.where(np.isfinite(vals) & (np.abs(vals) < 1e-7), 0.0, vals)
            work[m_feat] = vals
        elif raw_key in work.columns:
            vals = pd.to_numeric(work[raw_key], errors="coerce").to_numpy(dtype=np.float64)
            if clip_tiny:
                vals = np.where(np.isfinite(vals) & (np.abs(vals) < 1e-7), 0.0, vals)
            if apply_log1p:
                vals = np.where(np.isfinite(vals), np.log1p(np.maximum(vals, 0.0)), np.nan)
            work[m_feat] = vals
        else:
            work[m_feat] = np.nan

    for c in num_cols:
        work[c] = pd.to_numeric(work[c], errors="coerce").astype(np.float64)
    for c in cat_cols:
        if c == "landcover":
            work[c] = work[c].apply(clean_landcover_code)
        else:
            work[c] = work[c].fillna("MISSING").astype(str).str.strip()

    return work[feature_cols].copy()


def _format_feature_value(feat: str, val: Any) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "Unspecified (median imputed)"
    if feat == "landcover":
        return format_landcover(val)
    if feat in ("imar_durumu", "tapu_durumu"):
        return str(val)
    if feat in ("is_imarli", "is_mustakil", "has_emsal", "has_gabari"):
        return "Yes (1)" if float(val) >= 0.5 else "No (0)"
    if feat == "log_area_m2":
        return f"{math.expm1(float(val)):,.0f} m²"
    if feat.startswith("log_dist_"):
        return f"{math.expm1(float(val)):,.0f} m"
    if feat == "log_viirs_buf330m":
        return f"{math.expm1(float(val)):.2f} nW/cm²/sr"
    if feat == "log_commercial_density_500m":
        return f"{math.expm1(float(val)):.2f}"
    if feat == "builtup_share330m":
        return f"{float(val) * 100.0:.1f}%"
    if feat == "builtup_prob2026":
        return f"{float(val):.3f}"
    if feat == "elevation":
        return f"{float(val):.1f} m"
    if feat == "slope":
        return f"{float(val):.1f}°"
    return f"{float(val):.3f}"


def predict_parcel_full(
    feature_row: pd.DataFrame,
    area_m2: Optional[float] = None,
    model: Any = None,
    cqr_bundle: Any = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Unified single-parcel v2.0.0 inference: point estimate, CQR 80%, OOD, counterfactual & TreeSHAP."""
    if model is None or cqr_bundle is None or metadata is None:
        m_load, c_load, meta_load, _ = load_model_bundle_v2()
        model = m_load if model is None else model
        cqr_bundle = c_load if cqr_bundle is None else cqr_bundle
        metadata = meta_load if metadata is None else metadata

    feature_cols: List[str] = list(metadata["feature_cols"])
    X_row = feature_row[feature_cols].iloc[[0]].copy()
    smear = float(metadata.get("global_duan_smearing_factor", GLOBAL_DUAN_SMEARING_DEFAULT))

    # Derive parcel area
    if area_m2 is None:
        log_a = float(X_row["log_area_m2"].iloc[0])
        area_m2 = float(max(np.expm1(log_a), 1.0)) if np.isfinite(log_a) else 575.0
    area_m2 = float(max(area_m2, 1.0))

    # Point prediction (with global Duan smearing)
    pred_log = float(np.asarray(model.predict(X_row), dtype=np.float64)[0])
    pred_tl_m2 = float(log_to_tl_v2(pred_log, smear=smear))
    pred_total_tl = float(pred_tl_m2 * area_m2)

    # CQR calibrated 80% prediction interval (no Duan smearing on quantiles)
    ivs = cqr_bundle.predict_intervals(X_row)
    p10_cqr_tl = float(ivs["p10_tl"][0])
    p50_tl = float(ivs["p50_tl"][0])
    p90_cqr_tl = float(ivs["p90_tl"][0])
    cqr_width_tl = float(p90_cqr_tl - p10_cqr_tl)
    cqr_ratio = float(p90_cqr_tl / max(p10_cqr_tl, 1.0))

    # OOD Applicability Domain (mean 5-NN Euclidean distance in std. 23-numeric space)
    ood_info = cqr_bundle.ood_distance(X_row)
    ood_dist = float(ood_info["mean_knn_dist"][0])
    p95_thr = float(getattr(cqr_bundle, "ood_p95", OOD_P95))
    p99_thr = float(getattr(cqr_bundle, "ood_p99", OOD_P99))
    ood_tier, ood_color = classify_ood_tier(ood_dist, p95=p95_thr, p99=p99_thr)

    # Standardized Price Index (Province Konut Median = 6,264.74 TL/m² = 100)
    price_index = float((pred_tl_m2 / PROVINCE_MEDIAN_KONUT_TL) * 100.0)

    # Zoning counterfactuals (Tarla vs Konut)
    is_buildable = bool(float(X_row["is_imarli"].iloc[0]) >= 0.5)
    X_tarla = X_row.copy()
    X_tarla["imar_durumu"] = "Tarla"
    X_tarla["is_imarli"] = 0.0
    X_tarla["has_emsal"] = 0.0
    X_tarla["kaks_emsal_num"] = np.nan
    X_tarla["has_gabari"] = 0.0
    X_tarla["gabari_num"] = np.nan
    tarla_log = float(np.asarray(model.predict(X_tarla), dtype=np.float64)[0])
    tarla_cf_tl = float(log_to_tl_v2(tarla_log, smear=smear))

    X_konut = X_row.copy()
    X_konut["imar_durumu"] = "Konut"
    X_konut["is_imarli"] = 1.0
    konut_log = float(np.asarray(model.predict(X_konut), dtype=np.float64)[0])
    konut_cf_tl = float(log_to_tl_v2(konut_log, smear=smear))

    zoning_premium_ratio = (
        float(pred_tl_m2 / max(tarla_cf_tl, 1.0)) if is_buildable else None
    )

    # Exact local TreeSHAP contributions
    shap_mat, base_val = model.compute_shap_values(X_row)
    shap_vec = np.asarray(shap_mat[0], dtype=np.float64)
    shap_sum = float(base_val + np.sum(shap_vec))
    shap_additivity_err = float(abs(shap_sum - pred_log))

    shap_values_map: Dict[str, float] = {}
    shap_drivers: List[Dict[str, Any]] = []
    for feat, s_val in zip(feature_cols, shap_vec):
        sv = float(s_val)
        shap_values_map[feat] = sv
        pct_impact = float((math.exp(float(np.clip(sv, -3.0, 3.0))) - 1.0) * 100.0)
        raw_fval = X_row[feat].iloc[0]
        shap_drivers.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "value": _format_feature_value(feat, raw_fval),
                "shap_log": sv,
                "pct_impact": round(pct_impact, 2),
                "direction": "Positive (+)" if sv >= 0 else "Negative (−)",
            }
        )

    shap_drivers.sort(key=lambda d: abs(d["shap_log"]), reverse=True)
    shap_top_positive = sorted(
        [d for d in shap_drivers if d["shap_log"] > 0],
        key=lambda d: d["shap_log"],
        reverse=True,
    )[:5]
    shap_top_negative = sorted(
        [d for d in shap_drivers if d["shap_log"] < 0],
        key=lambda d: d["shap_log"],
    )[:5]

    return {
        "pred_log": pred_log,
        "pred_tl_m2": round(pred_tl_m2, 2),
        "pred_total_tl": round(pred_total_tl, 0),
        "area_m2": area_m2,
        "p10_cqr_tl": round(p10_cqr_tl, 2),
        "p50_tl": round(p50_tl, 2),
        "p90_cqr_tl": round(p90_cqr_tl, 2),
        "cqr_width_tl": round(cqr_width_tl, 2),
        "cqr_ratio": round(cqr_ratio, 3),
        "ood_dist": round(ood_dist, 4),
        "ood_tier": ood_tier,
        "ood_color": ood_color,
        "ood_p95": round(p95_thr, 4),
        "ood_p99": round(p99_thr, 4),
        "price_index": round(price_index, 2),
        "is_buildable": is_buildable,
        "tarla_counterfactual_tl": round(tarla_cf_tl, 2),
        "konut_counterfactual_tl": round(konut_cf_tl, 2),
        "zoning_premium_ratio": round(zoning_premium_ratio, 3) if zoning_premium_ratio is not None else None,
        "shap_base_value": float(base_val),
        "shap_additivity_err": shap_additivity_err,
        "shap_values_map": shap_values_map,
        "shap_drivers": shap_drivers,
        "shap_top_positive": shap_top_positive,
        "shap_top_negative": shap_top_negative,
        "feature_row": X_row,
    }


def enrich_listings_v2(
    listings_df: pd.DataFrame,
    model: Any,
    cqr_bundle: Any,
    metadata: Dict[str, Any],
) -> pd.DataFrame:
    """Vectorized batch valuation, CQR 80%, OOD tiers & Fair-Price labels for L001–L302."""
    clean = sanitize_export_df(listings_df)
    X = prepare_features_df_v2(clean, metadata)
    smear = float(metadata.get("global_duan_smearing_factor", GLOBAL_DUAN_SMEARING_DEFAULT))

    pred_log = np.asarray(model.predict(X), dtype=np.float64)
    pred_tl = np.asarray(log_to_tl_v2(pred_log, smear=smear), dtype=np.float64)

    ivs = cqr_bundle.predict_intervals(X)
    p10_tl = np.asarray(ivs["p10_tl"], dtype=np.float64)
    p50_tl = np.asarray(ivs["p50_tl"], dtype=np.float64)
    p90_tl = np.asarray(ivs["p90_tl"], dtype=np.float64)

    ood_info = cqr_bundle.ood_distance(X)
    ood_dist = np.asarray(ood_info["mean_knn_dist"], dtype=np.float64)
    p95_thr = float(getattr(cqr_bundle, "ood_p95", OOD_P95))
    p99_thr = float(getattr(cqr_bundle, "ood_p99", OOD_P99))

    out = clean.copy()
    area = pd.to_numeric(out["area_m2"], errors="coerce").to_numpy(dtype=np.float64)
    asking_unit = pd.to_numeric(out["unit_tl_m2"], errors="coerce").to_numpy(dtype=np.float64)

    out["pred_log"] = np.round(pred_log, 6)
    out["pred_tl_m2"] = np.round(pred_tl, 2)
    out["pred_total_tl"] = np.round(pred_tl * area, 0)
    out["p10_cqr_tl"] = np.round(p10_tl, 2)
    out["p50_tl"] = np.round(p50_tl, 2)
    out["p90_cqr_tl"] = np.round(p90_tl, 2)
    out["cqr_ratio"] = np.round(p90_tl / np.maximum(p10_tl, 1.0), 2)
    out["price_index"] = np.round((pred_tl / PROVINCE_MEDIAN_KONUT_TL) * 100.0, 1)
    out["ood_dist"] = np.round(ood_dist, 3)
    out["ood_tier"] = [classify_ood_tier(float(d), p95_thr, p99_thr)[0] for d in ood_dist]
    out["diff_pct"] = np.round(((asking_unit - pred_tl) / np.maximum(pred_tl, 1.0)) * 100.0, 2)
    out["fair_price_class"] = [classify_fair_price(float(v)) for v in out["diff_pct"].to_numpy()]
    out["cqr_status"] = [
        classify_cqr_status(float(a), float(lo), float(hi))
        for a, lo, hi in zip(asking_unit, p10_tl, p90_tl)
    ]

    return sanitize_export_df(out)


# =============================================================================
# 6. What-If Scenario Simulator (100% Offline)
# =============================================================================
def run_what_if_v2(
    base_lat: float,
    base_lon: float,
    base_raw_spatial: Dict[str, Any],
    base_params: Dict[str, Any],
    model: Any,
    cqr_bundle: Any,
    metadata: Dict[str, Any],
    new_imar_durumu: Optional[str] = None,
    new_tapu_durumu: Optional[str] = None,
    new_area_m2: Optional[float] = None,
    new_kaks_emsal: Optional[Any] = None,
    new_gabari: Optional[Any] = None,
    new_transport_latlon: Optional[Tuple[float, float]] = None,
    new_park_latlon: Optional[Tuple[float, float]] = None,
    new_road_latlon: Optional[Tuple[float, float]] = None,
    target_dist_public_transport: Optional[float] = None,
    target_dist_parks: Optional[float] = None,
    target_dist_main_roads: Optional[float] = None,
    new_builtup_prob2026: Optional[float] = None,
    viirs_multiplier: Optional[float] = None,
    new_viirs_buf330m: Optional[float] = None,
) -> Dict[str, Any]:
    """Run Baseline vs Scenario offline inference with CQR interval & TreeSHAP shifts."""
    x_utm, y_utm = latlon_to_utm35(base_lat, base_lon)

    base_area = float(base_params.get("area_m2", 575.0))
    X_before = build_feature_row_v2(base_raw_spatial, base_params, metadata)
    res_before = predict_parcel_full(
        X_before, area_m2=base_area, model=model, cqr_bundle=cqr_bundle, metadata=metadata
    )

    after_raw = dict(base_raw_spatial)
    after_params = dict(base_params)
    changes: List[str] = []

    if new_imar_durumu is not None and new_imar_durumu != base_params.get("imar_durumu"):
        after_params["imar_durumu"] = new_imar_durumu
        changes.append(f"Zoning: {base_params.get('imar_durumu')} → {new_imar_durumu}")

    if new_tapu_durumu is not None and new_tapu_durumu != base_params.get("tapu_durumu"):
        after_params["tapu_durumu"] = new_tapu_durumu
        changes.append(f"Title Deed: {base_params.get('tapu_durumu')} → {new_tapu_durumu}")

    if new_area_m2 is not None and abs(float(new_area_m2) - base_area) > 0.5:
        after_params["area_m2"] = float(new_area_m2)
        changes.append(f"Parcel Area: {base_area:,.0f} m² → {float(new_area_m2):,.0f} m²")

    if new_kaks_emsal is not None:
        old_e = base_params.get("kaks_emsal", "Belirtilmemiş")
        if str(new_kaks_emsal) != str(old_e):
            after_params["kaks_emsal"] = new_kaks_emsal
            after_params.pop("kaks_emsal_num", None)
            changes.append(f"FAR / Emsal: {old_e} → {new_kaks_emsal}")

    if new_gabari is not None:
        old_g = base_params.get("gabari", "Belirtilmemiş")
        if str(new_gabari) != str(old_g):
            after_params["gabari"] = new_gabari
            after_params.pop("gabari_num", None)
            changes.append(f"Gabari (Height): {old_g} → {new_gabari}")

    # Facility coordinate shocks: min(old_dist, euclidean_dist_utm35)
    for key, latlon, label in [
        ("dist_public_transport", new_transport_latlon, "Public Transport"),
        ("dist_parks", new_park_latlon, "Park"),
        ("dist_main_roads", new_road_latlon, "Main Road"),
    ]:
        if latlon is not None:
            fx, fy = latlon_to_utm35(latlon[0], latlon[1])
            d_new_fac = float(math.hypot(x_utm - fx, y_utm - fy))
            old_d = float(after_raw.get(key, np.nan))
            new_d = min(old_d, d_new_fac) if np.isfinite(old_d) else d_new_fac
            after_raw[key] = new_d
            changes.append(f"Dist. to {label} (map pin): {old_d:,.0f} m → {new_d:,.0f} m")

    # Direct target distance overrides
    for key, target_d, label in [
        ("dist_public_transport", target_dist_public_transport, "Public Transport"),
        ("dist_parks", target_dist_parks, "Park"),
        ("dist_main_roads", target_dist_main_roads, "Main Road"),
    ]:
        if target_d is not None:
            old_d = float(after_raw.get(key, np.nan))
            td = max(float(target_d), 0.0)
            if not np.isfinite(old_d) or abs(td - old_d) > 1.0:
                after_raw[key] = td
                changes.append(f"Dist. to {label}: {old_d:,.0f} m → {td:,.0f} m")

    if new_builtup_prob2026 is not None:
        old_bp = float(after_raw.get("builtup_prob2026", np.nan))
        nbp = float(np.clip(new_builtup_prob2026, 0.0, 1.0))
        if not np.isfinite(old_bp) or abs(nbp - old_bp) > 0.005:
            after_raw["builtup_prob2026"] = nbp
            changes.append(f"2026 Built-up Prob.: {old_bp:.3f} → {nbp:.3f}")

    if new_viirs_buf330m is not None:
        old_v = float(after_raw.get("viirs_buf330m", np.nan))
        nv = max(float(new_viirs_buf330m), 0.0)
        if not np.isfinite(old_v) or abs(nv - old_v) > 0.05:
            after_raw["viirs_buf330m"] = nv
            changes.append(f"VIIRS 330 m: {old_v:.2f} → {nv:.2f}")
    elif viirs_multiplier is not None and abs(float(viirs_multiplier) - 1.0) > 1e-3:
        old_v = float(after_raw.get("viirs_buf330m", np.nan))
        if np.isfinite(old_v):
            nv = max(old_v * float(viirs_multiplier), 0.0)
            after_raw["viirs_buf330m"] = nv
            changes.append(f"VIIRS 330 m (×{float(viirs_multiplier):.2f}): {old_v:.2f} → {nv:.2f}")

    after_area = float(after_params.get("area_m2", base_area))
    X_after = build_feature_row_v2(after_raw, after_params, metadata)
    res_after = predict_parcel_full(
        X_after, area_m2=after_area, model=model, cqr_bundle=cqr_bundle, metadata=metadata
    )

    delta_tl_m2 = float(res_after["pred_tl_m2"] - res_before["pred_tl_m2"])
    delta_total_tl = float(res_after["pred_total_tl"] - res_before["pred_total_tl"])
    pct_change = float((delta_tl_m2 / max(res_before["pred_tl_m2"], 1.0)) * 100.0)

    # SHAP attribution shift (after - before)
    shap_shifts: List[Dict[str, Any]] = []
    for feat in metadata["feature_cols"]:
        sb = float(res_before["shap_values_map"].get(feat, 0.0))
        sa = float(res_after["shap_values_map"].get(feat, 0.0))
        diff = sa - sb
        if abs(diff) > 1e-6:
            shap_shifts.append(
                {
                    "feature": feat,
                    "label": FEATURE_LABELS.get(feat, feat),
                    "shap_before": sb,
                    "shap_after": sa,
                    "shap_shift": diff,
                    "pct_shift": round((math.exp(float(np.clip(diff, -3.0, 3.0))) - 1.0) * 100.0, 2),
                }
            )
    shap_shifts.sort(key=lambda d: abs(d["shap_shift"]), reverse=True)

    return {
        "baseline": res_before,
        "scenario": res_after,
        "delta_tl_m2": round(delta_tl_m2, 2),
        "delta_total_tl": round(delta_total_tl, 0),
        "pct_change": round(pct_change, 2),
        "delta_p10_tl": round(res_after["p10_cqr_tl"] - res_before["p10_cqr_tl"], 2),
        "delta_p90_tl": round(res_after["p90_cqr_tl"] - res_before["p90_cqr_tl"], 2),
        "delta_ood_dist": round(res_after["ood_dist"] - res_before["ood_dist"], 4),
        "changes": changes,
        "shap_shifts": shap_shifts,
    }


# =============================================================================
# 7. Lightweight Reprojected Folium Overlay Renderer (~600 px WGS84 PNG)
# =============================================================================
def _read_downsampled_utm(tif_path: str, max_dim: int = 600) -> Tuple[np.ndarray, Any, Any, Any]:
    with rasterio.open(tif_path) as src:
        scale = min(1.0, float(max_dim) / max(src.width, src.height))
        out_h = max(1, int(round(src.height * scale)))
        out_w = max(1, int(round(src.width * scale)))
        arr = src.read(1, out_shape=(out_h, out_w), resampling=Resampling.bilinear).astype(np.float32)
        nd = src.nodata
        if nd is not None and not np.isnan(nd):
            arr[np.isclose(arr, float(nd), atol=1e-3)] = np.nan
        src_transform = src.transform * src.transform.scale(
            src.width / float(out_w), src.height / float(out_h)
        )
        return arr, src_transform, src.crs, src.bounds


def _reproject_array_to_wgs84(
    arr: np.ndarray, src_transform: Any, src_crs: Any, src_bounds: Any, resampling: Resampling = Resampling.bilinear
) -> Tuple[np.ndarray, List[List[float]]]:
    dst_crs = CRS.from_epsg(4326)
    h, w = arr.shape
    dst_transform, dst_w, dst_h = calculate_default_transform(
        src_crs, dst_crs, w, h, *src_bounds
    )
    dst_arr = np.full((dst_h, dst_w), np.nan, dtype=np.float32)
    reproject(
        source=arr,
        destination=dst_arr,
        src_transform=src_transform,
        src_crs=src_crs,
        src_nodata=np.nan,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        dst_nodata=np.nan,
        resampling=resampling,
    )
    west = dst_transform.c
    north = dst_transform.f
    east = west + dst_w * dst_transform.a
    south = north + dst_h * dst_transform.e
    bounds = [[float(south), float(west)], [float(north), float(east)]]
    return dst_arr, bounds


def _rgba_to_png_payload(rgba: np.ndarray) -> Tuple[bytes, str]:
    img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    png_bytes = buf.getvalue()
    b64 = base64.b64encode(png_bytes).decode("ascii")
    return png_bytes, f"data:image/png;base64,{b64}"


def build_overlay_png_wgs84(
    layer_key: str,
    max_dim: int = 600,
    output_rasters_dir: str = OUT_RASTERS_V2_DIR,
) -> Dict[str, Any]:
    """Reproject & downsample one of the 5 v2.0.0 30 m surfaces to a transparent WGS84 PNG."""
    if layer_key not in OVERLAY_LAYER_OPTIONS:
        raise ValueError(
            f"Unknown overlay layer_key '{layer_key}'. Expected one of {list(OVERLAY_LAYER_OPTIONS.keys())}."
        )

    if layer_key == "zoning_premium":
        konut_path = os.path.join(output_rasters_dir, PRECOMPUTED_SURFACE_RASTERS["pred_konut_tl"])
        tarla_path = os.path.join(output_rasters_dir, PRECOMPUTED_SURFACE_RASTERS["pred_tarla_tl"])
        k_arr, src_tr, src_crs, src_bounds = _read_downsampled_utm(konut_path, max_dim=max_dim)
        t_arr, _, _, _ = _read_downsampled_utm(tarla_path, max_dim=max_dim)
        ratio_utm = np.where(
            np.isfinite(k_arr) & np.isfinite(t_arr) & (t_arr > 0),
            k_arr / t_arr,
            np.nan,
        ).astype(np.float32)
        dst_arr, bounds = _reproject_array_to_wgs84(
            ratio_utm, src_tr, src_crs, src_bounds, resampling=Resampling.bilinear
        )
        valid = np.isfinite(dst_arr)
        vals = dst_arr[valid]
        p2, p50, p98 = [float(v) for v in np.percentile(vals, [2, 50, 98])]
        cmap = plt.get_cmap("viridis")
        norm = plt.Normalize(vmin=p2, vmax=p98)
        rgba = (cmap(norm(np.where(valid, dst_arr, p2))) * 255).astype(np.uint8)
        rgba[~valid, 3] = 0
        png_bytes, data_uri = _rgba_to_png_payload(rgba)
        return {
            "layer_key": layer_key,
            "label": "Zoning Premium (Konut / Tarla Ratio)",
            "unit": "×",
            "legend_type": "continuous",
            "gradient_css": "linear-gradient(90deg, #440154 0%, #31688e 33%, #35b779 66%, #fde725 100%)",
            "vmin": round(p2, 2),
            "vcenter": None,
            "vmax": round(p98, 2),
            "median": round(p50, 2),
            "width": int(dst_arr.shape[1]),
            "height": int(dst_arr.shape[0]),
            "bounds": bounds,
            "png_bytes": png_bytes,
            "data_uri": data_uri,
        }

    tif_map = {
        "predicted_price": "pred_konut_tl",
        "price_index": "price_index",
        "cqr_ratio": "cqr_ratio",
        "ood_tiers": "ood_dist",
    }
    tif_path = os.path.join(output_rasters_dir, PRECOMPUTED_SURFACE_RASTERS[tif_map[layer_key]])
    src_arr, src_tr, src_crs, src_bounds = _read_downsampled_utm(tif_path, max_dim=max_dim)
    resamp = Resampling.nearest if layer_key == "ood_tiers" else Resampling.bilinear
    dst_arr, bounds = _reproject_array_to_wgs84(
        src_arr, src_tr, src_crs, src_bounds, resampling=resamp
    )
    valid = np.isfinite(dst_arr)
    vals = dst_arr[valid]

    if layer_key == "ood_tiers":
        cmap = ListedColormap(["#16a34a", "#f59e0b", "#dc2626"])
        norm = BoundaryNorm([0.0, OOD_P95, OOD_P99, 100.0], cmap.N)
        rgba = (cmap(norm(np.where(valid, dst_arr, 0.0))) * 255).astype(np.uint8)
        rgba[~valid, 3] = 0
        png_bytes, data_uri = _rgba_to_png_payload(rgba)
        return {
            "layer_key": layer_key,
            "label": "OOD Applicability Domain (5-NN Distance Tiers)",
            "unit": "5-NN dist",
            "legend_type": "discrete",
            "legend_items": [
                ("In-Domain (≤ 4.83)", "#16a34a"),
                ("Moderate OOD (4.83–6.18)", "#f59e0b"),
                ("High Extrapolation (> 6.18)", "#dc2626"),
            ],
            "vmin": 0.0,
            "vcenter": OOD_P95,
            "vmax": OOD_P99,
            "median": round(float(np.median(vals)), 2),
            "width": int(dst_arr.shape[1]),
            "height": int(dst_arr.shape[0]),
            "bounds": bounds,
            "png_bytes": png_bytes,
            "data_uri": data_uri,
        }

    p2, p50, p98 = [float(v) for v in np.percentile(vals, [2, 50, 98])]
    if layer_key == "price_index":
        vmin = min(p2, 95.0)
        vmax = max(p98, 105.0)
        cmap = plt.get_cmap("RdYlBu_r")
        norm = TwoSlopeNorm(vmin=vmin, vcenter=100.0, vmax=vmax)
        rgba = (cmap(norm(np.where(valid, dst_arr, 100.0))) * 255).astype(np.uint8)
        rgba[~valid, 3] = 0
        png_bytes, data_uri = _rgba_to_png_payload(rgba)
        return {
            "layer_key": layer_key,
            "label": "Relative Land Price Index (Konut 575 m², Median = 100)",
            "unit": "idx",
            "legend_type": "diverging",
            "gradient_css": "linear-gradient(90deg, #313695 0%, #74add1 25%, #ffffbf 50%, #f46d43 75%, #a50026 100%)",
            "vmin": round(vmin, 1),
            "vcenter": 100.0,
            "vmax": round(vmax, 1),
            "median": round(p50, 1),
            "width": int(dst_arr.shape[1]),
            "height": int(dst_arr.shape[0]),
            "bounds": bounds,
            "png_bytes": png_bytes,
            "data_uri": data_uri,
        }

    if layer_key == "cqr_ratio":
        cmap = plt.get_cmap("magma_r")
        norm = plt.Normalize(vmin=p2, vmax=p98)
        rgba = (cmap(norm(np.where(valid, dst_arr, p2))) * 255).astype(np.uint8)
        rgba[~valid, 3] = 0
        png_bytes, data_uri = _rgba_to_png_payload(rgba)
        return {
            "layer_key": layer_key,
            "label": "CQR Relative Uncertainty Ratio (P90 / P10)",
            "unit": "×",
            "legend_type": "continuous",
            "gradient_css": "linear-gradient(90deg, #fcfdbf 0%, #fe9f6d 33%, #b5367a 66%, #180f3d 100%)",
            "vmin": round(p2, 2),
            "vcenter": None,
            "vmax": round(p98, 2),
            "median": round(p50, 2),
            "width": int(dst_arr.shape[1]),
            "height": int(dst_arr.shape[0]),
            "bounds": bounds,
            "png_bytes": png_bytes,
            "data_uri": data_uri,
        }

    # predicted_price
    cmap = plt.get_cmap("YlOrRd")
    norm = plt.Normalize(vmin=p2, vmax=p98)
    rgba = (cmap(norm(np.where(valid, dst_arr, p2))) * 255).astype(np.uint8)
    rgba[~valid, 3] = 0
    png_bytes, data_uri = _rgba_to_png_payload(rgba)
    return {
        "layer_key": layer_key,
        "label": "Predicted Konut 575 m² Price (TL/m²)",
        "unit": "TL/m²",
        "legend_type": "continuous",
        "gradient_css": "linear-gradient(90deg, #ffffcc 0%, #fed976 25%, #fd8d3c 50%, #e31a1c 75%, #800026 100%)",
        "vmin": round(p2, 0),
        "vcenter": None,
        "vmax": round(p98, 0),
        "median": round(p50, 0),
        "width": int(dst_arr.shape[1]),
        "height": int(dst_arr.shape[0]),
        "bounds": bounds,
        "png_bytes": png_bytes,
        "data_uri": data_uri,
    }


# =============================================================================
# 8. Privacy-Safe Exports (CSV & GeoJSON)
# =============================================================================
def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    clean = sanitize_export_df(df)
    assert_no_forbidden_columns(clean)
    return clean.to_csv(index=False).encode("utf-8-sig")


def df_to_geojson_bytes(
    df: pd.DataFrame, lat_col: str = "latitude", lon_col: str = "longitude"
) -> bytes:
    clean = sanitize_export_df(df)
    assert_no_forbidden_columns(clean)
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


# =============================================================================
# 9. Upload Parsing & Offline v2.x Spatial CV Retraining (Session Only)
# =============================================================================
def parse_uploaded_file_v2(
    file_bytes: bytes, filename: str
) -> Tuple[Optional[pd.DataFrame], List[str], List[str]]:
    """Parse uploaded CSV or GeoJSON, strip private columns, and validate schema & bounds."""
    errors: List[str] = []
    warnings_list: List[str] = []
    lower = filename.lower()

    try:
        if lower.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(file_bytes))
        elif lower.endswith(".geojson") or lower.endswith(".json"):
            gj = json.loads(file_bytes.decode("utf-8"))
            if gj.get("type") != "FeatureCollection" or "features" not in gj:
                return None, ["GeoJSON must be a valid FeatureCollection with a 'features' array."], []
            rows = []
            for feat in gj["features"]:
                props = dict(feat.get("properties") or {})
                geom = feat.get("geometry") or {}
                if (
                    geom.get("type") == "Point"
                    and isinstance(geom.get("coordinates"), (list, tuple))
                    and len(geom["coordinates"]) >= 2
                ):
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

    found_private = [c for c in df.columns if str(c).strip().lower() in FORBIDDEN_COLUMNS]
    if found_private:
        df = sanitize_export_df(df)
        warnings_list.append(
            f"Privacy filter automatically stripped sensitive column(s): {', '.join(found_private)}."
        )

    required_base = {"latitude", "longitude", "area_m2"}
    missing_base = required_base - set(df.columns)
    if missing_base:
        errors.append(f"Missing required column(s): {', '.join(sorted(missing_base))}.")
    if "unit_tl_m2" not in df.columns and "price_tl" not in df.columns:
        errors.append("File must include either 'unit_tl_m2' or 'price_tl' (to compute TL/m²).")
    if errors:
        return None, errors, warnings_list

    for col in ["latitude", "longitude", "area_m2"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "price_tl" in df.columns:
        df["price_tl"] = pd.to_numeric(df["price_tl"], errors="coerce")
    if "unit_tl_m2" in df.columns:
        df["unit_tl_m2"] = pd.to_numeric(df["unit_tl_m2"], errors="coerce")
    else:
        df["unit_tl_m2"] = np.nan

    if "price_tl" in df.columns:
        need_u = df["unit_tl_m2"].isna() & df["price_tl"].notna() & (df["area_m2"] > 0)
        df.loc[need_u, "unit_tl_m2"] = df.loc[need_u, "price_tl"] / df.loc[need_u, "area_m2"]
    else:
        df["price_tl"] = df["unit_tl_m2"] * df["area_m2"]

    bad_coords = df["latitude"].isna() | df["longitude"].isna()
    bad_vals = (
        df["area_m2"].isna()
        | (df["area_m2"] <= 0)
        | df["unit_tl_m2"].isna()
        | (df["unit_tl_m2"] <= 0)
    )
    if bad_coords.any():
        warnings_list.append(f"Dropped {int(bad_coords.sum())} row(s) with invalid lat/lon.")
    if bad_vals.any():
        warnings_list.append(
            f"Dropped {int(bad_vals.sum())} row(s) with missing or non-positive area_m2 / unit_tl_m2."
        )
    df = df[~(bad_coords | bad_vals)].copy().reset_index(drop=True)
    if df.empty:
        return None, ["No valid rows remain after numeric validation."], warnings_list

    in_yalova = df["latitude"].between(40.40, 40.80) & df["longitude"].between(28.75, 29.70)
    if not in_yalova.all():
        n_out = int((~in_yalova).sum())
        if n_out == len(df):
            return (
                None,
                [
                    "All uploaded coordinates lie outside the Yalova study area "
                    "(expected lat 40.40–40.80, lon 28.75–29.70). Check if lat/lon are swapped."
                ],
                warnings_list,
            )
        warnings_list.append(f"Dropped {n_out} row(s) outside Yalova bounds.")
        df = df[in_yalova].copy().reset_index(drop=True)

    if "listing_id" not in df.columns:
        df["listing_id"] = [f"U{i + 1:03d}" for i in range(len(df))]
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

    return sanitize_export_df(df), [], warnings_list


def retrain_v2_offline_spatial_cv(
    uploaded_df: pd.DataFrame,
    base_df: pd.DataFrame,
    sampler: RasterSamplerV2,
    baseline_metadata: Dict[str, Any],
    merge_with_baseline: bool = True,
    version_tag: str = "v2.1.0-session",
) -> Dict[str, Any]:
    """Sample 17 local v2 rasters offline and retrain CatBoost (Native_CTR1) with 5-fold Spatial Block CV.

    Does NOT overwrite models/v2/best_model_v2.joblib on disk.
    """
    up = sanitize_export_df(uploaded_df)
    xs, ys = _TO_UTM35.transform(
        up["longitude"].astype(float).to_numpy(),
        up["latitude"].astype(float).to_numpy(),
    )
    up["x"] = xs
    up["y"] = ys

    sampled = sampler.sample_points_batch_utm(xs, ys)
    for col in sampled.columns:
        if col not in up.columns or up[col].isna().all():
            up[col] = sampled[col].values
        elif col != "landcover":
            up[col] = pd.to_numeric(up[col], errors="coerce").fillna(sampled[col])

    # Ensure parcel columns are consistently typed before concat
    up["kaks_emsal_num"] = (
        up["kaks_emsal"].apply(lambda v: parse_building_param(v, max_reasonable=10.0))
        if "kaks_emsal" in up.columns
        else np.nan
    )
    up["gabari_num"] = (
        up["gabari"].apply(lambda v: parse_building_param(v, max_reasonable=100.0))
        if "gabari" in up.columns
        else np.nan
    )
    up["landcover"] = up["landcover"].apply(clean_landcover_code)

    if merge_with_baseline:
        combined = pd.concat([sanitize_export_df(base_df), up], ignore_index=True)
    else:
        combined = up.copy()

    combined = combined.dropna(subset=["unit_tl_m2", "x", "y", "area_m2"]).copy()
    combined = combined[(combined["unit_tl_m2"] > 0) & (combined["area_m2"] > 0)].reset_index(drop=True)
    if len(combined) < 20:
        raise ValueError("At least 20 valid parcels are required for 5-fold Spatial Block CV.")

    num_cols: List[str] = list(baseline_metadata["num_cols"])
    cat_cols: List[str] = list(baseline_metadata["cat_cols"])

    X = prepare_features_df_v2(combined, baseline_metadata)
    y_raw = combined["unit_tl_m2"].astype(float).to_numpy()
    y_log = np.log1p(y_raw)

    # Spatial Block CV (KMeans=5 on standardized UTM35 coords + GroupKFold=5)
    xy_scaled = StandardScaler().fit_transform(combined[["x", "y"]].to_numpy(dtype=float))
    n_blocks = min(5, len(combined) // 4)
    kmeans = KMeans(n_clusters=n_blocks, random_state=42, n_init=20)
    spatial_groups = kmeans.fit_predict(xy_scaled)
    gkf = GroupKFold(n_splits=n_blocks)
    splits = list(gkf.split(X, y_log, groups=spatial_groups))

    cb_params = {
        "iterations": 450,
        "learning_rate": 0.04,
        "depth": 5,
        "l2_leaf_reg": 5.0,
        "subsample": 0.8,
        "rsm": 0.8,
        "bootstrap_type": "Bernoulli",
        "loss_function": "RMSE",
        "max_ctr_complexity": 1,
        "random_seed": 42,
        "thread_count": min(4, os.cpu_count() or 4),
        "allow_writing_files": False,
        "verbose": 0,
    }

    oof_log = np.zeros(len(X), dtype=np.float64)
    oof_tl = np.zeros(len(X), dtype=np.float64)

    for tr, va in splits:
        cb_fold = CatBoostNativeWrapper(num_cols=num_cols, cat_cols=cat_cols, params=cb_params)
        cb_fold.fit(X.iloc[tr], y_log[tr])
        tr_pred = cb_fold.predict(X.iloc[tr])
        resid_tr = np.clip(y_log[tr] - tr_pred, -4.0, 4.0)
        smear_fold = float(np.clip(np.mean(np.exp(resid_tr)), 0.5, 3.0))
        va_pred = cb_fold.predict(X.iloc[va])
        oof_log[va] = va_pred
        oof_tl[va] = log_to_tl_v2(va_pred, smear=smear_fold)

    r2_log = float(r2_score(y_log, oof_log))
    rmse_log = float(root_mean_squared_error(y_log, oof_log))
    r2_tl = float(r2_score(y_raw, oof_tl))
    rmse_tl = float(root_mean_squared_error(y_raw, oof_tl))
    mae_tl = float(mean_absolute_error(y_raw, oof_tl))
    medae_tl = float(np.median(np.abs(y_raw - oof_tl)))
    mape_pct = float(np.mean(np.abs(y_raw - oof_tl) / np.maximum(y_raw, 1e-6)) * 100.0)

    # Fit final full-data wrapper (supports .compute_shap_values() seamlessly)
    inner_cb = CatBoostNativeWrapper(num_cols=num_cols, cat_cols=cat_cols, params=cb_params)
    final_model = YalovaSingleModelWrapperV2(
        estimator=inner_cb, num_cols=num_cols, cat_cols=cat_cols, name="CatBoost_Native_CTR1_Retrained"
    )
    final_model.fit(X, y_log)
    final_resid = np.clip(y_log - final_model.predict(X), -4.0, 4.0)
    final_smear = float(np.clip(np.mean(np.exp(final_resid)), 0.5, 3.0))

    ts_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    new_meta = json.loads(json.dumps(baseline_metadata))
    new_meta["model_version"] = version_tag
    new_meta["training_timestamp_utc"] = ts_utc
    new_meta["n_samples"] = int(len(combined))
    new_meta["global_duan_smearing_factor"] = round(final_smear, 6)
    new_meta["winning_model"] = "CatBoost_Default (Retrained)"
    new_meta.setdefault("winner_metrics_all_protocols", {})["P1"] = {
        "R2_log": r2_log,
        "RMSE_log": rmse_log,
        "R2_TL": r2_tl,
        "RMSE_TL": rmse_tl,
        "MAE_TL": mae_tl,
        "MedAE_TL": medae_tl,
        "MAPE_pct": mape_pct,
    }

    base_p1 = baseline_metadata.get("winner_metrics_all_protocols", {}).get("P1", {})
    comparison_df = pd.DataFrame(
        [
            {
                "Stage": "Before (Frozen v2.0.0)",
                "Model Version": baseline_metadata.get("model_version", "v2.0.0"),
                "Samples (N)": int(baseline_metadata.get("n_samples", len(base_df))),
                "Spatial R² (log)": round(float(base_p1.get("R2_log", np.nan)), 4),
                "RMSE (log)": round(float(base_p1.get("RMSE_log", np.nan)), 4),
                "R² (TL/m²)": round(float(base_p1.get("R2_TL", np.nan)), 4),
                "RMSE (TL/m²)": round(float(base_p1.get("RMSE_TL", np.nan)), 1),
                "MAE (TL/m²)": round(float(base_p1.get("MAE_TL", np.nan)), 1),
                "MAPE (%)": round(float(base_p1.get("MAPE_pct", np.nan)), 2),
            },
            {
                "Stage": "After (Retrained Session)",
                "Model Version": version_tag,
                "Samples (N)": int(len(combined)),
                "Spatial R² (log)": round(r2_log, 4),
                "RMSE (log)": round(rmse_log, 4),
                "R² (TL/m²)": round(r2_tl, 4),
                "RMSE (TL/m²)": round(rmse_tl, 1),
                "MAE (TL/m²)": round(mae_tl, 1),
                "MAPE (%)": round(mape_pct, 2),
            },
        ]
    )

    return {
        "model": final_model,
        "metadata": new_meta,
        "combined_df": sanitize_export_df(combined),
        "comparison_df": comparison_df,
        "n_uploaded": int(len(up)),
        "timestamp_utc": ts_utc,
        "version_tag": version_tag,
    }


def export_session_model_bytes(model: Any) -> bytes:
    """Serialize a retrained session model strictly in memory for user download."""
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return buf.getvalue()


# =============================================================================
# 10. Programmatic Brand Emblem & Real Yalova Silhouette Hero SVG (Zero Compass)
# =============================================================================
try:
    import streamlit as _st

    _cache_svg = _st.cache_data(show_spinner=False)
except Exception:  # pragma: no cover - fallback when streamlit unavailable
    def _cache_svg(fn):
        return fn


def _ring_to_svg_path(
    coords: Any,
    minx: float,
    maxy: float,
    scale: float,
    ox: float,
    oy: float,
) -> str:
    pts = list(coords)
    if len(pts) < 3:
        return ""
    parts: List[str] = []
    for idx, (x, y) in enumerate(pts):
        sx = ox + (float(x) - minx) * scale
        sy = oy + (maxy - float(y)) * scale
        cmd = "M" if idx == 0 else "L"
        parts.append(f"{cmd}{sx:.1f},{sy:.1f}")
    return "".join(parts) + "Z"


def _geom_to_svg_d(
    geom: Any,
    minx: float,
    maxy: float,
    scale: float,
    ox: float,
    oy: float,
) -> str:
    if geom is None or geom.is_empty:
        return ""
    gtype = geom.geom_type
    if gtype == "Polygon":
        segs = [_ring_to_svg_path(geom.exterior.coords, minx, maxy, scale, ox, oy)]
        for interior in geom.interiors:
            segs.append(_ring_to_svg_path(interior.coords, minx, maxy, scale, ox, oy))
        return "".join(s for s in segs if s)
    if gtype == "MultiPolygon":
        return "".join(
            _geom_to_svg_d(poly, minx, maxy, scale, ox, oy) for poly in geom.geoms
        )
    if gtype == "GeometryCollection":
        return "".join(
            _geom_to_svg_d(sub, minx, maxy, scale, ox, oy)
            for sub in geom.geoms
            if sub.geom_type in ("Polygon", "MultiPolygon")
        )
    return ""


def build_rexgeo_emblem_svg(size: int = 36) -> str:
    """Minimal geometric hexagonal/rhombus geospatial land-parcel pin (Coastal Teal + Copper)."""
    s = int(max(16, size))
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 36 36" '
        f'role="img" aria-label="RexGeo emblem" style="display:block;flex-shrink:0;">'
        '<defs>'
        '<linearGradient id="rexEmbBg" x1="0%" y1="0%" x2="100%" y2="100%">'
        '<stop offset="0%" stop-color="#0D9488"/>'
        '<stop offset="100%" stop-color="#0B192C"/>'
        '</linearGradient>'
        '<linearGradient id="rexEmbPin" x1="0%" y1="0%" x2="100%" y2="100%">'
        '<stop offset="0%" stop-color="#2DD4BF"/>'
        '<stop offset="100%" stop-color="#0D9488"/>'
        '</linearGradient>'
        '</defs>'
        '<polygon points="18,2 32,10 32,26 18,34 4,26 4,10" fill="url(#rexEmbBg)" '
        'stroke="rgba(45,212,191,0.55)" stroke-width="1.2" stroke-linejoin="round"/>'
        '<polygon points="18,8 27,16 18,28 9,16" fill="url(#rexEmbPin)" fill-opacity="0.92" '
        'stroke="rgba(255,255,255,0.65)" stroke-width="0.9" stroke-linejoin="round"/>'
        '<path d="M9,16 L18,19 L27,16 M18,19 L18,28" fill="none" '
        'stroke="rgba(11,25,44,0.45)" stroke-width="0.9"/>'
        '<circle cx="18" cy="15.5" r="3.1" fill="#F59E0B" stroke="#FFFFFF" stroke-width="1.2"/>'
        '</svg>'
    )


@_cache_svg
def build_yalova_hero_svg(
    districts_path: str = DISTRICTS_GPKG_PATH,
    width: int = 480,
    height: int = 240,
) -> str:
    """Generate a clean architectural SVG from the 6 real Yalova OSM district polygons (EPSG:32635)."""
    gdf = gpd.read_file(districts_path)
    if gdf.crs is None or gdf.crs.to_epsg() != 32635:
        gdf = gdf.to_crs("EPSG:32635")
    gdf = gdf.copy()
    gdf["geometry"] = gdf["geometry"].simplify(180.0, preserve_topology=True)

    minx, miny, maxx, maxy = [float(v) for v in gdf.total_bounds]
    data_w = max(maxx - minx, 1.0)
    data_h = max(maxy - miny, 1.0)

    pad_x = 24.0
    pad_y = 22.0
    inner_w = max(float(width) - 2.0 * pad_x, 1.0)
    inner_h = max(float(height) - 2.0 * pad_y, 1.0)
    scale = min(inner_w / data_w, inner_h / data_h)
    ox = (float(width) - data_w * scale) * 0.5
    oy = (float(height) - data_h * scale) * 0.5

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" '
        'role="img" aria-label="Yalova Province 6 Districts Map Silhouette" '
        'style="max-width:480px;height:auto;display:block;margin-left:auto;">',
        '<defs>',
        '<linearGradient id="rexCoastGrad" x1="0%" y1="0%" x2="100%" y2="0%">',
        '<stop offset="0%" stop-color="#2DD4BF" stop-opacity="0.58"/>',
        '<stop offset="52%" stop-color="#14B8A6" stop-opacity="0.52"/>',
        '<stop offset="100%" stop-color="#F59E0B" stop-opacity="0.60"/>',
        '</linearGradient>',
        '<radialGradient id="rexGlowTeal" cx="50%" cy="50%" r="50%">',
        '<stop offset="0%" stop-color="#2DD4BF" stop-opacity="0.55"/>',
        '<stop offset="100%" stop-color="#2DD4BF" stop-opacity="0"/>',
        '</radialGradient>',
        '<radialGradient id="rexGlowAmber" cx="50%" cy="50%" r="50%">',
        '<stop offset="0%" stop-color="#F59E0B" stop-opacity="0.65"/>',
        '<stop offset="100%" stop-color="#F59E0B" stop-opacity="0"/>',
        '</radialGradient>',
        '</defs>',
    ]

    # Faint architectural topographic gridlines (zero compass motifs)
    parts.append('<g aria-hidden="true">')
    for gx in range(48, int(width), 48):
        parts.append(
            f'<line x1="{gx}" y1="8" x2="{gx}" y2="{height - 8}" '
            'stroke="rgba(148,163,184,0.08)" stroke-width="0.75"/>'
        )
    for gy in range(40, int(height), 40):
        parts.append(
            f'<line x1="10" y1="{gy}" x2="{width - 10}" y2="{gy}" '
            'stroke="rgba(148,163,184,0.08)" stroke-width="0.75"/>'
        )
    for tx, ty in [(96, 80), (192, 160), (288, 80), (384, 160)]:
        parts.append(
            f'<path d="M{tx - 4},{ty}L{tx + 4},{ty}M{tx},{ty - 4}L{tx},{ty + 4}" '
            'stroke="rgba(148,163,184,0.22)" stroke-width="0.75"/>'
        )
    parts.append('</g>')

    # 6 real Yalova district polygons
    parts.append('<g aria-label="Districts">')
    label_offsets: Dict[str, Tuple[float, float, str]] = {
        "Armutlu": (0.0, 15.0, "middle"),
        "Çınarcık": (-6.0, -10.0, "end"),
        "Termal": (-5.0, 15.0, "end"),
        "Merkez": (0.0, -11.0, "middle"),
        "Çiftlikköy": (2.0, 15.0, "middle"),
        "Altınova": (6.0, -10.0, "start"),
    }
    node_items: List[Tuple[str, float, float]] = []

    for _, row in gdf.iterrows():
        dname = str(row.get("ilce_osm", row.get("district", "Yalova"))).strip()
        geom = row.geometry
        d_str = _geom_to_svg_d(geom, minx, maxy, scale, ox, oy)
        if not d_str:
            continue
        fill_col = "rgba(20,184,166,0.14)" if dname == "Merkez" else "rgba(20,184,166,0.09)"
        parts.append(
            f'<path data-district="{dname}" d="{d_str}" fill="{fill_col}" '
            'stroke="rgba(148,163,184,0.34)" stroke-width="1.05" '
            'stroke-linejoin="round" fill-rule="evenodd"/>'
        )
        rp = geom.representative_point()
        rx = ox + (float(rp.x) - minx) * scale
        ry = oy + (maxy - float(rp.y)) * scale
        node_items.append((dname, rx, ry))
    parts.append('</g>')

    # Luminous outer provincial coastline outline
    try:
        outer_geom = gdf.geometry.union_all()
    except AttributeError:
        outer_geom = gdf.unary_union
    outer_d = _geom_to_svg_d(outer_geom, minx, maxy, scale, ox, oy)
    if outer_d:
        parts.append(
            f'<path d="{outer_d}" fill="none" stroke="rgba(45,212,191,0.18)" '
            'stroke-width="4.2" stroke-linejoin="round"/>'
        )
        parts.append(
            f'<path d="{outer_d}" fill="none" stroke="url(#rexCoastGrad)" '
            'stroke-width="1.75" stroke-linejoin="round" stroke-linecap="round"/>'
        )

    # Subtle glowing accent dots + micro-labels at real district representative points
    parts.append('<g aria-label="District Labels">')
    for dname, rx, ry in node_items:
        is_cap = dname == "Merkez"
        glow_id = "rexGlowAmber" if is_cap else "rexGlowTeal"
        dot_fill = "#F59E0B" if is_cap else "#2DD4BF"
        dx, dy, anchor = label_offsets.get(dname, (0.0, -10.0, "middle"))
        parts.append(f'<circle cx="{rx:.1f}" cy="{ry:.1f}" r="9" fill="url(#{glow_id})"/>')
        parts.append(
            f'<circle cx="{rx:.1f}" cy="{ry:.1f}" r="{"3.6" if is_cap else "2.9"}" '
            f'fill="{dot_fill}" stroke="#0B192C" stroke-width="0.9"/>'
        )
        parts.append(
            f'<text x="{rx + dx:.1f}" y="{ry + dy:.1f}" text-anchor="{anchor}" '
            'font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif" '
            'font-size="10" font-weight="500" fill="#CBD5E1" fill-opacity="0.88" '
            f'letter-spacing="0.01em">{dname}</text>'
        )
    parts.append('</g>')
    parts.append('</svg>')
    return "".join(parts)
