"""Phase 4 — Full-Province 30 m Valuation, Price Index, CQR Uncertainty,
OOD Applicability & Zoning Premium Mapping (v2.0.0)
================================================================================
Generates 7 LZW-compressed float32 GeoTIFFs under outputs/v2/rasters/,
per-district zonal statistics CSV & full JSON audit under outputs/v2/,
and 4 publication-grade 300-DPI cartographic maps under outputs/v2/figures/.

Strict Guardrails:
  - Zero Dummy Data Policy: strictly real local data and trained v2.0.0 models.
  - Does NOT retrain any model or modify models/v2/, data/raw/, data/rasters/,
    models/best_model.joblib, or models/model_metadata.json.
  - Privacy: NEVER includes `ilan_no`, `url`, or `kimden` anywhere in outputs/v2/.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from typing import Any

import geopandas as gpd
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import BoundaryNorm, ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from rasterio.features import rasterize

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# =============================================================================
# PATHS & CONSTANTS
# =============================================================================
MODELS_V2_DIR = os.path.join(ROOT_DIR, "models", "v2")
BEST_MODEL_PATH = os.path.join(MODELS_V2_DIR, "best_model_v2.joblib")
CQR_BUNDLE_PATH = os.path.join(MODELS_V2_DIR, "cqr_uncertainty_v2.joblib")
META_V2_PATH = os.path.join(MODELS_V2_DIR, "model_metadata_v2.json")

RASTERS_V2_DIR = os.path.join(ROOT_DIR, "data", "rasters_v2")
REG_CSV = os.path.join(ROOT_DIR, "data", "processed", "regression_dataset_v2.csv")
PROV_GPKG = os.path.join(ROOT_DIR, "data", "vectors", "yalova_province_osm_32635.gpkg")
DIST_GPKG = os.path.join(ROOT_DIR, "data", "vectors", "yalova_districts_osm.gpkg")

V1_RASTERS_DIR = os.path.join(ROOT_DIR, "data", "rasters")
V1_PRICE_TIF = os.path.join(V1_RASTERS_DIR, "yalova_predicted_price_30m.tif")
V1_INDEX_TIF = os.path.join(V1_RASTERS_DIR, "yalova_price_index_30m.tif")
V1_META_PATH = os.path.join(ROOT_DIR, "models", "model_metadata.json")

OUT_V2_DIR = os.path.join(ROOT_DIR, "outputs", "v2")
OUT_RASTERS_DIR = os.path.join(OUT_V2_DIR, "rasters")
OUT_FIG_DIR = os.path.join(OUT_V2_DIR, "figures")
SELECTED_FEATS_JSON = os.path.join(OUT_V2_DIR, "selected_features_v2.json")

OUT_ZONAL_CSV = os.path.join(OUT_V2_DIR, "district_zonal_stats_v2.csv")
OUT_AUDIT_JSON = os.path.join(OUT_V2_DIR, "phase4_raster_audit_v2.json")

EXPECTED_CRS = "EPSG:32635"
EXPECTED_SHAPE = (1105, 2187)
EXPECTED_VALID_PIXELS = 876_495
CHUNK_SIZE = 50_000
PIXEL_AREA_KM2 = (30.0 * 30.0) / 1e6

DISTRICT_ORDER = ["Merkez", "Çiftlikköy", "Çınarcık", "Altınova", "Armutlu", "Termal"]
FORBIDDEN_PRIVACY_TOKENS = ["ilan_no", "url", "kimden"]

# Exact 17 spatial features from selected_features_v2.json -> (filename, apply_log1p, apply_tiny_noise_clip)
SPATIAL_RASTER_MAP: dict[str, tuple[str, bool, bool]] = {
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

OUTPUT_TIF_SPECS = [
    ("pred_konut_tl", "yalova_v2_predicted_price_konut_30m.tif", "Predicted Konut 575m2 (TL/m2)"),
    ("price_index_konut", "yalova_v2_price_index_konut_30m.tif", "Price Index Konut 575m2 (Median=100)"),
    ("p10_cqr_tl", "yalova_v2_cqr_p10_30m.tif", "CQR P10 Lower Bound (TL/m2)"),
    ("p90_cqr_tl", "yalova_v2_cqr_p90_30m.tif", "CQR P90 Upper Bound (TL/m2)"),
    ("cqr_ratio", "yalova_v2_cqr_uncertainty_ratio_30m.tif", "CQR Relative Uncertainty (P90/P10)"),
    ("ood_dist", "yalova_v2_ood_distance_30m.tif", "OOD Mean 5-NN Distance (std. 23-feat)"),
    ("pred_tarla_tl", "yalova_v2_predicted_price_tarla_30m.tif", "Predicted Tarla 575m2 (TL/m2)"),
]

# Subtle label offsets (meters, EPSG:32635) to guarantee zero overlap for compact districts
DISTRICT_LABEL_OFFSETS: dict[str, tuple[float, float]] = {
    "Merkez": (250.0, 200.0),
    "Çiftlikköy": (0.0, 0.0),
    "Çınarcık": (-800.0, -400.0),
    "Altınova": (0.0, 0.0),
    "Armutlu": (0.0, 0.0),
    "Termal": (-300.0, -350.0),
}

plt.rcParams.update(
    {
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
    }
)


# =============================================================================
# HELPERS
# =============================================================================
def log_to_tl(pred_log: np.ndarray, smear: float = 1.0) -> np.ndarray:
    return np.maximum(np.expm1(np.clip(pred_log, -5.0, 15.0)) * smear, 1.0)


def array_dist_stats(vals: np.ndarray) -> dict[str, Any]:
    finite = vals[np.isfinite(vals)]
    q = np.percentile(finite, [0, 25, 50, 75, 95, 100])
    return {
        "valid_pixels": int(finite.size),
        "min": round(float(q[0]), 4),
        "q1": round(float(q[1]), 4),
        "median": round(float(q[2]), 4),
        "q3": round(float(q[3]), 4),
        "p95": round(float(q[4]), 4),
        "max": round(float(q[5]), 4),
        "mean": round(float(np.mean(finite)), 4),
    }


def assert_privacy_clean_text(text: str, label: str) -> None:
    low = text.lower()
    for tok in FORBIDDEN_PRIVACY_TOKENS:
        if tok in low:
            raise AssertionError(f"PRIVACY VIOLATION: forbidden token '{tok}' found in {label}")


def add_vector_overlays(
    ax: plt.Axes,
    prov_gdf: gpd.GeoDataFrame,
    dist_gdf: gpd.GeoDataFrame,
    label_fontsize: float = 8.0,
) -> None:
    dist_gdf.boundary.plot(ax=ax, color="#374151", linewidth=0.75, alpha=0.85, zorder=5)
    prov_gdf.boundary.plot(ax=ax, color="#111827", linewidth=1.15, alpha=0.95, zorder=6)

    halo = [pe.withStroke(linewidth=2.4, foreground="white", alpha=0.92)]
    for _, row in dist_gdf.iterrows():
        name = str(row["ilce_osm"])
        pt = row.geometry.representative_point()
        dx, dy = DISTRICT_LABEL_OFFSETS.get(name, (0.0, 0.0))
        ax.text(
            pt.x + dx,
            pt.y + dy,
            name,
            fontsize=label_fontsize,
            fontweight="bold",
            color="#111827",
            ha="center",
            va="center",
            path_effects=halo,
            zorder=8,
        )


def add_scalebar_and_north(ax: plt.Axes, bounds: Any, bar_km: float = 10.0) -> None:
    xmin, ymin, xmax, ymax = bounds.left, bounds.bottom, bounds.right, bounds.top
    dx = xmax - xmin
    dy = ymax - ymin

    bar_len = bar_km * 1000.0
    x0 = xmin + 0.035 * dx
    y0 = ymin + 0.065 * dy
    tick_h = 0.011 * dy

    ax.plot([x0, x0 + bar_len], [y0, y0], color="#111827", linewidth=3.0, solid_capstyle="butt", zorder=10)
    ax.plot([x0, x0], [y0 - tick_h, y0 + tick_h], color="#111827", linewidth=1.5, zorder=10)
    ax.plot(
        [x0 + bar_len, x0 + bar_len],
        [y0 - tick_h, y0 + tick_h],
        color="#111827",
        linewidth=1.5,
        zorder=10,
    )
    ax.text(
        x0 + bar_len / 2.0,
        y0 + 0.022 * dy,
        f"{int(bar_km)} km",
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color="#111827",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.82),
        zorder=10,
    )

    # North arrow at top-left in clean open Marmara Sea area (avoids Altınova tip)
    nx = xmin + 0.048 * dx
    ny = ymax - 0.17 * dy
    ax.annotate(
        "N",
        xy=(nx, ny + 0.095 * dy),
        xytext=(nx, ny),
        arrowprops=dict(facecolor="#111827", edgecolor="#111827", width=2.0, headwidth=7.5, headlength=8.5),
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#111827",
        zorder=10,
    )


def style_geo_axis(ax: plt.Axes, bounds: Any, show_ylabel: bool = True) -> None:
    ax.set_facecolor("#eef2f6")
    pad_x = 0.02 * (bounds.right - bounds.left)
    pad_y = 0.03 * (bounds.top - bounds.bottom)
    ax.set_xlim(bounds.left - pad_x, bounds.right + pad_x)
    ax.set_ylim(bounds.bottom - pad_y, bounds.top + pad_y)
    ax.set_aspect("equal")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.0f} km"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.0f} km"))
    ax.set_xlabel("Easting (EPSG:32635 — UTM 35N)", fontsize=9.0, color="#374151")
    if show_ylabel:
        ax.set_ylabel("Northing (EPSG:32635 — UTM 35N)", fontsize=9.0, color="#374151")
    else:
        ax.set_ylabel("")
    ax.tick_params(labelsize=8.0, colors="#374151")
    ax.grid(True, linestyle=":", linewidth=0.5, color="#9ca3af", alpha=0.5)
    for spine in ax.spines.values():
        spine.set_edgecolor("#cbd5e1")
        spine.set_linewidth(0.8)


def add_stats_box(ax: plt.Axes, lines: list[str], loc: str = "lower right", fontsize: float = 8.0) -> None:
    if loc == "lower right":
        x, y, ha, va = 0.985, 0.035, "right", "bottom"
    elif loc == "upper left":
        x, y, ha, va = 0.015, 0.965, "left", "top"
    else:
        x, y, ha, va = 0.985, 0.965, "right", "top"
    ax.text(
        x,
        y,
        "\n".join(lines),
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=fontsize,
        color="#111827",
        bbox=dict(boxstyle="round,pad=0.38", fc="white", ec="#cbd5e1", alpha=0.92),
        zorder=11,
    )


def summarize_v1_rasters() -> dict[str, Any]:
    out: dict[str, Any] = {}
    if os.path.isfile(V1_META_PATH):
        with open(V1_META_PATH, "r", encoding="utf-8") as f:
            v1_meta = json.load(f)
        out["model_version"] = v1_meta.get("model_version")
        out["winning_model"] = v1_meta.get("best_model")
        out["smearing_factor"] = v1_meta.get("smearing_factor")
        out["n_samples"] = v1_meta.get("n_samples")
        out["reference_area_m2"] = v1_meta.get("default_values", {}).get("area_m2")
        out["reference_imar"] = v1_meta.get("default_values", {}).get("imar_durumu")

    for key, path in [("predicted_price_tl", V1_PRICE_TIF), ("price_index", V1_INDEX_TIF)]:
        if os.path.isfile(path):
            with rasterio.open(path) as src:
                arr = src.read(1).astype(np.float64)
                nd = src.nodata
                mask = np.isfinite(arr)
                if nd is not None and not np.isnan(nd):
                    mask &= arr != float(nd)
                st = array_dist_stats(arr[mask])
                st["shape"] = list(src.shape)
                st["crs"] = str(src.crs)
                st["file_size_mb"] = round(os.path.getsize(path) / (1024 * 1024), 3)
                out[key] = st
    return out


# =============================================================================
# MAIN PIPELINE
# =============================================================================
def main() -> None:
    os.makedirs(OUT_RASTERS_DIR, exist_ok=True)
    os.makedirs(OUT_FIG_DIR, exist_ok=True)

    print("=" * 98)
    print("PHASE 4 — FULL-PROVINCE 30 m VALUATION, UNCERTAINTY, OOD & ZONING PREMIUM MAPPING (v2.0.0)")
    print("=" * 98)

    # -------------------------------------------------------------------------
    # 1. Load Production Artifacts & Strict Raster Grid Alignment
    # -------------------------------------------------------------------------
    with open(META_V2_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(SELECTED_FEATS_JSON, "r", encoding="utf-8") as f:
        feat_contract = json.load(f)

    best_model = joblib.load(BEST_MODEL_PATH)
    cqr_bundle = joblib.load(CQR_BUNDLE_PATH)

    feature_cols: list[str] = list(meta["feature_cols"])
    num_cols: list[str] = list(meta["num_cols"])
    cat_cols: list[str] = list(meta["cat_cols"])
    global_smear = float(meta["global_duan_smearing_factor"])

    assert len(feature_cols) == 26, f"Expected 26 features, got {len(feature_cols)}"
    assert len(SPATIAL_RASTER_MAP) == 17, f"Expected 17 spatial features, got {len(SPATIAL_RASTER_MAP)}"
    contract_all = set(feat_contract["numeric_features"]) | set(feat_contract["categorical_features"])
    assert set(feature_cols) == contract_all, "Feature mismatch between model metadata and selected_features_v2.json"
    non_spatial_expected = {
        "log_area_m2",
        "kaks_emsal_num",
        "has_emsal",
        "gabari_num",
        "has_gabari",
        "is_imarli",
        "is_mustakil",
        "imar_durumu",
        "tapu_durumu",
    }
    assert set(SPATIAL_RASTER_MAP.keys()) | non_spatial_expected == set(feature_cols), (
        "Spatial + parcel feature partition does not exactly equal feature_cols!"
    )

    print(
        f"[OK] Loaded v2.0.0 artifacts | model={meta['winning_model']} ({type(best_model).__name__}) "
        f"| global_duan_smear={global_smear:.6f}"
    )
    print(
        f"[OK] Loaded CQR bundle ({type(cqr_bundle).__name__}) | q_hat={cqr_bundle.q_hat:.4f} "
        f"| ood_p95={cqr_bundle.ood_p95:.4f} | ood_p99={cqr_bundle.ood_p99:.4f}"
    )

    # Load training dataset strictly for range sanity check + anonymous (x, y) overlay
    reg_df = pd.read_csv(REG_CSV)
    assert len(reg_df) == 302, f"Expected 302 training rows, got {len(reg_df)}"
    train_x = reg_df["x"].to_numpy(dtype=np.float64)
    train_y = reg_df["y"].to_numpy(dtype=np.float64)
    assert np.isfinite(train_x).all() and np.isfinite(train_y).all()

    # Load official OSM province & 6-district polygons (reproject to EPSG:32635 if needed)
    prov_gdf = gpd.read_file(PROV_GPKG)
    if str(prov_gdf.crs) != EXPECTED_CRS:
        prov_gdf = prov_gdf.to_crs(EXPECTED_CRS)
    dist_gdf = gpd.read_file(DIST_GPKG)
    if str(dist_gdf.crs) != EXPECTED_CRS:
        dist_gdf = dist_gdf.to_crs(EXPECTED_CRS)
    assert len(dist_gdf) == 6, f"Expected 6 districts, got {len(dist_gdf)}"
    assert set(dist_gdf["ilce_osm"].tolist()) == set(DISTRICT_ORDER), "District names mismatch!"
    dist_gdf = dist_gdf.set_index("ilce_osm").loc[DISTRICT_ORDER].reset_index()

    print("\n--- Pre-Stacking Alignment Check Across 17 Input Rasters (data/rasters_v2/) ---")
    ref_transform = None
    ref_crs = None
    ref_shape = None
    ref_bounds = None
    ref_profile = None
    ref_mask = None
    raw_rasters: dict[str, np.ndarray] = {}

    for feat, (fname, apply_log1p, clip_tiny) in SPATIAL_RASTER_MAP.items():
        path = os.path.join(RASTERS_V2_DIR, fname)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing required v2 raster: {path}")
        with rasterio.open(path) as src:
            arr = src.read(1).astype(np.float64)
            nd = src.nodata
            mask = np.isfinite(arr)
            if nd is not None and not np.isnan(nd):
                mask &= ~np.isclose(arr, float(nd), atol=1e-3)
            if ref_mask is None:
                ref_crs = str(src.crs)
                ref_shape = src.shape
                ref_transform = src.transform
                ref_bounds = src.bounds
                ref_profile = src.profile.copy()
                ref_mask = mask
                assert ref_crs == EXPECTED_CRS, f"CRS mismatch for {fname}: {ref_crs}"
                assert ref_shape == EXPECTED_SHAPE, f"Shape mismatch for {fname}: {ref_shape}"
                assert int(ref_mask.sum()) == EXPECTED_VALID_PIXELS, (
                    f"Valid mask count mismatch for {fname}: {int(ref_mask.sum())}"
                )
            else:
                assert str(src.crs) == ref_crs, f"CRS mismatch for {fname}: {src.crs} vs {ref_crs}"
                assert src.shape == ref_shape, f"Shape mismatch for {fname}: {src.shape} vs {ref_shape}"
                assert src.transform == ref_transform, f"Transform mismatch for {fname}"
                diff_px = int((mask != ref_mask).sum())
                assert diff_px == 0, f"Valid mask differs for {fname}: {diff_px} pixels"

            raw_rasters[feat] = arr

    print(
        f"[PASS] All 17 rasters aligned | CRS={ref_crs} | shape={ref_shape} | "
        f"transform={tuple(round(v, 3) for v in ref_transform[:6])} | "
        f"valid_pixels={int(ref_mask.sum()):,} (0 pixel diff across all 17)"
    )

    # Extract 1D valid vectors with exact preprocessing matching step2c_build_dataset_v2.py
    rows_idx, cols_idx = np.where(ref_mask)
    n_valid = int(rows_idx.size)
    valid_vecs: dict[str, np.ndarray] = {}

    for feat, (fname, apply_log1p, clip_tiny) in SPATIAL_RASTER_MAP.items():
        vals = raw_rasters[feat][rows_idx, cols_idx].astype(np.float64, copy=True)
        if clip_tiny:
            vals = np.where(np.abs(vals) < 1e-7, 0.0, vals)
        if feat == "landcover":
            lc_codes = np.rint(vals).astype(np.int64).astype(str)
            valid_vecs[feat] = lc_codes
        elif apply_log1p:
            valid_vecs[feat] = np.log1p(np.maximum(vals, 0.0))
        else:
            valid_vecs[feat] = vals
        assert np.isfinite(vals).all(), f"Non-finite value inside valid mask for {feat}"

    # Free 2D input rasters after extraction to keep memory lean
    raw_rasters.clear()

    # Training-vs-raster range sanity check (16 numeric spatial features)
    print("\n--- Training vs Raster Range Sanity Check (16 Numeric Spatial Features, Post-Transform) ---")
    hdr = (
        f"{'Feature':<28} | {'Tr_Min':>9} {'Tr_Med':>9} {'Tr_Max':>9} | "
        f"{'Ra_Min':>9} {'Ra_Med':>9} {'Ra_Max':>9} | {'OK':>4}"
    )
    print(hdr)
    print("-" * len(hdr))
    range_check_records: list[dict[str, Any]] = []
    for feat, (fname, apply_log1p, _) in SPATIAL_RASTER_MAP.items():
        if feat == "landcover":
            continue
        tr_vals = reg_df[feat].to_numpy(dtype=np.float64)
        ra_vals = valid_vecs[feat]
        tr_min, tr_med, tr_max = float(np.min(tr_vals)), float(np.median(tr_vals)), float(np.max(tr_vals))
        ra_min, ra_med, ra_max = float(np.min(ra_vals)), float(np.median(ra_vals)), float(np.max(ra_vals))
        ok = (tr_min >= ra_min - 1e-3) and (tr_max <= ra_max + 1e-3)
        print(
            f"{feat:<28} | {tr_min:>9.4f} {tr_med:>9.4f} {tr_max:>9.4f} | "
            f"{ra_min:>9.4f} {ra_med:>9.4f} {ra_max:>9.4f} | {('YES' if ok else 'NO'):>4}"
        )
        assert ok, f"Range sanity check FAILED for {feat}: train=[{tr_min}, {tr_max}] vs raster=[{ra_min}, {ra_max}]"
        range_check_records.append(
            {
                "feature": feat,
                "raster_file": fname,
                "log1p_applied": apply_log1p,
                "train_min": round(tr_min, 5),
                "train_median": round(tr_med, 5),
                "train_max": round(tr_max, 5),
                "raster_min": round(ra_min, 5),
                "raster_median": round(ra_med, 5),
                "raster_max": round(ra_max, 5),
                "within_raster_range": bool(ok),
            }
        )

    # Log landcover code distribution comparison
    lc_uniq, lc_cnt = np.unique(valid_vecs["landcover"], return_counts=True)
    lc_dist = {str(k): int(v) for k, v in zip(lc_uniq, lc_cnt)}
    train_lc_dist = {str(k).replace(".0", ""): int(v) for k, v in reg_df["landcover"].astype(str).value_counts().items()}
    print(f"\n[OK] Landcover raster codes: {lc_dist}")
    print(f"[OK] Landcover train  codes: {train_lc_dist}")

    # -------------------------------------------------------------------------
    # 2. Standardized Reference Parcels (Konut_575m2 & Tarla_575m2)
    # -------------------------------------------------------------------------
    log_area_575 = float(np.log1p(575.0))
    print(
        f"\n--- Standardized Reference Parcels ---\n"
        f"  Konut_575m2: area_m2=575.0 (log_area_m2={log_area_575:.6f}), imar_durumu='Konut', "
        f"tapu_durumu='Müstakil Tapulu', is_imarli=1, is_mustakil=1, has_emsal=0, has_gabari=0, "
        f"kaks_emsal_num=NaN (imputer->0.5), gabari_num=NaN (imputer->7.5)\n"
        f"  Tarla_575m2: identical except imar_durumu='Tarla', is_imarli=0"
    )

    # -------------------------------------------------------------------------
    # 3. Vectorized Chunked Inference Across All 876,495 Valid Pixels
    # -------------------------------------------------------------------------
    pred_konut_tl = np.empty(n_valid, dtype=np.float64)
    pred_tarla_tl = np.empty(n_valid, dtype=np.float64)
    p10_cqr_tl = np.empty(n_valid, dtype=np.float64)
    p50_tl = np.empty(n_valid, dtype=np.float64)
    p90_cqr_tl = np.empty(n_valid, dtype=np.float64)
    ood_dist = np.empty(n_valid, dtype=np.float64)

    n_chunks = int(np.ceil(n_valid / CHUNK_SIZE))
    print(f"\nRunning vectorized chunked inference ({n_valid:,} px in {n_chunks} chunks of {CHUNK_SIZE:,})...")
    t0 = time.perf_counter()

    for ci, start in enumerate(range(0, n_valid, CHUNK_SIZE), start=1):
        end = min(start + CHUNK_SIZE, n_valid)
        n = end - start

        base_data: dict[str, Any] = {
            "log_area_m2": np.full(n, log_area_575, dtype=np.float64),
            "kaks_emsal_num": np.full(n, np.nan, dtype=np.float64),
            "has_emsal": np.zeros(n, dtype=np.float64),
            "gabari_num": np.full(n, np.nan, dtype=np.float64),
            "has_gabari": np.zeros(n, dtype=np.float64),
            "is_imarli": np.ones(n, dtype=np.float64),
            "is_mustakil": np.ones(n, dtype=np.float64),
            "imar_durumu": np.full(n, "Konut", dtype=object),
            "tapu_durumu": np.full(n, "Müstakil Tapulu", dtype=object),
        }
        for feat in SPATIAL_RASTER_MAP:
            base_data[feat] = valid_vecs[feat][start:end]

        X_konut = pd.DataFrame(base_data, columns=feature_cols)
        X_tarla = X_konut.copy()
        X_tarla["imar_durumu"] = "Tarla"
        X_tarla["is_imarli"] = 0.0

        # Point predictions (Duan smearing applied strictly to mean point predictions)
        pk_log = np.asarray(best_model.predict(X_konut), dtype=np.float64)
        pt_log = np.asarray(best_model.predict(X_tarla), dtype=np.float64)
        pred_konut_tl[start:end] = log_to_tl(pk_log, global_smear)
        pred_tarla_tl[start:end] = log_to_tl(pt_log, global_smear)

        # CQR uncertainty & OOD distance on Konut_575m2
        intv = cqr_bundle.predict_intervals(X_konut)
        p10_cqr_tl[start:end] = np.asarray(intv["p10_tl"], dtype=np.float64)
        p50_tl[start:end] = np.asarray(intv["p50_tl"], dtype=np.float64)
        p90_cqr_tl[start:end] = np.asarray(intv["p90_tl"], dtype=np.float64)

        ood_res = cqr_bundle.ood_distance(X_konut)
        ood_dist[start:end] = np.asarray(ood_res["mean_knn_dist"], dtype=np.float64)

        if ci % 4 == 0 or ci == n_chunks:
            print(f"  Chunk {ci:>2}/{n_chunks} ({end:>7,}/{n_valid:,} px) | elapsed={time.perf_counter() - t0:.1f}s")

    infer_seconds = float(time.perf_counter() - t0)
    print(f"[OK] Inference finished in {infer_seconds:.2f}s ({infer_seconds / (n_valid / 10_000):.3f}s per 10k px)")

    # Derived layers
    zoning_premium_ratio = pred_konut_tl / np.maximum(pred_tarla_tl, 1.0)
    cqr_ratio = p90_cqr_tl / np.maximum(p10_cqr_tl, 1.0)
    cqr_width_tl = p90_cqr_tl - p10_cqr_tl
    province_median_konut = float(np.nanmedian(pred_konut_tl))
    price_index_konut = (pred_konut_tl / province_median_konut) * 100.0

    # Strict finiteness assertions
    arrays_dict = {
        "pred_konut_tl": pred_konut_tl,
        "price_index_konut": price_index_konut,
        "p10_cqr_tl": p10_cqr_tl,
        "p50_tl": p50_tl,
        "p90_cqr_tl": p90_cqr_tl,
        "cqr_ratio": cqr_ratio,
        "ood_dist": ood_dist,
        "pred_tarla_tl": pred_tarla_tl,
        "zoning_premium_ratio": zoning_premium_ratio,
    }
    for k, arr in arrays_dict.items():
        n_bad = int((~np.isfinite(arr)).sum())
        assert n_bad == 0, f"Found {n_bad} NaN/Inf values in {k} inside valid mask!"
    print("[PASS] 0 NaN / 0 Inf across all 876,495 valid pixels for every predicted & derived layer.")

    # Pixel-level consistency checks
    ordered_mask = p10_cqr_tl < p90_cqr_tl
    inside_mask = (p10_cqr_tl <= pred_konut_tl) & (pred_konut_tl <= p90_cqr_tl)
    below_mask = pred_konut_tl < p10_cqr_tl
    above_mask = pred_konut_tl > p90_cqr_tl

    ood_p95 = float(cqr_bundle.ood_p95)
    ood_p99 = float(cqr_bundle.ood_p99)
    in_domain_mask = ood_dist <= ood_p95
    mod_ood_mask = (ood_dist > ood_p95) & (ood_dist <= ood_p99)
    high_ood_mask = ood_dist > ood_p99

    consistency_audit = {
        "valid_pixels": n_valid,
        "p10_lt_p90_count": int(ordered_mask.sum()),
        "p10_lt_p90_pct": round(float(ordered_mask.mean() * 100.0), 4),
        "p10_le_pred_le_p90_count": int(inside_mask.sum()),
        "p10_le_pred_le_p90_pct": round(float(inside_mask.mean() * 100.0), 4),
        "pred_lt_p10_count": int(below_mask.sum()),
        "pred_lt_p10_pct": round(float(below_mask.mean() * 100.0), 4),
        "pred_gt_p90_count": int(above_mask.sum()),
        "pred_gt_p90_pct": round(float(above_mask.mean() * 100.0), 4),
        "zoning_premium_gt_1_pct": round(float((zoning_premium_ratio > 1.0).mean() * 100.0), 4),
        "ood_thresholds": {"p95": round(ood_p95, 4), "p99": round(ood_p99, 4)},
        "ood_in_domain_count": int(in_domain_mask.sum()),
        "ood_in_domain_pct": round(float(in_domain_mask.mean() * 100.0), 4),
        "ood_moderate_count": int(mod_ood_mask.sum()),
        "ood_moderate_pct": round(float(mod_ood_mask.mean() * 100.0), 4),
        "ood_high_count": int(high_ood_mask.sum()),
        "ood_high_pct": round(float(high_ood_mask.mean() * 100.0), 4),
    }

    print("\n--- Pixel-Level Consistency & OOD Breakdown ---")
    print(f"  p10_cqr < p90_cqr               : {consistency_audit['p10_lt_p90_count']:,} ({consistency_audit['p10_lt_p90_pct']:.2f}%)")
    print(f"  p10_cqr <= pred_konut <= p90_cqr: {consistency_audit['p10_le_pred_le_p90_count']:,} ({consistency_audit['p10_le_pred_le_p90_pct']:.2f}%)")
    print(f"  pred_konut < p10_cqr            : {consistency_audit['pred_lt_p10_count']:,} ({consistency_audit['pred_lt_p10_pct']:.2f}%)")
    print(f"  pred_konut > p90_cqr            : {consistency_audit['pred_gt_p90_count']:,} ({consistency_audit['pred_gt_p90_pct']:.2f}%)")
    print(f"  Konut > Tarla (premium > 1.0x)  : {consistency_audit['zoning_premium_gt_1_pct']:.2f}%")
    print(f"  OOD In-Domain (<= {ood_p95:.4f})      : {consistency_audit['ood_in_domain_count']:,} ({consistency_audit['ood_in_domain_pct']:.2f}%)")
    print(f"  OOD Moderate  (p95..{ood_p99:.4f})   : {consistency_audit['ood_moderate_count']:,} ({consistency_audit['ood_moderate_pct']:.2f}%)")
    print(f"  OOD High      (> {ood_p99:.4f})       : {consistency_audit['ood_high_count']:,} ({consistency_audit['ood_high_pct']:.2f}%)")

    # -------------------------------------------------------------------------
    # 4. Export 7 LZW-Compressed float32 GeoTIFFs & Verify Every File
    # -------------------------------------------------------------------------
    out_profile = ref_profile.copy()
    out_profile.update(
        driver="GTiff",
        dtype="float32",
        count=1,
        crs=ref_crs,
        transform=ref_transform,
        height=ref_shape[0],
        width=ref_shape[1],
        nodata=np.nan,
        compress="lzw",
        tiled=True,
        predictor=3,
    )

    print("\n--- Exporting & Verifying 7 LZW-Compressed float32 GeoTIFFs ---")
    raster_audit: dict[str, Any] = {}
    grids_2d: dict[str, np.ndarray] = {}

    for key, fname, desc in OUTPUT_TIF_SPECS:
        grid = np.full(ref_shape, np.nan, dtype=np.float32)
        grid[rows_idx, cols_idx] = arrays_dict[key].astype(np.float32)
        out_path = os.path.join(OUT_RASTERS_DIR, fname)
        with rasterio.open(out_path, "w", **out_profile) as dst:
            dst.write(grid, 1)

        # Re-open and verify
        with rasterio.open(out_path) as check:
            c_arr = check.read(1)
            c_valid = int(np.isfinite(c_arr).sum())
            assert str(check.crs) == EXPECTED_CRS, f"Export CRS mismatch: {fname}"
            assert check.shape == EXPECTED_SHAPE, f"Export shape mismatch: {fname}"
            assert check.dtypes[0] == "float32", f"Export dtype mismatch: {fname}"
            assert c_valid == EXPECTED_VALID_PIXELS, f"Export valid count mismatch for {fname}: {c_valid}"

        fsize_mb = os.path.getsize(out_path) / (1024 * 1024)
        st = array_dist_stats(arrays_dict[key])
        st["description"] = desc
        st["file_path"] = f"outputs/v2/rasters/{fname}"
        st["file_size_mb"] = round(float(fsize_mb), 3)
        st["crs"] = EXPECTED_CRS
        st["shape"] = list(EXPECTED_SHAPE)
        st["dtype"] = "float32"
        raster_audit[key] = st
        grids_2d[key] = grid

        print(
            f"  [OK] {fname:<42} | {fsize_mb:6.2f} MB | valid={c_valid:,} | "
            f"min={st['min']:>9,.2f} | med={st['median']:>9,.2f} | p95={st['p95']:>10,.2f} | max={st['max']:>10,.2f}"
        )

    # Also build 2D grid for zoning premium ratio (used in Map 4)
    zoning_grid = np.full(ref_shape, np.nan, dtype=np.float32)
    zoning_grid[rows_idx, cols_idx] = zoning_premium_ratio.astype(np.float32)
    zoning_stats = array_dist_stats(zoning_premium_ratio)

    # -------------------------------------------------------------------------
    # 5. Per-District Zonal Statistics & JSON Audit
    # -------------------------------------------------------------------------
    print("\n--- Computing Per-District Zonal Statistics (Official OSM Polygons) ---")
    shapes = [(geom, i + 1) for i, geom in enumerate(dist_gdf.geometry)]
    dist_ras = rasterize(
        shapes,
        out_shape=ref_shape,
        transform=ref_transform,
        fill=0,
        dtype="uint8",
        all_touched=False,
    )
    dist_id_valid = dist_ras[rows_idx, cols_idx]
    unassigned_coastal_px = int((dist_id_valid == 0).sum())

    def _compute_zonal_row(label: str, m: np.ndarray) -> dict[str, Any]:
        cnt = int(m.sum())
        pk = pred_konut_tl[m]
        pt = pred_tarla_tl[m]
        idx_v = price_index_konut[m]
        zp = zoning_premium_ratio[m]
        cr = cqr_ratio[m]
        cw = cqr_width_tl[m]
        od = ood_dist[m]
        return {
            "district": label,
            "valid_pixels": cnt,
            "area_km2": round(cnt * PIXEL_AREA_KM2, 2),
            "pred_median_tl": round(float(np.median(pk)), 1),
            "pred_mean_tl": round(float(np.mean(pk)), 1),
            "pred_p10_tl": round(float(np.percentile(pk, 10)), 1),
            "pred_p90_tl": round(float(np.percentile(pk, 90)), 1),
            "price_index_median": round(float(np.median(idx_v)), 2),
            "pct_area_index_gt_150": round(float((idx_v > 150.0).mean() * 100.0), 2),
            "tarla_median_tl": round(float(np.median(pt)), 1),
            "zoning_premium_median": round(float(np.median(zp)), 3),
            "cqr_ratio_median": round(float(np.median(cr)), 3),
            "cqr_width_median_tl": round(float(np.median(cw)), 1),
            "ood_dist_median": round(float(np.median(od)), 3),
            "pct_in_domain": round(float((od <= ood_p95).mean() * 100.0), 2),
            "pct_moderate_ood": round(float(((od > ood_p95) & (od <= ood_p99)).mean() * 100.0), 2),
            "pct_high_ood": round(float((od > ood_p99).mean() * 100.0), 2),
        }

    zonal_rows = []
    for i, dname in enumerate(DISTRICT_ORDER, start=1):
        zonal_rows.append(_compute_zonal_row(dname, dist_id_valid == i))
    zonal_rows.append(_compute_zonal_row("All Yalova", np.ones(n_valid, dtype=bool)))

    zonal_df = pd.DataFrame(zonal_rows)
    zonal_csv_str = zonal_df.to_csv(index=False)
    assert_privacy_clean_text(zonal_csv_str, OUT_ZONAL_CSV)
    zonal_df.to_csv(OUT_ZONAL_CSV, index=False, encoding="utf-8")
    print(f"[OK] Saved zonal stats: outputs/v2/district_zonal_stats_v2.csv (unassigned coastal edge px={unassigned_coastal_px:,})")
    print(zonal_df.to_string(index=False))

    # v1 vs v2 summary comparison
    v1_summary = summarize_v1_rasters()
    v2_price_st = raster_audit["pred_konut_tl"]
    v1_price_st = v1_summary.get("predicted_price_tl", {})
    v1_vs_v2_comp = {
        "v1_0_0": v1_summary,
        "v2_0_0": {
            "model_version": meta["model_version"],
            "winning_model": meta["winning_model"],
            "global_duan_smearing_factor": global_smear,
            "n_samples": meta["n_samples"],
            "reference_area_m2": 575.0,
            "reference_imar": "Konut",
            "predicted_price_tl": v2_price_st,
            "price_index": raster_audit["price_index_konut"],
            "zoning_premium_konut_over_tarla": zoning_stats,
        },
        "delta_median_konut_tl": (
            round(v2_price_st["median"] - v1_price_st["median"], 2) if "median" in v1_price_st else None
        ),
        "delta_mean_konut_tl": (
            round(v2_price_st["mean"] - v1_price_st["mean"], 2) if "mean" in v1_price_st else None
        ),
        "note": (
            "Both maps evaluate a standardized 575 m2 Konut Müstakil Tapulu parcel. "
            "v2.0.0 uses CatBoost_Default on the tightened OSM-clipped land mask (876,495 px vs v1.0.0 937,320 px), "
            "26 pruned features (S5_Greedy_Forward_From_Tier1), and global Duan smearing 1.017994."
        ),
    }

    audit_payload = {
        "phase": "phase4_generate_maps_v2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": meta["model_version"],
        "winning_model": meta["winning_model"],
        "feature_contract": meta["feature_contract_name"],
        "global_duan_smearing_factor": global_smear,
        "reference_parcels": {
            "primary": {
                "name": "Konut_575m2",
                "area_m2": 575.0,
                "log_area_m2": round(log_area_575, 6),
                "imar_durumu": "Konut",
                "tapu_durumu": "Müstakil Tapulu",
                "is_imarli": 1,
                "is_mustakil": 1,
                "has_emsal": 0,
                "has_gabari": 0,
                "kaks_emsal_num": None,
                "gabari_num": None,
                "imputer_fills": {"kaks_emsal_num": 0.5, "gabari_num": 7.5},
            },
            "counterfactual": {
                "name": "Tarla_575m2",
                "area_m2": 575.0,
                "log_area_m2": round(log_area_575, 6),
                "imar_durumu": "Tarla",
                "tapu_durumu": "Müstakil Tapulu",
                "is_imarli": 0,
                "is_mustakil": 1,
                "has_emsal": 0,
                "has_gabari": 0,
                "kaks_emsal_num": None,
                "gabari_num": None,
            },
        },
        "grid_alignment": {
            "n_input_rasters_checked": len(SPATIAL_RASTER_MAP),
            "crs": EXPECTED_CRS,
            "shape": list(EXPECTED_SHAPE),
            "transform": list(ref_transform[:6]),
            "valid_pixels": n_valid,
            "mask_diff_pixels": 0,
            "unassigned_coastal_edge_pixels": unassigned_coastal_px,
        },
        "training_vs_raster_range_check": range_check_records,
        "landcover_code_counts": {"raster": lc_dist, "training": train_lc_dist},
        "inference_performance": {
            "chunk_size": CHUNK_SIZE,
            "n_chunks": n_chunks,
            "total_inference_seconds": round(infer_seconds, 3),
            "sec_per_10k_pixels": round(infer_seconds / (n_valid / 10_000), 4),
        },
        "pixel_level_consistency_and_ood": consistency_audit,
        "output_rasters": raster_audit,
        "zoning_premium_summary": zoning_stats,
        "province_median_konut_tl": round(province_median_konut, 2),
        "district_zonal_stats_summary": zonal_rows,
        "v1_vs_v2_province_map_comparison": v1_vs_v2_comp,
    }

    audit_str = json.dumps(audit_payload, indent=2, ensure_ascii=False)
    assert_privacy_clean_text(audit_str, OUT_AUDIT_JSON)
    with open(OUT_AUDIT_JSON, "w", encoding="utf-8") as f:
        f.write(audit_str + "\n")
    print("[OK] Saved audit JSON: outputs/v2/phase4_raster_audit_v2.json")

    # -------------------------------------------------------------------------
    # 6. Generate 4 Publication-Grade 300-DPI Cartographic Maps
    # -------------------------------------------------------------------------
    print("\n--- Generating 4 Publication-Grade 300-DPI Cartographic Maps ---")
    extent = [ref_bounds.left, ref_bounds.right, ref_bounds.bottom, ref_bounds.top]
    common_sub = (
        f"v2.0.0 {meta['winning_model']} (30 m grid, EPSG:32635, n={n_valid:,} valid px) | "
        f"Reference: 575 m² Konut, Müstakil Tapulu | Duan smear = {global_smear:.4f}"
    )

    # ---- Map 1: Predicted Land Value (TL/m², Konut 575 m²) ----
    p2, p98 = np.percentile(pred_konut_tl, [2, 98])
    q25, q50, q75, q95 = np.percentile(pred_konut_tl, [25, 50, 75, 95])
    fig, ax = plt.subplots(figsize=(13.2, 6.8), dpi=300)
    fig.patch.set_facecolor("white")
    cmap_price = plt.get_cmap("YlOrRd").copy()
    cmap_price.set_bad(color="#eef2f6", alpha=1.0)
    im = ax.imshow(
        grids_2d["pred_konut_tl"],
        extent=extent,
        origin="upper",
        cmap=cmap_price,
        vmin=float(p2),
        vmax=float(p98),
        interpolation="nearest",
        zorder=2,
    )
    add_vector_overlays(ax, prov_gdf, dist_gdf, label_fontsize=8.3)
    style_geo_axis(ax, ref_bounds)
    add_scalebar_and_north(ax, ref_bounds)
    add_stats_box(
        ax,
        [
            f"Valid area: {n_valid * PIXEL_AREA_KM2:.1f} km² ({n_valid:,} px)",
            f"Median: {q50:,.0f} TL/m²",
            f"IQR: {q25:,.0f} – {q75:,.0f} TL/m²",
            f"P95: {q95:,.0f} TL/m²",
            f"Display stretch: P2–P98 ({p2:,.0f} – {p98:,.0f})",
        ],
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.026, pad=0.018, shrink=0.84, extend="both")
    cbar.set_label("Predicted Unit Land Price (TL/m²)", fontsize=10.0, fontweight="bold", labelpad=8)
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    cbar.ax.tick_params(labelsize=8.5)
    ax.set_title("Yalova Province — Predicted Land Value Surface (30 m, v2.0.0)", fontsize=14.0, fontweight="bold", pad=22, color="#111827")
    ax.text(0.5, 1.015, common_sub, transform=ax.transAxes, ha="center", va="bottom", fontsize=8.8, color="#4b5563")
    map1_path = os.path.join(OUT_FIG_DIR, "yalova_v2_predicted_price_map.png")
    fig.savefig(map1_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] Saved: outputs/v2/figures/yalova_v2_predicted_price_map.png")

    # ---- Map 2: Diverging Land Price Index (Median = 100) ----
    norm_idx = TwoSlopeNorm(vmin=40.0, vcenter=100.0, vmax=260.0)
    idx_q25, idx_q50, idx_q75, idx_q95 = np.percentile(price_index_konut, [25, 50, 75, 95])
    pct_gt_150 = float((price_index_konut > 150.0).mean() * 100.0)
    fig, ax = plt.subplots(figsize=(13.2, 6.8), dpi=300)
    fig.patch.set_facecolor("white")
    cmap_idx = plt.get_cmap("RdYlBu_r").copy()
    cmap_idx.set_bad(color="#eef2f6", alpha=1.0)
    im = ax.imshow(
        grids_2d["price_index_konut"],
        extent=extent,
        origin="upper",
        cmap=cmap_idx,
        norm=norm_idx,
        interpolation="nearest",
        zorder=2,
    )
    add_vector_overlays(ax, prov_gdf, dist_gdf, label_fontsize=8.3)
    style_geo_axis(ax, ref_bounds)
    add_scalebar_and_north(ax, ref_bounds)
    add_stats_box(
        ax,
        [
            f"Index 100 = {province_median_konut:,.0f} TL/m²",
            f"IQR: {idx_q25:.1f} – {idx_q75:.1f}",
            f"P95: {idx_q95:.1f}",
            f"Area with Index > 150: {pct_gt_150:.1f}%",
            "Scale: TwoSlopeNorm (40 | 100 | 260)",
        ],
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.026, pad=0.018, shrink=0.84, extend="both")
    cbar.set_label("Relative Land Price Index (Province Median = 100)", fontsize=10.0, fontweight="bold", labelpad=8)
    cbar.ax.axhline(100.0, color="#111827", linewidth=1.6, linestyle="--")
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    cbar.ax.tick_params(labelsize=8.5)
    ax.set_title("Yalova Province — Relative Land Price Index (Median = 100, v2.0.0)", fontsize=14.0, fontweight="bold", pad=22, color="#111827")
    ax.text(
        0.5,
        1.015,
        common_sub + f" | Province Median = {province_median_konut:,.0f} TL/m²",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=8.6,
        color="#4b5563",
    )
    map2_path = os.path.join(OUT_FIG_DIR, "yalova_v2_price_index_map.png")
    fig.savefig(map2_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] Saved: outputs/v2/figures/yalova_v2_price_index_map.png")

    # ---- Map 3: 2-Panel CQR Uncertainty & OOD Applicability Domain ----
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(19.2, 6.9), dpi=300)
    fig.patch.set_facecolor("white")

    # Left Panel: CQR Ratio (P90 / P10)
    cr_p2, cr_p98 = np.percentile(cqr_ratio, [2, 98])
    cr_q25, cr_q50, cr_q75, cr_q95 = np.percentile(cqr_ratio, [25, 50, 75, 95])
    cmap_cqr = plt.get_cmap("cividis").copy()
    cmap_cqr.set_bad(color="#eef2f6", alpha=1.0)
    im_l = ax_l.imshow(
        grids_2d["cqr_ratio"],
        extent=extent,
        origin="upper",
        cmap=cmap_cqr,
        vmin=float(cr_p2),
        vmax=float(cr_p98),
        interpolation="nearest",
        zorder=2,
    )
    add_vector_overlays(ax_l, prov_gdf, dist_gdf, label_fontsize=7.6)
    style_geo_axis(ax_l, ref_bounds, show_ylabel=True)
    add_scalebar_and_north(ax_l, ref_bounds)
    add_stats_box(
        ax_l,
        [
            f"Median P90/P10: {cr_q50:.2f}×",
            f"IQR: {cr_q25:.2f}× – {cr_q75:.2f}×",
            f"P95: {cr_q95:.2f}×",
            f"q_hat = {cqr_bundle.q_hat:.4f} (OOF cov. 83.4%)",
        ],
        fontsize=7.6,
    )
    cbar_l = fig.colorbar(im_l, ax=ax_l, fraction=0.028, pad=0.016, shrink=0.78, extend="both")
    cbar_l.set_label("CQR Uncertainty Multiplier (P90 / P10)", fontsize=9.2, fontweight="bold", labelpad=6)
    cbar_l.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.2f}×"))
    cbar_l.ax.tick_params(labelsize=8.0)
    ax_l.set_title("A. CQR Relative Uncertainty (P90 / P10 Ratio)", fontsize=12.0, fontweight="bold", pad=10, color="#111827")

    # Right Panel: Discrete 3-Tier OOD Applicability Domain + 302 anonymous training parcels
    ood_tier_grid = np.full(ref_shape, np.nan, dtype=np.float32)
    od_g = grids_2d["ood_dist"]
    valid_2d = np.isfinite(od_g)
    tier_vals = np.zeros(od_g.shape, dtype=np.float32)
    tier_vals[valid_2d & (od_g > ood_p95) & (od_g <= ood_p99)] = 1.0
    tier_vals[valid_2d & (od_g > ood_p99)] = 2.0
    ood_tier_grid[valid_2d] = tier_vals[valid_2d]

    cmap_ood = ListedColormap(["#2ca25f", "#feb24c", "#de2d26"])
    cmap_ood.set_bad(color="#eef2f6", alpha=1.0)
    norm_ood = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap_ood.N)
    ax_r.imshow(
        ood_tier_grid,
        extent=extent,
        origin="upper",
        cmap=cmap_ood,
        norm=norm_ood,
        interpolation="nearest",
        zorder=2,
    )
    add_vector_overlays(ax_r, prov_gdf, dist_gdf, label_fontsize=7.6)
    ax_r.scatter(
        train_x,
        train_y,
        s=11,
        facecolor="white",
        edgecolor="#111827",
        linewidth=0.55,
        alpha=0.92,
        zorder=7,
    )
    style_geo_axis(ax_r, ref_bounds, show_ylabel=False)
    ax_r.tick_params(labelleft=False)
    add_scalebar_and_north(ax_r, ref_bounds)

    legend_handles = [
        Patch(facecolor="#2ca25f", edgecolor="#1f2937", linewidth=0.5, label=f"In-Domain (≤ {ood_p95:.2f}): {consistency_audit['ood_in_domain_pct']:.1f}%"),
        Patch(facecolor="#feb24c", edgecolor="#1f2937", linewidth=0.5, label=f"Moderate OOD ({ood_p95:.2f}–{ood_p99:.2f}): {consistency_audit['ood_moderate_pct']:.1f}%"),
        Patch(facecolor="#de2d26", edgecolor="#1f2937", linewidth=0.5, label=f"High OOD (> {ood_p99:.2f}): {consistency_audit['ood_high_pct']:.1f}%"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#111827", markeredgewidth=0.7, markersize=5.5, label="Training parcels (n=302, anon.)"),
    ]
    ax_r.legend(
        handles=legend_handles,
        loc="lower right",
        fontsize=7.4,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        framealpha=0.93,
    )
    ax_r.set_title("B. Applicability Domain (5-NN Distance in Std. Feature Space)", fontsize=12.0, fontweight="bold", pad=10, color="#111827")

    fig.suptitle(
        "Yalova Province — Conformal Prediction Uncertainty & Out-of-Distribution Applicability (v2.0.0)",
        fontsize=14.5,
        fontweight="bold",
        y=0.97,
        color="#111827",
    )
    fig.text(
        0.5,
        0.922,
        "Left: Calibrated LightGBM CQR 80% interval width multiplier (Konut 575 m²)  |  "
        "Right: Training coverage vs forest/mountain extrapolation (p95 & p99 thresholds)",
        ha="center",
        va="top",
        fontsize=9.2,
        color="#4b5563",
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=0.10, wspace=0.14)
    map3_path = os.path.join(OUT_FIG_DIR, "yalova_v2_uncertainty_ood_map.png")
    fig.savefig(map3_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] Saved: outputs/v2/figures/yalova_v2_uncertainty_ood_map.png")

    # ---- Map 4: 2-Panel Zoning Premium Policy Map + District Bar Chart ----
    zp_p2, zp_p98 = np.percentile(zoning_premium_ratio, [2, 98])
    zp_q25, zp_q50, zp_q75, zp_q95 = np.percentile(zoning_premium_ratio, [25, 50, 75, 95])

    fig, (ax_map, ax_bar) = plt.subplots(
        1,
        2,
        figsize=(19.2, 6.9),
        dpi=300,
        gridspec_kw={"width_ratios": [1.48, 1.0]},
    )
    fig.patch.set_facecolor("white")

    cmap_zp = plt.get_cmap("YlGnBu").copy()
    cmap_zp.set_bad(color="#eef2f6", alpha=1.0)
    im_zp = ax_map.imshow(
        zoning_grid,
        extent=extent,
        origin="upper",
        cmap=cmap_zp,
        vmin=float(zp_p2),
        vmax=float(zp_p98),
        interpolation="nearest",
        zorder=2,
    )
    add_vector_overlays(ax_map, prov_gdf, dist_gdf, label_fontsize=7.9)
    style_geo_axis(ax_map, ref_bounds, show_ylabel=True)
    add_scalebar_and_north(ax_map, ref_bounds)
    add_stats_box(
        ax_map,
        [
            f"Province Median: {zp_q50:.2f}×",
            f"IQR: {zp_q25:.2f}× – {zp_q75:.2f}×",
            f"P95: {zp_q95:.2f}×",
            f"Konut > Tarla: {consistency_audit['zoning_premium_gt_1_pct']:.1f}% of area",
        ],
        fontsize=7.8,
    )
    cbar_zp = fig.colorbar(im_zp, ax=ax_map, fraction=0.03, pad=0.018, shrink=0.80, extend="both")
    cbar_zp.set_label("Zoning Premium Multiplier (Pred Konut / Pred Tarla)", fontsize=9.4, fontweight="bold", labelpad=6)
    cbar_zp.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.2f}×"))
    cbar_zp.ax.tick_params(labelsize=8.2)
    ax_map.set_title("A. Spatial Zoning Premium Surface (575 m² Counterfactual)", fontsize=12.0, fontweight="bold", pad=10, color="#111827")

    # Right Panel: Horizontal grouped bar chart (Konut vs Tarla median TL/m² + multiplier badge)
    dist_only = zonal_df[zonal_df["district"] != "All Yalova"].sort_values("pred_median_tl", ascending=True)
    all_row = zonal_df[zonal_df["district"] == "All Yalova"]
    # Put "All Yalova" visually separated at bottom (y=0), districts above with a small gap
    y_pos = np.array([0.0] + [1.25 + i * 1.0 for i in range(len(dist_only))])
    plot_df = pd.concat([all_row, dist_only], ignore_index=True)

    bar_h = 0.36
    konut_vals = plot_df["pred_median_tl"].to_numpy(dtype=np.float64)
    tarla_vals = plot_df["tarla_median_tl"].to_numpy(dtype=np.float64)
    mult_vals = plot_df["zoning_premium_median"].to_numpy(dtype=np.float64)
    labels = plot_df["district"].tolist()

    bars_k = ax_bar.barh(y_pos + bar_h / 2.0, konut_vals, height=bar_h, color="#0c4a6e", edgecolor="white", linewidth=0.5, label="Konut (Residential, 575 m²)")
    bars_t = ax_bar.barh(y_pos - bar_h / 2.0, tarla_vals, height=bar_h, color="#65a30d", edgecolor="white", linewidth=0.5, label="Tarla (Agricultural, 575 m²)")

    xmax_bar = float(np.max(konut_vals)) * 1.44
    ax_bar.set_xlim(0.0, xmax_bar)
    ax_bar.axhline(0.62, color="#94a3b8", linestyle="--", linewidth=0.9, alpha=0.8)

    for yi, kv, tv, mv in zip(y_pos, konut_vals, tarla_vals, mult_vals):
        ax_bar.text(kv + xmax_bar * 0.012, yi + bar_h / 2.0, f"{kv:,.0f} TL", va="center", ha="left", fontsize=7.8, color="#0c4a6e", fontweight="bold")
        ax_bar.text(tv + xmax_bar * 0.012, yi - bar_h / 2.0, f"{tv:,.0f} TL", va="center", ha="left", fontsize=7.5, color="#3f6212")
        ax_bar.text(
            xmax_bar * 0.98,
            yi,
            f"×{mv:.2f}",
            va="center",
            ha="right",
            fontsize=8.2,
            fontweight="bold",
            color="#111827",
            bbox=dict(boxstyle="round,pad=0.25", fc="#e0f2fe", ec="#0284c7", linewidth=0.7),
        )

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(labels, fontsize=9.2, fontweight="bold", color="#111827")
    ax_bar.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax_bar.set_xlabel("Median Predicted Unit Price (TL/m²)", fontsize=9.4, fontweight="bold", color="#374151")
    ax_bar.set_title("B. District Median Konut vs. Tarla Value & Multiplier", fontsize=12.0, fontweight="bold", pad=10, color="#111827")
    ax_bar.grid(axis="x", linestyle=":", linewidth=0.6, color="#cbd5e1", alpha=0.8)
    ax_bar.set_axisbelow(True)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.spines["left"].set_color("#cbd5e1")
    ax_bar.spines["bottom"].set_color("#cbd5e1")
    ax_bar.legend(loc="upper center", bbox_to_anchor=(0.46, -0.11), ncol=2, fontsize=8.1, frameon=True, facecolor="white", edgecolor="#cbd5e1")

    fig.suptitle(
        "Yalova Province — Buildable Zoning Premium Analysis: Konut vs. Tarla Counterfactual (v2.0.0)",
        fontsize=14.5,
        fontweight="bold",
        y=0.97,
        color="#111827",
    )
    fig.text(
        0.5,
        0.922,
        "Identical 30 m location, area (575 m²), and title deed (Müstakil Tapulu) — isolating the pure effect of buildable zoning status",
        ha="center",
        va="top",
        fontsize=9.2,
        color="#4b5563",
    )
    fig.subplots_adjust(left=0.05, right=0.98, top=0.86, bottom=0.14, wspace=0.18)
    map4_path = os.path.join(OUT_FIG_DIR, "yalova_v2_zoning_premium_map.png")
    fig.savefig(map4_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] Saved: outputs/v2/figures/yalova_v2_zoning_premium_map.png")

    print("\n" + "=" * 98)
    print("PHASE 4 COMPLETE — ALL 7 GEOTIFFS, ZONAL STATS, AUDIT JSON, AND 4 300-DPI MAPS VERIFIED.")
    print("=" * 98)


if __name__ == "__main__":
    main()
