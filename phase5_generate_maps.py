"""
Phase 5 — Generate 30m Predicted Land Price (TL/m²) & Price Index Maps for Yalova
Uses the trained LightGBM pipeline (models/best_model.joblib) and metadata
(models/model_metadata.json) without retraining.
"""

import json
import os
import warnings
import joblib
import numpy as np
import pandas as pd
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import FuncFormatter

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# =========================
# 1. Paths & Configuration
# =========================
RASTERS_DIR = "data/rasters"
MODELS_DIR = "models"
IMG_DIR = "images"
os.makedirs(IMG_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODELS_DIR, "best_model.joblib")
META_PATH = os.path.join(MODELS_DIR, "model_metadata.json")

OUT_PRICE_TIF = os.path.join(RASTERS_DIR, "yalova_predicted_price_30m.tif")
OUT_INDEX_TIF = os.path.join(RASTERS_DIR, "yalova_price_index_30m.tif")
OUT_PRICE_PNG = os.path.join(IMG_DIR, "yalova_predicted_price_map.png")
OUT_INDEX_PNG = os.path.join(IMG_DIR, "yalova_price_index_map.png")

CHUNK_SIZE = 100_000

# Raster file mapping for pixel-level features
RASTER_FILES = {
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

DIST_COLS = [
    "dist_city_center",
    "dist_coast",
    "dist_hospitals",
    "dist_main_roads",
    "dist_parks",
    "dist_public_transport",
    "dist_schools",
]


def read_raster_clean(path):
    """Read band 1 as float32 with nodata converted to np.nan."""
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
        nodata = src.nodata
        if nodata is not None and not np.isnan(nodata):
            arr[arr == nodata] = np.nan
        profile = src.profile.copy()
        transform = src.transform
        bounds = src.bounds
    return arr, profile, transform, bounds


def backtransform(pred_log, smear):
    return np.maximum(np.exp(np.clip(pred_log, -5.0, 15.0)) * smear - 1.0, 0.0)


def summarize_array(arr, name):
    vals = arr[np.isfinite(arr)]
    q = np.percentile(vals, [0, 25, 50, 75, 95, 100])
    stats = {
        "valid_pixels": int(vals.size),
        "min": float(q[0]),
        "q1": float(q[1]),
        "median": float(q[2]),
        "q3": float(q[3]),
        "p95": float(q[4]),
        "max": float(q[5]),
        "mean": float(np.mean(vals)),
    }
    print(f"\n=== {name} Summary ===")
    print(f"  Valid pixels : {stats['valid_pixels']:,}")
    print(f"  Min          : {stats['min']:,.2f}")
    print(f"  Q1 (25%)     : {stats['q1']:,.2f}")
    print(f"  Median (50%) : {stats['median']:,.2f}")
    print(f"  Q3 (75%)     : {stats['q3']:,.2f}")
    print(f"  P95 (95%)    : {stats['p95']:,.2f}")
    print(f"  Max          : {stats['max']:,.2f}")
    print(f"  Mean         : {stats['mean']:,.2f}")
    return stats


def add_scalebar_and_north(ax, bounds):
    """Add a clean 10 km scalebar and north arrow in EPSG:32635 meters."""
    xmin, ymin, xmax, ymax = bounds.left, bounds.bottom, bounds.right, bounds.top
    dx = xmax - xmin
    dy = ymax - ymin

    # 10 km scale bar at bottom-left
    bar_len = 10_000.0
    x0 = xmin + 0.04 * dx
    y0 = ymin + 0.06 * dy
    ax.plot([x0, x0 + bar_len], [y0, y0], color="#1f2937", linewidth=3.2, solid_capstyle="butt", zorder=10)
    ax.plot([x0, x0], [y0 - 0.008 * dy, y0 + 0.008 * dy], color="#1f2937", linewidth=1.6, zorder=10)
    ax.plot([x0 + bar_len, x0 + bar_len], [y0 - 0.008 * dy, y0 + 0.008 * dy], color="#1f2937", linewidth=1.6, zorder=10)
    ax.text(x0 + bar_len / 2.0, y0 + 0.018 * dy, "10 km", ha="center", va="bottom",
            fontsize=9.5, fontweight="bold", color="#1f2937",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.78), zorder=10)

    # North arrow at top-right
    nx = xmax - 0.045 * dx
    ny = ymax - 0.12 * dy
    ax.annotate(
        "N",
        xy=(nx, ny + 0.075 * dy),
        xytext=(nx, ny),
        arrowprops=dict(facecolor="#1f2937", edgecolor="#1f2937", width=2.2, headwidth=8, headlength=9),
        ha="center", va="center", fontsize=11, fontweight="bold", color="#1f2937",
        zorder=10,
    )


def plot_map(arr, bounds, out_path, title, subtitle, cbar_label, cmap, norm=None, vmin=None, vmax=None, fmt="{:,.0f}", median_note=None):
    fig, ax = plt.subplots(figsize=(12.5, 6.8), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f3f4f6")

    extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]
    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad(color="#f3f4f6", alpha=1.0)

    im = ax.imshow(
        arr,
        extent=extent,
        origin="upper",
        cmap=cmap_obj,
        norm=norm,
        vmin=None if norm is not None else vmin,
        vmax=None if norm is not None else vmax,
        interpolation="nearest",
    )

    cbar = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.02, shrink=0.86)
    cbar.set_label(cbar_label, fontsize=10.5, fontweight="bold", labelpad=8)
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: fmt.format(x)))
    cbar.ax.tick_params(labelsize=9)

    if median_note is not None:
        cbar.ax.axhline(100.0, color="#111827", linewidth=1.6, linestyle="--")

    ax.set_title(title, fontsize=14, fontweight="bold", pad=22, color="#111827")
    ax.text(0.5, 1.015, subtitle, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=9.2, color="#4b5563")

    # Format axes in km (UTM 35N)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1000:.0f} km"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1000:.0f} km"))
    ax.set_xlabel("Easting (EPSG:32635 — UTM Zone 35N)", fontsize=9.5, color="#374151")
    ax.set_ylabel("Northing (EPSG:32635 — UTM Zone 35N)", fontsize=9.5, color="#374151")
    ax.tick_params(labelsize=8.5, colors="#374151")
    ax.grid(True, linestyle=":", linewidth=0.5, color="#9ca3af", alpha=0.55)

    add_scalebar_and_north(ax, bounds)

    # Stats box at bottom-right
    vals = arr[np.isfinite(arr)]
    q25, q50, q75, q95 = np.percentile(vals, [25, 50, 75, 95])
    box_lines = [
        f"Valid pixels: {vals.size:,}",
        f"Median: {fmt.format(q50)}" + (" (= 100)" if median_note else ""),
        f"IQR: {fmt.format(q25)} – {fmt.format(q75)}",
        f"P95: {fmt.format(q95)}",
    ]
    ax.text(
        0.985, 0.035, "\n".join(box_lines),
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=8.5, color="#111827",
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#d1d5db", alpha=0.92),
        zorder=10,
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✔ Saved map PNG: {out_path}")


def main():
    print("Loading model and metadata...")
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    pipe = joblib.load(MODEL_PATH)

    feature_cols = meta["feature_cols"]
    defaults = meta["default_values"]
    smear = float(meta["smearing_factor"])
    print(f"  Model: {meta['best_model']} ({meta['model_version']}) | Features: {len(feature_cols)} | Smearing: {smear:.6f}")

    # Load all 18 raster layers and verify grid alignment
    print("Loading 30m raster stack...")
    rasters = {}
    ref_profile = None
    ref_transform = None
    ref_bounds = None
    ref_shape = None

    for key, fname in RASTER_FILES.items():
        path = os.path.join(RASTERS_DIR, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing required raster: {path}")
        arr, profile, transform, bounds = read_raster_clean(path)
        if ref_shape is None:
            ref_shape = arr.shape
            ref_profile = profile
            ref_transform = transform
            ref_bounds = bounds
        else:
            if arr.shape != ref_shape:
                raise ValueError(f"Shape mismatch for {fname}: {arr.shape} vs {ref_shape}")
        rasters[key] = arr

    nrows, ncols = ref_shape
    # Study-area valid mask: pixels with finite elevation (matches all layers; pipeline median-imputes edge slope NaNs)
    valid_mask = np.isfinite(rasters["elevation"])
    rows_idx, cols_idx = np.where(valid_mask)
    n_valid = rows_idx.size
    print(f"  Grid shape: {ref_shape} | CRS: {ref_profile['crs']} | Valid pixels: {n_valid:,}")

    # Pixel center coordinates in EPSG:32635
    x_coords = (ref_transform.c + (cols_idx + 0.5) * ref_transform.a).astype(np.float64)
    y_coords = (ref_transform.f + (rows_idx + 0.5) * ref_transform.e).astype(np.float64)

    # Pre-extract 1D valid vectors for fast chunking
    valid_vecs = {k: v[rows_idx, cols_idx] for k, v in rasters.items()}

    # Vectorized chunked prediction
    print(f"Running vectorized prediction in chunks of {CHUNK_SIZE:,}...")
    pred_tl_valid = np.empty(n_valid, dtype=np.float32)

    for start in range(0, n_valid, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, n_valid)
        n = end - start

        data = {
            # Default standardized listing attributes (from model_metadata.json)
            "area_m2": np.full(n, float(defaults["area_m2"]), dtype=np.float32),
            "log_area_m2": np.full(n, float(defaults["log_area_m2"]), dtype=np.float32),
            "kaks_emsal_num": np.full(n, float(defaults["kaks_emsal_num"]), dtype=np.float32),
            "has_emsal": np.full(n, float(defaults["has_emsal"]), dtype=np.float32),
            "gabari_num": np.full(n, float(defaults["gabari_num"]), dtype=np.float32),
            "has_gabari": np.full(n, float(defaults["has_gabari"]), dtype=np.float32),
            "is_imarli": np.full(n, float(defaults["is_imarli"]), dtype=np.float32),
            "is_mustakil": np.full(n, float(defaults["is_mustakil"]), dtype=np.float32),
            # Pixel-level environmental & buffer layers
            "elevation": valid_vecs["elevation"][start:end],
            "slope": valid_vecs["slope"][start:end],
            "ndvi": valid_vecs["ndvi"][start:end],
            "ndbi": valid_vecs["ndbi"][start:end],
            "mndwi": valid_vecs["mndwi"][start:end],
            "viirs": valid_vecs["viirs"][start:end],
            "ndvi_buf330m": valid_vecs["ndvi_buf330m"][start:end],
            "ndbi_buf330m": valid_vecs["ndbi_buf330m"][start:end],
            "viirs_buf330m": valid_vecs["viirs_buf330m"][start:end],
            "builtup_share330m": valid_vecs["builtup_share330m"][start:end],
            # Coordinates
            "x": x_coords[start:end],
            "y": y_coords[start:end],
            # Categorical defaults
            "imar_durumu": np.full(n, str(defaults["imar_durumu"]), dtype=object),
            "tapu_durumu": np.full(n, str(defaults["tapu_durumu"]), dtype=object),
            "kimden": np.full(n, str(defaults["kimden"]), dtype=object),
        }

        # Engineered environmental feature
        data["built_minus_veg"] = data["ndbi"] - data["ndvi"]

        # Distances & log1p distances
        for dcol in DIST_COLS:
            dvals = valid_vecs[dcol][start:end]
            data[dcol] = dvals
            data[f"log_{dcol}"] = np.log1p(np.clip(dvals, 0.0, None))

        # Categorical landcover code matching Phase 4 ("10", "50", etc.)
        lc_raw = valid_vecs["landcover"][start:end]
        lc_str = np.full(n, np.nan, dtype=object)
        lc_fin = np.isfinite(lc_raw)
        if np.any(lc_fin):
            lc_str[lc_fin] = np.rint(lc_raw[lc_fin]).astype(np.int64).astype(str)
        data["landcover"] = lc_str

        X_chunk = pd.DataFrame(data, columns=feature_cols)
        pred_log = pipe.predict(X_chunk)
        pred_tl_valid[start:end] = backtransform(pred_log, smear=smear).astype(np.float32)

    # Reconstruct 2D rasters
    pred_grid = np.full(ref_shape, np.nan, dtype=np.float32)
    pred_grid[rows_idx, cols_idx] = pred_tl_valid

    study_median = float(np.nanmedian(pred_tl_valid))
    index_grid = np.full(ref_shape, np.nan, dtype=np.float32)
    index_grid[rows_idx, cols_idx] = (pred_tl_valid / study_median) * 100.0

    # Print summary statistics
    price_stats = summarize_array(pred_grid, "Predicted Land Price (TL/m²)")
    index_stats = summarize_array(index_grid, "Relative Land Price Index (Study-Area Median = 100)")

    # Write LZW-compressed float32 GeoTIFFs
    out_profile = ref_profile.copy()
    out_profile.update(
        driver="GTiff",
        dtype="float32",
        count=1,
        compress="lzw",
        tiled=True,
        nodata=np.nan,
    )

    with rasterio.open(OUT_PRICE_TIF, "w", **out_profile) as dst:
        dst.write(pred_grid, 1)
    print(f"\n✔ Saved GeoTIFF: {OUT_PRICE_TIF}")

    with rasterio.open(OUT_INDEX_TIF, "w", **out_profile) as dst:
        dst.write(index_grid, 1)
    print(f"✔ Saved GeoTIFF: {OUT_INDEX_TIF}")

    # Publication-ready PNG maps
    subtitle = (
        f"LightGBM (30m grid, EPSG:32635) | Standardized parcel: {defaults['area_m2']:.0f} m², "
        f"{defaults['imar_durumu']}, {defaults['tapu_durumu']} | Duan smearing = {smear:.4f}"
    )

    # Clip color scale at P2–P98 for visual contrast while reporting full stats in box
    p2, p98 = np.percentile(pred_tl_valid, [2, 98])
    plot_map(
        pred_grid,
        ref_bounds,
        OUT_PRICE_PNG,
        title="Yalova Predicted Land Price Surface (30m Resolution)",
        subtitle=subtitle,
        cbar_label="Predicted Unit Price (TL/m²)",
        cmap="YlOrRd",
        vmin=float(p2),
        vmax=float(p98),
        fmt="{:,.0f}",
    )

    idx_valid = index_grid[rows_idx, cols_idx]
    idx_p2, idx_p98 = np.percentile(idx_valid, [2, 98])
    norm_idx = TwoSlopeNorm(vmin=min(float(idx_p2), 95.0), vcenter=100.0, vmax=max(float(idx_p98), 105.0))
    plot_map(
        index_grid,
        ref_bounds,
        OUT_INDEX_PNG,
        title="Yalova Relative Land Price Index Map (Median = 100)",
        subtitle=subtitle + f" | Study-Area Median = {study_median:,.0f} TL/m²",
        cbar_label="Price Index (Study-Area Median = 100)",
        cmap="RdYlBu_r",
        norm=norm_idx,
        fmt="{:,.0f}",
        median_note=True,
    )


if __name__ == "__main__":
    main()
