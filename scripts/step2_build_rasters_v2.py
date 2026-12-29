"""
Task 1 — Build Unified 30m Reference Grid & 13 GEE/Sea Layers (v2.1.0)
======================================================================
Inputs (read-only):
  - 12 GEE v2.1.0 GeoTIFFs in data/rasters_v2_raw/
  - data/vectors/yalova_province_osm_32635.gpkg (EPSG:32635)

Outputs:
  - 13 aligned, land-clipped, tightly cropped GeoTIFFs in data/rasters_v2/
    (12 raw layers + yalova_v2_dist_sea_30m.tif)
"""

import os
import sys

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window, transform as window_transform
from scipy.ndimage import distance_transform_edt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

RAW_DIR = os.path.join("data", "rasters_v2_raw")
OUT_DIR = os.path.join("data", "rasters_v2")
PROV_GPKG = os.path.join("data", "vectors", "yalova_province_osm_32635.gpkg")

MASTER_NAME = "yalova_v2_ndvi_30m.tif"
LANDCOVER_NAME = "yalova_v2_landcover_30m.tif"
DIST_SEA_NAME = "yalova_v2_dist_sea_30m.tif"

RAW_FILES = [
    "yalova_v2_ndvi_30m.tif",
    "yalova_v2_ndbi_30m.tif",
    "yalova_v2_mndwi_30m.tif",
    "yalova_v2_elevation_30m.tif",
    "yalova_v2_slope_30m.tif",
    "yalova_v2_viirs_30m.tif",
    "yalova_v2_landcover_30m.tif",
    "yalova_v2_builtup_frac30m.tif",
    "yalova_v2_tree_frac30m.tif",
    "yalova_v2_crop_frac30m.tif",
    "yalova_v2_water_frac30m.tif",
    "yalova_v2_builtup_prob2026_30m.tif",
]


def clean_nodata(arr: np.ndarray, src_nodata=None) -> np.ndarray:
    """Convert src_nodata, -9999 (tol 1e-3), and non-finite values to np.nan."""
    out = arr.astype(np.float32, copy=True)
    if src_nodata is not None and not (isinstance(src_nodata, float) and np.isnan(src_nodata)):
        out[np.isclose(out, float(src_nodata), atol=1e-3)] = np.nan
    out[np.abs(out + 9999.0) < 1e-3] = np.nan
    out[~np.isfinite(out)] = np.nan
    return out


def verify_raw_inputs() -> None:
    missing = [name for name in RAW_FILES if not os.path.isfile(os.path.join(RAW_DIR, name))]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} of {len(RAW_FILES)} required GEE v2.1.0 GeoTIFF(s) "
            f"in {RAW_DIR}: {missing}"
        )
    print(f"[OK] Verified all {len(RAW_FILES)} raw GeoTIFFs present in {RAW_DIR}.")


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    verify_raw_inputs()

    master_path = os.path.join(RAW_DIR, MASTER_NAME)
    with rasterio.open(master_path) as msrc:
        master_crs = msrc.crs
        master_transform = msrc.transform
        master_height = msrc.height
        master_width = msrc.width

    expected_crs = CRS.from_epsg(32635)
    assert master_crs == expected_crs, f"Expected CRS {expected_crs}, got {master_crs}"
    pixel_size = abs(master_transform.a)
    assert abs(pixel_size - 30.0) < 1e-6, f"Expected 30.0m pixel size, got {pixel_size}"
    print(
        f"Master template: {MASTER_NAME} | CRS={master_crs} | "
        f"shape=({master_height}, {master_width}) | pixel_size={pixel_size}m"
    )

    # 1. Read and align all 12 raw rasters onto the master grid
    aligned: dict[str, np.ndarray] = {}
    for fname in RAW_FILES:
        fpath = os.path.join(RAW_DIR, fname)
        with rasterio.open(fpath) as src:
            raw_arr = clean_nodata(src.read(1), src.nodata)
            needs_reproj = (
                src.crs != master_crs
                or src.transform != master_transform
                or (src.height, src.width) != (master_height, master_width)
            )
            if needs_reproj:
                resamp = Resampling.nearest if fname == LANDCOVER_NAME else Resampling.bilinear
                dst = np.full((master_height, master_width), np.nan, dtype=np.float32)
                reproject(
                    source=raw_arr,
                    destination=dst,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    src_nodata=np.nan,
                    dst_transform=master_transform,
                    dst_crs=master_crs,
                    dst_nodata=np.nan,
                    resampling=resamp,
                )
                arr = clean_nodata(dst)
                print(f"  Reprojected ({resamp.name}): {fname}")
            else:
                arr = raw_arr
                print(f"  Aligned (native grid): {fname}")
        aligned[fname] = arr

    # 2. Compute Layer 13 (distance to Marmara Sea) BEFORE final land clipping
    water_frac = aligned["yalova_v2_water_frac30m.tif"]
    elevation = aligned["yalova_v2_elevation_30m.tif"]
    sea_mask = (
        np.isfinite(water_frac)
        & np.isfinite(elevation)
        & (water_frac > 0.5)
        & (elevation <= 2.0)
    )
    sea_px_count = int(sea_mask.sum())
    assert sea_px_count > 0, "sea_mask is empty! Check water_frac and elevation inputs."
    print(f"[OK] Marmara Sea mask pixels (water_frac > 0.5 & elev <= 2.0): {sea_px_count:,}")

    dist_sea = (distance_transform_edt(~sea_mask) * pixel_size).astype(np.float32)
    aligned[DIST_SEA_NAME] = dist_sea
    all_names = RAW_FILES + [DIST_SEA_NAME]

    # 3. Unified Land Mask (30m coastal buffer, excludes true sea & water_frac >= 0.95)
    #    Refined mask (user-approved) preserves elevated coastal cliff parcel in Çınarcık
    #    (elev=11.0m, water_frac=0.8812) while masking Marmara Sea and inland reservoirs.
    prov_gdf = gpd.read_file(PROV_GPKG)
    if prov_gdf.crs != expected_crs:
        prov_gdf = prov_gdf.to_crs(expected_crs)
    buffered_geom = prov_gdf.geometry.union_all().buffer(30.0)
    osm_land_mask = rasterize(
        shapes=[(buffered_geom, 1)],
        out_shape=(master_height, master_width),
        transform=master_transform,
        fill=0,
        all_touched=True,
        dtype=np.uint8,
    ).astype(bool)

    all_finite = np.logical_and.reduce([np.isfinite(aligned[name]) for name in all_names])
    master_valid_mask = osm_land_mask & (~sea_mask) & (water_frac < 0.95) & all_finite
    valid_px_count = int(master_valid_mask.sum())
    assert valid_px_count > 0, "master_valid_mask is empty!"
    print(
        f"[OK] Unified land mask: osm_land_buf30m={int(osm_land_mask.sum()):,} | "
        f"all_finite={int(all_finite.sum()):,} | "
        f"master_valid_mask={valid_px_count:,}"
    )

    # 4. Tight Bounding-Box Crop (2-pixel padding) & Export
    ys_idx, xs_idx = np.where(master_valid_mask)
    r0 = max(0, int(ys_idx.min()) - 2)
    r1 = min(master_height, int(ys_idx.max()) + 3)
    c0 = max(0, int(xs_idx.min()) - 2)
    c1 = min(master_width, int(xs_idx.max()) + 3)

    crop_h = r1 - r0
    crop_w = c1 - c0
    win = Window(col_off=c0, row_off=r0, width=crop_w, height=crop_h)
    cropped_transform = window_transform(win, master_transform)
    cropped_valid_mask = master_valid_mask[r0:r1, c0:c1]

    print(
        f"[OK] Tight crop window: rows=[{r0}:{r1}], cols=[{c0}:{c1}] -> "
        f"shape=({crop_h}, {crop_w}), valid_pixels={int(cropped_valid_mask.sum()):,}"
    )

    profile = {
        "driver": "GTiff",
        "height": crop_h,
        "width": crop_w,
        "count": 1,
        "dtype": "float32",
        "crs": master_crs,
        "transform": cropped_transform,
        "nodata": np.nan,
        "compress": "lzw",
        "tiled": True,
        "BIGTIFF": "IF_SAFER",
    }

    for name in all_names:
        arr_crop = aligned[name][r0:r1, c0:c1].astype(np.float32, copy=True)
        arr_crop[~cropped_valid_mask] = np.nan
        out_path = os.path.join(OUT_DIR, name)
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(arr_crop, 1)
        finite_vals = arr_crop[cropped_valid_mask]
        print(
            f"  [SAVED] {name:38s} | min={float(np.min(finite_vals)):10.4f} | "
            f"p50={float(np.median(finite_vals)):10.4f} | max={float(np.max(finite_vals)):10.4f}"
        )

    print(f"\n[DONE] Wrote {len(all_names)} GeoTIFFs to {OUT_DIR}/.")


if __name__ == "__main__":
    main()
