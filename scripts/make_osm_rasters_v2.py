"""
Task 2 & Task 3 — Expanded (+5 km) OSM Accessibility + Commercial + 330m Buffers
& Full 28-Layer Verification (v2.1.0)
================================================================================
Generates 15 additional layers in data/rasters_v2/:
  - 7 core OSM distance layers
  - 4 commercial / transit layers (ferry terminal, highway/primary, commercial POI dist & 500m density)
  - 4 NaN-aware 330m (11x11 px) focal-mean buffer layers

Then verifies ALL 28 GeoTIFFs in data/rasters_v2/ for:
  - exact metadata alignment (CRS, shape, transform, dtype, nodata, identical valid mask)
  - read-only point sampling across all rows of data/raw/value_points_v2.csv (target: 0 NaNs)
"""

import glob
import os
import sys
import warnings

import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
import rasterio
from rasterio import Affine
from rasterio.crs import CRS
from rasterio.features import rasterize
from scipy.ndimage import distance_transform_edt, uniform_filter
from scipy.signal import fftconvolve
from shapely.geometry import Point

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

OUT_DIR = os.path.join("data", "rasters_v2")
MASTER_TIF = os.path.join(OUT_DIR, "yalova_v2_ndvi_30m.tif")
PROV_GPKG = os.path.join("data", "vectors", "yalova_province_osm_32635.gpkg")
POINTS_CSV = os.path.join("data", "raw", "value_points_v2.csv")

TARGET_CRS = CRS.from_epsg(32635)
PAD_PX = 167  # 167 * 30 m = 5,010 m on each side
CITY_CENTER_LON_LAT = (29.2842, 40.6549)
BUFFER_WINDOW_PX = 11  # 11 * 30 m = 330 m
COASTAL_CHECK_ILAN = os.environ.get("COASTAL_CHECK_ILAN", "")


def write_raster(path: str, arr: np.ndarray, profile: dict) -> None:
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr.astype(np.float32, copy=False), 1)


def generate_osm_layers(
    crs,
    transform,
    height: int,
    width: int,
    pixel_size: float,
    master_valid_mask: np.ndarray,
    profile: dict,
) -> list[dict]:
    padded_h = height + 2 * PAD_PX
    padded_w = width + 2 * PAD_PX
    padded_shape = (padded_h, padded_w)
    padded_transform = transform * Affine.translation(-PAD_PX, -PAD_PX)

    prov_gdf = gpd.read_file(PROV_GPKG)
    if prov_gdf.crs != TARGET_CRS:
        prov_gdf = prov_gdf.to_crs(TARGET_CRS)
    buffered_32635 = prov_gdf.geometry.union_all().buffer(5000.0)
    query_polygon_4326 = (
        gpd.GeoSeries([buffered_32635], crs=TARGET_CRS).to_crs("EPSG:4326").iloc[0].buffer(0)
    )
    print(
        f"Padded grid: shape={padded_shape} (pad={PAD_PX} px = {PAD_PX * pixel_size:.0f} m) | "
        f"OSM query poly area={buffered_32635.area / 1e6:.2f} km²"
    )

    ox.settings.use_cache = True
    ox.settings.timeout = 180

    osm_stats: list[dict] = []

    def save_padded_distance_raster(geoms_or_gdf, out_filename: str, label: str = "") -> tuple[int, int]:
        if isinstance(geoms_or_gdf, (gpd.GeoDataFrame, gpd.GeoSeries)):
            proj = geoms_or_gdf.to_crs(TARGET_CRS)
            geom_iter = proj.geometry
        else:
            geom_iter = geoms_or_gdf

        shapes = [(g, 1) for g in geom_iter if g is not None and not g.is_empty]
        assert len(shapes) > 0, f"{out_filename}: 0 valid geometries to rasterize!"

        burned = rasterize(
            shapes=shapes,
            out_shape=padded_shape,
            transform=padded_transform,
            all_touched=True,
            fill=0,
            dtype=np.uint8,
        )
        burned_px = int(burned.sum())
        assert burned_px > 0, f"{out_filename}: 0 burned pixels on padded grid!"

        dist_m = (distance_transform_edt(burned == 0) * pixel_size).astype(np.float32)
        dist_m = dist_m[PAD_PX : PAD_PX + height, PAD_PX : PAD_PX + width]
        dist_m[~master_valid_mask] = np.nan

        out_path = os.path.join(OUT_DIR, out_filename)
        write_raster(out_path, dist_m, profile)
        osm_stats.append(
            {
                "layer": out_filename,
                "label": label or out_filename,
                "features": len(shapes),
                "burned_px": burned_px,
            }
        )
        print(f"  [SAVED] {out_filename:44s} | features={len(shapes):6d} | burned_px={burned_px:7d}")
        return len(shapes), burned_px

    # --- 7 Core OSM Layers ---
    print("\n[A] Generating 7 Core OSM Distance Layers ...")
    city_pt = gpd.GeoSeries([Point(*CITY_CENTER_LON_LAT)], crs="EPSG:4326")
    save_padded_distance_raster(city_pt, "yalova_v2_dist_city_center_30m.tif", "city_center_point")

    core_queries = [
        (
            "yalova_v2_dist_main_roads_30m.tif",
            {"highway": ["motorway", "trunk", "primary", "secondary"]},
        ),
        (
            "yalova_v2_dist_public_transport_30m.tif",
            {"highway": "bus_stop", "public_transport": "platform", "amenity": "bus_station"},
        ),
        ("yalova_v2_dist_schools_30m.tif", {"amenity": "school"}),
        (
            "yalova_v2_dist_hospitals_30m.tif",
            {"amenity": ["hospital", "clinic"], "healthcare": ["hospital", "clinic", "centre"]},
        ),
        (
            "yalova_v2_dist_parks_30m.tif",
            {"leisure": ["park", "garden", "playground"]},
        ),
        ("yalova_v2_dist_coast_30m.tif", {"natural": "coastline"}),
    ]

    for fname, tags in core_queries:
        print(f"  Fetching OSM: {fname} ...")
        gdf = ox.features_from_polygon(query_polygon_4326, tags=tags)
        save_padded_distance_raster(gdf, fname)

    # --- 4 New Commercial / Transit Layers ---
    print("\n[B] Generating 4 New Commercial / Transit Layers ...")

    # 1. Ferry terminals (exclude ferry route lines in water)
    print("  Fetching OSM: yalova_v2_dist_ferry_terminal_30m.tif ...")
    ferry_raw = ox.features_from_polygon(
        query_polygon_4326,
        tags={"amenity": "ferry_terminal", "ferry": "yes"},
    )
    amen = ferry_raw["amenity"] if "amenity" in ferry_raw.columns else pd.Series(index=ferry_raw.index, dtype=object)
    pt = (
        ferry_raw["public_transport"]
        if "public_transport" in ferry_raw.columns
        else pd.Series(index=ferry_raw.index, dtype=object)
    )
    ferry_col = ferry_raw["ferry"] if "ferry" in ferry_raw.columns else pd.Series(index=ferry_raw.index, dtype=object)
    keep = (amen == "ferry_terminal") | ((pt == "station") & (ferry_col == "yes"))
    ferry_gdf = ferry_raw.loc[keep].copy()
    print(f"    Ferry raw features={len(ferry_raw)} -> filtered terminals={len(ferry_gdf)}")
    assert len(ferry_gdf) > 0, "No ferry terminals found after filtering!"
    save_padded_distance_raster(ferry_gdf, "yalova_v2_dist_ferry_terminal_30m.tif", "ferry_terminals_filtered")

    # 2. Highway / primary arterials
    print("  Fetching OSM: yalova_v2_dist_highway_primary_30m.tif ...")
    hwy_gdf = ox.features_from_polygon(
        query_polygon_4326,
        tags={"highway": ["motorway", "trunk", "primary", "motorway_link", "trunk_link"]},
    )
    save_padded_distance_raster(hwy_gdf, "yalova_v2_dist_highway_primary_30m.tif")

    # 3. Commercial POIs distance
    print("  Fetching OSM: yalova_v2_dist_commercial_poi_30m.tif ...")
    commercial_gdf = ox.features_from_polygon(
        query_polygon_4326,
        tags={
            "shop": True,
            "amenity": ["bank", "restaurant", "cafe", "fuel", "marketplace", "pharmacy"],
            "landuse": ["commercial", "retail"],
        },
    )
    save_padded_distance_raster(commercial_gdf, "yalova_v2_dist_commercial_poi_30m.tif")

    # 4. Commercial POI density within 500 m circular disk
    print("  Computing: yalova_v2_commercial_density_500m_30m.tif ...")
    commercial_32635 = commercial_gdf.to_crs(TARGET_CRS)
    valid_comm = commercial_32635[
        commercial_32635.geometry.notna() & (~commercial_32635.geometry.is_empty)
    ]
    pts = valid_comm.geometry.representative_point()
    rows, cols = rasterio.transform.rowcol(padded_transform, pts.x.values, pts.y.values)
    rows = np.asarray(rows)
    cols = np.asarray(cols)
    in_bounds = (rows >= 0) & (rows < padded_h) & (cols >= 0) & (cols < padded_w)
    in_bounds_count = int(in_bounds.sum())
    print(f"    Commercial POIs total={len(valid_comm)}, in padded grid={in_bounds_count}")

    count_grid = np.zeros(padded_shape, dtype=np.float32)
    np.add.at(count_grid, (rows[in_bounds], cols[in_bounds]), 1.0)

    r_px = int(round(500.0 / pixel_size))  # 17 px
    yy, xx = np.ogrid[-r_px : r_px + 1, -r_px : r_px + 1]
    disk = (((xx * pixel_size) ** 2 + (yy * pixel_size) ** 2) <= 500.0 ** 2).astype(np.float32)
    density_padded = fftconvolve(count_grid, disk, mode="same")
    density_padded = np.maximum(density_padded, 0.0).astype(np.float32)
    density = density_padded[PAD_PX : PAD_PX + height, PAD_PX : PAD_PX + width]
    density[~master_valid_mask] = np.nan

    dens_name = "yalova_v2_commercial_density_500m_30m.tif"
    write_raster(os.path.join(OUT_DIR, dens_name), density, profile)
    osm_stats.append(
        {
            "layer": dens_name,
            "label": "commercial_poi_density_500m",
            "features": in_bounds_count,
            "burned_px": int((count_grid > 0).sum()),
        }
    )
    print(
        f"  [SAVED] {dens_name:44s} | r_px={r_px} | disk_cells={int(disk.sum())} | "
        f"nonzero_poi_cells={int((count_grid > 0).sum())} | max_density={float(np.nanmax(density)):.1f}"
    )

    return osm_stats


def generate_buffer_layers(master_valid_mask: np.ndarray, profile: dict) -> None:
    print("\n[C] Generating 4 Local 330m (11x11 px) NaN-Aware Neighborhood Buffer Layers ...")
    valid_f = master_valid_mask.astype(np.float64)
    den = uniform_filter(valid_f, size=BUFFER_WINDOW_PX, mode="constant", cval=0.0)

    buf_specs = [
        ("yalova_v2_ndvi_30m.tif", "yalova_v2_ndvi_buf330m_30m.tif"),
        ("yalova_v2_ndbi_30m.tif", "yalova_v2_ndbi_buf330m_30m.tif"),
        ("yalova_v2_viirs_30m.tif", "yalova_v2_viirs_buf330m_30m.tif"),
        ("yalova_v2_builtup_frac30m.tif", "yalova_v2_builtup_share330m_30m.tif"),
    ]

    for src_name, dst_name in buf_specs:
        src_path = os.path.join(OUT_DIR, src_name)
        with rasterio.open(src_path) as src:
            arr = src.read(1)
        filled = np.where(master_valid_mask, arr.astype(np.float64), 0.0)
        num = uniform_filter(filled, size=BUFFER_WINDOW_PX, mode="constant", cval=0.0)
        buf = np.where(master_valid_mask & (den > 0), num / den, np.nan).astype(np.float32)
        write_raster(os.path.join(OUT_DIR, dst_name), buf, profile)
        fv = buf[master_valid_mask]
        print(
            f"  [SAVED] {dst_name:44s} | from {src_name} | "
            f"min={float(np.min(fv)):.4f} p50={float(np.median(fv)):.4f} max={float(np.max(fv)):.4f}"
        )


def verify_rasters_v2() -> None:
    print("\n" + "=" * 112)
    print("TASK 3 — FULL 28-LAYER ALIGNMENT, STATS & POINT-SAMPLING VERIFICATION")
    print("=" * 112)

    tif_files = sorted(glob.glob(os.path.join(OUT_DIR, "*.tif")))
    assert len(tif_files) == 28, f"Expected exactly 28 .tif files in {OUT_DIR}, found {len(tif_files)}!"

    ref_crs = None
    ref_shape = None
    ref_transform = None
    ref_valid_mask = None
    ref_valid_count = None

    header = (
        f"{'filename':44s} {'shape':12s} {'crs':10s} {'dtype':8s} "
        f"{'valid_px':>10s} {'min':>11s} {'p50':>11s} {'max':>11s}"
    )
    print(header)
    print("-" * len(header))

    raster_paths = []
    for path in tif_files:
        fname = os.path.basename(path)
        raster_paths.append((fname, path))
        with rasterio.open(path) as src:
            arr = src.read(1)
            crs = src.crs
            shape = (src.height, src.width)
            tr = src.transform
            dtype = src.dtypes[0]
            nodata = src.nodata

        assert crs == TARGET_CRS, f"{fname}: CRS mismatch ({crs} != {TARGET_CRS})"
        assert dtype == "float32", f"{fname}: dtype mismatch ({dtype} != float32)"
        assert nodata is not None and np.isnan(nodata), f"{fname}: nodata is not NaN ({nodata})"

        vmask = np.isfinite(arr)
        vcount = int(vmask.sum())

        if ref_crs is None:
            ref_crs = crs
            ref_shape = shape
            ref_transform = tr
            ref_valid_mask = vmask
            ref_valid_count = vcount
        else:
            assert shape == ref_shape, f"{fname}: shape mismatch ({shape} != {ref_shape})"
            assert tr == ref_transform, f"{fname}: transform mismatch ({tr} != {ref_transform})"
            assert vcount == ref_valid_count, f"{fname}: valid_pixels mismatch ({vcount} != {ref_valid_count})"
            assert np.array_equal(vmask, ref_valid_mask), f"{fname}: valid pixel mask differs from reference!"

        fv = arr[vmask]
        print(
            f"{fname:44s} {str(shape):12s} {str(crs):10s} {dtype:8s} "
            f"{vcount:10,d} {float(np.min(fv)):11.4f} {float(np.median(fv)):11.4f} {float(np.max(fv)):11.4f}"
        )

    print("-" * len(header))
    print(
        f"[PASS] All 28 rasters match 100%: CRS={ref_crs}, shape={ref_shape}, "
        f"dtype=float32, nodata=NaN, valid_pixels={ref_valid_count:,}, identical boolean mask."
    )

    # Read-only point-sampling check on data/raw/value_points_v2.csv
    df = pd.read_csv(POINTS_CSV)
    n_rows = len(df)
    gdf_pts = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
        crs="EPSG:4326",
    ).to_crs(TARGET_CRS)
    coords = list(zip(gdf_pts.geometry.x.values, gdf_pts.geometry.y.values))

    sampled_data: dict[str, np.ndarray] = {}
    nan_issues: dict[int, list[str]] = {}

    for fname, path in raster_paths:
        with rasterio.open(path) as src:
            vals = np.array([float(v[0]) for v in src.sample(coords)], dtype=np.float64)
        sampled_data[fname] = vals
        bad_idxs = np.where(~np.isfinite(vals))[0]
        for idx in bad_idxs:
            nan_issues.setdefault(int(idx), []).append(fname)

    total_cells = n_rows * len(raster_paths)
    total_nans = sum(len(v) for v in nan_issues.values())
    print("\nPoint-Sampling Check (READ-ONLY on data/raw/value_points_v2.csv):")
    print(f"  Total points (N)         : {n_rows}")
    print(f"  Total sampled cells      : {total_cells} ({n_rows} x {len(raster_paths)})")
    print(f"  Total NaNs across cells  : {total_nans} ({'PASS' if total_nans == 0 else 'FAIL'})")

    if nan_issues:
        print("\n  Points with NaN samples:")
        for idx, layers in sorted(nan_issues.items()):
            r = df.iloc[idx]
            print(
                f"    ilan_no={r['ilan_no']} | ilce={r['ilce']} | "
                f"lat={r['latitude']:.6f}, lon={r['longitude']:.6f} | "
                f"NaN layers ({len(layers)}): {layers}"
            )

    # Optional coastal parcel check (set COASTAL_CHECK_ILAN env var locally if desired)
    if COASTAL_CHECK_ILAN:
        match_idxs = df.index[df["ilan_no"].astype(str) == COASTAL_CHECK_ILAN].tolist()
        if match_idxs:
            ci = match_idxs[0]
            row = df.iloc[ci]
            ci_nans = sum(1 for fname, _ in raster_paths if not np.isfinite(sampled_data[fname][ci]))
            print(f"\n  Coastal Parcel Check ({row['ilce']}) Status:")
            print(f"    lat={row['latitude']:.6f}, lon={row['longitude']:.6f} | NaNs={ci_nans}/28")
            key_layers = [
                "yalova_v2_elevation_30m.tif",
                "yalova_v2_slope_30m.tif",
                "yalova_v2_water_frac30m.tif",
                "yalova_v2_dist_sea_30m.tif",
                "yalova_v2_dist_coast_30m.tif",
                "yalova_v2_dist_ferry_terminal_30m.tif",
                "yalova_v2_dist_highway_primary_30m.tif",
                "yalova_v2_dist_commercial_poi_30m.tif",
                "yalova_v2_commercial_density_500m_30m.tif",
                "yalova_v2_ndvi_buf330m_30m.tif",
            ]
            for kl in key_layers:
                print(f"      {kl:44s}: {sampled_data[kl][ci]:.4f}")
        else:
            print("\n  [WARN] Specified coastal check parcel not found in input CSV.")
    elif "yalova_v2_dist_coast_30m.tif" in sampled_data:
        dc = sampled_data["yalova_v2_dist_coast_30m.tif"]
        print(f"\n  Coastal Distance Summary: min={float(np.nanmin(dc)):.2f} m | median={float(np.nanmedian(dc)):.2f} m | max={float(np.nanmax(dc)):.2f} m")


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    with rasterio.open(MASTER_TIF) as src:
        crs = src.crs
        transform = src.transform
        height = src.height
        width = src.width
        pixel_size = abs(transform.a)
        master_valid_mask = np.isfinite(src.read(1))

    assert crs == TARGET_CRS, f"Master CRS must be EPSG:32635, got {crs}"
    print(
        f"Loaded master grid: {MASTER_TIF} | CRS={crs} | shape=({height}, {width}) | "
        f"pixel_size={pixel_size}m | valid_pixels={int(master_valid_mask.sum()):,}"
    )

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "float32",
        "crs": crs,
        "transform": transform,
        "nodata": np.nan,
        "compress": "lzw",
        "tiled": True,
        "BIGTIFF": "IF_SAFER",
    }

    osm_stats = generate_osm_layers(
        crs, transform, height, width, pixel_size, master_valid_mask, profile
    )
    generate_buffer_layers(master_valid_mask, profile)

    print("\n" + "=" * 80)
    print("OSM FEATURE COUNTS SUMMARY")
    print("=" * 80)
    for st in osm_stats:
        print(
            f"  {st['layer']:44s} | features={st['features']:6d} | burned_px={st['burned_px']:7d}"
        )

    verify_rasters_v2()
    print("\n[DONE] Task 2 & Task 3 complete.")


if __name__ == "__main__":
    main()
