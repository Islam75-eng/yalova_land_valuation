"""
Step 2C (Task 1) — Build regression_dataset_v2.csv, public_listings_v2.csv & feature_schema_v2.json
====================================================================================================
Strictly READ-ONLY on:
  - data/raw/value_points_v2.csv
  - data/rasters_v2/*.tif
  - data/vectors/yalova_districts_osm.gpkg

Privacy Governance:
  - `ilan_no`, `url`, `kimden` (and any seller identifiers or URLs) NEVER enter
    data/processed/regression_dataset_v2.csv, data/processed/public_listings_v2.csv,
    or outputs/v2/*.
  - Private traceability logs are written ONLY inside private_report/audit_v2/.
"""

import json
import os
import re
import sys
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

RAW_V2_CSV = os.path.join("data", "raw", "value_points_v2.csv")
DIST_GPKG = os.path.join("data", "vectors", "yalova_districts_osm.gpkg")
RASTERS_V2_DIR = os.path.join("data", "rasters_v2")

PROC_DIR = os.path.join("data", "processed")
OUT_V2_DIR = os.path.join("outputs", "v2")
OUT_FIG_DIR = os.path.join(OUT_V2_DIR, "figures")
PRIV_DIR = os.path.join("private_report", "audit_v2")

OUT_REG_CSV = os.path.join(PROC_DIR, "regression_dataset_v2.csv")
OUT_PUB_CSV = os.path.join(PROC_DIR, "public_listings_v2.csv")
OUT_SCHEMA_JSON = os.path.join(OUT_V2_DIR, "feature_schema_v2.json")
OUT_ID_MAP_CSV = os.path.join(PRIV_DIR, "id_mapping_v2.csv")
OUT_DIGER_AUDIT_CSV = os.path.join(PRIV_DIR, "zoning_diger_audit_v2.csv")

# Explicit 28-layer raster map (short column name -> filename in data/rasters_v2/)
RASTER_LAYER_MAP = {
    # GEE v2.1.0 + Sea (13)
    "ndvi": "yalova_v2_ndvi_30m.tif",
    "ndbi": "yalova_v2_ndbi_30m.tif",
    "mndwi": "yalova_v2_mndwi_30m.tif",
    "elevation": "yalova_v2_elevation_30m.tif",
    "slope": "yalova_v2_slope_30m.tif",
    "viirs": "yalova_v2_viirs_30m.tif",
    "landcover": "yalova_v2_landcover_30m.tif",
    "builtup_frac30m": "yalova_v2_builtup_frac30m.tif",
    "tree_frac30m": "yalova_v2_tree_frac30m.tif",
    "crop_frac30m": "yalova_v2_crop_frac30m.tif",
    "water_frac30m": "yalova_v2_water_frac30m.tif",
    "builtup_prob2026": "yalova_v2_builtup_prob2026_30m.tif",
    "dist_sea": "yalova_v2_dist_sea_30m.tif",
    # OSM Core + Commercial/Transit (11)
    "dist_city_center": "yalova_v2_dist_city_center_30m.tif",
    "dist_main_roads": "yalova_v2_dist_main_roads_30m.tif",
    "dist_public_transport": "yalova_v2_dist_public_transport_30m.tif",
    "dist_schools": "yalova_v2_dist_schools_30m.tif",
    "dist_hospitals": "yalova_v2_dist_hospitals_30m.tif",
    "dist_parks": "yalova_v2_dist_parks_30m.tif",
    "dist_coast": "yalova_v2_dist_coast_30m.tif",
    "dist_ferry_terminal": "yalova_v2_dist_ferry_terminal_30m.tif",
    "dist_highway_primary": "yalova_v2_dist_highway_primary_30m.tif",
    "dist_commercial_poi": "yalova_v2_dist_commercial_poi_30m.tif",
    "commercial_density_500m": "yalova_v2_commercial_density_500m_30m.tif",
    # Local 330m Buffers (4)
    "ndvi_buf330m": "yalova_v2_ndvi_buf330m_30m.tif",
    "ndbi_buf330m": "yalova_v2_ndbi_buf330m_30m.tif",
    "viirs_buf330m": "yalova_v2_viirs_buf330m_30m.tif",
    "builtup_share330m": "yalova_v2_builtup_share330m_30m.tif",
}

NOISE_CLIP_COLS = [
    "builtup_frac30m",
    "tree_frac30m",
    "crop_frac30m",
    "water_frac30m",
    "builtup_prob2026",
    "builtup_share330m",
    "commercial_density_500m",
    "viirs",
    "viirs_buf330m",
    "dist_sea",
    "dist_city_center",
    "dist_main_roads",
    "dist_public_transport",
    "dist_schools",
    "dist_hospitals",
    "dist_parks",
    "dist_coast",
    "dist_ferry_terminal",
    "dist_highway_primary",
    "dist_commercial_poi",
]

LOG1P_SOURCE_COLS = [
    "dist_city_center",
    "dist_main_roads",
    "dist_public_transport",
    "dist_schools",
    "dist_hospitals",
    "dist_parks",
    "dist_coast",
    "dist_sea",
    "dist_ferry_terminal",
    "dist_highway_primary",
    "dist_commercial_poi",
    "commercial_density_500m",
    "viirs",
    "viirs_buf330m",
]

BUILDABLE_CLASSES = {
    "Konut",
    "Villa",
    "Ticari",
    "Ticari + Konut",
    "Konut + Ticari",
    "Sanayi",
    "Turizm",
    "Toplu Konut",
    "Karma",
}

POS_SLUG_RE = re.compile(
    r"(?:^|[-/])(imarli|konut-imarli|villa-imarli|ticari-imarli|sanayi-imarli|kat-imarli|konut)(?:[-/]|$)"
)
NEG_SLUG_RE = re.compile(
    r"(?:^|[-/])(imarsiz|imara-yakin|imarina-sinir|imar-sinir|tarla)(?:[-/]|$)"
)


def parse_tr_ar_number(val):
    """Parse locale-formatted numbers (Arabic/Eastern or Turkish separators, currency symbols)."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if not s:
        return np.nan
    s = s.replace("٬", "").replace("٫", ".").replace("₺", "").replace("TL", "").replace(" ", "")
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        s = s.replace(",", ".")
    s = re.sub(r"[^0-9.\-]", "", s)
    try:
        return float(s)
    except Exception:
        return np.nan


def parse_building_param(val, max_reasonable: float = 200.0):
    """Parse kaks_emsal or gabari string to positive float; missing/non-numeric -> np.nan."""
    if pd.isna(val):
        return np.nan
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


def extract_url_slug(url: str) -> str:
    """Extract lowercased slug segment between /ilan/ and /detay."""
    if not isinstance(url, str):
        return ""
    s = url.strip().lower()
    m = re.search(r"/ilan/([^?#/]+)", s)
    if m:
        return m.group(1)
    return ""


def check_url_buildable_evidence(url: str) -> bool:
    slug = extract_url_slug(url)
    if not slug:
        return False
    return bool(POS_SLUG_RE.search(slug)) and not bool(NEG_SLUG_RE.search(slug))


def assert_privacy_clean(df: pd.DataFrame, df_name: str, forbidden_cols: set[str]) -> None:
    leaked_cols = forbidden_cols.intersection(df.columns)
    assert not leaked_cols, f"PRIVACY VIOLATION in {df_name}: forbidden columns present: {sorted(leaked_cols)}"
    for col in df.columns:
        if df[col].dtype == object or str(df[col].dtype) == "string":
            s = df[col].dropna().astype(str).str.lower()
            assert not s.str.contains("sahibinden.com", regex=False).any(), (
                f"PRIVACY VIOLATION in {df_name}.{col}: found 'sahibinden.com'"
            )
            assert not s.str.contains("http://", regex=False).any(), (
                f"PRIVACY VIOLATION in {df_name}.{col}: found 'http://'"
            )
            assert not s.str.contains("https://", regex=False).any(), (
                f"PRIVACY VIOLATION in {df_name}.{col}: found 'https://'"
            )


def main() -> None:
    for d in [PROC_DIR, OUT_V2_DIR, OUT_FIG_DIR, PRIV_DIR]:
        os.makedirs(d, exist_ok=True)

    print("=" * 88)
    print("STEP 2C (TASK 1) — BUILD DATASET v2 (N=302, 28 RASTERS, PRIVACY-CLEAN)")
    print("=" * 88)

    # 1. Load raw CSV (READ-ONLY) as strings to preserve exact fields
    raw = pd.read_csv(RAW_V2_CSV, dtype=str, keep_default_na=True)
    n_rows = len(raw)
    assert n_rows == 302, f"Expected 302 rows in {RAW_V2_CSV}, got {n_rows}"
    print(f"[OK] Loaded raw v2 CSV: {n_rows} rows x {len(raw.columns)} columns")

    df = raw.copy()
    df["listing_id"] = [f"L{i + 1:03d}" for i in range(n_rows)]

    for sc in ["ilan_no", "ilan_tarihi", "ilce", "imar_durumu", "tapu_durumu", "kaks_emsal", "gabari", "url"]:
        df[sc] = df[sc].fillna("").astype(str).str.strip()

    # 2. Locale-safe numeric parsing & formula assertions
    df["area_m2"] = df["area_m2"].apply(parse_tr_ar_number)
    df["price_tl"] = df["price_tl"].apply(parse_tr_ar_number)
    raw_unit_tl_m2 = df["unit_tl_m2"].apply(parse_tr_ar_number)

    assert df["area_m2"].notna().all(), "Found NaN in parsed area_m2"
    assert df["price_tl"].notna().all(), "Found NaN in parsed price_tl"
    assert raw_unit_tl_m2.notna().all(), "Found NaN in parsed raw unit_tl_m2"
    assert (df["area_m2"] > 0).all(), "Found non-positive area_m2"
    assert (df["price_tl"] > 0).all(), "Found non-positive price_tl"

    df["unit_tl_m2"] = df["price_tl"] / df["area_m2"]
    assert df["unit_tl_m2"].notna().all() and (df["unit_tl_m2"] > 0).all(), "Invalid computed unit_tl_m2"

    max_unit_diff = float((df["unit_tl_m2"] - raw_unit_tl_m2).abs().max())
    assert max_unit_diff <= 1.0, f"unit_tl_m2 diff exceeds 1.0 TL/m²: {max_unit_diff:.4f}"
    print(
        f"[OK] Numeric parsing & unit_tl_m2 formula verified "
        f"(0 NaNs, max |diff| vs raw = {max_unit_diff:.4f} TL/m²)"
    )

    df["log_area_m2"] = np.log1p(df["area_m2"].values)
    df["log_unit_tl_m2"] = np.log1p(df["unit_tl_m2"].values)

    # Parse zoning/parcel fields
    df["kaks_emsal_num"] = df["kaks_emsal"].apply(lambda v: parse_building_param(v, max_reasonable=10.0))
    df["has_emsal"] = df["kaks_emsal_num"].notna().astype(int)
    df["gabari_num"] = df["gabari"].apply(lambda v: parse_building_param(v, max_reasonable=100.0))
    df["has_gabari"] = df["gabari_num"].notna().astype(int)
    df["is_mustakil"] = (df["tapu_durumu"] == "Müstakil Tapulu").astype(int)

    print(
        f"[OK] Parcel fields parsed: has_emsal={int(df['has_emsal'].sum())}/{n_rows}, "
        f"has_gabari={int(df['has_gabari'].sum())}/{n_rows}, "
        f"is_mustakil={int(df['is_mustakil'].sum())}/{n_rows}"
    )

    # 3. Transparent 'Diğer' -> is_imarli Governance Fix
    df["is_imarli_baseline"] = df["imar_durumu"].isin(BUILDABLE_CLASSES).astype(int)
    df["is_imarli"] = df["is_imarli_baseline"].copy()

    diger_mask = df["imar_durumu"] == "Diğer"
    diger_rows = []
    for idx in df.index[diger_mask]:
        url_ev = check_url_buildable_evidence(df.at[idx, "url"])
        has_e = int(df.at[idx, "has_emsal"])
        has_g = int(df.at[idx, "has_gabari"])
        old_val = int(df.at[idx, "is_imarli_baseline"])
        refined_val = 1 if (has_e == 1 or has_g == 1 or url_ev) else 0
        df.at[idx, "is_imarli"] = refined_val
        diger_rows.append(
            {
                "listing_id": df.at[idx, "listing_id"],
                "ilan_no": df.at[idx, "ilan_no"],
                "ilce": df.at[idx, "ilce"],
                "area_m2": float(df.at[idx, "area_m2"]),
                "unit_tl_m2": round(float(df.at[idx, "unit_tl_m2"]), 2),
                "kaks_emsal": df.at[idx, "kaks_emsal"],
                "gabari": df.at[idx, "gabari"],
                "has_emsal": has_e,
                "has_gabari": has_g,
                "url_buildable_evidence": bool(url_ev),
                "old_is_imarli": old_val,
                "refined_is_imarli": refined_val,
                "url": df.at[idx, "url"],
            }
        )

    diger_audit_df = pd.DataFrame(diger_rows).sort_values(
        ["refined_is_imarli", "ilce", "listing_id"], ascending=[False, True, True]
    )
    diger_audit_df.to_csv(OUT_DIGER_AUDIT_CSV, index=False, encoding="utf-8")

    n_diger = len(diger_audit_df)
    n_refined_1 = int((diger_audit_df["refined_is_imarli"] == 1).sum())
    n_refined_0 = int((diger_audit_df["refined_is_imarli"] == 0).sum())
    print(f"\n--- 'Diğer' -> is_imarli Audit (n={n_diger}: {n_refined_1} -> 1, {n_refined_0} stay 0; URLs withheld) ---")
    print(
        diger_audit_df[
            ["listing_id", "ilce", "has_emsal", "has_gabari", "url_buildable_evidence", "old_is_imarli", "refined_is_imarli"]
        ].to_string(index=False)
    )
    print(f"[OK] Private audit saved to: {OUT_DIGER_AUDIT_CSV}")
    print(f"[OK] Overall is_imarli counts: {df['is_imarli'].value_counts().sort_index().to_dict()}")

    # 4. Spatial projection EPSG:4326 -> EPSG:32635 & District PiP check
    df["latitude"] = pd.to_numeric(df["latitude"], errors="raise").astype(float)
    df["longitude"] = pd.to_numeric(df["longitude"], errors="raise").astype(float)

    gdf_wgs84 = gpd.GeoDataFrame(
        df[["listing_id", "ilce"]],
        geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
        crs="EPSG:4326",
    )
    gdf_utm = gdf_wgs84.to_crs("EPSG:32635")
    df["x"] = gdf_utm.geometry.x.values
    df["y"] = gdf_utm.geometry.y.values

    dist_gdf = gpd.read_file(DIST_GPKG)
    if str(dist_gdf.crs) != "EPSG:32635":
        dist_gdf = dist_gdf.to_crs("EPSG:32635")
    dist_names = dist_gdf["ilce_osm"].tolist()
    dist_geoms = dist_gdf.geometry.tolist()

    district_osm_list = []
    for pt in gdf_utm.geometry:
        matched = "OUTSIDE"
        for dname, dgeom in zip(dist_names, dist_geoms):
            if dgeom.covers(pt):
                matched = dname
                break
        district_osm_list.append(matched)

    df["district_osm"] = district_osm_list
    df["ilce_match"] = df["district_osm"] == df["ilce"]
    mismatches = df[~df["ilce_match"]][["listing_id", "ilce", "district_osm"]]
    print(f"\n--- District PiP Verification (OSM EPSG:32635): {len(mismatches)} mismatch(es) ---")
    if len(mismatches) > 0:
        print(mismatches.to_string(index=False))

    # Save private ID mapping table
    id_map_df = df[["listing_id", "ilan_no", "ilce", "district_osm", "ilce_match", "imar_durumu"]].copy()
    id_map_df.to_csv(OUT_ID_MAP_CSV, index=False, encoding="utf-8")
    print(f"[OK] Private ID mapping saved to: {OUT_ID_MAP_CSV}")

    # 5. Sample all 28 GeoTIFF layers in data/rasters_v2/
    tif_files_disk = sorted(f for f in os.listdir(RASTERS_V2_DIR) if f.lower().endswith(".tif"))
    expected_tifs = sorted(RASTER_LAYER_MAP.values())
    assert tif_files_disk == expected_tifs, (
        f"Raster inventory mismatch!\n  On disk : {tif_files_disk}\n  Expected: {expected_tifs}"
    )
    assert len(RASTER_LAYER_MAP) == 28, f"Expected 28 layers, got {len(RASTER_LAYER_MAP)}"

    coords = list(zip(df["x"].values, df["y"].values))
    raster_cols = list(RASTER_LAYER_MAP.keys())
    for col_name, fname in RASTER_LAYER_MAP.items():
        path = os.path.join(RASTERS_V2_DIR, fname)
        with rasterio.open(path) as src:
            assert str(src.crs) == "EPSG:32635", f"{fname}: expected EPSG:32635, got {src.crs}"
            vals = np.array([v[0] for v in src.sample(coords)], dtype=np.float64)
            if src.nodata is not None and not np.isnan(src.nodata):
                vals[np.isclose(vals, float(src.nodata), atol=1e-3)] = np.nan
        if col_name in NOISE_CLIP_COLS:
            vals = np.where(np.abs(vals) < 1e-7, 0.0, vals)
        df[col_name] = vals

    total_cells = n_rows * len(raster_cols)
    nan_cells = int(df[raster_cols].isna().sum().sum())
    assert nan_cells == 0, f"Expected 0 NaN raster cells across {total_cells}, found {nan_cells}!"
    print(f"[OK] Sampled 28 rasters x {n_rows} points = {total_cells:,} cells | NaNs = {nan_cells}")

    # Cast landcover cleanly to integer string without '.0'
    df["landcover"] = pd.to_numeric(df["landcover"], errors="raise").round().astype(int).astype(str)

    # 6. Derived features
    df["built_minus_veg"] = df["ndbi"] - df["ndvi"]
    df["built_minus_veg_buf330m"] = df["ndbi_buf330m"] - df["ndvi_buf330m"]

    log1p_derived_cols = []
    for src_col in LOG1P_SOURCE_COLS:
        dst_col = f"log_{src_col}"
        df[dst_col] = np.log1p(np.clip(df[src_col].values.astype(np.float64), 0.0, None))
        log1p_derived_cols.append(dst_col)

    # 7. Define strict schema & export privacy-clean files
    id_cols = ["listing_id"]
    target_cols = ["unit_tl_m2", "log_unit_tl_m2"]
    non_predictor_cols = ["ilce", "latitude", "longitude"]

    numeric_features = [
        # Spatial coordinates
        "x",
        "y",
        # Parcel & zoning
        "area_m2",
        "log_area_m2",
        "kaks_emsal_num",
        "has_emsal",
        "gabari_num",
        "has_gabari",
        "is_imarli",
        "is_mustakil",
        # GEE v2.1.0 + Sea (12 numeric; landcover is categorical)
        "ndvi",
        "ndbi",
        "mndwi",
        "elevation",
        "slope",
        "viirs",
        "builtup_frac30m",
        "tree_frac30m",
        "crop_frac30m",
        "water_frac30m",
        "builtup_prob2026",
        "dist_sea",
        # OSM Core + Commercial/Transit (11)
        "dist_city_center",
        "dist_main_roads",
        "dist_public_transport",
        "dist_schools",
        "dist_hospitals",
        "dist_parks",
        "dist_coast",
        "dist_ferry_terminal",
        "dist_highway_primary",
        "dist_commercial_poi",
        "commercial_density_500m",
        # Local 330m Buffers (4)
        "ndvi_buf330m",
        "ndbi_buf330m",
        "viirs_buf330m",
        "builtup_share330m",
        # Derived indices + log1p transforms (2 + 14 = 16)
        "built_minus_veg",
        "built_minus_veg_buf330m",
    ] + log1p_derived_cols

    categorical_features = ["imar_durumu", "tapu_durumu", "landcover"]

    # Ensure zero overlap and exact column ordering
    reg_cols = id_cols + non_predictor_cols + target_cols + numeric_features + categorical_features
    assert len(reg_cols) == len(set(reg_cols)), "Duplicate columns in regression_dataset_v2!"

    reg_df = df[reg_cols].copy()
    # Clean -0.0 in float columns
    for c in reg_df.select_dtypes(include=[np.floating]).columns:
        reg_df[c] = np.where(reg_df[c] == 0.0, 0.0, reg_df[c])

    pub_cols = [
        "listing_id",
        "ilan_tarihi",
        "ilce",
        "area_m2",
        "price_tl",
        "unit_tl_m2",
        "imar_durumu",
        "tapu_durumu",
        "is_imarli",
        "latitude",
        "longitude",
    ]
    pub_df = df[pub_cols].copy()

    # Strict privacy assertions
    assert_privacy_clean(reg_df, "regression_dataset_v2", {"kimden", "ilan_no", "url", "price_tl"})
    assert_privacy_clean(pub_df, "public_listings_v2", {"kimden", "ilan_no", "url"})
    print("[OK] Privacy assertions PASSED on regression_dataset_v2 and public_listings_v2.")

    # Save CSVs & schema JSON
    reg_df.to_csv(OUT_REG_CSV, index=False, encoding="utf-8")
    pub_df.to_csv(OUT_PUB_CSV, index=False, encoding="utf-8")

    schema = {
        "dataset_version": "v2.0.0",
        "n_rows": int(len(reg_df)),
        "n_columns": int(len(reg_df.columns)),
        "n_raster_layers": len(RASTER_LAYER_MAP),
        "n_raster_cells": int(total_cells),
        "n_raster_nans": int(nan_cells),
        "id_cols": id_cols,
        "target_cols": target_cols,
        "non_predictor_cols": non_predictor_cols,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "excluded_private_cols": ["ilan_no", "url", "kimden"],
        "excluded_leakage_cols": ["price_tl"],
        "raster_layer_map": RASTER_LAYER_MAP,
        "diger_zoning_audit_summary": {
            "total_diger": n_diger,
            "refined_to_1": n_refined_1,
            "remained_0": n_refined_0,
        },
        "district_pip_mismatches": int(len(mismatches)),
    }
    with open(OUT_SCHEMA_JSON, "w", encoding="utf-8") as f:
        json.dump(schema, f, ensure_ascii=False, indent=2)

    print(f"[SAVED] {OUT_REG_CSV} ({reg_df.shape[0]} rows x {reg_df.shape[1]} cols)")
    print(f"[SAVED] {OUT_PUB_CSV} ({pub_df.shape[0]} rows x {pub_df.shape[1]} cols)")
    print(f"[SAVED] {OUT_SCHEMA_JSON}")
    print(
        f"Schema summary: {len(id_cols)} id + {len(non_predictor_cols)} non-pred + "
        f"{len(target_cols)} target + {len(numeric_features)} numeric + {len(categorical_features)} categorical "
        f"= {len(reg_cols)} cols"
    )
    print(f"Landcover categories: {sorted(reg_df['landcover'].unique().tolist())}")
    print("[DONE] Task 1 complete.")


if __name__ == "__main__":
    main()
