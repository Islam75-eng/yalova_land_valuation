"""
Step 2 (Task 2): Full Automated Audit of data/raw/value_points_v2.csv
=====================================================================
Strictly READ-ONLY on raw data, vector boundaries, and reference raster.
Writes outputs ONLY to:
  - private_report/audit_v2/audit_log_v2.csv
  - private_report/audit_v2/audit_summary_v2.json

Checks performed:
  1. Basic schema, distributions, duplicate ilan_no, cross-zoning hidden duplicates,
     coordinate string formatting, date validation, unit price formula integrity,
     URL format validation, and explicit `kimden` governance exclusion flag.
  2. Spatial point-in-polygon audit against official OSM Yalova land polygon and
     6 district polygons (EPSG:32635), plus read-only comparison against the old
     FAO/GAUL-clipped NDVI raster mask.
  3. Complete untruncated inspection table for all `imar_durumu == 'Diğer'` rows.
"""

import json
import os
import re
import sys
import warnings
from datetime import datetime

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

pd.set_option("display.max_colwidth", None)
pd.set_option("display.width", 1000)
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)

RAW_V2_CSV = os.path.join("data", "raw", "value_points_v2.csv")
PROV_GPKG = os.path.join("data", "vectors", "yalova_province_osm_32635.gpkg")
DIST_GPKG = os.path.join("data", "vectors", "yalova_districts_osm.gpkg")
OLD_NDVI_TIF = os.path.join("data", "rasters", "yalova_ndvi_30m.tif")

OUT_DIR = os.path.join("private_report", "audit_v2")
OUT_LOG_CSV = os.path.join(OUT_DIR, "audit_log_v2.csv")
OUT_SUMMARY_JSON = os.path.join(OUT_DIR, "audit_summary_v2.json")

NUM_STR_RE = re.compile(r"^-?\d+(\.\d+)?$")
DATE_STR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def parse_tr_ar_number(val):
    """Parse numbers with Arabic/Eastern or Turkish separators (e.g. '5٬250٬000 ₺', '808٫00')."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if not s:
        return np.nan
    # Arabic thousands separator U+066C, Arabic decimal separator U+066B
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


def check_coord_string(val, min_val: float, max_val: float) -> bool:
    """Strict coordinate string check: no NaN, no comma, no whitespace, numeric, within bbox."""
    if pd.isna(val):
        return False
    s = str(val)
    if s == "" or s.lower() == "nan":
        return False
    if "," in s or any(ch.isspace() for ch in s):
        return False
    if not NUM_STR_RE.match(s):
        return False
    v = float(s)
    return min_val <= v <= max_val


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 90)
    print("STEP 2 — FULL AUTOMATED AUDIT OF data/raw/value_points_v2.csv")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 90)

    # Read raw CSV as strings to preserve exact formatting for validation
    df = pd.read_csv(RAW_V2_CSV, dtype=str, keep_default_na=True)
    n_rows = len(df)
    cols = list(df.columns)

    # Normalize key string columns (preserve raw versions for strict checks)
    df["ilan_no_clean"] = df["ilan_no"].fillna("").astype(str).str.strip()
    df["ilce_clean"] = df["ilce"].fillna("").astype(str).str.strip()
    df["imar_clean"] = df["imar_durumu"].fillna("").astype(str).str.strip()
    df["url_raw"] = df["url"].fillna("").astype(str)
    df["tarih_raw"] = df["ilan_tarihi"].fillna("").astype(str)

    # Parse numeric columns
    df["area_m2_num"] = df["area_m2"].apply(parse_tr_ar_number)
    df["price_tl_num"] = df["price_tl"].apply(parse_tr_ar_number)
    df["unit_tl_m2_num"] = df["unit_tl_m2"].apply(parse_tr_ar_number)

    # =========================================================================
    # SECTION 1: BASIC SCHEMA & INTEGRITY CHECKS
    # =========================================================================
    print("\n" + "=" * 90)
    print("1. BASIC SCHEMA & INTEGRITY CHECKS")
    print("=" * 90)
    print(f"  Row count       : {n_rows}")
    print(f"  Column count    : {len(cols)}")
    print(f"  Column names    : {cols}")

    ilce_counts = df["ilce_clean"].value_counts().to_dict()
    imar_counts = df["imar_clean"].value_counts().to_dict()
    print("\n  District distribution (ilce):")
    for k, v in ilce_counts.items():
        print(f"    {k:12s}: {v}")

    print("\n  Zoning distribution (imar_durumu):")
    for k, v in imar_counts.items():
        print(f"    {k:14s}: {v}")

    # Duplicate ilan_no
    dup_ilan_mask = df.duplicated(subset=["ilan_no_clean"], keep=False)
    dup_ilan_count = int(df["ilan_no_clean"].duplicated().sum())
    print(f"\n  Duplicate ilan_no count : {dup_ilan_count} ({'PASS' if dup_ilan_count == 0 else 'FAIL'})")
    if dup_ilan_count > 0:
        print(df.loc[dup_ilan_mask, ["ilan_no", "ilce", "imar_durumu", "area_m2", "price_tl", "url"]].to_string(index=False))

    # Feature governance flag
    print("\n  Feature governance flag : kimden -> EXCLUDED_FROM_MODEL_FEATURES")

    # Coordinate formatting validation
    df["lat_format_ok"] = df["latitude"].apply(lambda s: check_coord_string(s, 40.3, 40.85))
    df["lon_format_ok"] = df["longitude"].apply(lambda s: check_coord_string(s, 28.7, 29.7))
    df["coord_format_ok"] = df["lat_format_ok"] & df["lon_format_ok"]
    df["lat_num"] = pd.to_numeric(df["latitude"].astype(str).str.strip().str.replace(",", ""), errors="coerce")
    df["lon_num"] = pd.to_numeric(df["longitude"].astype(str).str.strip().str.replace(",", ""), errors="coerce")
    coord_fail_df = df[~df["coord_format_ok"]]
    print(f"\n  Coordinate formatting   : {int(df['coord_format_ok'].sum())} / {n_rows} OK ({'PASS' if len(coord_fail_df) == 0 else 'FAIL'})")
    if len(coord_fail_df) > 0:
        print(coord_fail_df[["ilan_no", "ilce", "latitude", "longitude", "lat_format_ok", "lon_format_ok"]].to_string(index=False))

    # Date validation
    parsed_dates = pd.to_datetime(df["tarih_raw"], format="%Y-%m-%d", errors="coerce")
    regex_date_ok = df["tarih_raw"].apply(lambda s: bool(DATE_STR_RE.match(s)))
    df["date_ok"] = regex_date_ok & parsed_dates.notna()
    date_fail_df = df[~df["date_ok"]]
    valid_dates = parsed_dates[df["date_ok"]]
    date_min = valid_dates.min().strftime("%Y-%m-%d") if len(valid_dates) else None
    date_max = valid_dates.max().strftime("%Y-%m-%d") if len(valid_dates) else None
    print(f"  Date validation         : {int(df['date_ok'].sum())} / {n_rows} OK (range: {date_min} to {date_max}) ({'PASS' if len(date_fail_df) == 0 else 'FAIL'})")
    if len(date_fail_df) > 0:
        print(date_fail_df[["ilan_no", "ilan_tarihi", "url"]].to_string(index=False))

    # Unit price integrity: unit_tl_m2 == price_tl / area_m2 (tol <= 1 TL/m2)
    df["calc_unit_tl_m2"] = df["price_tl_num"] / df["area_m2_num"]
    df["unit_price_diff_tl_m2"] = (df["unit_tl_m2_num"] - df["calc_unit_tl_m2"]).abs()
    df["unit_price_ok"] = (
        df["area_m2_num"].gt(0)
        & df["price_tl_num"].notna()
        & df["unit_tl_m2_num"].notna()
        & df["unit_price_diff_tl_m2"].le(1.0)
    )
    unit_fail_df = df[~df["unit_price_ok"]]
    max_unit_diff = float(df["unit_price_diff_tl_m2"].max()) if df["unit_price_diff_tl_m2"].notna().any() else None
    print(
        f"  Unit price integrity    : {int(df['unit_price_ok'].sum())} / {n_rows} OK "
        f"(max |diff| = {max_unit_diff:.4f} TL/m², tol <= 1.0) ({'PASS' if len(unit_fail_df) == 0 else 'FAIL'})"
    )
    if len(unit_fail_df) > 0:
        print(unit_fail_df[["ilan_no", "area_m2_num", "price_tl_num", "unit_tl_m2_num", "calc_unit_tl_m2", "unit_price_diff_tl_m2"]].to_string(index=False))

    # URL format validation
    df["url_ok"] = df["url_raw"].apply(
        lambda u: (u == u.strip()) and u.startswith("https://www.") and ("sahibinden.com" in u)
    )
    url_fail_df = df[~df["url_ok"]]
    print(f"  URL format check        : {int(df['url_ok'].sum())} / {n_rows} OK ({'PASS' if len(url_fail_df) == 0 else 'FAIL'})")
    if len(url_fail_df) > 0:
        print(url_fail_df[["ilan_no", "ilce", "url"]].to_string(index=False))

    # Build projected GeoDataFrame (EPSG:32635)
    gdf_wgs84 = gpd.GeoDataFrame(
        df.copy(),
        geometry=gpd.points_from_xy(df["lon_num"], df["lat_num"]),
        crs="EPSG:4326",
    )
    gdf_utm = gdf_wgs84.to_crs("EPSG:32635")
    xs = gdf_utm.geometry.x.values
    ys = gdf_utm.geometry.y.values

    # Cross-zoning hidden duplicates: same ilce, area diff <= 2%, price diff <= 5% regardless of imar_durumu
    cross_dup_rows = []
    ilces = df["ilce_clean"].values
    imars = df["imar_clean"].values
    areas = df["area_m2_num"].values
    prices = df["price_tl_num"].values
    ilans = df["ilan_no_clean"].values
    urls = df["url_raw"].values

    for i in range(n_rows):
        for j in range(i + 1, n_rows):
            if ilces[i] != ilces[j]:
                continue
            a_max = max(areas[i], areas[j])
            p_max = max(prices[i], prices[j])
            if not (np.isfinite(a_max) and a_max > 0 and np.isfinite(p_max) and p_max > 0):
                continue
            area_diff_pct = abs(areas[i] - areas[j]) / a_max * 100.0
            price_diff_pct = abs(prices[i] - prices[j]) / p_max * 100.0
            if area_diff_pct <= 2.0 and price_diff_pct <= 5.0:
                dist_m = float(np.hypot(xs[i] - xs[j], ys[i] - ys[j]))
                cross_dup_rows.append(
                    {
                        "ilan_1": ilans[i],
                        "ilan_2": ilans[j],
                        "ilce": ilces[i],
                        "imar_1": imars[i],
                        "imar_2": imars[j],
                        "same_imar": bool(imars[i] == imars[j]),
                        "area_1": round(float(areas[i]), 2),
                        "area_2": round(float(areas[j]), 2),
                        "area_diff_pct": round(float(area_diff_pct), 3),
                        "price_1": round(float(prices[i]), 2),
                        "price_2": round(float(prices[j]), 2),
                        "price_diff_pct": round(float(price_diff_pct), 3),
                        "dist_m": round(dist_m, 2),
                        "url_1": urls[i],
                        "url_2": urls[j],
                    }
                )

    cross_dup_df = pd.DataFrame(cross_dup_rows)
    print(f"\n  Cross-zoning hidden duplicate pairs (same ilce, area<=2%, price<=5%): {len(cross_dup_df)}")
    if len(cross_dup_df) > 0:
        cross_dup_df = cross_dup_df.sort_values(["same_imar", "dist_m", "area_diff_pct"]).reset_index(drop=True)
        print(cross_dup_df.to_string(index=False))

    # =========================================================================
    # SECTION 2: SPATIAL POINT-IN-POLYGON AUDIT (OSM EPSG:32635)
    # =========================================================================
    print("\n" + "=" * 90)
    print("2. SPATIAL POINT-IN-POLYGON AUDIT AGAINST OSM BOUNDARIES (EPSG:32635)")
    print("=" * 90)

    prov_gdf = gpd.read_file(PROV_GPKG)
    dist_gdf = gpd.read_file(DIST_GPKG)
    if str(prov_gdf.crs) != "EPSG:32635":
        prov_gdf = prov_gdf.to_crs("EPSG:32635")
    if str(dist_gdf.crs) != "EPSG:32635":
        dist_gdf = dist_gdf.to_crs("EPSG:32635")

    prov_geom = prov_gdf.geometry.union_all()

    in_osm_land_list = []
    dist_to_osm_land_list = []
    ilce_osm_list = []
    nearest_ilce_osm_list = []

    dist_names = dist_gdf["ilce_osm"].tolist()
    dist_geoms = dist_gdf.geometry.tolist()

    for pt in gdf_utm.geometry:
        is_in_land = bool(prov_geom.covers(pt))
        dist_m = 0.0 if is_in_land else round(float(pt.distance(prov_geom)), 2)

        matched_district = None
        for dname, dgeom in zip(dist_names, dist_geoms):
            if dgeom.covers(pt):
                matched_district = dname
                break

        if matched_district is not None:
            ilce_osm = matched_district
            nearest_ilce = matched_district
        else:
            ilce_osm = "OUTSIDE"
            dists_to_d = [pt.distance(dgeom) for dgeom in dist_geoms]
            nearest_ilce = dist_names[int(np.argmin(dists_to_d))]

        in_osm_land_list.append(is_in_land)
        dist_to_osm_land_list.append(dist_m)
        ilce_osm_list.append(ilce_osm)
        nearest_ilce_osm_list.append(nearest_ilce)

    df["in_osm_land"] = in_osm_land_list
    df["dist_to_osm_land_m"] = dist_to_osm_land_list
    df["ilce_osm"] = ilce_osm_list
    df["nearest_ilce_osm"] = nearest_ilce_osm_list
    df["ilce_match"] = df["ilce_osm"] == df["ilce_clean"]

    # Read-only check against old FAO/GAUL NDVI raster mask
    sample_coords = list(zip(xs, ys))
    in_old_gaul_list = []
    with rasterio.open(OLD_NDVI_TIF) as src:
        b = src.bounds
        nodata = src.nodata
        for (x, y), v in zip(sample_coords, src.sample(sample_coords)):
            in_b = (b.left <= x <= b.right) and (b.bottom <= y <= b.top)
            if not in_b:
                in_old_gaul_list.append(False)
                continue
            val = float(v[0])
            if not np.isfinite(val):
                in_old_gaul_list.append(False)
            elif nodata is not None and not np.isnan(nodata) and np.isclose(val, nodata):
                in_old_gaul_list.append(False)
            else:
                in_old_gaul_list.append(True)
    df["in_old_gaul_raster"] = in_old_gaul_list

    n_inside = int(df["in_osm_land"].sum())
    n_outside = int((~df["in_osm_land"]).sum())
    print(f"\n  (a) Official OSM Yalova Land Polygon Check:")
    print(f"      INSIDE  OSM Yalova land : {n_inside} / {n_rows}")
    print(f"      OUTSIDE OSM Yalova land : {n_outside} / {n_rows}")

    outside_df = df[~df["in_osm_land"]].copy()
    if len(outside_df) > 0:
        print("\n      Full row(s) OUTSIDE official OSM Yalova land:")
        out_cols = [
            "ilan_no", "ilan_tarihi", "ilce", "imar_durumu", "area_m2", "price_tl",
            "unit_tl_m2", "kaks_emsal", "gabari", "tapu_durumu", "kimden",
            "latitude", "longitude", "dist_to_osm_land_m", "nearest_ilce_osm", "url"
        ]
        print(outside_df[out_cols].to_string(index=False))

    # (b) Per-district inside/outside + FAO/GAUL truncation recovery check
    print(f"\n  (b) Per-District OSM Land Status & Old FAO/GAUL Truncation Recovery:")
    dist_summary_rows = []
    for dname in ["Merkez", "Çiftlikköy", "Çınarcık", "Altınova", "Armutlu", "Termal"]:
        sub = df[df["ilce_clean"] == dname]
        old_out = sub[~sub["in_old_gaul_raster"]]
        old_out_now_in = int(old_out["in_osm_land"].sum())
        dist_summary_rows.append(
            {
                "ilce": dname,
                "total": int(len(sub)),
                "inside_osm_land": int(sub["in_osm_land"].sum()),
                "outside_osm_land": int((~sub["in_osm_land"]).sum()),
                "district_match": int(sub["ilce_match"].sum()),
                "old_gaul_outside": int(len(old_out)),
                "old_gaul_out_now_in_osm": old_out_now_in,
            }
        )
    dist_summary_df = pd.DataFrame(dist_summary_rows)
    print(dist_summary_df.to_string(index=False))

    armutlu_sub = df[df["ilce_clean"] == "Armutlu"]
    merkez_sub = df[df["ilce_clean"] == "Merkez"]
    am_old_out = df[df["ilce_clean"].isin(["Armutlu", "Merkez"]) & (~df["in_old_gaul_raster"])]
    am_old_out_now_in = int(am_old_out["in_osm_land"].sum())
    print(f"\n      Armutlu inside OSM land            : {int(armutlu_sub['in_osm_land'].sum())} / {len(armutlu_sub)}")
    print(f"      Merkez inside OSM land             : {int(merkez_sub['in_osm_land'].sum())} / {len(merkez_sub)}")
    print(f"      Armutlu+Merkez outside old GAUL    : {len(am_old_out)} "
          f"(Armutlu: {int((~armutlu_sub['in_old_gaul_raster']).sum())}, "
          f"Merkez: {int((~merkez_sub['in_old_gaul_raster']).sum())})")
    print(f"      Of those, NOW INSIDE OSM land      : {am_old_out_now_in} / {len(am_old_out)} "
          f"({'100% CONFIRMED' if am_old_out_now_in == len(am_old_out) else 'CHECK REMAINING'})")

    # (c) District mismatch table
    mismatch_df = df[~df["ilce_match"]].copy()
    print(f"\n  (c) District Mismatch Check (recorded ilce != ilce_osm): {len(mismatch_df)}")
    if len(mismatch_df) > 0:
        print(
            mismatch_df[
                ["ilan_no", "ilce", "ilce_osm", "nearest_ilce_osm", "dist_to_osm_land_m", "latitude", "longitude", "url"]
            ].to_string(index=False)
        )

    # =========================================================================
    # SECTION 3: 'Diğer' ZONING INSPECTION
    # =========================================================================
    print("\n" + "=" * 90)
    print("3. 'Diğer' ZONING INSPECTION")
    print("=" * 90)
    df["is_diger"] = df["imar_clean"] == "Diğer"
    diger_df = df[df["is_diger"]].copy()
    print(f"  Total rows where imar_durumu == 'Diğer': {len(diger_df)}")
    diger_view = diger_df[
        ["ilan_no_clean", "ilce_clean", "area_m2_num", "unit_tl_m2_num", "kaks_emsal", "gabari", "url_raw"]
    ].rename(
        columns={
            "ilan_no_clean": "ilan_no",
            "ilce_clean": "ilce",
            "area_m2_num": "area_m2",
            "unit_tl_m2_num": "unit_tl_m2",
            "url_raw": "url",
        }
    ).sort_values(["ilce", "unit_tl_m2"], ascending=[True, False])
    if len(diger_view) > 0:
        print(diger_view.to_string(index=False))

    # =========================================================================
    # SECTION 4: SAVE AUDIT OUTPUTS
    # =========================================================================
    audit_log_cols = [
        "ilan_no_clean",
        "ilan_tarihi",
        "ilce_clean",
        "imar_clean",
        "area_m2_num",
        "price_tl_num",
        "unit_tl_m2_num",
        "calc_unit_tl_m2",
        "unit_price_diff_tl_m2",
        "kaks_emsal",
        "gabari",
        "tapu_durumu",
        "kimden",
        "lat_num",
        "lon_num",
        "in_osm_land",
        "dist_to_osm_land_m",
        "ilce_osm",
        "nearest_ilce_osm",
        "ilce_match",
        "in_old_gaul_raster",
        "coord_format_ok",
        "date_ok",
        "url_ok",
        "unit_price_ok",
        "is_diger",
        "url_raw",
    ]
    audit_log = df[audit_log_cols].rename(
        columns={
            "ilan_no_clean": "ilan_no",
            "ilce_clean": "ilce",
            "imar_clean": "imar_durumu",
            "area_m2_num": "area_m2",
            "price_tl_num": "price_tl",
            "unit_tl_m2_num": "unit_tl_m2",
            "lat_num": "latitude",
            "lon_num": "longitude",
            "url_raw": "url",
        }
    )
    audit_log.to_csv(OUT_LOG_CSV, index=False, encoding="utf-8")

    summary = {
        "audit_timestamp": datetime.now().isoformat(timespec="seconds"),
        "source_csv": RAW_V2_CSV,
        "boundary_files": {
            "province_32635": PROV_GPKG,
            "districts_32635": DIST_GPKG,
            "old_gaul_ndvi_ref": OLD_NDVI_TIF,
        },
        "schema_and_integrity": {
            "row_count": n_rows,
            "column_count": len(cols),
            "columns": cols,
            "ilce_counts": {k: int(v) for k, v in ilce_counts.items()},
            "imar_durumu_counts": {k: int(v) for k, v in imar_counts.items()},
            "duplicate_ilan_no_count": dup_ilan_count,
            "duplicate_ilan_no_pass": dup_ilan_count == 0,
            "cross_zoning_hidden_duplicate_pair_count": int(len(cross_dup_df)),
            "cross_zoning_hidden_duplicate_pairs": cross_dup_rows,
            "coord_format_ok_count": int(df["coord_format_ok"].sum()),
            "coord_format_fail_count": int((~df["coord_format_ok"]).sum()),
            "coord_format_pass": bool(df["coord_format_ok"].all()),
            "date_ok_count": int(df["date_ok"].sum()),
            "date_fail_count": int((~df["date_ok"]).sum()),
            "date_pass": bool(df["date_ok"].all()),
            "date_min": date_min,
            "date_max": date_max,
            "unit_price_ok_count": int(df["unit_price_ok"].sum()),
            "unit_price_fail_count": int((~df["unit_price_ok"]).sum()),
            "unit_price_max_abs_diff_tl_m2": round(max_unit_diff, 4) if max_unit_diff is not None else None,
            "unit_price_tolerance_tl_m2": 1.0,
            "unit_price_pass": bool(df["unit_price_ok"].all()),
            "url_ok_count": int(df["url_ok"].sum()),
            "url_fail_count": int((~df["url_ok"]).sum()),
            "url_pass": bool(df["url_ok"].all()),
        },
        "feature_governance": {
            "kimden": "EXCLUDED_FROM_MODEL_FEATURES",
        },
        "spatial_audit_osm_32635": {
            "total_points": n_rows,
            "inside_osm_land_count": n_inside,
            "outside_osm_land_count": n_outside,
            "all_inside_osm_land_pass": n_outside == 0,
            "outside_osm_land_points": [
                {
                    "ilan_no": str(r["ilan_no_clean"]),
                    "ilan_tarihi": str(r["ilan_tarihi"]),
                    "ilce": str(r["ilce_clean"]),
                    "imar_durumu": str(r["imar_clean"]),
                    "area_m2": float(r["area_m2_num"]),
                    "price_tl": float(r["price_tl_num"]),
                    "unit_tl_m2": float(r["unit_tl_m2_num"]),
                    "kaks_emsal": str(r["kaks_emsal"]),
                    "gabari": str(r["gabari"]),
                    "tapu_durumu": str(r["tapu_durumu"]),
                    "kimden": str(r["kimden"]),
                    "latitude": float(r["lat_num"]),
                    "longitude": float(r["lon_num"]),
                    "dist_to_osm_land_m": float(r["dist_to_osm_land_m"]),
                    "nearest_ilce_osm": str(r["nearest_ilce_osm"]),
                    "url": str(r["url_raw"]),
                }
                for _, r in outside_df.iterrows()
            ],
            "per_district_summary": dist_summary_rows,
            "old_gaul_recovery": {
                "total_outside_old_gaul_raster": int((~df["in_old_gaul_raster"]).sum()),
                "total_old_gaul_out_now_in_osm": int(df.loc[~df["in_old_gaul_raster"], "in_osm_land"].sum()),
                "armutlu_total": int(len(armutlu_sub)),
                "armutlu_inside_osm_land": int(armutlu_sub["in_osm_land"].sum()),
                "armutlu_outside_old_gaul": int((~armutlu_sub["in_old_gaul_raster"]).sum()),
                "merkez_total": int(len(merkez_sub)),
                "merkez_inside_osm_land": int(merkez_sub["in_osm_land"].sum()),
                "merkez_outside_old_gaul": int((~merkez_sub["in_old_gaul_raster"]).sum()),
                "armutlu_merkez_old_gaul_out_count": int(len(am_old_out)),
                "armutlu_merkez_old_gaul_out_now_in_osm_count": am_old_out_now_in,
                "armutlu_merkez_all_recovered_in_osm": bool(am_old_out_now_in == len(am_old_out)),
            },
            "district_mismatch_count": int(len(mismatch_df)),
            "district_mismatch_pass": bool(len(mismatch_df) == 0),
            "district_mismatches": [
                {
                    "ilan_no": str(r["ilan_no_clean"]),
                    "ilce_recorded": str(r["ilce_clean"]),
                    "ilce_osm": str(r["ilce_osm"]),
                    "nearest_ilce_osm": str(r["nearest_ilce_osm"]),
                    "dist_to_osm_land_m": float(r["dist_to_osm_land_m"]),
                    "latitude": float(r["lat_num"]),
                    "longitude": float(r["lon_num"]),
                    "url": str(r["url_raw"]),
                }
                for _, r in mismatch_df.iterrows()
            ],
        },
        "diger_zoning_inspection": {
            "count": int(len(diger_view)),
            "rows": [
                {
                    "ilan_no": str(r["ilan_no"]),
                    "ilce": str(r["ilce"]),
                    "area_m2": float(r["area_m2"]),
                    "unit_tl_m2": float(r["unit_tl_m2"]),
                    "kaks_emsal": str(r["kaks_emsal"]),
                    "gabari": str(r["gabari"]),
                    "url": str(r["url"]),
                }
                for _, r in diger_view.iterrows()
            ],
        },
        "overall_flags": {
            "duplicate_ilan_no_pass": dup_ilan_count == 0,
            "cross_zoning_duplicates_zero": len(cross_dup_df) == 0,
            "coord_format_pass": bool(df["coord_format_ok"].all()),
            "date_pass": bool(df["date_ok"].all()),
            "unit_price_pass": bool(df["unit_price_ok"].all()),
            "url_pass": bool(df["url_ok"].all()),
            "all_inside_osm_land_pass": n_outside == 0,
            "district_match_pass": len(mismatch_df) == 0,
        },
    }

    with open(OUT_SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 90)
    print("4. SAVED AUDIT OUTPUTS")
    print("=" * 90)
    print(f"  [OK] {OUT_LOG_CSV} ({len(audit_log)} rows x {len(audit_log.columns)} cols)")
    print(f"  [OK] {OUT_SUMMARY_JSON}")
    print("=" * 90)
    print("[DONE] Task 2 complete.")


if __name__ == "__main__":
    main()
