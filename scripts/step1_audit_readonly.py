"""
Step 1 Read-Only Diagnostic Audit Script (v1.0.0 Baseline)
==========================================================
Strictly READ-ONLY on all raw/processed data, models, and rasters.
Writes outputs ONLY to:
  - private_report/audit_v1/step1_data_audit.xlsx
  - private_report/audit_v1/step1_summary.txt

Audits performed:
  1. Price & Listing Homogeneity Audit (imar_durumu/ilce stats, URL slug keywords, outliers + Top 15 OOF errors)
  2. Hidden / Near-Duplicate Audit (EPSG:32635 pairwise distance <50m & area<=10%, or same ilce+imar & area<=2% & price<=15%)
  3. Sea, Water & Boundary Forensic Audit (raster sampling, KDTree distance to nearest valid land pixel, A/B/C classification, coord precision & URL checks)
  4. v1.0.0 Feature & Leakage Audit (joblib model/ColumnTransformer inspection, enriched dataset columns audit, all GeoTIFF grid alignment)
"""

import os
import re
import json
import glob
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# =========================
# Paths (Read-Only Inputs)
# =========================
RAW_CSV = "data/raw/value_points.csv"
ENRICHED_CSV = "data/processed/regression_dataset_enriched.csv"
PUBLIC_CSV = "data/processed/public_listings.csv"
OOF_CSV = "data/processed/oof_predictions_private.csv"
MODEL_PATH = "models/best_model.joblib"
META_PATH = "models/model_metadata.json"
RASTERS_DIR = "data/rasters"

OUT_DIR = "private_report/audit_v1"
OUT_XLSX = os.path.join(OUT_DIR, "step1_data_audit.xlsx")
OUT_TXT = os.path.join(OUT_DIR, "step1_summary.txt")

os.makedirs(OUT_DIR, exist_ok=True)


# =========================
# Helper Functions
# =========================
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
        # Determine which is decimal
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


def normalize_turkish(text):
    """Lowercase and normalize Turkish characters to ASCII equivalents."""
    if pd.isna(text):
        return ""
    s = str(text)
    repl = {
        "İ": "i", "I": "i", "ı": "i",
        "Ç": "c", "ç": "c",
        "Ğ": "g", "ğ": "g",
        "Ö": "o", "ö": "o",
        "Ş": "s", "ş": "s",
        "Ü": "u", "ü": "u",
    }
    for k, v in repl.items():
        s = s.replace(k, v)
    return s.lower()


def count_decimals(val):
    """Count digits after decimal point in raw coordinate string."""
    if pd.isna(val):
        return 0
    s = str(val).strip()
    if "." not in s:
        return 0
    return len(s.split(".", 1)[1])


def modified_z_score(arr):
    """Compute Modified Z-Score = 0.6745 * (x - median) / MAD."""
    x = np.asarray(arr, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    if mad == 0 or np.isnan(mad):
        return np.zeros_like(x)
    return 0.6745 * (x - med) / mad


def group_stats_table(df, group_col):
    """Compute n, area_m2 (min, Q1, median, Q3, max), unit_tl_m2 (min, Q1, median, mean, IQR, max)."""
    rows = []
    groups = list(df.groupby(group_col, dropna=False))
    groups.sort(key=lambda kv: -len(kv[1]))

    def _calc(label, sub):
        a = sub["area_m2_num"].dropna()
        u = sub["unit_tl_m2_num"].dropna()
        q1_u, q3_u = (u.quantile(0.25), u.quantile(0.75)) if len(u) else (np.nan, np.nan)
        return {
            group_col: label,
            "n": int(len(sub)),
            "area_min": float(a.min()) if len(a) else np.nan,
            "area_Q1": float(a.quantile(0.25)) if len(a) else np.nan,
            "area_median": float(a.median()) if len(a) else np.nan,
            "area_Q3": float(a.quantile(0.75)) if len(a) else np.nan,
            "area_max": float(a.max()) if len(a) else np.nan,
            "unit_min": float(u.min()) if len(u) else np.nan,
            "unit_Q1": float(q1_u),
            "unit_median": float(u.median()) if len(u) else np.nan,
            "unit_mean": float(u.mean()) if len(u) else np.nan,
            "unit_IQR": float(q3_u - q1_u) if len(u) else np.nan,
            "unit_max": float(u.max()) if len(u) else np.nan,
        }

    for k, sub in groups:
        rows.append(_calc(str(k), sub))
    rows.append(_calc("OVERALL", df))
    return pd.DataFrame(rows)


def main():
    lines = []
    def log(msg=""):
        print(msg)
        lines.append(msg)

    log("=" * 80)
    log("YALOVA LAND VALUATION — STEP 1 READ-ONLY DIAGNOSTIC AUDIT (v1.0.0 BASELINE)")
    log(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 80)

    # -------------------------
    # Load Core Datasets
    # -------------------------
    raw_df = pd.read_csv(RAW_CSV, dtype=str)
    enriched_df = pd.read_csv(ENRICHED_CSV)
    public_df = pd.read_csv(PUBLIC_CSV)
    oof_df = pd.read_csv(OOF_CSV)

    log(f"\n[DATA OVERVIEW]")
    log(f"  raw value_points.csv              : {raw_df.shape[0]} rows x {raw_df.shape[1]} cols")
    log(f"  regression_dataset_enriched.csv   : {enriched_df.shape[0]} rows x {enriched_df.shape[1]} cols")
    log(f"  public_listings.csv               : {public_df.shape[0]} rows x {public_df.shape[1]} cols")
    log(f"  oof_predictions_private.csv       : {oof_df.shape[0]} rows x {oof_df.shape[1]} cols")

    # Parse numeric columns cleanly from raw_df while preserving raw strings
    df = raw_df.copy()
    df["row_idx"] = np.arange(len(df))
    df["ilan_no_str"] = df["ilan_no"].astype(str).str.strip()
    df["area_m2_num"] = df["area_m2"].apply(parse_tr_ar_number)
    df["price_tl_num"] = df["price_tl"].apply(parse_tr_ar_number)
    df["unit_tl_m2_num"] = df["unit_tl_m2"].apply(parse_tr_ar_number)
    df["lat_num"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["lon_num"] = pd.to_numeric(df["longitude"], errors="coerce")

    # Project WGS84 -> EPSG:32635
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32635", always_xy=True)
    xs, ys = transformer.transform(df["lon_num"].values, df["lat_num"].values)
    df["x_32635"] = xs
    df["y_32635"] = ys

    # Join OOF predictions & rank top 15 absolute errors
    oof_df["ilan_no_str"] = oof_df["ilan_no"].astype(str).str.strip()
    oof_sorted = oof_df.sort_values("abs_err_tl_m2", ascending=False).reset_index(drop=True)
    oof_sorted["oof_err_rank"] = np.arange(1, len(oof_sorted) + 1)
    oof_sorted["in_top15_oof_err"] = oof_sorted["oof_err_rank"] <= 15

    df = df.merge(
        oof_sorted[["ilan_no_str", "pred_tl_m2", "abs_err_tl_m2", "pct_err", "spatial_block", "oof_err_rank", "in_top15_oof_err"]],
        on="ilan_no_str",
        how="left",
    )

    # =========================================================================
    # AUDIT 1: PRICE & LISTING HOMOGENEITY AUDIT
    # =========================================================================
    log("\n" + "=" * 80)
    log("AUDIT 1: PRICE & LISTING HOMOGENEITY AUDIT")
    log("=" * 80)

    stats_imar = group_stats_table(df, "imar_durumu")
    stats_ilce = group_stats_table(df, "ilce")

    log("\n--- 1A. Statistics by imar_durumu ---")
    log(stats_imar.to_string(index=False, float_format=lambda x: f"{x:,.1f}"))

    log("\n--- 1B. Statistics by ilce ---")
    log(stats_ilce.to_string(index=False, float_format=lambda x: f"{x:,.1f}"))

    # 1C. URL Slug Keyword Audit
    keywords = [
        "daire", "villa", "ev", "bina", "dublex", "dubleks", "ciftlik",
        "prefabrik", "konteyner", "bungalov", "pesinat", "taksit",
        "hisse", "hisseli", "kat-karsiligi", "getirili", "kiralik",
        "devren", "depo", "fabrika", "otel", "pansiyon", "yapi",
        "ruhsat", "insaat",
    ]
    # Short/ambiguous words where broad substring creates false positives (e.g. 'ciftlik' in 'ciftlikkoy', 'ev' in 'devren'/'cevre')
    strict_only_kws = {"ev", "ciftlik", "bina", "depo", "otel"}

    exact_matches_list = []
    broad_matches_list = []
    for u in df["url"]:
        norm_u = normalize_turkish(u)
        # Extract slug part after /ilan/ if present
        slug = norm_u.split("/ilan/", 1)[1] if "/ilan/" in norm_u else norm_u
        # Remove trailing /detay
        slug = re.sub(r"/detay$", "", slug)

        exact_hits = []
        broad_hits = []
        for kw in keywords:
            pat_exact = rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])"
            if re.search(pat_exact, slug):
                exact_hits.append(kw)
                broad_hits.append(kw)
            else:
                if kw == "ciftlik":
                    # Match ciftlik* EXCEPT ciftlikkoy / ciftlikoy
                    cleaned = re.sub(r"ciftlikk?oy[a-z]*", "", slug)
                    if "ciftlik" in cleaned:
                        broad_hits.append(f"{kw}*")
                elif kw in strict_only_kws:
                    # e.g., ev -> match 'evi', 'evli', 'evlik' only at word start
                    pat_prefix = rf"(?<![a-z0-9]){re.escape(kw)}(?:i|li|lik|ler|leri)?(?![a-z0-9])"
                    if re.search(pat_prefix, slug):
                        broad_hits.append(f"{kw}*")
                else:
                    if kw in slug:
                        broad_hits.append(f"{kw}*")
        exact_matches_list.append(", ".join(exact_hits))
        broad_matches_list.append(", ".join(broad_hits))

    df["url_kw_exact"] = exact_matches_list
    df["url_kw_broad"] = broad_matches_list
    df["has_url_kw_flag"] = (df["url_kw_exact"] != "") | (df["url_kw_broad"] != "")

    url_flagged_df = df[df["has_url_kw_flag"]].copy()
    url_flagged_out = url_flagged_df[[
        "ilan_no_str", "ilce", "imar_durumu", "tapu_durumu", "kimden",
        "area_m2_num", "price_tl_num", "unit_tl_m2_num",
        "url_kw_exact", "url_kw_broad", "in_top15_oof_err", "oof_err_rank", "url"
    ]].sort_values(["in_top15_oof_err", "unit_tl_m2_num"], ascending=[False, False])

    # Keyword frequency summary
    kw_counts_exact = {}
    kw_counts_broad = {}
    for s in df["url_kw_exact"]:
        for k in [x.strip() for x in s.split(",") if x.strip()]:
            kw_counts_exact[k] = kw_counts_exact.get(k, 0) + 1
    for s in df["url_kw_broad"]:
        for k in [x.strip().rstrip("*") for x in s.split(",") if x.strip()]:
            kw_counts_broad[k] = kw_counts_broad.get(k, 0) + 1

    log(f"\n--- 1C. URL Slug Keyword Audit (303 listings) ---")
    log(f"  Listings flagged (exact token match): {(df['url_kw_exact'] != '').sum()}")
    log(f"  Listings flagged (broad/stem match) : {len(url_flagged_df)}")
    log(f"  Exact keyword counts : {dict(sorted(kw_counts_exact.items(), key=lambda kv: -kv[1]))}")
    log(f"  Broad keyword counts : {dict(sorted(kw_counts_broad.items(), key=lambda kv: -kv[1]))}")

    # 1D. Outlier Detection (IQR on log1p + Modified Z-Score > 3.5)
    df["log_unit"] = np.log1p(df["unit_tl_m2_num"])
    df["log_area"] = np.log1p(df["area_m2_num"])

    q1_lu, q3_lu = df["log_unit"].quantile(0.25), df["log_unit"].quantile(0.75)
    iqr_lu = q3_lu - q1_lu
    lu_low, lu_high = q1_lu - 1.5 * iqr_lu, q3_lu + 1.5 * iqr_lu

    q1_la, q3_la = df["log_area"].quantile(0.25), df["log_area"].quantile(0.75)
    iqr_la = q3_la - q1_la
    la_low, la_high = q1_la - 1.5 * iqr_la, q3_la + 1.5 * iqr_la

    df["unit_iqr_log_outlier"] = (df["log_unit"] < lu_low) | (df["log_unit"] > lu_high)
    df["area_iqr_log_outlier"] = (df["log_area"] < la_low) | (df["log_area"] > la_high)

    df["unit_modz_log"] = modified_z_score(df["log_unit"])
    df["unit_modz_raw"] = modified_z_score(df["unit_tl_m2_num"])
    df["area_modz_log"] = modified_z_score(df["log_area"])
    df["area_modz_raw"] = modified_z_score(df["area_m2_num"])

    df["unit_modz_log_outlier"] = df["unit_modz_log"].abs() > 3.5
    df["unit_modz_raw_outlier"] = df["unit_modz_raw"].abs() > 3.5
    df["area_modz_log_outlier"] = df["area_modz_log"].abs() > 3.5
    df["area_modz_raw_outlier"] = df["area_modz_raw"].abs() > 3.5

    any_outlier_mask = (
        df["unit_iqr_log_outlier"] | df["area_iqr_log_outlier"] |
        df["unit_modz_log_outlier"] | df["unit_modz_raw_outlier"] |
        df["area_modz_log_outlier"] | df["area_modz_raw_outlier"] |
        df["in_top15_oof_err"].fillna(False)
    )
    outliers_out = df[any_outlier_mask][[
        "ilan_no_str", "ilce", "imar_durumu", "area_m2_num", "price_tl_num", "unit_tl_m2_num",
        "pred_tl_m2", "abs_err_tl_m2", "pct_err", "oof_err_rank", "in_top15_oof_err",
        "unit_iqr_log_outlier", "unit_modz_log", "unit_modz_log_outlier", "unit_modz_raw", "unit_modz_raw_outlier",
        "area_iqr_log_outlier", "area_modz_log", "area_modz_log_outlier", "area_modz_raw", "area_modz_raw_outlier",
        "url_kw_broad", "url"
    ]].sort_values("abs_err_tl_m2", ascending=False)

    log(f"\n--- 1D. Outlier Detection Summary ---")
    log(f"  log1p(unit_tl_m2) 1.5*IQR bounds: [{np.expm1(lu_low):,.1f}, {np.expm1(lu_high):,.1f}] TL/m2 -> {df['unit_iqr_log_outlier'].sum()} outliers")
    log(f"  log1p(unit_tl_m2) |ModZ| > 3.5  : {df['unit_modz_log_outlier'].sum()} outliers")
    log(f"  raw unit_tl_m2    |ModZ| > 3.5  : {df['unit_modz_raw_outlier'].sum()} outliers")
    log(f"  log1p(area_m2)    1.5*IQR bounds: [{np.expm1(la_low):,.1f}, {np.expm1(la_high):,.1f}] m2 -> {df['area_iqr_log_outlier'].sum()} outliers")
    log(f"  log1p(area_m2)    |ModZ| > 3.5  : {df['area_modz_log_outlier'].sum()} outliers")
    log(f"  raw area_m2       |ModZ| > 3.5  : {df['area_modz_raw_outlier'].sum()} outliers")
    log(f"  Top 15 OOF error rows:")
    top15_view = df[df["in_top15_oof_err"] == True].sort_values("oof_err_rank")[[
        "oof_err_rank", "ilan_no_str", "ilce", "imar_durumu", "area_m2_num",
        "unit_tl_m2_num", "pred_tl_m2", "abs_err_tl_m2", "unit_iqr_log_outlier", "unit_modz_raw_outlier", "url_kw_broad"
    ]]
    log(top15_view.to_string(index=False))

    # =========================================================================
    # AUDIT 2: HIDDEN / NEAR-DUPLICATE AUDIT
    # =========================================================================
    log("\n" + "=" * 80)
    log("AUDIT 2: HIDDEN / NEAR-DUPLICATE AUDIT (EPSG:32635)")
    log("=" * 80)

    coords_xy = df[["x_32635", "y_32635"]].values
    dist_matrix = squareform(pdist(coords_xy, metric="euclidean"))

    dup_rows = []
    n = len(df)
    ilces = df["ilce"].astype(str).str.strip().values
    imars = df["imar_durumu"].astype(str).str.strip().values
    areas = df["area_m2_num"].values
    prices = df["price_tl_num"].values
    units = df["unit_tl_m2_num"].values
    ilans = df["ilan_no_str"].values
    kimdens = df["kimden"].astype(str).str.strip().values
    urls = df["url"].astype(str).values

    for i in range(n):
        for j in range(i + 1, n):
            d_m = float(dist_matrix[i, j])
            a_max = max(areas[i], areas[j])
            p_max = max(prices[i], prices[j])
            area_diff_pct = (abs(areas[i] - areas[j]) / a_max * 100.0) if a_max > 0 else np.nan
            price_diff_pct = (abs(prices[i] - prices[j]) / p_max * 100.0) if p_max > 0 else np.nan

            cond1 = (d_m < 50.0) and (area_diff_pct <= 10.0)
            cond2 = (ilces[i] == ilces[j]) and (imars[i] == imars[j]) and (area_diff_pct <= 2.0) and (price_diff_pct <= 15.0)

            if cond1 or cond2:
                rules = []
                if cond1:
                    rules.append("R1_Dist<50m_Area<=10%")
                if cond2:
                    rules.append("R2_SameIlceImar_Area<=2%_Price<=15%")
                dup_rows.append({
                    "ilan_1": ilans[i],
                    "ilan_2": ilans[j],
                    "ilce_1": ilces[i],
                    "ilce_2": ilces[j],
                    "imar_1": imars[i],
                    "imar_2": imars[j],
                    "area_1": areas[i],
                    "area_2": areas[j],
                    "area_diff_pct": round(area_diff_pct, 2),
                    "price_1": prices[i],
                    "price_2": prices[j],
                    "price_diff_pct": round(price_diff_pct, 2),
                    "unit_1": units[i],
                    "unit_2": units[j],
                    "dist_m": round(d_m, 2),
                    "same_coord_0m": d_m < 0.01,
                    "kimden_1": kimdens[i],
                    "kimden_2": kimdens[j],
                    "match_rule": " + ".join(rules),
                    "url_1": urls[i],
                    "url_2": urls[j],
                })

    dup_df = pd.DataFrame(dup_rows)
    if len(dup_df) > 0:
        dup_df = dup_df.sort_values(["dist_m", "area_diff_pct"]).reset_index(drop=True)
        unique_ilans_in_dups = set(dup_df["ilan_1"]).union(set(dup_df["ilan_2"]))
    else:
        unique_ilans_in_dups = set()

    # Also check exact 0m coordinate pairs regardless of area
    exact_0m_pairs = int(np.sum(np.triu(dist_matrix < 0.01, k=1)))

    log(f"  Total suspected near-duplicate pairs : {len(dup_df)}")
    log(f"  Unique listings involved             : {len(unique_ilans_in_dups)}")
    log(f"  Pairs with identical coords (0 m)    : {int(dup_df['same_coord_0m'].sum()) if len(dup_df) else 0} (all 0m pairs regardless of area: {exact_0m_pairs})")
    if len(dup_df) > 0:
        log("\n  Suspected pairs by ilce_1:")
        log(dup_df.groupby("ilce_1").size().sort_values(ascending=False).to_string())
        log("\n  Suspected pairs by match_rule:")
        log(dup_df.groupby("match_rule").size().to_string())
        termal_dups = dup_df[(dup_df["ilce_1"] == "Termal") | (dup_df["ilce_2"] == "Termal")]
        log(f"\n  Termal suspected pairs ({len(termal_dups)}):")
        if len(termal_dups) > 0:
            log(termal_dups[["ilan_1", "ilan_2", "imar_1", "area_1", "area_2", "price_1", "price_2", "dist_m", "match_rule"]].to_string(index=False))

    # =========================================================================
    # AUDIT 3: SEA, WATER & BOUNDARY FORENSIC AUDIT
    # =========================================================================
    log("\n" + "=" * 80)
    log("AUDIT 3: SEA, WATER & BOUNDARY FORENSIC AUDIT")
    log("=" * 80)

    target_rasters = {
        "r_ndvi": "yalova_ndvi_30m.tif",
        "r_mndwi": "yalova_mndwi_30m.tif",
        "r_landcover": "yalova_landcover_30m.tif",
        "r_elevation": "yalova_elevation_30m.tif",
        "r_dist_coast": "yalova_dist_coast_30m.tif",
    }

    sample_coords = list(zip(df["x_32635"].values, df["y_32635"].values))
    for col_key, fname in target_rasters.items():
        fpath = os.path.join(RASTERS_DIR, fname)
        with rasterio.open(fpath) as src:
            b = src.bounds
            nodata = src.nodata
            if col_key == "r_ndvi":
                df["inside_ndvi_bounds"] = [
                    (b.left <= x <= b.right) and (b.bottom <= y <= b.top)
                    for x, y in sample_coords
                ]
            vals = []
            for (x, y), v in zip(sample_coords, src.sample(sample_coords)):
                in_b = (b.left <= x <= b.right) and (b.bottom <= y <= b.top)
                if not in_b:
                    vals.append(np.nan)
                    continue
                val = float(v[0])
                if not np.isfinite(val):
                    vals.append(np.nan)
                elif nodata is not None and not np.isnan(nodata) and np.isclose(val, nodata):
                    vals.append(np.nan)
                else:
                    vals.append(val)
            df[col_key] = vals

    # Build KDTree of all valid land pixels (Non-NaN NDVI & landcover != 80)
    ndvi_path = os.path.join(RASTERS_DIR, "yalova_ndvi_30m.tif")
    lc_path = os.path.join(RASTERS_DIR, "yalova_landcover_30m.tif")
    with rasterio.open(ndvi_path) as src_ndvi, rasterio.open(lc_path) as src_lc:
        ndvi_arr = src_ndvi.read(1).astype(np.float32)
        ndvi_nodata = src_ndvi.nodata
        if ndvi_nodata is not None and not np.isnan(ndvi_nodata):
            ndvi_arr[np.isclose(ndvi_arr, ndvi_nodata)] = np.nan

        lc_arr = src_lc.read(1).astype(np.float32)
        lc_nodata = src_lc.nodata
        if lc_nodata is not None and not np.isnan(lc_nodata):
            lc_arr[np.isclose(lc_arr, lc_nodata)] = np.nan

        valid_land_mask = np.isfinite(ndvi_arr) & np.isfinite(lc_arr) & (np.round(lc_arr) != 80)
        rows_idx, cols_idx = np.where(valid_land_mask)
        # Pixel center coordinates using affine transform
        t = src_ndvi.transform
        land_xs = t.c + (cols_idx + 0.5) * t.a + (rows_idx + 0.5) * t.b
        land_ys = t.f + (cols_idx + 0.5) * t.d + (rows_idx + 0.5) * t.e
        land_tree = cKDTree(np.column_stack([land_xs, land_ys]))

    # Flag points needing forensic inspection
    is_any_nan = df[["r_ndvi", "r_mndwi", "r_landcover", "r_elevation", "r_dist_coast"]].isna().any(axis=1)
    is_water_lc = df["r_landcover"].round() == 80
    is_high_mndwi = df["r_mndwi"] > 0.1
    is_low_elev = df["r_elevation"] <= 0
    sea_flag_mask = is_any_nan | is_water_lc | is_high_mndwi | is_low_elev

    dists_land, _ = land_tree.query(df[["x_32635", "y_32635"]].values, k=1)
    df["dist_to_valid_land_m"] = np.round(dists_land, 2)

    classes = []
    reasons = []
    for idx in range(len(df)):
        r = []
        if is_any_nan.iloc[idx]:
            r.append("Raster_NaN")
        if is_water_lc.iloc[idx]:
            r.append("LandCover_80_Water")
        if is_high_mndwi.iloc[idx]:
            r.append("MNDWI>0.1")
        if is_low_elev.iloc[idx]:
            r.append("Elev<=0")

        if not r:
            classes.append("OK_Valid_Land")
            reasons.append("")
        else:
            reasons.append(" | ".join(r))
            if pd.isna(df["r_ndvi"].iloc[idx]) or pd.isna(df["r_landcover"].iloc[idx]):
                if df["dist_to_valid_land_m"].iloc[idx] > 500.0:
                    classes.append("A_Severe_Sea_or_Wrong_Coord")
                else:
                    classes.append("B_Coastal_Mask_Edge")
            else:
                classes.append("C_Inside_Raster_Water_Pixel")

    df["spatial_audit_class"] = classes
    df["spatial_audit_reason"] = reasons

    sea_audit_df = df[sea_flag_mask][[
        "ilan_no_str", "ilce", "imar_durumu", "area_m2_num", "unit_tl_m2_num",
        "lat_num", "lon_num", "x_32635", "y_32635", "inside_ndvi_bounds",
        "r_ndvi", "r_mndwi", "r_landcover", "r_elevation", "r_dist_coast",
        "dist_to_valid_land_m", "spatial_audit_class", "spatial_audit_reason", "url"
    ]].sort_values(["spatial_audit_class", "dist_to_valid_land_m"], ascending=[True, False])

    log(f"  Total flagged sea/water/boundary points : {len(sea_audit_df)} / {len(df)}")
    log("\n  Breakdown by classification:")
    log(df["spatial_audit_class"].value_counts().to_string())
    if len(sea_audit_df) > 0:
        log("\n  Detailed flagged points:")
        log(sea_audit_df[[
            "ilan_no_str", "ilce", "lat_num", "lon_num", "r_ndvi", "r_mndwi",
            "r_landcover", "r_elevation", "dist_to_valid_land_m", "spatial_audit_class", "spatial_audit_reason"
        ]].to_string(index=False))

    # Coordinate precision, swapped coords, and URL protocol audit
    df["lat_decimals"] = df["latitude"].apply(count_decimals)
    df["lon_decimals"] = df["longitude"].apply(count_decimals)
    df["low_coord_precision"] = (df["lat_decimals"] < 4) | (df["lon_decimals"] < 4)
    df["swapped_or_oob_coord"] = (
        (df["lat_num"] < 40.3) | (df["lat_num"] > 40.85) |
        (df["lon_num"] < 28.7) | (df["lon_num"] > 29.7)
    )
    df["url_missing_https"] = ~df["url"].fillna("").astype(str).str.strip().str.startswith("https://")

    coord_url_issues = df[
        df["low_coord_precision"] | df["swapped_or_oob_coord"] | df["url_missing_https"]
    ][[
        "ilan_no_str", "ilce", "latitude", "longitude", "lat_decimals", "lon_decimals",
        "low_coord_precision", "swapped_or_oob_coord", "url_missing_https", "url"
    ]]

    log(f"\n--- 3B. Coordinate Precision, Swapped Coords & URL Protocol Audit ---")
    log(f"  Swapped / Out-of-Yalova-bbox coords : {int(df['swapped_or_oob_coord'].sum())}")
    log(f"  Low decimal precision (<4 decimals) : {int(df['low_coord_precision'].sum())}")
    log(f"  URLs missing 'https://'             : {int(df['url_missing_https'].sum())}")
    if len(coord_url_issues) > 0:
        log(coord_url_issues.to_string(index=False))

    # =========================================================================
    # AUDIT 4: v1.0.0 FEATURE & LEAKAGE AUDIT
    # =========================================================================
    log("\n" + "=" * 80)
    log("AUDIT 4: v1.0.0 FEATURE, LEAKAGE & RASTER GRID AUDIT")
    log("=" * 80)

    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    model = joblib.load(MODEL_PATH)

    feature_names_in = list(getattr(model, "feature_names_in_", []))
    prep = None
    if hasattr(model, "named_steps"):
        for step_name, step_obj in model.named_steps.items():
            if hasattr(step_obj, "transformers_"):
                prep = step_obj
                break

    ct_rows = []
    ct_all_cols = []
    if prep is not None:
        for t_name, t_obj, t_cols in prep.transformers_:
            if t_name == "remainder" and t_obj == "drop":
                continue
            cols_list = list(t_cols) if not isinstance(t_cols, str) else [t_cols]
            for c in cols_list:
                ct_all_cols.append(c)
                ct_rows.append({
                    "transformer": t_name,
                    "column": c,
                    "in_metadata_feature_cols": c in meta.get("feature_cols", []),
                    "in_feature_names_in": c in feature_names_in,
                })

    model_feat_df = pd.DataFrame(ct_rows)
    kimden_in_model = ("kimden" in feature_names_in) or ("kimden" in ct_all_cols)
    kimden_in_meta = "kimden" in meta.get("feature_cols", [])

    log(f"  Model type                   : {type(model).__name__}")
    log(f"  Metadata best_model          : {meta.get('best_model')} ({meta.get('feature_mode')})")
    log(f"  len(feature_names_in_)       : {len(feature_names_in)}")
    log(f"  len(ColumnTransformer cols)  : {len(ct_all_cols)}")
    log(f"  len(metadata.feature_cols)   : {len(meta.get('feature_cols', []))}")
    log(f"  OFFICIALLY IS 'kimden' IN PUBLISHED MODEL? -> {kimden_in_model} (in metadata: {kimden_in_meta})")
    log(f"\n  Literal feature_names_in_ ({len(feature_names_in)}):")
    log("    " + ", ".join(feature_names_in))
    if prep is not None:
        for t_name, t_obj, t_cols in prep.transformers_:
            if t_name == "remainder" and t_obj == "drop":
                continue
            log(f"  ColumnTransformer['{t_name}'] ({len(t_cols)} cols): {list(t_cols)}")

    # 4B. Enriched Dataset Columns Audit (all columns, flagging which are in the 39 model features)
    meta_feat_set = set(meta.get("feature_cols", []))
    col_audit_rows = []
    for col in enriched_df.columns:
        s = enriched_df[col]
        nan_cnt = int(s.isna().sum())
        nan_pct = round(nan_cnt / len(enriched_df) * 100.0, 2)
        n_uniq = int(s.nunique(dropna=True))
        is_num = pd.api.types.is_numeric_dtype(s)
        if is_num:
            valid = s.dropna()
            c_min = float(valid.min()) if len(valid) else np.nan
            c_med = float(valid.median()) if len(valid) else np.nan
            c_max = float(valid.max()) if len(valid) else np.nan
            zero_cnt = int((valid == 0).sum())
            zero_pct = round(zero_cnt / len(enriched_df) * 100.0, 2)
        else:
            c_min = np.nan
            c_med = np.nan
            c_max = np.nan
            zero_cnt = int((s.astype(str).str.strip() == "0").sum())
            zero_pct = round(zero_cnt / len(enriched_df) * 100.0, 2)

        col_audit_rows.append({
            "column": col,
            "dtype": str(s.dtype),
            "in_model_39_features": col in meta_feat_set,
            "nan_count": nan_cnt,
            "nan_pct": nan_pct,
            "min": c_min,
            "median": c_med,
            "max": c_max,
            "zero_count": zero_cnt,
            "zero_pct": zero_pct,
            "n_unique": n_uniq,
        })

    enriched_cols_df = pd.DataFrame(col_audit_rows)
    log(f"\n--- 4B. Enriched Dataset Columns Audit ({len(enriched_cols_df)} total cols; {int(enriched_cols_df['in_model_39_features'].sum())} in model) ---")
    log(enriched_cols_df.to_string(index=False))

    # 4C. All GeoTIFF Rasters Grid Alignment Audit
    tif_files = sorted(glob.glob(os.path.join(RASTERS_DIR, "*.tif")))
    ref_shape = None
    ref_transform = None
    ref_crs = None
    with rasterio.open(ndvi_path) as ref:
        ref_shape = (ref.height, ref.width)
        ref_transform = ref.transform
        ref_crs = str(ref.crs)

    raster_rows = []
    for tif in tif_files:
        fname = os.path.basename(tif)
        with rasterio.open(tif) as src:
            arr = src.read(1)
            nodata = src.nodata
            if np.issubdtype(arr.dtype, np.floating):
                valid = np.isfinite(arr)
                if nodata is not None and not np.isnan(nodata):
                    valid &= ~np.isclose(arr, nodata)
            else:
                valid = np.ones_like(arr, dtype=bool)
                if nodata is not None:
                    valid &= (arr != nodata)

            total_px = int(arr.size)
            valid_px = int(valid.sum())
            aligned = (
                (src.height, src.width) == ref_shape
                and str(src.crs) == ref_crs
                and np.allclose(tuple(src.transform)[:6], tuple(ref_transform)[:6], atol=1e-4)
            )
            raster_rows.append({
                "filename": fname,
                "crs": str(src.crs),
                "width": src.width,
                "height": src.height,
                "dims": f"{src.width}x{src.height}",
                "pixel_size_x": round(abs(src.transform.a), 4),
                "pixel_size_y": round(abs(src.transform.e), 4),
                "dtype": str(src.dtypes[0]),
                "nodata": str(nodata),
                "total_pixels": total_px,
                "valid_pixels": valid_px,
                "valid_pct": round(valid_px / total_px * 100.0, 2),
                "grid_aligned_with_ndvi": aligned,
            })

    raster_audit_df = pd.DataFrame(raster_rows)
    log(f"\n--- 4C. GeoTIFF Rasters Grid Alignment Audit ({len(raster_audit_df)} files) ---")
    log(raster_audit_df[[
        "filename", "crs", "dims", "pixel_size_x", "dtype", "nodata", "valid_pixels", "valid_pct", "grid_aligned_with_ndvi"
    ]].to_string(index=False))

    # =========================================================================
    # Save Outputs (Excel + Text Summary)
    # =========================================================================
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        stats_imar.to_excel(writer, sheet_name="Stats_By_Imar", index=False)
        stats_ilce.to_excel(writer, sheet_name="Stats_By_Ilce", index=False)
        url_flagged_out.to_excel(writer, sheet_name="URL_Keyword_Flags", index=False)
        outliers_out.to_excel(writer, sheet_name="Outliers_Audit", index=False)
        dup_df.to_excel(writer, sheet_name="Hidden_Duplicates", index=False)
        sea_audit_df.to_excel(writer, sheet_name="Sea_Water_Boundary", index=False)
        coord_url_issues.to_excel(writer, sheet_name="Coord_URL_Issues", index=False)
        model_feat_df.to_excel(writer, sheet_name="Model_Features_v1", index=False)
        enriched_cols_df.to_excel(writer, sheet_name="Enriched_Cols_Audit", index=False)
        raster_audit_df.to_excel(writer, sheet_name="Raster_Grid_Audit", index=False)

        # Auto-fit column widths nicely
        for sheet_name, ws in writer.sheets.items():
            ws.freeze_panes = "A2"
            for col_cells in ws.columns:
                max_len = 0
                col_letter = col_cells[0].column_letter
                for cell in col_cells:
                    val_str = "" if cell.value is None else str(cell.value)
                    if len(val_str) > max_len:
                        max_len = len(val_str)
                ws.column_dimensions[col_letter].width = min(max(max_len + 2, 10), 55)

    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    log("\n" + "=" * 80)
    log(f"[DONE] Saved Excel workbook : {OUT_XLSX}")
    log(f"[DONE] Saved text summary   : {OUT_TXT}")
    log("=" * 80)


if __name__ == "__main__":
    main()
