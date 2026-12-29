"""Strictly read-only pre-Phase-4 diagnostic sanity check for Yalova Land Valuation v2.0.0.

Performs 3 fast checks without modifying any existing model, data, or output artifacts:
  1. Exact linear-scale & log-scale OOF metrics (v2.0.0 vs frozen v1.0.0 n=302 baseline).
  2. Unseen landcover codes in data/rasters_v2/*landcover*30m.tif vs training data,
     probing best_model_v2.joblib and cqr_uncertainty_v2.joblib across every raster code.
  3. Consistency between point predictions (CatBoost_Default) and CQR intervals (LightGBM CQR)
     for both (a) P1 OOF predictions and (b) full-fit deployment bundles on n=302 rows.

Saves a privacy-safe JSON summary to outputs/v2/phase3_sanity_check_v2.json.
"""

from __future__ import annotations

import glob
import json
import os
import sys
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
import rasterio
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Paths
OOF_PUB_CSV = os.path.join(ROOT_DIR, "outputs", "v2", "oof_predictions_public_v2.csv")
REG_CSV = os.path.join(ROOT_DIR, "data", "processed", "regression_dataset_v2.csv")
RASTERS_V2_DIR = os.path.join(ROOT_DIR, "data", "rasters_v2")
METADATA_JSON = os.path.join(ROOT_DIR, "models", "v2", "model_metadata_v2.json")
BEST_MODEL_PATH = os.path.join(ROOT_DIR, "models", "v2", "best_model_v2.joblib")
CQR_BUNDLE_PATH = os.path.join(ROOT_DIR, "models", "v2", "cqr_uncertainty_v2.joblib")
OUT_JSON = os.path.join(ROOT_DIR, "outputs", "v2", "phase3_sanity_check_v2.json")

# Frozen v1.0.0 baseline (n=302 excl. 20 m2 anomaly)
V1_BASELINE: dict[str, float | None] = {
    "R2_log": 0.6265,
    "RMSE_log": None,
    "R2_TL": 0.3402,
    "RMSE_TL": 5562.0,
    "MAE_TL": 3625.9,
    "MedAE_TL": None,
    "MAPE_pct": 50.64,
    "WAPE_pct": None,
}

FORBIDDEN_PRIVATE_KEYS = ["ilan_no", "url", "kimden", "price_tl", "latitude", "longitude"]


def log_to_tl(pred_log: np.ndarray, smear: float = 1.0) -> np.ndarray:
    return np.maximum(np.expm1(np.clip(pred_log, -5.0, 15.0)) * smear, 1.0)


def fmt_code(val: float) -> str:
    if np.isclose(val, round(val), atol=1e-6):
        return str(int(round(val)))
    return str(val)


def run_check1(oof_df: pd.DataFrame, meta: dict[str, Any]) -> dict[str, Any]:
    y_log = oof_df["y_log"].to_numpy(dtype=np.float64)
    p_log = oof_df["pred_log"].to_numpy(dtype=np.float64)
    y_tl = oof_df["y_tl"].to_numpy(dtype=np.float64)
    p_tl = oof_df["pred_tl"].to_numpy(dtype=np.float64)

    abs_err_tl = np.abs(y_tl - p_tl)
    v2_metrics = {
        "R2_log": float(r2_score(y_log, p_log)),
        "RMSE_log": float(root_mean_squared_error(y_log, p_log)),
        "R2_TL": float(r2_score(y_tl, p_tl)),
        "RMSE_TL": float(root_mean_squared_error(y_tl, p_tl)),
        "MAE_TL": float(mean_absolute_error(y_tl, p_tl)),
        "MedAE_TL": float(np.median(abs_err_tl)),
        "MAPE_pct": float(np.mean(abs_err_tl / np.maximum(y_tl, 1e-6)) * 100.0),
        "WAPE_pct": float(np.sum(abs_err_tl) / np.sum(y_tl) * 100.0),
    }

    # Compare against metadata P1 values (sanity verification)
    meta_p1 = meta["winner_metrics_all_protocols"]["P1"]
    meta_diffs = {
        "R2_log_diff": abs(v2_metrics["R2_log"] - float(meta_p1["R2_log"])),
        "RMSE_log_diff": abs(v2_metrics["RMSE_log"] - float(meta_p1["RMSE_log"])),
        "R2_TL_diff": abs(v2_metrics["R2_TL"] - float(meta_p1["R2_TL"])),
        "RMSE_TL_diff": abs(v2_metrics["RMSE_TL"] - float(meta_p1["RMSE_TL"])),
        "MAE_TL_diff": abs(v2_metrics["MAE_TL"] - float(meta_p1["MAE_TL"])),
        "MedAE_TL_diff": abs(v2_metrics["MedAE_TL"] - float(meta_p1["MedAE_TL"])),
        "MAPE_pct_diff": abs(v2_metrics["MAPE_pct"] - float(meta_p1["MAPE_pct"])),
    }

    print("=" * 96)
    print("CHECK 1 — EXACT LINEAR-SCALE OOF METRICS (v2.0.0 CatBoost_Default vs v1.0.0 n=302 Fair Baseline)")
    print("=" * 96)
    metric_specs = [
        ("R2_log", "R2_log", "{:.4f}", "{:+.4f}"),
        ("RMSE_log", "RMSE_log", "{:.4f}", "{:+.4f}"),
        ("R2_TL", "R2_TL", "{:.4f}", "{:+.4f}"),
        ("RMSE_TL", "RMSE_TL (TL/m2)", "{:,.1f}", "{:+,.1f}"),
        ("MAE_TL", "MAE_TL (TL/m2)", "{:,.1f}", "{:+,.1f}"),
        ("MedAE_TL", "MedAE_TL (TL/m2)", "{:,.1f}", "{:+,.1f}"),
        ("MAPE_pct", "MAPE (%)", "{:.2f}%", "{:+.2f} pp"),
        ("WAPE_pct", "WAPE (%)", "{:.2f}%", "{:+.2f} pp"),
    ]

    header = f"{'Metric':<20} | {'v1.0.0 (n=302)':>15} | {'v2.0.0 (n=302)':>15} | {'Delta (v2-v1)':>15} | {'Rel. Change':>12}"
    print(header)
    print("-" * len(header))

    comparison_rows = []
    for key, label, val_fmt, delta_fmt in metric_specs:
        v1 = V1_BASELINE[key]
        v2 = v2_metrics[key]
        if v1 is None:
            v1_str = "N/A"
            delta_str = "N/A"
            rel_str = "N/A"
            delta_val = None
            rel_pct = None
        else:
            v1_str = val_fmt.format(v1)
            delta_val = v2 - v1
            delta_str = delta_fmt.format(delta_val)
            rel_pct = (delta_val / abs(v1)) * 100.0 if v1 != 0 else None
            rel_str = f"{rel_pct:+.1f}%" if rel_pct is not None else "N/A"
        v2_str = val_fmt.format(v2)
        print(f"{label:<20} | {v1_str:>15} | {v2_str:>15} | {delta_str:>15} | {rel_str:>12}")
        comparison_rows.append(
            {
                "metric": key,
                "v1_0_0_n302": None if v1 is None else round(v1, 4),
                "v2_0_0_n302": round(v2, 4),
                "delta_v2_minus_v1": None if delta_val is None else round(delta_val, 4),
                "relative_change_pct": None if rel_pct is None else round(rel_pct, 2),
            }
        )

    print("\nCross-check vs models/v2/model_metadata_v2.json (P1 rounded CSV rounding differences expected):")
    print(
        f"  |dR2_log|={meta_diffs['R2_log_diff']:.6f} | |dRMSE_log|={meta_diffs['RMSE_log_diff']:.6f} | "
        f"|dMAE_TL|={meta_diffs['MAE_TL_diff']:.4f} TL | |dRMSE_TL|={meta_diffs['RMSE_TL_diff']:.4f} TL | "
        f"|dMAPE|={meta_diffs['MAPE_pct_diff']:.4f} pp"
    )

    return {
        "n_samples": int(len(oof_df)),
        "model": meta["winning_model"],
        "v2_metrics": {k: round(v, 4) for k, v in v2_metrics.items()},
        "v1_baseline_n302": V1_BASELINE,
        "comparison_table": comparison_rows,
        "metadata_p1_abs_diff": {k: round(v, 6) for k, v in meta_diffs.items()},
    }


def run_check2(
    df: pd.DataFrame,
    meta: dict[str, Any],
    best_model: Any,
    cqr_bundle: Any,
) -> dict[str, Any]:
    matches = sorted(glob.glob(os.path.join(RASTERS_V2_DIR, "*landcover*30m.tif")))
    if not matches:
        raise FileNotFoundError(f"No *landcover*30m.tif found in {RASTERS_V2_DIR}")
    lc_raster_path = matches[0]
    lc_raster_name = os.path.basename(lc_raster_path)

    with rasterio.open(lc_raster_path) as src:
        band = src.read(1).astype(np.float64)
        nodata = src.nodata
        crs_str = str(src.crs)
        shape = list(src.shape)
        dtype_str = str(src.dtypes[0])

    valid_mask = np.isfinite(band)
    if nodata is not None and not np.isnan(nodata):
        valid_mask &= band != float(nodata)

    valid_vals = band[valid_mask]
    total_valid = int(valid_vals.size)
    uniq_vals, counts = np.unique(valid_vals, return_counts=True)

    raster_codes_info = []
    for uv, cnt in zip(uniq_vals, counts):
        code_str = fmt_code(float(uv))
        raster_codes_info.append(
            {
                "code": code_str,
                "raw_value": float(uv),
                "pixels": int(cnt),
                "share_pct": float(cnt) / max(total_valid, 1) * 100.0,
            }
        )

    train_lc_counts = df["landcover"].value_counts().to_dict()
    train_codes = sorted(train_lc_counts.keys(), key=lambda x: (float(x) if x.replace(".", "", 1).isdigit() else 1e9, x))
    raster_code_strs = [r["code"] for r in raster_codes_info]
    unseen_codes = [c for c in raster_code_strs if c not in train_lc_counts]
    seen_raster_codes = [c for c in raster_code_strs if c in train_lc_counts]
    train_not_in_raster = [c for c in train_codes if c not in set(raster_code_strs)]
    unseen_pixel_share = sum(r["share_pct"] for r in raster_codes_info if r["code"] in unseen_codes)

    # Build standardized median parcel probe row for every unique raster landcover code
    num_cols: list[str] = list(meta["num_cols"])
    cat_cols: list[str] = list(meta["cat_cols"])
    feature_cols: list[str] = list(meta["feature_cols"])
    global_smear = float(meta["global_duan_smearing_factor"])

    base_row: dict[str, Any] = {}
    for c in num_cols:
        base_row[c] = float(df[c].median())
    base_row["log_area_m2"] = float(np.log1p(575.0))
    base_row["is_imarli"] = 1.0
    base_row["is_mustakil"] = 1.0
    base_row["imar_durumu"] = "Konut"
    base_row["tapu_durumu"] = "Müstakil Tapulu"

    probe_rows = []
    for r in raster_codes_info:
        row_copy = dict(base_row)
        row_copy["landcover"] = r["code"]
        probe_rows.append(row_copy)
    df_probe = pd.DataFrame(probe_rows)[feature_cols]

    # Run inference across every unique raster landcover code
    pred_log = np.asarray(best_model.predict(df_probe), dtype=np.float64)
    pred_tl = log_to_tl(pred_log, global_smear)
    intervals = cqr_bundle.predict_intervals(df_probe)
    p10_tl = np.asarray(intervals["p10_tl"], dtype=np.float64)
    p50_tl = np.asarray(intervals["p50_tl"], dtype=np.float64)
    p90_tl = np.asarray(intervals["p90_tl"], dtype=np.float64)

    all_finite = bool(
        np.isfinite(pred_log).all()
        and np.isfinite(pred_tl).all()
        and np.isfinite(p10_tl).all()
        and np.isfinite(p50_tl).all()
        and np.isfinite(p90_tl).all()
    )
    all_ordered = bool(np.all(p10_tl < p90_tl))

    print("\n" + "=" * 96)
    print("CHECK 2 — UNSEEN landcover CODES IN data/rasters_v2/ vs TRAINING DATA")
    print("=" * 96)
    print(f"Raster file : data/rasters_v2/{lc_raster_name} | CRS={crs_str} | shape={shape} | dtype={dtype_str} | nodata={nodata}")
    print(f"Valid pixels: {total_valid:,} | Unique raster codes: {raster_code_strs}")
    print(f"Train codes : {train_codes} (counts: { {k: int(train_lc_counts[k]) for k in train_codes} })")
    print(f"Unseen codes in raster (not in train): {unseen_codes} ({unseen_pixel_share:.3f}% of valid raster pixels)")
    print(f"Train codes absent from raster       : {train_not_in_raster}")
    print(
        f"Probe parcel: 575 m2 (log_area_m2={base_row['log_area_m2']:.4f}), Konut, Müstakil Tapulu, "
        f"is_imarli=1, is_mustakil=1, median numeric features | global_duan_smear={global_smear:.6f}"
    )

    hdr = (
        f"{'Code':>6} | {'InTrain':>7} | {'TrainN':>6} | {'RasterPx':>10} | {'Share%':>8} | "
        f"{'Pred_TL':>10} | {'P10_CQR':>10} | {'P50_TL':>10} | {'P90_CQR':>10} | {'InIntv':>6}"
    )
    print("\n" + hdr)
    print("-" * len(hdr))

    probe_results = []
    for i, r in enumerate(raster_codes_info):
        in_tr = r["code"] in train_lc_counts
        tr_n = int(train_lc_counts.get(r["code"], 0))
        in_intv = bool((p10_tl[i] <= pred_tl[i]) and (pred_tl[i] <= p90_tl[i]))
        print(
            f"{r['code']:>6} | {str(in_tr):>7} | {tr_n:>6d} | {r['pixels']:>10,d} | {r['share_pct']:>7.3f}% | "
            f"{pred_tl[i]:>10,.1f} | {p10_tl[i]:>10,.1f} | {p50_tl[i]:>10,.1f} | {p90_tl[i]:>10,.1f} | {str(in_intv):>6}"
        )
        probe_results.append(
            {
                "landcover_code": r["code"],
                "in_training": in_tr,
                "train_n": tr_n,
                "raster_pixels": r["pixels"],
                "raster_share_pct": round(r["share_pct"], 4),
                "pred_log": round(float(pred_log[i]), 6),
                "pred_tl": round(float(pred_tl[i]), 2),
                "p10_cqr_tl": round(float(p10_tl[i]), 2),
                "p50_tl": round(float(p50_tl[i]), 2),
                "p90_cqr_tl": round(float(p90_tl[i]), 2),
                "point_in_interval": in_intv,
            }
        )

    seen_mask = np.array([r["code"] in train_lc_counts for r in raster_codes_info], dtype=bool)
    unseen_mask = ~seen_mask
    pred_min = float(np.min(pred_tl))
    pred_max = float(np.max(pred_tl))
    spread_ratio = pred_max / max(pred_min, 1e-6)
    seen_median = float(np.median(pred_tl[seen_mask])) if seen_mask.any() else float(np.median(pred_tl))
    max_unseen_dev_pct = (
        float(np.max(np.abs(pred_tl[unseen_mask] - seen_median) / max(seen_median, 1e-6) * 100.0))
        if unseen_mask.any()
        else 0.0
    )
    max_unseen_ratio = (
        float(np.max(np.maximum(pred_tl[unseen_mask] / seen_median, seen_median / np.maximum(pred_tl[unseen_mask], 1e-6))))
        if unseen_mask.any()
        else 1.0
    )

    print("\nStability summary across all raster landcover codes:")
    print(f"  Zero crashes         : True")
    print(f"  Zero NaN/non-finite  : {all_finite}")
    print(f"  All p10 < p90        : {all_ordered}")
    print(f"  pred_tl min / max    : {pred_min:,.1f} / {pred_max:,.1f} TL/m2 (max/min ratio = {spread_ratio:.3f}x)")
    print(f"  Seen-code median pred: {seen_median:,.1f} TL/m2")
    print(
        f"  Max unseen deviation : {max_unseen_dev_pct:.2f}% from seen median "
        f"(max fold ratio = {max_unseen_ratio:.3f}x)"
    )

    return {
        "raster_file": f"data/rasters_v2/{lc_raster_name}",
        "raster_crs": crs_str,
        "raster_shape": shape,
        "raster_dtype": dtype_str,
        "raster_nodata": None if (nodata is None or (isinstance(nodata, float) and np.isnan(nodata))) else float(nodata),
        "total_valid_pixels": total_valid,
        "raster_unique_codes": raster_code_strs,
        "training_unique_codes": train_codes,
        "training_code_counts": {k: int(train_lc_counts[k]) for k in train_codes},
        "unseen_codes_in_raster": unseen_codes,
        "unseen_codes_pixel_share_pct": round(float(unseen_pixel_share), 4),
        "train_codes_absent_from_raster": train_not_in_raster,
        "probe_parcel": {
            "area_m2": 575.0,
            "imar_durumu": "Konut",
            "tapu_durumu": "Müstakil Tapulu",
            "is_imarli": 1,
            "is_mustakil": 1,
            "numeric_features": "dataset median (except log_area_m2, is_imarli, is_mustakil)",
            "global_duan_smearing_factor": round(global_smear, 6),
        },
        "all_finite": all_finite,
        "all_p10_lt_p90": all_ordered,
        "pred_tl_min": round(pred_min, 2),
        "pred_tl_max": round(pred_max, 2),
        "pred_tl_max_min_ratio": round(spread_ratio, 4),
        "seen_codes_median_pred_tl": round(seen_median, 2),
        "max_unseen_deviation_pct_vs_seen_median": round(max_unseen_dev_pct, 2),
        "max_unseen_ratio_vs_seen_median": round(max_unseen_ratio, 4),
        "per_code_results": probe_results,
    }


def evaluate_consistency(
    label: str,
    listing_ids: pd.Series,
    imar_durumu: pd.Series,
    pred_tl: np.ndarray,
    p10_tl: np.ndarray,
    p90_tl: np.ndarray,
) -> dict[str, Any]:
    n = len(pred_tl)
    ordered_mask = p10_tl < p90_tl
    inside_mask = (p10_tl <= pred_tl) & (pred_tl <= p90_tl)
    below_mask = pred_tl < p10_tl
    above_mask = pred_tl > p90_tl

    def _stat(mask: np.ndarray) -> dict[str, Any]:
        c = int(mask.sum())
        return {"count": c, "pct": round(c / max(n, 1) * 100.0, 2)}

    stats = {
        "n_samples": n,
        "p10_lt_p90": _stat(ordered_mask),
        "inside_interval": _stat(inside_mask),
        "below_p10": _stat(below_mask),
        "above_p90": _stat(above_mask),
    }

    print(f"\n--- {label} (n={n}) ---")
    print(f"  p10_cqr_tl < p90_cqr_tl             : {stats['p10_lt_p90']['count']:>3d}/{n} ({stats['p10_lt_p90']['pct']:6.2f}%)")
    print(f"  p10_cqr_tl <= pred_tl <= p90_cqr_tl : {stats['inside_interval']['count']:>3d}/{n} ({stats['inside_interval']['pct']:6.2f}%)")
    print(f"  pred_tl < p10_cqr_tl (below P10)    : {stats['below_p10']['count']:>3d}/{n} ({stats['below_p10']['pct']:6.2f}%)")
    print(f"  pred_tl > p90_cqr_tl (above P90)    : {stats['above_p90']['count']:>3d}/{n} ({stats['above_p90']['pct']:6.2f}%)")

    outside_examples = []
    outside_idx = np.where(~inside_mask)[0]
    if len(outside_idx) > 0:
        rows = []
        for idx in outside_idx:
            pt = float(pred_tl[idx])
            lo = float(p10_tl[idx])
            hi = float(p90_tl[idx])
            if pt < lo:
                side = "below_P10"
                gap_pct = (pt - lo) / max(lo, 1e-6) * 100.0
            else:
                side = "above_P90"
                gap_pct = (pt - hi) / max(hi, 1e-6) * 100.0
            rows.append(
                {
                    "listing_id": str(listing_ids.iloc[idx]),
                    "imar_durumu": str(imar_durumu.iloc[idx]),
                    "pred_tl": round(pt, 2),
                    "p10_cqr_tl": round(lo, 2),
                    "p90_cqr_tl": round(hi, 2),
                    "side": side,
                    "gap_pct": round(gap_pct, 2),
                }
            )
        rows.sort(key=lambda r: abs(r["gap_pct"]), reverse=True)
        outside_examples = rows[:10]

        print(f"\n  Outside-interval examples (showing {len(outside_examples)} of {len(outside_idx)}, sorted by |gap_pct| desc):")
        ex_hdr = f"  {'listing_id':<10} | {'imar_durumu':<14} | {'pred_tl':>10} | {'p10_cqr_tl':>10} | {'p90_cqr_tl':>10} | {'side':<9} | {'gap_pct':>9}"
        print(ex_hdr)
        print("  " + "-" * (len(ex_hdr) - 2))
        for r in outside_examples:
            print(
                f"  {r['listing_id']:<10} | {r['imar_durumu']:<14} | {r['pred_tl']:>10,.2f} | "
                f"{r['p10_cqr_tl']:>10,.2f} | {r['p90_cqr_tl']:>10,.2f} | {r['side']:<9} | {r['gap_pct']:>+8.2f}%"
            )
    else:
        print("  Outside-interval examples: NONE (100% of point predictions fall inside [p10_cqr_tl, p90_cqr_tl]).")

    stats["outside_examples_top10"] = outside_examples
    return stats


def run_check3(
    oof_df: pd.DataFrame,
    df: pd.DataFrame,
    meta: dict[str, Any],
    best_model: Any,
    cqr_bundle: Any,
) -> dict[str, Any]:
    print("\n" + "=" * 96)
    print("CHECK 3 — POINT PREDICTION (CatBoost_Default) vs CQR INTERVAL (LightGBM CQR) CONSISTENCY")
    print("=" * 96)

    # (a) P1 OOF predictions
    res_oof = evaluate_consistency(
        "(a) P1 OOF (outputs/v2/oof_predictions_public_v2.csv)",
        oof_df["listing_id"],
        oof_df["imar_durumu"],
        oof_df["pred_tl"].to_numpy(dtype=np.float64),
        oof_df["p10_cqr_tl"].to_numpy(dtype=np.float64),
        oof_df["p90_cqr_tl"].to_numpy(dtype=np.float64),
    )

    # (b) Full-fit deployment bundle inference on 302 rows
    feature_cols: list[str] = list(meta["feature_cols"])
    global_smear = float(meta["global_duan_smearing_factor"])
    X_full = df[feature_cols].copy()

    pred_full_log = np.asarray(best_model.predict(X_full), dtype=np.float64)
    pred_full_tl = log_to_tl(pred_full_log, global_smear)
    intervals_full = cqr_bundle.predict_intervals(X_full)
    p10_full_tl = np.asarray(intervals_full["p10_tl"], dtype=np.float64)
    p90_full_tl = np.asarray(intervals_full["p90_tl"], dtype=np.float64)

    res_full = evaluate_consistency(
        f"(b) Full-fit Deployment Bundles on n=302 (global_duan_smear={global_smear:.6f})",
        df["listing_id"],
        df["imar_durumu"],
        pred_full_tl,
        p10_full_tl,
        p90_full_tl,
    )

    return {
        "p1_oof": res_oof,
        "full_fit_deployment_bundle": res_full,
    }


def main() -> None:
    print("=" * 96)
    print("PRE-PHASE-4 READ-ONLY SANITY CHECK — YALOVA LAND VALUATION v2.0.0")
    print("=" * 96)

    # Load read-only inputs
    oof_df = pd.read_csv(OOF_PUB_CSV, dtype={"listing_id": str})
    assert len(oof_df) == 302, f"Expected 302 OOF rows, got {len(oof_df)}"

    df = pd.read_csv(REG_CSV, dtype={"listing_id": str, "landcover": str})
    assert len(df) == 302, f"Expected 302 dataset rows, got {len(df)}"

    with open(METADATA_JSON, "r", encoding="utf-8") as f:
        meta = json.load(f)

    cat_cols: list[str] = list(meta["cat_cols"])
    for c in cat_cols:
        df[c] = df[c].astype(str).str.strip()
    df["landcover"] = df["landcover"].astype(str).str.replace(r"\.0$", "", regex=True)

    best_model = joblib.load(BEST_MODEL_PATH)
    cqr_bundle = joblib.load(CQR_BUNDLE_PATH)

    print(f"Loaded best_model : {type(best_model).__name__} (name={getattr(best_model, 'name', 'N/A')})")
    print(f"Loaded cqr_bundle : {type(cqr_bundle).__name__} (q_hat={cqr_bundle.q_hat:.4f}, alpha={cqr_bundle.alpha:.2f})")

    check1 = run_check1(oof_df, meta)
    check2 = run_check2(df, meta, best_model, cqr_bundle)
    check3 = run_check3(oof_df, df, meta, best_model, cqr_bundle)

    summary = {
        "check_name": "phase3_pre_phase4_sanity_check",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": meta.get("model_version", "v2.0.0"),
        "winning_model": meta.get("winning_model"),
        "privacy_safe": True,
        "read_only_confirmed": True,
        "check1_linear_scale_oof_metrics": check1,
        "check2_landcover_unseen_codes": check2,
        "check3_point_vs_cqr_consistency": check3,
    }

    serialized = json.dumps(summary, indent=2, ensure_ascii=False)
    for forbidden in FORBIDDEN_PRIVATE_KEYS:
        assert forbidden not in serialized, f"Forbidden private key/string found in summary JSON: {forbidden}"

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        f.write(serialized + "\n")

    print("\n" + "=" * 96)
    print(f"Saved privacy-safe summary to: outputs/v2/phase3_sanity_check_v2.json")
    print("ALL 3 CHECKS COMPLETED SUCCESSFULLY (read-only; no models or v1.0.0 artifacts modified).")
    print("=" * 96)


if __name__ == "__main__":
    main()
