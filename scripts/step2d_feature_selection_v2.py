"""
Step 2D — Principled Multi-Model Feature Pruning & Contract Lock (v2)
=====================================================================
Reads ONLY privacy-clean processed data:
  - data/processed/regression_dataset_v2.csv
  - outputs/v2/feature_schema_v2.json

Outputs (strictly inside outputs/v2/):
  - outputs/v2/feature_pruning_single_deltas_v2.csv
  - outputs/v2/feature_pruning_sets_v2.csv
  - outputs/v2/feature_vif_clean_v2.csv
  - outputs/v2/selected_features_v2.json

Guardrails:
  - Zero Dummy Data Policy.
  - Does NOT train/save any Phase 3 production model (.joblib).
  - Does NOT modify data/raw/, data/rasters/, or models/best_model.joblib.
  - Locks all 25 Tier 1 mandatory Doctor features in every evaluated set.
"""

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REG_CSV = os.path.join("data", "processed", "regression_dataset_v2.csv")
SCHEMA_JSON = os.path.join("outputs", "v2", "feature_schema_v2.json")

OUT_DIR = os.path.join("outputs", "v2")
OUT_PASS_A_CSV = os.path.join(OUT_DIR, "feature_pruning_single_deltas_v2.csv")
OUT_PASS_B_CSV = os.path.join(OUT_DIR, "feature_pruning_sets_v2.csv")
OUT_VIF_CSV = os.path.join(OUT_DIR, "feature_vif_clean_v2.csv")
OUT_SELECTED_JSON = os.path.join(OUT_DIR, "selected_features_v2.json")

RANDOM_STATE = 42
MODEL_NAMES = ["Ridge", "ExtraTrees", "LGBM"]
GREEDY_MIN_IMPROVEMENT = 0.0005
MAX_VIF_SELECTION_CAP = 30.0

# =============================================================================
# 1. FEATURE PARTITION (exact 56 predictors = 25 Tier1 + 10 Tier2 + 21 Excluded)
# =============================================================================
TIER1_CAT = ["imar_durumu", "tapu_durumu", "landcover"]

TIER1_AD_NUM = [
    "log_area_m2",
    "kaks_emsal_num",
    "has_emsal",
    "gabari_num",
    "has_gabari",
    "is_imarli",
    "is_mustakil",
]

TIER1_GEE_NUM = [
    "ndvi_buf330m",
    "ndbi_buf330m",
    "mndwi",
    "log_viirs_buf330m",
    "elevation",
    "slope",
    "builtup_share330m",
    "builtup_prob2026",
]

TIER1_OSM_NUM = [
    "log_dist_city_center",
    "log_dist_main_roads",
    "log_dist_public_transport",
    "log_dist_schools",
    "log_dist_hospitals",
    "log_dist_parks",
    "log_dist_coast",
]

TIER1_NUM = TIER1_AD_NUM + TIER1_GEE_NUM + TIER1_OSM_NUM
TIER1_ALL = TIER1_NUM + TIER1_CAT

assert len(TIER1_CAT) == 3
assert len(TIER1_NUM) == 22
assert len(TIER1_ALL) == 25

TIER2_GEE_SUBPIXEL = [
    "builtup_frac30m",
    "tree_frac30m",
    "crop_frac30m",
    "water_frac30m",
]

TIER2_COMMERCIAL = [
    "log_dist_ferry_terminal",
    "log_dist_highway_primary",
    "log_dist_commercial_poi",
    "log_commercial_density_500m",
]

TIER2_SPECTRAL_PT = [
    "ndvi",
    "ndbi",
]

TIER2_ALL = TIER2_GEE_SUBPIXEL + TIER2_COMMERCIAL + TIER2_SPECTRAL_PT
assert len(TIER2_ALL) == 10

TIER2_GROUP_MAP = {
    **{c: "GEE_Subpixel" for c in TIER2_GEE_SUBPIXEL},
    **{c: "Commercial_Transit" for c in TIER2_COMMERCIAL},
    **{c: "Spectral_Point" for c in TIER2_SPECTRAL_PT},
}

REDUNDANT_EXCLUDED_WITH_REASON = {
    # Duplicate raw copies (15)
    "area_m2": "Duplicate raw copy of log_area_m2 (Spearman r=1.0)",
    "viirs": "Duplicate raw copy of log_viirs / log_viirs_buf330m (Spearman r=1.0 with log_viirs)",
    "viirs_buf330m": "Duplicate raw copy of log_viirs_buf330m (Spearman r=1.0)",
    "dist_city_center": "Duplicate raw distance copy of log_dist_city_center (Spearman r=1.0)",
    "dist_main_roads": "Duplicate raw distance copy of log_dist_main_roads (Spearman r=1.0)",
    "dist_public_transport": "Duplicate raw distance copy of log_dist_public_transport (Spearman r=1.0)",
    "dist_schools": "Duplicate raw distance copy of log_dist_schools (Spearman r=1.0)",
    "dist_hospitals": "Duplicate raw distance copy of log_dist_hospitals (Spearman r=1.0)",
    "dist_parks": "Duplicate raw distance copy of log_dist_parks (Spearman r=1.0)",
    "dist_coast": "Duplicate raw distance copy of log_dist_coast (Spearman r=1.0)",
    "dist_sea": "Duplicate raw distance copy of log_dist_sea / dist_coast (Pearson r=0.9988 with dist_coast)",
    "dist_ferry_terminal": "Duplicate raw distance copy of log_dist_ferry_terminal (Spearman r=1.0)",
    "dist_highway_primary": "Duplicate raw distance copy of log_dist_highway_primary (Spearman r=1.0)",
    "dist_commercial_poi": "Duplicate raw distance copy of log_dist_commercial_poi (Spearman r=1.0)",
    "commercial_density_500m": "Duplicate raw copy of log_commercial_density_500m (Spearman r=1.0)",
    # Near-identical duplicates (2)
    "log_viirs": "Near-identical duplicate of log_viirs_buf330m (Pearson r=0.9997; caused VIF ~1900 in Step 2C)",
    "log_dist_sea": "Near-identical duplicate of log_dist_coast (raw Pearson r=0.9988, log r=0.9768; lost Step 2C A3a vs A3b ablation)",
    # Exact linear combinations (2)
    "built_minus_veg": "Exact linear combination ndbi - ndvi (VIF=inf)",
    "built_minus_veg_buf330m": "Exact linear combination ndbi_buf330m - ndvi_buf330m (VIF=inf)",
    # Spatial coordinates reserved strictly for spatial validation & explicit spatial models (2)
    "x": "EPSG:32635 easting excluded from tabular features; reserved strictly for Spatial CV, Moran's I, and explicit spatial models in Phase 3",
    "y": "EPSG:32635 northing excluded from tabular features; reserved strictly for Spatial CV, Moran's I, and explicit spatial models in Phase 3",
}
assert len(REDUNDANT_EXCLUDED_WITH_REASON) == 21


# =============================================================================
# 2. HELPERS — VIF, PIPELINES, SPATIAL BLOCK CV EVALUATION
# =============================================================================
def compute_ols_vif(df_num: pd.DataFrame) -> dict[str, float]:
    """Compute exact OLS VIF via numpy.linalg.lstsq (no statsmodels dependency)."""
    X_raw = df_num.copy()
    for col in X_raw.columns:
        if X_raw[col].isna().any():
            X_raw[col] = X_raw[col].fillna(float(X_raw[col].median()))
    arr = X_raw.to_numpy(dtype=np.float64)
    means = arr.mean(axis=0)
    stds = arr.std(axis=0, ddof=0)
    cols = list(X_raw.columns)
    vifs: dict[str, float] = {}
    n, p = arr.shape
    Z = np.zeros_like(arr)
    for j in range(p):
        if stds[j] > 1e-12:
            Z[:, j] = (arr[:, j] - means[j]) / stds[j]

    for j, col in enumerate(cols):
        if stds[j] <= 1e-12:
            vifs[col] = float("inf")
            continue
        yj = Z[:, j]
        other_idx = [i for i in range(p) if i != j]
        Xj = np.column_stack([np.ones(n), Z[:, other_idx]])
        beta, _, _, _ = np.linalg.lstsq(Xj, yj, rcond=None)
        yhat = Xj @ beta
        ss_res = float(np.sum((yj - yhat) ** 2))
        ss_tot = float(np.sum((yj - yj.mean()) ** 2))
        r2_j = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
        denom = 1.0 - r2_j
        if denom <= 1e-12:
            vifs[col] = float("inf")
        else:
            vifs[col] = float(1.0 / denom)
    return vifs


def make_pipeline(model_name: str, num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    cat_pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    if model_name == "Ridge":
        num_pipe = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        estimator = Ridge(alpha=10.0)
    elif model_name == "ExtraTrees":
        num_pipe = SimpleImputer(strategy="median")
        estimator = ExtraTreesRegressor(
            n_estimators=300,
            max_features=0.7,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    elif model_name == "LGBM":
        num_pipe = SimpleImputer(strategy="median")
        estimator = LGBMRegressor(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=10,
            random_state=RANDOM_STATE,
            verbosity=-1,
        )
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    prep = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )
    return Pipeline([("prep", prep), ("model", estimator)])


def evaluate_feature_set(
    df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    splits: list,
    y_raw: np.ndarray,
    y_log: np.ndarray,
    ticari_mask: np.ndarray,
    cache: dict,
) -> dict[str, dict[str, float]]:
    """Evaluate a feature set across all 3 models with fold-safe Duan smearing and return per-model + Mean_3Models metrics."""
    key = frozenset(num_cols)
    if key in cache:
        return cache[key]

    X = df[num_cols + cat_cols].copy()
    per_model: dict[str, dict[str, float]] = {}

    for mname in MODEL_NAMES:
        oof_log = np.zeros(len(df), dtype=np.float64)
        oof_tl = np.zeros(len(df), dtype=np.float64)
        smears = []

        for tr, va in splits:
            pipe = make_pipeline(mname, num_cols, cat_cols)
            pipe.fit(X.iloc[tr], y_log[tr])

            pred_tr_log = pipe.predict(X.iloc[tr])
            resid_tr = np.clip(y_log[tr] - pred_tr_log, -4.0, 4.0)
            smear_fold = float(np.mean(np.exp(resid_tr)))
            smears.append(smear_fold)

            pred_va_log = pipe.predict(X.iloc[va])
            oof_log[va] = pred_va_log
            oof_tl[va] = np.maximum(np.exp(np.clip(pred_va_log, -5.0, 15.0)) * smear_fold - 1.0, 0.0)

        assert np.isfinite(oof_log).all() and np.isfinite(oof_tl).all(), (
            f"Non-finite OOF predictions for {mname} on {num_cols}"
        )

        per_model[mname] = {
            "R2_log": float(r2_score(y_log, oof_log)),
            "RMSE_log": float(root_mean_squared_error(y_log, oof_log)),
            "MAE_log": float(mean_absolute_error(y_log, oof_log)),
            "RMSE_TL": float(root_mean_squared_error(y_raw, oof_tl)),
            "MAE_TL": float(mean_absolute_error(y_raw, oof_tl)),
            "MedAE_TL": float(np.median(np.abs(y_raw - oof_tl))),
            "MAPE_pct": float(np.mean(np.abs(y_raw - oof_tl) / np.maximum(y_raw, 1e-6)) * 100.0),
            "Ticari_MAE_TL": float(mean_absolute_error(y_raw[ticari_mask], oof_tl[ticari_mask])),
            "Ticari_MAPE_pct": float(
                np.mean(np.abs(y_raw[ticari_mask] - oof_tl[ticari_mask]) / np.maximum(y_raw[ticari_mask], 1e-6))
                * 100.0
            ),
            "mean_duan_smear": float(np.mean(smears)),
        }

    metric_keys = list(per_model[MODEL_NAMES[0]].keys())
    per_model["Mean_3Models"] = {
        mk: float(np.mean([per_model[m][mk] for m in MODEL_NAMES])) for mk in metric_keys
    }

    cache[key] = per_model
    return per_model


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    # Load dataset & schema
    df = pd.read_csv(REG_CSV, dtype={"landcover": str, "listing_id": str})
    with open(SCHEMA_JSON, "r", encoding="utf-8") as f:
        schema = json.load(f)

    # Privacy invariant check
    for bad in ["ilan_no", "url", "kimden", "price_tl"]:
        assert bad not in df.columns, f"Unexpected private/leakage column {bad} in {REG_CSV}"

    # Verify exact partition of all 56 predictors
    s_t1 = set(TIER1_ALL)
    s_t2 = set(TIER2_ALL)
    s_ex = set(REDUNDANT_EXCLUDED_WITH_REASON.keys())
    assert s_t1.isdisjoint(s_t2), "Overlap between Tier 1 and Tier 2"
    assert s_t1.isdisjoint(s_ex), "Overlap between Tier 1 and Excluded"
    assert s_t2.isdisjoint(s_ex), "Overlap between Tier 2 and Excluded"

    all_partition = s_t1 | s_t2 | s_ex
    schema_predictors = set(schema["numeric_features"]) | set(schema["categorical_features"])
    assert len(all_partition) == 56, f"Expected 56 partitioned features, got {len(all_partition)}"
    assert all_partition == schema_predictors, (
        f"Partition mismatch vs feature_schema_v2.json! "
        f"Missing: {schema_predictors - all_partition}, Extra: {all_partition - schema_predictors}"
    )
    for c in all_partition:
        assert c in df.columns, f"Column {c} missing from {REG_CSV}"

    y_raw = df["unit_tl_m2"].to_numpy(dtype=np.float64)
    y_log = df["log_unit_tl_m2"].to_numpy(dtype=np.float64)
    ticari_mask = (df["imar_durumu"].astype(str).str.strip() == "Ticari").to_numpy()
    assert int(ticari_mask.sum()) == 21, f"Expected 21 Ticari rows, got {int(ticari_mask.sum())}"

    # 5-Fold Spatial Block CV (exact match to Step 2C)
    kmeans = KMeans(n_clusters=5, random_state=RANDOM_STATE, n_init=20)
    spatial_groups = kmeans.fit_predict(df[["x", "y"]].to_numpy(dtype=np.float64))
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(df, y_log, groups=spatial_groups))

    print("=" * 96)
    print("STEP 2D — PRINCIPLED MULTI-MODEL FEATURE PRUNING & CONTRACT LOCK (v2)")
    print("=" * 96)
    print(f"Dataset: {REG_CSV} (N={len(df)}, Ticari n={int(ticari_mask.sum())})")
    print(f"Partition check OK: 25 Tier1 + 10 Tier2 + 21 Excluded = {len(all_partition)} predictors")
    print("Models: Ridge(alpha=10.0) | ExtraTrees(300, mf=0.7, msl=2) | LGBM(200, lr=0.05, nl=15, mcs=10)")
    print("CV: 5-Fold Spatial Block CV (KMeans n=5, rs=42, n_init=20 + GroupKFold n=5) w/ fold-safe Duan smearing")

    print("\nSpatial block distribution:")
    for b in range(5):
        m = spatial_groups == b
        dom = df.loc[m, "ilce"].mode().iloc[0]
        med = float(np.median(y_raw[m]))
        print(f"  Block {b}: n={int(m.sum()):3d} | Median={med:,.0f} TL/m² | Dominant={dom}")

    eval_cache: dict = {}

    # Evaluate S0 baseline (Tier 1 Core 25)
    s0_res = evaluate_feature_set(df, TIER1_NUM, TIER1_CAT, splits, y_raw, y_log, ticari_mask, eval_cache)
    print("\nBaseline S0_Tier1_Core_25:")
    for m in ["Mean_3Models"] + MODEL_NAMES:
        r = s0_res[m]
        print(
            f"  {m:13s} | R2_log={r['R2_log']:.4f} | RMSE_log={r['RMSE_log']:.4f} | "
            f"MAE_TL={r['MAE_TL']:,.1f} | MAPE={r['MAPE_pct']:.2f}% | Ticari_MAE_TL={r['Ticari_MAE_TL']:,.1f}"
        )

    # =========================================================================
    # PASS A — SINGLE-FEATURE DELTA SCREEN (10 Tier 2 candidates over Tier 1)
    # =========================================================================
    print("\n" + "=" * 96)
    print("PASS A — SINGLE-FEATURE DELTA SCREEN (Tier1_25 + [feat] minus Tier1_25)")
    print("=" * 96)

    pass_a_rows = []
    pass_a_by_feat: dict[str, dict] = {}
    delta_metrics = ["R2_log", "RMSE_log", "MAE_TL", "MAPE_pct", "Ticari_MAE_TL"]

    for feat in TIER2_ALL:
        cand_res = evaluate_feature_set(
            df, TIER1_NUM + [feat], TIER1_CAT, splits, y_raw, y_log, ticari_mask, eval_cache
        )
        m3_d_r2 = cand_res["Mean_3Models"]["R2_log"] - s0_res["Mean_3Models"]["R2_log"]
        m3_d_rmse = cand_res["Mean_3Models"]["RMSE_log"] - s0_res["Mean_3Models"]["RMSE_log"]
        m3_d_tic = cand_res["Mean_3Models"]["Ticari_MAE_TL"] - s0_res["Mean_3Models"]["Ticari_MAE_TL"]

        passes_r2 = m3_d_r2 > 0.0
        passes_ticari = (m3_d_tic <= -200.0) and (m3_d_r2 >= -0.002)
        passes_rule = passes_r2 or passes_ticari

        if passes_r2 and passes_ticari:
            reason = "both_R2_up_and_Ticari_down_>=200"
        elif passes_r2:
            reason = "mean3_R2_log_improved"
        elif passes_ticari:
            reason = "mean3_Ticari_MAE_reduced_>=200_with_R2_drop<=0.002"
        else:
            reason = "neither_rule_met"

        row: dict = {
            "feature": feat,
            "candidate_group": TIER2_GROUP_MAP[feat],
            "passes_winners_rule": bool(passes_rule),
            "winners_rule_reason": reason,
        }
        for mk in delta_metrics:
            val = cand_res["Mean_3Models"][mk] - s0_res["Mean_3Models"][mk]
            decimals = 4 if mk in {"R2_log", "RMSE_log"} else (2 if mk == "MAPE_pct" else 1)
            row[f"Mean3_delta_{mk}"] = round(val, decimals)
        for m in MODEL_NAMES:
            for mk in delta_metrics:
                val = cand_res[m][mk] - s0_res[m][mk]
                decimals = 4 if mk in {"R2_log", "RMSE_log"} else (2 if mk == "MAPE_pct" else 1)
                row[f"{m}_delta_{mk}"] = round(val, decimals)

        pass_a_rows.append(row)
        pass_a_by_feat[feat] = {
            "row": row,
            "m3_d_r2": m3_d_r2,
            "m3_d_rmse": m3_d_rmse,
            "m3_d_tic": m3_d_tic,
            "passes_rule": passes_rule,
            "reason": reason,
        }

    pass_a_df = (
        pd.DataFrame(pass_a_rows)
        .sort_values("Mean3_delta_RMSE_log", ascending=True)
        .reset_index(drop=True)
    )
    pass_a_df.to_csv(OUT_PASS_A_CSV, index=False, encoding="utf-8")

    winners_list = [f for f in TIER2_ALL if pass_a_by_feat[f]["passes_rule"]]
    print("\nSummary (sorted by Mean3_delta_RMSE_log ascending; negative RMSE/MAE/MAPE/Ticari = better):")
    disp_cols = [
        "feature",
        "candidate_group",
        "Mean3_delta_R2_log",
        "Mean3_delta_RMSE_log",
        "Mean3_delta_MAE_TL",
        "Mean3_delta_MAPE_pct",
        "Mean3_delta_Ticari_MAE_TL",
        "passes_winners_rule",
    ]
    print(pass_a_df[disp_cols].to_string(index=False))
    print(f"\nWinnersOnly list (n={len(winners_list)}): {winners_list}")
    print(f"[SAVED] {OUT_PASS_A_CSV}")

    # =========================================================================
    # PASS B — GROUP & GREEDY-PRUNED COMPARISON (6 candidate sets)
    # =========================================================================
    print("\n" + "=" * 96)
    print("PASS B — GROUP & GREEDY-PRUNED SET COMPARISON")
    print("=" * 96)

    # Greedy forward selection from S0_Tier1_Core_25 minimizing 3-model mean RMSE_log
    current_t2: list[str] = []
    current_rmse = s0_res["Mean_3Models"]["RMSE_log"]
    greedy_trace: list[dict] = []
    step_idx = 0

    while True:
        remaining = [f for f in TIER2_ALL if f not in current_t2]
        if not remaining:
            break
        best_c = None
        best_rmse = float("inf")
        best_res = None
        for c in remaining:
            cand_res = evaluate_feature_set(
                df, TIER1_NUM + current_t2 + [c], TIER1_CAT, splits, y_raw, y_log, ticari_mask, eval_cache
            )
            c_rmse = cand_res["Mean_3Models"]["RMSE_log"]
            if c_rmse < best_rmse:
                best_rmse = c_rmse
                best_c = c
                best_res = cand_res

        improvement = current_rmse - best_rmse
        step_idx += 1
        accepted = bool(improvement >= GREEDY_MIN_IMPROVEMENT)
        greedy_trace.append(
            {
                "step": step_idx,
                "candidate": best_c,
                "prev_mean3_RMSE_log": round(current_rmse, 6),
                "new_mean3_RMSE_log": round(best_rmse, 6),
                "rmse_improvement": round(improvement, 6),
                "new_mean3_R2_log": round(best_res["Mean_3Models"]["R2_log"], 4),
                "new_mean3_Ticari_MAE_TL": round(best_res["Mean_3Models"]["Ticari_MAE_TL"], 1),
                "accepted": accepted,
            }
        )
        if accepted:
            current_t2.append(best_c)
            current_rmse = best_rmse
        else:
            break

    print("Greedy forward selection trace (stop when improvement < 0.0005):")
    for gt in greedy_trace:
        tag = "ACCEPT" if gt["accepted"] else "STOP"
        print(
            f"  Step {gt['step']}: [{tag}] {gt['candidate']:28s} | "
            f"RMSE_log {gt['prev_mean3_RMSE_log']:.6f} -> {gt['new_mean3_RMSE_log']:.6f} "
            f"(impr={gt['rmse_improvement']:+.6f}) | R2_log={gt['new_mean3_R2_log']:.4f} | "
            f"Ticari_MAE={gt['new_mean3_Ticari_MAE_TL']:,.1f}"
        )

    candidate_sets: list[tuple[str, list[str]]] = [
        ("S0_Tier1_Core_25", []),
        ("S1_Core_plus_GEE_Subpixel", list(TIER2_GEE_SUBPIXEL)),
        ("S2_Core_plus_Commercial", list(TIER2_COMMERCIAL)),
        ("S3_Core_plus_GEE_and_Commercial", list(TIER2_GEE_SUBPIXEL + TIER2_COMMERCIAL)),
        ("S4_Core_plus_WinnersOnly", list(winners_list)),
        ("S5_Greedy_Forward_From_Tier1", list(current_t2)),
    ]

    set_results: dict[str, dict] = {}
    set_vifs: dict[str, dict[str, float]] = {}
    set_max_vifs: dict[str, float] = {}
    pass_b_rows = []

    for sname, t2_feats in candidate_sets:
        num_cols = TIER1_NUM + t2_feats
        res = evaluate_feature_set(df, num_cols, TIER1_CAT, splits, y_raw, y_log, ticari_mask, eval_cache)
        vifs = compute_ols_vif(df[num_cols])
        max_vif = max(vifs.values())

        set_results[sname] = res
        set_vifs[sname] = vifs
        set_max_vifs[sname] = max_vif

        for m in ["Mean_3Models"] + MODEL_NAMES:
            r = res[m]
            b = s0_res[m]
            pass_b_rows.append(
                {
                    "set_name": sname,
                    "n_features": len(num_cols) + len(TIER1_CAT),
                    "n_tier2": len(t2_feats),
                    "tier2_features": "|".join(t2_feats) if t2_feats else "(none)",
                    "max_vif": round(max_vif, 2) if np.isfinite(max_vif) else np.inf,
                    "model": m,
                    "R2_log": round(r["R2_log"], 4),
                    "RMSE_log": round(r["RMSE_log"], 4),
                    "MAE_log": round(r["MAE_log"], 4),
                    "RMSE_TL": round(r["RMSE_TL"], 1),
                    "MAE_TL": round(r["MAE_TL"], 1),
                    "MedAE_TL": round(r["MedAE_TL"], 1),
                    "MAPE_pct": round(r["MAPE_pct"], 2),
                    "Ticari_MAE_TL": round(r["Ticari_MAE_TL"], 1),
                    "Ticari_MAPE_pct": round(r["Ticari_MAPE_pct"], 2),
                    "delta_R2_log_vs_S0": round(r["R2_log"] - b["R2_log"], 4),
                    "delta_RMSE_log_vs_S0": round(r["RMSE_log"] - b["RMSE_log"], 4),
                    "delta_Ticari_MAE_TL_vs_S0": round(r["Ticari_MAE_TL"] - b["Ticari_MAE_TL"], 1),
                    "mean_duan_smear": round(r["mean_duan_smear"], 4),
                }
            )

    pass_b_df = pd.DataFrame(pass_b_rows)
    pass_b_df.to_csv(OUT_PASS_B_CSV, index=False, encoding="utf-8")

    print("\nPass B — 3-Model Mean Overview:")
    m3_df = pass_b_df[pass_b_df["model"] == "Mean_3Models"][
        [
            "set_name",
            "n_features",
            "max_vif",
            "R2_log",
            "RMSE_log",
            "MAE_TL",
            "MAPE_pct",
            "Ticari_MAE_TL",
            "delta_R2_log_vs_S0",
            "delta_RMSE_log_vs_S0",
            "delta_Ticari_MAE_TL_vs_S0",
        ]
    ]
    print(m3_df.to_string(index=False))

    print("\nPass B — Per-Model R2_log & Ticari_MAE_TL:")
    for sname, _ in candidate_sets:
        r_r = set_results[sname]["Ridge"]
        r_e = set_results[sname]["ExtraTrees"]
        r_l = set_results[sname]["LGBM"]
        print(
            f"  {sname:32s} | Ridge R2={r_r['R2_log']:.4f} Tic={r_r['Ticari_MAE_TL']:,.0f} | "
            f"ET R2={r_e['R2_log']:.4f} Tic={r_e['Ticari_MAE_TL']:,.0f} | "
            f"LGBM R2={r_l['R2_log']:.4f} Tic={r_l['Ticari_MAE_TL']:,.0f}"
        )
    print(f"[SAVED] {OUT_PASS_B_CSV}")

    # =========================================================================
    # 3. EXACT OLS VIF VERIFICATION & DETERMINISTIC WINNER SELECTION
    # =========================================================================
    print("\n" + "=" * 96)
    print("VIF VERIFICATION & FINAL CONTRACT LOCK")
    print("=" * 96)

    s0_max_vif = set_max_vifs["S0_Tier1_Core_25"]
    assert np.isfinite(s0_max_vif) and s0_max_vif < 100.0, (
        f"Extreme collinearity remains in S0_Tier1_Core_25: max_vif={s0_max_vif}"
    )

    canonical_order = {sname: idx for idx, (sname, _) in enumerate(candidate_sets)}
    eligible = [
        (sname, t2_feats)
        for sname, t2_feats in candidate_sets
        if np.isfinite(set_max_vifs[sname]) and set_max_vifs[sname] < MAX_VIF_SELECTION_CAP
    ]
    if not eligible:
        eligible = [
            (sname, t2_feats)
            for sname, t2_feats in candidate_sets
            if np.isfinite(set_max_vifs[sname]) and set_max_vifs[sname] < 100.0
        ]
    assert eligible, "No Pass B candidate set satisfies max_vif < 100.0!"

    # Primary: lowest Mean_3Models RMSE_log
    # Tie-breakers: highest Mean_3Models R2_log, fewest features, simpler canonical name order
    winner_name, winner_t2 = min(
        eligible,
        key=lambda item: (
            round(set_results[item[0]]["Mean_3Models"]["RMSE_log"], 10),
            -round(set_results[item[0]]["Mean_3Models"]["R2_log"], 10),
            len(item[1]),
            canonical_order[item[0]],
        ),
    )

    rejected_high_vif_sets = {}
    for sname, t2_feats in candidate_sets:
        mv = set_max_vifs[sname]
        if (not np.isfinite(mv)) or (mv >= MAX_VIF_SELECTION_CAP):
            r_rej = set_results[sname]["Mean_3Models"]
            r_win = set_results[winner_name]["Mean_3Models"]
            rejected_high_vif_sets[sname] = {
                "max_vif": round(float(mv), 2) if np.isfinite(mv) else "inf",
                "n_features": len(TIER1_NUM) + len(t2_feats) + len(TIER1_CAT),
                "mean3_R2_log": round(r_rej["R2_log"], 4),
                "mean3_RMSE_log": round(r_rej["RMSE_log"], 4),
                "mean3_MAE_TL": round(r_rej["MAE_TL"], 1),
                "mean3_Ticari_MAE_TL": round(r_rej["Ticari_MAE_TL"], 1),
                "reason": (
                    f"Excluded by max_vif >= {MAX_VIF_SELECTION_CAP:.1f} cap "
                    f"(max_vif={mv:.2f} vs {winner_name} max_vif={set_max_vifs[winner_name]:.2f}; "
                    f"RMSE_log diff={r_rej['RMSE_log'] - r_win['RMSE_log']:+.4f}, "
                    f"MAE_TL diff={r_rej['MAE_TL'] - r_win['MAE_TL']:+.1f}, "
                    f"Ticari_MAE_TL diff={r_rej['Ticari_MAE_TL'] - r_win['Ticari_MAE_TL']:+.1f})."
                ),
            }

    winner_num = TIER1_NUM + winner_t2
    winner_max_vif = set_max_vifs[winner_name]
    assert np.isfinite(winner_max_vif) and winner_max_vif < 100.0, (
        f"Winning set {winner_name} failed VIF check: {winner_max_vif}"
    )

    print(f"S0_Tier1_Core_25 max_vif : {s0_max_vif:.2f}")
    print(f"Selected winning set     : {winner_name}")
    print(f"  Total features         : {len(winner_num) + len(TIER1_CAT)} ({len(winner_num)} numeric + {len(TIER1_CAT)} categorical)")
    print(f"  Tier 2 kept ({len(winner_t2)})       : {winner_t2}")
    print(f"  max_vif (selected)     : {winner_max_vif:.2f}")

    # Export clean VIF table for locked selected set
    s0_vifs = set_vifs["S0_Tier1_Core_25"]
    win_vifs = set_vifs[winner_name]
    vif_rows = []
    for c in winner_num:
        tier_label = "Tier1_Core" if c in TIER1_NUM else f"Tier2_{TIER2_GROUP_MAP[c]}"
        vif_rows.append(
            {
                "feature": c,
                "tier": tier_label,
                "vif_selected": round(float(win_vifs[c]), 2),
                "vif_tier1_core": round(float(s0_vifs[c]), 2) if c in s0_vifs else np.nan,
            }
        )
    vif_df = pd.DataFrame(vif_rows).sort_values("vif_selected", ascending=False).reset_index(drop=True)
    vif_df.to_csv(OUT_VIF_CSV, index=False, encoding="utf-8")

    print("\nClean VIF Table (Locked Selected Set, sorted descending):")
    print(vif_df.to_string(index=False))
    print(f"[SAVED] {OUT_VIF_CSV}")

    # Build tier2_dropped_with_reason with exact Pass A & Pass B numbers
    winner_t2_set = set(winner_t2)
    tier2_dropped_with_reason: dict[str, str] = {}
    for f in TIER2_ALL:
        if f in winner_t2_set:
            continue
        info = pass_a_by_feat[f]
        d_r2 = info["m3_d_r2"]
        d_rmse = info["m3_d_rmse"]
        d_tic = info["m3_d_tic"]
        if not info["passes_rule"]:
            tier2_dropped_with_reason[f] = (
                f"Failed Pass A screen (Mean3 delta_R2_log={d_r2:+.4f}, "
                f"delta_RMSE_log={d_rmse:+.4f}, delta_Ticari_MAE_TL={d_tic:+.1f}) "
                f"and not selected in winning set {winner_name}."
            )
        else:
            tier2_dropped_with_reason[f] = (
                f"Passed Pass A individually (Mean3 delta_R2_log={d_r2:+.4f}, "
                f"delta_RMSE_log={d_rmse:+.4f}, delta_Ticari_MAE_TL={d_tic:+.1f}), "
                f"but excluded from winning set {winner_name} "
                f"(did not improve joint Mean3 RMSE_log >= {GREEDY_MIN_IMPROVEMENT} or lost joint comparison)."
            )

    selected_contract = {
        "selected_set_name": winner_name,
        "selection_criterion": (
            "Lowest 3-model mean Spatial-Block-CV RMSE_log among Pass B sets with max_vif < 30.0 "
            "(eliminating both extreme VIF>100 and severe point-vs-buffer spectral collinearity VIF>30; "
            "tie-breakers: highest R2_log, fewest features, canonical name order)."
        ),
        "rejected_high_vif_sets": rejected_high_vif_sets,
        "n_total_features": len(winner_num) + len(TIER1_CAT),
        "n_numeric_features": len(winner_num),
        "n_categorical_features": len(TIER1_CAT),
        "tier1_mandatory": list(TIER1_ALL),
        "tier2_kept": list(winner_t2),
        "tier2_dropped_with_reason": tier2_dropped_with_reason,
        "redundant_excluded_with_reason": REDUNDANT_EXCLUDED_WITH_REASON,
        "numeric_features": list(winner_num),
        "categorical_features": list(TIER1_CAT),
        "spatial_coords_for_explicit_models": ["x", "y"],
        "max_vif": round(float(winner_max_vif), 2),
        "tier1_core_max_vif": round(float(s0_max_vif), 2),
        "greedy_forward_trace": greedy_trace,
        "selected_set_metrics_mean3": {
            k: round(v, 4 if k in {"R2_log", "RMSE_log", "MAE_log", "mean_duan_smear"} else (2 if "pct" in k else 1))
            for k, v in set_results[winner_name]["Mean_3Models"].items()
        },
        "s0_tier1_metrics_mean3": {
            k: round(v, 4 if k in {"R2_log", "RMSE_log", "MAE_log", "mean_duan_smear"} else (2 if "pct" in k else 1))
            for k, v in s0_res["Mean_3Models"].items()
        },
    }

    with open(OUT_SELECTED_JSON, "w", encoding="utf-8") as f:
        json.dump(selected_contract, f, ensure_ascii=False, indent=2)
    print(f"[SAVED] {OUT_SELECTED_JSON}")

    # Final sanity assertions
    locked_set = set(selected_contract["numeric_features"]) | set(selected_contract["categorical_features"])
    assert set(TIER1_ALL).issubset(locked_set), "Tier 1 mandatory feature missing from locked contract!"
    assert "x" not in locked_set and "y" not in locked_set, "Spatial coords leaked into tabular features!"
    print("\n[DONE] Step 2D complete. All assertions passed.")


if __name__ == "__main__":
    main()
