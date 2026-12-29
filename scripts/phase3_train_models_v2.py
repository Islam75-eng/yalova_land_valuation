"""Phase 3 Master Training, Tuning & Multi-Protocol Spatial Evaluation (v2.0.0)
================================================================================
Trains, tunes (strictly nested Spatial Block CV), ensembles, evaluates across
4 spatial/diagnostic CV protocols, audits residual Moran's I, builds CQR P10/P50/P90
uncertainty intervals + kNN OOD detector, computes exact aggregated SHAP values,
saves v2.0.0 artifacts under models/v2/ & outputs/v2/, and generates 6 figures.

Guardrails:
  - Zero Dummy Data Policy.
  - Does NOT modify data/raw/, data/rasters/, models/best_model.joblib, or models/model_metadata.json.
  - Private ilan_no join goes ONLY to private_report/audit_v2/oof_predictions_private_v2.csv.
  - Zero Data Leakage: all preprocessing, Duan smearing, tuning, ensemble weights,
    Kriging variograms, and CQR calibration quantiles are fit strictly inside training folds.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
import shap
from catboost import CatBoostRegressor, Pool
from esda.moran import Moran
from libpysal.weights import KNN
from lightgbm import LGBMRegressor
from pykrige.ok import OrdinaryKriging
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

# Ensure project root is importable so src.model_wrappers_v2 resolves cleanly for joblib.
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.model_wrappers_v2 import (
    CatBoostNativeWrapper,
    YalovaCQRBundleV2,
    YalovaSingleModelWrapperV2,
    YalovaWeightedEnsembleV2,
    compute_single_pipeline_shap,
)

# Optional GPBoost check
HAS_GPBOOST = importlib.util.find_spec("gpboost") is not None
GPBOOST_SKIP_REASON = ""
if HAS_GPBOOST:
    try:
        import gpboost as gpb
    except Exception as exc:
        HAS_GPBOOST = False
        GPBOOST_SKIP_REASON = f"Import failed: {type(exc).__name__}: {exc}"
else:
    GPBOOST_SKIP_REASON = "Package not installed (no compatible cp313 binary wheel / skipped in Task 0)."

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# =============================================================================
# PATHS & CONSTANTS
# =============================================================================
REG_CSV = os.path.join(ROOT_DIR, "data", "processed", "regression_dataset_v2.csv")
CONTRACT_JSON = os.path.join(ROOT_DIR, "outputs", "v2", "selected_features_v2.json")
PRIVATE_MAP_CSV = os.path.join(ROOT_DIR, "private_report", "audit_v2", "id_mapping_v2.csv")

MODELS_V2_DIR = os.path.join(ROOT_DIR, "models", "v2")
OUT_V2_DIR = os.path.join(ROOT_DIR, "outputs", "v2")
FIG_V2_DIR = os.path.join(OUT_V2_DIR, "figures")
PRIV_V2_DIR = os.path.join(ROOT_DIR, "private_report", "audit_v2")

BEST_MODEL_PATH = os.path.join(MODELS_V2_DIR, "best_model_v2.joblib")
BEST_TREE_PATH = os.path.join(MODELS_V2_DIR, "best_single_tree_v2.joblib")
CQR_BUNDLE_PATH = os.path.join(MODELS_V2_DIR, "cqr_uncertainty_v2.joblib")
METADATA_PATH = os.path.join(MODELS_V2_DIR, "model_metadata_v2.json")

COMP_CSV = os.path.join(OUT_V2_DIR, "model_comparison_v2.csv")
LODO_CSV = os.path.join(OUT_V2_DIR, "lodo_per_district_v2.csv")
MORAN_CSV = os.path.join(OUT_V2_DIR, "residual_moran_v2.csv")
OOF_PUB_CSV = os.path.join(OUT_V2_DIR, "oof_predictions_public_v2.csv")
SHAP_CSV = os.path.join(OUT_V2_DIR, "shap_importance_v2.csv")
OOF_PRIV_CSV = os.path.join(PRIV_V2_DIR, "oof_predictions_private_v2.csv")

RANDOM_STATE = 42
BUFFER_METERS = 1500.0
DISTRICT_ORDER = ["Merkez", "Çiftlikköy", "Çınarcık", "Altınova", "Armutlu", "Termal"]
RAW_TARGET_MORAN_REF = 0.6887
RASTER_PIXEL_COUNT = 876_495
CQR_TARGET_COVERAGE = 0.80
MAX_WORKERS = min(8, os.cpu_count() or 4)

plt.rcParams.update(
    {
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


# =============================================================================
# 1. PREPROCESSOR & MODEL FACTORIES
# =============================================================================
def make_preprocessor(num_cols: list[str], cat_cols: list[str], scale_numeric: bool) -> ColumnTransformer:
    if scale_numeric:
        num_pipe = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
    else:
        num_pipe = SimpleImputer(strategy="median")

    cat_pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def build_estimator(model_family: str, params: dict[str, Any] | None = None, single_thread: bool = True) -> Any:
    p = dict(params or {})
    if model_family == "Ridge":
        return Ridge(**p)
    if model_family == "ElasticNet":
        return ElasticNet(max_iter=5000, random_state=RANDOM_STATE, **p)
    if model_family == "RandomForest":
        defaults = dict(n_estimators=300, random_state=RANDOM_STATE, n_jobs=1 if single_thread else -1)
        defaults.update(p)
        return RandomForestRegressor(**defaults)
    if model_family == "ExtraTrees":
        defaults = dict(n_estimators=300, random_state=RANDOM_STATE, n_jobs=1 if single_thread else -1)
        defaults.update(p)
        return ExtraTreesRegressor(**defaults)
    if model_family == "XGBoost":
        defaults = dict(
            n_estimators=300,
            learning_rate=0.04,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.75,
            reg_alpha=0.1,
            reg_lambda=2.0,
            min_child_weight=3,
            tree_method="hist",
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=1,
            verbosity=0,
        )
        defaults.update(p)
        return XGBRegressor(**defaults)
    if model_family == "LightGBM":
        defaults = dict(
            n_estimators=250,
            learning_rate=0.04,
            num_leaves=12,
            min_child_samples=12,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_alpha=0.1,
            reg_lambda=2.0,
            random_state=RANDOM_STATE,
            n_jobs=1,
            verbosity=-1,
        )
        defaults.update(p)
        return LGBMRegressor(**defaults)
    if model_family == "CatBoost":
        tc = 1 if single_thread else min(4, os.cpu_count() or 4)
        defaults = dict(
            iterations=450,
            learning_rate=0.04,
            depth=5,
            l2_leaf_reg=5.0,
            subsample=0.8,
            rsm=0.8,
            bootstrap_type="Bernoulli",
            loss_function="RMSE",
            max_ctr_complexity=1,
            random_seed=RANDOM_STATE,
            thread_count=tc,
            allow_writing_files=False,
            verbose=0,
        )
        defaults.update(p)
        return CatBoostRegressor(**defaults)
    raise ValueError(f"Unknown model family: {model_family}")


def make_pipeline(
    model_family: str,
    num_cols: list[str],
    cat_cols: list[str],
    params: dict[str, Any] | None = None,
    single_thread: bool = True,
) -> Any:
    if model_family == "CatBoost":
        p = dict(params or {})
        p.setdefault("thread_count", 1 if single_thread else min(4, os.cpu_count() or 4))
        p.setdefault("max_ctr_complexity", 1)
        return CatBoostNativeWrapper(num_cols=num_cols, cat_cols=cat_cols, params=p)
    scale = model_family in {"Ridge", "ElasticNet"}
    prep = make_preprocessor(num_cols, cat_cols, scale_numeric=scale)
    est = build_estimator(model_family, params, single_thread=single_thread)
    return Pipeline([("prep", prep), ("model", est)])


# =============================================================================
# 2. METRICS & DUAN SMEARING
# =============================================================================
def compute_fold_smear(y_tr_log: np.ndarray, pred_tr_log: np.ndarray) -> float:
    resid = np.clip(y_tr_log - pred_tr_log, -4.0, 4.0)
    smear = float(np.mean(np.exp(resid)))
    if not np.isfinite(smear) or smear <= 0:
        return 1.0
    return float(np.clip(smear, 0.5, 3.0))


def log_to_tl(pred_log: np.ndarray, smear: float = 1.0) -> np.ndarray:
    return np.maximum(np.expm1(np.clip(pred_log, -5.0, 15.0)) * smear, 1.0)


def compute_metrics(
    y_log: np.ndarray,
    y_tl: np.ndarray,
    oof_log: np.ndarray,
    oof_tl: np.ndarray,
    ticari_mask: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    smears: list[float],
    oof_tl_nosmear: np.ndarray | None = None,
) -> dict[str, float]:
    assert np.isfinite(oof_log).all() and np.isfinite(oof_tl).all(), "Non-finite OOF predictions detected."
    fold_r2s = [float(r2_score(y_log[va], oof_log[va])) for _, va in splits if len(va) >= 2]
    res = {
        "R2_log": float(r2_score(y_log, oof_log)),
        "RMSE_log": float(root_mean_squared_error(y_log, oof_log)),
        "MAE_log": float(mean_absolute_error(y_log, oof_log)),
        "R2_log_fold_mean": float(np.mean(fold_r2s)),
        "R2_log_fold_std": float(np.std(fold_r2s, ddof=0)),
        "R2_TL": float(r2_score(y_tl, oof_tl)),
        "RMSE_TL": float(root_mean_squared_error(y_tl, oof_tl)),
        "MAE_TL": float(mean_absolute_error(y_tl, oof_tl)),
        "MedAE_TL": float(np.median(np.abs(y_tl - oof_tl))),
        "MAPE_pct": float(np.mean(np.abs(y_tl - oof_tl) / np.maximum(y_tl, 1e-6)) * 100.0),
        "Ticari_MAE_TL": float(mean_absolute_error(y_tl[ticari_mask], oof_tl[ticari_mask])),
        "Ticari_MAPE_pct": float(
            np.mean(np.abs(y_tl[ticari_mask] - oof_tl[ticari_mask]) / np.maximum(y_tl[ticari_mask], 1e-6)) * 100.0
        ),
        "mean_duan_smear": float(np.mean(smears)),
    }
    if oof_tl_nosmear is not None:
        res["NoSmear_R2_TL"] = float(r2_score(y_tl, oof_tl_nosmear))
        res["NoSmear_RMSE_TL"] = float(root_mean_squared_error(y_tl, oof_tl_nosmear))
        res["NoSmear_MAE_TL"] = float(mean_absolute_error(y_tl, oof_tl_nosmear))
        res["NoSmear_MAPE_pct"] = float(
            np.mean(np.abs(y_tl - oof_tl_nosmear) / np.maximum(y_tl, 1e-6)) * 100.0
        )
    return res


def eval_sklearn_protocol(
    model_family: str,
    X: pd.DataFrame,
    y_log: np.ndarray,
    y_tl: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    splits: list[tuple[np.ndarray, np.ndarray]],
    ticari_mask: np.ndarray,
    fold_params: list[dict[str, Any]] | dict[str, Any] | None = None,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, list[float]]:
    n = len(X)
    oof_log = np.zeros(n, dtype=np.float64)
    oof_tl = np.zeros(n, dtype=np.float64)
    oof_tl_ns = np.zeros(n, dtype=np.float64)
    smears: list[float] = [1.0] * len(splits)

    def _run_fold(fi: int, tr: np.ndarray, va: np.ndarray) -> tuple[int, np.ndarray, float]:
        p = fold_params[fi] if isinstance(fold_params, list) else fold_params
        pipe = make_pipeline(model_family, num_cols, cat_cols, p, single_thread=True)
        pipe.fit(X.iloc[tr], y_log[tr])
        pred_tr = np.asarray(pipe.predict(X.iloc[tr]), dtype=np.float64)
        smear = compute_fold_smear(y_log[tr], pred_tr)
        pred_va = np.asarray(pipe.predict(X.iloc[va]), dtype=np.float64)
        return fi, pred_va, smear

    workers = min(len(splits), MAX_WORKERS)
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_fold, fi, tr, va) for fi, (tr, va) in enumerate(splits)]
            for fut in futs:
                fi, pred_va, smear = fut.result()
                va = splits[fi][1]
                smears[fi] = smear
                oof_log[va] = pred_va
                oof_tl[va] = log_to_tl(pred_va, smear)
                oof_tl_ns[va] = log_to_tl(pred_va, 1.0)
    else:
        for fi, (tr, va) in enumerate(splits):
            _, pred_va, smear = _run_fold(fi, tr, va)
            smears[fi] = smear
            oof_log[va] = pred_va
            oof_tl[va] = log_to_tl(pred_va, smear)
            oof_tl_ns[va] = log_to_tl(pred_va, 1.0)

    metrics = compute_metrics(y_log, y_tl, oof_log, oof_tl, ticari_mask, splits, smears, oof_tl_ns)
    return metrics, oof_log, oof_tl, smears


def eval_baselines_protocol(
    df: pd.DataFrame,
    y_log: np.ndarray,
    y_tl: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    ticari_mask: np.ndarray,
) -> dict[str, tuple[dict[str, float], np.ndarray, np.ndarray]]:
    n = len(df)
    zoning = df["imar_durumu"].astype(str).to_numpy()
    out: dict[str, tuple[dict[str, float], np.ndarray, np.ndarray]] = {}

    for bname in ["Baseline_GlobalMedian", "Baseline_ZoningMedian"]:
        oof_log = np.zeros(n, dtype=np.float64)
        oof_tl = np.zeros(n, dtype=np.float64)
        oof_tl_ns = np.zeros(n, dtype=np.float64)
        smears: list[float] = []

        for tr, va in splits:
            g_med = float(np.median(y_log[tr]))
            if bname == "Baseline_GlobalMedian":
                pred_tr = np.full(len(tr), g_med, dtype=np.float64)
                pred_va = np.full(len(va), g_med, dtype=np.float64)
            else:
                z_map = (
                    pd.DataFrame({"z": zoning[tr], "y": y_log[tr]})
                    .groupby("z")["y"]
                    .median()
                    .to_dict()
                )
                pred_tr = np.array([z_map.get(z, g_med) for z in zoning[tr]], dtype=np.float64)
                pred_va = np.array([z_map.get(z, g_med) for z in zoning[va]], dtype=np.float64)

            smear = compute_fold_smear(y_log[tr], pred_tr)
            smears.append(smear)
            oof_log[va] = pred_va
            oof_tl[va] = log_to_tl(pred_va, smear)
            oof_tl_ns[va] = log_to_tl(pred_va, 1.0)

        m = compute_metrics(y_log, y_tl, oof_log, oof_tl, ticari_mask, splits, smears, oof_tl_ns)
        out[bname] = (m, oof_log, oof_tl)
    return out


# =============================================================================
# 3. INNER SPATIAL CV TUNING (ZERO LEAKAGE)
# =============================================================================
def _build_inner_matrices(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    inner_groups: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    scale_numeric: bool,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    uniq = np.unique(inner_groups)
    n_splits = min(4, len(uniq))
    if n_splits >= 2:
        inner_splits = list(GroupKFold(n_splits=n_splits).split(X_tr, y_tr, groups=inner_groups))
    else:
        inner_splits = list(KFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE).split(X_tr))

    mats = []
    for itr, iva in inner_splits:
        prep = make_preprocessor(num_cols, cat_cols, scale_numeric=scale_numeric)
        X_itr = np.asarray(prep.fit_transform(X_tr.iloc[itr]), dtype=np.float64)
        X_iva = np.asarray(prep.transform(X_tr.iloc[iva]), dtype=np.float64)
        mats.append((X_itr, y_tr[itr], X_iva, y_tr[iva]))
    return mats


def _inner_rmse(
    model_family: str,
    params: dict[str, Any],
    mats: list,
    executor: ThreadPoolExecutor | None = None,
) -> float:
    def _fit_one(item: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> tuple[float, int]:
        X_itr, y_itr, X_iva, y_iva = item
        est = build_estimator(model_family, params, single_thread=True)
        est.fit(X_itr, y_itr)
        pred = np.asarray(est.predict(X_iva), dtype=np.float64)
        return float(np.sum((y_iva - pred) ** 2)), len(y_iva)

    if executor is not None and len(mats) > 1:
        results = list(executor.map(_fit_one, mats))
    else:
        results = [_fit_one(item) for item in mats]
    sq_sum = sum(r[0] for r in results)
    n_tot = sum(r[1] for r in results)
    return float(np.sqrt(sq_sum / max(n_tot, 1)))


def _build_inner_catboost_pools(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    inner_groups: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
) -> list[tuple[Pool, Pool, np.ndarray]]:
    uniq = np.unique(inner_groups)
    n_splits = min(4, len(uniq))
    if n_splits >= 2:
        inner_splits = list(GroupKFold(n_splits=n_splits).split(X_tr, y_tr, groups=inner_groups))
    else:
        inner_splits = list(KFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE).split(X_tr))

    pools: list[tuple[Pool, Pool, np.ndarray]] = []
    for itr, iva in inner_splits:
        imp = SimpleImputer(strategy="median")
        X_i_num = imp.fit_transform(X_tr.iloc[itr][num_cols])
        X_v_num = imp.transform(X_tr.iloc[iva][num_cols])
        df_i = pd.DataFrame(X_i_num, columns=num_cols, index=X_tr.iloc[itr].index)
        df_v = pd.DataFrame(X_v_num, columns=num_cols, index=X_tr.iloc[iva].index)
        for c in cat_cols:
            df_i[c] = X_tr.iloc[itr][c].fillna("MISSING").astype(str).str.strip()
            df_v[c] = X_tr.iloc[iva][c].fillna("MISSING").astype(str).str.strip()
        p_tr = Pool(df_i[num_cols + cat_cols], y_tr[itr], cat_features=cat_cols)
        p_va = Pool(df_v[num_cols + cat_cols], cat_features=cat_cols)
        pools.append((p_tr, p_va, y_tr[iva]))
    return pools


def tune_model_in_fold(
    model_family: str,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    inner_groups: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    fold_seed: int,
) -> tuple[dict[str, Any], float]:
    if model_family == "CatBoost":
        # Zero-leakage fast surrogate tuning with one_hot_max_size=20 across parallel inner folds,
        # then return best tree/reg hyperparams with max_ctr_complexity=1 for outer & final models.
        cb_pools = _build_inner_catboost_pools(X_tr, y_tr, inner_groups, num_cols, cat_cols)
        sampler = optuna.samplers.TPESampler(seed=fold_seed)
        study = optuna.create_study(direction="minimize", sampler=sampler)

        with ThreadPoolExecutor(max_workers=min(4, len(cb_pools))) as ex:
            def cb_objective(trial: optuna.Trial) -> float:
                p = {
                    "iterations": trial.suggest_int("iterations", 300, 650, step=50),
                    "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
                    "depth": trial.suggest_int("depth", 4, 6),
                    "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 3.0, 25.0, log=True),
                    "subsample": trial.suggest_float("subsample", 0.70, 1.0),
                    "rsm": trial.suggest_float("rsm", 0.60, 1.0),
                    "random_strength": trial.suggest_float("random_strength", 0.5, 2.5),
                    "one_hot_max_size": 20,
                    "thread_count": 1,
                }

                def _fit_cb(item: tuple[Pool, Pool, np.ndarray]) -> tuple[float, int]:
                    p_tr, p_va, y_iva = item
                    est = build_estimator("CatBoost", p, single_thread=True)
                    est.fit(p_tr)
                    pred = np.asarray(est.predict(p_va), dtype=np.float64)
                    return float(np.sum((y_iva - pred) ** 2)), len(y_iva)

                results = list(ex.map(_fit_cb, cb_pools))
                return float(np.sqrt(sum(r[0] for r in results) / max(sum(r[1] for r in results), 1)))

            study.optimize(cb_objective, n_trials=20, show_progress_bar=False)

        best_cb = dict(study.best_params)
        best_cb.pop("one_hot_max_size", None)
        best_cb["max_ctr_complexity"] = 1
        return best_cb, float(study.best_value)

    scale = model_family in {"Ridge", "ElasticNet"}
    mats = _build_inner_matrices(X_tr, y_tr, inner_groups, num_cols, cat_cols, scale_numeric=scale)

    if model_family == "Ridge":
        best_score, best_p = float("inf"), {"alpha": 10.0}
        for alpha in np.logspace(-1, np.log10(500.0), 30):
            p = {"alpha": float(alpha)}
            sc = _inner_rmse("Ridge", p, mats)
            if sc < best_score:
                best_score, best_p = sc, p
        return best_p, best_score

    if model_family == "ElasticNet":
        best_score, best_p = float("inf"), {"alpha": 0.05, "l1_ratio": 0.2}
        for alpha in np.logspace(-3, 1, 16):
            for l1_ratio in [0.05, 0.2, 0.4, 0.6, 0.8, 0.95]:
                p = {"alpha": float(alpha), "l1_ratio": float(l1_ratio)}
                sc = _inner_rmse("ElasticNet", p, mats)
                if sc < best_score:
                    best_score, best_p = sc, p
        return best_p, best_score

    n_trials_map = {
        "RandomForest": 20,
        "ExtraTrees": 20,
        "XGBoost": 25,
        "LightGBM": 35,
    }
    n_trials = n_trials_map[model_family]
    sampler = optuna.samplers.TPESampler(seed=fold_seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)

    with ThreadPoolExecutor(max_workers=min(4, len(mats))) as ex:
        def objective(trial: optuna.Trial) -> float:
            if model_family == "RandomForest":
                p = {
                    "n_estimators": 100,
                    "max_depth": trial.suggest_int("max_depth", 5, 18),
                    "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 6),
                    "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
                    "max_features": trial.suggest_float("max_features", 0.35, 1.0),
                }
            elif model_family == "ExtraTrees":
                p = {
                    "n_estimators": 100,
                    "max_depth": trial.suggest_int("max_depth", 6, 22),
                    "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
                    "min_samples_split": trial.suggest_int("min_samples_split", 2, 8),
                    "max_features": trial.suggest_float("max_features", 0.40, 1.0),
                }
            elif model_family == "XGBoost":
                p = {
                    "n_estimators": trial.suggest_int("n_estimators", 100, 350, step=50),
                    "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.10, log=True),
                    "max_depth": trial.suggest_int("max_depth", 2, 5),
                    "min_child_weight": trial.suggest_int("min_child_weight", 2, 12),
                    "subsample": trial.suggest_float("subsample", 0.65, 1.0),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.45, 0.95),
                    "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
                    "reg_lambda": trial.suggest_float("reg_lambda", 0.3, 20.0, log=True),
                    "gamma": trial.suggest_float("gamma", 0.0, 0.4),
                }
            elif model_family == "LightGBM":
                p = {
                    "n_estimators": trial.suggest_int("n_estimators", 100, 450, step=50),
                    "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.10, log=True),
                    "num_leaves": trial.suggest_int("num_leaves", 5, 20),
                    "max_depth": trial.suggest_int("max_depth", 3, 7),
                    "min_child_samples": trial.suggest_int("min_child_samples", 8, 25),
                    "subsample": trial.suggest_float("subsample", 0.65, 1.0),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.45, 0.95),
                    "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
                    "reg_lambda": trial.suggest_float("reg_lambda", 0.3, 20.0, log=True),
                }
            else:
                raise ValueError(model_family)
            return _inner_rmse(model_family, p, mats, executor=ex)

        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = dict(study.best_params)
    if model_family in {"RandomForest", "ExtraTrees"}:
        best_params["n_estimators"] = 400
    return best_params, float(study.best_value)


def aggregate_consensus_params(fold_params: list[dict[str, Any]], int_keys: set[str], log_keys: set[str]) -> dict[str, Any]:
    keys = list(fold_params[0].keys())
    cons: dict[str, Any] = {}
    for k in keys:
        vals = [fp[k] for fp in fold_params]
        if k in int_keys:
            cons[k] = int(round(float(np.median(vals))))
        elif k in log_keys:
            cons[k] = float(np.exp(np.median(np.log(np.maximum(vals, 1e-12)))))
        else:
            cons[k] = float(np.median(vals))
    return cons


# =============================================================================
# 4. CATBOOST OHE VS NATIVE CATEGORICAL CHECK
# =============================================================================
def check_catboost_ohe_vs_native(
    X: pd.DataFrame,
    y_log: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    splits_p1: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    oof_ohe = np.zeros(len(X), dtype=np.float64)
    oof_ohm = np.zeros(len(X), dtype=np.float64)
    oof_ctr1 = np.zeros(len(X), dtype=np.float64)

    def _run_cb_fold(fi: int, tr: np.ndarray, va: np.ndarray) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        prep_ohe = make_preprocessor(num_cols, cat_cols, scale_numeric=False)
        p_ohe = Pipeline([("prep", prep_ohe), ("model", build_estimator("CatBoost", {"thread_count": 1}, single_thread=True))])
        p_ohe.fit(X.iloc[tr], y_log[tr])
        pr_ohe = np.asarray(p_ohe.predict(X.iloc[va]), dtype=np.float64)

        p_ohm = CatBoostNativeWrapper(num_cols=num_cols, cat_cols=cat_cols, params={"one_hot_max_size": 20, "thread_count": 1})
        p_ohm.fit(X.iloc[tr], y_log[tr])
        pr_ohm = p_ohm.predict(X.iloc[va])

        p_ctr1 = CatBoostNativeWrapper(num_cols=num_cols, cat_cols=cat_cols, params={"max_ctr_complexity": 1, "thread_count": 1})
        p_ctr1.fit(X.iloc[tr], y_log[tr])
        pr_ctr1 = p_ctr1.predict(X.iloc[va])
        return fi, pr_ohe, pr_ohm, pr_ctr1

    with ThreadPoolExecutor(max_workers=min(len(splits_p1), MAX_WORKERS)) as ex:
        for fi, pr_ohe, pr_ohm, pr_ctr1 in ex.map(lambda args: _run_cb_fold(*args), [(i, tr, va) for i, (tr, va) in enumerate(splits_p1)]):
            va = splits_p1[fi][1]
            oof_ohe[va] = pr_ohe
            oof_ohm[va] = pr_ohm
            oof_ctr1[va] = pr_ctr1

    r_ohe = float(root_mean_squared_error(y_log, oof_ohe))
    r_ohm = float(root_mean_squared_error(y_log, oof_ohm))
    r_ctr1 = float(root_mean_squared_error(y_log, oof_ctr1))
    diff = r_ohe - r_ctr1
    chosen = "Native_CTR1" if diff >= 0.005 else "OneHotEncoder"
    return {
        "ohe_RMSE_log": round(r_ohe, 6),
        "ohe_R2_log": round(float(r2_score(y_log, oof_ohe)), 6),
        "native_ohm20_RMSE_log": round(r_ohm, 6),
        "native_ohm20_R2_log": round(float(r2_score(y_log, oof_ohm)), 6),
        "native_ctr1_RMSE_log": round(r_ctr1, 6),
        "native_ctr1_R2_log": round(float(r2_score(y_log, oof_ctr1)), 6),
        "rmse_improvement_ctr1_vs_ohe": round(diff, 6),
        "chosen": chosen,
        "note": f"Native max_ctr_complexity=1 beats OHE by {diff:.4f} RMSE_log (threshold 0.005 met: {diff >= 0.005}).",
    }


# =============================================================================
# 5. LEAK-FREE ENSEMBLES (SIMPLEX WEIGHTED + RIDGE-CV STACKING)
# =============================================================================
def _get_inner_splits_for_protocol(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    groups_tr: np.ndarray | None,
    protocol_name: str,
) -> list[tuple[np.ndarray, np.ndarray]]:
    if protocol_name == "P4_Random" or groups_tr is None:
        return list(KFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE).split(X_tr))
    uniq = np.unique(groups_tr)
    n_sp = min(5 if protocol_name == "P3_LODO" else 4, len(uniq))
    if n_sp >= 2:
        return list(GroupKFold(n_splits=n_sp).split(X_tr, y_tr, groups=groups_tr))
    return list(KFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE).split(X_tr))


def solve_simplex_weights(Z: np.ndarray, y: np.ndarray) -> np.ndarray:
    m = Z.shape[1]
    w0 = np.full(m, 1.0 / m, dtype=np.float64)

    def loss(w: np.ndarray) -> float:
        diff = y - Z @ w
        return float(np.mean(diff * diff))

    res = minimize(
        loss,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-10, "maxiter": 500},
    )
    w = np.clip(res.x if res.success else w0, 0.0, 1.0)
    return w / float(w.sum())


def eval_ensembles_protocol(
    protocol_name: str,
    member_specs: list[tuple[str, str, dict[str, Any]]],
    X: pd.DataFrame,
    y_log: np.ndarray,
    y_tl: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    splits: list[tuple[np.ndarray, np.ndarray]],
    groups: np.ndarray | None,
    ticari_mask: np.ndarray,
    fold_member_params: list[dict[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    n = len(X)
    m = len(member_specs)
    oof_w_log = np.zeros(n, dtype=np.float64)
    oof_w_tl = np.zeros(n, dtype=np.float64)
    oof_w_tl_ns = np.zeros(n, dtype=np.float64)
    oof_s_log = np.zeros(n, dtype=np.float64)
    oof_s_tl = np.zeros(n, dtype=np.float64)
    oof_s_tl_ns = np.zeros(n, dtype=np.float64)
    smears_w: list[float] = []
    smears_s: list[float] = []
    fold_weights: list[np.ndarray] = []
    cached_weighted_trend: list[tuple[np.ndarray, np.ndarray]] = []

    # Prepare all inner splits upfront and run all member fits concurrently
    inner_splits_all = [
        _get_inner_splits_for_protocol(X.iloc[tr], y_log[tr], None if groups is None else groups[tr], protocol_name)
        for tr, _ in splits
    ]
    Z_inners = [np.zeros((len(tr), m), dtype=np.float64) for tr, _ in splits]
    Z_vas = [np.zeros((len(va), m), dtype=np.float64) for _, va in splits]

    tasks: list[tuple[int, int | None, int, str, dict[str, Any], np.ndarray, np.ndarray]] = []
    for fi, (tr, va) in enumerate(splits):
        for j, (mname, fam, cons_p) in enumerate(member_specs):
            p = fold_member_params[fi][mname] if fold_member_params is not None else cons_p
            for k_in, (itr, iva) in enumerate(inner_splits_all[fi]):
                tasks.append((fi, k_in, j, fam, p, tr[itr], tr[iva]))
            tasks.append((fi, None, j, fam, p, tr, va))

    def _fit_pred_task(
        t: tuple[int, int | None, int, str, dict[str, Any], np.ndarray, np.ndarray]
    ) -> tuple[int, int | None, int, np.ndarray]:
        fi, k_in, j, fam, p, idx_fit, idx_eval = t
        pipe = make_pipeline(fam, num_cols, cat_cols, p, single_thread=True)
        pipe.fit(X.iloc[idx_fit], y_log[idx_fit])
        preds = np.asarray(pipe.predict(X.iloc[idx_eval]), dtype=np.float64)
        return fi, k_in, j, preds

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for fi, k_in, j, preds in ex.map(_fit_pred_task, tasks):
            if k_in is None:
                Z_vas[fi][:, j] = preds
            else:
                iva = inner_splits_all[fi][k_in][1]
                Z_inners[fi][iva, j] = preds

    for fi, (tr, va) in enumerate(splits):
        Z_inner = Z_inners[fi]
        Z_va = Z_vas[fi]

        # Weighted simplex blend
        w = solve_simplex_weights(Z_inner, y_log[tr])
        fold_weights.append(w)
        pred_tr_w = Z_inner @ w
        pred_va_w = Z_va @ w
        cached_weighted_trend.append((pred_tr_w, pred_va_w))
        sm_w = compute_fold_smear(y_log[tr], pred_tr_w)
        smears_w.append(sm_w)
        oof_w_log[va] = pred_va_w
        oof_w_tl[va] = log_to_tl(pred_va_w, sm_w)
        oof_w_tl_ns[va] = log_to_tl(pred_va_w, 1.0)

        # RidgeCV stacking meta-learner
        meta = RidgeCV(alphas=np.logspace(-2, 3, 25))
        meta.fit(Z_inner, y_log[tr])
        pred_tr_s = meta.predict(Z_inner)
        pred_va_s = meta.predict(Z_va)
        sm_s = compute_fold_smear(y_log[tr], pred_tr_s)
        smears_s.append(sm_s)
        oof_s_log[va] = pred_va_s
        oof_s_tl[va] = log_to_tl(pred_va_s, sm_s)
        oof_s_tl_ns[va] = log_to_tl(pred_va_s, 1.0)

    mean_w = np.mean(fold_weights, axis=0)
    mean_w = mean_w / float(mean_w.sum())

    cached_member_trends: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
        mname: [(Z_inners[fi][:, j].copy(), Z_vas[fi][:, j].copy()) for fi in range(len(splits))]
        for j, (mname, _, _) in enumerate(member_specs)
    }

    return {
        "Ensemble_Weighted": {
            "metrics": compute_metrics(y_log, y_tl, oof_w_log, oof_w_tl, ticari_mask, splits, smears_w, oof_w_tl_ns),
            "oof_log": oof_w_log,
            "oof_tl": oof_w_tl,
            "mean_weights": mean_w,
            "fold_weights": [fw.tolist() for fw in fold_weights],
            "mean_duan_smear": float(np.mean(smears_w)),
            "cached_trend": cached_weighted_trend,
            "cached_member_trends": cached_member_trends,
        },
        "Ensemble_Stacking_RidgeCV": {
            "metrics": compute_metrics(y_log, y_tl, oof_s_log, oof_s_tl, ticari_mask, splits, smears_s, oof_s_tl_ns),
            "oof_log": oof_s_log,
            "oof_tl": oof_s_tl,
            "mean_duan_smear": float(np.mean(smears_s)),
        },
    }


# =============================================================================
# 6. EXPLICIT SPATIAL BENCHMARK: REGRESSION KRIGING HYBRID (PYKRIGE)
# =============================================================================
def _fit_predict_ok(
    coords_tr: np.ndarray,
    res_tr: np.ndarray,
    coords_va: np.ndarray,
    variogram_model: str,
) -> np.ndarray:
    # Small deterministic jitter check only if exact duplicate coordinate pairs exist
    ok = OrdinaryKriging(
        coords_tr[:, 0],
        coords_tr[:, 1],
        res_tr,
        variogram_model=variogram_model,
        pseudo_inv=True,
        verbose=False,
        enable_plotting=False,
    )
    z_pred, _ = ok.execute("points", coords_va[:, 0], coords_va[:, 1])
    arr = np.asarray(z_pred, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite OK predictions for variogram={variogram_model}")
    return arr


def eval_regression_kriging_protocol(
    protocol_name: str,
    trend_kind: str,
    trend_family: str | None,
    trend_params: dict[str, Any] | None,
    member_specs: list[tuple[str, str, dict[str, Any]]] | None,
    ens_weights: np.ndarray | None,
    X: pd.DataFrame,
    coords: np.ndarray,
    y_log: np.ndarray,
    y_tl: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    splits: list[tuple[np.ndarray, np.ndarray]],
    groups: np.ndarray | None,
    ticari_mask: np.ndarray,
    cached_trend: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, list[str]]:
    n = len(X)
    oof_log = np.zeros(n, dtype=np.float64)
    oof_tl = np.zeros(n, dtype=np.float64)
    oof_tl_ns = np.zeros(n, dtype=np.float64)
    smears: list[float] = []
    chosen_vars: list[str] = []

    def _fit_pred_trend(X_fit: pd.DataFrame, y_fit: np.ndarray, X_eval: pd.DataFrame) -> np.ndarray:
        if trend_kind == "ensemble":
            assert member_specs is not None and ens_weights is not None
            pred = np.zeros(len(X_eval), dtype=np.float64)
            for w, (_, fam, p) in zip(ens_weights, member_specs):
                if w <= 1e-12:
                    continue
                pipe = make_pipeline(fam, num_cols, cat_cols, p, single_thread=True)
                pipe.fit(X_fit, y_fit)
                pred += w * np.asarray(pipe.predict(X_eval), dtype=np.float64)
            return pred
        assert trend_family is not None
        pipe = make_pipeline(trend_family, num_cols, cat_cols, trend_params, single_thread=True)
        pipe.fit(X_fit, y_fit)
        return np.asarray(pipe.predict(X_eval), dtype=np.float64)

    for fi, (tr, va) in enumerate(splits):
        g_tr = None if groups is None else groups[tr]
        inner_splits = _get_inner_splits_for_protocol(X.iloc[tr], y_log[tr], g_tr, protocol_name)

        if cached_trend is not None:
            trend_tr_oof, trend_va = cached_trend[fi]
        else:
            trend_tr_oof = np.zeros(len(tr), dtype=np.float64)
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futs_in = [
                    (iva, ex.submit(_fit_pred_trend, X.iloc[tr].iloc[itr], y_log[tr][itr], X.iloc[tr].iloc[iva]))
                    for itr, iva in inner_splits
                ]
                fut_va = ex.submit(_fit_pred_trend, X.iloc[tr], y_log[tr], X.iloc[va])
                for iva, f_in in futs_in:
                    trend_tr_oof[iva] = f_in.result()
                trend_va = fut_va.result()

        res_tr_oof = y_log[tr] - trend_tr_oof

        # Select spherical vs exponential variogram strictly inside training fold via inner CV
        best_v = "spherical"
        best_v_rmse = float("inf")
        for vmodel in ["spherical", "exponential"]:
            sq = []
            cnt = 0
            ok_flag = True
            for itr, iva in inner_splits:
                try:
                    k_pred = _fit_predict_ok(
                        coords[tr][itr],
                        res_tr_oof[itr],
                        coords[tr][iva],
                        vmodel,
                    )
                    sq.append(float(np.sum((res_tr_oof[iva] - k_pred) ** 2)))
                    cnt += len(iva)
                except Exception:
                    ok_flag = False
                    break
            if ok_flag and cnt > 0:
                v_rmse = float(np.sqrt(sum(sq) / cnt))
                if v_rmse < best_v_rmse:
                    best_v_rmse = v_rmse
                    best_v = vmodel

        chosen_vars.append(best_v)

        try:
            krig_va = _fit_predict_ok(coords[tr], res_tr_oof, coords[va], best_v)
        except Exception:
            krig_va = np.zeros(len(va), dtype=np.float64)

        pred_va = trend_va + krig_va
        smear = compute_fold_smear(y_log[tr], trend_tr_oof)
        smears.append(smear)
        oof_log[va] = pred_va
        oof_tl[va] = log_to_tl(pred_va, smear)
        oof_tl_ns[va] = log_to_tl(pred_va, 1.0)

    metrics = compute_metrics(y_log, y_tl, oof_log, oof_tl, ticari_mask, splits, smears, oof_tl_ns)
    return metrics, oof_log, oof_tl, chosen_vars


# =============================================================================
# 6B. OPTIONAL SPATIAL BENCHMARK: GPBOOST (EXPONENTIAL GP + BOOSTED TREES)
# =============================================================================
def eval_gpboost_protocol(
    X: pd.DataFrame,
    coords: np.ndarray,
    y_log: np.ndarray,
    y_tl: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    splits: list[tuple[np.ndarray, np.ndarray]],
    ticari_mask: np.ndarray,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Evaluate Gaussian-Process Boosting (exponential spatial kernel on km coords)."""
    n = len(X)
    oof_log = np.zeros(n, dtype=np.float64)
    oof_tl = np.zeros(n, dtype=np.float64)
    oof_tl_ns = np.zeros(n, dtype=np.float64)
    smears: list[float] = []
    coords_km = coords / 1000.0

    gpb_params = {
        "objective": "regression_l2",
        "learning_rate": 0.03,
        "max_depth": 3,
        "num_leaves": 6,
        "min_data_in_leaf": 15,
        "feature_fraction": 0.70,
        "bagging_freq": 0,
        "lambda_l2": 10.0,
        "leaves_newton_update": True,
        "seed": RANDOM_STATE,
        "num_threads": 1,
        "verbose": -1,
    }

    for tr, va in splits:
        prep = make_preprocessor(num_cols, cat_cols, scale_numeric=False)
        X_tr_t = np.asarray(prep.fit_transform(X.iloc[tr]), dtype=np.float64)
        X_va_t = np.asarray(prep.transform(X.iloc[va]), dtype=np.float64)
        y_mean = float(np.mean(y_log[tr]))

        gp_model = gpb.GPModel(
            gp_coords=coords_km[tr],
            cov_function="exponential",
            likelihood="gaussian",
            num_parallel_threads=1,
        )
        ds_tr = gpb.Dataset(X_tr_t, label=y_log[tr] - y_mean)
        bst = gpb.train(
            params=gpb_params,
            train_set=ds_tr,
            gp_model=gp_model,
            num_boost_round=120,
        )

        pred_tr_dict = bst.predict(
            data=X_tr_t,
            gp_coords_pred=coords_km[tr],
            pred_latent=True,
        )
        # Use fixed-effect training predictions for conservative Duan smearing
        pred_tr_fe = np.asarray(pred_tr_dict["fixed_effect"], dtype=np.float64) + y_mean
        smear = compute_fold_smear(y_log[tr], pred_tr_fe)
        smears.append(smear)

        pred_va_dict = bst.predict(
            data=X_va_t,
            gp_coords_pred=coords_km[va],
            pred_latent=False,
        )
        if pred_va_dict.get("response_mean") is not None:
            pred_va = np.asarray(pred_va_dict["response_mean"], dtype=np.float64) + y_mean
        else:
            pred_va = (
                np.asarray(pred_va_dict["fixed_effect"], dtype=np.float64)
                + np.asarray(pred_va_dict["random_effect_mean"], dtype=np.float64)
                + y_mean
            )
        assert np.isfinite(pred_va).all(), "Non-finite GPBoost predictions detected."
        oof_log[va] = pred_va
        oof_tl[va] = log_to_tl(pred_va, smear)
        oof_tl_ns[va] = log_to_tl(pred_va, 1.0)

    metrics = compute_metrics(y_log, y_tl, oof_log, oof_tl, ticari_mask, splits, smears, oof_tl_ns)
    return metrics, oof_log, oof_tl


# =============================================================================
# 7. RESIDUAL MORAN'S I
# =============================================================================
def compute_residual_moran(
    coords: np.ndarray,
    y_log: np.ndarray,
    oof_dict_p1: dict[str, np.ndarray],
) -> pd.DataFrame:
    w = KNN.from_array(coords, k=6)
    w.transform = "r"

    rows = []
    np.random.seed(RANDOM_STATE)
    m_raw = Moran(y_log, w, permutations=999)
    raw_i = float(m_raw.I)
    rows.append(
        {
            "Model": "Raw_Target_log_unit_tl_m2",
            "Moran_I": round(raw_i, 4),
            "Expected_I": round(float(m_raw.EI), 4),
            "z_sim": round(float(m_raw.z_sim), 4),
            "p_sim": round(float(m_raw.p_sim), 4),
            "Pct_Reduction_vs_Raw": 0.0,
        }
    )

    for mname, oof_pred in oof_dict_p1.items():
        resid = y_log - oof_pred
        np.random.seed(RANDOM_STATE)
        m_r = Moran(resid, w, permutations=999)
        mi = float(m_r.I)
        pct_red = ((raw_i - mi) / raw_i) * 100.0 if abs(raw_i) > 1e-12 else 0.0
        rows.append(
            {
                "Model": mname,
                "Moran_I": round(mi, 4),
                "Expected_I": round(float(m_r.EI), 4),
                "z_sim": round(float(m_r.z_sim), 4),
                "p_sim": round(float(m_r.p_sim), 4),
                "Pct_Reduction_vs_Raw": round(pct_red, 2),
            }
        )
    return pd.DataFrame(rows)


# =============================================================================
# 8. CONFORMALIZED QUANTILE REGRESSION (CQR — P10/P50/P90) + OOD DETECTOR
# =============================================================================
def _make_quantile_lgbm_pipe(alpha: float, num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    prep = make_preprocessor(num_cols, cat_cols, scale_numeric=False)
    est = LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=200,
        learning_rate=0.04,
        num_leaves=10,
        min_child_samples=12,
        reg_lambda=5.0,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbosity=-1,
    )
    return Pipeline([("prep", prep), ("model", est)])


def run_cqr_spatial_cv(
    X: pd.DataFrame,
    y_log: np.ndarray,
    y_tl: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    splits_p1: list[tuple[np.ndarray, np.ndarray]],
    spatial_blocks: np.ndarray,
) -> tuple[YalovaCQRBundleV2, dict[str, np.ndarray], dict[str, Any]]:
    n = len(X)
    q10_raw = np.zeros(n, dtype=np.float64)
    q50_raw = np.zeros(n, dtype=np.float64)
    q90_raw = np.zeros(n, dtype=np.float64)
    p10_cqr = np.zeros(n, dtype=np.float64)
    p90_cqr = np.zeros(n, dtype=np.float64)
    q_hat_folds: list[float] = []

    alphas = [0.10, 0.50, 0.90]

    for tr, va in splits_p1:
        inner_splits = _get_inner_splits_for_protocol(X.iloc[tr], y_log[tr], spatial_blocks[tr], "P1_SpatialBlock")
        in_preds = np.zeros((len(tr), 3), dtype=np.float64)
        for itr, iva in inner_splits:
            for ai, a in enumerate(alphas):
                qm = _make_quantile_lgbm_pipe(a, num_cols, cat_cols)
                qm.fit(X.iloc[tr].iloc[itr], y_log[tr][itr])
                in_preds[iva, ai] = qm.predict(X.iloc[tr].iloc[iva])
        in_preds = np.sort(in_preds, axis=1)
        E_tr = np.maximum(in_preds[:, 0] - y_log[tr], y_log[tr] - in_preds[:, 2])
        q_level = min(1.0, float(np.ceil((len(E_tr) + 1) * CQR_TARGET_COVERAGE) / len(E_tr)))
        q_hat_f = float(np.quantile(E_tr, q_level))
        q_hat_folds.append(q_hat_f)

        va_preds = np.zeros((len(va), 3), dtype=np.float64)
        for ai, a in enumerate(alphas):
            qm = _make_quantile_lgbm_pipe(a, num_cols, cat_cols)
            qm.fit(X.iloc[tr], y_log[tr])
            va_preds[:, ai] = qm.predict(X.iloc[va])
        va_preds = np.sort(va_preds, axis=1)

        q10_raw[va] = va_preds[:, 0]
        q50_raw[va] = va_preds[:, 1]
        q90_raw[va] = va_preds[:, 2]
        p10_cqr[va] = va_preds[:, 0] - q_hat_f
        p90_cqr[va] = va_preds[:, 2] + q_hat_f

    # Metrics
    uncal_cov = float(np.mean((y_log >= q10_raw) & (y_log <= q90_raw)))
    cqr_cov = float(np.mean((y_log >= p10_cqr) & (y_log <= p90_cqr)))

    q10_raw_tl = log_to_tl(q10_raw, 1.0)
    q90_raw_tl = log_to_tl(q90_raw, 1.0)
    p10_tl = log_to_tl(p10_cqr, 1.0)
    p50_tl = log_to_tl(q50_raw, 1.0)
    p90_tl = log_to_tl(p90_cqr, 1.0)

    cqr_cov_tl = float(np.mean((y_tl >= p10_tl) & (y_tl <= p90_tl)))

    # Global OOF q_hat for deployment bundle
    E_oof = np.maximum(q10_raw - y_log, y_log - q90_raw)
    q_level_g = min(1.0, float(np.ceil((len(E_oof) + 1) * CQR_TARGET_COVERAGE) / len(E_oof)))
    q_hat_global = float(np.quantile(E_oof, q_level_g))

    summary = {
        "nominal_coverage": CQR_TARGET_COVERAGE,
        "uncalibrated_coverage_pct": round(uncal_cov * 100.0, 2),
        "cqr_coverage_log_pct": round(cqr_cov * 100.0, 2),
        "cqr_coverage_tl_pct": round(cqr_cov_tl * 100.0, 2),
        "q_hat_fold_mean": round(float(np.mean(q_hat_folds)), 4),
        "q_hat_fold_std": round(float(np.std(q_hat_folds, ddof=0)), 4),
        "q_hat_folds": [round(float(x), 4) for x in q_hat_folds],
        "q_hat_global_oof": round(q_hat_global, 4),
        "uncalibrated_median_width_tl": round(float(np.median(q90_raw_tl - q10_raw_tl)), 1),
        "cqr_median_width_tl": round(float(np.median(p90_tl - p10_tl)), 1),
        "uncalibrated_median_ratio_p90_p10": round(float(np.median(q90_raw_tl / np.maximum(q10_raw_tl, 1.0))), 2),
        "cqr_median_ratio_p90_p10": round(float(np.median(p90_tl / np.maximum(p10_tl, 1.0))), 2),
    }

    # Fit full-data quantile models
    q10_full = _make_quantile_lgbm_pipe(0.10, num_cols, cat_cols).fit(X, y_log)
    q50_full = _make_quantile_lgbm_pipe(0.50, num_cols, cat_cols).fit(X, y_log)
    q90_full = _make_quantile_lgbm_pipe(0.90, num_cols, cat_cols).fit(X, y_log)

    # Fit OOD detector (leave-one-out k=5 distances on 23 standardized numeric features)
    ood_imp = SimpleImputer(strategy="median")
    ood_scl = StandardScaler()
    X_num_s = ood_scl.fit_transform(ood_imp.fit_transform(X[num_cols]))
    ood_nn = NearestNeighbors(n_neighbors=5, metric="euclidean").fit(X_num_s)
    dists_loo, _ = ood_nn.kneighbors(X_num_s, n_neighbors=6)
    mean_loo_dist = dists_loo[:, 1:].mean(axis=1)
    ood_p95 = float(np.quantile(mean_loo_dist, 0.95))
    ood_p99 = float(np.quantile(mean_loo_dist, 0.99))

    summary["ood_p95_knn5_dist"] = round(ood_p95, 4)
    summary["ood_p99_knn5_dist"] = round(ood_p99, 4)
    summary["ood_median_knn5_dist"] = round(float(np.median(mean_loo_dist)), 4)

    bundle = YalovaCQRBundleV2(
        q10_model=q10_full,
        q50_model=q50_full,
        q90_model=q90_full,
        q_hat=q_hat_global,
        alpha=1.0 - CQR_TARGET_COVERAGE,
        num_cols=num_cols,
        cat_cols=cat_cols,
        ood_imputer=ood_imp,
        ood_scaler=ood_scl,
        ood_nn=ood_nn,
        ood_p95=ood_p95,
        ood_p99=ood_p99,
        summary_metrics=summary,
    )

    oof_arrays = {
        "q10_raw_log": q10_raw,
        "q50_raw_log": q50_raw,
        "q90_raw_log": q90_raw,
        "p10_cqr_log": p10_cqr,
        "p90_cqr_log": p90_cqr,
        "p10_cqr_tl": p10_tl,
        "p50_tl": p50_tl,
        "p90_cqr_tl": p90_tl,
    }
    return bundle, oof_arrays, summary


# =============================================================================
# 9. PUBLICATION FIGURES (300 DPI)
# =============================================================================
def generate_figures(
    comp_df: pd.DataFrame,
    lodo_df: pd.DataFrame,
    moran_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    shap_values: np.ndarray,
    shap_imp_df: pd.DataFrame,
    X_full: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    winner_name: str,
    cqr_summary: dict[str, Any],
) -> None:
    # 1. model_comparison_v2.png (2 panels)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2))
    df_plot = comp_df.sort_values("P1_R2_log", ascending=True).copy()
    colors = ["#c0392b" if m == winner_name else "#2b6cb0" if "Ensemble" in m else "#5b8db8" if "Tuned" in m or "Kriging" in m else "#94a3b8" for m in df_plot["Model"]]

    y_pos = np.arange(len(df_plot))
    axes[0].barh(y_pos, df_plot["P1_R2_log"], xerr=df_plot["P1_R2_log_fold_std"], color=colors, capsize=2.5, alpha=0.92, edgecolor="white")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(df_plot["Model"], fontsize=8)
    axes[0].set_xlabel("P1 Spatial Block CV R² (log1p TL/m²) ± Fold Std")
    axes[0].set_title("A. Primary Spatial Block CV Performance")
    for idx, val in enumerate(df_plot["P1_R2_log"]):
        axes[0].text(max(val, 0.0) + 0.012, idx, f"{val:.3f}", va="center", fontsize=7.5)

    # Panel B: Multi-protocol R2_log (P4 Random vs P1 Spatial Block vs P2 Buffer 1500m vs P3 LODO)
    key_models = [
        m for m in [
            "Ridge_Tuned",
            "RandomForest_Tuned",
            "ExtraTrees_Tuned",
            "XGBoost_Tuned",
            "LightGBM_Tuned",
            "CatBoost_Tuned",
            "Ensemble_Weighted",
            "Regression_Kriging_Hybrid",
            "GPBoost_Spatial",
        ]
        if m in comp_df["Model"].values
    ]
    sub = comp_df.set_index("Model").loc[key_models]
    x = np.arange(len(key_models))
    bw = 0.20
    axes[1].bar(x - 1.5 * bw, sub["P4_R2_log"], width=bw, label="P4 Random (diagnostic)", color="#94a3b8")
    axes[1].bar(x - 0.5 * bw, sub["P1_R2_log"], width=bw, label="P1 Spatial Block", color="#1d4ed8")
    axes[1].bar(x + 0.5 * bw, sub["P2_R2_log"], width=bw, label="P2 Buffer 1500m", color="#0d9488")
    axes[1].bar(x + 1.5 * bw, sub["P3_R2_log"], width=bw, label="P3 LODO (6 districts)", color="#d97706")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([m.replace("_Tuned", "").replace("Regression_Kriging_Hybrid", "RegKriging").replace("Ensemble_Weighted", "Ensemble").replace("GPBoost_Spatial", "GPBoost") for m in key_models], rotation=28, ha="right", fontsize=8)
    axes[1].set_ylabel("Pooled OOF R² (log1p TL/m²)")
    axes[1].set_title("B. Spatial Leakage Gap Across 4 CV Protocols")
    axes[1].legend(fontsize=8, loc="lower right", frameon=True)
    axes[1].set_ylim(0.0, min(1.0, float(sub[["P4_R2_log", "P1_R2_log", "P2_R2_log", "P3_R2_log"]].max().max()) + 0.10))

    fig.suptitle(f"Yalova Land Valuation v2.0.0 — Model Comparison (Winner: {winner_name})", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(FIG_V2_DIR, "model_comparison_v2.png"))
    plt.close(fig)

    # 2. model_diagnostics_v2.png (3 panels)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    y_tl = oof_df["y_tl"].to_numpy()
    p_tl = oof_df["pred_tl"].to_numpy()
    y_lg = oof_df["y_log"].to_numpy()
    p_lg = oof_df["pred_log"].to_numpy()
    p10_lg = np.log1p(oof_df["p10_cqr_tl"].to_numpy())
    p90_lg = np.log1p(oof_df["p90_cqr_tl"].to_numpy())
    resid_lg = y_lg - p_lg

    # Panel A: Actual vs Predicted TL/m2
    lim_tl = max(float(y_tl.max()), float(p_tl.max())) * 1.05
    axes[0].scatter(y_tl, p_tl, s=18, alpha=0.65, color="#1d4ed8", edgecolors="white", linewidth=0.3)
    axes[0].plot([0, lim_tl], [0, lim_tl], "--", color="#dc2626", lw=1.3, label="1:1 Line")
    axes[0].set_xlabel("Actual Unit Price (TL/m²)")
    axes[0].set_ylabel("Predicted Unit Price (TL/m²)")
    axes[0].set_title(f"A. Actual vs Predicted (TL/m²)\nR²={r2_score(y_tl, p_tl):.3f} | MAE={mean_absolute_error(y_tl, p_tl):,.0f} TL")
    axes[0].legend(fontsize=8)

    # Panel B: log1p space with CQR P10-P90 intervals
    yerr_lo = np.maximum(p_lg - p10_lg, 0.0)
    yerr_hi = np.maximum(p90_lg - p_lg, 0.0)
    covered = (y_lg >= p10_lg) & (y_lg <= p90_lg)
    axes[1].errorbar(y_lg[covered], p_lg[covered], yerr=[yerr_lo[covered], yerr_hi[covered]], fmt="o", markersize=2.8, alpha=0.35, color="#0d9488", ecolor="#99f6e4", elinewidth=0.9, label=f"Covered ({covered.mean()*100:.1f}%)")
    axes[1].errorbar(y_lg[~covered], p_lg[~covered], yerr=[yerr_lo[~covered], yerr_hi[~covered]], fmt="o", markersize=3.2, alpha=0.7, color="#dc2626", ecolor="#fecaca", elinewidth=0.9, label=f"Outside ({(~covered).mean()*100:.1f}%)")
    lim_l = [min(y_lg.min(), p_lg.min()) - 0.2, max(y_lg.max(), p_lg.max()) + 0.2]
    axes[1].plot(lim_l, lim_l, "--", color="#111827", lw=1.2)
    axes[1].set_xlim(lim_l)
    axes[1].set_ylim(lim_l)
    axes[1].set_xlabel("Actual log1p(TL/m²)")
    axes[1].set_ylabel("Predicted log1p(TL/m²) ± CQR P10–P90")
    axes[1].set_title(f"B. Log-Space Fit & CQR Intervals\nTarget 80% | Achieved {cqr_summary['cqr_coverage_log_pct']:.1f}%")
    axes[1].legend(fontsize=8, loc="upper left")

    # Panel C: Residual histogram
    sns.histplot(resid_lg, bins=26, kde=True, color="#2563eb", alpha=0.55, ax=axes[2])
    axes[2].axvline(0.0, color="#dc2626", linestyle="--", lw=1.3)
    axes[2].axvline(float(np.mean(resid_lg)), color="#0d9488", linestyle=":", lw=1.5, label=f"Mean={np.mean(resid_lg):.3f}")
    axes[2].set_xlabel("OOF Residual: Actual − Predicted [log1p(TL/m²)]")
    axes[2].set_ylabel("Count")
    axes[2].set_title(f"C. Spatial Block OOF Residuals\nRMSE={root_mean_squared_error(y_lg, p_lg):.3f} | MedAE={np.median(np.abs(y_tl-p_tl)):,.0f} TL")
    axes[2].legend(fontsize=8)

    fig.suptitle(f"Diagnostic Suite — {winner_name} (P1 Spatial Block CV, N={len(oof_df)})", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG_V2_DIR, "model_diagnostics_v2.png"))
    plt.close(fig)

    # 3. lodo_district_performance_v2.png
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))
    xd = np.arange(len(lodo_df))
    labels_d = [f"{r['District']}\n(n={int(r['n'])})" for _, r in lodo_df.iterrows()]
    c_r2 = ["#0d9488" if v >= 0.5 else "#d97706" if v >= 0.25 else "#dc2626" for v in lodo_df["R2_log"]]
    axes[0].bar(xd, lodo_df["R2_log"], color=c_r2, edgecolor="white")
    axes[0].axhline(0.0, color="#111827", lw=0.8)
    axes[0].set_xticks(xd)
    axes[0].set_xticklabels(labels_d, fontsize=8.5)
    axes[0].set_ylabel("LODO R² (log1p TL/m²)")
    axes[0].set_title("A. Leave-One-District-Out R² (log space)")
    for i, v in enumerate(lodo_df["R2_log"]):
        axes[0].text(i, v + (0.02 if v >= 0 else -0.05), f"{v:.3f}", ha="center", fontsize=8)

    ax2 = axes[1].twinx()
    axes[1].bar(xd - 0.18, lodo_df["MAE_TL"], width=0.35, color="#1d4ed8", label="MAE (TL/m²)")
    ax2.bar(xd + 0.18, lodo_df["MAPE_pct"], width=0.35, color="#d97706", alpha=0.85, label="MAPE (%)")
    axes[1].set_xticks(xd)
    axes[1].set_xticklabels(labels_d, fontsize=8.5)
    axes[1].set_ylabel("MAE (TL/m²)", color="#1d4ed8")
    ax2.set_ylabel("MAPE (%)", color="#b45309")
    axes[1].set_title("B. LODO Error Magnitude by District")
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    ax2.spines["top"].set_visible(False)

    fig.suptitle(f"Leave-One-District-Out (LODO) Generalization — {winner_name}", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(FIG_V2_DIR, "lodo_district_performance_v2.png"))
    plt.close(fig)

    # 4. residual_moran_comparison_v2.png
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    mdf = moran_df.copy().iloc[::-1]
    ym = np.arange(len(mdf))
    cm = ["#dc2626" if "Raw_Target" in m else "#0d9488" if m == winner_name else "#1d4ed8" if m == "Regression_Kriging_Hybrid" else "#64748b" for m in mdf["Model"]]
    ax.barh(ym, mdf["Moran_I"], color=cm, edgecolor="white", alpha=0.92)
    ax.axvline(0.0, color="#111827", lw=0.9)
    ax.set_yticks(ym)
    ax.set_yticklabels(mdf["Model"], fontsize=8.5)
    ax.set_xlabel("Global Moran's I (KNN k=6, row-standardized, 999 permutations)")
    ax.set_title("Residual Spatial Autocorrelation Reduction (P1 Spatial Block CV)")
    for idx, (_, r) in enumerate(mdf.iterrows()):
        sig = "*" if r["p_sim"] < 0.05 else "ns"
        txt = f"{r['Moran_I']:.4f} (p={r['p_sim']:.3f}, {sig})"
        xpos = max(float(r["Moran_I"]), 0.0) + 0.012
        ax.text(xpos, idx, txt, va="center", fontsize=7.6)
    ax.set_xlim(min(-0.08, float(mdf["Moran_I"].min()) - 0.05), float(mdf["Moran_I"].max()) + 0.23)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_V2_DIR, "residual_moran_comparison_v2.png"))
    plt.close(fig)

    # 5. shap_summary_v2.png (beeswarm — mask categoricals to NaN for float color rendering)
    orig_cols = list(num_cols) + list(cat_cols)
    X_disp = X_full[orig_cols].copy()
    for c in cat_cols:
        X_disp[c] = np.nan
    for c in num_cols:
        X_disp[c] = pd.to_numeric(X_disp[c], errors="coerce")

    fig = plt.figure(figsize=(10.5, 7.2))
    shap.summary_plot(
        shap_values,
        X_disp,
        feature_names=orig_cols,
        max_display=20,
        show=False,
        plot_size=None,
    )
    plt.title(f"Global SHAP Beeswarm — {winner_name} (Top 20 Original Features; categoricals gray)", fontsize=11, fontweight="bold", pad=12)
    plt.xlabel("SHAP Value [impact on log1p(TL/m²)]")
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_V2_DIR, "shap_summary_v2.png"))
    plt.close(fig)

    # 6. shap_importance_bar_v2.png (Top 15)
    top15 = shap_imp_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10.0, 6.2))
    yb = np.arange(len(top15))
    cb = ["#d97706" if f in cat_cols else "#1d4ed8" for f in top15["feature"]]
    ax.barh(yb, top15["mean_abs_shap"], color=cb, edgecolor="white", alpha=0.92)
    ax.set_yticks(yb)
    ax.set_yticklabels(top15["feature"], fontsize=8.8)
    ax.set_xlabel("Mean |SHAP| [log1p(TL/m²)]")
    ax.set_title(f"Top 15 Feature Importance (Aggregated SHAP) — {winner_name}")
    for i, (_, r) in enumerate(top15.iterrows()):
        ax.text(r["mean_abs_shap"] + 0.003, i, f"{r['mean_abs_shap']:.4f} ({r['pct_share']:.1f}%)", va="center", fontsize=7.8)
    from matplotlib.patches import Patch

    ax.legend(
        handles=[Patch(color="#1d4ed8", label="Numeric feature"), Patch(color="#d97706", label="Categorical (OHE-summed)")],
        loc="lower right",
        fontsize=8,
    )
    ax.set_xlim(0.0, float(top15["mean_abs_shap"].max()) * 1.28)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_V2_DIR, "shap_importance_bar_v2.png"))
    plt.close(fig)


# =============================================================================
# 10. MAIN PIPELINE
# =============================================================================
def main() -> None:
    t0 = time.perf_counter()
    for d in [MODELS_V2_DIR, OUT_V2_DIR, FIG_V2_DIR, PRIV_V2_DIR]:
        os.makedirs(d, exist_ok=True)

    print("=" * 100)
    print("PHASE 3 — MASTER TRAINING, TUNING & MULTI-PROTOCOL SPATIAL EVALUATION (v2.0.0)")
    print("=" * 100)
    print(f"GPBoost available: {HAS_GPBOOST}" + ("" if HAS_GPBOOST else f" | Reason: {GPBOOST_SKIP_REASON}"))

    # 1. Load locked dataset & feature contract
    df = pd.read_csv(REG_CSV, dtype={"listing_id": str, "landcover": str})
    with open(CONTRACT_JSON, "r", encoding="utf-8") as f:
        contract = json.load(f)

    assert len(df) == 302, f"Expected N=302, got {len(df)}"
    for forbidden in ["ilan_no", "url", "kimden", "price_tl"]:
        assert forbidden not in df.columns, f"Forbidden private/leakage column in dataset: {forbidden}"

    num_cols: list[str] = list(contract["numeric_features"])
    cat_cols: list[str] = list(contract["categorical_features"])
    assert len(num_cols) == 23 and len(cat_cols) == 3
    assert cat_cols == ["imar_durumu", "tapu_durumu", "landcover"]
    feature_cols = num_cols + cat_cols

    for c in cat_cols:
        df[c] = df[c].astype(str).str.strip()
    df["landcover"] = df["landcover"].astype(str).str.replace(r"\.0$", "", regex=True)

    y_tl = df["unit_tl_m2"].to_numpy(dtype=np.float64)
    y_log = df["log_unit_tl_m2"].to_numpy(dtype=np.float64)
    assert np.allclose(y_log, np.log1p(y_tl), atol=1e-9), "log_unit_tl_m2 != log1p(unit_tl_m2)"
    coords = df[["x", "y"]].to_numpy(dtype=np.float64)
    ticari_mask = (df["imar_durumu"] == "Ticari").to_numpy()
    assert int(ticari_mask.sum()) == 21, f"Expected 21 Ticari listings, got {int(ticari_mask.sum())}"

    X = df[feature_cols].copy()
    print(f"Dataset locked: N={len(df)} | Features={len(feature_cols)} ({len(num_cols)} num + {len(cat_cols)} cat) | Ticari={int(ticari_mask.sum())}")

    # 2. Construct 4 CV Protocols
    spatial_blocks = KMeans(n_clusters=5, random_state=RANDOM_STATE, n_init=20).fit_predict(coords)
    splits_p1 = list(GroupKFold(n_splits=5).split(X, y_log, groups=spatial_blocks))

    splits_p2: list[tuple[np.ndarray, np.ndarray]] = []
    buffer_log = []
    for fi, (tr, va) in enumerate(splits_p1):
        dmat = cdist(coords[tr], coords[va], metric="euclidean")
        min_d = dmat.min(axis=1)
        keep_mask = min_d >= BUFFER_METERS
        tr_kept = tr[keep_mask]
        splits_p2.append((tr_kept, va))
        buffer_log.append(
            {
                "fold": fi,
                "n_test": int(len(va)),
                "n_train_orig": int(len(tr)),
                "n_train_kept": int(len(tr_kept)),
                "n_train_dropped": int(len(tr) - len(tr_kept)),
            }
        )
    print("\nP2 Spatial Buffer CV (1,500 m) fold counts:")
    for bl in buffer_log:
        print(f"  Fold {bl['fold']}: test={bl['n_test']} | train_orig={bl['n_train_orig']} -> kept={bl['n_train_kept']} (dropped={bl['n_train_dropped']})")

    ilce_arr = df["ilce"].astype(str).to_numpy()
    splits_p3: list[tuple[np.ndarray, np.ndarray]] = []
    lodo_names: list[str] = []
    for dist_name in DISTRICT_ORDER:
        va = np.where(ilce_arr == dist_name)[0]
        tr = np.where(ilce_arr != dist_name)[0]
        assert len(va) > 0, f"Empty district fold: {dist_name}"
        splits_p3.append((tr, va))
        lodo_names.append(dist_name)

    splits_p4 = list(KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(X))

    protocols = {
        "P1": (splits_p1, spatial_blocks, "P1_SpatialBlock"),
        "P2": (splits_p2, spatial_blocks, "P2_Buffer1500m"),
        "P3": (splits_p3, ilce_arr, "P3_LODO"),
        "P4": (splits_p4, None, "P4_Random"),
    }

    # 3. Quick CatBoost OHE vs Native (OHM20 & CTR1) check on P1
    print(f"\n[CatBoost Check] Comparing OHE vs Native (OHM20 & CTR1) on P1 (workers={MAX_WORKERS})...")
    cb_check = check_catboost_ohe_vs_native(X, y_log, num_cols, cat_cols, splits_p1)
    print(f"  OHE          -> R2_log={cb_check['ohe_R2_log']:.4f} | RMSE_log={cb_check['ohe_RMSE_log']:.4f}")
    print(f"  Native OHM20 -> R2_log={cb_check['native_ohm20_R2_log']:.4f} | RMSE_log={cb_check['native_ohm20_RMSE_log']:.4f}")
    print(f"  Native CTR1  -> R2_log={cb_check['native_ctr1_R2_log']:.4f} | RMSE_log={cb_check['native_ctr1_RMSE_log']:.4f}")
    print(f"  Chosen: {cb_check['chosen']}")

    # 4. Store results across protocols
    all_metrics: dict[str, dict[str, dict[str, float]]] = {}
    oof_p1_log: dict[str, np.ndarray] = {}
    oof_p1_tl: dict[str, np.ndarray] = {}
    oof_p3_log: dict[str, np.ndarray] = {}
    oof_p3_tl: dict[str, np.ndarray] = {}
    fold_params_p1: dict[str, list[dict[str, Any]]] = {}
    consensus_params: dict[str, dict[str, Any]] = {}

    # Baselines
    print("\n[1/6] Evaluating Baselines across P1–P4...")
    for pkey, (sp, _, _) in protocols.items():
        b_res = eval_baselines_protocol(df, y_log, y_tl, sp, ticari_mask)
        for bname, (bm, blog, btl) in b_res.items():
            all_metrics.setdefault(bname, {})[pkey] = bm
            if pkey == "P1":
                oof_p1_log[bname] = blog
                oof_p1_tl[bname] = btl
            if pkey == "P3":
                oof_p3_log[bname] = blog
                oof_p3_tl[bname] = btl

    # Default tree/GBDT benchmarks
    print("\n[2/6] Evaluating Default Tree/GBDT models across P1–P4...")
    default_families = ["RandomForest", "ExtraTrees", "XGBoost", "LightGBM", "CatBoost"]
    for fam in default_families:
        mname = f"{fam}_Default"
        for pkey, (sp, _, _) in protocols.items():
            mm, mlog, mtl, _ = eval_sklearn_protocol(fam, X, y_log, y_tl, num_cols, cat_cols, sp, ticari_mask, None)
            all_metrics.setdefault(mname, {})[pkey] = mm
            if pkey == "P1":
                oof_p1_log[mname] = mlog
                oof_p1_tl[mname] = mtl
            if pkey == "P3":
                oof_p3_log[mname] = mlog
                oof_p3_tl[mname] = mtl
        print(f"  {mname:22s} | P1 R2_log={all_metrics[mname]['P1']['R2_log']:.4f} | RMSE_log={all_metrics[mname]['P1']['RMSE_log']:.4f}")

    # Nested Spatial Block CV Tuning (P1) + Consensus evaluation (P2/P3/P4)
    print("\n[3/6] Running Strictly Nested Spatial Block CV Tuning (P1) & Consensus Evaluation (P2–P4)...")
    tuned_families = ["Ridge", "ElasticNet", "RandomForest", "ExtraTrees", "XGBoost", "LightGBM", "CatBoost"]
    int_keys_map = {
        "Ridge": set(),
        "ElasticNet": set(),
        "RandomForest": {"n_estimators", "max_depth", "min_samples_leaf", "min_samples_split"},
        "ExtraTrees": {"n_estimators", "max_depth", "min_samples_leaf", "min_samples_split"},
        "XGBoost": {"n_estimators", "max_depth", "min_child_weight"},
        "LightGBM": {"n_estimators", "num_leaves", "max_depth", "min_child_samples"},
        "CatBoost": {"iterations", "depth", "max_ctr_complexity"},
    }
    log_keys_map = {
        "Ridge": {"alpha"},
        "ElasticNet": {"alpha"},
        "RandomForest": set(),
        "ExtraTrees": set(),
        "XGBoost": {"learning_rate", "reg_alpha", "reg_lambda"},
        "LightGBM": {"learning_rate", "reg_alpha", "reg_lambda"},
        "CatBoost": {"learning_rate", "l2_leaf_reg"},
    }

    cache_path = os.environ.get(
        "PHASE3_TUNING_CACHE",
        os.path.join("cache", "phase3_tuning_cache_v2.json"),
    )
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tuning_cache: dict[str, Any] = {}
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as cf:
                tuning_cache = json.load(cf)
            print(f"  Loaded tuning cache with {len(tuning_cache)} families: {list(tuning_cache.keys())}")
        except Exception:
            tuning_cache = {}

    for fam in tuned_families:
        tf0 = time.perf_counter()
        mname = f"{fam}_Tuned"
        if fam in tuning_cache and "fold_params" in tuning_cache[fam] and "consensus_params" in tuning_cache[fam]:
            f_params = tuning_cache[fam]["fold_params"]
            cons = tuning_cache[fam]["consensus_params"]
            cache_tag = " [cached]"
        else:
            f_params = []
            for fi, (tr, va) in enumerate(splits_p1):
                bp, _ = tune_model_in_fold(
                    fam,
                    X.iloc[tr],
                    y_log[tr],
                    spatial_blocks[tr],
                    num_cols,
                    cat_cols,
                    fold_seed=RANDOM_STATE + fi * 101,
                )
                f_params.append(bp)
            cons = aggregate_consensus_params(f_params, int_keys_map[fam], log_keys_map[fam])
            tuning_cache[fam] = {"fold_params": f_params, "consensus_params": cons}
            with open(cache_path, "w", encoding="utf-8") as cf:
                json.dump(tuning_cache, cf, indent=2)
            cache_tag = ""

        fold_params_p1[fam] = f_params
        consensus_params[fam] = cons

        # P1 uses strictly nested per-fold best params
        mm_p1, mlog_p1, mtl_p1, _ = eval_sklearn_protocol(fam, X, y_log, y_tl, num_cols, cat_cols, splits_p1, ticari_mask, f_params)
        all_metrics.setdefault(mname, {})["P1"] = mm_p1
        oof_p1_log[mname] = mlog_p1
        oof_p1_tl[mname] = mtl_p1

        # P2, P3, P4 use consensus hyperparameters
        for pkey in ["P2", "P3", "P4"]:
            sp = protocols[pkey][0]
            mm, mlog, mtl, _ = eval_sklearn_protocol(fam, X, y_log, y_tl, num_cols, cat_cols, sp, ticari_mask, cons)
            all_metrics[mname][pkey] = mm
            if pkey == "P3":
                oof_p3_log[mname] = mlog
                oof_p3_tl[mname] = mtl

        dt = time.perf_counter() - tf0
        print(
            f"  {mname:22s} | P1 R2={mm_p1['R2_log']:.4f} RMSE={mm_p1['RMSE_log']:.4f} "
            f"| P2 R2={all_metrics[mname]['P2']['R2_log']:.4f} | P3 R2={all_metrics[mname]['P3']['R2_log']:.4f} "
            f"| P4 R2={all_metrics[mname]['P4']['R2_log']:.4f} | {dt:.1f}s{cache_tag}"
        )

    # 5. Leak-Free Ensembles (Ridge_Tuned + Best variant [Default vs Tuned] of Top 3 Tree/GBDT families)
    print("\n[4/6] Building Leak-Free Ensembles (Ridge_Tuned + Best Variant of Top 3 Tree/GBDT Families)...")
    best_variant_per_family: dict[str, str] = {}
    for fam in ["RandomForest", "ExtraTrees", "XGBoost", "LightGBM", "CatBoost"]:
        cand_def = f"{fam}_Default"
        cand_tun = f"{fam}_Tuned"
        if all_metrics[cand_def]["P1"]["RMSE_log"] <= all_metrics[cand_tun]["P1"]["RMSE_log"]:
            best_variant_per_family[fam] = cand_def
        else:
            best_variant_per_family[fam] = cand_tun

    tree_rank_variants = sorted(
        [best_variant_per_family[f] for f in ["RandomForest", "ExtraTrees", "XGBoost", "LightGBM", "CatBoost"]],
        key=lambda mn: all_metrics[mn]["P1"]["RMSE_log"],
    )
    top3_tree_variants = tree_rank_variants[:3]
    ens_member_names = ["Ridge_Tuned"] + top3_tree_variants
    print(f"  Best variant per family: {best_variant_per_family}")
    print(f"  Ensemble members: {ens_member_names}")

    def _variant_family(mname: str) -> str:
        return mname.replace("_Default", "").replace("_Tuned", "")

    def _variant_params_cons(mname: str) -> dict[str, Any] | None:
        if mname.endswith("_Default"):
            return None
        return consensus_params[_variant_family(mname)]

    member_specs_cons = [(mn, _variant_family(mn), _variant_params_cons(mn)) for mn in ens_member_names]
    fold_member_params_p1 = [
        {
            mn: (None if mn.endswith("_Default") else fold_params_p1[_variant_family(mn)][fi])
            for mn in ens_member_names
        }
        for fi in range(len(splits_p1))
    ]

    ens_mean_weights_p1: np.ndarray | None = None
    ens_fold_weights_p1: list[list[float]] = []
    cached_ens_trend: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    cached_member_trends: dict[str, dict[str, list[tuple[np.ndarray, np.ndarray]]]] = {}

    for pkey, (sp, grps, pname) in protocols.items():
        fm_p = fold_member_params_p1 if pkey == "P1" else None
        eres = eval_ensembles_protocol(
            pname,
            member_specs_cons,
            X,
            y_log,
            y_tl,
            num_cols,
            cat_cols,
            sp,
            grps,
            ticari_mask,
            fold_member_params=fm_p,
        )
        cached_ens_trend[pkey] = eres["Ensemble_Weighted"]["cached_trend"]
        cached_member_trends[pkey] = eres["Ensemble_Weighted"]["cached_member_trends"]
        for ename in ["Ensemble_Weighted", "Ensemble_Stacking_RidgeCV"]:
            all_metrics.setdefault(ename, {})[pkey] = eres[ename]["metrics"]
            if pkey == "P1":
                oof_p1_log[ename] = eres[ename]["oof_log"]
                oof_p1_tl[ename] = eres[ename]["oof_tl"]
            if pkey == "P3":
                oof_p3_log[ename] = eres[ename]["oof_log"]
                oof_p3_tl[ename] = eres[ename]["oof_tl"]
        if pkey == "P1":
            ens_mean_weights_p1 = eres["Ensemble_Weighted"]["mean_weights"]
            ens_fold_weights_p1 = eres["Ensemble_Weighted"]["fold_weights"]

    assert ens_mean_weights_p1 is not None
    w_str = ", ".join(f"{mn}={w:.3f}" for mn, w in zip(ens_member_names, ens_mean_weights_p1))
    print(f"  Ensemble_Weighted P1 mean weights: {w_str}")
    for ename in ["Ensemble_Weighted", "Ensemble_Stacking_RidgeCV"]:
        print(
            f"  {ename:26s} | P1 R2={all_metrics[ename]['P1']['R2_log']:.4f} "
            f"RMSE={all_metrics[ename]['P1']['RMSE_log']:.4f} | P2 R2={all_metrics[ename]['P2']['R2_log']:.4f} "
            f"| P3 R2={all_metrics[ename]['P3']['R2_log']:.4f} | P4 R2={all_metrics[ename]['P4']['R2_log']:.4f}"
        )

    # 6. Explicit Spatial Benchmark: Regression_Kriging_Hybrid (best tabular trend + pykrige OK)
    print("\n[5/6] Running Regression_Kriging_Hybrid (pykrige Ordinary Kriging on inner-CV residuals)...")
    all_tabular_candidates = (
        ["Ridge_Tuned", "ElasticNet_Tuned"]
        + [f"{f}_Default" for f in default_families]
        + [f"{f}_Tuned" for f in default_families]
        + ["Ensemble_Weighted"]
    )
    best_trend_name = min(all_tabular_candidates, key=lambda mn: all_metrics[mn]["P1"]["RMSE_log"])
    print(f"  Trend model selected: {best_trend_name}")

    trend_kind = "ensemble" if best_trend_name == "Ensemble_Weighted" else "single"
    trend_fam = None if trend_kind == "ensemble" else _variant_family(best_trend_name)
    trend_p = None if trend_kind == "ensemble" else _variant_params_cons(best_trend_name)

    krig_variograms: dict[str, list[str]] = {}
    for pkey, (sp, grps, pname) in protocols.items():
        if trend_kind == "ensemble":
            c_trend = cached_ens_trend[pkey]
        else:
            c_trend = cached_member_trends[pkey].get(best_trend_name)
        km, klog, ktl, cvars = eval_regression_kriging_protocol(
            pname,
            trend_kind,
            trend_fam,
            trend_p,
            member_specs_cons if trend_kind == "ensemble" else None,
            ens_mean_weights_p1 if trend_kind == "ensemble" else None,
            X,
            coords,
            y_log,
            y_tl,
            num_cols,
            cat_cols,
            sp,
            grps,
            ticari_mask,
            cached_trend=c_trend,
        )
        all_metrics.setdefault("Regression_Kriging_Hybrid", {})[pkey] = km
        krig_variograms[pkey] = cvars
        if pkey == "P1":
            oof_p1_log["Regression_Kriging_Hybrid"] = klog
            oof_p1_tl["Regression_Kriging_Hybrid"] = ktl
        if pkey == "P3":
            oof_p3_log["Regression_Kriging_Hybrid"] = klog
            oof_p3_tl["Regression_Kriging_Hybrid"] = ktl

    km_p1 = all_metrics["Regression_Kriging_Hybrid"]["P1"]
    print(
        f"  Regression_Kriging_Hybrid | P1 R2={km_p1['R2_log']:.4f} RMSE={km_p1['RMSE_log']:.4f} "
        f"| P2 R2={all_metrics['Regression_Kriging_Hybrid']['P2']['R2_log']:.4f} "
        f"| P3 R2={all_metrics['Regression_Kriging_Hybrid']['P3']['R2_log']:.4f} "
        f"| Variograms P1={krig_variograms['P1']}"
    )

    # 6B. Optional GPBoost_Spatial benchmark
    if HAS_GPBOOST:
        print("  Running GPBoost_Spatial (exponential GP on km coords + boosted trees)...")
        for pkey, (sp, _, _) in protocols.items():
            gm, glog, gtl = eval_gpboost_protocol(X, coords, y_log, y_tl, num_cols, cat_cols, sp, ticari_mask)
            all_metrics.setdefault("GPBoost_Spatial", {})[pkey] = gm
            if pkey == "P1":
                oof_p1_log["GPBoost_Spatial"] = glog
                oof_p1_tl["GPBoost_Spatial"] = gtl
            if pkey == "P3":
                oof_p3_log["GPBoost_Spatial"] = glog
                oof_p3_tl["GPBoost_Spatial"] = gtl
        gm_p1 = all_metrics["GPBoost_Spatial"]["P1"]
        print(
            f"  GPBoost_Spatial           | P1 R2={gm_p1['R2_log']:.4f} RMSE={gm_p1['RMSE_log']:.4f} "
            f"| P2 R2={all_metrics['GPBoost_Spatial']['P2']['R2_log']:.4f} "
            f"| P3 R2={all_metrics['GPBoost_Spatial']['P3']['R2_log']:.4f} "
            f"| P4 R2={all_metrics['GPBoost_Spatial']['P4']['R2_log']:.4f}"
        )

    # 7. Residual Spatial Autocorrelation (Moran's I, KNN k=6)
    best_single_tree_name = tree_rank_variants[0]
    moran_base_list = [
        "Ridge_Tuned",
        "RandomForest_Tuned",
        "ExtraTrees_Tuned",
        "XGBoost_Tuned",
        "LightGBM_Tuned",
        "CatBoost_Tuned",
        "CatBoost_Default",
        best_single_tree_name,
        "Ensemble_Weighted",
        "Regression_Kriging_Hybrid",
        "GPBoost_Spatial",
    ]
    moran_models = list(dict.fromkeys([m for m in moran_base_list if m in oof_p1_log]))
    moran_df = compute_residual_moran(coords, y_log, {m: oof_p1_log[m] for m in moran_models})
    moran_df.to_csv(MORAN_CSV, index=False, encoding="utf-8")
    moran_map = moran_df.set_index("Model")["Moran_I"].to_dict()

    # 8. Conformalized Quantile Regression (CQR — P10/P50/P90) + OOD detector
    print("\n[6/6] Running Nested Conformalized Quantile Regression (CQR P10/P50/P90) & OOD Detector...")
    cqr_bundle, cqr_oof, cqr_summary = run_cqr_spatial_cv(X, y_log, y_tl, num_cols, cat_cols, splits_p1, spatial_blocks)
    joblib.dump(cqr_bundle, CQR_BUNDLE_PATH)
    print(
        f"  Uncalibrated cov={cqr_summary['uncalibrated_coverage_pct']:.2f}% | "
        f"CQR cov={cqr_summary['cqr_coverage_log_pct']:.2f}% (target 80%) | "
        f"Median width={cqr_summary['cqr_median_width_tl']:,.1f} TL/m² | "
        f"Median P90/P10={cqr_summary['cqr_median_ratio_p90_p10']:.2f}x | "
        f"q_hat_global={cqr_summary['q_hat_global_oof']:.4f}"
    )

    # 9. Build model_comparison_v2.csv
    comp_rows = []
    for mname in all_metrics:
        row: dict[str, Any] = {"Model": mname}
        for pkey in ["P1", "P2", "P3", "P4"]:
            pm = all_metrics[mname][pkey]
            row[f"{pkey}_R2_log"] = round(pm["R2_log"], 4)
            row[f"{pkey}_RMSE_log"] = round(pm["RMSE_log"], 4)
            row[f"{pkey}_MAE_log"] = round(pm["MAE_log"], 4)
            row[f"{pkey}_R2_TL"] = round(pm["R2_TL"], 4)
            row[f"{pkey}_RMSE_TL"] = round(pm["RMSE_TL"], 1)
            row[f"{pkey}_MAE_TL"] = round(pm["MAE_TL"], 1)
            row[f"{pkey}_MedAE_TL"] = round(pm["MedAE_TL"], 1)
            row[f"{pkey}_MAPE_pct"] = round(pm["MAPE_pct"], 2)
            row[f"{pkey}_Ticari_MAE_TL"] = round(pm["Ticari_MAE_TL"], 1)
            row[f"{pkey}_Ticari_MAPE_pct"] = round(pm["Ticari_MAPE_pct"], 2)
            if pkey == "P1":
                row["P1_R2_log_fold_mean"] = round(pm["R2_log_fold_mean"], 4)
                row["P1_R2_log_fold_std"] = round(pm["R2_log_fold_std"], 4)
                row["P1_duan_smear"] = round(pm["mean_duan_smear"], 4)
                row["P1_NoSmear_RMSE_TL"] = round(pm["NoSmear_RMSE_TL"], 1)
                row["P1_NoSmear_MAE_TL"] = round(pm["NoSmear_MAE_TL"], 1)
        row["Gap_P4_minus_P1_R2_log"] = round(all_metrics[mname]["P4"]["R2_log"] - all_metrics[mname]["P1"]["R2_log"], 4)
        row["Residual_Moran_I"] = round(float(moran_map[mname]), 4) if mname in moran_map else np.nan
        comp_rows.append(row)

    comp_df = pd.DataFrame(comp_rows).sort_values("P1_RMSE_log", ascending=True).reset_index(drop=True)
    comp_df.to_csv(COMP_CSV, index=False, encoding="utf-8")

    # 10. Select Production Winner & Save Models (all non-baseline tabular models eligible)
    winner_name = min(all_tabular_candidates, key=lambda mn: all_metrics[mn]["P1"]["RMSE_log"])
    best_single_tree_fam = _variant_family(best_single_tree_name)
    best_single_tree_params = _variant_params_cons(best_single_tree_name)
    ens_families = ens_member_names

    # Fit & save best_single_tree_v2.joblib (multi-thread for fast raster inference)
    best_tree_wrapper = YalovaSingleModelWrapperV2(
        make_pipeline(best_single_tree_fam, num_cols, cat_cols, best_single_tree_params, single_thread=False),
        num_cols=num_cols,
        cat_cols=cat_cols,
        name=best_single_tree_name,
    ).fit(X, y_log)
    joblib.dump(best_tree_wrapper, BEST_TREE_PATH)

    # Fit & save best_model_v2.joblib (multi-thread for fast raster inference)
    if winner_name == "Ensemble_Weighted":
        est_list = [
            (mn, make_pipeline(_variant_family(mn), num_cols, cat_cols, _variant_params_cons(mn), single_thread=False))
            for mn in ens_member_names
        ]
        winner_model = YalovaWeightedEnsembleV2(
            estimators=est_list,
            weights=ens_mean_weights_p1.tolist(),
            num_cols=num_cols,
            cat_cols=cat_cols,
        ).fit(X, y_log)
    else:
        wfam = _variant_family(winner_name)
        wparams = _variant_params_cons(winner_name)
        winner_model = YalovaSingleModelWrapperV2(
            make_pipeline(wfam, num_cols, cat_cols, wparams, single_thread=False),
            num_cols=num_cols,
            cat_cols=cat_cols,
            name=winner_name,
        ).fit(X, y_log)

    joblib.dump(winner_model, BEST_MODEL_PATH)

    # Global full-data Duan smearing factor for winning model
    pred_full_log = np.asarray(winner_model.predict(X), dtype=np.float64)
    global_smear = compute_fold_smear(y_log, pred_full_log)

    # Speed benchmark on 10,000 rows scaled to 876,495 pixels
    rng = np.random.default_rng(RANDOM_STATE)
    bench_idx = rng.integers(0, len(X), size=10_000)
    X_bench = X.iloc[bench_idx].reset_index(drop=True)
    tb0 = time.perf_counter()
    _ = winner_model.predict(X_bench)
    sec_10k_win = time.perf_counter() - tb0
    proj_sec_win = sec_10k_win * (RASTER_PIXEL_COUNT / 10_000.0)

    tb1 = time.perf_counter()
    _ = best_tree_wrapper.predict(X_bench)
    sec_10k_tree = time.perf_counter() - tb1
    proj_sec_tree = sec_10k_tree * (RASTER_PIXEL_COUNT / 10_000.0)

    # 11. Exact Aggregated SHAP on Winning Model
    shap_values, shap_base = winner_model.compute_shap_values(X)
    shap_add_err = float(np.max(np.abs(shap_base + shap_values.sum(axis=1) - pred_full_log)))
    print(f"\nWinner selected: {winner_name} | Best single tree: {best_single_tree_name}")
    print(f"  Projected raster inference ({RASTER_PIXEL_COUNT:,} px): winner={proj_sec_win:.2f}s | single_tree={proj_sec_tree:.2f}s")
    print(f"  SHAP additivity max |err|: {shap_add_err:.2e}")
    assert shap_add_err < 1e-2, f"SHAP additivity check failed: {shap_add_err}"

    mean_abs = np.mean(np.abs(shap_values), axis=0)
    total_abs = float(np.sum(mean_abs))
    shap_imp_df = (
        pd.DataFrame(
            {
                "feature": feature_cols,
                "feature_type": ["categorical" if c in cat_cols else "numeric" for c in feature_cols],
                "mean_abs_shap": mean_abs,
                "pct_share": (mean_abs / max(total_abs, 1e-12)) * 100.0,
                "mean_signed_shap": np.mean(shap_values, axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    shap_imp_df.to_csv(SHAP_CSV, index=False, encoding="utf-8")

    # 12. LODO Per-District Breakdown (winning model)
    w_p3_log = oof_p3_log[winner_name]
    w_p3_tl = oof_p3_tl[winner_name]
    lodo_rows = []
    for dist_name in DISTRICT_ORDER:
        mask = ilce_arr == dist_name
        lodo_rows.append(
            {
                "District": dist_name,
                "n": int(mask.sum()),
                "Mean_Actual_TL": round(float(np.mean(y_tl[mask])), 1),
                "Mean_Pred_TL": round(float(np.mean(w_p3_tl[mask])), 1),
                "R2_log": round(float(r2_score(y_log[mask], w_p3_log[mask])), 4),
                "RMSE_log": round(float(root_mean_squared_error(y_log[mask], w_p3_log[mask])), 4),
                "MAE_TL": round(float(mean_absolute_error(y_tl[mask], w_p3_tl[mask])), 1),
                "MedAE_TL": round(float(np.median(np.abs(y_tl[mask] - w_p3_tl[mask]))), 1),
                "MAPE_pct": round(float(np.mean(np.abs(y_tl[mask] - w_p3_tl[mask]) / np.maximum(y_tl[mask], 1e-6)) * 100.0), 2),
                "Bias_TL": round(float(np.mean(w_p3_tl[mask] - y_tl[mask])), 1),
            }
        )
    lodo_df = pd.DataFrame(lodo_rows)
    lodo_df.to_csv(LODO_CSV, index=False, encoding="utf-8")

    # 13. Public & Private OOF Tables
    w_p1_log = oof_p1_log[winner_name]
    w_p1_tl = oof_p1_tl[winner_name]
    oof_pub = pd.DataFrame(
        {
            "listing_id": df["listing_id"],
            "ilce": df["ilce"],
            "imar_durumu": df["imar_durumu"],
            "spatial_block": spatial_blocks,
            "y_tl": np.round(y_tl, 2),
            "y_log": np.round(y_log, 6),
            "pred_log": np.round(w_p1_log, 6),
            "pred_tl": np.round(w_p1_tl, 2),
            "residual_log": np.round(y_log - w_p1_log, 6),
            "abs_err_tl": np.round(np.abs(y_tl - w_p1_tl), 2),
            "ape_pct": np.round(np.abs(y_tl - w_p1_tl) / np.maximum(y_tl, 1e-6) * 100.0, 2),
            "p10_cqr_tl": np.round(cqr_oof["p10_cqr_tl"], 2),
            "p50_tl": np.round(cqr_oof["p50_tl"], 2),
            "p90_cqr_tl": np.round(cqr_oof["p90_cqr_tl"], 2),
            "covered_cqr80": ((y_log >= cqr_oof["p10_cqr_log"]) & (y_log <= cqr_oof["p90_cqr_log"])).astype(int),
        }
    )
    oof_pub.to_csv(OOF_PUB_CSV, index=False, encoding="utf-8")

    priv_map = pd.read_csv(PRIVATE_MAP_CSV, dtype={"listing_id": str, "ilan_no": str})
    oof_priv = oof_pub.merge(priv_map[["listing_id", "ilan_no", "district_osm", "ilce_match"]], on="listing_id", how="left")
    oof_priv.sort_values("abs_err_tl", ascending=False).to_csv(OOF_PRIV_CSV, index=False, encoding="utf-8")

    # 14. Save model_metadata_v2.json
    default_values: dict[str, Any] = {}
    for c in num_cols:
        default_values[c] = float(df[c].median())
    for c in cat_cols:
        default_values[c] = str(df[c].mode(dropna=True).iloc[0])

    metadata = {
        "model_version": "v2.0.0",
        "training_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": "data/processed/regression_dataset_v2.csv",
        "feature_contract_name": contract["selected_set_name"],
        "n_samples": int(len(df)),
        "winning_model": winner_name,
        "best_single_tree_model": best_single_tree_name,
        "ensemble_members": ens_families,
        "ensemble_weights_mean_p1": {f: round(float(w), 6) for f, w in zip(ens_families, ens_mean_weights_p1)},
        "ensemble_fold_weights_p1": ens_fold_weights_p1,
        "consensus_hyperparameters": consensus_params,
        "catboost_encoding_check": cb_check,
        "gpboost_status": {"installed": HAS_GPBOOST, "skip_reason": GPBOOST_SKIP_REASON},
        "target_transform": "log1p",
        "use_duan_smearing": True,
        "global_duan_smearing_factor": round(global_smear, 6),
        "p1_mean_duan_smearing_factor": round(all_metrics[winner_name]["P1"]["mean_duan_smear"], 6),
        "feature_cols": feature_cols,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "default_values": default_values,
        "winner_metrics_all_protocols": all_metrics[winner_name],
        "p2_buffer_1500m_fold_log": buffer_log,
        "kriging_variograms_selected": krig_variograms,
        "residual_moran_raw_ref": RAW_TARGET_MORAN_REF,
        "residual_moran_winner_p1": float(moran_map[winner_name]) if winner_name in moran_map else None,
        "cqr_uncertainty_summary": cqr_summary,
        "shap_additivity_max_abs_err": shap_add_err,
        "inference_speed_benchmark": {
            "raster_pixel_count": RASTER_PIXEL_COUNT,
            "winner_sec_per_10k": round(sec_10k_win, 4),
            "winner_projected_sec_full_raster": round(proj_sec_win, 2),
            "single_tree_sec_per_10k": round(sec_10k_tree, 4),
            "single_tree_projected_sec_full_raster": round(proj_sec_tree, 2),
        },
        "artifact_paths": {
            "best_model": "models/v2/best_model_v2.joblib",
            "best_single_tree": "models/v2/best_single_tree_v2.joblib",
            "cqr_bundle": "models/v2/cqr_uncertainty_v2.joblib",
        },
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    # 15. Generate 6 Publication Figures (300 DPI)
    print("Generating 6 publication figures (300 DPI) in outputs/v2/figures/...")
    generate_figures(
        comp_df=comp_df,
        lodo_df=lodo_df,
        moran_df=moran_df,
        oof_df=oof_pub,
        shap_values=shap_values,
        shap_imp_df=shap_imp_df,
        X_full=X,
        num_cols=num_cols,
        cat_cols=cat_cols,
        winner_name=winner_name,
        cqr_summary=cqr_summary,
    )

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 100)
    print(f"PHASE 3 COMPLETE in {elapsed:.1f}s")
    print("=" * 100)

    print("\n--- MODEL COMPARISON (P1 / P2 / P3 / P4) ---")
    disp_cols = [
        "Model",
        "P1_R2_log",
        "P1_RMSE_log",
        "P1_MAE_TL",
        "P1_RMSE_TL",
        "P1_Ticari_MAE_TL",
        "P2_R2_log",
        "P3_R2_log",
        "P4_R2_log",
        "Gap_P4_minus_P1_R2_log",
        "Residual_Moran_I",
    ]
    print(comp_df[disp_cols].to_string(index=False))

    print("\n--- LODO PER-DISTRICT BREAKDOWN (Winner) ---")
    print(lodo_df.to_string(index=False))

    print("\n--- RESIDUAL MORAN'S I (KNN k=6, 999 perms) ---")
    print(moran_df.to_string(index=False))

    print("\n--- TOP 10 GLOBAL SHAP FEATURES ---")
    print(shap_imp_df.head(10).to_string(index=False))

    print("\n--- TOP 10 OOF RESIDUAL ERRORS (PUBLIC listing_id ONLY) ---")
    top10_err = oof_pub.sort_values("abs_err_tl", ascending=False).head(10)[
        ["listing_id", "ilce", "imar_durumu", "spatial_block", "y_tl", "pred_tl", "abs_err_tl", "ape_pct", "p10_cqr_tl", "p90_cqr_tl"]
    ]
    print(top10_err.to_string(index=False))


if __name__ == "__main__":
    main()
