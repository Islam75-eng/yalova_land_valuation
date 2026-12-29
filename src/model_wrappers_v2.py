"""Picklable production wrappers and SHAP utilities for Yalova Land Valuation v2.0.0.

All custom classes serialized via joblib live in this importable module (never __main__)
so downstream scripts, raster inference, and Streamlit apps can load artifacts cleanly.
"""

from __future__ import annotations

from typing import Any

import os

import numpy as np
import pandas as pd
import shap
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.impute import SimpleImputer


class CatBoostNativeWrapper(BaseEstimator, RegressorMixin):
    """Picklable sklearn-compatible CatBoost wrapper using native categorical handling & exact TreeSHAP."""

    def __init__(
        self,
        num_cols: list[str],
        cat_cols: list[str],
        params: dict[str, Any] | None = None,
    ) -> None:
        self.num_cols = num_cols
        self.cat_cols = cat_cols
        self.params = params

    def _prepare_df(self, X: pd.DataFrame, fit_imputer: bool = False) -> pd.DataFrame:
        num_list = list(self.num_cols)
        cat_list = list(self.cat_cols)
        X_num = X[num_list]
        if fit_imputer:
            self.num_imputer_ = SimpleImputer(strategy="median")
            num_arr = self.num_imputer_.fit_transform(X_num)
        else:
            num_arr = self.num_imputer_.transform(X_num)

        out = pd.DataFrame(num_arr, columns=num_list, index=X.index)
        for c in cat_list:
            out[c] = X[c].fillna("MISSING").astype(str).str.strip()
        return out[num_list + cat_list]

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "CatBoostNativeWrapper":
        from catboost import CatBoostRegressor, Pool

        X_p = self._prepare_df(X, fit_imputer=True)
        merged: dict[str, Any] = {
            "iterations": 450,
            "learning_rate": 0.04,
            "depth": 5,
            "l2_leaf_reg": 5.0,
            "subsample": 0.8,
            "rsm": 0.8,
            "bootstrap_type": "Bernoulli",
            "loss_function": "RMSE",
            "max_ctr_complexity": 1,
            "random_seed": 42,
            "thread_count": min(4, os.cpu_count() or 4),
            "allow_writing_files": False,
            "verbose": 0,
        }
        if self.params is not None:
            merged.update(self.params)

        self.model_ = CatBoostRegressor(**merged)
        pool = Pool(X_p, y, cat_features=list(self.cat_cols))
        self.model_.fit(pool)
        self.feature_names_in_ = np.array(list(self.num_cols) + list(self.cat_cols), dtype=object)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        from catboost import Pool

        X_p = self._prepare_df(X, fit_imputer=False)
        pool = Pool(X_p, cat_features=list(self.cat_cols))
        return np.asarray(self.model_.predict(pool), dtype=np.float64)

    def compute_shap_values(
        self,
        X: pd.DataFrame,
        X_bg: pd.DataFrame | None = None,
    ) -> tuple[np.ndarray, float]:
        from catboost import Pool

        X_p = self._prepare_df(X, fit_imputer=False)
        pool = Pool(X_p, cat_features=list(self.cat_cols))
        contribs = np.asarray(self.model_.get_feature_importance(data=pool, type="ShapValues"), dtype=np.float64)
        return contribs[:, :-1], float(contribs[0, -1])


def _map_transformed_to_original(
    transformed_name: str,
    num_cols: list[str],
    cat_cols: list[str],
) -> str:
    """Map a ColumnTransformer output feature name back to its original parent column."""
    if transformed_name.startswith("num__"):
        col = transformed_name[5:]
        if col in num_cols:
            return col
    if transformed_name.startswith("cat__"):
        remainder = transformed_name[5:]
        # Sort categorical names by descending length so prefix matching is unambiguous.
        for cat_col in sorted(cat_cols, key=len, reverse=True):
            prefix = f"{cat_col}_"
            if remainder.startswith(prefix) or remainder == cat_col:
                return cat_col
    # Fallback exact match against raw column names.
    for col in sorted(list(num_cols) + list(cat_cols), key=len, reverse=True):
        if transformed_name == col or transformed_name.startswith(f"{col}_"):
            return col
    raise ValueError(f"Unable to map transformed feature '{transformed_name}' to original columns.")


def aggregate_shap_to_original(
    shap_matrix: np.ndarray,
    transformed_names: list[str] | np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
) -> np.ndarray:
    """Sum transformed/one-hot SHAP columns back into the original (n_samples, len(num+cat)) space."""
    orig_cols = list(num_cols) + list(cat_cols)
    orig_idx = {c: i for i, c in enumerate(orig_cols)}
    shap_arr = np.asarray(shap_matrix, dtype=np.float64)
    if shap_arr.ndim == 1:
        shap_arr = shap_arr.reshape(1, -1)
    if shap_arr.shape[1] != len(transformed_names):
        raise ValueError(
            f"SHAP width {shap_arr.shape[1]} != transformed feature count {len(transformed_names)}"
        )

    out = np.zeros((shap_arr.shape[0], len(orig_cols)), dtype=np.float64)
    for j, tname in enumerate(transformed_names):
        parent = _map_transformed_to_original(str(tname), list(num_cols), list(cat_cols))
        out[:, orig_idx[parent]] += shap_arr[:, j]
    return out


def _as_float_array(X_t: Any) -> np.ndarray:
    if hasattr(X_t, "toarray"):
        return np.asarray(X_t.toarray(), dtype=np.float64)
    return np.asarray(X_t, dtype=np.float64)


def compute_single_pipeline_shap(
    pipe: Any,
    X: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    X_bg: pd.DataFrame | None = None,
) -> tuple[np.ndarray, float]:
    """Compute exact SHAP values for a fitted sklearn Pipeline(prep, model) or CatBoostNativeWrapper.

    Returns:
        (shap_orig, base_value) where shap_orig has shape (len(X), len(num_cols) + len(cat_cols)).
    """
    if isinstance(pipe, CatBoostNativeWrapper) or (
        not hasattr(pipe, "named_steps") and hasattr(pipe, "compute_shap_values")
    ):
        return pipe.compute_shap_values(X, X_bg=X_bg)

    prep = pipe.named_steps["prep"]
    model = pipe.named_steps["model"]

    X_df = X[list(num_cols) + list(cat_cols)]
    X_bg_df = X_df if X_bg is None else X_bg[list(num_cols) + list(cat_cols)]

    X_t = _as_float_array(prep.transform(X_df))
    X_bg_t = _as_float_array(prep.transform(X_bg_df))
    feat_names = list(prep.get_feature_names_out())

    model_cls = type(model).__name__

    # Linear models (Ridge, ElasticNet, Lasso, etc.) — exact interventional linear SHAP
    if hasattr(model, "coef_") and hasattr(model, "intercept_"):
        coef = np.asarray(model.coef_, dtype=np.float64).reshape(-1)
        intercept = float(np.asarray(model.intercept_).reshape(-1)[0])
        bg_mean = X_bg_t.mean(axis=0)
        shap_t = (X_t - bg_mean) * coef
        base = float(intercept + np.dot(bg_mean, coef))
    else:
        # Tree / GBDT models
        shap_t = None
        base = None
        try:
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(X_t)
            if isinstance(sv, list):
                sv = sv[0]
            shap_t = np.asarray(sv, dtype=np.float64)
            ev = np.asarray(explainer.expected_value, dtype=np.float64).reshape(-1)
            base = float(ev[0])
        except Exception as exc:
            if "XGB" in model_cls:
                import xgboost as xgb

                booster = model.get_booster()
                dmat = xgb.DMatrix(X_t)
                contribs = np.asarray(booster.predict(dmat, pred_contribs=True), dtype=np.float64)
                shap_t = contribs[:, :-1]
                base = float(contribs[0, -1])
            elif "CatBoost" in model_cls:
                from catboost import Pool

                contribs = np.asarray(
                    model.get_feature_importance(data=Pool(X_t), type="ShapValues"),
                    dtype=np.float64,
                )
                shap_t = contribs[:, :-1]
                base = float(contribs[0, -1])
            else:
                raise RuntimeError(f"TreeSHAP failed for {model_cls}: {exc}") from exc

    shap_orig = aggregate_shap_to_original(shap_t, feat_names, num_cols, cat_cols)
    return shap_orig, base


class YalovaWeightedEnsembleV2(BaseEstimator, RegressorMixin):
    """Non-negative simplex weighted ensemble over fitted sklearn Pipelines with exact weighted SHAP."""

    def __init__(
        self,
        estimators: list[tuple[str, Any]],
        weights: list[float] | np.ndarray,
        num_cols: list[str],
        cat_cols: list[str],
    ) -> None:
        self.estimators = estimators
        self.weights = weights
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "YalovaWeightedEnsembleV2":
        w = np.asarray(self.weights, dtype=np.float64)
        if w.shape[0] != len(self.estimators):
            raise ValueError("weights length must match estimators length.")
        if np.any(w < 0) or float(w.sum()) <= 0:
            raise ValueError("weights must be non-negative and sum to > 0.")
        self.weights_ = w / float(w.sum())

        X_sel = X[self.num_cols + self.cat_cols].copy()
        self.fitted_estimators_: list[tuple[str, Any]] = []
        for (name, est), wi in zip(self.estimators, self.weights_):
            est_clone = clone(est)
            est_clone.fit(X_sel, y)
            self.fitted_estimators_.append((name, est_clone))

        self.feature_names_in_ = np.array(self.num_cols + self.cat_cols, dtype=object)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_sel = X[self.num_cols + self.cat_cols]
        pred = np.zeros(len(X_sel), dtype=np.float64)
        for w, (_, est) in zip(self.weights_, self.fitted_estimators_):
            if w > 1e-12:
                pred += w * np.asarray(est.predict(X_sel), dtype=np.float64)
        return pred

    def compute_shap_values(
        self,
        X: pd.DataFrame,
        X_bg: pd.DataFrame | None = None,
    ) -> tuple[np.ndarray, float]:
        """Exact weighted sum of member SHAP values aggregated back to the 26 original features."""
        X_sel = X[self.num_cols + self.cat_cols]
        X_bg_sel = None if X_bg is None else X_bg[self.num_cols + self.cat_cols]
        n_orig = len(self.num_cols) + len(self.cat_cols)
        shap_ens = np.zeros((len(X_sel), n_orig), dtype=np.float64)
        base_ens = 0.0

        for w, (name, est) in zip(self.weights_, self.fitted_estimators_):
            if w <= 1e-12:
                continue
            s_m, b_m = compute_single_pipeline_shap(
                est,
                X_sel,
                self.num_cols,
                self.cat_cols,
                X_bg=X_bg_sel,
            )
            shap_ens += w * s_m
            base_ens += w * b_m

        return shap_ens, float(base_ens)


class YalovaSingleModelWrapperV2(BaseEstimator, RegressorMixin):
    """Thin picklable wrapper around a single fitted Pipeline exposing .compute_shap_values()."""

    def __init__(self, estimator: Any, num_cols: list[str], cat_cols: list[str], name: str = "model") -> None:
        self.estimator = estimator
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.name = name

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "YalovaSingleModelWrapperV2":
        X_sel = X[self.num_cols + self.cat_cols].copy()
        self.fitted_estimator_ = clone(self.estimator)
        self.fitted_estimator_.fit(X_sel, y)
        self.feature_names_in_ = np.array(self.num_cols + self.cat_cols, dtype=object)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.fitted_estimator_.predict(X[self.num_cols + self.cat_cols]), dtype=np.float64)

    def compute_shap_values(
        self,
        X: pd.DataFrame,
        X_bg: pd.DataFrame | None = None,
    ) -> tuple[np.ndarray, float]:
        return compute_single_pipeline_shap(
            self.fitted_estimator_,
            X[self.num_cols + self.cat_cols],
            self.num_cols,
            self.cat_cols,
            X_bg=None if X_bg is None else X_bg[self.num_cols + self.cat_cols],
        )


class YalovaCQRBundleV2:
    """Conformalized Quantile Regression (P10/P50/P90) + kNN OOD distance bundle."""

    def __init__(
        self,
        q10_model: Any,
        q50_model: Any,
        q90_model: Any,
        q_hat: float,
        alpha: float,
        num_cols: list[str],
        cat_cols: list[str],
        ood_imputer: Any,
        ood_scaler: Any,
        ood_nn: Any,
        ood_p95: float,
        ood_p99: float,
        summary_metrics: dict[str, Any] | None = None,
    ) -> None:
        self.q10_model = q10_model
        self.q50_model = q50_model
        self.q90_model = q90_model
        self.q_hat = float(q_hat)
        self.alpha = float(alpha)
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.ood_imputer = ood_imputer
        self.ood_scaler = ood_scaler
        self.ood_nn = ood_nn
        self.ood_p95 = float(ood_p95)
        self.ood_p99 = float(ood_p99)
        self.summary_metrics = dict(summary_metrics or {})

    def predict_intervals(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        """Predict raw and CQR-calibrated P10/P50/P90 intervals in log1p and TL/m2 space.

        Quantiles are equivariant under the monotone expm1 transform, so Duan smearing
        is NOT applied to interval bounds (preserving exact empirical coverage in TL/m2).
        """
        X_sel = X[self.num_cols + self.cat_cols]
        q10 = np.asarray(self.q10_model.predict(X_sel), dtype=np.float64)
        q50 = np.asarray(self.q50_model.predict(X_sel), dtype=np.float64)
        q90 = np.asarray(self.q90_model.predict(X_sel), dtype=np.float64)

        qs = np.sort(np.column_stack([q10, q50, q90]), axis=1)
        q10_raw, q50_log, q90_raw = qs[:, 0], qs[:, 1], qs[:, 2]

        p10_log = q10_raw - self.q_hat
        p90_log = q90_raw + self.q_hat

        def _to_tl(arr_log: np.ndarray) -> np.ndarray:
            return np.maximum(np.expm1(np.clip(arr_log, -5.0, 15.0)), 1.0)

        return {
            "q10_raw_log": q10_raw,
            "q90_raw_log": q90_raw,
            "p10_log": p10_log,
            "p50_log": q50_log,
            "p90_log": p90_log,
            "p10_tl": _to_tl(p10_log),
            "p50_tl": _to_tl(q50_log),
            "p90_tl": _to_tl(p90_log),
        }

    def ood_distance(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        """Compute mean k=5 Euclidean distance in standardized 23-numeric feature space."""
        X_num = self.ood_imputer.transform(X[self.num_cols])
        X_s = self.ood_scaler.transform(X_num)
        dists, _ = self.ood_nn.kneighbors(X_s, n_neighbors=5)
        mean_dist = np.asarray(dists.mean(axis=1), dtype=np.float64)
        return {
            "mean_knn_dist": mean_dist,
            "is_ood_p95": mean_dist > self.ood_p95,
            "is_ood_p99": mean_dist > self.ood_p99,
        }
