import os
import re
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import rasterio
from scipy.ndimage import uniform_filter

from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold, GroupKFold, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import shap

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# =========================
# 1. Configuration and Paths
# =========================
DATA_PATH = "data/processed/regression_dataset.csv"
RASTERS_DIR = "data/rasters"
MODELS_DIR = "models"
IMG_DIR = "images"
OUT_DIR = "data/processed"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

# Feature mode for the final saved model:
# "spatial_grid_ready" = Best for Phase 5 30m mapping (excludes district text ilce; uses x, y and all rasters)
# "full_with_ilce"     = Includes categorical ilce column
# "pure_env_ad"        = Excludes x, y and ilce (pure environmental/accessibility valuation)
FEATURE_MODE = "spatial_grid_ready"
RANDOM_STATE = 42
BUF_WINDOW_PX = 11  # 11 * 30m = 330m x 330m neighborhood window around each point

# =========================
# 2. Data Cleaning & Preparation Utilities
# =========================
def parse_building_param(val, max_reasonable=200.0):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if s == "" or s.lower() in {"belirtilmemiş", "belirtilmemis", "nan", "none", "-", "yok", "serbest", "bilinmiyor"}:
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


def to_clean_object_series(s):
    out = []
    for v in s:
        if pd.isna(v):
            out.append(np.nan)
        else:
            txt = str(v).strip()
            out.append(np.nan if txt == "" or txt.lower() in {"nan", "none", "<na>"} else txt)
    return pd.Series(out, index=s.index, dtype=object)


def compute_and_sample_local_buffers(df):
    """Generate 4 local 330m moving-window mean and built-up share rasters offline without external APIs."""
    base_layers = {
        "ndvi_buf330m": ("yalova_ndvi_30m.tif", False),
        "ndbi_buf330m": ("yalova_ndbi_30m.tif", False),
        "viirs_buf330m": ("yalova_viirs_30m.tif", False),
        "builtup_share330m": ("yalova_landcover_30m.tif", True),
    }
    coords = list(zip(df["x"].astype(float).values, df["y"].astype(float).values))
    added = []

    for col_name, (fname, is_builtup_share) in base_layers.items():
        in_path = os.path.join(RASTERS_DIR, fname)
        out_path = os.path.join(RASTERS_DIR, f"yalova_{col_name}_30m.tif")
        if not os.path.exists(in_path):
            print(f"  [WARN] Skipping {col_name}: file not found ({in_path})")
            continue

        with rasterio.open(in_path) as src:
            arr = src.read(1).astype(np.float32)
            meta = src.meta.copy()
            nodata = src.nodata
            if nodata is not None and not np.isnan(nodata):
                arr[arr == nodata] = np.nan

        valid = np.isfinite(arr).astype(np.float32)
        if is_builtup_share:
            # ESA WorldCover built-up class code = 50
            signal = np.where(valid > 0, (np.round(arr) == 50).astype(np.float32), 0.0)
        else:
            signal = np.where(valid > 0, arr, 0.0)

        num = uniform_filter(signal, size=BUF_WINDOW_PX, mode="nearest")
        den = uniform_filter(valid, size=BUF_WINDOW_PX, mode="nearest")
        out_arr = np.where((valid > 0) & (den > 1e-6), num / np.maximum(den, 1e-6), np.nan).astype(np.float32)

        meta.update({"dtype": "float32", "count": 1, "compress": "lzw", "nodata": np.nan})
        with rasterio.open(out_path, "w", **meta) as dst:
            dst.write(out_arr, 1)

        with rasterio.open(out_path) as src_out:
            vals = [float(v[0]) if np.isfinite(v[0]) else np.nan for v in src_out.sample(coords)]

        df[col_name] = vals
        added.append(col_name)
        print(f"  [OK] Added local 330m buffer raster & feature: {col_name}")

    return df, added


def calc_metrics(y_true, y_pred, y_true_log, y_pred_log):
    rmse = root_mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1e-6))) * 100.0
    r2_tl = r2_score(y_true, y_pred)
    r2_log = r2_score(y_true_log, y_pred_log)
    return {
        "R2_log": float(r2_log),
        "R2_TL": float(r2_tl),
        "RMSE_TL": float(rmse),
        "MAE_TL": float(mae),
        "MAPE_pct": float(mape),
    }


def backtransform(pred_log, smear=1.0):
    return np.maximum(np.exp(np.clip(pred_log, -5, 15)) * smear - 1.0, 0.0)


def make_preprocessor(num_cols, cat_cols, scale_num=False):
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale_num:
        num_steps.append(("scaler", StandardScaler()))
    transformers = [("num", Pipeline(num_steps), num_cols)]
    if cat_cols:
        transformers.append((
            "cat",
            Pipeline([
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            cat_cols,
        ))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def clean_feature_label(name):
    return name.replace("num__", "").replace("cat__", "")


# =========================
# 3. Data Loading & Validation
# =========================
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)
print(f"[OK] Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")

# Validate target variable and projected coordinates
for c in ["area_m2", "unit_tl_m2", "x", "y"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.dropna(subset=["unit_tl_m2", "x", "y"]).copy()
df = df[df["unit_tl_m2"] > 0].reset_index(drop=True)

# Audit price distribution and missing values across the 14 base raster layers
y_raw = df["unit_tl_m2"].astype(float).values
y_log = np.log1p(y_raw)
q = np.percentile(y_raw, [0, 1, 5, 25, 50, 75, 95, 99, 100])
print(f"\n=== Unit Price Distribution (TL/m²) for {len(df)} Parcels ===")
print(f"  Min: {q[0]:,.0f} | P1: {q[1]:,.0f} | P5: {q[2]:,.0f} | Q1: {q[3]:,.0f} | Median: {q[4]:,.0f} | Q3: {q[5]:,.0f} | P95: {q[6]:,.0f} | P99: {q[7]:,.0f} | Max: {q[8]:,.0f}")

raster_cols_check = [c for c in df.columns if c.startswith("dist_") or c in {"elevation", "slope", "ndvi", "ndbi", "mndwi", "viirs", "landcover"}]
nan_report = df[raster_cols_check].isna().sum()
nan_nonzero = nan_report[nan_report > 0]
if len(nan_nonzero) > 0:
    print("\n[WARN] Missing values detected in raster layers at some points (will be median-imputed inside CV):")
    print(nan_nonzero.to_string())
else:
    print("[OK] No missing values in the 14 base raster layers.")

# =========================
# 4. Advanced Feature Engineering
# =========================
print("\nGenerating local 330m neighborhood mean and built-up share rasters offline...")
df, buf_cols = compute_and_sample_local_buffers(df)

# Parse kaks_emsal and gabari from text to numeric + presence flags
if "kaks_emsal" in df.columns:
    df["kaks_emsal_num"] = df["kaks_emsal"].apply(lambda v: parse_building_param(v, max_reasonable=10.0))
    df["has_emsal"] = df["kaks_emsal_num"].notna().astype(float)
    print(f"  [OK] Numeric kaks_emsal: {int(df['has_emsal'].sum())}/{len(df)} valid values")
if "gabari" in df.columns:
    df["gabari_num"] = df["gabari"].apply(lambda v: parse_building_param(v, max_reasonable=100.0))
    df["has_gabari"] = df["gabari_num"].notna().astype(float)
    print(f"  [OK] Numeric gabari: {int(df['has_gabari'].sum())}/{len(df)} valid values")

# Normalize categorical landcover codes (50.0 -> "50")
if "landcover" in df.columns:
    lc_num = pd.to_numeric(df["landcover"], errors="coerce")
    df["landcover"] = lc_num.round().astype("Int64").astype(str).replace("<NA>", np.nan)

# Domain real-estate feature engineering computable for every 30m grid cell
df["log_area_m2"] = np.log1p(np.clip(df["area_m2"].values, 0, None))
dist_cols = [c for c in df.columns if c.startswith("dist_")]
log_dist_cols = []
for c in dist_cols:
    lc = f"log_{c}"
    df[lc] = np.log1p(np.clip(pd.to_numeric(df[c], errors="coerce").values, 0, None))
    log_dist_cols.append(lc)

if "imar_durumu" in df.columns:
    imarli_set = {"Konut", "Villa", "Ticari", "Sanayi", "Turizm"}
    df["is_imarli"] = df["imar_durumu"].astype(str).str.strip().isin(imarli_set).astype(float)
if "tapu_durumu" in df.columns:
    df["is_mustakil"] = (df["tapu_durumu"].astype(str).str.strip() == "Müstakil Tapulu").astype(float)
if "ndbi" in df.columns and "ndvi" in df.columns:
    df["built_minus_veg"] = pd.to_numeric(df["ndbi"], errors="coerce") - pd.to_numeric(df["ndvi"], errors="coerce")

# Save enriched dataset for downstream analysis
enriched_path = os.path.join(OUT_DIR, "regression_dataset_enriched.csv")
df.to_csv(enriched_path, index=False, encoding="utf-8-sig")
print(f"[OK] Saved enriched dataset to: {enriched_path} ({df.shape[1]} columns)")

# Define candidate feature sets for ablation testing
base_num_cols = [
    c for c in (
        ["area_m2", "log_area_m2", "kaks_emsal_num", "has_emsal", "gabari_num", "has_gabari",
         "is_imarli", "is_mustakil", "built_minus_veg",
         "elevation", "slope", "ndvi", "ndbi", "mndwi", "viirs"]
        + dist_cols + log_dist_cols + buf_cols
    )
    if c in df.columns
]
base_cat_cols = [c for c in ["imar_durumu", "tapu_durumu", "kimden", "landcover"] if c in df.columns]

for cc in base_cat_cols + (["ilce"] if "ilce" in df.columns else []):
    df[cc] = to_clean_object_series(df[cc])

feature_sets = {
    "pure_env_ad": (base_num_cols, base_cat_cols),
    "spatial_grid_ready": (base_num_cols + ["x", "y"], base_cat_cols),
    "full_with_ilce": (base_num_cols + ["x", "y"], base_cat_cols + (["ilce"] if "ilce" in df.columns else [])),
}

# =========================
# 5. Spatial Block CV (5 spatial clusters)
# =========================
xy_scaled = StandardScaler().fit_transform(df[["x", "y"]].values)
kmeans = KMeans(n_clusters=5, random_state=RANDOM_STATE, n_init=20)
spatial_groups = kmeans.fit_predict(xy_scaled)
gkf = GroupKFold(n_splits=5)
spatial_splits = list(gkf.split(df, y_log, groups=spatial_groups))

print("\n=== Spatial Block Distribution (Spatial Block CV — 5 Folds) ===")
for b in range(5):
    cnt = int((spatial_groups == b).sum())
    med = float(np.median(y_raw[spatial_groups == b]))
    top_ilce = df.loc[spatial_groups == b, "ilce"].mode().iloc[0] if "ilce" in df.columns else "-"
    print(f"  Block {b}: {cnt:3d} pts | Median: {med:,.0f} TL/m² | Dominant: {top_ilce}")

# Plot spatial CV blocks map for the report
fig, ax = plt.subplots(figsize=(8.5, 5.5))
sc = ax.scatter(df["x"], df["y"], c=spatial_groups, cmap="tab10", s=45, edgecolor="k", linewidth=0.4)
for b in range(5):
    cx, cy = df.loc[spatial_groups == b, "x"].mean(), df.loc[spatial_groups == b, "y"].mean()
    ax.text(cx, cy, f"Block {b}\n(n={(spatial_groups==b).sum()})", fontsize=9, fontweight="bold",
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.85))
ax.set_title("Spatial Block Cross-Validation (KMeans, 5 Folds) — Yalova (EPSG:32635)")
ax.set_xlabel("X (meters)")
ax.set_ylabel("Y (meters)")
ax.set_aspect("equal")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "spatial_cv_blocks.png"), dpi=200)
plt.close()

# =========================
# 6. Feature Set Ablation Comparison
# =========================
print("\n=== Feature Set Ablation Benchmark (RF Regularized, Spatial CV) ===")
ablation_rows = []
for fset_name, (ncols, ccols) in feature_sets.items():
    X_tmp = df[ncols + ccols].copy()
    prep_tmp = make_preprocessor(ncols, ccols, scale_num=False)
    rf_tmp = Pipeline([("prep", prep_tmp), ("model", RandomForestRegressor(n_estimators=250, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1))])
    oof_log = np.zeros(len(df))
    for tr, va in spatial_splits:
        rf_tmp.fit(X_tmp.iloc[tr], y_log[tr])
        oof_log[va] = rf_tmp.predict(X_tmp.iloc[va])
    m = calc_metrics(y_raw, backtransform(oof_log), y_log, oof_log)
    ablation_rows.append({"FeatureSet": fset_name, "N_cols": len(ncols) + len(ccols), **m})
    print(f"  {fset_name:20s} ({len(ncols)+len(ccols):2d} col): R²(log)={m['R2_log']:.4f} | R²(TL)={m['R2_TL']:.4f} | RMSE={m['RMSE_TL']:,.0f} | MAE={m['MAE_TL']:,.0f}")

# Select configured feature set for final model training
num_cols, cat_cols = feature_sets[FEATURE_MODE]
feature_cols = num_cols + cat_cols
X = df[feature_cols].copy()
print(f"\n[OK] Selected feature set ({FEATURE_MODE}): {len(num_cols)} numeric + {len(cat_cols)} categorical = {len(feature_cols)} columns")

# =========================
# 7. Model Definitions & Hyperparameter Tuning (Nested Spatial CV)
# =========================
models_spec = {
    "Ridge_Baseline": (
        True,  # scale_num
        Ridge(),
        {"model__alpha": [1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0]},
        False,
    ),
    "RandomForest": (
        False,
        RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1),
        {
            "model__n_estimators": [200, 350, 500],
            "model__max_depth": [None, 8, 12, 18],
            "model__min_samples_split": [2, 4, 7],
            "model__min_samples_leaf": [1, 2, 3, 4],
            "model__max_features": ["sqrt", 0.5, 0.7, 1.0],
        },
        True,
    ),
    "ExtraTrees": (
        False,
        ExtraTreesRegressor(random_state=RANDOM_STATE, n_jobs=1),
        {
            "model__n_estimators": [200, 350, 500],
            "model__max_depth": [None, 10, 16, 24],
            "model__min_samples_split": [2, 4, 7],
            "model__min_samples_leaf": [1, 2, 3],
            "model__max_features": ["sqrt", 0.6, 0.8, 1.0],
        },
        True,
    ),
    "XGBoost": (
        False,
        XGBRegressor(random_state=RANDOM_STATE, n_jobs=1, objective="reg:squarederror", tree_method="hist"),
        {
            "model__n_estimators": [150, 250, 400],
            "model__max_depth": [2, 3, 4, 5],
            "model__learning_rate": [0.02, 0.04, 0.06, 0.08],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.5, 0.7, 0.9],
            "model__min_child_weight": [1, 3, 5, 8],
            "model__reg_alpha": [0.0, 0.1, 0.5, 1.0],
            "model__reg_lambda": [0.5, 1.0, 3.0, 10.0],
        },
        True,
    ),
    "LightGBM": (
        False,
        LGBMRegressor(random_state=RANDOM_STATE, n_jobs=1, verbose=-1),
        {
            "model__n_estimators": [150, 250, 400],
            "model__max_depth": [-1, 3, 5, 7],
            "model__num_leaves": [7, 15, 25, 31],
            "model__learning_rate": [0.02, 0.04, 0.06, 0.08],
            "model__min_child_samples": [5, 10, 15, 20, 30],
            "model__subsample": [0.75, 0.9, 1.0],
            "model__colsample_bytree": [0.5, 0.7, 0.9],
            "model__reg_alpha": [0.0, 0.1, 0.5, 1.0],
            "model__reg_lambda": [0.0, 1.0, 5.0, 10.0],
        },
        True,
    ),
}

results = []
oof_store = {}          # OOF log predictions per tuned model
oof_store_smear = {}    # OOF TL/m2 predictions with Duan smearing
best_params_full = {}
final_pipelines = {}
rand_kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

print("\n=== Model Training & Comparison: Default vs Tuned (Nested Spatial Block CV) ===")
for name, (scale_num, estimator, param_grid, is_tree) in models_spec.items():
    prep = make_preprocessor(num_cols, cat_cols, scale_num=scale_num)

    # (a) Evaluate Default untuned baseline
    default_pipe = Pipeline([("prep", prep), ("model", estimator)])
    oof_def_log = np.zeros(len(X))
    for tr, va in spatial_splits:
        default_pipe.fit(X.iloc[tr], y_log[tr])
        oof_def_log[va] = default_pipe.predict(X.iloc[va])
    m_def = calc_metrics(y_raw, backtransform(oof_def_log), y_log, oof_def_log)

    # (b) Nested Spatial Block CV for Tuned model — zero data leakage
    oof_tuned_log = np.zeros(len(X))
    oof_tuned_smear_tl = np.zeros(len(X))
    fold_r2_log = []
    inner_cv = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    n_iter = 7 if name == "Ridge_Baseline" else 15

    for tr, va in spatial_splits:
        pipe = Pipeline([("prep", make_preprocessor(num_cols, cat_cols, scale_num=scale_num)), ("model", estimator)])
        search = RandomizedSearchCV(
            pipe,
            param_distributions=param_grid,
            n_iter=n_iter,
            cv=inner_cv,
            scoring="neg_root_mean_squared_error",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        search.fit(X.iloc[tr], y_log[tr])
        inner_best = search.best_estimator_

        tr_pred = inner_best.predict(X.iloc[tr])
        resid_tr = np.clip(y_log[tr] - tr_pred, -4.0, 4.0)
        smear_fold = float(np.clip(np.mean(np.exp(resid_tr)), 0.85, 1.35))

        va_pred = inner_best.predict(X.iloc[va])
        oof_tuned_log[va] = va_pred
        oof_tuned_smear_tl[va] = backtransform(va_pred, smear=smear_fold)
        fold_r2_log.append(r2_score(y_log[va], va_pred))

    m_plain = calc_metrics(y_raw, backtransform(oof_tuned_log), y_log, oof_tuned_log)
    m_smear = calc_metrics(y_raw, oof_tuned_smear_tl, y_log, oof_tuned_log)

    use_smear = m_smear["RMSE_TL"] < m_plain["RMSE_TL"]
    m_best = m_smear if use_smear else m_plain
    oof_store[name] = oof_tuned_log
    oof_store_smear[name] = oof_tuned_smear_tl if use_smear else backtransform(oof_tuned_log)

    # (c) Final Spatial GroupKFold search on full dataset to select production hyperparameters
    final_search = RandomizedSearchCV(
        Pipeline([("prep", make_preprocessor(num_cols, cat_cols, scale_num=scale_num)), ("model", estimator)]),
        param_distributions=param_grid,
        n_iter=(7 if name == "Ridge_Baseline" else 28),
        cv=spatial_splits,
        scoring="neg_root_mean_squared_error",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    final_search.fit(X, y_log)
    best_pipe = final_search.best_estimator_
    final_pipelines[name] = best_pipe
    best_params_full[name] = {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v)) for k, v in final_search.best_params_.items()}

    # (d) Reference comparison against Random 5-Fold CV (quantifies spatial leakage)
    oof_rand_log = np.zeros(len(X))
    for tr, va in rand_kf.split(X):
        p_copy = clone(best_pipe)
        p_copy.fit(X.iloc[tr], y_log[tr])
        oof_rand_log[va] = p_copy.predict(X.iloc[va])
    r2_rand_log = float(r2_score(y_log, oof_rand_log))
    rmse_rand_tl = float(root_mean_squared_error(y_raw, backtransform(oof_rand_log)))

    results.append({
        "Model": name,
        "Default_R2_log": round(m_def["R2_log"], 4),
        "Default_RMSE_TL": round(m_def["RMSE_TL"], 1),
        "Tuned_R2_log": round(m_best["R2_log"], 4),
        "Tuned_R2_log_std": round(float(np.std(fold_r2_log)), 4),
        "Tuned_R2_TL": round(m_best["R2_TL"], 4),
        "Tuned_RMSE_TL": round(m_best["RMSE_TL"], 1),
        "Tuned_MAE_TL": round(m_best["MAE_TL"], 1),
        "Tuned_MAPE_pct": round(m_best["MAPE_pct"], 2),
        "RandomCV_R2_log": round(r2_rand_log, 4),
        "RandomCV_RMSE_TL": round(rmse_rand_tl, 1),
        "Used_Smearing": use_smear,
        "Is_Tree": is_tree,
    })
    print(
        f"  ✔ {name:15s} | Def RMSE={m_def['RMSE_TL']:,.0f} → Tuned RMSE={m_best['RMSE_TL']:,.0f} TL/m² | "
        f"Spatial R²(log)={m_best['R2_log']:.4f} (R² TL={m_best['R2_TL']:.4f}) | "
        f"Random R²(log)={r2_rand_log:.4f} | MAE={m_best['MAE_TL']:,.0f} | MAPE={m_best['MAPE_pct']:.1f}% | Smear={use_smear}"
    )

# (e) Ensemble model: average of top 3 tree-based regressors
tree_df = pd.DataFrame([r for r in results if r["Is_Tree"]]).sort_values("Tuned_RMSE_TL")
top3_names = tree_df["Model"].head(3).tolist()
ens_oof_log = np.mean([oof_store[n] for n in top3_names], axis=0)
ens_oof_tl = np.mean([oof_store_smear[n] for n in top3_names], axis=0)
m_ens = calc_metrics(y_raw, ens_oof_tl, y_log, ens_oof_log)
ens_label = f"Ensemble({'+'.join(top3_names)})"
results.append({
    "Model": ens_label,
    "Default_R2_log": np.nan,
    "Default_RMSE_TL": np.nan,
    "Tuned_R2_log": round(m_ens["R2_log"], 4),
    "Tuned_R2_log_std": np.nan,
    "Tuned_R2_TL": round(m_ens["R2_TL"], 4),
    "Tuned_RMSE_TL": round(m_ens["RMSE_TL"], 1),
    "Tuned_MAE_TL": round(m_ens["MAE_TL"], 1),
    "Tuned_MAPE_pct": round(m_ens["MAPE_pct"], 2),
    "RandomCV_R2_log": np.nan,
    "RandomCV_RMSE_TL": np.nan,
    "Used_Smearing": False,
    "Is_Tree": False,
})
print(f"  ⭐ {ens_label} | Spatial R²(log)={m_ens['R2_log']:.4f} (R² TL={m_ens['R2_TL']:.4f}) | RMSE={m_ens['RMSE_TL']:,.0f} TL/m² | MAPE={m_ens['MAPE_pct']:.1f}%")

# Save model comparison table
res_df = pd.DataFrame(results).sort_values("Tuned_RMSE_TL").reset_index(drop=True)
res_df.to_csv(os.path.join(OUT_DIR, "model_comparison.csv"), index=False, encoding="utf-8-sig")

print("\n=== Final Model Comparison Table (Sorted by Lowest Spatial CV RMSE) ===")
cols_show = ["Model", "Default_RMSE_TL", "Tuned_R2_log", "Tuned_R2_TL", "Tuned_RMSE_TL", "Tuned_MAE_TL", "Tuned_MAPE_pct", "RandomCV_R2_log"]
print(res_df[cols_show].to_string(index=False))

# Select best single tree model to save (supports native TreeSHAP inside the web DSS)
best_tree_row = res_df[res_df["Is_Tree"] == True].iloc[0]
best_name = str(best_tree_row["Model"])
best_use_smear = bool(best_tree_row["Used_Smearing"])
final_pipe = final_pipelines[best_name]
final_pipe.fit(X, y_log)

# Compute bounded Duan smearing factor on full training data
final_tr_resid = np.clip(y_log - final_pipe.predict(X), -4.0, 4.0)
final_smear = float(np.clip(np.mean(np.exp(final_tr_resid)), 0.85, 1.35)) if best_use_smear else 1.0

# Save model and metadata (compatible with Phase 5 mapping & Phase 6 DSS)
model_path = os.path.join(MODELS_DIR, "best_model.joblib")
joblib.dump(final_pipe, model_path)

# Save default feature values for 30m mapping and DSS web app
defaults = {}
for c in num_cols:
    defaults[c] = float(np.nanmedian(df[c].values))
for c in cat_cols:
    mode_vals = df[c].dropna().mode()
    defaults[c] = str(mode_vals.iloc[0]) if len(mode_vals) > 0 else ""

metadata = {
    "model_version": "v1.0.0",
    "training_date": "2026-12-20",
    "best_model": best_name,
    "feature_mode": FEATURE_MODE,
    "target_transform": "log1p",
    "use_smearing": best_use_smear,
    "smearing_factor": final_smear,
    "n_samples": int(len(df)),
    "feature_cols": feature_cols,
    "num_cols": num_cols,
    "cat_cols": cat_cols,
    "buffer_cols": buf_cols,
    "buffer_window_px": BUF_WINDOW_PX,
    "default_values": defaults,
    "best_params": best_params_full[best_name],
    "metrics": {k: (None if pd.isna(v) else (bool(v) if isinstance(v, (bool, np.bool_)) else (float(v) if isinstance(v, (int, float, np.number)) else str(v)))) for k, v in best_tree_row.to_dict().items()},
    "ablation_results": ablation_rows,
}
with open(os.path.join(MODELS_DIR, "model_metadata.json"), "w", encoding="utf-8") as f:
    json.dump(metadata, f, ensure_ascii=False, indent=2)

print(f"\n[OK] Saved best tree model ({best_name}) to: {model_path}")
print(f"[OK] smearing_factor = {final_smear:.4f} | metadata: models/model_metadata.json")

# =========================
# 8. Save private outlier error audit (NEVER commit to GitHub!)
# =========================
best_oof_log = oof_store[best_name]
best_oof_tl = oof_store_smear[best_name]
audit_df = pd.DataFrame({
    "ilan_no": df["ilan_no"] if "ilan_no" in df.columns else np.arange(len(df)),
    "ilce": df["ilce"] if "ilce" in df.columns else "",
    "imar_durumu": df["imar_durumu"] if "imar_durumu" in df.columns else "",
    "area_m2": df["area_m2"],
    "actual_tl_m2": np.round(y_raw, 1),
    "pred_tl_m2": np.round(best_oof_tl, 1),
    "abs_err_tl_m2": np.round(np.abs(y_raw - best_oof_tl), 1),
    "pct_err": np.round(((best_oof_tl - y_raw) / y_raw) * 100.0, 1),
    "spatial_block": spatial_groups,
}).sort_values("abs_err_tl_m2", ascending=False)

audit_path = os.path.join(OUT_DIR, "oof_predictions_private.csv")
audit_df.to_csv(audit_path, index=False, encoding="utf-8-sig")
print("\n=== Top 10 Prediction Errors (for manual audit of anomalous listings/coordinates) ===")
print(audit_df.head(10).to_string(index=False))

# =========================
# 9. Publication-Quality Diagnostic & SHAP Figures for Report
# =========================
# (a) Model comparison chart (Default vs Tuned RMSE)
plot_df = res_df[res_df["Model"] != "Ridge_Baseline"].copy()
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
y_pos = np.arange(len(plot_df))
axes[0].barh(y_pos, plot_df["Tuned_RMSE_TL"], color="#1f77b4", label="Tuned (Nested Spatial CV)")
valid_def = plot_df["Default_RMSE_TL"].notna()
axes[0].scatter(plot_df.loc[valid_def, "Default_RMSE_TL"], y_pos[valid_def], color="#d62728", s=60, zorder=5, label="Default (Untuned)")
axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(plot_df["Model"])
axes[0].invert_yaxis()
axes[0].set_xlabel("RMSE (TL/m²) — Lower is Better")
axes[0].set_title("Model Comparison: RMSE (Spatial Block CV)")
axes[0].legend()

axes[1].barh(y_pos, plot_df["Tuned_R2_log"], color="#2ca02c", label="Spatial Block CV")
valid_rc = plot_df["RandomCV_R2_log"].notna()
axes[1].scatter(plot_df.loc[valid_rc, "RandomCV_R2_log"], y_pos[valid_rc], color="#ff7f0e", s=60, zorder=5, label="Random 5-Fold CV")
axes[1].set_yticks(y_pos)
axes[1].set_yticklabels(plot_df["Model"])
axes[1].invert_yaxis()
axes[1].set_xlabel("R² on log1p(TL/m²) — Higher is Better")
axes[1].set_title("Spatial CV vs Random CV (Over-optimism Check)")
axes[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "model_comparison_chart.png"), dpi=200)
plt.close()

# (b) Best model diagnostics (Actual vs Predicted + Residuals)
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
axes[0].scatter(y_raw, best_oof_tl, alpha=0.65, s=28, edgecolor="k", linewidth=0.3)
lims = [0, max(y_raw.max(), best_oof_tl.max()) * 1.05]
axes[0].plot(lims, lims, "r--", lw=1.5)
axes[0].set_title(f"{best_name}: Actual vs Predicted (TL/m²)")
axes[0].set_xlabel("Actual TL/m²")
axes[0].set_ylabel("Predicted TL/m²")

axes[1].scatter(y_log, best_oof_log, alpha=0.65, s=28, color="#2ca02c", edgecolor="k", linewidth=0.3)
llims = [min(y_log.min(), best_oof_log.min()), max(y_log.max(), best_oof_log.max())]
axes[1].plot(llims, llims, "r--", lw=1.5)
axes[1].set_title(f"{best_name}: log1p(TL/m²) Space")
axes[1].set_xlabel("Actual log1p(TL/m²)")
axes[1].set_ylabel("Predicted log1p(TL/m²)")

resid_log = best_oof_log - y_log
axes[2].hist(resid_log, bins=25, color="#1f77b4", edgecolor="white")
axes[2].axvline(0, color="r", linestyle="--")
axes[2].set_title("Residuals Distribution (log1p scale)")
axes[2].set_xlabel("Predicted - Actual")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "model_diagnostics.png"), dpi=200)
plt.close()

# (c) Explain best model with SHAP (with version-compatibility fallback)
print("\nComputing SHAP values and saving plots...")
prep_fit = final_pipe.named_steps["prep"]
model_fit = final_pipe.named_steps["model"]
X_tr = np.asarray(prep_fit.transform(X), dtype=float)
feat_names = [clean_feature_label(f) for f in prep_fit.get_feature_names_out()]

try:
    explainer = shap.TreeExplainer(model_fit)
    shap_values = explainer.shap_values(X_tr)
except Exception as e:
    print(f"  [WARN] TreeExplainer version mismatch ({e}) — falling back to Permutation/Kernel Explainer...")
    explainer = shap.Explainer(model_fit.predict, X_tr[:min(100, len(X_tr))])
    shap_values = explainer(X_tr).values

if isinstance(shap_values, list):
    shap_values = shap_values[0]

plt.figure(figsize=(10, 6.5))
shap.summary_plot(shap_values, X_tr, feature_names=feat_names, show=False, max_display=15)
plt.title(f"SHAP Summary (Beeswarm) — {best_name} (Yalova Land Valuation)")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "shap_summary.png"), dpi=200, bbox_inches="tight")
plt.close()

plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_tr, feature_names=feat_names, plot_type="bar", show=False, max_display=15)
plt.title(f"SHAP Global Feature Importance — {best_name}")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "shap_importance_bar.png"), dpi=200, bbox_inches="tight")
plt.close()

print("\nPhase 4 completed successfully!")
print("   Saved figures in images/:")
print("   - spatial_cv_blocks.png")
print("   - model_comparison_chart.png")
print("   - model_diagnostics.png")
print("   - shap_summary.png")
print("   - shap_importance_bar.png")
print("   [PRIVACY REMINDER] Keep data/processed/oof_predictions_private.csv in .gitignore (contains ilan_no).")