"""
Step 2C (Tasks 2, 3, 4) — Spatial Autocorrelation v2, Collinearity/VIF Audit & Feature Ablation
================================================================================================
Reads ONLY privacy-clean processed files:
  - data/processed/regression_dataset_v2.csv
  - outputs/v2/feature_schema_v2.json
  - data/vectors/yalova_province_osm_32635.gpkg
  - data/vectors/yalova_districts_osm.gpkg

Outputs (strictly inside outputs/v2/):
  - outputs/v2/spatial_autocorrelation_v2.json
  - outputs/v2/figures/moran_lisa_v2.png (300 DPI)
  - outputs/v2/collinearity_pairs_v2.csv
  - outputs/v2/feature_audit_vif_v2.csv
  - outputs/v2/ablation_results_v2.csv

Does NOT train or save any Phase 3 production model.
"""

import json
import os
import sys
import warnings

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from esda.moran import Moran, Moran_Local
from libpysal.weights import KNN
from lightgbm import LGBMRegressor
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REG_CSV = os.path.join("data", "processed", "regression_dataset_v2.csv")
SCHEMA_JSON = os.path.join("outputs", "v2", "feature_schema_v2.json")
PROV_GPKG = os.path.join("data", "vectors", "yalova_province_osm_32635.gpkg")
DIST_GPKG = os.path.join("data", "vectors", "yalova_districts_osm.gpkg")

OUT_DIR = os.path.join("outputs", "v2")
FIG_DIR = os.path.join(OUT_DIR, "figures")

OUT_SPATIAL_JSON = os.path.join(OUT_DIR, "spatial_autocorrelation_v2.json")
OUT_MORAN_PNG = os.path.join(FIG_DIR, "moran_lisa_v2.png")
OUT_COLLIN_CSV = os.path.join(OUT_DIR, "collinearity_pairs_v2.csv")
OUT_VIF_CSV = os.path.join(OUT_DIR, "feature_audit_vif_v2.csv")
OUT_ABLATION_CSV = os.path.join(OUT_DIR, "ablation_results_v2.csv")

RANDOM_STATE = 42
V1_MORAN_REF = {"I": 0.6062, "p_sim": 0.0010, "z_sim": 20.0590, "k": 6, "n_samples": 303}

QUAD_MAP = {1: "HH", 2: "LH", 3: "LL", 4: "HL"}
CLUSTER_COLORS = {
    "HH": "#d7191c",
    "LL": "#2c7bb6",
    "HL": "#fdae61",
    "LH": "#abd9e9",
    "ns": "#bdbdbd",
}
CLUSTER_LABELS = {
    "HH": "High-High (HH)",
    "LL": "Low-Low (LL)",
    "HL": "High-Low (HL)",
    "LH": "Low-High (LH)",
    "ns": "Not Significant",
}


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


def tag_collinearity_group(a: str, b: str) -> str:
    pair = {a, b}
    if (a.startswith("log_") and a[4:] == b) or (b.startswith("log_") and b[4:] == a):
        return "raw_vs_log"
    if pair <= {"dist_coast", "log_dist_coast", "dist_sea", "log_dist_sea"}:
        return "coast_vs_sea"
    if ({"dist_main_roads", "log_dist_main_roads"} & pair) and (
        {"dist_highway_primary", "log_dist_highway_primary"} & pair
    ):
        return "road_vs_highway"
    built_set = {"builtup_frac30m", "builtup_prob2026", "builtup_share330m", "ndbi", "ndbi_buf330m"}
    if pair <= built_set:
        return "builtup_family"
    if "built_minus_veg" in a or "built_minus_veg" in b:
        return "derived_linear"
    if ("_buf330m" in a and a.replace("_buf330m", "") == b) or (
        "_buf330m" in b and b.replace("_buf330m", "") == a
    ):
        return "buffer_vs_point"
    return "other"


def make_lgbm_pipeline(num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    prep = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ],
        remainder="drop",
    )
    model = LGBMRegressor(
        random_state=RANDOM_STATE,
        verbosity=-1,
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=10,
    )
    return Pipeline([("prep", prep), ("model", model)])


def evaluate_ablation(
    config_name: str,
    df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    splits: list,
    y_raw: np.ndarray,
    y_log: np.ndarray,
    ticari_mask: np.ndarray,
) -> dict:
    X = df[num_cols + cat_cols].copy()
    oof_log = np.zeros(len(df), dtype=np.float64)
    oof_tl = np.zeros(len(df), dtype=np.float64)
    smears = []

    for tr, va in splits:
        pipe = make_lgbm_pipeline(num_cols, cat_cols)
        pipe.fit(X.iloc[tr], y_log[tr])
        pred_tr_log = pipe.predict(X.iloc[tr])
        resid_tr = np.clip(y_log[tr] - pred_tr_log, -4.0, 4.0)
        smear_fold = float(np.mean(np.exp(resid_tr)))
        smears.append(smear_fold)

        pred_va_log = pipe.predict(X.iloc[va])
        oof_log[va] = pred_va_log
        oof_tl[va] = np.maximum(np.exp(np.clip(pred_va_log, -5.0, 15.0)) * smear_fold - 1.0, 0.0)

    assert np.isfinite(oof_log).all() and np.isfinite(oof_tl).all(), f"Non-finite OOF predictions in {config_name}"

    r2_log = float(r2_score(y_log, oof_log))
    rmse_log = float(root_mean_squared_error(y_log, oof_log))
    mae_log = float(mean_absolute_error(y_log, oof_log))
    rmse_tl = float(root_mean_squared_error(y_raw, oof_tl))
    mae_tl = float(mean_absolute_error(y_raw, oof_tl))
    medae_tl = float(np.median(np.abs(y_raw - oof_tl)))
    mape_pct = float(np.mean(np.abs(y_raw - oof_tl) / np.maximum(y_raw, 1e-6)) * 100.0)

    n_ticari = int(ticari_mask.sum())
    tic_mae = float(mean_absolute_error(y_raw[ticari_mask], oof_tl[ticari_mask]))
    tic_mape = float(
        np.mean(np.abs(y_raw[ticari_mask] - oof_tl[ticari_mask]) / np.maximum(y_raw[ticari_mask], 1e-6)) * 100.0
    )

    return {
        "config": config_name,
        "n_num": len(num_cols),
        "n_cat": len(cat_cols),
        "n_features": len(num_cols) + len(cat_cols),
        "R2_log": round(r2_log, 4),
        "RMSE_log": round(rmse_log, 4),
        "MAE_log": round(mae_log, 4),
        "RMSE_TL": round(rmse_tl, 1),
        "MAE_TL": round(mae_tl, 1),
        "MedAE_TL": round(medae_tl, 1),
        "MAPE_pct": round(mape_pct, 2),
        "n_ticari": n_ticari,
        "Ticari_MAE_TL": round(tic_mae, 1),
        "Ticari_MAPE_pct": round(tic_mape, 2),
        "mean_duan_smear": round(float(np.mean(smears)), 4),
    }


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    df = pd.read_csv(REG_CSV, dtype={"landcover": str, "listing_id": str})
    with open(SCHEMA_JSON, "r", encoding="utf-8") as f:
        schema = json.load(f)

    # Confirm privacy invariant on input
    for bad in ["ilan_no", "url", "kimden", "price_tl"]:
        assert bad not in df.columns, f"Unexpected column {bad} in {REG_CSV}"

    n_rows = len(df)
    y_raw = df["unit_tl_m2"].to_numpy(dtype=np.float64)
    y_log = df["log_unit_tl_m2"].to_numpy(dtype=np.float64)
    all_num_cols = schema["numeric_features"]
    cat_cols = schema["categorical_features"]

    # =========================================================================
    # TASK 2: GLOBAL MORAN'S I & LISA (EPSG:32635, k=6 + sensitivity k=4, 8)
    # =========================================================================
    print("=" * 90)
    print("TASK 2 — SPATIAL AUTOCORRELATION v2 (GLOBAL MORAN'S I & LISA)")
    print("=" * 90)

    gdf = gpd.GeoDataFrame(
        df[["listing_id", "ilce", "log_unit_tl_m2", "unit_tl_m2"]],
        geometry=gpd.points_from_xy(df["x"], df["y"]),
        crs="EPSG:32635",
    )

    sensitivity = {}
    moran_primary = None
    lisa_primary = None
    w_primary = None

    for k in [4, 6, 8]:
        w = KNN.from_dataframe(gdf, k=k)
        w.transform = "r"
        np.random.seed(RANDOM_STATE)
        moran_k = Moran(y_log, w, permutations=999)
        sensitivity[f"k={k}"] = {
            "k": k,
            "I": round(float(moran_k.I), 4),
            "expected_I": round(float(moran_k.EI), 4),
            "z_sim": round(float(moran_k.z_sim), 4),
            "p_sim": round(float(moran_k.p_sim), 4),
            "permutations": 999,
        }
        print(
            f"  KNN k={k}: Moran's I = {moran_k.I:.4f} | z_sim = {moran_k.z_sim:.4f} | "
            f"p_sim = {moran_k.p_sim:.4f}"
        )
        if k == 6:
            moran_primary = moran_k
            w_primary = w

    np.random.seed(RANDOM_STATE)
    lisa_primary = Moran_Local(y_log, w_primary, permutations=999)
    lisa_labels = np.where(
        lisa_primary.p_sim < 0.05,
        [QUAD_MAP[int(q)] for q in lisa_primary.q],
        "ns",
    )
    cluster_counts = {lbl: int((lisa_labels == lbl).sum()) for lbl in ["HH", "LL", "HL", "LH", "ns"]}
    print(f"\n  LISA cluster counts (k=6, p < 0.05): {cluster_counts}")
    print(
        f"  v1.0.0 reference (N=303, k=6): I = {V1_MORAN_REF['I']:.4f} | "
        f"z_sim = {V1_MORAN_REF['z_sim']:.4f} | p_sim = {V1_MORAN_REF['p_sim']:.4f}"
    )

    spatial_out = {
        "dataset_version": "v2.0.0",
        "variable": "log_unit_tl_m2 (log1p(unit_tl_m2))",
        "crs": "EPSG:32635",
        "n_samples": int(n_rows),
        "primary_weights": "KNN(k=6), row-standardized",
        "permutations": 999,
        "random_seed": RANDOM_STATE,
        "global_moran_k6": sensitivity["k=6"],
        "sensitivity": sensitivity,
        "lisa_p_threshold": 0.05,
        "lisa_cluster_counts": cluster_counts,
        "comparison_v1": {
            "v1": V1_MORAN_REF,
            "v2_k6": sensitivity["k=6"],
            "delta_I": round(float(moran_primary.I - V1_MORAN_REF["I"]), 4),
            "delta_z_sim": round(float(moran_primary.z_sim - V1_MORAN_REF["z_sim"]), 4),
        },
    }
    with open(OUT_SPATIAL_JSON, "w", encoding="utf-8") as f:
        json.dump(spatial_out, f, ensure_ascii=False, indent=2)
    print(f"[SAVED] {OUT_SPATIAL_JSON}")

    # Dual-panel 300 DPI Moran + LISA figure
    prov_gdf = gpd.read_file(PROV_GPKG)
    dist_gdf = gpd.read_file(DIST_GPKG)
    if str(prov_gdf.crs) != "EPSG:32635":
        prov_gdf = prov_gdf.to_crs("EPSG:32635")
    if str(dist_gdf.crs) != "EPSG:32635":
        dist_gdf = dist_gdf.to_crs("EPSG:32635")

    z = (y_log - y_log.mean()) / y_log.std(ddof=0)
    wz = w_primary.sparse @ z

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.4), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Left panel: Moran Scatterplot
    ax0 = axes[0]
    for lbl in ["ns", "LH", "HL", "LL", "HH"]:
        mask = lisa_labels == lbl
        if not mask.any():
            continue
        ax0.scatter(
            z[mask],
            wz[mask],
            c=CLUSTER_COLORS[lbl],
            s=36 if lbl == "ns" else 56,
            alpha=0.65 if lbl == "ns" else 0.92,
            edgecolor="white" if lbl != "ns" else "#666666",
            linewidth=0.5,
            zorder=2 if lbl == "ns" else 4,
            label=f"{CLUSTER_LABELS[lbl]} (n={int(mask.sum())})",
        )
    x_line = np.linspace(float(z.min()) - 0.3, float(z.max()) + 0.3, 100)
    slope, intercept = np.polyfit(z, wz, 1)
    ax0.plot(x_line, slope * x_line + intercept, color="#222222", lw=1.8, linestyle="-", zorder=3)
    ax0.axhline(0, color="#666666", lw=0.9, ls="--", zorder=1)
    ax0.axvline(0, color="#666666", lw=0.9, ls="--", zorder=1)
    ax0.set_title(
        f"Moran Scatterplot — v2 (N={n_rows}, KNN k=6)\n"
        f"I = {moran_primary.I:.4f}, z = {moran_primary.z_sim:.2f}, p = {moran_primary.p_sim:.4f}",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax0.set_xlabel("Standardized log1p(unit_tl_m2)", fontsize=10.5)
    ax0.set_ylabel("Spatial Lag of Standardized log1p(unit_tl_m2)", fontsize=10.5)
    ax0.grid(True, alpha=0.22, linestyle=":")
    ax0.text(
        0.03,
        0.96,
        f"v1.0.0 ref (N=303):\nI = {V1_MORAN_REF['I']:.4f}, z = {V1_MORAN_REF['z_sim']:.2f}\nΔI = {moran_primary.I - V1_MORAN_REF['I']:+.4f}",
        transform=ax0.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.92),
    )
    ax0.legend(loc="lower right", fontsize=8.3, framealpha=0.93, edgecolor="#cccccc")

    # Right panel: LISA Cluster Map over OSM Province + District boundaries
    ax1 = axes[1]
    prov_gdf.plot(ax=ax1, color="#f2f4f5", edgecolor="#2b2b2b", linewidth=1.0, zorder=1)
    dist_gdf.plot(ax=ax1, color="none", edgecolor="#707880", linewidth=0.7, linestyle="--", zorder=2)

    # Subtle district labels placed at representative points
    label_offsets = {
        "Merkez": (0, -2400),
        "Çiftlikköy": (0, -2400),
        "Altınova": (0, -2200),
        "Çınarcık": (-500, -2800),
        "Armutlu": (-1000, -2500),
        "Termal": (0, -1800),
    }
    for _, row in dist_gdf.iterrows():
        rep = row.geometry.representative_point()
        dname = str(row["ilce_osm"])
        dx, dy = label_offsets.get(dname, (0, 0))
        ax1.text(
            rep.x + dx,
            rep.y + dy,
            dname,
            fontsize=8.2,
            color="#374151",
            fontweight="semibold",
            ha="center",
            va="center",
            alpha=0.85,
            zorder=3,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.65),
        )

    for lbl in ["ns", "LH", "HL", "LL", "HH"]:
        mask = lisa_labels == lbl
        if not mask.any():
            continue
        ax1.scatter(
            df.loc[mask, "x"],
            df.loc[mask, "y"],
            c=CLUSTER_COLORS[lbl],
            s=28 if lbl == "ns" else 62,
            alpha=0.62 if lbl == "ns" else 0.95,
            edgecolor="#444444" if lbl != "ns" else "white",
            linewidth=0.55,
            zorder=4 if lbl == "ns" else 6,
        )

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label=f"{CLUSTER_LABELS[lbl]} (n={cluster_counts[lbl]})",
            markerfacecolor=CLUSTER_COLORS[lbl],
            markeredgecolor="#444444" if lbl != "ns" else "#999999",
            markersize=7.5 if lbl != "ns" else 6.0,
        )
        for lbl in ["HH", "LL", "HL", "LH", "ns"]
    ]
    ax1.legend(handles=legend_handles, loc="lower right", fontsize=8.4, framealpha=0.94, edgecolor="#cccccc")
    ax1.set_title(
        "LISA Local Cluster Map — Yalova Land Prices (p < 0.05)\n"
        "Overlay: Official OSM Province & District Boundaries (EPSG:32635)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xlabel("Easting (m, EPSG:32635)", fontsize=10.5)
    ax1.set_ylabel("Northing (m, EPSG:32635)", fontsize=10.5)
    ax1.set_aspect("equal")
    ax1.ticklabel_format(style="plain", axis="both")
    ax1.tick_params(axis="both", labelsize=8.5)
    ax1.grid(True, alpha=0.2, linestyle=":")

    minx, miny, maxx, maxy = prov_gdf.total_bounds
    pad_x = (maxx - minx) * 0.04
    pad_y = (maxy - miny) * 0.05
    ax1.set_xlim(minx - pad_x, maxx + pad_x)
    ax1.set_ylim(miny - pad_y, maxy + pad_y)

    plt.tight_layout(pad=1.6)
    plt.savefig(OUT_MORAN_PNG, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[SAVED] {OUT_MORAN_PNG} (300 DPI)")

    # =========================================================================
    # TASK 4: DIAGNOSTIC FEATURE ABLATION (SPATIAL BLOCK CV, FIXED LIGHTGBM)
    # =========================================================================
    print("\n" + "=" * 90)
    print("TASK 4 — DIAGNOSTIC FEATURE ABLATION STUDY (5-FOLD SPATIAL BLOCK CV, FIXED LGBM)")
    print("=" * 90)

    kmeans = KMeans(n_clusters=5, random_state=RANDOM_STATE, n_init=20)
    spatial_groups = kmeans.fit_predict(df[["x", "y"]].to_numpy(dtype=np.float64))
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(df, y_log, groups=spatial_groups))

    print("Spatial block distribution (KMeans n=5 on raw EPSG:32635 x, y):")
    for b in range(5):
        m = spatial_groups == b
        dom = df.loc[m, "ilce"].mode().iloc[0]
        med = float(np.median(y_raw[m]))
        print(f"  Block {b}: n={int(m.sum()):3d} | Median={med:,.0f} TL/m² | Dominant={dom}")

    ticari_mask = (df["imar_durumu"].astype(str).str.strip() == "Ticari").to_numpy()
    print(f"Ticari subgroup count: n={int(ticari_mask.sum())}\n")

    a0_num = [
        "x",
        "y",
        "area_m2",
        "log_area_m2",
        "kaks_emsal_num",
        "has_emsal",
        "gabari_num",
        "has_gabari",
        "is_imarli",
        "is_mustakil",
        "built_minus_veg",
        "elevation",
        "slope",
        "ndvi",
        "ndbi",
        "mndwi",
        "viirs",
        "dist_city_center",
        "dist_main_roads",
        "dist_public_transport",
        "dist_schools",
        "dist_hospitals",
        "dist_parks",
        "dist_coast",
        "log_dist_city_center",
        "log_dist_main_roads",
        "log_dist_public_transport",
        "log_dist_schools",
        "log_dist_hospitals",
        "log_dist_parks",
        "log_dist_coast",
        "ndvi_buf330m",
        "ndbi_buf330m",
        "viirs_buf330m",
        "builtup_share330m",
    ]
    gee_v2_add = ["builtup_frac30m", "tree_frac30m", "crop_frac30m", "water_frac30m", "builtup_prob2026"]
    comm_transit_add = [
        "dist_ferry_terminal",
        "dist_highway_primary",
        "dist_commercial_poi",
        "commercial_density_500m",
        "log_dist_ferry_terminal",
        "log_dist_highway_primary",
        "log_dist_commercial_poi",
        "log_commercial_density_500m",
    ]

    a1_num = a0_num + gee_v2_add
    a2_num = a1_num + comm_transit_add
    a3a_num = list(a2_num)
    a3b_num = [c for c in a2_num if c not in {"dist_coast", "log_dist_coast"}] + ["dist_sea", "log_dist_sea"]
    a3c_num = list(a2_num) + ["dist_sea", "log_dist_sea"]
    a4_num = [c for c in a2_num if c not in {"x", "y"}]

    base_configs = [
        ("A0_v1_equiv_no_kimden", a0_num),
        ("A1_plus_gee_v2", a1_num),
        ("A2_plus_commercial_transit", a2_num),
        ("A3a_dist_coast_only", a3a_num),
        ("A3b_dist_sea_only", a3b_num),
        ("A3c_both_sea_and_coast", a3c_num),
        ("A4_without_xy", a4_num),
    ]

    ablation_rows = []
    res_by_name = {}
    for cname, ncols in base_configs:
        row = evaluate_ablation(cname, df, ncols, cat_cols, splits, y_raw, y_log, ticari_mask)
        ablation_rows.append(row)
        res_by_name[cname] = row

    # Select winning coast/sea feature based on A3a vs A3b RMSE_log (tie-break RMSE_TL)
    r_coast = res_by_name["A3a_dist_coast_only"]
    r_sea = res_by_name["A3b_dist_sea_only"]
    if (r_sea["RMSE_log"] < r_coast["RMSE_log"]) or (
        r_sea["RMSE_log"] == r_coast["RMSE_log"] and r_sea["RMSE_TL"] < r_coast["RMSE_TL"]
    ):
        best_coast_log_col = "log_dist_sea"
        losing_coast_log_col = "log_dist_coast"
        losing_coast_raw_col = "dist_coast"
    else:
        best_coast_log_col = "log_dist_coast"
        losing_coast_log_col = "log_dist_sea"
        losing_coast_raw_col = "dist_sea"

    print(
        f"Coast vs Sea decision (A3a vs A3b): selected '{best_coast_log_col}' "
        f"(A3a RMSE_log={r_coast['RMSE_log']:.4f}, RMSE_TL={r_coast['RMSE_TL']:,.1f} | "
        f"A3b RMSE_log={r_sea['RMSE_log']:.4f}, RMSE_TL={r_sea['RMSE_TL']:,.1f})"
    )

    pruned_no_xy_num = [
        "log_area_m2",
        "kaks_emsal_num",
        "has_emsal",
        "gabari_num",
        "has_gabari",
        "is_imarli",
        "is_mustakil",
        "elevation",
        "slope",
        "ndvi",
        "ndbi",
        "mndwi",
        "log_viirs",
        "builtup_frac30m",
        "tree_frac30m",
        "crop_frac30m",
        "water_frac30m",
        "builtup_prob2026",
        "ndvi_buf330m",
        "ndbi_buf330m",
        "log_viirs_buf330m",
        "builtup_share330m",
        "log_dist_city_center",
        "log_dist_main_roads",
        "log_dist_public_transport",
        "log_dist_schools",
        "log_dist_hospitals",
        "log_dist_parks",
        "log_dist_ferry_terminal",
        "log_dist_highway_primary",
        "log_dist_commercial_poi",
        "log_commercial_density_500m",
        best_coast_log_col,
    ]
    pruned_with_xy_num = ["x", "y"] + pruned_no_xy_num

    for cname, ncols in [
        ("A5a_pruned_low_vif_with_xy", pruned_with_xy_num),
        ("A5b_pruned_low_vif_no_xy", pruned_no_xy_num),
    ]:
        row = evaluate_ablation(cname, df, ncols, cat_cols, splits, y_raw, y_log, ticari_mask)
        ablation_rows.append(row)
        res_by_name[cname] = row

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(OUT_ABLATION_CSV, index=False, encoding="utf-8")
    print("\n--- Ablation Results Table ---")
    print(ablation_df.to_string(index=False))
    print(f"[SAVED] {OUT_ABLATION_CSV}")

    # =========================================================================
    # TASK 3: COLLINEARITY AUDIT & EXACT OLS VIF MATRIX
    # =========================================================================
    print("\n" + "=" * 90)
    print("TASK 3 — COLLINEARITY AUDIT & EXACT OLS VIF MATRIX")
    print("=" * 90)

    df_num_full = df[all_num_cols].copy()
    pearson_mat = df_num_full.corr(method="pearson")
    spearman_mat = df_num_full.corr(method="spearman")

    collin_rows = []
    p_cols = list(all_num_cols)
    for i in range(len(p_cols)):
        for j in range(i + 1, len(p_cols)):
            fa, fb = p_cols[i], p_cols[j]
            pr = float(pearson_mat.at[fa, fb])
            sr = float(spearman_mat.at[fa, fb])
            if abs(pr) >= 0.85 or abs(sr) >= 0.85:
                collin_rows.append(
                    {
                        "feature_a": fa,
                        "feature_b": fb,
                        "pearson_r": round(pr, 4),
                        "spearman_r": round(sr, 4),
                        "max_abs_r": round(max(abs(pr), abs(sr)), 4),
                        "pair_group": tag_collinearity_group(fa, fb),
                    }
                )

    collin_df = pd.DataFrame(collin_rows).sort_values("max_abs_r", ascending=False).reset_index(drop=True)
    collin_df.to_csv(OUT_COLLIN_CSV, index=False, encoding="utf-8")
    print(f"High-collinearity pairs (|pearson| >= 0.85 or |spearman| >= 0.85): {len(collin_df)}")
    print("Pair counts by group:", collin_df["pair_group"].value_counts().to_dict())
    print("\nTop 20 high-collinearity pairs:")
    print(collin_df.head(20).to_string(index=False))
    print(f"[SAVED] {OUT_COLLIN_CSV}")

    # Exact OLS VIF — (a) full numeric set (53) & (b) pruned numeric set (35 with x,y)
    vif_full = compute_ols_vif(df[all_num_cols])
    vif_pruned = compute_ols_vif(df[pruned_with_xy_num])

    drop_reasons = {}
    for c in all_num_cols:
        if c in pruned_with_xy_num:
            drop_reasons[c] = ""
        elif c == "area_m2":
            drop_reasons[c] = "raw_duplicate_of_log_area_m2"
        elif c.startswith("dist_") or c in {"viirs", "viirs_buf330m", "commercial_density_500m"}:
            if c == losing_coast_raw_col:
                drop_reasons[c] = f"raw_and_losing_coast_sea_vs_{best_coast_log_col}"
            else:
                drop_reasons[c] = f"raw_duplicate_of_log_{c}"
        elif c == losing_coast_log_col:
            drop_reasons[c] = f"losing_coast_sea_vs_{best_coast_log_col}"
        elif c in {"built_minus_veg", "built_minus_veg_buf330m"}:
            drop_reasons[c] = "exact_linear_combo_ndbi_minus_ndvi"
        else:
            drop_reasons[c] = "pruned"

    vif_rows = []
    for c in all_num_cols:
        vf = vif_full[c]
        vp = vif_pruned.get(c, np.nan)
        vif_rows.append(
            {
                "feature": c,
                "vif_full": round(vf, 2) if np.isfinite(vf) else np.inf,
                "vif_pruned": (round(vp, 2) if np.isfinite(vp) else np.inf) if pd.notna(vp) else np.nan,
                "in_pruned_set": bool(c in pruned_with_xy_num),
                "drop_reason": drop_reasons[c],
            }
        )

    vif_df = pd.DataFrame(vif_rows).sort_values("vif_full", ascending=False).reset_index(drop=True)
    vif_df.to_csv(OUT_VIF_CSV, index=False, encoding="utf-8")

    print(f"\nTop 15 VIF scores — FULL set (p={len(all_num_cols)}):")
    print(vif_df.head(15)[["feature", "vif_full", "vif_pruned", "in_pruned_set", "drop_reason"]].to_string(index=False))

    print(f"\nTop 15 VIF scores — PRUNED set (p={len(pruned_with_xy_num)}):")
    vif_pruned_sorted = vif_df[vif_df["in_pruned_set"]].sort_values("vif_pruned", ascending=False)
    print(vif_pruned_sorted.head(15)[["feature", "vif_full", "vif_pruned"]].to_string(index=False))
    print(f"[SAVED] {OUT_VIF_CSV}")

    print("\n[DONE] Tasks 2, 3, and 4 complete.")


if __name__ == "__main__":
    main()
