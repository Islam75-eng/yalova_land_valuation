import os
import re
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from libpysal.weights import KNN
from esda.moran import Moran, Moran_Local
from splot.esda import moran_scatterplot, lisa_cluster

# 1. Load spatial points GeoPackage
gdf = gpd.read_file("data/processed/value_points.gpkg")

# Print a sample of raw numeric columns for verification
print("First 3 raw rows:")
print(gdf[["area_m2", "price_tl", "unit_tl_m2"]].head(3))

# Comprehensive numeric cleaner for currency symbols and locale separators
def clean_number(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    # Strip currency symbols and locale-specific thousand/decimal separators
    s = s.replace("₺", "").replace("TL", "").replace("m²", "").replace("m2", "")
    s = s.replace("٬", "").replace("٫", ".").replace(",", "").replace(" ", "")
    # Keep digits, decimal point, and scientific notation characters only
    s = re.sub(r"[^0-9.\-eE+]", "", s)
    try:
        return float(s)
    except:
        return np.nan

for col in ["area_m2", "price_tl", "unit_tl_m2"]:
    if col in gdf.columns:
        gdf[col] = gdf[col].apply(clean_number)

# Recompute unit_tl_m2 from price_tl / area_m2 where missing
mask_calc = gdf["unit_tl_m2"].isna() & gdf["price_tl"].notna() & gdf["area_m2"].notna() & (gdf["area_m2"] > 0)
gdf.loc[mask_calc, "unit_tl_m2"] = gdf.loc[mask_calc, "price_tl"] / gdf.loc[mask_calc, "area_m2"]

gdf_valid = gdf.dropna(subset=["unit_tl_m2"]).copy()
gdf_valid = gdf_valid[gdf_valid["unit_tl_m2"] > 0].copy()
print(f"\n[OK] Valid points for Moran's I: {len(gdf_valid)}")

if len(gdf_valid) == 0:
    print("Available columns:", list(gdf.columns))
    raise SystemExit("No valid points remaining after numeric cleaning.")

# 2. Update regression_dataset.csv and value_points.gpkg with cleaned numeric fields
gdf_valid.to_file("data/processed/value_points.gpkg", driver="GPKG")
gdf_valid.drop(columns=["geometry"]).to_csv("data/processed/regression_dataset.csv", index=False, encoding="utf-8-sig")

# 3. Compute Global Moran's I on log1p(unit_tl_m2)
y_log = np.log1p(gdf_valid["unit_tl_m2"].values)
w = KNN.from_dataframe(gdf_valid, k=6)
w.transform = "r"

moran = Moran(y_log, w)
print("\n=== Global Moran's I Results ===")
print(f"Moran's I: {moran.I:.4f}")
print(f"p-value (simulated): {moran.p_sim:.4f}")
print(f"z-score: {moran.z_sim:.4f}")

# 4. Plot and save LISA cluster map
lisa = Moran_Local(y_log, w)
fig, ax = plt.subplots(1, 2, figsize=(14, 6))
moran_scatterplot(lisa, p=0.05, ax=ax[0])
ax[0].set_title(f"Moran Scatterplot (I = {moran.I:.3f}, p = {moran.p_sim:.4f})")

lisa_cluster(lisa, gdf_valid, p=0.05, ax=ax[1], markersize=35)
ax[1].set_title("LISA Cluster Map — Yalova Land Prices (p < 0.05)")

plt.tight_layout()
os.makedirs("images", exist_ok=True)
out_img = "images/moran_lisa_map.png"
plt.savefig(out_img, dpi=200)
print(f"[OK] Saved LISA map to: {out_img}")
