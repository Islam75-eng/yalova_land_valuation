import os
import glob
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import matplotlib.pyplot as plt
from libpysal.weights import KNN
from esda.moran import Moran, Moran_Local
from splot.esda import moran_scatterplot, lisa_cluster

# 1. File paths
IN_GEOJSON = "data/processed/value_points.geojson"
RASTERS_DIR = "data/rasters"
OUT_DIR = "data/processed"
IMG_DIR = "images"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(IMG_DIR, exist_ok=True)

# 2. Load points and reproject to projected coordinate system in meters (EPSG:32635)
gdf = gpd.read_file(IN_GEOJSON).to_crs("EPSG:32635")

# Add projected x and y columns in meters
gdf["x"] = gdf.geometry.x
gdf["y"] = gdf.geometry.y

# Extract point coordinates
coords = [(x, y) for x, y in zip(gdf.geometry.x, gdf.geometry.y)]

# 3. Sample all 14 raster layers at each parcel location
raster_files = sorted(glob.glob(os.path.join(RASTERS_DIR, "*.tif")))
print(f"Sampling {len(raster_files)} raster layers at {len(gdf)} points...")

for path in raster_files:
    col_name = os.path.basename(path).replace("yalova_", "").replace("_30m.tif", "")
    with rasterio.open(path) as src:
        vals = [v[0] for v in src.sample(coords)]
        # Replace raster nodata values with NaN
        nodata = src.nodata
        if nodata is not None:
            vals = [np.nan if v == nodata else v for v in vals]
    gdf[col_name] = vals
    print(f"  [OK] Added feature: {col_name}")

# 4. Save required Phase 3 spatial regression outputs
gpkg_path = os.path.join(OUT_DIR, "value_points.gpkg")
shp_path = os.path.join(OUT_DIR, "value_points.shp")
csv_path = os.path.join(OUT_DIR, "regression_dataset.csv")

gdf.to_file(gpkg_path, driver="GPKG")
gdf.to_file(shp_path, driver="ESRI Shapefile", encoding="utf-8")

# Save regression_dataset.csv without geometry column
df_out = gdf.drop(columns=["geometry"]).copy()
df_out.to_csv(csv_path, index=False, encoding="utf-8-sig")

print(f"\n[OK] Saved: {gpkg_path}")
print(f"[OK] Saved: {shp_path}")
print(f"[OK] Saved: {csv_path} (columns: {len(df_out.columns)})")

# 5. Compute Global Moran's I and LISA spatial autocorrelation on unit_tl_m2
gdf["unit_tl_m2"] = pd.to_numeric(gdf["unit_tl_m2"], errors="coerce")
gdf_valid = gdf.dropna(subset=["unit_tl_m2"]).copy()
y_log = np.log1p(gdf_valid["unit_tl_m2"].values)  # Log transform to reduce skewness

w = KNN.from_dataframe(gdf_valid, k=6)
w.transform = "r"

moran = Moran(y_log, w)
print("\n=== Global Moran's I Results (on log1p(unit_tl_m2)) ===")
print(f"Moran's I: {moran.I:.4f}")
print(f"p-value (simulated): {moran.p_sim:.4f}")
print(f"z-score: {moran.z_sim:.4f}")

# Plot LISA cluster map
lisa = Moran_Local(y_log, w)
fig, ax = plt.subplots(1, 2, figsize=(14, 6))
moran_scatterplot(lisa, p=0.05, ax=ax[0])
ax[0].set_title(f"Moran Scatterplot (I = {moran.I:.3f}, p = {moran.p_sim:.4f})")

lisa_cluster(lisa, gdf_valid, p=0.05, ax=ax[1], markersize=35)
ax[1].set_title("LISA Cluster Map — Yalova Land Prices (p < 0.05)")

plt.tight_layout()
lisa_img_path = os.path.join(IMG_DIR, "moran_lisa_map.png")
plt.savefig(lisa_img_path, dpi=200)
print(f"[OK] Saved LISA map to: {lisa_img_path}")
