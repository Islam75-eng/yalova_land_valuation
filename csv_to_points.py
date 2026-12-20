import os
import pandas as pd
import geopandas as gpd

# File paths
RAW_CSV = "data/raw/value_points.csv"
OUT_DIR = "data/processed"
os.makedirs(OUT_DIR, exist_ok=True)

# 1. Read raw CSV and clean coordinate values
df = pd.read_csv(RAW_CSV)
df["latitude"] = pd.to_numeric(df["latitude"].astype(str).str.replace(",", "").str.strip(), errors="coerce")
df["longitude"] = pd.to_numeric(df["longitude"].astype(str).str.replace(",", "").str.strip(), errors="coerce")

# Drop any row without valid coordinates
df = df.dropna(subset=["latitude", "longitude"]).copy()

# 2. Convert to GeoDataFrame (WGS84 for GeoJSON)
gdf_wgs84 = gpd.GeoDataFrame(
    df,
    geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
    crs="EPSG:4326"
)

# 3. Save GeoJSON copy (for web mapping and visualization)
geojson_path = os.path.join(OUT_DIR, "value_points.geojson")
gdf_wgs84.to_file(geojson_path, driver="GeoJSON")
print(f"[OK] Saved: {geojson_path} ({len(gdf_wgs84)} points)")

# 4. Save projected Shapefile in meters (EPSG:32635) aligned with raster layers
gdf_utm = gdf_wgs84.to_crs("EPSG:32635")
shp_path = os.path.join(OUT_DIR, "value_points.shp")
# Note: ESRI Shapefile automatically truncates attribute names longer than 10 characters
gdf_utm.to_file(shp_path, driver="ESRI Shapefile", encoding="utf-8")
print(f"[OK] Saved: {shp_path}")
