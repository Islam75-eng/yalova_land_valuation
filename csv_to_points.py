import os
import pandas as pd
import geopandas as gpd

# مسارات الملفات
RAW_CSV = "data/raw/value_points.csv"
OUT_DIR = "data/processed"
os.makedirs(OUT_DIR, exist_ok=True)

# 1. قراءة الملف وتنظيف أسماء الأعمدة وأرقام الإحداثيات
df = pd.read_csv(RAW_CSV)
df["latitude"] = pd.to_numeric(df["latitude"].astype(str).str.replace(",", "").str.strip(), errors="coerce")
df["longitude"] = pd.to_numeric(df["longitude"].astype(str).str.replace(",", "").str.strip(), errors="coerce")

# استبعاد أي صف بدون إحداثيات صالحة
df = df.dropna(subset=["latitude", "longitude"]).copy()

# 2. التحويل إلى GeoDataFrame (نظام WGS84 للـ GeoJSON)
gdf_wgs84 = gpd.GeoDataFrame(
    df,
    geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
    crs="EPSG:4326"
)

# 3. حفظ نسخة GeoJSON (مفيدة للخرائط وتطبيق الويب)
geojson_path = os.path.join(OUT_DIR, "value_points.geojson")
gdf_wgs84.to_file(geojson_path, driver="GeoJSON")
print(f"✔ تم حفظ: {geojson_path} ({len(gdf_wgs84)} نقطة)")

# 4. حفظ نسخة Shapefile بنظام مسقط بالمتر (EPSG:32635) ليتطابق مع طبقات الـ Raster
gdf_utm = gdf_wgs84.to_crs("EPSG:32635")
shp_path = os.path.join(OUT_DIR, "value_points.shp")
# ملاحظة: Shapefile يقص أسماء الأعمدة الأطول من 10 حروف تلقائياً
gdf_utm.to_file(shp_path, driver="ESRI Shapefile", encoding="utf-8")
print(f"✔ تم حفظ: {shp_path}")