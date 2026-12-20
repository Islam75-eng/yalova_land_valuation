import os
import numpy as np
import osmnx as ox
import rasterio
from rasterio.features import rasterize
from scipy.ndimage import distance_transform_edt

RASTER_DIR = "data/rasters"
REF_RASTER = os.path.join(RASTER_DIR, "yalova_ndvi_30m.tif")

with rasterio.open(REF_RASTER) as src:
    ref_meta = src.meta.copy()
    ref_transform = src.transform
    ref_crs = src.crs
    height, width = src.height, src.width
    pixel_size = abs(ref_transform.a)
    valid_mask = ~np.isnan(src.read(1))

out_meta = ref_meta.copy()
out_meta.update({"dtype": "float32", "compress": "lzw", "nodata": np.nan})

PLACE = "Yalova, Turkey"
ox.settings.use_cache = True
ox.settings.timeout = 180

# Remaining OSM accessibility layers
missing_layers = {
    "yalova_dist_parks_30m": {"leisure": ["park", "garden", "playground"]},
    "yalova_dist_coast_30m": {"natural": "coastline"}
}

for name, tags in missing_layers.items():
    print(f"Downloading: {name} ...")
    gdf = ox.features_from_place(PLACE, tags=tags).to_crs(ref_crs)
    shapes = [(g, 1) for g in gdf.geometry if g is not None and not g.is_empty]
    burned = rasterize(shapes=shapes, out_shape=(height, width), transform=ref_transform, fill=0, dtype=np.uint8)
    dist_meters = (distance_transform_edt(burned == 0) * pixel_size).astype(np.float32)
    dist_meters[~valid_mask] = np.nan

    out_path = os.path.join(RASTER_DIR, f"{name}.tif")
    with rasterio.open(out_path, "w", **out_meta) as dst:
        dst.write(dist_meters, 1)
    print(f"Done: {out_path} ({len(shapes)} features)")

print("ALL DONE!")