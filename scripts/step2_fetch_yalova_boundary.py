"""
Step 2 (Task 1): Fetch High-Resolution Yalova Boundaries from OpenStreetMap
===========================================================================
Downloads official OSM administrative polygon boundaries for:
  - Yalova Province ("Yalova, Turkey") — logged for transparency
    (Note: OSM admin_level=4 includes Marmara Sea territorial waters, ~1,926 km².)
  - All 6 Yalova districts (admin_level=6):
      Merkez, Çiftlikköy, Çınarcık, Altınova, Armutlu, Termal

Constructs the official land-only Yalova Province boundary by dissolving the
6 validated district land polygons (EPSG:32635), matching the coastline exactly
(~787.67 km²).

Outputs:
  - data/vectors/yalova_province_osm.geojson       (EPSG:4326)
  - data/vectors/yalova_province_osm_32635.gpkg    (EPSG:32635)
  - data/vectors/yalova_districts_osm.gpkg         (EPSG:32635, standardized `ilce_osm`)
"""

import os
import sys
import warnings

import geopandas as gpd
import osmnx as ox
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

OUT_DIR = os.path.join("data", "vectors")
OUT_PROV_GEOJSON = os.path.join(OUT_DIR, "yalova_province_osm.geojson")
OUT_PROV_GPKG = os.path.join(OUT_DIR, "yalova_province_osm_32635.gpkg")
OUT_DIST_GPKG = os.path.join(OUT_DIR, "yalova_districts_osm.gpkg")

DISTRICT_QUERIES = {
    "Merkez": "Yalova Merkez, Yalova, Turkey",
    "Çiftlikköy": "Çiftlikköy, Yalova, Turkey",
    "Çınarcık": "Çınarcık, Yalova, Turkey",
    "Altınova": "Altınova, Yalova, Turkey",
    "Armutlu": "Armutlu, Yalova, Turkey",
    "Termal": "Termal, Yalova, Turkey",
}

EXPECTED_AREA_KM2 = {
    "Merkez": 149.07,
    "Çiftlikköy": 143.45,
    "Çınarcık": 162.17,
    "Altınova": 112.35,
    "Armutlu": 171.65,
    "Termal": 48.99,
}


def ensure_valid_polygon(geom, label: str):
    """Validate geometry is Polygon/MultiPolygon and fix minor topology via buffer(0)."""
    if geom is None or geom.is_empty:
        raise ValueError(f"{label}: empty geometry returned from OSM.")
    if geom.geom_type not in ("Polygon", "MultiPolygon"):
        raise TypeError(f"{label}: expected Polygon/MultiPolygon, got {geom.geom_type}.")
    fixed = geom.buffer(0)
    if fixed.is_empty or not fixed.is_valid:
        raise ValueError(f"{label}: geometry invalid even after buffer(0).")
    if fixed.geom_type not in ("Polygon", "MultiPolygon"):
        raise TypeError(f"{label}: geometry type changed to {fixed.geom_type} after buffer(0).")
    return fixed


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(os.path.join("private_report", "audit_v2"), exist_ok=True)

    ox.settings.use_cache = True
    ox.settings.timeout = 180

    print("=" * 80)
    print("STEP 2 — FETCH HIGH-RESOLUTION YALOVA BOUNDARIES FROM OSM")
    print("=" * 80)

    # 1. Fetch raw Yalova province relation (for transparency; includes maritime waters)
    print("\n[1/4] Fetching raw OSM province relation: 'Yalova, Turkey' ...")
    prov_raw_4326 = ox.geocode_to_gdf("Yalova, Turkey")
    raw_geom_4326 = ensure_valid_polygon(prov_raw_4326.geometry.iloc[0], "Yalova, Turkey (raw)")
    prov_raw_4326 = gpd.GeoDataFrame(
        [
            {
                "name": "Yalova (OSM raw admin_level=4)",
                "osm_id": str(prov_raw_4326["osm_id"].iloc[0]) if "osm_id" in prov_raw_4326.columns else "",
                "display_name": str(prov_raw_4326["display_name"].iloc[0]) if "display_name" in prov_raw_4326.columns else "",
            }
        ],
        geometry=[raw_geom_4326],
        crs="EPSG:4326",
    )
    prov_raw_32635 = prov_raw_4326.to_crs("EPSG:32635")
    prov_raw_area_km2 = float(prov_raw_32635.geometry.area.iloc[0] / 1e6)
    print(f"  Raw 'Yalova, Turkey' (osm_id={prov_raw_4326['osm_id'].iloc[0]}): {prov_raw_area_km2:,.2f} km²")
    print("  NOTE: OSM admin_level=4 for 'Yalova, Turkey' includes Marmara Sea territorial waters.")
    print("        Using the dissolved union of the 6 official OSM district polygons as the")
    print("        coastline-accurate land-only Yalova Province boundary.")

    # 2. Fetch all 6 official district boundaries (admin_level=6)
    print("\n[2/4] Fetching 6 official OSM district boundaries (admin_level=6) ...")
    district_rows_4326 = []
    for ilce_std, query in DISTRICT_QUERIES.items():
        gdf_q = ox.geocode_to_gdf(query)
        geom_4326 = ensure_valid_polygon(gdf_q.geometry.iloc[0], f"{ilce_std} ({query})")
        osm_id = str(gdf_q["osm_id"].iloc[0]) if "osm_id" in gdf_q.columns else ""
        disp = str(gdf_q["display_name"].iloc[0]) if "display_name" in gdf_q.columns else query
        district_rows_4326.append(
            {
                "ilce_osm": ilce_std,
                "osm_id": osm_id,
                "display_name": disp,
                "geometry": geom_4326,
            }
        )

    districts_4326 = gpd.GeoDataFrame(district_rows_4326, crs="EPSG:4326")
    districts_32635 = districts_4326.to_crs("EPSG:32635").copy()
    districts_32635["geometry"] = [
        ensure_valid_polygon(g, f"{name} (EPSG:32635)")
        for g, name in zip(districts_32635.geometry, districts_32635["ilce_osm"])
    ]
    districts_32635["area_km2"] = (districts_32635.geometry.area / 1e6).round(4)

    # Sanity-check district areas against expected ±15%
    for _, row in districts_32635.iterrows():
        exp = EXPECTED_AREA_KM2[row["ilce_osm"]]
        rel_diff = abs(row["area_km2"] - exp) / exp
        if rel_diff > 0.15:
            raise ValueError(
                f"District {row['ilce_osm']} area {row['area_km2']:.2f} km² differs "
                f"by {rel_diff * 100:.1f}% from expected ~{exp:.2f} km²."
            )

    # 3. Build land-only province polygon from dissolved 6 districts
    print("\n[3/4] Dissolving 6 districts into land-only Yalova Province boundary ...")
    prov_land_geom_32635 = ensure_valid_polygon(
        districts_32635.geometry.union_all(), "Yalova Province (land union, EPSG:32635)"
    )
    prov_land_area_km2 = float(prov_land_geom_32635.area / 1e6)
    sum_district_area_km2 = float(districts_32635["area_km2"].sum())
    area_gap = abs(prov_land_area_km2 - sum_district_area_km2)
    if area_gap >= 0.1:
        raise ValueError(
            f"Area mismatch between dissolved province ({prov_land_area_km2:.4f} km²) "
            f"and sum of 6 districts ({sum_district_area_km2:.4f} km²): diff={area_gap:.4f} km²"
        )

    prov_land_32635 = gpd.GeoDataFrame(
        [
            {
                "name": "Yalova",
                "source": "OSM 6-district land union (admin_level=6)",
                "area_km2": round(prov_land_area_km2, 4),
                "raw_osm_prov_area_km2": round(prov_raw_area_km2, 4),
            }
        ],
        geometry=[prov_land_geom_32635],
        crs="EPSG:32635",
    )

    prov_land_4326 = prov_land_32635.to_crs("EPSG:4326").copy()
    prov_land_4326["geometry"] = [
        ensure_valid_polygon(prov_land_4326.geometry.iloc[0], "Yalova Province (land union, EPSG:4326)")
    ]

    # 4. Save vector outputs
    print("\n[4/4] Saving vector files ...")
    prov_land_4326.to_file(OUT_PROV_GEOJSON, driver="GeoJSON")
    prov_land_32635.to_file(OUT_PROV_GPKG, driver="GPKG")
    districts_32635.to_file(OUT_DIST_GPKG, driver="GPKG")

    print(f"  [OK] {OUT_PROV_GEOJSON} (EPSG:4326)")
    print(f"  [OK] {OUT_PROV_GPKG} (EPSG:32635)")
    print(f"  [OK] {OUT_DIST_GPKG} (EPSG:32635, {len(districts_32635)} districts)")

    # Summary output
    print("\n" + "-" * 80)
    print("AREA SUMMARY (EPSG:32635)")
    print("-" * 80)
    print(f"  Raw OSM 'Yalova, Turkey' (land + Marmara Sea) : {prov_raw_area_km2:10.2f} km²")
    print(f"  Dissolved Yalova Province (land-only union)   : {prov_land_area_km2:10.2f} km²")
    print(f"  Sum of 6 district polygons                    : {sum_district_area_km2:10.2f} km²")
    print(f"  Dissolve vs. Sum gap                          : {area_gap:10.4f} km²")
    print(f"  Implied maritime water excluded               : {prov_raw_area_km2 - prov_land_area_km2:10.2f} km²")
    print("\nDistrict Polygons:")
    disp_cols = ["ilce_osm", "osm_id", "area_km2"]
    table_df = districts_32635[disp_cols].copy()
    table_df["geom_type"] = districts_32635.geometry.geom_type.values
    table_df["is_valid"] = districts_32635.geometry.is_valid.values
    print(table_df.to_string(index=False))

    # Reload verification
    chk_geojson = gpd.read_file(OUT_PROV_GEOJSON)
    chk_prov_gpkg = gpd.read_file(OUT_PROV_GPKG)
    chk_dist_gpkg = gpd.read_file(OUT_DIST_GPKG)
    print("\nReload Verification:")
    print(f"  {OUT_PROV_GEOJSON}: rows={len(chk_geojson)}, crs={chk_geojson.crs}, geom={chk_geojson.geometry.geom_type.tolist()}")
    print(f"  {OUT_PROV_GPKG}: rows={len(chk_prov_gpkg)}, crs={chk_prov_gpkg.crs}, geom={chk_prov_gpkg.geometry.geom_type.tolist()}")
    print(f"  {OUT_DIST_GPKG}: rows={len(chk_dist_gpkg)}, crs={chk_dist_gpkg.crs}, cols={list(chk_dist_gpkg.columns)}")
    print("=" * 80)
    print("[DONE] Task 1 complete.")


if __name__ == "__main__":
    main()
