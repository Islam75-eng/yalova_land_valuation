"""Comprehensive automated smoke tests for Yalova Land Valuation DSS v2.0.0 (Phase 5)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import py_compile
import re
import subprocess
import sys
import time
import urllib.request
import warnings

import numpy as np
import pandas as pd
from PIL import Image

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src import dss_engine_v2 as eng


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    print("=" * 88)
    print("PHASE 5 SMOKE TEST — YALOVA LAND VALUATION DSS v2.0.0")
    print("=" * 88)

    model_hash_before = sha256_file(eng.BEST_MODEL_V2_PATH)

    # ------------------------------------------------------------------
    # TEST 0: Syntax Compilation & Forced Light Theme Config
    # ------------------------------------------------------------------
    py_compile.compile(os.path.join(ROOT_DIR, "src", "dss_engine_v2.py"), doraise=True)
    py_compile.compile(os.path.join(ROOT_DIR, "app.py"), doraise=True)
    cfg_path = os.path.join(ROOT_DIR, ".streamlit", "config.toml")
    assert os.path.isfile(cfg_path), f"Missing {cfg_path}"
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg_txt = fh.read()
    assert 'base = "light"' in cfg_txt, "config.toml must enforce base = 'light'"
    assert 'primaryColor = "#0D9488"' in cfg_txt, "config.toml must set Coastal Teal primaryColor"
    assert 'secondaryBackgroundColor = "#FFFFFF"' in cfg_txt, "config.toml must set white secondaryBackgroundColor"
    print("[PASS] Test 0: py_compile succeeded & .streamlit/config.toml light executive theme verified")

    # ------------------------------------------------------------------
    # TEST 0b: Programmatic Real Yalova Hero SVG & Brand Emblem (Zero Compass)
    # ------------------------------------------------------------------
    hero_svg = eng.build_yalova_hero_svg()
    assert hero_svg.startswith("<svg") and hero_svg.rstrip().endswith("</svg>"), (
        "build_yalova_hero_svg() must return valid <svg>...</svg>"
    )
    assert 'viewBox="0 0 480 240"' in hero_svg, "Hero SVG missing expected viewBox"
    assert "compass" not in hero_svg.lower(), "Hero SVG must contain zero compass motifs"
    district_paths = re.findall(r'<path[^>]*data-district="([^"]+)"', hero_svg)
    assert len(district_paths) == 6, f"Expected 6 real district <path> elements, got {len(district_paths)}: {district_paths}"
    for d_req in eng.DISTRICT_ORDER:
        assert d_req in district_paths, f"Missing district '{d_req}' in Hero SVG"
    assert not any(line.startswith("    ") for line in hero_svg.splitlines()), (
        "Hero SVG must not have 4-space indented lines (CommonMark safety)"
    )

    emblem_svg = eng.build_rexgeo_emblem_svg(36)
    assert emblem_svg.startswith("<svg") and emblem_svg.rstrip().endswith("</svg>"), (
        "build_rexgeo_emblem_svg() must return valid <svg>...</svg>"
    )
    assert "compass" not in emblem_svg.lower(), "Brand emblem must contain zero compass motifs"
    print(
        f"[PASS] Test 0b: Hero SVG ({len(hero_svg)/1024:.1f} KB, 6 real districts) & RexGeo emblem verified (0 compass motifs)"
    )

    # Load production artifacts
    model, cqr_bundle, metadata, feat_contract = eng.load_model_bundle_v2()
    _, dist_gdf = eng.load_vectors_wgs84()
    sampler = eng.RasterSamplerV2(districts_gdf_wgs84=dist_gdf)
    listings_df = eng.load_public_listings_v2()
    assert len(listings_df) == 302, f"Expected 302 listings, got {len(listings_df)}"
    assert len(metadata["feature_cols"]) == 26, "Expected 26 features"
    assert not sampler.missing_files, f"Missing raster files: {sampler.missing_files}"
    print(f"[PASS] Artifacts loaded | listings={len(listings_df)} | features={len(metadata['feature_cols'])} | missing_rasters=0")

    # Pick 6 real land points (1 per Yalova district) near each district's median coordinates
    test_points = []
    for dname in eng.DISTRICT_ORDER:
        sub = listings_df[listings_df["ilce"] == dname].copy()
        assert not sub.empty, f"No listings found for district {dname}"
        med_lat = sub["latitude"].median()
        med_lon = sub["longitude"].median()
        idx_near = ((sub["latitude"] - med_lat) ** 2 + (sub["longitude"] - med_lon) ** 2).idxmin()
        row = sub.loc[idx_near]
        test_points.append((dname, float(row["latitude"]), float(row["longitude"]), str(row["listing_id"])))

    # ------------------------------------------------------------------
    # TEST 1 & 2: Offline Sampling (6 Districts + 1 Sea Point) & Inference
    # ------------------------------------------------------------------
    print("\n--- Test 1 & 2: 6-District Sampling, CQR, OOD, Raster Parity & TreeSHAP ---")
    std_konut_params = {
        "area_m2": 575.0,
        "imar_durumu": "Konut",
        "tapu_durumu": "Müstakil Tapulu",
        "kaks_emsal": "Belirtilmemiş",
        "gabari": "Belirtilmemiş",
    }

    warm_times = []
    for i, (dname, lat, lon, lid) in enumerate(test_points):
        samp = sampler.sample_point_offline(lat, lon)
        if i > 0:
            warm_times.append(samp["elapsed_ms"])
        assert samp["valid"], f"Expected valid land pixel for {dname} ({lat}, {lon}): {samp['reason']}"

        X_row = eng.build_feature_row_v2(samp, std_konut_params, metadata)
        # Verify clean integer-string landcover
        lc_val = str(X_row["landcover"].iloc[0])
        assert "." not in lc_val, f"landcover must be integer-string, got {lc_val!r}"

        res = eng.predict_parcel_full(X_row, area_m2=575.0, model=model, cqr_bundle=cqr_bundle, metadata=metadata)
        surf_konut = float(samp["precomputed_surfaces"]["pred_konut_tl"])
        parity_diff = abs(res["pred_tl_m2"] - surf_konut)

        assert res["p10_cqr_tl"] < res["p90_cqr_tl"], f"Invalid CQR bounds for {dname}"
        assert res["shap_additivity_err"] < 1e-9, (
            f"SHAP additivity violated for {dname}: {res['shap_additivity_err']}"
        )
        assert parity_diff < 1.0, (
            f"Raster parity mismatch for {dname}: live={res['pred_tl_m2']} vs surf={surf_konut} (diff={parity_diff:.3f})"
        )

        top_pos = res["shap_top_positive"][0] if res["shap_top_positive"] else {"label": "None", "pct_impact": 0.0}
        top_neg = res["shap_top_negative"][0] if res["shap_top_negative"] else {"label": "None", "pct_impact": 0.0}
        print(
            f"  {dname:10s} ({lid} @ {lat:.4f},{lon:.4f}) | {samp['elapsed_ms']:5.1f} ms | "
            f"Pred={res['pred_tl_m2']:9,.2f} (surf diff={parity_diff:.3f}) | "
            f"CQR=[{res['p10_cqr_tl']:7,.0f}, {res['p90_cqr_tl']:8,.0f}] r={res['cqr_ratio']:.2f} | "
            f"Idx={res['price_index']:5.1f} | ZP={res['zoning_premium_ratio']:.2f}x | "
            f"OOD={res['ood_dist']:.2f} ({res['ood_tier']}) | "
            f"SHAP err={res['shap_additivity_err']:.2e} | "
            f"+{top_pos['label']} ({top_pos['pct_impact']:+.1f}%) / "
            f"{top_neg['label']} ({top_neg['pct_impact']:+.1f}%)"
        )

    # Sea / out-of-bounds graceful check
    sea_samp = sampler.sample_point_offline(40.7200, 29.1000)
    assert not sea_samp["valid"], "Expected Marmara Sea point to return valid=False"
    oob_samp = sampler.sample_point_offline(41.0500, 28.9800)
    assert not oob_samp["valid"], "Expected Istanbul out-of-bounds point to return valid=False"
    print(f"  Sea point (40.7200, 29.1000): valid={sea_samp['valid']} | reason='{sea_samp['reason']}'")
    print(f"  OOB point (41.0500, 28.9800): valid={oob_samp['valid']} | reason='{oob_samp['reason']}'")
    print(
        f"[PASS] Test 1 & 2: 6/6 districts valid, raster parity <1.0 TL/m², SHAP err <1e-9, "
        f"warm mean sample time={np.mean(warm_times):.2f} ms"
    )

    # ------------------------------------------------------------------
    # TEST 3: What-If Scenario (Tarla -> Konut Positive Uplift)
    # ------------------------------------------------------------------
    print("\n--- Test 3: What-If Scenario Simulator (Tarla -> Konut) ---")
    d0, lat0, lon0, lid0 = test_points[0]
    samp0 = sampler.sample_point_offline(lat0, lon0)
    sim = eng.run_what_if_v2(
        base_lat=lat0,
        base_lon=lon0,
        base_raw_spatial=samp0["raw_spatial"],
        base_params={
            "area_m2": 575.0,
            "imar_durumu": "Tarla",
            "tapu_durumu": "Müstakil Tapulu",
            "kaks_emsal": "Belirtilmemiş",
            "gabari": "Belirtilmemiş",
        },
        model=model,
        cqr_bundle=cqr_bundle,
        metadata=metadata,
        new_imar_durumu="Konut",
    )
    assert sim["delta_tl_m2"] > 0 and sim["pct_change"] > 0, f"Expected positive uplift: {sim['delta_tl_m2']}"
    assert len(sim["shap_shifts"]) > 0, "Expected non-empty SHAP shift list"
    print(
        f"  {d0} ({lid0}): Tarla {sim['baseline']['pred_tl_m2']:,.0f} -> Konut {sim['scenario']['pred_tl_m2']:,.0f} TL/m² "
        f"(Δ={sim['delta_tl_m2']:+,.0f} TL/m², {sim['pct_change']:+.1f}%) | "
        f"Top SHAP shift: {sim['shap_shifts'][0]['label']} ({sim['shap_shifts'][0]['pct_shift']:+.1f}%)"
    )
    print("[PASS] Test 3: What-If Tarla -> Konut uplift verified")

    # ------------------------------------------------------------------
    # TEST 4: All 5 Folium WGS84 Overlay PNG Generators
    # ------------------------------------------------------------------
    print("\n--- Test 4: Folium WGS84 Overlay PNG Generators (5 Surfaces) ---")
    for layer_key in eng.OVERLAY_LAYER_OPTIONS:
        t0 = time.perf_counter()
        ov = eng.build_overlay_png_wgs84(layer_key, max_dim=600)
        ms = (time.perf_counter() - t0) * 1000.0
        img = Image.open(io.BytesIO(ov["png_bytes"]))
        arr = np.asarray(img)
        assert img.format == "PNG", f"{layer_key} not a valid PNG"
        assert img.mode == "RGBA", f"{layer_key} mode={img.mode}, expected RGBA"
        assert img.width > 100 and img.height > 50, f"{layer_key} invalid size {img.size}"
        alpha = arr[:, :, 3]
        assert int((alpha == 0).sum()) > 0, f"{layer_key} has no transparent NoData pixels"
        assert int((alpha == 255).sum()) > 0, f"{layer_key} has no opaque valid pixels"
        print(
            f"  {layer_key:16s} | {img.size[0]}x{img.size[1]} RGBA | {len(ov['png_bytes'])/1024:6.1f} KB | "
            f"{ms:6.1f} ms | bounds={[[round(v,3) for v in b] for b in ov['bounds']]}"
        )
    print("[PASS] Test 4: All 5 overlay PNGs valid RGBA with transparent NoData")

    # ------------------------------------------------------------------
    # TEST 5: Privacy Verification (Enriched 302 + CSV/GeoJSON + Hostile DF)
    # ------------------------------------------------------------------
    print("\n--- Test 5: Privacy Verification (Zero ilan_no / url / kimden) ---")
    t0 = time.perf_counter()
    enriched = eng.enrich_listings_v2(listings_df, model, cqr_bundle, metadata)
    enrich_ms = (time.perf_counter() - t0) * 1000.0
    assert len(enriched) == 302

    hostile = enriched.head(5).copy()
    hostile["ilan_no"] = "999999"
    hostile["url"] = "https://example.com/private"
    hostile["kimden"] = "Private Seller"

    csv_txt = eng.df_to_csv_bytes(enriched).decode("utf-8-sig").lower()
    gj_txt = eng.df_to_geojson_bytes(enriched).decode("utf-8").lower()
    hostile_csv_txt = eng.df_to_csv_bytes(hostile).decode("utf-8-sig").lower()
    hostile_gj_txt = eng.df_to_geojson_bytes(hostile).decode("utf-8").lower()

    for tok in ["ilan_no", "url", "kimden"]:
        assert tok not in csv_txt, f"Forbidden token '{tok}' leaked into CSV"
        assert tok not in gj_txt, f"Forbidden token '{tok}' leaked into GeoJSON"
        assert tok not in hostile_csv_txt, f"Forbidden token '{tok}' leaked into hostile CSV"
        assert tok not in hostile_gj_txt, f"Forbidden token '{tok}' leaked into hostile GeoJSON"

    gj_obj = json.loads(eng.df_to_geojson_bytes(enriched).decode("utf-8"))
    assert gj_obj["type"] == "FeatureCollection" and len(gj_obj["features"]) == 302
    print(f"  Batch enrich 302 listings: {enrich_ms:.1f} ms | CSV & GeoJSON clean (0 private tokens)")
    print("[PASS] Test 5: Privacy guardrails verified")

    # ------------------------------------------------------------------
    # TEST 6: In-Memory v2.x Retrain Smoke Test (Non-Destructive)
    # ------------------------------------------------------------------
    print("\n--- Test 6: In-Memory Offline Retrain Smoke Test ---")
    with open(eng.TEMPLATE_PATH, "rb") as fh:
        tpl_bytes = fh.read()
    parsed_up, errs, warns = eng.parse_uploaded_file_v2(tpl_bytes, "template_upload.csv")
    assert not errs and parsed_up is not None and len(parsed_up) > 0, f"Template parse errors: {errs}"
    t0 = time.perf_counter()
    rt = eng.retrain_v2_offline_spatial_cv(
        uploaded_df=parsed_up,
        base_df=listings_df,
        sampler=sampler,
        baseline_metadata=metadata,
        merge_with_baseline=True,
    )
    rt_s = time.perf_counter() - t0
    comp = rt["comparison_df"]
    print(f"  Retrained in {rt_s:.2f} s | uploaded={rt['n_uploaded']} | total={len(rt['combined_df'])}")
    print(comp.to_string(index=False))

    model_hash_after = sha256_file(eng.BEST_MODEL_V2_PATH)
    assert model_hash_before == model_hash_after, "Frozen models/v2/best_model_v2.joblib was modified!"
    print("[PASS] Test 6: Retrain completed in-memory; frozen best_model_v2.joblib SHA256 unchanged")

    sampler.close()

    # ------------------------------------------------------------------
    # TEST 7: Streamlit Headless & Full 8-Page AppTest + Rendered Privacy Check
    # ------------------------------------------------------------------
    print("\n--- Test 7: Streamlit Headless Startup & All 8-Page AppTest ---")
    port = 8599
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            os.path.join(ROOT_DIR, "app.py"),
            "--server.headless",
            "true",
            "--server.port",
            str(port),
            "--browser.gatherUsageStats",
            "false",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    health_ok = False
    try:
        for _ in range(30):
            time.sleep(0.5)
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2) as resp:
                    body = resp.read().decode("utf-8").strip()
                    if resp.status == 200 and body == "ok":
                        health_ok = True
                        break
            except Exception:
                pass
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    assert health_ok, "Streamlit headless server failed /_stcore/health check"
    print(f"  Headless server /_stcore/health on port {port}: 200 ok")

    from streamlit.testing.v1 import AppTest

    expected_pages = [
        "Overview",
        "Interactive Map",
        "Fair-Price Check",
        "Search & Filter",
        "What-If Simulator",
        "30 m Spatial Maps",
        "Diagnostics",
        "Upload & Retrain",
    ]

    at = AppTest.from_file(os.path.join(ROOT_DIR, "app.py"), default_timeout=90)
    at.run()
    assert len(at.exception) == 0, f"Overview exception(s): {[(e.type, e.message) for e in at.exception]}"

    nav_radio = at.radio(key="nav_radio")
    assert list(nav_radio.options) == expected_pages, f"Unexpected nav options: {list(nav_radio.options)}"

    # Verify Hero SVG rendered on Overview
    ov_md = "\n".join(str(m.value) for m in at.markdown)
    assert "<svg" in ov_md and 'data-district="Merkez"' in ov_md, (
        "Overview page missing embedded real Yalova Hero SVG"
    )
    assert "RexGeo" in ov_md, "Overview page missing RexGeo branding"

    # Verify zero kimden widgets in sidebar or main
    sb_labels = [str(w.label).lower() for w in list(at.sidebar.selectbox) + list(at.sidebar.text_input) + list(at.sidebar.number_input) + list(at.sidebar.checkbox)]
    assert not any("kimden" in lbl for lbl in sb_labels), f"Forbidden kimden widget in sidebar: {sb_labels}"

    for page_name in expected_pages:
        if page_name != "Overview":
            at.radio(key="nav_radio").set_value(page_name).run()
        if len(at.exception) > 0:
            print(f"  AppTest exceptions on '{page_name}':")
            for ex in at.exception:
                print("   ", ex.type, ex.message)
            raise AssertionError(f"AppTest reported {len(at.exception)} exception(s) on '{page_name}'")

        rendered_parts = (
            [str(x.value) for x in at.markdown]
            + [str(x.value) for x in at.caption]
            + [str(x.value) for x in at.info]
            + [str(x.value) for x in at.warning]
            + [str(x.value) for x in at.success]
            + [str(x.value) for x in at.text]
        )
        rendered_low = "\n".join(rendered_parts).lower()
        for bad_tok in ["ilan_no", "kimden", "ilan_url"]:
            assert bad_tok not in rendered_low, (
                f"Forbidden privacy token '{bad_tok}' rendered on page '{page_name}'"
            )
        page_widget_labels = [
            str(w.label).lower()
            for w in list(at.selectbox) + list(at.multiselect) + list(at.text_input) + list(at.radio)
        ]
        assert not any("kimden" in lbl for lbl in page_widget_labels), (
            f"Forbidden kimden widget rendered on page '{page_name}'"
        )
        print(f"  [OK] Page '{page_name}' rendered cleanly (0 exceptions, privacy clean)")

    print("[PASS] Test 7: Streamlit headless & all 8 AppTest pages passed")

    # ------------------------------------------------------------------
    # TEST 8: Interactive Map v2 Benchmark, Keyless Tiles, Offline & Privacy
    # ------------------------------------------------------------------
    print("\n--- Test 8: Map v2 Benchmark, Keyless Tiles, Offline Mode & Privacy ---")
    t_g0 = time.perf_counter()
    geoms = eng.prepare_map_geometries_v2()
    geom_ms = (time.perf_counter() - t_g0) * 1000.0
    assert geoms["n_districts"] == 6, f"Expected 6 districts, got {geoms['n_districts']}"
    assert geoms["districts_geojson_kb"] < 40.0, (
        f"District GeoJSON exceeds 40 KB budget: {geoms['districts_geojson_kb']} KB"
    )
    gj_dist_txt = json.dumps(geoms["districts_geojson"], ensure_ascii=False).lower()
    for priv_tok in ["ilan_no", "url", "kimden", "ilan_url", "sahibinden", "hepsiemlak", "emlakjet"]:
        assert priv_tok not in gj_dist_txt, f"Forbidden token '{priv_tok}' in districts GeoJSON"

    # Build + render ONLINE map with 302 listings + 30 m overlay + focus marker
    ov_pred = eng.build_overlay_png_wgs84("predicted_price", max_dim=600)
    with warnings.catch_warnings(record=True) as caught_on:
        warnings.simplefilter("always")
        t_b0 = time.perf_counter()
        m_on = eng.build_yalova_map_v2(
            center=eng.YALOVA_CENTER,
            zoom=11,
            use_online_tiles=True,
            map_geometries=geoms,
            listings_df=enriched,
            show_listings=True,
            show_districts=True,
            overlay_info=ov_pred,
            overlay_opacity=0.60,
            selected_point=(40.64934, 29.26020),
            active_districts=["Merkez"],
            show_layer_control=True,
            layer_control_collapsed=False,
            show_minimap=True,
            show_legend=True,
        )
        build_on_ms = (time.perf_counter() - t_b0) * 1000.0
        t_r0 = time.perf_counter()
        html_on = m_on.get_root().render()
        render_on_ms = (time.perf_counter() - t_r0) * 1000.0

    carto_warns = [str(w.message) for w in caught_on if "carto" in str(w.message).lower() or "folium" in str(w.filename).lower()]
    assert not carto_warns, f"Unexpected CartoDB/Folium warning(s): {carto_warns}"
    html_on_low = html_on.lower()
    assert "cartodb" not in html_on_low and "cartocdn" not in html_on_low, "CartoDB URL leaked into online map HTML"
    for req_url_part in [
        "world_light_gray_base",
        "world_imagery",
        "tile.openstreetmap.org/{z}/{x}/{y}.png",
        "world_light_gray_reference",
    ]:
        assert req_url_part in html_on_low, f"Missing keyless tile layer '{req_url_part}' in online map HTML"
    assert "tile.openstreetmap.org/{z}/{y}/{x}.png" not in html_on_low, (
        "Swapped OSM {z}/{y}/{x} URL found in online map HTML"
    )
    for req_feat in [
        '"prefercanvas": true',
        "l.control.minimap",
        "fullscreen",
        "l.control.scale",
        "l.control.layers",
        "districts_pane",
        "labels_pane",
        "listings_pane",
        "focus_pane",
        "pointerevents = 'none'",
    ]:
        assert req_feat in html_on_low, f"Missing expected map feature '{req_feat}' in online map HTML"
    for priv_tok in ["ilan_no", "kimden", "ilan_url", "sahibinden", "hepsiemlak", "emlakjet"]:
        assert priv_tok not in html_on_low, f"Forbidden privacy token '{priv_tok}' in online map HTML"

    # Build + render OFFLINE map with zero external tile URLs
    with warnings.catch_warnings(record=True) as caught_off:
        warnings.simplefilter("always")
        t_b1 = time.perf_counter()
        m_off = eng.build_yalova_map_v2(
            center=eng.YALOVA_CENTER,
            zoom=11,
            use_online_tiles=False,
            map_geometries=geoms,
            listings_df=enriched,
            show_listings=True,
            show_districts=True,
            overlay_info=ov_pred,
            overlay_opacity=0.60,
            selected_point=(40.64934, 29.26020),
            active_districts=["Merkez"],
            show_layer_control=True,
            layer_control_collapsed=False,
            show_minimap=True,
            show_legend=True,
        )
        build_off_ms = (time.perf_counter() - t_b1) * 1000.0
        html_off = m_off.get_root().render()
    html_off_low = html_off.lower()
    assert "l.tilelayer(" not in html_off_low, "Offline map must contain zero L.tileLayer() calls"
    for ext_tok in ["arcgisonline", "openstreetmap", "cartodb", "cartocdn", "control.minimap"]:
        assert ext_tok not in html_off_low, f"External tile/minimap reference '{ext_tok}' leaked into offline map HTML"
    assert '"prefercanvas": true' in html_off_low, "Offline map must use preferCanvas: true"
    assert "districts_pane" in html_off_low and "listings_pane" in html_off_low, "Offline map missing district/listing panes"

    # Static audit of app.py: zero CartoDB, zero external fonts, zero privacy leaks,
    # zero native use_container_width, returned_objects on every st_folium (6 calls)
    with open(os.path.join(ROOT_DIR, "app.py"), "r", encoding="utf-8") as fh:
        app_src = fh.read()
    app_low = app_src.lower()
    assert "cartodb" not in app_low, "CartoDB reference remains in app.py"
    assert "fonts.googleapis.com" not in app_low, "External Google Fonts request found in app.py"
    for priv_tok in ["ilan_no", "kimden", "ilan_url"]:
        assert priv_tok not in app_low, f"Forbidden privacy token '{priv_tok}' found in app.py"
    assert not re.search(r"\burl\b", app_low), "Forbidden word 'url' found in app.py"
    st_folium_calls = re.findall(r"st_folium\((.*?)\)", app_src, flags=re.DOTALL)
    assert len(st_folium_calls) == 6, f"Expected 6 st_folium calls in app.py, found {len(st_folium_calls)}"
    for idx, call_body in enumerate(st_folium_calls, 1):
        assert "returned_objects=" in call_body, f"st_folium call #{idx} missing returned_objects"
    native_ucw = [
        line.strip()
        for line in app_src.splitlines()
        if "use_container_width=" in line and "st_folium" not in line
    ]
    app_no_st_folium = re.sub(r"st_folium\(.*?\)", "", app_src, flags=re.DOTALL)
    assert "use_container_width=" not in app_no_st_folium, (
        f"Deprecated use_container_width found on native Streamlit call: {native_ucw}"
    )

    print(
        f"  District GeoJSON: {geoms['districts_geojson_kb']:.2f} KB (6 districts, prep={geom_ms:.1f} ms, <40 KB OK)"
    )
    print(
        f"  Online map (302 pts + 30m overlay): build={build_on_ms:.1f} ms | render={render_on_ms:.1f} ms | "
        f"HTML={len(html_on)/1024:.1f} KB | warnings={len(carto_warns)}"
    )
    print(
        f"  Offline map (302 pts + 30m overlay): build={build_off_ms:.1f} ms | "
        f"HTML={len(html_off)/1024:.1f} KB | tileLayers=0 | external_tile_urls=0"
    )
    print(
        f"  app.py audit: CartoDB=0 | extFonts=0 | privacyTokens=0 | native use_container_width=0 | "
        f"st_folium returned_objects={len(st_folium_calls)}/6"
    )
    print("[PASS] Test 8: Map v2 benchmark, keyless tiles, offline isolation & privacy passed")

    print("\n" + "=" * 88)
    print("ALL PHASE 5 SMOKE TESTS (INCLUDING 8-PAGE REXGEO UI) PASSED SUCCESSFULLY!")
    print("=" * 88)


if __name__ == "__main__":
    main()
