"""
Yalova Land Parcel Valuation Decision Support System (DSS)
Course: CME434 — Geographic Information Systems, Karabük University
Group: rex | Students: Eslam Magdi Radi Galal (2210213613), Fathi (2210213551)
Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab

100% standalone offline ML & GIS backend using local GeoTIFFs,
models/best_model.joblib, models/model_metadata.json, and anonymized
data/processed/public_listings.csv (L001..L303).
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Tuple

import folium
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import dss_utils as du

# ============================================================
# Page Configuration & Styling
# ============================================================
st.set_page_config(
    page_title="Yalova Land Valuation DSS — Group rex",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2.2rem; }
    [data-testid="stSidebar"] .identity-card,
    .identity-card {
        background-color: #f8fafc !important;
        color: #0f172a !important;
        border: 1px solid #cbd5e1 !important;
        border-left: 4px solid #1d4ed8 !important;
        border-radius: 6px;
        padding: 0.75rem 0.9rem;
        font-size: 0.84rem;
        line-height: 1.45;
        margin-bottom: 0.75rem;
    }
    [data-testid="stSidebar"] .identity-card *,
    .identity-card p,
    .identity-card span,
    .identity-card div,
    .identity-card strong,
    .identity-card em {
        color: #0f172a !important;
    }
    [data-testid="stSidebar"] .identity-card code,
    .identity-card code {
        background-color: #e2e8f0 !important;
        color: #0f172a !important;
        padding: 1px 5px;
        border-radius: 4px;
        font-weight: 600;
    }
    [data-testid="stSidebar"] .disclaimer-box,
    .disclaimer-box {
        background-color: #fffbeb !important;
        border: 1px solid #f59e0b !important;
        border-radius: 6px;
        padding: 0.65rem 0.85rem;
        font-size: 0.80rem;
        color: #78350f !important;
        margin-top: 0.5rem;
    }
    [data-testid="stSidebar"] .disclaimer-box *,
    .disclaimer-box p,
    .disclaimer-box span,
    .disclaimer-box div,
    .disclaimer-box strong,
    .disclaimer-box em {
        color: #78350f !important;
    }
    [data-testid="stAppViewContainer"] .footer-box,
    .footer-box {
        margin-top: 2.5rem;
        padding: 0.9rem 1.1rem;
        background-color: #f1f5f9 !important;
        border-top: 2px solid #cbd5e1 !important;
        border-radius: 6px;
        font-size: 0.82rem;
        color: #0f172a !important;
    }
    [data-testid="stAppViewContainer"] .footer-box *,
    .footer-box p,
    .footer-box span,
    .footer-box div,
    .footer-box strong,
    .footer-box em,
    .footer-box code {
        color: #0f172a !important;
    }
    [data-testid="stAppViewContainer"] .footer-box code,
    .footer-box code {
        background-color: #e2e8f0 !important;
        padding: 1px 5px;
        border-radius: 4px;
    }
    .badge-under { background:#dcfce7; color:#166534; padding:4px 10px; border-radius:999px; font-weight:700; display:inline-block; }
    .badge-fair  { background:#dbeafe; color:#1e40af; padding:4px 10px; border-radius:999px; font-weight:700; display:inline-block; }
    .badge-over  { background:#fee2e2; color:#991b1b; padding:4px 10px; border-radius:999px; font-weight:700; display:inline-block; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# Cached Resources & Data
# ============================================================
@st.cache_resource(show_spinner="Opening local 30m GeoTIFF rasters...")
def get_sampler() -> du.RasterSampler:
    return du.RasterSampler(du.RASTERS_DIR)


@st.cache_resource(show_spinner="Loading LightGBM baseline model...")
def get_baseline_artifacts() -> Tuple[Any, Dict[str, Any]]:
    return du.load_baseline_model_and_metadata()


@st.cache_data(show_spinner="Loading anonymized public listings...")
def get_base_listings() -> pd.DataFrame:
    return du.load_public_listings()


@st.cache_resource(show_spinner="Preparing 30m raster overlay...")
def get_cached_overlay(layer_type: str) -> Dict[str, Any]:
    return du.build_raster_overlay(layer_type=layer_type, max_dim=700)


def init_session_state() -> None:
    if "active_pipe" not in st.session_state:
        pipe, meta = get_baseline_artifacts()
        st.session_state["active_pipe"] = pipe
        st.session_state["active_metadata"] = meta
        st.session_state["is_retrained_session"] = False
        st.session_state["session_overlay"] = None
        st.session_state["retrain_comparison"] = None
    if "active_listings_raw" not in st.session_state:
        st.session_state["active_listings_raw"] = get_base_listings()
    if "clicked_point" not in st.session_state:
        st.session_state["clicked_point"] = None
    if "whatif_transport" not in st.session_state:
        st.session_state["whatif_transport"] = None
    if "whatif_park" not in st.session_state:
        st.session_state["whatif_park"] = None
    if "fp_custom_coords" not in st.session_state:
        st.session_state["fp_custom_coords"] = list(du.YALOVA_CENTER)


def get_active_enriched_listings() -> pd.DataFrame:
    """Compute predictions for active listings using current session model."""
    pipe = st.session_state["active_pipe"]
    meta = st.session_state["active_metadata"]
    raw_df = st.session_state["active_listings_raw"]
    cache_key = (meta.get("model_version"), meta.get("training_date"), len(raw_df))
    if st.session_state.get("_enriched_key") != cache_key:
        st.session_state["_enriched_df"] = du.enrich_listings_with_predictions(raw_df, pipe, meta)
        st.session_state["_enriched_key"] = cache_key
    return st.session_state["_enriched_df"]


# ============================================================
# Map Builder (Online Optional + Graceful Offline Fallback)
# ============================================================
def create_base_map(
    center: Tuple[float, float] = du.YALOVA_CENTER,
    zoom: int = 11,
    use_online_tiles: bool = True,
    overlay_info: Optional[Dict[str, Any]] = None,
    overlay_opacity: float = 0.65,
    sampler: Optional[du.RasterSampler] = None,
) -> folium.Map:
    if use_online_tiles:
        m = folium.Map(
            location=list(center),
            zoom_start=zoom,
            tiles="CartoDB positron",
            control_scale=True,
        )
        folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)
    else:
        # 100% offline mode: no external tile servers
        m = folium.Map(
            location=list(center),
            zoom_start=zoom,
            tiles=None,
            control_scale=True,
        )
        # Draw Yalova study-area bounds rectangle
        bounds = (
            overlay_info["bounds"]
            if overlay_info is not None
            else (sampler.wgs84_bounds if sampler is not None else [[40.46, 28.80], [40.75, 29.58]])
        )
        folium.Rectangle(
            bounds=bounds,
            color="#334155",
            weight=1.5,
            fill=True,
            fill_color="#f8fafc",
            fill_opacity=0.25,
            tooltip="Yalova Study Area (Offline Local Grid Bounds)",
        ).add_to(m)

    if overlay_info is not None:
        folium.raster_layers.ImageOverlay(
            image=overlay_info["data_uri"],
            bounds=overlay_info["bounds"],
            opacity=overlay_opacity,
            name=overlay_info.get("label", "30m Raster Overlay"),
            interactive=False,
            cross_origin=False,
            zindex=1,
        ).add_to(m)

    return m


def add_listing_markers(
    m: folium.Map, df: pd.DataFrame, max_markers: int = 350
) -> None:
    sub = df.dropna(subset=["latitude", "longitude"]).head(max_markers)
    for _, r in sub.iterrows():
        fp = str(r.get("fair_price_class", "Fair (-15% to +15%)"))
        col = du.fair_price_color(fp)
        popup_html = (
            f"<div style='font-family:sans-serif;font-size:12px;min-width:190px;'>"
            f"<b>Listing {r['listing_id']}</b> ({r.get('ilce', '')})<br>"
            f"Zoning: <b>{r.get('imar_durumu', 'N/A')}</b> | Area: <b>{r['area_m2']:,.0f} m²</b><br>"
            f"Asking: <b>{r['unit_tl_m2']:,.0f} TL/m²</b><br>"
            f"Predicted: <b>{r['pred_tl_m2']:,.0f} TL/m²</b><br>"
            f"Diff: <b>{r['diff_pct']:+.1f}%</b><br>"
            f"<span style='color:{col};font-weight:700;'>{fp}</span>"
            f"</div>"
        )
        folium.CircleMarker(
            location=[float(r["latitude"]), float(r["longitude"])],
            radius=5,
            color=col,
            fill=True,
            fill_color=col,
            fill_opacity=0.78,
            weight=1.2,
            popup=folium.Popup(popup_html, max_width=260),
            tooltip=f"{r['listing_id']} | {r.get('imar_durumu', '')} | {r['unit_tl_m2']:,.0f} TL/m² ({r['diff_pct']:+.1f}%)",
        ).add_to(m)


def render_fair_price_badge(label: str) -> str:
    if label.startswith("Underpriced"):
        return f"<span class='badge-under'>{label}</span>"
    if label.startswith("Overpriced"):
        return f"<span class='badge-over'>{label}</span>"
    return f"<span class='badge-fair'>{label}</span>"


def render_download_buttons(df: pd.DataFrame, prefix: str, label_suffix: str = "") -> None:
    clean = du.sanitize_export_df(df)
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            label=f"⬇️ Download CSV {label_suffix}".strip(),
            data=du.df_to_csv_bytes(clean),
            file_name=f"{prefix}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with c2:
        st.download_button(
            label=f"🗺️ Download GeoJSON {label_suffix}".strip(),
            data=du.df_to_geojson_bytes(clean),
            file_name=f"{prefix}.geojson",
            mime="application/geo+json",
            use_container_width=True,
        )


# ============================================================
# Mandatory Identity & Disclaimer (Sidebar + Footer on EVERY Page)
# ============================================================
def render_sidebar() -> Tuple[str, bool]:
    with st.sidebar:
        st.markdown(
            f"""
            <div class="identity-card" style="background-color:#f8fafc;color:#0f172a;border:1px solid #cbd5e1;border-left:4px solid #1d4ed8;border-radius:6px;padding:0.75rem 0.9rem;font-size:0.84rem;line-height:1.45;margin-bottom:0.75rem;">
                <div style="color:#0f172a;font-weight:700;margin-bottom:0.45rem;">{du.PROJECT_TITLE}</div>
                <div style="color:#0f172a;"><strong style="color:#0f172a;">Course:</strong> <span style="color:#0f172a;">{du.COURSE}</span></div>
                <div style="color:#0f172a;"><strong style="color:#0f172a;">Group:</strong> <code style="background-color:#e2e8f0;color:#0f172a;padding:1px 5px;border-radius:4px;font-weight:600;">{du.GROUP_NAME}</code></div>
                <div style="color:#0f172a;"><strong style="color:#0f172a;">Students:</strong></div>
                <div style="color:#0f172a;">• {du.STUDENTS[0]}</div>
                <div style="color:#0f172a;">• {du.STUDENTS[1]}</div>
                <div style="color:#0f172a;"><strong style="color:#0f172a;">Supervisor:</strong> <span style="color:#0f172a;">{du.SUPERVISOR}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            options=[
                "1. Interactive Map & Instant Valuation",
                "2. Fair-Price Check (±15% + SHAP)",
                "3. Search & Filter",
                "4. What-If Scenario Simulator",
                "5. Land Price Index Map",
                "6. Upload & Retrain",
            ],
            index=0,
        )

        st.divider()
        use_online_tiles = st.toggle(
            "Online Basemap Tiles (CartoDB / OSM)",
            value=True,
            help="Turn OFF for 100% offline mode using local raster overlays & study-area bounds.",
        )

        meta = st.session_state["active_metadata"]
        st.caption(
            f"**Active Model:** `{meta.get('best_model')}` (`{meta.get('model_version')}`)  \n"
            f"**Trained:** {meta.get('training_date')} | **N:** {meta.get('n_samples')}  \n"
            f"**Spatial CV R² (log):** {meta.get('metrics', {}).get('Tuned_R2_log', 'N/A')} | "
            f"**RMSE:** {meta.get('metrics', {}).get('Tuned_RMSE_TL', 'N/A')} TL/m²"
        )
        if st.session_state.get("is_retrained_session"):
            if st.button("↩️ Reset to v1.0.0 Baseline", use_container_width=True):
                pipe, bmeta = get_baseline_artifacts()
                st.session_state["active_pipe"] = pipe
                st.session_state["active_metadata"] = bmeta
                st.session_state["active_listings_raw"] = get_base_listings()
                st.session_state["is_retrained_session"] = False
                st.session_state["session_overlay"] = None
                st.session_state["retrain_comparison"] = None
                st.session_state["_enriched_key"] = None
                st.rerun()

        st.markdown(
            f'<div class="disclaimer-box" style="background-color:#fffbeb;color:#78350f;border:1px solid #f59e0b;border-radius:6px;padding:0.65rem 0.85rem;font-size:0.80rem;margin-top:0.5rem;">⚠️ <span style="color:#78350f;">{du.DISCLAIMER_TEXT}</span></div>',
            unsafe_allow_html=True,
        )

    return page, use_online_tiles


def render_footer() -> None:
    st.markdown(
        f"""
        <div class="footer-box" style="margin-top:2.5rem;padding:0.9rem 1.1rem;background-color:#f1f5f9;color:#0f172a;border-top:2px solid #cbd5e1;border-radius:6px;font-size:0.82rem;">
            <strong style="color:#0f172a;">{du.PROJECT_TITLE}</strong> &nbsp;|&nbsp;
            <strong style="color:#0f172a;">Group:</strong> <code style="background-color:#e2e8f0;color:#0f172a;padding:1px 5px;border-radius:4px;">{du.GROUP_NAME}</code> &nbsp;|&nbsp;
            <strong style="color:#0f172a;">Students:</strong> <span style="color:#0f172a;">{du.STUDENTS[0]} &amp; {du.STUDENTS[1]}</span> &nbsp;|&nbsp;
            <strong style="color:#0f172a;">Supervisor:</strong> <span style="color:#0f172a;">{du.SUPERVISOR}</span> &nbsp;|&nbsp;
            <strong style="color:#0f172a;">Course:</strong> <span style="color:#0f172a;">{du.COURSE}</span><br>
            <em style="color:#334155;">{du.DISCLAIMER_TEXT}</em>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# Page 1: Interactive Map & Instant Valuation
# ============================================================
def page_interactive_map(sampler: du.RasterSampler, use_online_tiles: bool) -> None:
    st.title("🗺️ Interactive Map & Instant Parcel Valuation")
    st.caption(
        "Click anywhere inside Yalova to sample all 20 local 30 m GeoTIFF layers offline "
        "(14 base + 4 local 330 m buffers + predicted price & price index) or click any anonymized listing marker (L001–L303)."
    )

    listings_df = get_active_enriched_listings()
    pipe = st.session_state["active_pipe"]
    meta = st.session_state["active_metadata"]
    defaults = meta["default_values"]

    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([1.2, 1.2, 1.0])
    with col_ctrl1:
        show_markers = st.checkbox("Show anonymized listings (L001–L303)", value=True)
    with col_ctrl2:
        show_overlay = st.checkbox(
            "Show 30 m Price Index overlay", value=(not use_online_tiles)
        )
    with col_ctrl3:
        overlay_opacity = st.slider("Overlay opacity", 0.15, 0.95, 0.55, 0.05)

    with st.expander("Optional: Customize Parcel Attributes for Clicked-Point Live Prediction", expanded=False):
        pc1, pc2, pc3, pc4 = st.columns(4)
        p_area = pc1.number_input("Area (m²)", min_value=50.0, max_value=100000.0, value=float(defaults["area_m2"]), step=25.0)
        p_imar = pc2.selectbox("Zoning (İmar)", du.IMAR_OPTIONS, index=du.IMAR_OPTIONS.index(defaults["imar_durumu"]) if defaults["imar_durumu"] in du.IMAR_OPTIONS else 0)
        p_tapu = pc3.selectbox("Title Deed (Tapu)", du.TAPU_OPTIONS, index=du.TAPU_OPTIONS.index(defaults["tapu_durumu"]) if defaults["tapu_durumu"] in du.TAPU_OPTIONS else 0)
        p_emsal = pc4.text_input("FAR / Emsal (optional)", value="Belirtilmemiş")

    overlay_info = get_cached_overlay("price_index") if show_overlay else None
    m = create_base_map(
        center=du.YALOVA_CENTER,
        zoom=11,
        use_online_tiles=use_online_tiles,
        overlay_info=overlay_info,
        overlay_opacity=overlay_opacity,
        sampler=sampler,
    )

    if show_markers:
        add_listing_markers(m, listings_df)

    if st.session_state["clicked_point"] is not None:
        clat, clon = st.session_state["clicked_point"]
        folium.Marker(
            location=[clat, clon],
            icon=folium.Icon(color="darkblue", icon="crosshairs", prefix="fa"),
            tooltip=f"Selected Point ({clat:.5f}, {clon:.5f})",
        ).add_to(m)

    if use_online_tiles:
        folium.LayerControl(collapsed=True).add_to(m)

    map_col, info_col = st.columns([1.65, 1.0])
    with map_col:
        map_out = st_folium(m, width=None, height=540, key="instant_val_map")
        if map_out and map_out.get("last_clicked"):
            lc = map_out["last_clicked"]
            new_pt = (float(lc["lat"]), float(lc["lng"]))
            if st.session_state["clicked_point"] != new_pt:
                st.session_state["clicked_point"] = new_pt
                st.rerun()

    with info_col:
        st.subheader("📍 Instant Point Valuation")
        if st.session_state["clicked_point"] is None:
            st.info("Click any location on the Yalova map to sample all 20 local GeoTIFF layers and view an instant ML valuation.")
            st.caption("Marker Legend: 🟢 Underpriced (< -15%) | 🔵 Fair (-15% to +15%) | 🔴 Overpriced (> +15%)")
            return

        clat, clon = st.session_state["clicked_point"]
        t0 = time.perf_counter()
        raster_vals, x_utm, y_utm, in_area = sampler.sample_point_latlon(clat, clon)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        st.caption(f"Coords: `{clat:.5f}, {clon:.5f}` (UTM 35N: `{x_utm:,.0f}, {y_utm:,.0f}`) • Sampled 20 rasters in **{elapsed_ms:.1f} ms**")

        if not in_area:
            st.warning("Selected point is outside the valid Yalova 30 m study-area raster mask (e.g., sea or outside province). Please click on land inside Yalova.")
            return

        parcel_params = {
            "area_m2": p_area,
            "imar_durumu": p_imar,
            "tapu_durumu": p_tapu,
            "kaks_emsal": p_emsal,
            "gabari": "Belirtilmemiş",
        }
        X_row = du.build_feature_row(clat, clon, raster_vals, parcel_params, meta, x=x_utm, y=y_utm)
        pred_live_arr, _ = du.predict_tl_m2(X_row, pipe, meta)
        pred_live = float(pred_live_arr[0])
        surf_price = raster_vals.get("predicted_price", np.nan)
        surf_index = raster_vals.get("price_index", np.nan)

        m1, m2 = st.columns(2)
        m1.metric("Predicted Price (Live)", f"{pred_live:,.0f} TL/m²", help="Computed live with your selected parcel attributes.")
        m2.metric("Price Index (Median=100)", f"{surf_index:,.1f}" if np.isfinite(surf_index) else "N/A", help="From 30 m standardized surface (yalova_price_index_30m.tif).")

        m3, m4 = st.columns(2)
        m3.metric("Estimated Total Value", f"{pred_live * p_area:,.0f} TL")
        m4.metric("30 m Surface Baseline", f"{surf_price:,.0f} TL/m²" if np.isfinite(surf_price) else "N/A")

        st.markdown("**Key Local GIS & Remote-Sensing Layers**")
        summary_rows = [
            ("Elevation", f"{raster_vals.get('elevation', np.nan):.1f} m"),
            ("Slope", f"{raster_vals.get('slope', np.nan):.1f}°"),
            ("Land Cover", du.format_landcover(raster_vals.get("landcover"))),
            ("NDVI / 330 m Avg", f"{raster_vals.get('ndvi', np.nan):.3f} / {raster_vals.get('ndvi_buf330m', np.nan):.3f}"),
            ("NDBI / 330 m Avg", f"{raster_vals.get('ndbi', np.nan):.3f} / {raster_vals.get('ndbi_buf330m', np.nan):.3f}"),
            ("VIIRS / 330 m Avg", f"{raster_vals.get('viirs', np.nan):.2f} / {raster_vals.get('viirs_buf330m', np.nan):.2f}"),
            ("330 m Built-up Share", f"{raster_vals.get('builtup_share330m', np.nan)*100:.1f}%"),
            ("Dist. to City Center", f"{raster_vals.get('dist_city_center', np.nan):,.0f} m"),
            ("Dist. to Coast", f"{raster_vals.get('dist_coast', np.nan):,.0f} m"),
            ("Dist. to Main Roads", f"{raster_vals.get('dist_main_roads', np.nan):,.0f} m"),
            ("Dist. to Public Transport", f"{raster_vals.get('dist_public_transport', np.nan):,.0f} m"),
            ("Dist. to Parks / Schools / Hosp.", f"{raster_vals.get('dist_parks', np.nan):,.0f} / {raster_vals.get('dist_schools', np.nan):,.0f} / {raster_vals.get('dist_hospitals', np.nan):,.0f} m"),
        ]
        st.dataframe(pd.DataFrame(summary_rows, columns=["Layer", "Value"]), use_container_width=True, hide_index=True, height=280)

        export_row = pd.DataFrame(
            [
                {
                    "latitude": clat,
                    "longitude": clon,
                    "x_utm35": round(x_utm, 2),
                    "y_utm35": round(y_utm, 2),
                    "area_m2": p_area,
                    "imar_durumu": p_imar,
                    "tapu_durumu": p_tapu,
                    "kaks_emsal": p_emsal,
                    "pred_live_tl_m2": round(pred_live, 2),
                    "pred_total_tl": round(pred_live * p_area, 0),
                    "surface_price_tl_m2": round(surf_price, 2) if np.isfinite(surf_price) else None,
                    "surface_price_index": round(surf_index, 2) if np.isfinite(surf_index) else None,
                    **{k: (round(v, 4) if np.isfinite(v) else None) for k, v in raster_vals.items() if k not in ("predicted_price", "price_index")},
                }
            ]
        )
        render_download_buttons(export_row, prefix="yalova_point_valuation", label_suffix="(Point)")


# ============================================================
# Page 2: Fair-Price Check (±15% + SHAP)
# ============================================================
def page_fair_price_check(sampler: du.RasterSampler, use_online_tiles: bool) -> None:
    st.title("⚖️ Fair-Price Check (±15% Threshold) & SHAP Explainability")
    st.caption(
        "Evaluate whether an anonymized listing or custom parcel is Underpriced (< -15%), Fair (-15% to +15%), "
        "or Overpriced (> +15%), and inspect the top 3 SHAP drivers explaining the ML valuation."
    )

    listings_df = get_active_enriched_listings()
    pipe = st.session_state["active_pipe"]
    meta = st.session_state["active_metadata"]

    mode = st.radio(
        "Input Mode",
        ["Select Anonymized Listing (L001–L303)", "Enter Custom Parcel Parameters"],
        horizontal=True,
    )

    X_row = None
    asking_total_tl = None
    asking_unit_tl = None
    area_m2 = None
    parcel_summary: Dict[str, Any] = {}

    if mode.startswith("Select"):
        options = [
            f"{r['listing_id']} — {r.get('ilce', '')} | {r.get('imar_durumu', '')} | {r['area_m2']:,.0f} m² | Asking: {r['price_tl']:,.0f} TL"
            for _, r in listings_df.iterrows()
        ]
        sel_idx = st.selectbox("Choose an anonymized listing", range(len(options)), format_func=lambda i: options[i])
        rec = listings_df.iloc[sel_idx]
        X_row = du.prepare_features_dataframe(listings_df.iloc[[sel_idx]], meta)
        area_m2 = float(rec["area_m2"])
        asking_total_tl = float(rec["price_tl"])
        asking_unit_tl = float(rec["unit_tl_m2"])
        parcel_summary = {
            "listing_id": rec["listing_id"],
            "latitude": float(rec["latitude"]),
            "longitude": float(rec["longitude"]),
            "ilce": rec.get("ilce", ""),
            "imar_durumu": rec.get("imar_durumu", ""),
            "tapu_durumu": rec.get("tapu_durumu", ""),
            "kaks_emsal": rec.get("kaks_emsal", "Belirtilmemiş"),
            "gabari": rec.get("gabari", "Belirtilmemiş"),
            "area_m2": area_m2,
        }
    else:
        left, right = st.columns([1.2, 1.0])
        with left:
            st.markdown("**Click the map to set parcel location** (or enter lat/lon on the right):")
            clat, clon = st.session_state["fp_custom_coords"]
            overlay_info = get_cached_overlay("price_index") if not use_online_tiles else None
            m = create_base_map(
                center=(clat, clon),
                zoom=11,
                use_online_tiles=use_online_tiles,
                overlay_info=overlay_info,
                sampler=sampler,
            )
            folium.Marker(
                location=[clat, clon],
                icon=folium.Icon(color="red", icon="map-pin", prefix="fa"),
                tooltip=f"Parcel ({clat:.5f}, {clon:.5f})",
            ).add_to(m)
            out = st_folium(m, width=None, height=340, key="fp_map")
            if out and out.get("last_clicked"):
                new_c = [float(out["last_clicked"]["lat"]), float(out["last_clicked"]["lng"])]
                if new_c != st.session_state["fp_custom_coords"]:
                    st.session_state["fp_custom_coords"] = new_c
                    st.rerun()

        with right:
            c_lat, c_lon = st.columns(2)
            lat_in = c_lat.number_input("Latitude", value=float(st.session_state["fp_custom_coords"][0]), format="%.5f")
            lon_in = c_lon.number_input("Longitude", value=float(st.session_state["fp_custom_coords"][1]), format="%.5f")
            area_m2 = st.number_input("Parcel Area (m²)", min_value=50.0, max_value=200000.0, value=500.0, step=25.0)
            imar_in = st.selectbox("Zoning (imar_durumu)", du.IMAR_OPTIONS, index=0)
            tapu_in = st.selectbox("Title Deed (tapu_durumu)", du.TAPU_OPTIONS, index=0)
            c_em, c_gab = st.columns(2)
            emsal_in = c_em.text_input("FAR / Emsal (kaks_emsal)", value="0.45")
            gabari_in = c_gab.text_input("Gabari (m)", value="Belirtilmemiş")
            asking_total_tl = st.number_input("Asking Price (Total TL)", min_value=50_000.0, max_value=500_000_000.0, value=5_000_000.0, step=100_000.0)
            asking_unit_tl = asking_total_tl / max(area_m2, 1.0)

        raster_vals, x_utm, y_utm, in_area = sampler.sample_point_latlon(lat_in, lon_in)
        if not in_area:
            st.warning("Entered coordinates fall outside the valid Yalova 30 m land raster. Please pick a land location inside Yalova.")
            return

        parcel_params = {
            "area_m2": area_m2,
            "imar_durumu": imar_in,
            "tapu_durumu": tapu_in,
            "kaks_emsal": emsal_in,
            "gabari": gabari_in,
        }
        X_row = du.build_feature_row(lat_in, lon_in, raster_vals, parcel_params, meta, x=x_utm, y=y_utm)
        parcel_summary = {
            "listing_id": "CUSTOM",
            "latitude": lat_in,
            "longitude": lon_in,
            "ilce": "Custom",
            "imar_durumu": imar_in,
            "tapu_durumu": tapu_in,
            "kaks_emsal": emsal_in,
            "gabari": gabari_in,
            "area_m2": area_m2,
        }

    # Prediction & Fair-Price Calculation
    pred_arr, _ = du.predict_tl_m2(X_row, pipe, meta)
    pred_unit_tl = float(pred_arr[0])
    pred_total_tl = pred_unit_tl * area_m2
    diff_pct = ((asking_unit_tl - pred_unit_tl) / max(pred_unit_tl, 1.0)) * 100.0
    fp_class = du.classify_fair_price(diff_pct)

    st.divider()
    st.markdown(f"### Valuation Verdict: {render_fair_price_badge(fp_class)}", unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Asking Price", f"{asking_unit_tl:,.0f} TL/m²", f"Total: {asking_total_tl:,.0f} TL")
    k2.metric("Predicted Fair Price", f"{pred_unit_tl:,.0f} TL/m²", f"Total: {pred_total_tl:,.0f} TL")
    k3.metric("Difference (Diff %)", f"{diff_pct:+.1f}%", delta_color="inverse")
    k4.metric("Fair Band (±15%)", f"{pred_unit_tl*0.85:,.0f} – {pred_unit_tl*1.15:,.0f} TL/m²")

    # Top 3 SHAP Drivers
    st.subheader("🔍 Top 3 SHAP Valuation Drivers")
    drivers, method = du.get_top_shap_drivers(X_row, pipe, top_k=3)
    st.caption(f"Explainability engine: `{method}` (local impact in log-price space converted to approximate % effect)")

    if drivers:
        dc = st.columns(len(drivers))
        for idx, d in enumerate(drivers):
            sign = "+" if d["shap_log"] >= 0 else ""
            dc[idx].metric(
                label=f"#{idx+1} {d['feature']}",
                value=f"{sign}{d['pct_impact']:.1f}%",
                delta=d["direction"],
                delta_color="normal" if d["shap_log"] >= 0 else "inverse",
            )

        fig, ax = plt.subplots(figsize=(7.5, 2.5))
        labels = [d["feature"] for d in reversed(drivers)]
        vals = [d["pct_impact"] for d in reversed(drivers)]
        colors = ["#16a34a" if v >= 0 else "#dc2626" for v in vals]
        ax.barh(labels, vals, color=colors, height=0.55)
        ax.axvline(0, color="#334155", linewidth=1.0)
        ax.set_xlabel("Approximate Impact on Predicted Price (%)")
        ax.set_title("Top 3 Local SHAP Drivers")
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=False)
        plt.close(fig)
    else:
        st.info("SHAP explanation unavailable for this model configuration.")

    # Export Fair-Price Report
    report_df = pd.DataFrame(
        [
            {
                **parcel_summary,
                "asking_total_tl": round(asking_total_tl, 0),
                "asking_tl_m2": round(asking_unit_tl, 2),
                "pred_tl_m2": round(pred_unit_tl, 2),
                "pred_total_tl": round(pred_total_tl, 0),
                "diff_pct": round(diff_pct, 2),
                "fair_price_class": fp_class,
                "top1_driver": drivers[0]["feature"] if len(drivers) > 0 else "",
                "top2_driver": drivers[1]["feature"] if len(drivers) > 1 else "",
                "top3_driver": drivers[2]["feature"] if len(drivers) > 2 else "",
            }
        ]
    )
    render_download_buttons(report_df, prefix="yalova_fair_price_check", label_suffix="(Report)")


# ============================================================
# Page 3: Search & Filter
# ============================================================
def page_search_filter(sampler: du.RasterSampler, use_online_tiles: bool) -> None:
    st.title("🔎 Search, Filter & Best-Value Ranking")
    st.caption(
        "Filter anonymized Yalova land listings (L001–L303) by budget, parcel area, zoning, and Fair-Price class. "
        "Results are ranked by lowest Diff % (best predicted value first)."
    )

    df = get_active_enriched_listings()

    min_budget = float(df["price_tl"].min())
    max_budget = float(df["price_tl"].max())
    min_area = float(df["area_m2"].min())
    max_area = float(df["area_m2"].max())
    imar_all = sorted(df["imar_durumu"].dropna().unique().tolist())
    fp_all = ["Underpriced (< -15%)", "Fair (-15% to +15%)", "Overpriced (> +15%)"]
    ilce_all = sorted(df["ilce"].dropna().unique().tolist())

    f1, f2 = st.columns(2)
    budget_range = f1.slider(
        "Total Budget (TL)",
        min_value=0.0,
        max_value=max_budget,
        value=(min_budget, max_budget),
        step=250_000.0,
        format="%.0f",
    )
    area_range = f2.slider(
        "Parcel Area (m²)",
        min_value=0.0,
        max_value=max_area,
        value=(min_area, max_area),
        step=50.0,
        format="%.0f",
    )

    f3, f4, f5 = st.columns(3)
    sel_imar = f3.multiselect("Zoning (imar_durumu)", imar_all, default=imar_all)
    sel_fp = f4.multiselect("Fair-Price Class", fp_all, default=fp_all)
    sel_ilce = f5.multiselect("District (ilce)", ilce_all, default=ilce_all)

    filtered = df[
        df["price_tl"].between(budget_range[0], budget_range[1])
        & df["area_m2"].between(area_range[0], area_range[1])
        & df["imar_durumu"].isin(sel_imar)
        & df["fair_price_class"].isin(sel_fp)
        & df["ilce"].isin(sel_ilce)
    ].sort_values("diff_pct", ascending=True).reset_index(drop=True)

    # Summary KPIs
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Matching Parcels", f"{len(filtered)} / {len(df)}")
    s2.metric("Underpriced (< -15%)", int((filtered["fair_price_class"] == "Underpriced (< -15%)").sum()))
    s3.metric("Median Asking", f"{filtered['unit_tl_m2'].median():,.0f} TL/m²" if len(filtered) else "—")
    s4.metric("Best Value (Lowest Diff %)", f"{filtered['diff_pct'].min():+.1f}%" if len(filtered) else "—")

    if filtered.empty:
        st.warning("No anonymized listings match the selected filters. Try widening the budget or area range.")
        return

    # Map of filtered parcels
    overlay_info = get_cached_overlay("price_index") if not use_online_tiles else None
    center = (float(filtered["latitude"].mean()), float(filtered["longitude"].mean()))
    m = create_base_map(
        center=center,
        zoom=11,
        use_online_tiles=use_online_tiles,
        overlay_info=overlay_info,
        overlay_opacity=0.45,
        sampler=sampler,
    )
    add_listing_markers(m, filtered)
    st_folium(m, width=None, height=420, key="search_filter_map")

    # Best-Value Ranking Table (strictly anonymized columns)
    display_cols = [
        "listing_id",
        "ilce",
        "imar_durumu",
        "tapu_durumu",
        "area_m2",
        "price_tl",
        "unit_tl_m2",
        "pred_tl_m2",
        "diff_pct",
        "fair_price_class",
        "kaks_emsal",
        "latitude",
        "longitude",
    ]
    display_cols = [c for c in display_cols if c in filtered.columns]
    st.subheader("🏆 Best-Value Ranking (Sorted by Lowest Diff %)")
    st.dataframe(filtered[display_cols], use_container_width=True, hide_index=True, height=340)

    render_download_buttons(filtered[display_cols], prefix="yalova_filtered_listings", label_suffix="(Filtered)")


# ============================================================
# Page 4: What-If Scenario Simulator
# ============================================================
def page_what_if_simulator(sampler: du.RasterSampler, use_online_tiles: bool) -> None:
    st.title("🧪 What-If Scenario Simulator (Offline Spatial Policy Analysis)")
    st.caption(
        "Simulate zoning/FAR (kaks_emsal) adjustments and/or place a hypothetical public transport station or park "
        "on the map. Euclidean distances are recomputed offline: New Dist = min(Old Dist, Dist to New Facility)."
    )

    listings_df = get_active_enriched_listings()
    pipe = st.session_state["active_pipe"]
    meta = st.session_state["active_metadata"]

    options = [
        f"{r['listing_id']} — {r.get('ilce', '')} | {r.get('imar_durumu', '')} | {r['area_m2']:,.0f} m² | Emsal: {r.get('kaks_emsal', 'N/A')}"
        for _, r in listings_df.iterrows()
    ]
    sel_idx = st.selectbox("1. Select Base Parcel (Anonymized Listing)", range(len(options)), format_func=lambda i: options[i])
    rec = listings_df.iloc[sel_idx]
    base_lat = float(rec["latitude"])
    base_lon = float(rec["longitude"])

    base_rasters, x_utm, y_utm, in_area = sampler.sample_point_latlon(base_lat, base_lon)
    # Fallback to listing's stored raster values if listing sits near raster edge
    for k in du.FEATURE_RASTER_FILES:
        if not np.isfinite(base_rasters.get(k, np.nan)) and k in rec and pd.notna(rec[k]):
            base_rasters[k] = float(rec[k])

    base_params = {
        "area_m2": float(rec["area_m2"]),
        "imar_durumu": str(rec.get("imar_durumu", "Konut")),
        "tapu_durumu": str(rec.get("tapu_durumu", "Müstakil Tapulu")),
        "kaks_emsal": rec.get("kaks_emsal", "Belirtilmemiş"),
        "gabari": rec.get("gabari", "Belirtilmemiş"),
    }

    st.subheader("2. Configure Hypothetical Changes")
    c1, c2, c3 = st.columns(3)
    curr_emsal_num = du.parse_building_param(base_params["kaks_emsal"], max_reasonable=10.0)
    default_slider = float(curr_emsal_num) if np.isfinite(curr_emsal_num) else 0.45
    change_emsal = c1.checkbox("Modify FAR / Emsal (kaks_emsal)", value=True)
    new_emsal = c1.slider("Target kaks_emsal", 0.10, 3.00, min(3.00, max(0.10, default_slider + 0.30)), 0.05) if change_emsal else None

    curr_imar_idx = du.IMAR_OPTIONS.index(base_params["imar_durumu"]) if base_params["imar_durumu"] in du.IMAR_OPTIONS else 0
    new_imar = c2.selectbox("Target Zoning (imar_durumu)", du.IMAR_OPTIONS, index=curr_imar_idx)

    click_target = c3.radio(
        "Map Click Places:",
        ["🚌 New Public Transport Station", "🌳 New Park"],
        index=0,
    )
    if c3.button("🧹 Clear Placed Facilities", use_container_width=True):
        st.session_state["whatif_transport"] = None
        st.session_state["whatif_park"] = None
        st.rerun()

    # Interactive map to place hypothetical facility
    overlay_info = get_cached_overlay("price_index") if not use_online_tiles else None
    m = create_base_map(
        center=(base_lat, base_lon),
        zoom=13,
        use_online_tiles=use_online_tiles,
        overlay_info=overlay_info,
        overlay_opacity=0.40,
        sampler=sampler,
    )
    folium.Marker(
        location=[base_lat, base_lon],
        icon=folium.Icon(color="blue", icon="home", prefix="fa"),
        tooltip=f"Base Parcel: {rec['listing_id']}",
    ).add_to(m)

    if st.session_state["whatif_transport"] is not None:
        tlat, tlon = st.session_state["whatif_transport"]
        folium.Marker(
            location=[tlat, tlon],
            icon=folium.Icon(color="purple", icon="bus", prefix="fa"),
            tooltip="Hypothetical Public Transport Station",
        ).add_to(m)
        folium.PolyLine(
            locations=[[base_lat, base_lon], [tlat, tlon]],
            color="#7c3aed",
            weight=2.5,
            dash_array="6,6",
            tooltip="Distance to hypothetical transport station",
        ).add_to(m)

    if st.session_state["whatif_park"] is not None:
        plat, plon = st.session_state["whatif_park"]
        folium.Marker(
            location=[plat, plon],
            icon=folium.Icon(color="green", icon="tree", prefix="fa"),
            tooltip="Hypothetical Park",
        ).add_to(m)
        folium.PolyLine(
            locations=[[base_lat, base_lon], [plat, plon]],
            color="#16a34a",
            weight=2.5,
            dash_array="6,6",
            tooltip="Distance to hypothetical park",
        ).add_to(m)

    map_col, res_col = st.columns([1.45, 1.0])
    with map_col:
        st.caption("Click anywhere on the map to place the selected hypothetical infrastructure facility:")
        map_out = st_folium(m, width=None, height=440, key="whatif_map")
        if map_out and map_out.get("last_clicked"):
            pt = (float(map_out["last_clicked"]["lat"]), float(map_out["last_clicked"]["lng"]))
            if "Transport" in click_target and st.session_state["whatif_transport"] != pt:
                st.session_state["whatif_transport"] = pt
                st.rerun()
            elif "Park" in click_target and st.session_state["whatif_park"] != pt:
                st.session_state["whatif_park"] = pt
                st.rerun()

    # Run What-If Simulation
    sim = du.run_what_if_scenario(
        base_lat=base_lat,
        base_lon=base_lon,
        base_rasters=base_rasters,
        base_params=base_params,
        pipe=pipe,
        metadata=meta,
        new_kaks_emsal=new_emsal,
        new_imar_durumu=new_imar,
        new_transport_latlon=st.session_state["whatif_transport"],
        new_park_latlon=st.session_state["whatif_park"],
    )

    with res_col:
        st.subheader("📊 Before vs After Impact")
        r1, r2 = st.columns(2)
        r1.metric("Before (Baseline)", f"{sim['pred_before_tl_m2']:,.0f} TL/m²", f"Total: {sim['total_before_tl']:,.0f} TL")
        r2.metric(
            "After (Scenario)",
            f"{sim['pred_after_tl_m2']:,.0f} TL/m²",
            f"{sim['delta_tl_m2']:+,.0f} TL/m² ({sim['pct_change']:+.2f}%)",
        )

        st.metric("Total Parcel Value Change", f"{sim['delta_total_tl']:+,.0f} TL")

        if sim["changes"]:
            st.markdown("**Active Scenario Changes:**")
            for ch in sim["changes"]:
                st.write(f"• {ch}")
        else:
            st.info("Adjust FAR/Emsal, Zoning, or click the map to place a new transport station or park.")

        fig, ax = plt.subplots(figsize=(5.2, 2.7))
        bars = ax.bar(
            ["Before", "After"],
            [sim["pred_before_tl_m2"], sim["pred_after_tl_m2"]],
            color=["#64748b", "#16a34a" if sim["delta_tl_m2"] >= 0 else "#dc2626"],
            width=0.45,
        )
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h * 1.015, f"{h:,.0f}", ha="center", va="bottom", fontweight="bold", fontsize=9)
        ax.set_ylabel("Predicted Unit Price (TL/m²)")
        ax.set_title(f"Scenario Delta: {sim['pct_change']:+.2f}%")
        ax.set_ylim(0, max(sim["pred_before_tl_m2"], sim["pred_after_tl_m2"]) * 1.18 + 100)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        scenario_df = pd.DataFrame(
            [
                {
                    "listing_id": rec["listing_id"],
                    "latitude": base_lat,
                    "longitude": base_lon,
                    "area_m2": base_params["area_m2"],
                    "before_imar": base_params["imar_durumu"],
                    "after_imar": new_imar,
                    "before_emsal": base_params["kaks_emsal"],
                    "after_emsal": new_emsal if new_emsal is not None else base_params["kaks_emsal"],
                    "pred_before_tl_m2": sim["pred_before_tl_m2"],
                    "pred_after_tl_m2": sim["pred_after_tl_m2"],
                    "delta_tl_m2": sim["delta_tl_m2"],
                    "pct_change": sim["pct_change"],
                    "delta_total_tl": sim["delta_total_tl"],
                    "changes_summary": "; ".join(sim["changes"]),
                }
            ]
        )
        render_download_buttons(scenario_df, prefix="yalova_whatif_scenario", label_suffix="(Scenario)")


# ============================================================
# Page 5: Land Price Index Map
# ============================================================
def page_price_index_map(sampler: du.RasterSampler, use_online_tiles: bool) -> None:
    st.title("🔥 Land Price Index & Predicted Price Surface (30 m)")
    st.caption(
        "Lightweight downsampled & WGS84-reprojected overlays of the Phase 5 30 m GeoTIFFs "
        "(yalova_price_index_30m.tif and yalova_predicted_price_30m.tif)."
    )

    layer_choices = [
        "Relative Land Price Index (Median = 100)",
        "Predicted Land Price (TL/m²)",
    ]
    if st.session_state.get("session_overlay") is not None:
        layer_choices.append("Session Retrained Price Index Preview")

    c1, c2, c3 = st.columns([1.8, 1.0, 1.0])
    chosen = c1.selectbox("Raster Layer", layer_choices, index=0)
    opacity = c2.slider("Layer Opacity", 0.10, 1.00, 0.72, 0.05)
    show_pts = c3.checkbox("Overlay anonymized listings", value=False)

    if chosen.startswith("Relative"):
        overlay_info = get_cached_overlay("price_index")
    elif chosen.startswith("Predicted"):
        overlay_info = get_cached_overlay("predicted_price")
    else:
        overlay_info = st.session_state["session_overlay"]

    # Legend bar
    if overlay_info.get("vcenter") == 100.0:
        st.markdown(
            f"""
            <div style="background:#ffffff;border:1px solid #cbd5e1;border-radius:6px;padding:10px 14px;margin-bottom:10px;">
                <strong>{overlay_info['label']}</strong><br>
                <div style="height:14px;width:100%;border-radius:4px;margin:6px 0;
                     background:linear-gradient(90deg, #313695 0%, #74add1 25%, #ffffbf 50%, #f46d43 75%, #a50026 100%);"></div>
                <div style="display:flex;justify-content:space-between;font-size:0.82rem;color:#334155;">
                    <span>Low ({overlay_info['vmin']})</span>
                    <span><strong>Study-Area Median = 100</strong></span>
                    <span>High ({overlay_info['vmax']})</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div style="background:#ffffff;border:1px solid #cbd5e1;border-radius:6px;padding:10px 14px;margin-bottom:10px;">
                <strong>{overlay_info['label']}</strong><br>
                <div style="height:14px;width:100%;border-radius:4px;margin:6px 0;
                     background:linear-gradient(90deg, #ffffcc 0%, #fed976 25%, #fd8d3c 50%, #e31a1c 75%, #800026 100%);"></div>
                <div style="display:flex;justify-content:space-between;font-size:0.82rem;color:#334155;">
                    <span>P2: {overlay_info['vmin']:,.0f} TL/m²</span>
                    <span><strong>Median: {overlay_info['median']:,.0f} TL/m²</strong></span>
                    <span>P98: {overlay_info['vmax']:,.0f} TL/m²</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    m = create_base_map(
        center=du.YALOVA_CENTER,
        zoom=11,
        use_online_tiles=use_online_tiles,
        overlay_info=overlay_info,
        overlay_opacity=opacity,
        sampler=sampler,
    )
    if show_pts:
        add_listing_markers(m, get_active_enriched_listings())
    if use_online_tiles:
        folium.LayerControl(collapsed=True).add_to(m)

    st_folium(m, width=None, height=540, key="price_index_map")


# ============================================================
# Page 6: Upload & Retrain (Offline Spatial Block CV)
# ============================================================
def page_upload_retrain(sampler: du.RasterSampler) -> None:
    st.title("📤 Upload New Parcels & Retrain Offline (Spatial Block CV)")
    st.caption(
        "Upload a CSV or GeoJSON matching the template. Missing 30 m GIS/RS features are extracted locally "
        "from data/rasters/ and LightGBM is retrained via 5-fold Spatial Block CV (KMeans=5, GroupKFold)."
    )

    # Downloadable template
    if os.path.exists(du.TEMPLATE_PATH):
        with open(du.TEMPLATE_PATH, "rb") as f:
            tpl_bytes = f.read()
        st.download_button(
            label="📄 Download template_upload.csv",
            data=tpl_bytes,
            file_name="template_upload.csv",
            mime="text/csv",
        )

    uploaded = st.file_uploader(
        "Upload parcel dataset (.csv or .geojson)",
        type=["csv", "geojson", "json"],
    )

    merge_baseline = st.checkbox(
        "Merge uploaded parcels with the 303 baseline anonymized listings (recommended)",
        value=True,
    )

    if uploaded is not None:
        parsed_df, errors, warnings_list = du.parse_uploaded_file(uploaded.getvalue(), uploaded.name)
        for w in warnings_list:
            st.warning(w)
        if errors:
            for e in errors:
                st.error(e)
            return

        st.success(f"Validated **{len(parsed_df)}** parcel row(s) from `{uploaded.name}`.")
        st.dataframe(parsed_df.head(15), use_container_width=True, hide_index=True)

        if st.button("🚀 Extract Local Rasters & Retrain Model (Session)", type="primary"):
            with st.spinner("Sampling 18 local GeoTIFFs and running 5-fold Spatial Block CV..."):
                try:
                    _, baseline_meta = get_baseline_artifacts()
                    base_df = get_base_listings()
                    res = du.retrain_offline_spatial_cv(
                        uploaded_df=parsed_df,
                        base_listings_df=base_df,
                        sampler=sampler,
                        baseline_metadata=baseline_meta,
                        merge_with_baseline=merge_baseline,
                    )
                    st.session_state["active_pipe"] = res["pipeline"]
                    st.session_state["active_metadata"] = res["metadata"]
                    st.session_state["active_listings_raw"] = res["combined_df"]
                    st.session_state["is_retrained_session"] = True
                    st.session_state["retrain_comparison"] = res["comparison_df"]
                    st.session_state["_enriched_key"] = None
                    st.session_state["session_overlay"] = du.build_session_model_overlay(
                        res["pipeline"], res["metadata"], stride=6
                    )
                    st.success(
                        f"Retrained session model (`{res['metadata']['model_version']}`) is now active across all pages! "
                        "The v1.0.0 baseline on disk remains untouched."
                    )
                except Exception as exc:
                    st.error(f"Retraining failed: {exc}")

    if st.session_state.get("retrain_comparison") is not None:
        st.subheader("📈 Before vs After Validation Comparison (Spatial Block CV)")
        st.dataframe(st.session_state["retrain_comparison"], use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("💾 Optional: Persist Retrained Model to Disk")
        st.info(
            "By default, retraining only updates the current session and does NOT overwrite `models/best_model.joblib` (`v1.0.0`)."
        )
        confirm = st.checkbox("I confirm I want to overwrite the v1.0.0 baseline model files on disk.")
        if confirm and st.button("Save Session Model as New Baseline"):
            du.save_model_as_baseline(
                st.session_state["active_pipe"], st.session_state["active_metadata"]
            )
            st.success("Saved new model to `models/best_model.joblib` and `models/model_metadata.json`.")


# ============================================================
# Main App Entrypoint
# ============================================================
def main() -> None:
    init_session_state()
    sampler = get_sampler()
    page, use_online_tiles = render_sidebar()

    if page.startswith("1."):
        page_interactive_map(sampler, use_online_tiles)
    elif page.startswith("2."):
        page_fair_price_check(sampler, use_online_tiles)
    elif page.startswith("3."):
        page_search_filter(sampler, use_online_tiles)
    elif page.startswith("4."):
        page_what_if_simulator(sampler, use_online_tiles)
    elif page.startswith("5."):
        page_price_index_map(sampler, use_online_tiles)
    elif page.startswith("6."):
        page_upload_retrain(sampler)

    render_footer()


if __name__ == "__main__":
    main()
