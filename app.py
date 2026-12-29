"""
RexGeo — Yalova Land Parcel Valuation Decision Support System (v2.0.0)
Course: CME434 — Geographic Information Systems, Department of Computer Engineering, Karabük University
Group: rex | Students: Eslam Magdi Radi Galal (2210213613), Fathi Abdelrahman Abdelrahman Ahmed (2210213551)
Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab

100% standalone offline ML & GIS backend using:
  - models/v2/best_model_v2.joblib (CatBoost Native_CTR1, Spatial R²_log = 0.774)
  - models/v2/cqr_uncertainty_v2.joblib (Conformalized Quantile Regression 80% + 5-NN OOD)
  - data/rasters_v2/ (17 aligned 30 m GeoTIFFs, EPSG:32635)
  - outputs/v2/rasters/ (7 precomputed 30 m surfaces)
  - data/processed/public_listings_v2.csv + regression_dataset_v2.csv (L001–L302)
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src import dss_engine_v2 as eng

# =============================================================================
# Constants & Navigation Registry
# =============================================================================
NAV_PAGES: List[str] = [
    "Overview",
    "Interactive Map",
    "Fair-Price Check",
    "Search & Filter",
    "What-If Simulator",
    "30 m Spatial Maps",
    "Diagnostics",
    "Upload & Retrain",
]

SIDEBAR_IMAR_OPTIONS: List[str] = [
    "Konut",
    "Tarla",
    "Villa",
    "Ticari",
    "Zeytinlik",
    "Diğer",
]

SIDEBAR_TAPU_OPTIONS: List[str] = [
    "Müstakil Tapulu",
    "Hisseli Tapu",
    "Diğer",
]

DISCLAIMER_SHORT = (
    "Guidance only — valuations reflect asking-price patterns and do not constitute "
    "an official appraisal by a licensed valuation expert."
)

SHAP_NON_CAUSAL_NOTE = "Feature attribution to model prediction — non-causal."
WHATIF_NON_CAUSAL_NOTE = (
    "Counterfactual model sensitivity — non-causal; verify municipal zoning rules."
)

DEFAULT_POINT: Tuple[float, float] = (40.64934, 29.26020)

# =============================================================================
# Page Config & "Marmara Navy & Copper" Executive SaaS Theme CSS
# =============================================================================
st.set_page_config(
    page_title="RexGeo · Yalova Land Valuation DSS (v2.0.0)",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="expanded",
)

REXGEO_CSS = """
<style>
:root {
  --rex-navy-deep: #0B192C;
  --rex-navy-mid: #132A46;
  --rex-canvas: #F4F6F9;
  --rex-card: #FFFFFF;
  --rex-border: #E2E8F0;
  --rex-text: #0F172A;
  --rex-muted: #64748B;
  --rex-teal: #0D9488;
  --rex-teal-hover: #0F766E;
  --rex-teal-soft: #F0FDFA;
  --rex-copper: #F59E0B;
  --rex-emerald: #10B981;
  --rex-emerald-soft: #ECFDF5;
  --rex-amber: #F59E0B;
  --rex-amber-soft: #FFFBEB;
  --rex-coral: #EF4444;
  --rex-coral-soft: #FEF2F2;
  --rex-font: 'Plus Jakarta Sans', 'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
}

html, body, [class*="css"], .stApp {
  font-family: var(--rex-font) !important;
  color: var(--rex-text);
  background-color: var(--rex-canvas);
}

[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
  background-color: var(--rex-canvas) !important;
}

header[data-testid="stHeader"] {
  background: rgba(244, 246, 249, 0.85) !important;
  backdrop-filter: blur(6px);
  height: 3.1rem !important;
  min-height: 3.1rem !important;
}

.stMainBlockContainer,
section.main > div.block-container,
.block-container {
  max-width: 1380px !important;
  padding-top: 3.85rem !important;
  padding-bottom: 2.5rem !important;
  padding-left: 1.5rem !important;
  padding-right: 1.5rem !important;
}

/* =========================================================================
   Dark Marmara Navy Sidebar — "Reference Parcel" Control Studio
   ========================================================================= */
section[data-testid="stSidebar"] {
  background: linear-gradient(155deg, #0B192C 0%, #132A46 100%) !important;
  border-right: 1px solid rgba(148, 163, 184, 0.16) !important;
}

section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  padding-top: 1.15rem !important;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h4 {
  color: #F8FAFC !important;
}

section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] label p,
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
  color: #E2E8F0 !important;
  font-weight: 500 !important;
  font-size: 0.83rem !important;
}

section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] .stCaption p,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
  color: #94A3B8 !important;
}

section[data-testid="stSidebar"] hr {
  border-color: rgba(148, 163, 184, 0.20) !important;
  margin: 0.85rem 0 !important;
}

/* Crisp White Inputs Inside Dark Sidebar */
section[data-testid="stSidebar"] [data-baseweb="input"],
section[data-testid="stSidebar"] [data-baseweb="base-input"],
section[data-testid="stSidebar"] [data-baseweb="select"] > div {
  background-color: #FFFFFF !important;
  color: #0F172A !important;
  border: 1px solid #CBD5E1 !important;
  border-radius: 9px !important;
}

section[data-testid="stSidebar"] [data-baseweb="input"]:focus-within,
section[data-testid="stSidebar"] [data-baseweb="select"] > div:focus-within {
  border-color: #14B8A6 !important;
  box-shadow: 0 0 0 2px rgba(20, 184, 166, 0.28) !important;
}

section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] [data-baseweb="select"] span,
section[data-testid="stSidebar"] [data-baseweb="select"] div {
  color: #0F172A !important;
}

section[data-testid="stSidebar"] [data-testid="stNumberInputStepDown"],
section[data-testid="stSidebar"] [data-testid="stNumberInputStepUp"] {
  background-color: #F1F5F9 !important;
  color: #0F172A !important;
  border-color: #CBD5E1 !important;
}

section[data-testid="stSidebar"] [data-testid="stNumberInputStepDown"] svg,
section[data-testid="stSidebar"] [data-testid="stNumberInputStepUp"] svg,
section[data-testid="stSidebar"] [data-baseweb="select"] svg {
  fill: #0F172A !important;
  color: #0F172A !important;
}

/* Sidebar Disabled Inputs */
section[data-testid="stSidebar"] input:disabled {
  color: #64748B !important;
  -webkit-text-fill-color: #64748B !important;
}

/* Sidebar Expander */
section[data-testid="stSidebar"] [data-testid="stExpander"] {
  background: rgba(255, 255, 255, 0.06) !important;
  border: 1px solid rgba(255, 255, 255, 0.14) !important;
  border-radius: 10px !important;
}

section[data-testid="stSidebar"] [data-testid="stExpander"] summary,
section[data-testid="stSidebar"] [data-testid="stExpander"] summary p {
  color: #F8FAFC !important;
  font-weight: 600 !important;
  font-size: 0.82rem !important;
}

section[data-testid="stSidebar"] [data-testid="stExpander"] summary svg {
  fill: #CBD5E1 !important;
  color: #CBD5E1 !important;
}

/* Sidebar Checkbox */
section[data-testid="stSidebar"] [data-testid="stCheckbox"] label span,
section[data-testid="stSidebar"] [data-testid="stCheckbox"] label p {
  color: #E2E8F0 !important;
}

/* Sidebar Brand & Status Card */
.rex-sb-brand {
  display: flex;
  align-items: center;
  gap: 11px;
  padding: 0.15rem 0.1rem 0.75rem 0.1rem;
  border-bottom: 1px solid rgba(148, 163, 184, 0.18);
  margin-bottom: 0.90rem;
}
.rex-sb-title {
  color: #F8FAFC;
  font-size: 1.16rem;
  font-weight: 800;
  letter-spacing: -0.02em;
  line-height: 1.15;
}
.rex-sb-sub {
  color: #94A3B8;
  font-size: 0.74rem;
  font-weight: 500;
  margin-top: 2px;
}
.rex-sb-section {
  color: #2DD4BF;
  font-size: 0.70rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  margin-bottom: 0.35rem;
}
.rex-sidebar-status {
  background: rgba(255, 255, 255, 0.06);
  border: 1px solid rgba(255, 255, 255, 0.12);
  border-radius: 12px;
  padding: 0.82rem 0.92rem;
  margin-top: 0.85rem;
  color: #E2E8F0;
  font-size: 0.78rem;
  line-height: 1.52;
}
.rex-sidebar-status-dot {
  display: inline-block;
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #10B981;
  box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.22);
  margin-right: 6px;
}
.rex-sidebar-status-dot-amber {
  background: #F59E0B;
  box-shadow: 0 0 0 3px rgba(245, 158, 11, 0.22);
}

/* =========================================================================
   Persistent Top Header Card & Disclaimer Strip
   ========================================================================= */
.rex-topbar {
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-radius: 14px;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
  padding: 18px 24px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 18px;
  flex-wrap: wrap;
  overflow: visible;
  margin-bottom: 0.65rem;
}
.rex-topbar-left {
  display: flex;
  align-items: center;
  gap: 14px;
  overflow: visible;
  flex: 1 1 380px;
  min-width: 0;
}
.rex-brand-row {
  display: flex;
  align-items: center;
  gap: 9px;
  flex-wrap: wrap;
}
.rex-brand-name {
  font-size: 24px;
  font-weight: 800;
  letter-spacing: -0.025em;
  color: #0B192C;
  line-height: 1.15;
}
.rex-ver-pill {
  background: #F0FDFA;
  color: #0D9488;
  border: 1px solid #99F6E4;
  font-size: 12px;
  font-weight: 700;
  padding: 2px 9px;
  border-radius: 999px;
  letter-spacing: 0.02em;
  white-space: nowrap;
}
.rex-ver-pill-retrained {
  background: #FFFBEB;
  color: #92400E;
  border: 1px solid #FDE68A;
}
.rex-brand-tagline {
  font-size: 13.5px;
  color: #475569;
  font-weight: 500;
  margin-top: 3px;
  line-height: 1.35;
}
.rex-topbar-right {
  text-align: right;
  font-size: 12.5px;
  line-height: 1.45;
  color: #334155;
  flex: 0 1 auto;
  overflow: visible;
}
.rex-topbar-right strong {
  color: #0B192C;
}
.rex-student-chip {
  white-space: nowrap;
}
@media (max-width: 1120px) {
  .rex-topbar-right {
    text-align: left;
  }
}
.rex-disclaimer-strip {
  background: #FFFBEB;
  border: 1px solid #FDE68A;
  border-left: 3.5px solid #F59E0B;
  color: #92400E;
  border-radius: 10px;
  padding: 0.44rem 0.90rem;
  font-size: 0.76rem;
  font-weight: 500;
  line-height: 1.38;
  margin-bottom: 0.68rem;
}

/* =========================================================================
   Scoped White Rounded Card Pill Navbar (.st-key-rexgeo_nav_bar)
   ========================================================================= */
div.st-key-rexgeo_nav_bar:not(:has(.st-key-rexgeo_nav_bar)) {
  background: #FFFFFF !important;
  border: 1px solid #E2E8F0 !important;
  border-radius: 14px !important;
  padding: 10px 14px !important;
  margin: 10px 0 18px 0 !important;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04) !important;
}
.st-key-rexgeo_nav_bar [data-testid="stElementContainer"],
.st-key-rexgeo_nav_bar [data-testid="stRadio"] {
  margin: 0 !important;
  padding: 0 !important;
}
.st-key-rexgeo_nav_bar [data-testid="stRadio"] > label[data-testid="stWidgetLabel"] {
  display: none !important;
}
.st-key-rexgeo_nav_bar div[role="radiogroup"] {
  display: flex !important;
  flex-wrap: wrap !important;
  gap: 8px !important;
  align-items: center !important;
  min-height: 0 !important;
}
/* Hide radio circles completely (Streamlit 1.68 react-aria + safe fallback) */
.st-key-rexgeo_nav_bar label[data-testid="stRadioOption"] > div {
  gap: 0 !important;
  align-items: center !important;
}
.st-key-rexgeo_nav_bar label[data-testid="stRadioOption"] > div > div:first-child {
  display: none !important;
}
.st-key-rexgeo_nav_bar div[role="radiogroup"] label > div:first-child:not(:has([data-testid="stMarkdownContainer"])) {
  display: none !important;
}
/* Inactive, hover & active pill styling */
.st-key-rexgeo_nav_bar div[role="radiogroup"] label {
  background: transparent !important;
  color: #334155 !important;
  font-weight: 500 !important;
  font-size: 13.5px !important;
  padding: 7px 14px !important;
  border-radius: 999px !important;
  border: 1px solid transparent !important;
  transition: all 150ms ease !important;
  cursor: pointer !important;
  margin: 0 !important;
  display: inline-flex !important;
  align-items: center !important;
}
.st-key-rexgeo_nav_bar div[role="radiogroup"] label p,
.st-key-rexgeo_nav_bar div[role="radiogroup"] label span {
  color: #334155 !important;
  font-weight: 500 !important;
  font-size: 13.5px !important;
  margin: 0 !important;
  line-height: 1.25 !important;
}
.st-key-rexgeo_nav_bar div[role="radiogroup"] label:hover {
  background: #F1F5F9 !important;
  color: #0B192C !important;
  border-color: #CBD5E1 !important;
}
.st-key-rexgeo_nav_bar div[role="radiogroup"] label:hover p,
.st-key-rexgeo_nav_bar div[role="radiogroup"] label:hover span {
  color: #0B192C !important;
}
.st-key-rexgeo_nav_bar div[role="radiogroup"] label[data-selected="true"],
.st-key-rexgeo_nav_bar div[role="radiogroup"] label:has(input:checked),
.st-key-rexgeo_nav_bar div[role="radiogroup"] label[aria-checked="true"],
.st-key-rexgeo_nav_bar div[role="radiogroup"] label[data-selected="true"]:hover,
.st-key-rexgeo_nav_bar div[role="radiogroup"] label:has(input:checked):hover {
  background: #0D9488 !important;
  color: #FFFFFF !important;
  font-weight: 600 !important;
  border-color: #0D9488 !important;
  box-shadow: 0 3px 10px rgba(13, 148, 136, 0.28) !important;
}
.st-key-rexgeo_nav_bar div[role="radiogroup"] label[data-selected="true"] p,
.st-key-rexgeo_nav_bar div[role="radiogroup"] label[data-selected="true"] span,
.st-key-rexgeo_nav_bar div[role="radiogroup"] label:has(input:checked) p,
.st-key-rexgeo_nav_bar div[role="radiogroup"] label:has(input:checked) span,
.st-key-rexgeo_nav_bar div[role="radiogroup"] label[aria-checked="true"] p,
.st-key-rexgeo_nav_bar div[role="radiogroup"] label[aria-checked="true"] span {
  color: #FFFFFF !important;
  font-weight: 600 !important;
}
/* Crisp icons for all 8 pills (preserves clean NAV_PAGES option values for AppTest) */
.st-key-rexgeo_nav_bar [data-testid="stRadioGroup"] > div:nth-child(1) [data-testid="stRadioOption"] p::before { content: "🏠 "; }
.st-key-rexgeo_nav_bar [data-testid="stRadioGroup"] > div:nth-child(2) [data-testid="stRadioOption"] p::before { content: "🗺️ "; }
.st-key-rexgeo_nav_bar [data-testid="stRadioGroup"] > div:nth-child(3) [data-testid="stRadioOption"] p::before { content: "⚖️ "; }
.st-key-rexgeo_nav_bar [data-testid="stRadioGroup"] > div:nth-child(4) [data-testid="stRadioOption"] p::before { content: "🔎 "; }
.st-key-rexgeo_nav_bar [data-testid="stRadioGroup"] > div:nth-child(5) [data-testid="stRadioOption"] p::before { content: "🧪 "; }
.st-key-rexgeo_nav_bar [data-testid="stRadioGroup"] > div:nth-child(6) [data-testid="stRadioOption"] p::before { content: "📊 "; }
.st-key-rexgeo_nav_bar [data-testid="stRadioGroup"] > div:nth-child(7) [data-testid="stRadioOption"] p::before { content: "📈 "; }
.st-key-rexgeo_nav_bar [data-testid="stRadioGroup"] > div:nth-child(8) [data-testid="stRadioOption"] p::before { content: "⬆️ "; }

/* =========================================================================
   Hero Banner (Marmara Navy Gradient + Real Yalova SVG Silhouette)
   ========================================================================= */
.rex-hero {
  background: linear-gradient(155deg, #0B192C 0%, #132A46 100%);
  border: 1px solid rgba(45, 212, 191, 0.16);
  border-radius: 18px;
  padding: 1.65rem 1.85rem 1.45rem 1.85rem;
  box-shadow: 0 12px 30px rgba(11, 25, 44, 0.16);
  margin-top: 0.35rem;
  margin-bottom: 1.25rem;
}
.rex-hero-top {
  display: grid;
  grid-template-columns: minmax(0, 1.22fr) minmax(260px, 1.0fr);
  gap: 24px;
  align-items: center;
}
@media (max-width: 980px) {
  .rex-hero-top {
    grid-template-columns: 1fr;
  }
}
.rex-hero-tag {
  display: inline-block;
  background: rgba(20, 184, 166, 0.14);
  border: 1px solid rgba(45, 212, 191, 0.32);
  color: #5EEAD4;
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.10em;
  text-transform: uppercase;
  padding: 4px 11px;
  border-radius: 999px;
  margin-bottom: 0.85rem;
}
.rex-hero-title {
  color: #FFFFFF;
  font-size: 2.38rem;
  font-weight: 800;
  letter-spacing: -0.03em;
  line-height: 1.12;
  margin: 0 0 0.72rem 0;
}
.rex-hero-accent {
  color: #F59E0B;
}
.rex-hero-desc {
  color: #CBD5E1;
  font-size: 0.93rem;
  line-height: 1.54;
  max-width: 580px;
  margin: 0;
}
.rex-hero-map {
  display: flex;
  align-items: center;
  justify-content: flex-end;
}
.rex-hero-kpis {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
  margin-top: 1.35rem;
}
@media (max-width: 820px) {
  .rex-hero-kpis {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
.rex-hero-kpi {
  background: rgba(255, 255, 255, 0.06);
  border: 1px solid rgba(255, 255, 255, 0.12);
  border-radius: 12px;
  padding: 0.78rem 0.95rem;
  backdrop-filter: blur(8px);
}
.rex-hero-kpi-val {
  color: #FFFFFF;
  font-size: 1.48rem;
  font-weight: 800;
  letter-spacing: -0.02em;
  line-height: 1.15;
}
.rex-hero-kpi-lbl {
  color: #94A3B8;
  font-size: 0.74rem;
  font-weight: 500;
  margin-top: 3px;
}

/* =========================================================================
   Cards, Action Grid, Steps, Value Counters & Semantic Badges
   ========================================================================= */
.rex-card {
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-radius: 14px;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
  padding: 1.05rem 1.2rem;
  margin-bottom: 0.85rem;
}
.rex-section-heading {
  font-size: 1.06rem;
  font-weight: 700;
  color: #0F172A;
  letter-spacing: -0.01em;
  margin: 0.15rem 0 0.65rem 0;
}
.rex-page-header {
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-radius: 14px;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
  padding: 1.0rem 1.25rem;
  margin-bottom: 0.95rem;
}
.rex-page-title {
  font-size: 1.42rem;
  font-weight: 800;
  color: #0F172A;
  letter-spacing: -0.02em;
  margin: 0;
  line-height: 1.2;
}
.rex-page-sub {
  font-size: 0.84rem;
  color: #64748B;
  margin-top: 4px;
  line-height: 1.42;
}
.rex-ref-strip {
  background: #F0FDFA;
  border: 1px solid #99F6E4;
  color: #115E59;
  border-radius: 10px;
  padding: 0.45rem 0.85rem;
  font-size: 0.79rem;
  font-weight: 500;
  margin-bottom: 0.75rem;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
  background: #FFFFFF !important;
  border: 1px solid #E2E8F0 !important;
  border-radius: 14px !important;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04) !important;
  transition: transform 150ms ease, border-color 150ms ease, box-shadow 150ms ease !important;
}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {
  border-color: rgba(13, 148, 136, 0.42) !important;
  box-shadow: 0 6px 18px rgba(15, 23, 42, 0.07) !important;
}

.rex-action-title {
  font-size: 0.93rem;
  font-weight: 700;
  color: #0F172A;
  margin-bottom: 3px;
}
.rex-action-desc {
  font-size: 0.77rem;
  color: #64748B;
  line-height: 1.40;
  min-height: 2.2rem;
  margin-bottom: 6px;
}

.rex-step-row {
  display: flex;
  align-items: flex-start;
  gap: 11px;
  padding: 0.48rem 0;
  border-bottom: 1px solid #F1F5F9;
}
.rex-step-row:last-child {
  border-bottom: none;
  padding-bottom: 0.05rem;
}
.rex-step-num {
  width: 24px;
  height: 24px;
  border-radius: 50%;
  background: #0D9488;
  color: #FFFFFF;
  font-size: 0.74rem;
  font-weight: 700;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  margin-top: 1px;
}
.rex-step-text {
  font-size: 0.79rem;
  color: #334155;
  line-height: 1.44;
}
.rex-step-text strong {
  color: #0F172A;
}

.rex-class-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  margin-top: 0.55rem;
}
.rex-class-card {
  border-radius: 12px;
  padding: 0.68rem 0.85rem;
  border: 1px solid #E2E8F0;
}
.rex-class-emerald { background: #ECFDF5; border-color: #A7F3D0; }
.rex-class-amber { background: #FFFBEB; border-color: #FDE68A; }
.rex-class-coral { background: #FEF2F2; border-color: #FECACA; }
.rex-class-head {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 0.72rem;
  font-weight: 700;
  color: #334155;
}
.rex-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  display: inline-block;
  flex-shrink: 0;
}
.rex-dot-emerald { background: #10B981; }
.rex-dot-amber { background: #F59E0B; }
.rex-dot-coral { background: #EF4444; }
.rex-class-count {
  font-size: 1.38rem;
  font-weight: 800;
  color: #0F172A;
  line-height: 1.2;
  margin-top: 3px;
}
.rex-class-sub {
  font-size: 0.69rem;
  color: #64748B;
}

.rex-inline-strip {
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-left: 3.5px solid #0D9488;
  border-radius: 12px;
  padding: 0.72rem 0.95rem;
  margin-top: 0.45rem;
  margin-bottom: 0.35rem;
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}
.rex-inline-grid {
  display: grid;
  grid-template-columns: 1.1fr 1.0fr 1.25fr 0.95fr;
  gap: 10px;
  align-items: center;
}
@media (max-width: 720px) {
  .rex-inline-grid {
    grid-template-columns: repeat(2, 1fr);
  }
}
.rex-inline-lbl {
  font-size: 0.68rem;
  font-weight: 600;
  color: #64748B;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.rex-inline-val {
  font-size: 0.92rem;
  font-weight: 700;
  color: #0F172A;
}

/* Semantic Pills */
.rex-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 10px;
  border-radius: 999px;
  font-weight: 700;
  font-size: 0.76rem;
  border: 1px solid transparent;
  margin-right: 6px;
  margin-bottom: 4px;
}
.rex-pill-emerald { background: #ECFDF5; color: #065F46; border-color: #A7F3D0; }
.rex-pill-amber { background: #FFFBEB; color: #92400E; border-color: #FDE68A; }
.rex-pill-coral { background: #FEF2F2; color: #991B1B; border-color: #FECACA; }
.rex-pill-teal { background: #F0FDFA; color: #115E59; border-color: #99F6E4; }
.rex-pill-slate { background: #F1F5F9; color: #334155; border-color: #CBD5E1; }

.rex-legend-card {
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-radius: 12px;
  padding: 0.68rem 0.95rem;
  margin-bottom: 0.65rem;
  font-size: 0.81rem;
  color: #0F172A;
  box-shadow: 0 1px 6px rgba(15, 23, 42, 0.03);
}

/* Native Streamlit Metric & Button Polish */
[data-testid="stMetric"] {
  background: #FFFFFF !important;
  border: 1px solid #E2E8F0 !important;
  border-radius: 12px !important;
  padding: 0.78rem 0.95rem !important;
  box-shadow: 0 1px 6px rgba(15, 23, 42, 0.03) !important;
}
[data-testid="stMetricLabel"] p {
  color: #64748B !important;
  font-size: 0.77rem !important;
  font-weight: 600 !important;
}
[data-testid="stMetricValue"] {
  color: #0F172A !important;
  font-weight: 800 !important;
}

.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {
  background-color: #0D9488 !important;
  border-color: #0D9488 !important;
  color: #FFFFFF !important;
  border-radius: 10px !important;
  font-weight: 600 !important;
}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover {
  background-color: #0F766E !important;
  border-color: #0F766E !important;
}
.stButton > button,
.stDownloadButton > button {
  border-radius: 10px !important;
  font-weight: 600 !important;
  font-size: 0.82rem !important;
}

.rex-footer {
  margin-top: 2.0rem;
  padding: 0.85rem 1.15rem;
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-top: 2px solid #0D9488;
  border-radius: 12px;
  font-size: 0.74rem;
  color: #64748B;
  text-align: center;
  line-height: 1.5;
}
</style>
"""
st.markdown(REXGEO_CSS, unsafe_allow_html=True)


# =============================================================================
# Cached Resource & Data Loaders
# =============================================================================
@st.cache_resource(show_spinner="Opening local v2.0.0 30 m GeoTIFF handles...")
def get_sampler() -> eng.RasterSamplerV2:
    _, dist_gdf = get_vectors_wgs84()
    return eng.RasterSamplerV2(districts_gdf_wgs84=dist_gdf)


@st.cache_resource(show_spinner="Loading CatBoost v2.0.0 & CQR uncertainty bundle...")
def get_v2_model_bundle() -> Tuple[Any, Any, Dict[str, Any], Dict[str, Any]]:
    return eng.load_model_bundle_v2()


@st.cache_data(show_spinner="Loading anonymized v2.0.0 listings (L001–L302)...")
def get_base_listings_v2() -> pd.DataFrame:
    return eng.load_public_listings_v2()


@st.cache_data(show_spinner="Loading local OSM boundaries...")
def get_vectors_wgs84() -> Tuple[Any, Any]:
    return eng.load_vectors_wgs84()


@st.cache_data(show_spinner="Preparing lightweight map geometries...")
def get_map_geometries() -> Dict[str, Any]:
    prov_gdf, dist_gdf = get_vectors_wgs84()
    return eng.prepare_map_geometries_v2(prov_gdf=prov_gdf, dist_gdf=dist_gdf)


@st.cache_data(show_spinner="Loading Phase 3/4 diagnostic tables...")
def get_diagnostics_tables() -> Dict[str, Any]:
    return eng.load_diagnostics_tables_v2()


@st.cache_data(show_spinner="Rendering lightweight WGS84 raster overlay...")
def get_cached_overlay(layer_key: str) -> Dict[str, Any]:
    return eng.build_overlay_png_wgs84(layer_key=layer_key, max_dim=600)


# =============================================================================
# Session State & Cross-Page Synchronization
# =============================================================================
def init_session_state() -> None:
    if "active_model" not in st.session_state:
        model, cqr_bundle, meta, feat_contract = get_v2_model_bundle()
        st.session_state["active_model"] = model
        st.session_state["active_cqr"] = cqr_bundle
        st.session_state["active_metadata"] = meta
        st.session_state["feat_contract"] = feat_contract
        st.session_state["is_retrained_session"] = False
        st.session_state["staged_retrain"] = None
    if "active_listings_raw" not in st.session_state:
        st.session_state["active_listings_raw"] = get_base_listings_v2()

    # Navigation state
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Overview"
    if "nav_radio" not in st.session_state:
        st.session_state["nav_radio"] = st.session_state["active_page"]
    if "_pending_page" not in st.session_state:
        st.session_state["_pending_page"] = None

    # Shared spatial selection across Overview -> Interactive Map -> Fair-Price -> What-If
    if "clicked_point_v2" not in st.session_state:
        st.session_state["clicked_point_v2"] = DEFAULT_POINT
    if "selected_listing_id" not in st.session_state:
        st.session_state["selected_listing_id"] = None
    if "fp_custom_coords_v2" not in st.session_state:
        st.session_state["fp_custom_coords_v2"] = DEFAULT_POINT
    if "wi_map_point" not in st.session_state:
        st.session_state["wi_map_point"] = DEFAULT_POINT
    if "wi_transport_pin" not in st.session_state:
        st.session_state["wi_transport_pin"] = None
    if "wi_park_pin" not in st.session_state:
        st.session_state["wi_park_pin"] = None
    if "wi_road_pin" not in st.session_state:
        st.session_state["wi_road_pin"] = None

    # Shared Sidebar Reference Parcel defaults (NO seller metadata)
    if "ref_area_m2" not in st.session_state:
        st.session_state["ref_area_m2"] = 575.0
    if "ref_imar" not in st.session_state:
        st.session_state["ref_imar"] = "Konut"
    if "ref_tapu" not in st.session_state:
        st.session_state["ref_tapu"] = "Müstakil Tapulu"
    if "ref_use_emsal" not in st.session_state:
        st.session_state["ref_use_emsal"] = False
    if "ref_emsal_val" not in st.session_state:
        st.session_state["ref_emsal_val"] = 0.50
    if "ref_use_gabari" not in st.session_state:
        st.session_state["ref_use_gabari"] = False
    if "ref_gabari_val" not in st.session_state:
        st.session_state["ref_gabari_val"] = 7.5
    if "use_online_tiles" not in st.session_state:
        st.session_state["use_online_tiles"] = True


def _on_nav_change() -> None:
    st.session_state["active_page"] = st.session_state["nav_radio"]


def navigate_to(page_name: str) -> None:
    if page_name in NAV_PAGES:
        st.session_state["_pending_page"] = page_name
        st.session_state["active_page"] = page_name
        st.rerun()


def sync_selected_point(
    lat: float, lon: float, listing_id: Optional[str] = None
) -> None:
    pt = (float(lat), float(lon))
    st.session_state["clicked_point_v2"] = pt
    st.session_state["fp_custom_coords_v2"] = pt
    st.session_state["wi_map_point"] = pt
    st.session_state["selected_listing_id"] = listing_id


def get_reference_parcel_params() -> Dict[str, Any]:
    tapu_raw = str(st.session_state.get("ref_tapu", "Müstakil Tapulu"))
    tapu_mapped = "Belirtilmemiş" if tapu_raw == "Diğer" else tapu_raw
    emsal_val = (
        float(st.session_state.get("ref_emsal_val", 0.50))
        if st.session_state.get("ref_use_emsal")
        else "Belirtilmemiş"
    )
    gabari_val = (
        float(st.session_state.get("ref_gabari_val", 7.5))
        if st.session_state.get("ref_use_gabari")
        else "Belirtilmemiş"
    )
    return {
        "area_m2": float(st.session_state.get("ref_area_m2", 575.0)),
        "imar_durumu": str(st.session_state.get("ref_imar", "Konut")),
        "tapu_durumu": tapu_mapped,
        "kaks_emsal": emsal_val,
        "gabari": gabari_val,
    }


def format_reference_summary(params: Dict[str, Any]) -> str:
    parts = [
        f"<strong>{params['area_m2']:,.0f} m²</strong>",
        f"Zoning: <strong>{params['imar_durumu']}</strong>",
        f"Title: <strong>{params['tapu_durumu']}</strong>",
    ]
    if str(params["kaks_emsal"]) != "Belirtilmemiş":
        parts.append(f"FAR: <strong>{float(params['kaks_emsal']):.2f}</strong>")
    if str(params["gabari"]) != "Belirtilmemiş":
        parts.append(f"Gabari: <strong>{float(params['gabari']):.1f} m</strong>")
    return " · ".join(parts)


def get_active_enriched_listings() -> pd.DataFrame:
    model = st.session_state["active_model"]
    cqr = st.session_state["active_cqr"]
    meta = st.session_state["active_metadata"]
    raw_df = st.session_state["active_listings_raw"]
    cache_key = (
        meta.get("model_version"),
        meta.get("training_timestamp_utc"),
        len(raw_df),
    )
    if st.session_state.get("_enriched_key_v2") != cache_key:
        st.session_state["_enriched_df_v2"] = eng.enrich_listings_v2(
            raw_df, model, cqr, meta
        )
        st.session_state["_enriched_key_v2"] = cache_key
    return st.session_state["_enriched_df_v2"]


def find_matching_listing_id(
    listings_df: pd.DataFrame, lat: float, lon: float, tol: float = 0.00045
) -> Optional[str]:
    if listings_df is None or listings_df.empty:
        return None
    dlat = (listings_df["latitude"] - float(lat)).abs()
    dlon = (listings_df["longitude"] - float(lon)).abs()
    hits = listings_df[(dlat <= tol) & (dlon <= tol)]
    if hits.empty:
        return None
    idx = (dlat.loc[hits.index] ** 2 + dlon.loc[hits.index] ** 2).idxmin()
    return str(listings_df.loc[idx, "listing_id"])


# =============================================================================
# Reusable UI & Chart Helpers
# =============================================================================
def pill_html(text: str, tone: str = "teal") -> str:
    return f'<span class="rex-pill rex-pill-{tone}">{text}</span>'


def fair_price_pill(label: str) -> str:
    if label.startswith("Underpriced"):
        return pill_html(label, "emerald")
    if label.startswith("Overpriced"):
        return pill_html(label, "coral")
    return pill_html(label, "amber")


def cqr_status_pill(label: str) -> str:
    if label.startswith("Below P10"):
        return pill_html(label, "emerald")
    if label.startswith("Above P90"):
        return pill_html(label, "coral")
    return pill_html(label, "teal")


def ood_tier_pill(tier: str, ood_dist: float) -> str:
    if tier == "In-Domain":
        return pill_html(f"OOD: {tier} ({ood_dist:.2f})", "emerald")
    if tier == "Moderate OOD":
        return pill_html(f"OOD: {tier} ({ood_dist:.2f})", "amber")
    if tier == "High Extrapolation":
        return pill_html(f"OOD: {tier} ({ood_dist:.2f})", "coral")
    return pill_html(f"OOD: {tier}", "slate")


def render_page_header(title: str, subtitle: str) -> None:
    html = (
        f'<div class="rex-page-header">'
        f'<div class="rex-page-title">{title}</div>'
        f'<div class="rex-page-sub">{subtitle}</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_overlay_legend(overlay: Dict[str, Any]) -> None:
    if overlay["legend_type"] == "discrete":
        items_html = "".join(
            f'<span style="display:inline-flex;align-items:center;margin-right:16px;">'
            f'<span style="width:12px;height:12px;background:{col};display:inline-block;'
            f'border-radius:3px;margin-right:6px;border:1px solid rgba(15,23,42,0.16);"></span>{lbl}</span>'
            for lbl, col in overlay["legend_items"]
        )
        st.markdown(
            f'<div class="rex-legend-card"><strong>{overlay["label"]}</strong>'
            f'<div style="margin-top:6px;">{items_html}</div></div>',
            unsafe_allow_html=True,
        )
    elif overlay["legend_type"] == "diverging":
        st.markdown(
            f'<div class="rex-legend-card"><strong>{overlay["label"]}</strong>'
            f'<div style="height:11px;width:100%;border-radius:999px;margin:6px 0;'
            f'background:{overlay["gradient_css"]};"></div>'
            f'<div style="display:flex;justify-content:space-between;font-size:0.78rem;color:#475569;">'
            f'<span>P2: {overlay["vmin"]:,.1f}</span>'
            f'<span><strong>Province Median = 100</strong></span>'
            f'<span>P98: {overlay["vmax"]:,.1f}</span></div></div>',
            unsafe_allow_html=True,
        )
    else:
        unit = overlay.get("unit", "")
        fmt = ",.0f" if unit == "TL/m²" else ",.2f"
        st.markdown(
            f'<div class="rex-legend-card"><strong>{overlay["label"]}</strong>'
            f'<div style="height:11px;width:100%;border-radius:999px;margin:6px 0;'
            f'background:{overlay["gradient_css"]};"></div>'
            f'<div style="display:flex;justify-content:space-between;font-size:0.78rem;color:#475569;">'
            f'<span>P2: {overlay["vmin"]:{fmt}} {unit}</span>'
            f'<span><strong>Median: {overlay["median"]:{fmt}} {unit}</strong></span>'
            f'<span>P98: {overlay["vmax"]:{fmt}} {unit}</span></div></div>',
            unsafe_allow_html=True,
        )


def render_download_buttons(df: pd.DataFrame, prefix: str, suffix: str = "") -> None:
    clean = eng.sanitize_export_df(df)
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            label=f"⬇️ Download CSV {suffix}".strip(),
            data=eng.df_to_csv_bytes(clean),
            file_name=f"{prefix}.csv",
            mime="text/csv",
            width="stretch",
        )
    with c2:
        st.download_button(
            label=f"🗺️ Download GeoJSON {suffix}".strip(),
            data=eng.df_to_geojson_bytes(clean),
            file_name=f"{prefix}.geojson",
            mime="application/geo+json",
            width="stretch",
        )


def extract_map_click_v2(
    map_out: Optional[Dict[str, Any]],
    state_key: str,
) -> Optional[Tuple[float, float]]:
    """Return a newly clicked (lat, lon), snapping to CircleMarker clicks and ignoring stale returns."""
    if not map_out:
        return None
    lc = map_out.get("last_clicked")
    loc = map_out.get("last_object_clicked")
    if not lc and not loc:
        return None

    chosen: Optional[Tuple[float, float]] = None
    if lc and loc:
        lc_pt = (float(lc["lat"]), float(lc["lng"]))
        loc_pt = (float(loc["lat"]), float(loc["lng"]))
        if abs(lc_pt[0] - loc_pt[0]) <= 0.001 and abs(lc_pt[1] - loc_pt[1]) <= 0.001:
            chosen = loc_pt
        else:
            chosen = lc_pt
    elif lc:
        chosen = (float(lc["lat"]), float(lc["lng"]))
    elif loc:
        chosen = (float(loc["lat"]), float(loc["lng"]))

    if chosen is None:
        return None

    raw_sig = (
        round(float(lc["lat"]), 6) if lc else None,
        round(float(lc["lng"]), 6) if lc else None,
        round(float(loc["lat"]), 6) if loc else None,
        round(float(loc["lng"]), 6) if loc else None,
    )
    last_key = f"_{state_key}_last_raw_click"
    if st.session_state.get(last_key) == raw_sig:
        return None
    st.session_state[last_key] = raw_sig
    return chosen


def _style_mpl_light(fig: plt.Figure, ax: plt.Axes) -> None:
    """Clean white executive styling for Matplotlib charts in the RexGeo palette."""
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.tick_params(colors="#475569", labelsize=8.3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_edgecolor("#CBD5E1")
    ax.title.set_color("#0F172A")
    ax.xaxis.label.set_color("#334155")
    ax.yaxis.label.set_color("#334155")


def plot_local_shap_bars(
    drivers: List[Dict[str, Any]],
    top_n: int = 10,
    title: str = "Local TreeSHAP Drivers (% Effect)",
) -> plt.Figure:
    sub = list(reversed(drivers[:top_n]))
    labels = [d["label"] for d in sub]
    vals = [d["pct_impact"] for d in sub]
    colors = ["#10B981" if v >= 0 else "#EF4444" for v in vals]

    fig, ax = plt.subplots(figsize=(6.8, max(2.8, 0.34 * len(sub) + 1.0)))
    ax.barh(labels, vals, color=colors, height=0.60, edgecolor="none")
    ax.axvline(0.0, color="#0B192C", linewidth=1.0)
    max_abs = max([abs(v) for v in vals] + [5.0])
    ax.set_xlim(-max_abs * 1.28, max_abs * 1.28)
    for idx, v in enumerate(vals):
        ha = "left" if v >= 0 else "right"
        offset = max_abs * 0.03 * (1 if v >= 0 else -1)
        ax.text(
            v + offset,
            idx,
            f"{v:+.1f}%",
            va="center",
            ha=ha,
            fontsize=7.8,
            color="#0F172A",
            fontweight="bold",
        )
    ax.set_xlabel("Model Prediction Attribution (%, non-causal)")
    ax.set_title(title, fontsize=10.2, fontweight="bold", pad=10)
    ax.grid(axis="x", linestyle=":", alpha=0.7, color="#CBD5E1")
    _style_mpl_light(fig, ax)
    plt.tight_layout()
    return fig


def plot_cqr_bullet_chart(
    asking_tl: float, pred_tl: float, p10_tl: float, p90_tl: float
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.8, 2.25))
    lo_x = min(p10_tl, pred_tl * 0.85, asking_tl) * 0.82
    hi_x = max(p90_tl, pred_tl * 1.15, asking_tl) * 1.12

    ax.barh(
        [0],
        [p90_tl - p10_tl],
        left=p10_tl,
        height=0.42,
        color="#CCFBF1",
        edgecolor="#0D9488",
        linewidth=1.3,
        label="80% CQR Band [P10–P90]",
    )
    ax.barh(
        [0],
        [pred_tl * 0.30],
        left=pred_tl * 0.85,
        height=0.22,
        color="#99F6E4",
        edgecolor="#0F766E",
        linewidth=1.0,
        label="Fair Band (±15%)",
    )
    ax.plot(
        [pred_tl, pred_tl],
        [-0.29, 0.29],
        color="#0B192C",
        linewidth=2.6,
        label=f"Predicted: {pred_tl:,.0f}",
    )
    ask_color = (
        "#10B981"
        if asking_tl < pred_tl * 0.85
        else ("#EF4444" if asking_tl > pred_tl * 1.15 else "#F59E0B")
    )
    ax.scatter(
        [asking_tl],
        [0],
        s=145,
        marker="D",
        color=ask_color,
        edgecolor="#0F172A",
        zorder=6,
        label=f"Asking: {asking_tl:,.0f}",
    )

    ax.set_yticks([])
    ax.set_xlim(max(0.0, lo_x), hi_x)
    ax.set_ylim(-0.52, 0.52)
    ax.set_xlabel("Unit Land Price (TL/m²)")
    ax.set_title(
        "Asking Price vs ±15% Fair Band & Calibrated 80% CQR Interval",
        fontsize=10.3,
        fontweight="bold",
        pad=9,
    )
    ax.grid(axis="x", linestyle=":", alpha=0.7, color="#CBD5E1")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.35),
        ncol=4,
        fontsize=7.9,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#E2E8F0",
    )
    _style_mpl_light(fig, ax)
    plt.tight_layout()
    return fig


def plot_shap_shift_bars(shap_shifts: List[Dict[str, Any]], top_n: int = 8) -> plt.Figure:
    sub = list(reversed(shap_shifts[:top_n]))
    if not sub:
        fig, ax = plt.subplots(figsize=(6.0, 2.2))
        ax.text(
            0.5,
            0.5,
            "No feature attribution changes yet.\nAdjust a zoning, parcel, or proximity lever.",
            ha="center",
            va="center",
            color="#475569",
            fontsize=9.0,
        )
        ax.axis("off")
        _style_mpl_light(fig, ax)
        return fig

    labels = [d["label"] for d in sub]
    vals = [d["pct_shift"] for d in sub]
    colors = ["#10B981" if v >= 0 else "#EF4444" for v in vals]

    fig, ax = plt.subplots(figsize=(6.6, max(2.6, 0.34 * len(sub) + 1.0)))
    ax.barh(labels, vals, color=colors, height=0.58)
    ax.axvline(0.0, color="#0B192C", linewidth=1.0)
    max_abs = max([abs(v) for v in vals] + [2.0])
    ax.set_xlim(-max_abs * 1.32, max_abs * 1.32)
    for idx, v in enumerate(vals):
        ha = "left" if v >= 0 else "right"
        offset = max_abs * 0.03 * (1 if v >= 0 else -1)
        ax.text(
            v + offset,
            idx,
            f"{v:+.1f}%",
            va="center",
            ha=ha,
            fontsize=7.8,
            color="#0F172A",
            fontweight="bold",
        )
    ax.set_xlabel("Attribution Shift (Scenario − Baseline, non-causal %)")
    ax.set_title("TreeSHAP Attribution Shift", fontsize=10.2, fontweight="bold", pad=9)
    ax.grid(axis="x", linestyle=":", alpha=0.7, color="#CBD5E1")
    _style_mpl_light(fig, ax)
    plt.tight_layout()
    return fig


# =============================================================================
# Persistent Marmara Navy Sidebar ("Reference Parcel" Control Studio)
# =============================================================================
def render_sidebar() -> bool:
    emblem = eng.build_rexgeo_emblem_svg(36)
    with st.sidebar:
        st.markdown(
            f'<div class="rex-sb-brand">{emblem}'
            '<div><div class="rex-sb-title">RexGeo</div>'
            '<div class="rex-sb-sub">Yalova 30 m Valuation Studio</div></div></div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="rex-sb-section">Reference Parcel</div>',
            unsafe_allow_html=True,
        )
        st.number_input(
            "Area (m²)",
            min_value=20.0,
            max_value=100000.0,
            step=25.0,
            key="ref_area_m2",
            help="Shared reference parcel area used across Overview map clicks, Interactive Map, and What-If baseline.",
        )
        st.selectbox(
            "Zoning (İmar Durumu)",
            options=SIDEBAR_IMAR_OPTIONS,
            key="ref_imar",
            help="Parcel zoning status matching the real Yalova dataset classes.",
        )
        st.selectbox(
            "Title Deed (Tapu Durumu)",
            options=SIDEBAR_TAPU_OPTIONS,
            key="ref_tapu",
            help="Legal title deed status for inference.",
        )

        with st.expander("Optional FAR / Height", expanded=False):
            use_emsal = st.checkbox(
                "Specify KAKS / Emsal",
                key="ref_use_emsal",
            )
            st.number_input(
                "KAKS / Emsal",
                min_value=0.05,
                max_value=5.0,
                step=0.05,
                key="ref_emsal_val",
                disabled=not use_emsal,
            )
            use_gabari = st.checkbox(
                "Specify Gabari (m)",
                key="ref_use_gabari",
            )
            st.number_input(
                "Gabari (m)",
                min_value=3.0,
                max_value=60.0,
                step=0.5,
                key="ref_gabari_val",
                disabled=not use_gabari,
            )

        st.divider()
        use_online_tiles = st.checkbox(
            "Online Basemap Tiles (Optional)",
            key="use_online_tiles",
            help="When enabled, uses keyless Esri / OpenStreetMap tiles. When disabled, runs 100% offline with local OSM vectors and 30 m rasters.",
        )

        meta = st.session_state["active_metadata"]
        p1 = meta.get("winner_metrics_all_protocols", {}).get("P1", {})
        r2_log = float(p1.get("R2_log", 0.774))
        ver = str(meta.get("model_version", "v2.0.0"))
        is_retrained = bool(st.session_state.get("is_retrained_session"))

        if is_retrained:
            if st.button("↩️ Reset to Frozen v2.0.0", width="stretch"):
                model, cqr, bmeta, fc = get_v2_model_bundle()
                st.session_state["active_model"] = model
                st.session_state["active_cqr"] = cqr
                st.session_state["active_metadata"] = bmeta
                st.session_state["feat_contract"] = fc
                st.session_state["active_listings_raw"] = get_base_listings_v2()
                st.session_state["is_retrained_session"] = False
                st.session_state["staged_retrain"] = None
                st.session_state["_enriched_key_v2"] = None
                st.rerun()

        dot_cls = (
            "rex-sidebar-status-dot rex-sidebar-status-dot-amber"
            if is_retrained
            else "rex-sidebar-status-dot"
        )
        mode_lbl = "Session Retrained" if is_retrained else "Frozen Production"
        status_html = (
            f'<div class="rex-sidebar-status">'
            f'<div style="font-weight:700;color:#FFFFFF;margin-bottom:4px;">'
            f'<span class="{dot_cls}"></span>CatBoost {ver}</div>'
            f'<div style="color:#CBD5E1;">Spatial R² (log): <strong>{r2_log:.3f}</strong> · CQR: <strong>80%</strong></div>'
            f'<div style="color:#94A3B8;font-size:0.72rem;margin-top:3px;">'
            f'Engine: 100% Offline 30 m Local · {mode_lbl}</div>'
            f'</div>'
        )
        st.markdown(status_html, unsafe_allow_html=True)

    return bool(use_online_tiles)


# =============================================================================
# Persistent Top Header, Disclaimer, Horizontal Pill Nav & Footer
# =============================================================================
def render_persistent_chrome() -> str:
    meta = st.session_state["active_metadata"]
    ver = str(meta.get("model_version", "v2.0.0"))
    is_retrained = bool(st.session_state.get("is_retrained_session"))
    ver_cls = "rex-ver-pill rex-ver-pill-retrained" if is_retrained else "rex-ver-pill"
    emblem = eng.build_rexgeo_emblem_svg(42)

    header_html = (
        f'<div class="rex-topbar">'
        f'<div class="rex-topbar-left">{emblem}'
        f'<div>'
        f'<div class="rex-brand-row"><span class="rex-brand-name">RexGeo</span>'
        f'<span class="{ver_cls}">{ver}</span></div>'
        f'<div class="rex-brand-tagline">A GIS and ML-Based Land Parcel Valuation System for Decision Support</div>'
        f'</div></div>'
        f'<div class="rex-topbar-right">'
        f'<div><strong>Group {eng.GROUP_NAME}:</strong> <span class="rex-student-chip">{eng.STUDENTS[0]}</span> · <span class="rex-student-chip">{eng.STUDENTS[1]}</span></div>'
        f'<div>Supervisor: <strong>{eng.SUPERVISOR}</strong></div>'
        f'<div>CME434 Geographic Information Systems · Karabük University</div>'
        f'</div></div>'
        f'<div class="rex-disclaimer-strip">{DISCLAIMER_SHORT}</div>'
    )
    st.markdown(header_html, unsafe_allow_html=True)

    # Apply any pending programmatic navigation BEFORE instantiating st.radio
    pending = st.session_state.get("_pending_page")
    if pending in NAV_PAGES:
        st.session_state["active_page"] = pending
        st.session_state["nav_radio"] = pending
        st.session_state["_pending_page"] = None

    with st.container(key="rexgeo_nav_bar"):
        selected_page = st.radio(
            "Navigation",
            options=NAV_PAGES,
            horizontal=True,
            label_visibility="collapsed",
            key="nav_radio",
            on_change=_on_nav_change,
        )
    st.session_state["active_page"] = selected_page
    return str(selected_page)


def render_footer() -> None:
    st.markdown(
        '<div class="rex-footer">'
        '© 2026 RexGeo · Group rex · CME434 Geographic Information Systems, Karabük University · '
        'Sources: Manual listings (n=302), Copernicus Sentinel-2, Dynamic World, NOAA VIIRS, '
        'NASA SRTM, ESA WorldCover, OpenStreetMap'
        '</div>',
        unsafe_allow_html=True,
    )


# =============================================================================
# Page 1 — Executive Overview Hub (Landing Page)
# =============================================================================
def page_overview(sampler: eng.RasterSamplerV2, use_online_tiles: bool) -> None:
    meta = st.session_state["active_metadata"]
    model = st.session_state["active_model"]
    cqr = st.session_state["active_cqr"]
    listings_df = get_active_enriched_listings()
    diag = get_diagnostics_tables()
    p4_audit = diag.get("phase4_audit", {})

    n_samples = int(meta.get("n_samples", len(listings_df)))
    n_features = len(meta.get("feature_cols", []))
    r2_log = float(
        meta.get("winner_metrics_all_protocols", {}).get("P1", {}).get("R2_log", 0.774)
    )
    valid_px = int(p4_audit.get("grid_alignment", {}).get("valid_pixels", 876495))
    valid_px_k = int(round(valid_px / 1000.0))
    in_dom_pct = float(
        p4_audit.get("pixel_level_consistency_and_ood", {}).get(
            "ood_in_domain_pct", 93.12
        )
    )

    hero_svg = eng.build_yalova_hero_svg()
    hero_html = (
        f'<div class="rex-hero">'
        f'<div class="rex-hero-top">'
        f'<div>'
        f'<div class="rex-hero-tag">Yalova Province · 6 Districts · 30 m Resolution</div>'
        f'<div class="rex-hero-title">Land value intelligence,<br>mapped with '
        f'<span class="rex-hero-accent">precision.</span></div>'
        f'<p class="rex-hero-desc">Built on {n_samples} verified listings, Sentinel-2, VIIRS, '
        f'SRTM, and OpenStreetMap layers. Predicts TL/m², calibrated 80% CQR intervals, '
        f'reliability domains, and fair-price signals completely offline.</p>'
        f'</div>'
        f'<div class="rex-hero-map">{hero_svg}</div>'
        f'</div>'
        f'<div class="rex-hero-kpis">'
        f'<div class="rex-hero-kpi"><div class="rex-hero-kpi-val">{n_samples}</div>'
        f'<div class="rex-hero-kpi-lbl">Verified Listings</div></div>'
        f'<div class="rex-hero-kpi"><div class="rex-hero-kpi-val">{n_features}</div>'
        f'<div class="rex-hero-kpi-lbl">Clean Spatial Features</div></div>'
        f'<div class="rex-hero-kpi"><div class="rex-hero-kpi-val">{r2_log:.3f}</div>'
        f'<div class="rex-hero-kpi-lbl">Spatial Block R² (log)</div></div>'
        f'<div class="rex-hero-kpi"><div class="rex-hero-kpi-val">{valid_px_k}k</div>'
        f'<div class="rex-hero-kpi-lbl">30 m Cells · {in_dom_pct:.1f}% In-Domain</div></div>'
        f'</div></div>'
    )
    st.markdown(hero_html, unsafe_allow_html=True)

    left_col, right_col = st.columns([1.0, 1.15], gap="large")

    # ---------------- LEFT COLUMN: Action Cards + How It Works ----------------
    with left_col:
        st.markdown(
            '<div class="rex-section-heading">What would you like to explore?</div>',
            unsafe_allow_html=True,
        )

        actions = [
            (
                "Interactive Map",
                "Click anywhere in Yalova for instant 30 m TL/m², CQR band & OOD status.",
                "Interactive Map",
                "Open Map →",
            ),
            (
                "Fair-Price Check",
                "Benchmark any asking price against ±15% & 80% CQR intervals.",
                "Fair-Price Check",
                "Check Price →",
            ),
            (
                "Search & Filter",
                "Rank best-value parcels by budget, district, area & zoning.",
                "Search & Filter",
                "Browse Parcels →",
            ),
            (
                "What-If Simulator",
                "Simulate zoning, deed, transit & park proximity scenarios.",
                "What-If Simulator",
                "Run Scenario →",
            ),
            (
                "30 m Spatial Maps",
                "Inspect Price, Index (Median=100), CQR uncertainty & OOD layers.",
                "30 m Spatial Maps",
                "View Surfaces →",
            ),
            (
                "Upload & Retrain",
                "Validate new CSV/GeoJSON records and benchmark a staged model.",
                "Upload & Retrain",
                "Stage Model →",
            ),
        ]

        for r_idx in range(3):
            c_a, c_b = st.columns(2, gap="small")
            for col_w, item in zip((c_a, c_b), actions[r_idx * 2 : r_idx * 2 + 2]):
                title, desc, target, btn_lbl = item
                with col_w:
                    with st.container(border=True):
                        st.markdown(
                            f'<div class="rex-action-title">{title}</div>'
                            f'<div class="rex-action-desc">{desc}</div>',
                            unsafe_allow_html=True,
                        )
                        if st.button(btn_lbl, key=f"ov_card_{target}", width="stretch"):
                            navigate_to(target)

        steps_html = (
            '<div class="rex-card" style="margin-top:0.55rem;">'
            '<div class="rex-section-heading" style="margin-bottom:0.45rem;">How It Works</div>'
            '<div class="rex-step-row"><div class="rex-step-num">1</div>'
            f'<div class="rex-step-text"><strong>Data (n = {n_samples}):</strong> Manually collected across all 6 Yalova districts; audited for duplicates, coastal accuracy, and privacy (zero seller or listing-link fields).</div></div>'
            '<div class="rex-step-row"><div class="rex-step-num">2</div>'
            '<div class="rex-step-text"><strong>30 m Spatial Stack:</strong> 17 aligned EPSG:32635 layers from Sentinel-2 SR, Dynamic World 2026, NOAA VIIRS, SRTM DEM, ESA WorldCover, and OpenStreetMap.</div></div>'
            '<div class="rex-step-row"><div class="rex-step-num">3</div>'
            f'<div class="rex-step-text"><strong>Model &amp; Uncertainty:</strong> Regularized CatBoost (Native_CTR1) validated via Spatial Block, 1,500 m Buffer &amp; LODO CV (R² = {r2_log:.3f}), paired with 80% CQR intervals &amp; 5-NN OOD detection.</div></div>'
            '<div class="rex-step-row"><div class="rex-step-num">4</div>'
            '<div class="rex-step-text"><strong>Offline Decision Support:</strong> Instant single-pixel raster sampling, non-causal TreeSHAP attribution, what-if modeling, and privacy-safe exports.</div></div>'
            '</div>'
        )
        st.markdown(steps_html, unsafe_allow_html=True)

    # ---------------- RIGHT COLUMN: Live Map + Inline Strip + Counters ----------------
    with right_col:
        st.markdown(
            '<div class="rex-section-heading">Listings &amp; Value Classes</div>',
            unsafe_allow_html=True,
        )

        clat, clon = st.session_state["clicked_point_v2"]
        ov_dist = sampler.lookup_district(clat, clon)
        m_ov = eng.build_yalova_map_v2(
            center=eng.YALOVA_CENTER,
            zoom=10,
            use_online_tiles=use_online_tiles,
            map_geometries=get_map_geometries(),
            listings_df=listings_df,
            show_listings=True,
            show_districts=True,
            selected_point=(clat, clon),
            selected_point_tooltip=f"Selected ({clat:.5f}, {clon:.5f})",
            active_districts=[ov_dist]
            if ov_dist not in ("Outside Land Mask", "Outside Bounds")
            else None,
            show_layer_control=True,
            layer_control_collapsed=True,
            show_minimap=True,
            minimap_minimized=True,
            show_legend=True,
        )
        map_out = st_folium(
            m_ov,
            height=410,
            key="v2_overview_map",
            returned_objects=["last_clicked", "last_object_clicked"],
            use_container_width=True,
        )
        new_pt = extract_map_click_v2(map_out, "v2_overview_map")
        if new_pt is not None and (
            abs(new_pt[0] - clat) > 1e-6 or abs(new_pt[1] - clon) > 1e-6
        ):
            matched_id = find_matching_listing_id(listings_df, new_pt[0], new_pt[1])
            sync_selected_point(new_pt[0], new_pt[1], matched_id)
            st.rerun()

        # Inline compact valuation strip for the active selected point/listing
        sel_lid = st.session_state.get("selected_listing_id")
        matched_row = (
            listings_df[listings_df["listing_id"] == sel_lid]
            if sel_lid is not None
            else pd.DataFrame()
        )
        if not matched_row.empty:
            r0 = matched_row.iloc[0]
            lbl_top = f"{r0['listing_id']} · {r0.get('ilce', 'Yalova')}"
            pred_str = f"{float(r0['pred_tl_m2']):,.0f} TL/m²"
            cqr_str = f"{float(r0['p10_cqr_tl']):,.0f} – {float(r0['p90_cqr_tl']):,.0f}"
            ood_badge = ood_tier_pill(str(r0["ood_tier"]), float(r0["ood_dist"]))
        else:
            ref_params = get_reference_parcel_params()
            sample = sampler.sample_point_offline(clat, clon)
            lbl_top = f"{sample['district']} ({clat:.3f}, {clon:.3f})"
            if sample["valid"]:
                X_ov = eng.build_feature_row_v2(sample, ref_params, meta)
                res_ov = eng.predict_parcel_full(
                    X_ov,
                    area_m2=ref_params["area_m2"],
                    model=model,
                    cqr_bundle=cqr,
                    metadata=meta,
                )
                pred_str = f"{res_ov['pred_tl_m2']:,.0f} TL/m²"
                cqr_str = f"{res_ov['p10_cqr_tl']:,.0f} – {res_ov['p90_cqr_tl']:,.0f}"
                ood_badge = ood_tier_pill(res_ov["ood_tier"], res_ov["ood_dist"])
            else:
                pred_str = "Outside Mask"
                cqr_str = "—"
                ood_badge = pill_html("Sea / NoData", "slate")

        strip_html = (
            '<div class="rex-inline-strip">'
            '<div class="rex-inline-grid">'
            f'<div><div class="rex-inline-lbl">Selected</div><div class="rex-inline-val" style="font-size:0.84rem;">{lbl_top}</div></div>'
            f'<div><div class="rex-inline-lbl">Predicted</div><div class="rex-inline-val">{pred_str}</div></div>'
            f'<div><div class="rex-inline-lbl">80% CQR Range</div><div class="rex-inline-val" style="font-size:0.84rem;">{cqr_str}</div></div>'
            f'<div style="text-align:right;">{ood_badge}</div>'
            '</div></div>'
        )
        st.markdown(strip_html, unsafe_allow_html=True)

        if st.button(
            "Open Full Breakdown →",
            key="ov_open_breakdown",
            type="primary",
            width="stretch",
        ):
            navigate_to("Interactive Map")

        # Dynamic 3 semantic value-class counter cards
        n_under = int((listings_df["fair_price_class"] == "Underpriced (< -15%)").sum())
        n_fair = int((listings_df["fair_price_class"] == "Fair (-15% to +15%)").sum())
        n_over = int((listings_df["fair_price_class"] == "Overpriced (> +15%)").sum())

        counters_html = (
            '<div class="rex-class-grid">'
            '<div class="rex-class-card rex-class-emerald">'
            '<div class="rex-class-head"><span class="rex-dot rex-dot-emerald"></span>Underpriced</div>'
            f'<div class="rex-class-count">{n_under}</div>'
            '<div class="rex-class-sub">&lt; −15% vs model</div></div>'
            '<div class="rex-class-card rex-class-amber">'
            '<div class="rex-class-head"><span class="rex-dot rex-dot-amber"></span>Fair</div>'
            f'<div class="rex-class-count">{n_fair}</div>'
            '<div class="rex-class-sub">±15% fair band</div></div>'
            '<div class="rex-class-card rex-class-coral">'
            '<div class="rex-class-head"><span class="rex-dot rex-dot-coral"></span>Overpriced</div>'
            f'<div class="rex-class-count">{n_over}</div>'
            '<div class="rex-class-sub">&gt; +15% vs model</div></div>'
            '</div>'
        )
        st.markdown(counters_html, unsafe_allow_html=True)
        st.caption(
            "Asking prices benchmarked against Spatial CV predictions (±15% fair band; 80% CQR available per parcel)."
        )


# =============================================================================
# Page 2 — Interactive Map & Instant Valuation
# =============================================================================
def page_interactive_map(sampler: eng.RasterSamplerV2, use_online_tiles: bool) -> None:
    render_page_header(
        "Interactive Map & Instant Valuation",
        "Click anywhere inside Yalova or select an anonymized listing (L001–L302) to sample all 17 local 30 m input rasters and 7 precomputed surfaces offline.",
    )

    listings_df = get_active_enriched_listings()
    model = st.session_state["active_model"]
    cqr = st.session_state["active_cqr"]
    meta = st.session_state["active_metadata"]
    parcel_params = get_reference_parcel_params()

    st.markdown(
        f'<div class="rex-ref-strip">Active Reference Parcel (edit in sidebar): '
        f'{format_reference_summary(parcel_params)}</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns([1.05, 1.35, 0.95, 1.05])
    show_markers = c1.checkbox("Show listings (L001–L302)", value=True)
    overlay_choice = c2.selectbox(
        "Optional 30 m Overlay",
        options=["none"] + list(eng.OVERLAY_LAYER_OPTIONS.keys()),
        format_func=lambda k: "None" if k == "none" else eng.OVERLAY_LAYER_OPTIONS[k],
        index=0 if use_online_tiles else 2,
    )
    overlay_opacity = c3.slider("Overlay Opacity", 0.15, 0.95, 0.55, 0.05)
    jump_opts = ["(Use map click)"] + [
        f"{r['listing_id']} — {r.get('ilce', '')} | {r.get('imar_durumu', '')}"
        for _, r in listings_df.iterrows()
    ]
    sel_lid = st.session_state.get("selected_listing_id")
    default_jump_idx = 0
    if sel_lid is not None:
        matches = listings_df.index[listings_df["listing_id"] == sel_lid].tolist()
        if matches:
            default_jump_idx = matches[0] + 1
    jump_sel = c4.selectbox(
        "Jump to Listing",
        range(len(jump_opts)),
        index=default_jump_idx,
        format_func=lambda i: jump_opts[i],
    )
    if jump_sel > 0:
        jr = listings_df.iloc[jump_sel - 1]
        jlid = str(jr["listing_id"])
        jpt = (float(jr["latitude"]), float(jr["longitude"]))
        if st.session_state["clicked_point_v2"] != jpt or st.session_state.get("selected_listing_id") != jlid:
            sync_selected_point(jpt[0], jpt[1], jlid)
            st.rerun()

    overlay_info = get_cached_overlay(overlay_choice) if overlay_choice != "none" else None
    if overlay_info is not None:
        render_overlay_legend(overlay_info)

    clat, clon = st.session_state["clicked_point_v2"]
    active_district = sampler.lookup_district(clat, clon)
    m = eng.build_yalova_map_v2(
        center=eng.YALOVA_CENTER,
        zoom=11,
        use_online_tiles=use_online_tiles,
        map_geometries=get_map_geometries(),
        listings_df=listings_df,
        show_listings=show_markers,
        show_districts=True,
        overlay_info=overlay_info,
        overlay_opacity=overlay_opacity,
        selected_point=(clat, clon),
        selected_point_tooltip=f"Selected Point ({clat:.5f}, {clon:.5f})",
        active_districts=[active_district]
        if active_district not in ("Outside Land Mask", "Outside Bounds")
        else None,
        show_layer_control=True,
        layer_control_collapsed=False,
        show_minimap=True,
        show_legend=True,
    )

    map_col, info_col = st.columns([1.42, 1.15], gap="medium")
    with map_col:
        map_out = st_folium(
            m,
            height=560,
            key="v2_instant_val_map",
            returned_objects=["last_clicked", "last_object_clicked"],
            use_container_width=True,
        )
        new_pt = extract_map_click_v2(map_out, "v2_instant_val_map")
        if new_pt is not None and (
            abs(new_pt[0] - clat) > 1e-6 or abs(new_pt[1] - clon) > 1e-6
        ):
            matched_id = find_matching_listing_id(listings_df, new_pt[0], new_pt[1])
            sync_selected_point(new_pt[0], new_pt[1], matched_id)
            st.rerun()
        st.caption(
            "Hover any district for zonal metrics · Click empty land for instant 30 m valuation · "
            "Green: Underpriced (< −15%) | Amber: Fair (±15%) | Red: Overpriced (> +15%)"
        )

    with info_col:
        sample = sampler.sample_point_offline(clat, clon)
        st.subheader(f"Valuation — {sample['district']}")
        st.caption(
            f"WGS84: `{clat:.5f}, {clon:.5f}` · UTM 35N: `{sample['x_utm']:,.0f}, {sample['y_utm']:,.0f}` "
            f"· Sampled offline in **{sample['elapsed_ms']:.1f} ms**"
        )
        if not sample["valid"]:
            st.warning(sample["reason"])
            return

        X_row = eng.build_feature_row_v2(sample, parcel_params, meta)
        res = eng.predict_parcel_full(
            X_row,
            area_m2=parcel_params["area_m2"],
            model=model,
            cqr_bundle=cqr,
            metadata=meta,
        )

        badges = ood_tier_pill(res["ood_tier"], res["ood_dist"])
        if res["zoning_premium_ratio"] is not None:
            badges += pill_html(
                f"Zoning Premium: {res['zoning_premium_ratio']:.2f}× vs Tarla", "teal"
            )
        st.markdown(badges, unsafe_allow_html=True)

        if res["ood_tier"] == "Moderate OOD":
            st.warning(
                f"Moderate extrapolation detected (5-NN distance `{res['ood_dist']:.2f}` > P95 `{res['ood_p95']:.2f}`). "
                "Interpret point prediction alongside the wide 80% CQR interval."
            )
        elif res["ood_tier"] == "High Extrapolation":
            st.error(
                f"High extrapolation risk (5-NN distance `{res['ood_dist']:.2f}` > P99 `{res['ood_p99']:.2f}`). "
                "This location differs strongly from training parcels — guidance confidence is low."
            )

        k1, k2 = st.columns(2)
        k1.metric("Predicted Unit Price", f"{res['pred_tl_m2']:,.0f} TL/m²")
        k2.metric("Estimated Total Value", f"{res['pred_total_tl']:,.0f} TL")

        k3, k4 = st.columns(2)
        k3.metric(
            "80% CQR Calibrated Range",
            f"{res['p10_cqr_tl']:,.0f} – {res['p90_cqr_tl']:,.0f}",
            f"P90/P10 Ratio: {res['cqr_ratio']:.2f}×",
            delta_color="off",
        )
        k4.metric(
            "Price Index (Median = 100)",
            f"{res['price_index']:,.1f}",
            f"Tarla CF: {res['tarla_counterfactual_tl']:,.0f} TL/m²",
            delta_color="off",
        )

        fig = plot_local_shap_bars(
            res["shap_drivers"],
            top_n=8,
            title="Local TreeSHAP Top Drivers (% Effect)",
        )
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.caption(SHAP_NON_CAUSAL_NOTE)

        q1, q2 = st.columns(2)
        if q1.button("Fair-Price Check →", key="im_go_fp", width="stretch"):
            navigate_to("Fair-Price Check")
        if q2.button("What-If Simulator →", key="im_go_wi", width="stretch"):
            navigate_to("What-If Simulator")

        with st.expander("Sampled Spatial Context (17 Rasters)", expanded=False):
            rs = sample["raw_spatial"]
            rows = [
                ("ESA Land Cover", eng.format_landcover(rs.get("landcover"))),
                ("Elevation / Slope", f"{rs.get('elevation', np.nan):.1f} m / {rs.get('slope', np.nan):.1f}°"),
                ("NDVI / NDBI (330 m avg)", f"{rs.get('ndvi_buf330m', np.nan):.3f} / {rs.get('ndbi_buf330m', np.nan):.3f}"),
                ("MNDWI (Water Index)", f"{rs.get('mndwi', np.nan):.3f}"),
                ("VIIRS Nighttime Lights (330 m)", f"{rs.get('viirs_buf330m', np.nan):.2f} nW/cm²/sr"),
                ("Built-up Share 330 m / Prob 2026", f"{rs.get('builtup_share330m', np.nan)*100:.1f}% / {rs.get('builtup_prob2026', np.nan):.3f}"),
                ("Dist. to City Center", f"{rs.get('dist_city_center', np.nan):,.0f} m"),
                ("Dist. to Coast", f"{rs.get('dist_coast', np.nan):,.0f} m"),
                ("Dist. to Main Roads", f"{rs.get('dist_main_roads', np.nan):,.0f} m"),
                ("Dist. to Public Transport", f"{rs.get('dist_public_transport', np.nan):,.0f} m"),
                ("Dist. to Schools / Hospitals / Parks", f"{rs.get('dist_schools', np.nan):,.0f} / {rs.get('dist_hospitals', np.nan):,.0f} / {rs.get('dist_parks', np.nan):,.0f} m"),
                ("Commercial Density (500 m)", f"{rs.get('commercial_density_500m', np.nan):.4f}"),
            ]
            st.dataframe(pd.DataFrame(rows, columns=["Spatial Layer", "Value"]), width="stretch", hide_index=True)

        export_df = pd.DataFrame(
            [
                {
                    "latitude": clat,
                    "longitude": clon,
                    "district": sample["district"],
                    "area_m2": parcel_params["area_m2"],
                    "imar_durumu": parcel_params["imar_durumu"],
                    "tapu_durumu": parcel_params["tapu_durumu"],
                    "pred_tl_m2": res["pred_tl_m2"],
                    "pred_total_tl": res["pred_total_tl"],
                    "p10_cqr_tl": res["p10_cqr_tl"],
                    "p50_tl": res["p50_tl"],
                    "p90_cqr_tl": res["p90_cqr_tl"],
                    "cqr_ratio": res["cqr_ratio"],
                    "price_index": res["price_index"],
                    "ood_dist": res["ood_dist"],
                    "ood_tier": res["ood_tier"],
                    "zoning_premium_ratio": res["zoning_premium_ratio"],
                }
            ]
        )
        render_download_buttons(export_df, prefix="rexgeo_v2_point_valuation", suffix="(Point)")


# =============================================================================
# Page 3 — Fair-Price Check (±15% + 80% CQR + Local SHAP)
# =============================================================================
def page_fair_price_check(sampler: eng.RasterSamplerV2, use_online_tiles: bool) -> None:
    render_page_header(
        "Fair-Price Check (±15% & 80% CQR)",
        "Benchmark any asking price against the ±15% fair band, calibrated 80% Conformalized Quantile Regression interval, and local TreeSHAP attribution.",
    )

    listings_df = get_active_enriched_listings()
    model = st.session_state["active_model"]
    cqr = st.session_state["active_cqr"]
    meta = st.session_state["active_metadata"]
    ref_params = get_reference_parcel_params()

    mode = st.radio(
        "Evaluation Mode",
        ["Select Anonymized Listing (L001–L302)", "Custom Parcel & Asking Price"],
        horizontal=True,
    )

    X_row = None
    asking_unit = 0.0
    asking_total = 0.0
    area_m2 = float(ref_params["area_m2"])
    parcel_meta: Dict[str, Any] = {}

    if mode.startswith("Select"):
        opts = [
            f"{r['listing_id']} — {r.get('ilce', '')} | {r.get('imar_durumu', '')} | "
            f"{r['area_m2']:,.0f} m² | Asking: {r['unit_tl_m2']:,.0f} TL/m²"
            for _, r in listings_df.iterrows()
        ]
        default_idx = 0
        sel_lid = st.session_state.get("selected_listing_id")
        if sel_lid is not None:
            matches = listings_df.index[listings_df["listing_id"] == sel_lid].tolist()
            if matches:
                default_idx = matches[0]
        sel_idx = st.selectbox(
            "Select Listing",
            range(len(opts)),
            index=default_idx,
            format_func=lambda i: opts[i],
        )
        rec = listings_df.iloc[sel_idx]
        rec_lid = str(rec["listing_id"])
        rec_pt = (float(rec["latitude"]), float(rec["longitude"]))
        st.session_state["selected_listing_id"] = rec_lid
        st.session_state["clicked_point_v2"] = rec_pt
        st.session_state["fp_custom_coords_v2"] = rec_pt
        st.session_state["wi_map_point"] = rec_pt

        X_row = eng.prepare_features_df_v2(listings_df.iloc[[sel_idx]], meta)
        area_m2 = float(rec["area_m2"])
        asking_unit = float(rec["unit_tl_m2"])
        asking_total = float(rec["price_tl"])
        parcel_meta = {
            "listing_id": rec_lid,
            "district": rec.get("ilce", ""),
            "latitude": rec_pt[0],
            "longitude": rec_pt[1],
            "imar_durumu": rec.get("imar_durumu", ""),
            "tapu_durumu": rec.get("tapu_durumu", ""),
        }
    else:
        left, right = st.columns([1.2, 1.0], gap="medium")
        clat, clon = st.session_state["fp_custom_coords_v2"]
        with left:
            fp_dist = sampler.lookup_district(clat, clon)
            m = eng.build_yalova_map_v2(
                center=(clat, clon),
                zoom=11,
                use_online_tiles=use_online_tiles,
                map_geometries=get_map_geometries(),
                selected_point=(clat, clon),
                selected_point_tooltip=f"Custom Parcel ({clat:.5f}, {clon:.5f})",
                active_districts=[fp_dist]
                if fp_dist not in ("Outside Land Mask", "Outside Bounds")
                else None,
                show_layer_control=True,
                layer_control_collapsed=True,
                show_minimap=True,
                minimap_minimized=True,
                show_legend=False,
            )
            out = st_folium(
                m,
                height=350,
                key="v2_fp_map",
                returned_objects=["last_clicked", "last_object_clicked"],
                use_container_width=True,
            )
            npt = extract_map_click_v2(out, "v2_fp_map")
            if npt is not None and (abs(npt[0] - clat) > 1e-6 or abs(npt[1] - clon) > 1e-6):
                sync_selected_point(npt[0], npt[1], None)
                st.rerun()
        with right:
            r1, r2 = st.columns(2)
            lat_in = r1.number_input("Latitude", value=float(clat), format="%.5f")
            lon_in = r2.number_input("Longitude", value=float(clon), format="%.5f")
            area_m2 = st.number_input(
                "Area (m²)",
                min_value=20.0,
                max_value=200000.0,
                value=float(ref_params["area_m2"]),
                step=25.0,
            )
            imar_idx = (
                eng.IMAR_OPTIONS.index(ref_params["imar_durumu"])
                if ref_params["imar_durumu"] in eng.IMAR_OPTIONS
                else 0
            )
            imar_in = st.selectbox("Zoning (İmar)", eng.IMAR_OPTIONS, index=imar_idx)
            tapu_idx = (
                eng.TAPU_OPTIONS.index(ref_params["tapu_durumu"])
                if ref_params["tapu_durumu"] in eng.TAPU_OPTIONS
                else 0
            )
            tapu_in = st.selectbox("Title Deed (Tapu)", eng.TAPU_OPTIONS, index=tapu_idx)
            r3, r4 = st.columns(2)
            emsal_in = r3.text_input("FAR / Emsal", value=str(ref_params["kaks_emsal"]))
            gabari_in = r4.text_input("Gabari (m)", value=str(ref_params["gabari"]))
            asking_total = st.number_input(
                "Asking Price (Total TL)",
                min_value=50_000.0,
                max_value=500_000_000.0,
                value=5_000_000.0,
                step=100_000.0,
            )
            asking_unit = asking_total / max(area_m2, 1.0)

        sample = sampler.sample_point_offline(lat_in, lon_in)
        if not sample["valid"]:
            st.warning(sample["reason"])
            return
        X_row = eng.build_feature_row_v2(
            sample,
            {
                "area_m2": area_m2,
                "imar_durumu": imar_in,
                "tapu_durumu": tapu_in,
                "kaks_emsal": emsal_in,
                "gabari": gabari_in,
            },
            meta,
        )
        parcel_meta = {
            "listing_id": "CUSTOM",
            "district": sample["district"],
            "latitude": lat_in,
            "longitude": lon_in,
            "imar_durumu": imar_in,
            "tapu_durumu": tapu_in,
        }

    res = eng.predict_parcel_full(
        X_row, area_m2=area_m2, model=model, cqr_bundle=cqr, metadata=meta
    )
    diff_pct = ((asking_unit - res["pred_tl_m2"]) / max(res["pred_tl_m2"], 1.0)) * 100.0
    fp_class = eng.classify_fair_price(diff_pct)
    cqr_stat = eng.classify_cqr_status(asking_unit, res["p10_cqr_tl"], res["p90_cqr_tl"])

    st.divider()
    st.markdown(
        fair_price_pill(fp_class)
        + cqr_status_pill(cqr_stat)
        + ood_tier_pill(res["ood_tier"], res["ood_dist"]),
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Asking Price", f"{asking_unit:,.0f} TL/m²", f"Total: {asking_total:,.0f} TL", delta_color="off")
    k2.metric("Predicted Fair Value", f"{res['pred_tl_m2']:,.0f} TL/m²", f"Diff: {diff_pct:+.1f}%", delta_color="inverse")
    k3.metric("±15% Fair Band", f"{res['pred_tl_m2']*0.85:,.0f} – {res['pred_tl_m2']*1.15:,.0f}")
    k4.metric("80% CQR Band", f"{res['p10_cqr_tl']:,.0f} – {res['p90_cqr_tl']:,.0f}", f"Ratio: {res['cqr_ratio']:.2f}×", delta_color="off")

    with st.container(border=True):
        fig_bullet = plot_cqr_bullet_chart(
            asking_unit, res["pred_tl_m2"], res["p10_cqr_tl"], res["p90_cqr_tl"]
        )
        st.pyplot(fig_bullet, width="stretch")
        plt.close(fig_bullet)

    sc1, sc2 = st.columns([1.35, 1.0], gap="medium")
    with sc1:
        with st.container(border=True):
            fig_shap = plot_local_shap_bars(
                res["shap_drivers"],
                top_n=10,
                title="Local TreeSHAP Diverging Driver Chart",
            )
            st.pyplot(fig_shap, width="stretch")
            plt.close(fig_shap)
            st.caption(SHAP_NON_CAUSAL_NOTE)
    with sc2:
        with st.container(border=True):
            st.markdown("**Top Positive Drivers**")
            if res["shap_top_positive"]:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {"Feature": d["label"], "Value": d["value"], "Impact": f"{d['pct_impact']:+.1f}%"}
                            for d in res["shap_top_positive"][:5]
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )
            st.markdown("**Top Negative Drivers**")
            if res["shap_top_negative"]:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {"Feature": d["label"], "Value": d["value"], "Impact": f"{d['pct_impact']:+.1f}%"}
                            for d in res["shap_top_negative"][:5]
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )

    rep_df = pd.DataFrame(
        [
            {
                **parcel_meta,
                "area_m2": area_m2,
                "asking_tl_m2": round(asking_unit, 2),
                "asking_total_tl": round(asking_total, 0),
                "pred_tl_m2": res["pred_tl_m2"],
                "p10_cqr_tl": res["p10_cqr_tl"],
                "p90_cqr_tl": res["p90_cqr_tl"],
                "diff_pct": round(diff_pct, 2),
                "fair_price_class": fp_class,
                "cqr_status": cqr_stat,
                "ood_dist": res["ood_dist"],
                "ood_tier": res["ood_tier"],
            }
        ]
    )
    render_download_buttons(rep_df, prefix="rexgeo_v2_fair_price_report", suffix="(Report)")


# =============================================================================
# Page 4 — Search & Filter Parcels
# =============================================================================
def page_search_filter(use_online_tiles: bool) -> None:
    render_page_header(
        "Search & Filter Anonymized Parcels",
        "Rank best-value Yalova listings (L001–L302) by total budget, parcel area, district, zoning, ±15% Fair-Price class, and 80% CQR status.",
    )

    df = get_active_enriched_listings()
    ilce_all = sorted(df["ilce"].dropna().unique().tolist())
    imar_all = sorted(df["imar_durumu"].dropna().unique().tolist())
    fp_all = ["Underpriced (< -15%)", "Fair (-15% to +15%)", "Overpriced (> +15%)"]
    cqr_all = [
        "Below P10 (Strong Bargain Signal)",
        "Inside 80% CQR Band",
        "Above P90 (Premium / Outlier Price)",
    ]

    with st.container(border=True):
        f1, f2 = st.columns(2)
        budget_rng = f1.slider(
            "Total Budget (TL)",
            0.0,
            float(df["price_tl"].max()),
            (float(df["price_tl"].min()), float(df["price_tl"].max())),
            step=250_000.0,
            format="%.0f",
        )
        area_rng = f2.slider(
            "Parcel Area (m²)",
            0.0,
            float(df["area_m2"].max()),
            (float(df["area_m2"].min()), float(df["area_m2"].max())),
            step=50.0,
            format="%.0f",
        )

        f3, f4, f5, f6 = st.columns(4)
        sel_ilce = f3.multiselect("District", ilce_all, default=ilce_all)
        sel_imar = f4.multiselect("Zoning (İmar)", imar_all, default=imar_all)
        sel_fp = f5.multiselect("Fair-Price (±15%)", fp_all, default=fp_all)
        sel_cqr = f6.multiselect("80% CQR Status", cqr_all, default=cqr_all)

    filt = (
        df[
            df["price_tl"].between(budget_rng[0], budget_rng[1])
            & df["area_m2"].between(area_rng[0], area_rng[1])
            & df["ilce"].isin(sel_ilce)
            & df["imar_durumu"].isin(sel_imar)
            & df["fair_price_class"].isin(sel_fp)
            & df["cqr_status"].isin(sel_cqr)
        ]
        .sort_values("diff_pct", ascending=True)
        .reset_index(drop=True)
    )

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Matching Listings", f"{len(filt)} / {len(df)}")
    s2.metric("Underpriced (< −15%)", int((filt["fair_price_class"] == "Underpriced (< -15%)").sum()))
    s3.metric("Below CQR P10", int((filt["cqr_status"] == "Below P10 (Strong Bargain Signal)").sum()))
    s4.metric("Best Value (Min Diff %)", f"{filt['diff_pct'].min():+.1f}%" if len(filt) else "—")

    if filt.empty:
        st.warning("No anonymized listings match the selected filters.")
        return

    center = (float(filt["latitude"].mean()), float(filt["longitude"].mean()))
    active_dists = sel_ilce if 0 < len(sel_ilce) < len(ilce_all) else None
    m = eng.build_yalova_map_v2(
        center=center,
        zoom=11,
        use_online_tiles=use_online_tiles,
        map_geometries=get_map_geometries(),
        listings_df=filt,
        show_listings=True,
        show_districts=True,
        active_districts=active_dists,
        show_layer_control=True,
        layer_control_collapsed=True,
        show_minimap=True,
        show_legend=True,
    )
    st_folium(
        m,
        height=440,
        key="v2_search_map",
        returned_objects=[],
        use_container_width=True,
    )

    cols = [
        "listing_id",
        "ilce",
        "imar_durumu",
        "tapu_durumu",
        "area_m2",
        "price_tl",
        "unit_tl_m2",
        "pred_tl_m2",
        "p10_cqr_tl",
        "p90_cqr_tl",
        "cqr_ratio",
        "price_index",
        "diff_pct",
        "fair_price_class",
        "cqr_status",
        "ood_tier",
        "latitude",
        "longitude",
    ]
    cols = [c for c in cols if c in filt.columns]
    st.subheader("Best-Value Ranked Parcels (Lowest Diff % First)")
    st.dataframe(filt[cols], width="stretch", hide_index=True, height=340)
    render_download_buttons(filt[cols], prefix="rexgeo_v2_filtered_listings", suffix="(Filtered)")


# =============================================================================
# Page 5 — What-If Scenario Simulator
# =============================================================================
def page_what_if(sampler: eng.RasterSamplerV2, use_online_tiles: bool) -> None:
    render_page_header(
        "What-If Scenario Simulator",
        "Test hypothetical zoning transitions, title deed upgrades, parcel area adjustments, transit/park proximity shocks, and urban growth offline.",
    )
    st.info(WHATIF_NON_CAUSAL_NOTE)

    listings_df = get_active_enriched_listings()
    model = st.session_state["active_model"]
    cqr = st.session_state["active_cqr"]
    meta = st.session_state["active_metadata"]
    ref_params = get_reference_parcel_params()

    src_mode = st.radio(
        "Base Parcel Source",
        ["Anonymized Listing (L001–L302)", "Custom Map Point"],
        horizontal=True,
    )

    if src_mode.startswith("Anonymized"):
        opts = [
            f"{r['listing_id']} — {r.get('ilce', '')} | {r.get('imar_durumu', '')} | {r['area_m2']:,.0f} m²"
            for _, r in listings_df.iterrows()
        ]
        default_idx = 0
        sel_lid = st.session_state.get("selected_listing_id")
        if sel_lid is not None:
            matches = listings_df.index[listings_df["listing_id"] == sel_lid].tolist()
            if matches:
                default_idx = matches[0]
        sel_idx = st.selectbox(
            "Base Listing",
            range(len(opts)),
            index=default_idx,
            format_func=lambda i: opts[i],
        )
        rec = listings_df.iloc[sel_idx]
        base_lat = float(rec["latitude"])
        base_lon = float(rec["longitude"])
        base_id = str(rec["listing_id"])
        st.session_state["selected_listing_id"] = base_id
        sample = sampler.sample_point_offline(base_lat, base_lon)
        base_raw = dict(sample["raw_spatial"])
        for raw_k in eng.RAW_SPATIAL_KEY_MAP:
            if not np.isfinite(float(base_raw.get(raw_k, np.nan))) and raw_k in rec and pd.notna(rec[raw_k]):
                base_raw[raw_k] = float(rec[raw_k])
        base_params = {
            "area_m2": float(rec["area_m2"]),
            "imar_durumu": str(rec.get("imar_durumu", "Konut")),
            "tapu_durumu": str(rec.get("tapu_durumu", "Müstakil Tapulu")),
            "kaks_emsal": rec.get("kaks_emsal_num", np.nan) if pd.notna(rec.get("kaks_emsal_num", np.nan)) else "Belirtilmemiş",
            "gabari": rec.get("gabari_num", np.nan) if pd.notna(rec.get("gabari_num", np.nan)) else "Belirtilmemiş",
        }
    else:
        base_lat, base_lon = st.session_state["wi_map_point"]
        base_id = "MAP_POINT"
        sample = sampler.sample_point_offline(base_lat, base_lon)
        if not sample["valid"]:
            st.warning(sample["reason"])
            base_raw = {k: np.nan for k in eng.RAW_SPATIAL_KEY_MAP}
        else:
            base_raw = dict(sample["raw_spatial"])
        base_params = dict(ref_params)

    st.subheader("1. Configure Scenario Levers")
    with st.container(border=True):
        l1, l2, l3, l4, l5 = st.columns(5)
        cur_imar_idx = (
            eng.IMAR_OPTIONS.index(base_params["imar_durumu"])
            if base_params["imar_durumu"] in eng.IMAR_OPTIONS
            else 0
        )
        new_imar = l1.selectbox("Target Zoning", eng.IMAR_OPTIONS, index=cur_imar_idx)
        cur_tapu_idx = (
            eng.TAPU_OPTIONS.index(base_params["tapu_durumu"])
            if base_params["tapu_durumu"] in eng.TAPU_OPTIONS
            else 0
        )
        new_tapu = l2.selectbox("Target Title Deed", eng.TAPU_OPTIONS, index=cur_tapu_idx)
        new_area = l3.number_input(
            "Target Area (m²)",
            min_value=20.0,
            max_value=200000.0,
            value=float(base_params["area_m2"]),
            step=25.0,
        )
        emsal_default = (
            str(base_params["kaks_emsal"])
            if not (
                isinstance(base_params["kaks_emsal"], float)
                and not np.isfinite(base_params["kaks_emsal"])
            )
            else "Belirtilmemiş"
        )
        gabari_default = (
            str(base_params["gabari"])
            if not (
                isinstance(base_params["gabari"], float)
                and not np.isfinite(base_params["gabari"])
            )
            else "Belirtilmemiş"
        )
        emsal_str = l4.text_input("Target FAR / Emsal", value=emsal_default)
        gabari_str = l5.text_input("Target Gabari (m)", value=gabari_default)

    with st.expander("Infrastructure Proximity & Urban Development Shocks", expanded=False):
        s1, s2, s3 = st.columns(3)
        old_pt = float(base_raw.get("dist_public_transport", 1000.0))
        old_pk = float(base_raw.get("dist_parks", 1000.0))
        old_rd = float(base_raw.get("dist_main_roads", 500.0))
        t_pt = s1.slider("Public Transport Dist. (m)", 0, max(5000, int(old_pt) + 500) if np.isfinite(old_pt) else 5000, int(max(0, old_pt)) if np.isfinite(old_pt) else 1000, 50)
        t_pk = s2.slider("Park Dist. (m)", 0, max(5000, int(old_pk) + 500) if np.isfinite(old_pk) else 5000, int(max(0, old_pk)) if np.isfinite(old_pk) else 1000, 50)
        t_rd = s3.slider("Main Road Dist. (m)", 0, max(5000, int(old_rd) + 500) if np.isfinite(old_rd) else 5000, int(max(0, old_rd)) if np.isfinite(old_rd) else 500, 25)

        u1, u2 = st.columns(2)
        old_bp = float(base_raw.get("builtup_prob2026", 0.5))
        new_bp = u1.slider("2026 Built-up Probability", 0.0, 1.0, float(np.clip(old_bp, 0.0, 1.0)) if np.isfinite(old_bp) else 0.5, 0.02)
        viirs_mult = u2.slider("VIIRS Nighttime Lights Multiplier", 0.5, 3.0, 1.0, 0.1)

    p1, p2 = st.columns([2.2, 1.0])
    click_action = p1.radio(
        "Optional Map Click Action:",
        ["🚌 New Transport Station", "🌳 New Park", "🛣️ New Main Road"]
        + (["📍 Move Base Point"] if not src_mode.startswith("Anonymized") else []),
        horizontal=True,
    )
    if p2.button("Clear Facility Pins", width="stretch"):
        st.session_state["wi_transport_pin"] = None
        st.session_state["wi_park_pin"] = None
        st.session_state["wi_road_pin"] = None
        st.rerun()

    extra_pins: List[Dict[str, Any]] = []
    for pin_key, col, label_pin in [
        ("wi_transport_pin", "#0D9488", "Hypothetical Public Transport"),
        ("wi_park_pin", "#10B981", "Hypothetical Park"),
        ("wi_road_pin", "#F59E0B", "Hypothetical Main Road"),
    ]:
        pin = st.session_state.get(pin_key)
        if pin is not None:
            extra_pins.append(
                {
                    "lat": float(pin[0]),
                    "lon": float(pin[1]),
                    "color": col,
                    "tooltip": label_pin,
                    "line_from": (base_lat, base_lon),
                }
            )

    wi_dist = sample.get("district")
    m = eng.build_yalova_map_v2(
        center=(base_lat, base_lon),
        zoom=13,
        use_online_tiles=use_online_tiles,
        map_geometries=get_map_geometries(),
        show_districts=True,
        selected_point=(base_lat, base_lon),
        selected_point_tooltip=f"Base Parcel: {base_id}",
        active_districts=[wi_dist]
        if wi_dist and wi_dist not in ("Outside Land Mask", "Outside Bounds")
        else None,
        extra_markers=extra_pins,
        show_layer_control=True,
        layer_control_collapsed=True,
        show_minimap=True,
        minimap_minimized=True,
        show_legend=False,
    )

    map_col, res_col = st.columns([1.22, 1.25], gap="medium")
    with map_col:
        map_out = st_folium(
            m,
            height=430,
            key="v2_whatif_map",
            returned_objects=["last_clicked", "last_object_clicked"],
            use_container_width=True,
        )
        npt = extract_map_click_v2(map_out, "v2_whatif_map")
        if npt is not None:
            if "Transport" in click_action and st.session_state["wi_transport_pin"] != npt:
                st.session_state["wi_transport_pin"] = npt
                st.rerun()
            elif "Park" in click_action and st.session_state["wi_park_pin"] != npt:
                st.session_state["wi_park_pin"] = npt
                st.rerun()
            elif "Road" in click_action and st.session_state["wi_road_pin"] != npt:
                st.session_state["wi_road_pin"] = npt
                st.rerun()
            elif "Move Base" in click_action and st.session_state["wi_map_point"] != npt:
                sync_selected_point(npt[0], npt[1], None)
                st.rerun()

    if not src_mode.startswith("Anonymized") and not sample["valid"]:
        with res_col:
            st.warning("Click a valid land point inside Yalova to run simulation.")
        return

    sim = eng.run_what_if_v2(
        base_lat=base_lat,
        base_lon=base_lon,
        base_raw_spatial=base_raw,
        base_params=base_params,
        model=model,
        cqr_bundle=cqr,
        metadata=meta,
        new_imar_durumu=new_imar,
        new_tapu_durumu=new_tapu,
        new_area_m2=new_area,
        new_kaks_emsal=emsal_str,
        new_gabari=gabari_str,
        new_transport_latlon=st.session_state["wi_transport_pin"],
        new_park_latlon=st.session_state["wi_park_pin"],
        new_road_latlon=st.session_state["wi_road_pin"],
        target_dist_public_transport=float(t_pt) if st.session_state["wi_transport_pin"] is None and np.isfinite(old_pt) and abs(t_pt - old_pt) > 2 else None,
        target_dist_parks=float(t_pk) if st.session_state["wi_park_pin"] is None and np.isfinite(old_pk) and abs(t_pk - old_pk) > 2 else None,
        target_dist_main_roads=float(t_rd) if st.session_state["wi_road_pin"] is None and np.isfinite(old_rd) and abs(t_rd - old_rd) > 2 else None,
        new_builtup_prob2026=float(new_bp) if np.isfinite(old_bp) and abs(new_bp - old_bp) > 0.01 else None,
        viirs_multiplier=float(viirs_mult) if abs(viirs_mult - 1.0) > 0.05 else None,
    )

    with res_col:
        st.subheader("2. Baseline vs Scenario Impact")
        b = sim["baseline"]
        sc = sim["scenario"]
        r1, r2, r3 = st.columns(3)
        r1.metric("Baseline", f"{b['pred_tl_m2']:,.0f} TL/m²", f"Total: {b['pred_total_tl']:,.0f} TL", delta_color="off")
        r2.metric("Scenario", f"{sc['pred_tl_m2']:,.0f} TL/m²", f"{sim['delta_tl_m2']:+,.0f} TL/m² ({sim['pct_change']:+.1f}%)")
        r3.metric("Δ Total Value", f"{sim['delta_total_tl']:+,.0f} TL", f"OOD Δ: {sim['delta_ood_dist']:+.3f}", delta_color="off")

        st.caption(
            f"**CQR 80% Shift:** `[{b['p10_cqr_tl']:,.0f} – {b['p90_cqr_tl']:,.0f}]` → "
            f"`[{sc['p10_cqr_tl']:,.0f} – {sc['p90_cqr_tl']:,.0f}]` TL/m²  \n"
            f"**OOD Tier:** `{b['ood_tier']}` → `{sc['ood_tier']}`"
        )
        if sim["changes"]:
            st.markdown("**Active Changes:** " + " · ".join(sim["changes"]))

        with st.container(border=True):
            fig_sh = plot_shap_shift_bars(sim["shap_shifts"], top_n=7)
            st.pyplot(fig_sh, width="stretch")
            plt.close(fig_sh)
            st.caption(SHAP_NON_CAUSAL_NOTE)

    out_df = pd.DataFrame(
        [
            {
                "base_id": base_id,
                "latitude": base_lat,
                "longitude": base_lon,
                "baseline_tl_m2": b["pred_tl_m2"],
                "scenario_tl_m2": sc["pred_tl_m2"],
                "delta_tl_m2": sim["delta_tl_m2"],
                "pct_change": sim["pct_change"],
                "baseline_total_tl": b["pred_total_tl"],
                "scenario_total_tl": sc["pred_total_tl"],
                "delta_total_tl": sim["delta_total_tl"],
                "baseline_p10_tl": b["p10_cqr_tl"],
                "baseline_p90_tl": b["p90_cqr_tl"],
                "scenario_p10_tl": sc["p10_cqr_tl"],
                "scenario_p90_tl": sc["p90_cqr_tl"],
                "changes": "; ".join(sim["changes"]),
            }
        ]
    )
    render_download_buttons(out_df, prefix="rexgeo_v2_whatif_scenario", suffix="(Scenario)")


# =============================================================================
# Page 6 — 30 m Spatial Maps & District Analytics
# =============================================================================
def page_spatial_maps(use_online_tiles: bool) -> None:
    render_page_header(
        "30 m Spatial Maps & District Analytics",
        "Interactive WGS84 overlays of all 5 production 30 m surfaces (Price, Relative Index Median=100, CQR uncertainty, OOD domain, Zoning Premium) plus per-district zonal stats.",
    )

    c1, c2, c3, c4 = st.columns([1.8, 0.9, 0.9, 0.9])
    layer_key = c1.selectbox(
        "30 m Surface Layer",
        options=list(eng.OVERLAY_LAYER_OPTIONS.keys()),
        format_func=lambda k: eng.OVERLAY_LAYER_OPTIONS[k],
        index=0,
    )
    opacity = c2.slider("Opacity", 0.15, 1.0, 0.72, 0.05)
    show_dist = c3.checkbox("District Outlines", value=True)
    show_pts = c4.checkbox("Show L001–L302", value=False)

    overlay = get_cached_overlay(layer_key)
    render_overlay_legend(overlay)

    m = eng.build_yalova_map_v2(
        center=eng.YALOVA_CENTER,
        zoom=11,
        use_online_tiles=use_online_tiles,
        map_geometries=get_map_geometries(),
        listings_df=get_active_enriched_listings() if show_pts else None,
        show_listings=show_pts,
        show_districts=show_dist,
        overlay_info=overlay,
        overlay_opacity=opacity,
        show_layer_control=True,
        layer_control_collapsed=False,
        show_minimap=True,
        show_legend=True,
    )

    st_folium(
        m,
        height=540,
        key="v2_spatial_maps_view",
        returned_objects=[],
        use_container_width=True,
    )

    st.divider()
    st.subheader("Per-District Zonal Statistics (876,495 Valid 30 m Pixels)")
    diag = get_diagnostics_tables()
    zonal_df = diag["district_zonal_stats"]
    st.dataframe(zonal_df, width="stretch", hide_index=True)
    st.download_button(
        label="⬇️ Download district_zonal_stats_v2.csv",
        data=eng.df_to_csv_bytes(zonal_df),
        file_name="district_zonal_stats_v2.csv",
        mime="text/csv",
    )

    sub_z = zonal_df[zonal_df["district"] != "All Yalova"].copy()
    with st.container(border=True):
        fig, ax = plt.subplots(figsize=(8.2, 3.1))
        x = np.arange(len(sub_z))
        w = 0.36
        ax.bar(x - w / 2, sub_z["pred_median_tl"], width=w, color="#0B192C", label="Konut Median (TL/m²)")
        ax.bar(x + w / 2, sub_z["tarla_median_tl"], width=w, color="#0D9488", label="Tarla Median (TL/m²)")
        ax.set_xticks(x)
        ax.set_xticklabels(sub_z["district"].tolist())
        ax.set_ylabel("Median Predicted Price (TL/m²)")
        ax.set_title("Per-District Median Konut vs Tarla Counterfactual (575 m² Müstakil)", fontsize=10.3, fontweight="bold", pad=10)
        ax.grid(axis="y", linestyle=":", alpha=0.7, color="#CBD5E1")
        ax.legend(fontsize=8.4, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")
        _style_mpl_light(fig, ax)
        plt.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    st.divider()
    st.subheader("Publication 300-DPI Cartographic Figures")
    cols_fig = st.columns(2, gap="medium")
    for idx, (title, fname) in enumerate(eng.PUBLICATION_MAP_FIGURES):
        fpath = os.path.join(eng.OUT_FIGURES_V2_DIR, fname)
        with cols_fig[idx % 2]:
            if os.path.isfile(fpath):
                with st.container(border=True):
                    st.image(fpath, caption=title, width="stretch")
                    with open(fpath, "rb") as fh:
                        st.download_button(
                            label=f"⬇️ {fname}",
                            data=fh.read(),
                            file_name=fname,
                            mime="image/png",
                            key=f"dl_map_fig_{idx}",
                        )


# =============================================================================
# Page 7 — Diagnostics & v1 vs v2 Benchmarks
# =============================================================================
def page_diagnostics() -> None:
    render_page_header(
        "Model Diagnostics & v1 vs v2 Benchmarks",
        "Real local Spatial CV multi-protocol results (P1–P4), residual Moran's I reduction, Leave-One-District-Out (LODO) evaluation, and Global TreeSHAP importance.",
    )

    diag = get_diagnostics_tables()
    p3 = diag["phase3_sanity"]
    comp_rows = p3["check1_linear_scale_oof_metrics"]["comparison_table"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Spatial CV R² (log)", "0.7740", "+0.1475 vs v1.0.0 (0.6265)")
    k2.metric("Spatial CV R² (TL/m²)", "0.5387", "+0.1985 vs v1.0.0 (0.3402)")
    k3.metric("MAE (TL/m²)", "3,058", "−568 TL/m² vs v1.0.0 (3,626)", delta_color="inverse")
    k4.metric("Residual Moran's I", "0.1896", "−72.5% vs raw (0.6887)", delta_color="inverse")

    st.subheader("1. Apples-to-Apples v1.0.0 vs v2.0.0 Comparison (n = 302)")
    st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

    st.subheader("2. Multi-Protocol Spatial CV Benchmark (P1 / P2 / P3 / P4)")
    mc = diag["model_comparison"]
    show_mc_cols = [
        c
        for c in [
            "Model",
            "P1_R2_log",
            "P1_RMSE_log",
            "P1_R2_TL",
            "P1_RMSE_TL",
            "P1_MAE_TL",
            "P1_MAPE_pct",
            "P2_R2_log",
            "P3_R2_log",
            "P4_R2_log",
            "Residual_Moran_I",
        ]
        if c in mc.columns
    ]
    st.dataframe(mc[show_mc_cols], width="stretch", hide_index=True, height=340)

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.subheader("3. Residual Moran's I Reduction")
        mor = diag["residual_moran"].sort_values("Moran_I", ascending=True)
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(6.4, 4.0))
            colors = [
                "#EF4444" if "Raw" in m else ("#0D9488" if m == "CatBoost_Default" else "#0B192C")
                for m in mor["Model"]
            ]
            ax.barh(mor["Model"], mor["Moran_I"], color=colors, height=0.60)
            ax.set_xlabel("Global Moran's I (k-NN spatial autocorrelation)")
            ax.set_title("Residual Spatial Autocorrelation (Lower = Better)", fontsize=10.2, fontweight="bold", pad=10)
            ax.grid(axis="x", linestyle=":", alpha=0.7, color="#CBD5E1")
            _style_mpl_light(fig, ax)
            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    with c2:
        st.subheader("4. LODO Per-District Performance")
        lodo = diag["lodo_district"]
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(6.4, 4.0))
            colors = [
                "#10B981" if v >= 0.65 else ("#F59E0B" if v >= 0.4 else "#EF4444")
                for v in lodo["R2_log"]
            ]
            ax.bar(lodo["District"], lodo["R2_log"], color=colors, width=0.56)
            for i, row in lodo.iterrows():
                ax.text(
                    i,
                    row["R2_log"] + 0.02,
                    f"{row['R2_log']:.2f}\n(n={int(row['n'])})",
                    ha="center",
                    fontsize=7.8,
                    color="#0F172A",
                    fontweight="bold",
                )
            ax.set_ylim(0, 1.04)
            ax.set_ylabel("LODO R² (log scale)")
            ax.set_title("Leave-One-District-Out Generalization", fontsize=10.2, fontweight="bold", pad=10)
            ax.grid(axis="y", linestyle=":", alpha=0.7, color="#CBD5E1")
            _style_mpl_light(fig, ax)
            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    st.subheader("5. Global TreeSHAP Feature Importance (Top 15)")
    sh = diag["shap_importance"].head(15).copy()
    sh["label"] = sh["feature"].map(lambda k: eng.FEATURE_LABELS.get(k, k))
    with st.container(border=True):
        fig, ax = plt.subplots(figsize=(8.2, 4.2))
        sub_sh = sh.iloc[::-1]
        ax.barh(sub_sh["label"], sub_sh["pct_share"], color="#0D9488", height=0.60)
        for i, v in enumerate(sub_sh["pct_share"]):
            ax.text(v + 0.22, i, f"{v:.1f}%", va="center", fontsize=8.0, color="#0F172A", fontweight="bold")
        ax.set_xlabel("Share of Mean |TreeSHAP| Attribution (%)")
        ax.set_title("Global Feature Importance — CatBoost v2.0.0 (26 Selected Features)", fontsize=10.3, fontweight="bold", pad=10)
        ax.grid(axis="x", linestyle=":", alpha=0.7, color="#CBD5E1")
        _style_mpl_light(fig, ax)
        plt.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.caption(SHAP_NON_CAUSAL_NOTE)

    with st.expander("View Publication Diagnostic Figures (300 DPI)", expanded=False):
        fcols = st.columns(2, gap="medium")
        for idx, (title, fname) in enumerate(eng.PUBLICATION_DIAGNOSTIC_FIGURES):
            fpath = os.path.join(eng.OUT_FIGURES_V2_DIR, fname)
            if os.path.isfile(fpath):
                with fcols[idx % 2]:
                    st.image(fpath, caption=title, width="stretch")


# =============================================================================
# Page 8 — Upload & Retrain (Candidate Model Staging View)
# =============================================================================
def page_upload_retrain(sampler: eng.RasterSamplerV2) -> None:
    render_page_header(
        "Upload & Retrain (Candidate Staging)",
        "Validate new parcel records (.csv or .geojson), automatically strip private listing identifiers and seller metadata, sample all 17 local 30 m rasters offline, and benchmark a staged CatBoost candidate before activating it in session. Frozen models/v2/ artifacts on disk are never modified.",
    )

    if os.path.isfile(eng.TEMPLATE_PATH):
        with open(eng.TEMPLATE_PATH, "rb") as fh:
            st.download_button(
                label="📄 Download template_upload.csv",
                data=fh.read(),
                file_name="template_upload.csv",
                mime="text/csv",
            )

    with st.container(border=True):
        uploaded = st.file_uploader(
            "Upload parcel file (.csv or .geojson)", type=["csv", "geojson", "json"]
        )
        merge_base = st.checkbox(
            "Merge uploaded records with the 302 baseline anonymized listings (recommended)",
            value=True,
        )

    if uploaded is not None:
        parsed_df, errors, warnings_list = eng.parse_uploaded_file_v2(
            uploaded.getvalue(), uploaded.name
        )
        for w in warnings_list:
            st.warning(w)
        if errors:
            for e in errors:
                st.error(e)
            return

        st.success(f"Validated **{len(parsed_df)}** parcel row(s) from `{uploaded.name}`.")
        st.dataframe(parsed_df.head(15), width="stretch", hide_index=True)

        if st.button(
            "Benchmark Candidate Model (5-Fold Spatial CV)",
            type="primary",
            key="ur_benchmark_btn",
        ):
            with st.spinner("Sampling 17 local 30 m rasters & benchmarking candidate model..."):
                try:
                    _, _, base_meta, _ = get_v2_model_bundle()
                    base_df = get_base_listings_v2()
                    res = eng.retrain_v2_offline_spatial_cv(
                        uploaded_df=parsed_df,
                        base_df=base_df,
                        sampler=sampler,
                        baseline_metadata=base_meta,
                        merge_with_baseline=merge_base,
                        version_tag="v2.1.0-session",
                    )
                    st.session_state["staged_retrain"] = {
                        **res,
                        "model_bytes": eng.export_session_model_bytes(res["model"]),
                    }
                    st.success(
                        f"Candidate model `{res['version_tag']}` benchmarked and staged "
                        f"({res['timestamp_utc'][:19]} UTC). Review the metrics below before activating."
                    )
                except Exception as exc:
                    st.error(f"Candidate benchmarking failed: {exc}")

    staged = st.session_state.get("staged_retrain")
    if staged is not None:
        st.divider()
        st.subheader("Staged Candidate Comparison (Before vs After)")
        comp_df = staged["comparison_df"]
        st.dataframe(comp_df, width="stretch", hide_index=True)

        if len(comp_df) >= 2:
            b_r2 = float(comp_df.iloc[0]["Spatial R² (log)"])
            a_r2 = float(comp_df.iloc[1]["Spatial R² (log)"])
            b_mae = float(comp_df.iloc[0]["MAE (TL/m²)"])
            a_mae = float(comp_df.iloc[1]["MAE (TL/m²)"])
            b_n = int(comp_df.iloc[0]["Samples (N)"])
            a_n = int(comp_df.iloc[1]["Samples (N)"])
            d1, d2, d3 = st.columns(3)
            d1.metric("Samples (N)", f"{a_n}", f"{a_n - b_n:+d} vs v2.0.0", delta_color="off")
            d2.metric("Spatial R² (log)", f"{a_r2:.4f}", f"{a_r2 - b_r2:+.4f} vs v2.0.0")
            d3.metric("MAE (TL/m²)", f"{a_mae:,.1f}", f"{a_mae - b_mae:+,.1f} vs v2.0.0", delta_color="inverse")

        act1, act2, act3 = st.columns([1.4, 1.0, 1.2])
        if act1.button(
            "Activate Retrained Model in Session",
            type="primary",
            key="ur_activate_btn",
            width="stretch",
        ):
            st.session_state["active_model"] = staged["model"]
            st.session_state["active_metadata"] = staged["metadata"]
            st.session_state["active_listings_raw"] = staged["combined_df"]
            st.session_state["is_retrained_session"] = True
            st.session_state["_enriched_key_v2"] = None
            st.success(
                f"Activated `{staged['version_tag']}` for this session. "
                "Frozen `models/v2/best_model_v2.joblib` on disk remains untouched."
            )
            st.rerun()

        if act2.button("Discard Candidate", key="ur_discard_btn", width="stretch"):
            st.session_state["staged_retrain"] = None
            st.rerun()

        act3.download_button(
            label="💾 Download Candidate (.joblib)",
            data=staged["model_bytes"],
            file_name="best_model_v2.1.0_session.joblib",
            mime="application/octet-stream",
            width="stretch",
        )


# =============================================================================
# Main Entrypoint
# =============================================================================
def main() -> None:
    init_session_state()
    sampler = get_sampler()
    use_online_tiles = render_sidebar()
    page = render_persistent_chrome()

    if page == "Overview":
        page_overview(sampler, use_online_tiles)
    elif page == "Interactive Map":
        page_interactive_map(sampler, use_online_tiles)
    elif page == "Fair-Price Check":
        page_fair_price_check(sampler, use_online_tiles)
    elif page == "Search & Filter":
        page_search_filter(use_online_tiles)
    elif page == "What-If Simulator":
        page_what_if(sampler, use_online_tiles)
    elif page == "30 m Spatial Maps":
        page_spatial_maps(use_online_tiles)
    elif page == "Diagnostics":
        page_diagnostics()
    elif page == "Upload & Retrain":
        page_upload_retrain(sampler)

    render_footer()


if __name__ == "__main__":
    main()
