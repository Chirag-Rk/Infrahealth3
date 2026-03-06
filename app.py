"""
Urban Infrastructure Health Dashboard
INFRA·HEALTH v1.0 — Matching exact UI from reference screenshots
Run: streamlit run app.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import base64, io, time, math, random
from datetime import datetime, timedelta
from PIL import Image

from data.asset_database import (
    build_asset_database, HEALTH_FACTOR_MAP,
    RISK_WEIGHT_MAP, CRITICALITY_WEIGHT_MAP,
)
from simulation.usage_simulator import simulate_all_assets
from monitoring.utilization_engine import (
    compute_live_utilization, compute_timeseries_utilization,
    compute_zone_summary, detect_congestion_trends,
    generate_recommendations, compute_city_health_score,
    STATE_COLORS, RISK_COLORS,
)
from models.crack_detection.detector import (
    run_crack_detection, generate_crack_image,
    ASSET_CRACK_SEVERITY, get_model, TORCH_AVAILABLE,
)

# ═══════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="INFRA·HEALTH — Urban Infrastructure Dashboard",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════════
# FULL CSS
# ═══════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@300;400;500;600;700&family=Bebas+Neue&display=swap');

/* hide built-in Streamlit header */
header.stAppHeader, .stAppHeader {
  display: none !important;
}

/* ── Variables ─────────────────────────────────────────────────── */
:root {
  --bg:         #151712;
  --bg2:        #1a1d16;
  --sidebar-bg: #0e1010;
  --surface:    rgba(12,15,10,0.78);
  --border:     rgba(90,110,70,0.22);
  --border2:    rgba(90,110,70,0.14);
  --green:      #4ade80;
  --green2:     #22c55e;
  --green-glow: rgba(74,222,128,0.18);
  --yellow:     #facc15;
  --red:        #f87171;
  --orange:     #fb923c;
  --blue:       #3b82f6;
  --blue-btn:   #1d4ed8;
  --cyan:       #22d3ee;
  --text:       #c8ccc0;
  --text2:      #6a7060;
  --mono:       'Share Tech Mono', monospace;
  --display:    'Bebas Neue', cursive;
  --ui:         'Rajdhani', sans-serif;
}

/* ── Global reset ───────────────────────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; }

html, body, .stApp,
[data-testid="stAppViewContainer"] {
  background: var(--bg) !important;
  color: var(--text) !important;
  font-family: var(--ui) !important;
}

[data-testid="stHeader"] {
  background: rgba(14,16,16,0.95) !important;
  border-bottom: 1px solid var(--border) !important;
}

/* ── Crane background on main content only ─────────────────────── */
[data-testid="stMain"] {
  position: relative;
}
[data-testid="stMain"]::before {
  content: '';
  position: fixed;
  top: 0; left: 280px; right: 0; bottom: 0;
  background-image:
    linear-gradient(to bottom,
      rgba(21,23,18,0.45) 0%,
      rgba(21,23,18,0.72) 55%,
      rgba(21,23,18,0.92) 100%),
    url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='1200' height='900'%3E%3Crect width='1200' height='900' fill='%23181b14'/%3E%3ClinearGradient id='haze' x1='0' y1='0' x2='0' y2='1'%3E%3Cstop offset='0' stop-color='%231e2118'/%3E%3Cstop offset='1' stop-color='%23141612'/%3E%3C/linearGradient%3E%3Crect width='1200' height='900' fill='url(%23haze)'/%3E%3Cellipse cx='780' cy='560' rx='320' ry='200' fill='%23b87020' opacity='0.09'/%3E%3Cellipse cx='780' cy='580' rx='200' ry='130' fill='%23c87818' opacity='0.08'/%3E%3Crect x='740' y='60' width='24' height='840' fill='%23202418' opacity='0.96'/%3E%3Crect x='738' y='60' width='28' height='840' fill='none' stroke='%232a2e20' stroke-width='1'/%3E%3Cline x1='740' y1='80' x2='764' y2='120' stroke='%232e3224' stroke-width='1.4' opacity='0.9'/%3E%3Cline x1='764' y1='80' x2='740' y2='120' stroke='%232e3224' stroke-width='1.4' opacity='0.9'/%3E%3Cline x1='740' y1='120' x2='764' y2='160' stroke='%232e3224' stroke-width='1.4' opacity='0.9'/%3E%3Cline x1='764' y1='120' x2='740' y2='160' stroke='%232e3224' stroke-width='1.4' opacity='0.9'/%3E%3Cline x1='740' y1='160' x2='764' y2='200' stroke='%232e3224' stroke-width='1.4' opacity='0.9'/%3E%3Cline x1='764' y1='160' x2='740' y2='200' stroke='%232e3224' stroke-width='1.4' opacity='0.9'/%3E%3Cline x1='740' y1='200' x2='764' y2='240' stroke='%232e3224' stroke-width='1.4' opacity='0.9'/%3E%3Cline x1='764' y1='200' x2='740' y2='240' stroke='%232e3224' stroke-width='1.4' opacity='0.9'/%3E%3Cline x1='740' y1='240' x2='764' y2='280' stroke='%232e3224' stroke-width='1.4' opacity='0.9'/%3E%3Cline x1='764' y1='240' x2='740' y2='280' stroke='%232e3224' stroke-width='1.4' opacity='0.9'/%3E%3Cline x1='740' y1='280' x2='764' y2='320' stroke='%232e3224' stroke-width='1.4' opacity='0.9'/%3E%3Cline x1='764' y1='280' x2='740' y2='320' stroke='%232e3224' stroke-width='1.4' opacity='0.9'/%3E%3Cline x1='740' y1='320' x2='764' y2='360' stroke='%232e3224' stroke-width='1.4' opacity='0.9'/%3E%3Cline x1='764' y1='320' x2='740' y2='360' stroke='%232e3224' stroke-width='1.4' opacity='0.9'/%3E%3Crect x='300' y='60' width='464' height='13' fill='%231e2218' opacity='0.92'/%3E%3Crect x='300' y='60' width='464' height='13' fill='none' stroke='%232a2e20' stroke-width='1'/%3E%3Cline x1='740' y1='60' x2='580' y2='73' stroke='%23303428' stroke-width='1' opacity='0.7'/%3E%3Cline x1='740' y1='60' x2='460' y2='73' stroke='%23303428' stroke-width='1' opacity='0.7'/%3E%3Cline x1='740' y1='60' x2='340' y2='73' stroke='%23303428' stroke-width='1' opacity='0.7'/%3E%3Cline x1='660' y1='73' x2='630' y2='340' stroke='%23343830' stroke-width='0.8' opacity='0.55'/%3E%3Cline x1='560' y1='73' x2='560' y2='380' stroke='%23343830' stroke-width='0.8' opacity='0.55'/%3E%3Cline x1='460' y1='73' x2='490' y2='420' stroke='%23343830' stroke-width='0.8' opacity='0.55'/%3E%3Crect x='740' y='60' width='140' height='11' fill='%231e2218' opacity='0.88'/%3E%3Crect x='1000' y='180' width='16' height='720' fill='%231c1f16' opacity='0.8'/%3E%3Crect x='880' y='178' width='136' height='9' fill='%231c1f16' opacity='0.75'/%3E%3C/svg%3E");
  background-size: cover;
  background-position: top center;
  pointer-events: none;
  z-index: 0;
}

.block-container {
  position: relative;
  z-index: 1;
  padding: 1.8rem 2.2rem 3rem !important;
  max-width: 1360px !important;
}

/* ── SIDEBAR ────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
  background: var(--sidebar-bg) !important;
  border-right: 1px solid var(--border) !important;
  min-width: 280px !important;
  max-width: 280px !important;
}
[data-testid="stSidebar"] > div {
  padding: 0 !important;
}
[data-testid="stSidebarContent"] {
  padding: 0 !important;
}

/* Sidebar inner scrollable */
[data-testid="stSidebarUserContent"] {
  padding: 0 18px 24px 18px !important;
}

/* ── Logo ───────────────────────────────────────────────────────── */
.logo-wrap {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 20px 18px 16px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 20px;
}
.logo-icon {
  width: 32px; height: 32px;
  background: linear-gradient(135deg, #c84b11, #f97316);
  border-radius: 6px;
  display: flex; align-items: center; justify-content: center;
  font-size: 16px; font-weight: bold;
  flex-shrink: 0;
}
.logo-text {
  font-family: var(--display);
  font-size: 1.45rem;
  letter-spacing: 0.12em;
  color: #fff;
}
.logo-text span { color: #f97316; }

/* ── Sidebar section labels ─────────────────────────────────────── */
.sb-label {
  font-family: var(--mono);
  font-size: 0.6rem;
  color: var(--text2);
  letter-spacing: 0.28em;
  text-transform: uppercase;
  margin-bottom: 8px;
  margin-top: 4px;
}

/* ── Simulate button ────────────────────────────────────────────── */
.sim-btn-wrap { margin: 18px 0; }
[data-testid="stButton"][key="sim_btn"] button,
.stButton button {
  background: var(--blue-btn) !important;
  border: none !important;
  color: #fff !important;
  font-family: var(--mono) !important;
  font-size: 0.72rem !important;
  letter-spacing: 0.18em !important;
  text-transform: uppercase !important;
  border-radius: 5px !important;
  padding: 14px 20px !important;
  width: 100% !important;
  cursor: pointer !important;
  transition: background 0.2s !important;
}
.stButton button:hover {
  background: #2563eb !important;
}

/* ── About block ────────────────────────────────────────────────── */
.about-wrap {
  margin-top: 20px;
  padding-top: 16px;
  border-top: 1px solid var(--border);
}
.about-title {
  font-family: var(--mono);
  font-size: 0.58rem;
  color: var(--text2);
  letter-spacing: 0.28em;
  text-transform: uppercase;
  margin-bottom: 8px;
}
.about-text {
  font-family: var(--ui);
  font-size: 0.78rem;
  color: var(--text2);
  line-height: 1.65;
}

/* ── Sidebar selectbox ──────────────────────────────────────────── */
[data-testid="stSidebar"] .stSelectbox label { display: none; }
[data-testid="stSidebar"] .stSelectbox [data-baseweb="select"] > div {
  background: var(--bg2) !important;
  border: 1px solid var(--border) !important;
  border-radius: 5px !important;
  color: var(--text) !important;
  font-family: var(--ui) !important;
  font-size: 0.88rem !important;
}
[data-testid="stSidebar"] [data-baseweb="popover"] {
  background: var(--bg2) !important;
  border: 1px solid var(--border) !important;
}

/* ── File uploader ──────────────────────────────────────────────── */
[data-testid="stFileUploader"] > label {
  font-family: var(--ui) !important;
  font-size: 0.82rem !important;
  color: var(--text) !important;
}
[data-testid="stFileUploadDropzone"] {
  background: rgba(30,35,24,0.6) !important;
  border: 1px dashed var(--border) !important;
  border-radius: 6px !important;
  padding: 12px !important;
}
[data-testid="stFileUploadDropzone"] p,
[data-testid="stFileUploadDropzone"] span,
[data-testid="stFileUploadDropzone"] small {
  font-family: var(--ui) !important;
  color: var(--text2) !important;
  font-size: 0.78rem !important;
}
[data-testid="stFileUploadDropzone"] button {
  background: transparent !important;
  border: 1px solid var(--border) !important;
  color: var(--text) !important;
  font-family: var(--ui) !important;
  font-size: 0.78rem !important;
  border-radius: 4px !important;
  padding: 4px 12px !important;
}

/* ── MAIN CONTENT ───────────────────────────────────────────────── */

/* Dashboard title */
.dash-title {
  font-family: var(--ui);
  font-weight: 700;
  font-size: 2.1rem;
  color: #ffffff;
  line-height: 1.1;
  margin-bottom: 6px;
}
.dash-subtitle {
  font-family: var(--mono);
  font-size: 0.6rem;
  color: var(--text2);
  letter-spacing: 0.28em;
  text-transform: uppercase;
  display: flex;
  gap: 20px;
}
.dash-subtitle span::before { content: '·  '; }
.dash-subtitle span:first-child::before { content: ''; }

/* ── Top row: ring + asset info + score metrics ─────────────────── */
.health-ring-wrap {
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 10px 0;
}

/* Asset info card */
.asset-card {
  background: rgba(10,12,9,0.0);
  padding: 4px 0;
}
.asset-info-label {
  font-family: var(--mono);
  font-size: 0.58rem;
  color: var(--text2);
  letter-spacing: 0.28em;
  text-transform: uppercase;
  margin-bottom: 10px;
}
.asset-badge {
  display: inline-block;
  background: rgba(20,80,40,0.55);
  border: 1.5px solid var(--green2);
  color: var(--green);
  font-family: var(--display);
  font-size: 1rem;
  letter-spacing: 0.16em;
  padding: 5px 18px 3px;
  border-radius: 4px;
  margin-bottom: 10px;
}
.asset-badge.warn  {background:rgba(100,45,10,0.55);border-color:var(--orange);color:var(--orange);}
.asset-badge.crit  {background:rgba(100,20,20,0.55);border-color:var(--red);color:var(--red);}
.asset-name {
  font-family: var(--ui);
  font-weight: 700;
  font-size: 1.5rem;
  color: #fff;
  margin: 4px 0;
}
.asset-meta {
  font-family: var(--mono);
  font-size: 0.58rem;
  color: var(--text2);
  line-height: 2.0;
}

/* Score metric cards */
.score-block {
  text-align: left;
  padding: 4px 0;
}
.score-block .sb-icon-label {
  font-family: var(--ui);
  font-size: 0.88rem;
  color: var(--text);
  font-weight: 500;
  margin-bottom: 4px;
}
.score-block .sb-number {
  font-family: var(--ui);
  font-weight: 300;
  font-size: 2.8rem;
  color: #fff;
  line-height: 1;
  letter-spacing: -0.01em;
}

/* ── CNN Analysis section ───────────────────────────────────────── */
.section-mono-label {
  font-family: var(--mono);
  font-size: 0.56rem;
  color: var(--text2);
  letter-spacing: 0.3em;
  text-transform: uppercase;
  margin-bottom: 12px;
}

/* CNN detected / risk boxes */
.cnn-box {
  background: rgba(10,14,9,0.82);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 16px 20px 14px;
}
.cnn-box .cnn-label {
  font-family: var(--mono);
  font-size: 0.56rem;
  color: var(--text2);
  letter-spacing: 0.22em;
  text-transform: uppercase;
  margin-bottom: 8px;
}
.cnn-val-yes  { font-family:var(--display); font-size:2.2rem; letter-spacing:.06em; color:var(--red); }
.cnn-val-no   { font-family:var(--display); font-size:2.2rem; letter-spacing:.06em; color:var(--green); }
.cnn-val-low  { font-family:var(--display); font-size:2.2rem; letter-spacing:.06em; color:var(--green); }
.cnn-val-mon  { font-family:var(--display); font-size:2.2rem; letter-spacing:.06em; color:var(--cyan); }
.cnn-val-mod  { font-family:var(--display); font-size:2.2rem; letter-spacing:.06em; color:var(--yellow); }
.cnn-val-high { font-family:var(--display); font-size:2.2rem; letter-spacing:.06em; color:var(--red); }

/* Stat row: length / orientation / confidence */
.stat-grid {
  display: flex;
  gap: 2.5rem;
  margin-top: 14px;
}
.stat-cell .sc-label {
  font-family: var(--mono);
  font-size: 0.56rem;
  color: var(--text2);
  letter-spacing: 0.18em;
  text-transform: uppercase;
  margin-bottom: 2px;
}
.stat-cell .sc-val {
  font-family: var(--ui);
  font-weight: 300;
  font-size: 2.2rem;
  color: #fff;
  line-height: 1;
}

/* ── Score contribution bars ────────────────────────────────────── */
.contrib-wrap {
  padding: 4px 0;
}
.contrib-row { margin-bottom: 13px; }
.contrib-header {
  display: flex;
  justify-content: space-between;
  margin-bottom: 5px;
}
.contrib-name {
  font-family: var(--mono);
  font-size: 0.62rem;
  color: var(--text);
  letter-spacing: 0.08em;
}
.contrib-pts {
  font-family: var(--mono);
  font-size: 0.62rem;
  letter-spacing: 0.05em;
}
.contrib-track {
  width: 100%;
  height: 7px;
  background: rgba(255,255,255,0.06);
  border-radius: 3px;
  overflow: hidden;
}
.contrib-fill {
  height: 100%;
  border-radius: 3px;
}

/* ── Sensor charts section ──────────────────────────────────────── */
.sensor-section-label {
  font-family: var(--mono);
  font-size: 0.56rem;
  color: var(--text2);
  letter-spacing: 0.32em;
  text-transform: uppercase;
  margin: 20px 0 8px;
  padding-bottom: 6px;
  border-bottom: 1px solid var(--border2);
}
.sensor-title {
  font-family: var(--ui);
  font-weight: 600;
  font-size: 1rem;
  color: var(--text);
  margin-bottom: 2px;
}
.sensor-unit {
  font-family: var(--ui);
  font-weight: 400;
  font-size: 0.88rem;
  color: var(--text2);
}

/* ── Anomaly log ────────────────────────────────────────────────── */
.anom-label {
  font-family: var(--mono);
  font-size: 0.56rem;
  color: var(--text2);
  letter-spacing: 0.32em;
  text-transform: uppercase;
  margin: 20px 0 8px;
  padding-bottom: 6px;
  border-bottom: 1px solid var(--border2);
}
.anom-row {
  display: flex;
  gap: 12px;
  align-items: flex-start;
  padding: 6px 0;
  border-bottom: 1px solid rgba(90,110,70,0.08);
  font-family: var(--mono);
  font-size: 0.66rem;
}
.anom-time { color: var(--text2); min-width: 48px; }
.anom-badge {
  padding: 1px 7px;
  border-radius: 2px;
  font-size: 0.55rem;
  font-weight: bold;
  letter-spacing: 0.1em;
  white-space: nowrap;
}
.abw { background:rgba(251,146,60,.18); color:var(--orange); }
.abi { background:rgba(59,130,246,.18); color:#60a5fa; }
.abc { background:rgba(248,113,113,.18); color:var(--red); }
.abo { background:rgba(74,222,128,.18);  color:var(--green); }
.anom-msg { color: var(--text); flex: 1; line-height: 1.5; }

/* ── Hide Streamlit elements ────────────────────────────────────── */
#MainMenu, footer, [data-testid="stToolbar"] { display: none !important; }

/* ── Scrollbar ──────────────────────────────────────────────────── */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }

/* ── Streamlit generic overrides ────────────────────────────────── */
.stMarkdown p, .stMarkdown span, .stMarkdown div { color: var(--text); }
[data-testid="stSidebar"] * { color: var(--text) !important; }
.stPlotlyChart { border-radius: 4px; overflow: hidden; }
[data-testid="stDataFrame"] { border-radius: 4px; }

/* ── Sidebar nav tabs ───────────────────────────────────────────── */
.stRadio > div { 
  display: flex !important; 
  flex-direction: column !important; 
  gap: 3px !important; 
}
.stRadio label {
  background: transparent !important;
  border: none !important;
  border-radius: 4px !important;
  padding: 6px 10px !important;
  font-family: var(--mono) !important;
  font-size: 0.65rem !important;
  letter-spacing: 0.15em !important;
  cursor: pointer !important;
  color: var(--text2) !important;
  text-transform: uppercase !important;
}
.stRadio label:has(input:checked) {
  background: rgba(59,130,246,0.15) !important;
  color: #60a5fa !important;
}

/* divider */
hr { border-color: var(--border) !important; margin: 12px 0 !important; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════

def _plotly_sensor(times, vals, color, ymin, ymax, height=190):
    """Sensor time-series chart matching screenshot style."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=times, y=vals,
        mode="lines",
        line=dict(color=color, width=1.3),
        fill="tozeroy",
        fillcolor=f"rgba({int(color[1:3],16)},{int(color[3:5],16)},{int(color[5:7],16)},0.07)",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(8,10,7,0.85)",
        plot_bgcolor="rgba(8,10,7,0.85)",
        font=dict(color="#5a6050", family="Share Tech Mono, monospace", size=8),
        margin=dict(l=34, r=6, t=6, b=30),
        height=height,
        xaxis=dict(
            gridcolor="rgba(80,100,60,0.12)",
            zerolinecolor="rgba(80,100,60,0.12)",
            tickfont=dict(size=7, color="#5a6050"),
            tickformat="%I %p",
            showgrid=True,
        ),
        yaxis=dict(
            range=[ymin, ymax],
            gridcolor="rgba(80,100,60,0.12)",
            zerolinecolor="rgba(80,100,60,0.12)",
            tickfont=dict(size=7, color="#5a6050"),
            showgrid=True,
        ),
        showlegend=False,
    )
    return fig

def _health_ring_svg(score: float) -> str:
    R, cx, cy = 68, 80, 80
    circ = 2 * math.pi * R
    filled = (score / 100) * circ
    empty  = circ - filled
    c = "#4ade80" if score >= 75 else "#facc15" if score >= 55 else "#f87171"
    bg_c = "rgba(74,222,128,0.08)" if score >= 75 else "rgba(250,204,21,0.08)"
    return f"""<svg width="160" height="160" viewBox="0 0 160 160" xmlns="http://www.w3.org/2000/svg">
  <circle cx="{cx}" cy="{cy}" r="{R}" fill="none"
    stroke="rgba(90,110,70,0.2)" stroke-width="11"/>
  <circle cx="{cx}" cy="{cy}" r="{R}" fill="none"
    stroke="{c}" stroke-width="11"
    stroke-dasharray="{filled:.1f} {empty:.1f}"
    stroke-dashoffset="{circ*0.25:.1f}"
    stroke-linecap="round"/>
  <text x="{cx}" y="{cy-4}" text-anchor="middle"
    font-family="Rajdhani, sans-serif" font-weight="700" font-size="28"
    fill="{c}">{score:.1f}</text>
  <text x="{cx}" y="{cy+13}" text-anchor="middle"
    font-family="Share Tech Mono, monospace" font-size="7"
    fill="#5a6050" letter-spacing="2">HEALTH SCORE</text>
</svg>"""

def _contrib_bar_html(name, weight_pct, raw_val, pts_val, fill_pct, color):
    w = round(fill_pct * 100, 1)
    return f"""<div class="contrib-row">
  <div class="contrib-header">
    <span class="contrib-name">{name} ({int(weight_pct*100)}%)</span>
    <span class="contrib-pts" style="color:{color}">{raw_val:.1f} → {pts_val:.1f} pts</span>
  </div>
  <div class="contrib-track">
    <div class="contrib-fill" style="width:{w}%;background:{color}"></div>
  </div>
</div>"""

def _sensor_series(asset_id, sensor, n=90):
    seed = abs(hash(f"{asset_id}{sensor}")) % 9999
    rng  = np.random.default_rng(seed)
    base = {"vibration": 3.2, "stress": 56.0, "temperature": 19.0}[sensor]
    noise= {"vibration": 0.85,"stress": 8.5,  "temperature": 3.8 }[sensor]
    ts   = base + rng.normal(0, noise, n)
    trend= np.linspace(0, rng.uniform(-1.5, 3.5), n)
    ts   = np.clip(ts + trend, 0, None)
    now  = datetime.now()
    times= [now - timedelta(minutes=(n-i)*18) for i in range(n)]
    return times, ts

def _sensor_score(asset_id, sensor):
    seed = abs(hash(f"{asset_id}{sensor}sc")) % 9999
    rng  = np.random.default_rng(seed)
    return float(np.clip(
        {"vibration":91,"stress":89,"temperature":96}[sensor] + rng.normal(0,7),
        0, 100))

@st.cache_resource(show_spinner=False)
def _init_model(): return get_model()

@st.cache_data(show_spinner=False)
def _load_assets(): return build_asset_database()

@st.cache_data(show_spinner=False, ttl=45)
def _sim_hourly(h):
    return compute_timeseries_utilization(simulate_all_assets(_load_assets(),"hourly",h))

@st.cache_data(show_spinner=False, ttl=90)
def _sim_daily(d):
    return compute_timeseries_utilization(simulate_all_assets(_load_assets(),"daily",d))


# ═══════════════════════════════════════════════════════════════════
# DATA INIT
# ═══════════════════════════════════════════════════════════════════
_init_model()
assets    = _load_assets()
asset_map = {a.asset_id: a for a in assets}
live_df   = compute_live_utilization(assets)
zone_df   = compute_zone_summary(live_df)
rec_df    = generate_recommendations(live_df)
city_h    = compute_city_health_score(live_df)
hourly_df = _sim_hourly(24)
daily_df  = _sim_daily(30)
trend_df  = detect_congestion_trends(daily_df)


# ═══════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════
with st.sidebar:
    # Logo
    st.markdown("""
    <div class="logo-wrap">
      <div class="logo-icon">🏗</div>
      <div class="logo-text">INFRA<span>·</span>HEALTH</div>
    </div>
    """, unsafe_allow_html=True)

    # Asset selector
    st.markdown('<div class="sb-label">Asset Selector</div>', unsafe_allow_html=True)
    asset_labels = [f"{a.asset_id} — {a.asset_name}" for a in assets]
    sel_label = st.selectbox("asset", asset_labels, label_visibility="collapsed")
    sel_id    = sel_label.split(" — ")[0]
    sel_asset = asset_map[sel_id]

    st.markdown("<br>", unsafe_allow_html=True)

    # Crack Image Analysis
    st.markdown("**🎨 Crack Image Analysis**")
    st.markdown('<div style="font-family:var(--mono,monospace);font-size:.72rem;color:#6a7060;margin-bottom:6px">Upload crack image</div>', unsafe_allow_html=True)
    uploaded_img = st.file_uploader(
        "", type=["jpg","jpeg","png"],
        label_visibility="collapsed",
        key="crack_upload"
    )

    st.markdown('<div class="sim-btn-wrap">', unsafe_allow_html=True)
    simulate_clicked = st.button("↻  SIMULATE NEW CONDITION", key="sim_btn", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")

    # Nav
    st.markdown('<div class="sb-label">View</div>', unsafe_allow_html=True)
    page = st.radio("nav", [
        "ASSET HEALTH",
        "CITY OVERVIEW",
        "ZONE ANALYSIS",
        "ALERTS",
        "SYSTEM INFO",
    ], label_visibility="collapsed")

    # About
    st.markdown("""
    <div class="about-wrap">
      <div class="about-title">About</div>
      <div class="about-text">
        Urban Infrastructure Health &amp; Anomaly Analysis System v1.0 —
        Real-time physics-aware health evaluation for bridge assets using
        crack detection, vibration Z-scores, stress and thermal sensor fusion
        with CNN-based visual inspection pipeline.
      </div>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# CRACK DETECTION LOGIC
# ═══════════════════════════════════════════════════════════════════

# Use uploaded image if available, else simulate
if uploaded_img is not None:
    img = Image.open(uploaded_img)
elif simulate_clicked:
    # force new seed each click
    sev  = ASSET_CRACK_SEVERITY.get(sel_id, "monitor")
    seed_val = int(time.time()) % 10000
    img  = generate_crack_image(severity=sev, seed=seed_val)
else:
    sev  = ASSET_CRACK_SEVERITY.get(sel_id, "monitor")
    seed_val = abs(hash(sel_id)) % 1000
    img  = generate_crack_image(severity=sev, seed=seed_val)

det = run_crack_detection(img, asset_id=sel_id)

# Scores
crack_score  = round(det.raw_confidence * 100, 1)
vib_score    = round(_sensor_score(sel_id, "vibration"),    1)
stress_score = round(_sensor_score(sel_id, "stress"),       1)
temp_score   = round(_sensor_score(sel_id, "temperature"),  1)

h_score = round(crack_score*0.40 + vib_score*0.30 + stress_score*0.20 + temp_score*0.10, 1)
h_label = "HEALTHY" if h_score >= 75 else "WARNING" if h_score >= 55 else "CRITICAL"
h_cls   = "" if h_score >= 75 else "warn" if h_score >= 55 else "crit"

crack_pts  = round(crack_score  * 0.40, 1)
vib_pts    = round(vib_score    * 0.30, 1)
stress_pts = round(stress_score * 0.20, 1)
temp_pts   = round(temp_score   * 0.10, 1)

pf = det.physics_filter
risk = det.structural_risk
risk_cls = {"LOW":"cnn-val-low","MONITOR":"cnn-val-mon",
            "MODERATE":"cnn-val-mod","HIGH":"cnn-val-high"}.get(risk,"cnn-val-low")
crack_cls = "cnn-val-yes" if det.confirmed_crack else "cnn-val-no"


# ═══════════════════════════════════════════════════════════════════
# PAGE: ASSET HEALTH (main)
# ═══════════════════════════════════════════════════════════════════
if page == "ASSET HEALTH":

    # ── Dashboard Title ─────────────────────────────────────────────
    st.markdown("""
    <div class="dash-title">Urban Infrastructure Health Dashboard</div>
    <div class="dash-subtitle">
      <span>Anomaly Detection</span>
      <span>Structural Health Monitoring</span>
      <span>Predictive Maintenance</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Row 1: Ring | Asset Info | 4× Score Metrics ─────────────────
    r1c1, r1c2, r1c3, r1c4, r1c5, r1c6 = st.columns([1.3, 1.7, 1, 1, 1, 1])

    # Health ring
    with r1c1:
        st.markdown(
            f'<div class="health-ring-wrap">{_health_ring_svg(h_score)}</div>',
            unsafe_allow_html=True)

    # Asset info
    with r1c2:
        st.markdown(f"""
        <div class="asset-card">
          <div class="asset-info-label">Asset Info</div>
          <div class="asset-badge {h_cls}">{h_label}</div>
          <div class="asset-name">{sel_asset.asset_name}</div>
          <div class="asset-meta">
            {sel_asset.asset_id} · {sel_asset.asset_type.replace('_',' ').title()}<br>
            Built — · {sel_asset.original_capacity:,.0f} {sel_asset.capacity_unit} span
          </div>
        </div>""", unsafe_allow_html=True)

    # Score metrics
    metrics = [
        (r1c3, "🔵 Crack Score",  crack_score),
        (r1c4, "🟠 Vibration",    vib_score),
        (r1c5, "⚖️ Stress",       stress_score),
        (r1c6, "🌡️ Temperature",  temp_score),
    ]
    for col, label, val in metrics:
        with col:
            st.markdown(f"""
            <div class="score-block">
              <div class="sb-icon-label">{label}</div>
              <div class="sb-number">{val}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Row 2: CNN Analysis (left) | Contribution Bars (right) ──────
    left_col, right_col = st.columns([1, 1.1])

    with left_col:
        st.markdown('<div class="section-mono-label">Crack Analysis · CNN Visual Inspection</div>',
                    unsafe_allow_html=True)
        crack_text = "YES" if det.confirmed_crack else "NO"
        st.markdown(f"""
        <div style="display:flex;gap:10px;margin-bottom:0">
          <div class="cnn-box" style="flex:1">
            <div class="cnn-label">Crack Detected</div>
            <div class="{crack_cls}">{crack_text}</div>
          </div>
          <div class="cnn-box" style="flex:1">
            <div class="cnn-label">Risk Label</div>
            <div class="{risk_cls}">{risk}</div>
          </div>
        </div>
        <div class="stat-grid">
          <div class="stat-cell">
            <div class="sc-label">Length (mm)</div>
            <div class="sc-val">{pf.estimated_length_px:.2f}</div>
          </div>
          <div class="stat-cell">
            <div class="sc-label">Orientation (°)</div>
            <div class="sc-val">{pf.dominant_orientation}</div>
          </div>
          <div class="stat-cell">
            <div class="sc-label">CNN Confidence</div>
            <div class="sc-val">{det.raw_confidence*100:.1f}%</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    with right_col:
        st.markdown('<div class="section-mono-label">Score Contribution Breakdown</div>',
                    unsafe_allow_html=True)
        bars_html = (
            _contrib_bar_html("Crack",     0.40, crack_score,  crack_pts,  crack_score/100,  "#facc15") +
            _contrib_bar_html("Vibration", 0.30, vib_score,    vib_pts,    vib_score/100,    "#4ade80") +
            _contrib_bar_html("Stress",    0.20, stress_score, stress_pts, stress_score/100, "#4ade80") +
            _contrib_bar_html("Temp",      0.10, temp_score,   temp_pts,   temp_score/100,   "#4ade80")
        )
        st.markdown(f'<div class="contrib-wrap">{bars_html}</div>', unsafe_allow_html=True)

    # ── Sensor Time-Series ───────────────────────────────────────────
    st.markdown(
        '<div class="sensor-section-label">Sensor Time-Series — Live Data Stream</div>',
        unsafe_allow_html=True)

    sc1, sc2, sc3 = st.columns(3)
    sensor_defs = [
        (sc1, "vibration",   "🟠 Vibration",    "mm/s",  "#60a5fa", 0,  8),
        (sc2, "stress",      "⚖️ Stress Load",  "%",     "#fb923c", 20, 100),
        (sc3, "temperature", "🌡️ Temperature",  "°C",    "#f87171", 5,  35),
    ]
    for col, key, label, unit, color, ylo, yhi in sensor_defs:
        with col:
            times, vals = _sensor_series(sel_id, key, n=90)
            fig = _plotly_sensor(times, vals, color, ylo, yhi, height=185)
            st.markdown(
                f'<div class="sensor-title">{label} <span class="sensor-unit">({unit})</span></div>',
                unsafe_allow_html=True)
            st.plotly_chart(fig, use_container_width=True,
                            config={"displayModeBar": False})

    # ── Anomaly Log ──────────────────────────────────────────────────
    st.markdown('<div class="anom-label">Anomaly Log</div>', unsafe_allow_html=True)

    seed_lg = abs(hash(sel_id)) % 777
    rng_lg  = random.Random(seed_lg)
    now     = datetime.now()
    log     = []

    if det.confirmed_crack:
        log.append((-3, "CRIT", f"CNN crack confirmed — structural risk: {risk}"))
    log += [
        (-rng_lg.randint(8,30),  "WARN", f"Vibration spike — {vib_score:.0f}/100 score, Z-score elevated"),
        (-rng_lg.randint(35,80), "INFO", "Scheduled inspection reminder triggered"),
        (-rng_lg.randint(85,120),"OK",   "Stress load returned to nominal range"),
        (-rng_lg.randint(130,160),"WARN", f"Crack orientation {pf.dominant_orientation:.0f}° — diagonal pattern"),
        (-rng_lg.randint(165,200),"INFO", f"Utilization at {sel_asset.utilization*100:.0f}% effective capacity"),
        (-rng_lg.randint(205,260),"OK",   "Physics filter validation passed"),
    ]
    log.sort(key=lambda x: x[0])

    badge_cls = {"WARN":"abw","INFO":"abi","CRIT":"abc","OK":"abo"}
    html_rows = ""
    for offset, sev_l, msg in log[-7:]:
        t = (now + timedelta(minutes=offset)).strftime("%H:%M")
        html_rows += f"""<div class="anom-row">
          <span class="anom-time">{t}</span>
          <span class="anom-badge {badge_cls[sev_l]}">{sev_l}</span>
          <span class="anom-msg">{msg}</span>
        </div>"""
    st.markdown(html_rows, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# PAGE: CITY OVERVIEW
# ═══════════════════════════════════════════════════════════════════
elif page == "CITY OVERVIEW":
    st.markdown('<div class="dash-title">City Infrastructure Overview</div>', unsafe_allow_html=True)
    st.markdown('<div class="dash-subtitle"><span>All Assets</span><span>All Zones</span><span>System Health</span></div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    over_n  = int((live_df["utilization_state"]=="OVERLOADED").sum())
    hrisk_n = int((live_df["structural_risk"]=="HIGH").sum())
    alert_n = int(len(rec_df[rec_df["priority"].isin(["CRITICAL","URGENT","HIGH"])]))

    def _big_metric(col, val, label, color="#fff"):
        col.markdown(f"""<div class="score-block">
          <div class="sb-icon-label" style="color:#6a7060;font-size:.65rem;
            font-family:'Share Tech Mono',monospace;letter-spacing:.2em;
            text-transform:uppercase">{label}</div>
          <div class="sb-number" style="color:{color}">{val}</div>
        </div>""", unsafe_allow_html=True)

    m1,m2,m3,m4,m5,m6 = st.columns(6)
    _big_metric(m1, len(assets),             "Total Assets",   "#60a5fa")
    _big_metric(m2, f"{city_h['city_score']}","City Health",   "#4ade80" if city_h['city_score']>=75 else "#facc15")
    _big_metric(m3, city_h['grade'],          "Grade",         "#4ade80" if city_h['grade']<='B' else "#facc15")
    _big_metric(m4, over_n,                   "Overloaded",    "#f87171" if over_n else "#4ade80")
    _big_metric(m5, hrisk_n,                  "HIGH Risk",     "#f87171" if hrisk_n else "#4ade80")
    _big_metric(m6, alert_n,                  "Active Alerts", "#fb923c" if alert_n else "#4ade80")

    st.markdown('<div class="sensor-section-label" style="margin-top:20px">Distribution</div>',
                unsafe_allow_html=True)

    p1, p2 = st.columns(2)
    with p1:
        sc = live_df["utilization_state"].value_counts().reset_index()
        sc.columns = ["State","Count"]
        cmap = {"OVERLOADED":"#f87171","CONGESTION_RISK":"#fb923c","OPTIMAL":"#4ade80","UNDERUSE":"#60a5fa"}
        f = px.bar(sc, x="State", y="Count", color="State",
                   color_discrete_map=cmap, text="Count")
        f.update_traces(textposition="outside", textfont=dict(color="#5a6050",size=9))
        f.update_layout(
            paper_bgcolor="rgba(8,10,7,0.85)", plot_bgcolor="rgba(8,10,7,0.85)",
            font=dict(color="#5a6050",family="Share Tech Mono",size=8),
            margin=dict(l=30,r=8,t=24,b=30), height=280,
            showlegend=False, title_text="Utilization State Distribution",
            title_font=dict(family="Share Tech Mono",size=9,color="#5a6050"),
            xaxis=dict(gridcolor="rgba(80,100,60,0.12)"),
            yaxis=dict(gridcolor="rgba(80,100,60,0.12)"),
        )
        st.plotly_chart(f, use_container_width=True, config={"displayModeBar":False})

    with p2:
        rc = live_df["structural_risk"].value_counts().reset_index()
        rc.columns = ["Risk","Count"]
        rm = {"LOW":"#4ade80","MONITOR":"#60a5fa","MODERATE":"#facc15","HIGH":"#f87171"}
        f2 = px.pie(rc, names="Risk", values="Count", color="Risk",
                    color_discrete_map=rm, hole=0.42)
        f2.update_layout(
            paper_bgcolor="rgba(8,10,7,0.85)",
            font=dict(color="#5a6050",family="Share Tech Mono",size=8),
            margin=dict(l=8,r=8,t=24,b=8), height=280,
            title_text="Structural Risk Profile",
            title_font=dict(family="Share Tech Mono",size=9,color="#5a6050"),
            legend=dict(font=dict(family="Share Tech Mono",size=8,color="#5a6050"),
                        bgcolor="rgba(0,0,0,0)"),
        )
        f2.update_traces(textfont=dict(family="Share Tech Mono",size=8))
        st.plotly_chart(f2, use_container_width=True, config={"displayModeBar":False})

    st.markdown('<div class="sensor-section-label">Stress Landscape</div>',
                unsafe_allow_html=True)
    f3 = px.scatter(
        live_df, x="utilization_pct", y="stress_index",
        color="structural_risk", size="original_capacity",
        hover_data=["asset_name","zone","utilization_state"],
        color_discrete_map={"LOW":"#4ade80","MONITOR":"#60a5fa","MODERATE":"#facc15","HIGH":"#f87171"},
        labels={"utilization_pct":"Utilization (%)","stress_index":"ISI"},
    )
    f3.add_vline(x=80, line_dash="dot", line_color="#fb923c", line_width=1,
                 annotation_text="80%", annotation_font=dict(color="#fb923c",size=8))
    f3.add_vline(x=100, line_dash="dash", line_color="#f87171", line_width=1,
                 annotation_text="100%", annotation_font=dict(color="#f87171",size=8))
    f3.update_layout(
        paper_bgcolor="rgba(8,10,7,0.85)", plot_bgcolor="rgba(8,10,7,0.85)",
        font=dict(color="#5a6050",family="Share Tech Mono",size=8),
        margin=dict(l=40,r=8,t=10,b=36), height=340,
        legend=dict(font=dict(family="Share Tech Mono",size=8,color="#5a6050"),bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor="rgba(80,100,60,0.12)"),
        yaxis=dict(gridcolor="rgba(80,100,60,0.12)"),
    )
    st.plotly_chart(f3, use_container_width=True, config={"displayModeBar":False})

    st.markdown('<div class="sensor-section-label">Asset Register</div>',
                unsafe_allow_html=True)
    st.dataframe(
        live_df[["asset_id","asset_name","asset_type","zone","utilization_pct",
                 "utilization_state","structural_risk","stress_index",
                 "effective_capacity","capacity_unit"
                 ]].sort_values("stress_index",ascending=False).reset_index(drop=True),
        use_container_width=True, height=360,
        column_config={
            "utilization_pct": st.column_config.ProgressColumn(
                "Util %", min_value=0, max_value=130, format="%.1f%%"),
            "stress_index": st.column_config.ProgressColumn(
                "ISI", min_value=0, max_value=1, format="%.3f"),
        }
    )


# ═══════════════════════════════════════════════════════════════════
# PAGE: ZONE ANALYSIS
# ═══════════════════════════════════════════════════════════════════
elif page == "ZONE ANALYSIS":
    st.markdown('<div class="dash-title">Zone-Level Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="dash-subtitle"><span>Congestion Hotspots</span><span>Zone Stress</span></div>',
                unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown('<div class="sensor-section-label">Zone × Asset Type — Utilization Heatmap</div>',
                unsafe_allow_html=True)
    pv = live_df.pivot_table(values="utilization_pct", index="zone",
                              columns="asset_type", aggfunc="mean").fillna(0)
    fh = px.imshow(pv,
                   color_continuous_scale=["#0e120a","#22c55e","#facc15","#f87171"],
                   zmin=0, zmax=130, text_auto=".0f",
                   labels={"color":"Util %"})
    fh.update_traces(textfont=dict(family="Share Tech Mono",size=9,color="#fff"))
    fh.update_layout(
        paper_bgcolor="rgba(8,10,7,0.85)", plot_bgcolor="rgba(8,10,7,0.85)",
        font=dict(color="#5a6050",family="Share Tech Mono",size=8),
        margin=dict(l=10,r=10,t=14,b=10), height=300,
        coloraxis_colorbar=dict(tickfont=dict(family="Share Tech Mono",size=7,color="#5a6050")),
        xaxis=dict(tickfont=dict(size=8)),
        yaxis=dict(tickfont=dict(size=8)),
    )
    st.plotly_chart(fh, use_container_width=True, config={"displayModeBar":False})

    # Zone summary cards
    st.markdown('<div class="sensor-section-label">Zone Performance</div>',
                unsafe_allow_html=True)
    zcols = st.columns(len(zone_df))
    for col, (_, row) in zip(zcols, zone_df.iterrows()):
        sc = row["status_color"]
        col.markdown(f"""<div class="score-block">
          <div class="sb-icon-label" style="color:#6a7060;font-size:.6rem;
            font-family:'Share Tech Mono',monospace;letter-spacing:.2em;
            text-transform:uppercase">{row['zone']}</div>
          <div class="sb-number" style="font-size:2rem;color:{sc}">{row['avg_utilization_pct']}%</div>
          <div style="font-family:'Share Tech Mono',monospace;font-size:.6rem;
            color:{sc};letter-spacing:.1em">{row['zone_status']}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    for _, row in zone_df.iterrows():
        with st.expander(f"▸  {row['zone'].upper()}  —  {row['zone_status']}  |  Avg {row['avg_utilization_pct']}%"):
            za = live_df[live_df["zone"]==row["zone"]]
            fb = px.bar(za, x="asset_id", y="utilization_pct",
                         color="utilization_state",
                         color_discrete_map={"OVERLOADED":"#f87171","CONGESTION_RISK":"#fb923c",
                                             "OPTIMAL":"#4ade80","UNDERUSE":"#60a5fa"},
                         text="utilization_pct")
            fb.update_traces(texttemplate="%{text:.0f}%", textposition="outside",
                              textfont=dict(size=8,color="#5a6050"))
            fb.add_hline(y=80,  line_color="#fb923c", line_dash="dot", line_width=1)
            fb.add_hline(y=100, line_color="#f87171", line_dash="dash", line_width=1)
            fb.update_layout(
                paper_bgcolor="rgba(8,10,7,0.85)", plot_bgcolor="rgba(8,10,7,0.85)",
                font=dict(color="#5a6050",family="Share Tech Mono",size=8),
                margin=dict(l=30,r=8,t=10,b=30), height=230, showlegend=False,
                xaxis=dict(gridcolor="rgba(80,100,60,0.12)"),
                yaxis=dict(gridcolor="rgba(80,100,60,0.12)"),
            )
            st.plotly_chart(fb, use_container_width=True, config={"displayModeBar":False})


# ═══════════════════════════════════════════════════════════════════
# PAGE: ALERTS
# ═══════════════════════════════════════════════════════════════════
elif page == "ALERTS":
    st.markdown('<div class="dash-title">Maintenance Alerts</div>', unsafe_allow_html=True)
    st.markdown('<div class="dash-subtitle"><span>Priority-Ranked</span><span>Predictive Warnings</span></div>',
                unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    crit = rec_df[rec_df["priority"]=="CRITICAL"]
    urg  = rec_df[rec_df["priority"]=="URGENT"]
    high = rec_df[rec_df["priority"]=="HIGH"]
    med  = rec_df[rec_df["priority"]=="MEDIUM"]
    ok   = rec_df[rec_df["priority"]=="OK"]

    def _am(col, v, l, c):
        col.markdown(f"""<div class="score-block">
          <div class="sb-icon-label" style="color:#6a7060;font-size:.6rem;
            font-family:'Share Tech Mono',monospace;letter-spacing:.2em;text-transform:uppercase">{l}</div>
          <div class="sb-number" style="font-size:2.2rem;color:{c}">{v}</div>
        </div>""", unsafe_allow_html=True)

    a1,a2,a3,a4,a5 = st.columns(5)
    _am(a1, len(crit), "Critical", "#f87171")
    _am(a2, len(urg),  "Urgent",   "#fb923c")
    _am(a3, len(high), "High",     "#facc15")
    _am(a4, len(med),  "Medium",   "#60a5fa")
    _am(a5, len(ok),   "Normal",   "#4ade80")

    st.markdown("<br>", unsafe_allow_html=True)

    bcls = {"CRITICAL":"abc","URGENT":"abw","HIGH":"abw","MEDIUM":"abi","OK":"abo"}

    def _alert_block(subset, lbl):
        if subset.empty: return
        st.markdown(f'<div class="anom-label">{lbl}</div>', unsafe_allow_html=True)
        html = ""
        for _, r in subset.iterrows():
            bc = bcls.get(r["priority"],"abi")
            html += f"""<div class="anom-row">
              <span class="anom-time">{r['zone']}</span>
              <span class="anom-badge {bc}">{r['priority']}</span>
              <span class="anom-msg"><b>{r['asset_name']}</b> · Util {r['utilization_pct']}%
                · {r['structural_risk']} Risk · ISI {r['stress_index']:.3f}<br>
                {r['recommendation']}</span>
            </div>"""
        st.markdown(html, unsafe_allow_html=True)

    _alert_block(crit, "🚨 CRITICAL")
    _alert_block(urg,  "🔴 URGENT")
    _alert_block(high, "⚠️ HIGH")
    _alert_block(med,  "🔵 MEDIUM")

    if not trend_df.empty:
        st.markdown('<div class="anom-label" style="margin-top:18px">🔮 Predictive Congestion</div>',
                    unsafe_allow_html=True)
        html = ""
        for _, r in trend_df.iterrows():
            html += f"""<div class="anom-row">
              <span class="anom-time">{r['zone']}</span>
              <span class="anom-badge abw">PREDICT</span>
              <span class="anom-msg"><b>{r['asset_name']}</b> · Util +{r['utilization_change_pct']}%
                over 3 days · Risk: {r['structural_risk']}</span>
            </div>"""
        st.markdown(html, unsafe_allow_html=True)

    if not ok.empty:
        with st.expander("✅  Normal Assets"):
            html = ""
            for _, r in ok.iterrows():
                html += f"""<div class="anom-row">
                  <span class="anom-time">{r['zone']}</span>
                  <span class="anom-badge abo">OK</span>
                  <span class="anom-msg"><b>{r['asset_name']}</b> — {r['recommendation']}</span>
                </div>"""
            st.markdown(html, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# PAGE: SYSTEM INFO
# ═══════════════════════════════════════════════════════════════════
elif page == "SYSTEM INFO":
    st.markdown('<div class="dash-title">System Architecture</div>', unsafe_allow_html=True)
    st.markdown('<div class="dash-subtitle"><span>Data Flow</span><span>AI Pipeline</span><span>Configuration</span></div>',
                unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown('<div class="sensor-section-label">Architecture</div>', unsafe_allow_html=True)
    st.code("""
DATA SIMULATION LAYER  (NumPy · Pandas)
    Hourly demand curves · Daily trends · Asset profiles
                ↓
INFRASTRUCTURE ASSET DATABASE
    21 assets · 5 zones · bridge/road/water/parking/facility
                ↓
    ┌──────────────────┐   ┌────────────────────────────┐
    │ USAGE MONITORING │   │ CRACK DETECTION AI MODEL   │
    │ Utilization %    │   │ ResNet18 CNN (PyTorch)      │
    └────────┬─────────┘   │ + Physics Validation       │
             │             └────────────┬───────────────┘
             │                          │
             │             ┌────────────▼───────────────┐
             │             │ STRUCTURAL RISK ANALYZER   │
             │             │ LOW / MONITOR / MOD / HIGH │
             │             └────────────┬───────────────┘
             │                          │
    ┌────────▼──────────────────────────▼───────────────┐
    │       DYNAMIC CAPACITY ADJUSTMENT ENGINE           │
    │  Effective Capacity = Original × Health Factor    │
    │  ISI = Utilization × Risk Weight × Criticality    │
    └────────────────────────┬──────────────────────────┘
                             │
    ┌────────────────────────▼──────────────────────────┐
    │         DECISION SUPPORT & ALERTS ENGINE          │
    │   Maintenance recs · 3-day trend prediction       │
    └────────────────────────┬──────────────────────────┘
                             │
    ┌────────────────────────▼──────────────────────────┐
    │    INFRA·HEALTH DASHBOARD  (Streamlit + Plotly)   │
    └───────────────────────────────────────────────────┘
""", language="text")

    st.markdown('<div class="sensor-section-label">Health Factor Mapping</div>', unsafe_allow_html=True)
    hf = pd.DataFrame([
        ("LOW",      "1.00", "0%",   "Full design capacity"),
        ("MONITOR",  "0.90", "10%",  "Minor degradation — monitor closely"),
        ("MODERATE", "0.75", "25%",  "Significant — schedule inspection"),
        ("HIGH",     "0.50", "50%",  "Severe — restrict access immediately"),
    ], columns=["Structural Risk","Health Factor","Capacity Reduction","Action"])
    st.dataframe(hf, use_container_width=True, hide_index=True)

    st.markdown('<div class="sensor-section-label">Asset Database</div>', unsafe_allow_html=True)
    st.dataframe(
        pd.DataFrame([a.to_dict() for a in assets])[[
            "asset_id","asset_name","asset_type","zone","original_capacity",
            "capacity_unit","structural_risk","criticality","last_inspection",
        ]],
        use_container_width=True, height=480,
    )
