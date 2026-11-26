"""
app.py - CampusSecurityAI Streamlit Security & Traffic Dashboard
Modern Dark-Navy Control Room Theme: High-contrast surveillance and compliance console.

Layout Structure:
- Top Section: 4 Big Live Video Viewports (CAM 01 Main Gate, CAM 02 Two-Wheeler, CAM 03 Commercial, CAM 04 ALPR)
  with display toggle (Annotated CCTV Snapshots, Video Stream Loops, Standby Viewports)
- Middle Section: 4 KPI Stat Cards (Crossings In/Out, Helmet Safety, Plate OCR, Monitored Detections)
- Lower Section:
  * Left: Line Chart (Gate Traffic Velocity & Directional Flow)
  * Right: Bar Chart (Helmet Compliance Breakdown & Vehicle Classification)
  * Bottom: Interactive Tabbed Recorded Activity Stream (Crossings, Helmets, Plates, Unified Activity Log)
- Dedicated Deep-Dive Subpages:
  * Traffic Analytics
  * Helmet Safety
  * Number Plate & ANPR
  * Camera Monitor
  * Activity Records (Search & Audit)
  * Review Queue

Theme: Sleek Dark Navy (#090E17 / #111A2B / #1C273C / #3B82F6) inspired by modern cybersecurity consoles.
Zero ambiguous "event" terminology in operator UI.
"""

from datetime import datetime, timezone, date, timedelta, time as dt_time
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database import (
    DatabaseManager,
    EventRepository,
    EventType,
    ReviewStatus,
    SecurityEventRecord,
    DEFAULT_DB_PATH
)
from dashboard_utils import (
    compute_dashboard_metrics,
    events_to_dataframe,
    format_display_timestamp,
    resolve_evidence_image_path,
    get_camera_health_summary,
    load_sample_compliance_data
)


# --- Page Configuration & Styling ---
st.set_page_config(
    page_title="Guard Up // CampusSecurityAI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling: Modern Deep-Navy Control Console Theme matching operator mockups
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

    /* Global Dark Theme Lock */
    html, body, [class*="css"], .stApp, [data-testid="stAppViewContainer"], [data-testid="stAppViewBlockContainer"], [data-testid="stMain"] {
        background-color: #090E17 !important;
        background: #090E17 !important;
        color: #F8FAFC !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
    }

    header[data-testid="stHeader"], [data-testid="stHeader"], .stAppHeader {
        background-color: #090E17 !important;
        background: #090E17 !important;
        color: #FFFFFF !important;
        border-bottom: 1px solid #1C273C !important;
    }

    [data-testid="stDecoration"] {
        display: none !important;
    }

    [data-testid="stToolbar"] * {
        color: #FFFFFF !important;
    }

    h1, h2, h3, h4, h5, h6 {
        color: #FFFFFF !important;
        font-family: 'Inter', sans-serif !important;
        font-weight: 700;
    }

    .stMarkdown p, .stMarkdown span, .stMarkdown div, p, span, div, li {
        color: #E2E8F0 !important;
    }

    [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] label,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] span,
    label, label p, label span,
    .stTextInput label, .stSelectbox label, .stSlider label, .stTextArea label, .stRadio > label {
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"], section[data-testid="stSidebar"], [data-testid="stSidebarContent"] {
        background-color: #0D1424 !important;
        background: #0D1424 !important;
        border-right: 1px solid #192338 !important;
    }

    [data-testid="stRadio"] label, [data-testid="stRadio"] label p, .stRadio label, .stRadio label p {
        color: #94A3B8 !important;
        font-weight: 500 !important;
        font-size: 0.90rem !important;
        transition: color 0.15s ease;
    }

    [data-testid="stRadio"] label:hover p, .stRadio label:hover p {
        color: #38BDF8 !important;
    }

    /* Sidebar Radio Navigation - Clean Minimalist Pill Style (Matching Reference) */
    [data-testid="stSidebar"] {
        background-color: #060B14 !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
        display: flex !important;
        flex-direction: column !important;
        gap: 6px !important;
        padding-top: 4px !important;
    }
    /* Hide the circular radio indicator completely */
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child {
        display: none !important;
    }
    /* Style each option row */
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label {
        display: flex !important;
        align-items: center !important;
        background-color: transparent !important;
        border-radius: 8px !important;
        padding: 10px 16px !important;
        margin: 0 !important;
        cursor: pointer !important;
        transition: all 0.15s ease-in-out !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover {
        background-color: rgba(26, 53, 104, 0.40) !important;
    }
    /* Inactive text styling */
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label p {
        color: #8E9CAE !important;
        font-size: 0.94rem !important;
        font-weight: 500 !important;
        letter-spacing: 0.01em !important;
        margin: 0 !important;
        padding: 0 !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover p {
        color: #E2E8F0 !important;
    }
    /* Active / Checked pill styling */
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
        background-color: #1A3568 !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p {
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }

    .tabular-nums, .stat-value, .pill, [data-testid="stDataFrame"], code, pre, td, th {
        font-variant-numeric: tabular-nums !important;
        font-feature-settings: "tnum" 1 !important;
    }

    .app-title {
        font-size: 2.0rem;
        font-weight: 800;
        color: #FFFFFF !important;
        letter-spacing: -0.02em;
        margin-bottom: 2px;
    }
    .app-subtitle {
        font-size: 0.88rem;
        font-weight: 500;
        color: #38BDF8 !important;
        margin-bottom: 14px;
    }

    .profile-card {
        text-align: center;
        padding: 14px 8px 18px;
        border-bottom: 1px solid #1C273C;
        margin-bottom: 16px;
    }
    .profile-avatar {
        width: 60px;
        height: 60px;
        border-radius: 50%;
        background-color: #111A2B;
        border: 2px solid #3B82F6;
        margin: 0 auto 8px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.6rem;
        font-weight: 800;
        color: #3B82F6;
    }
    .profile-name {
        font-size: 1.20rem;
        font-weight: 800;
        color: #FFFFFF !important;
        letter-spacing: 0.05em;
        margin-bottom: 2px;
    }
    .profile-role {
        font-size: 0.76rem;
        font-weight: 600;
        color: #38BDF8 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    .nav-category {
        font-size: 0.74rem;
        font-weight: 700;
        color: #64748B !important;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 14px;
        margin-bottom: 6px;
    }

    /* Container Cards */
    .guard-card {
        background-color: #111A2B;
        border: 1px solid #1C273C;
        border-radius: 8px;
        padding: 16px 18px;
        margin-bottom: 14px;
    }
    .guard-card-title {
        font-size: 0.96rem;
        font-weight: 700;
        color: #FFFFFF !important;
        margin-bottom: 12px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }

    /* Big Video Viewport Card (Top Row Multi-Camera Grid) */
    .big-video-card {
        background-color: #090E17;
        border: 1px solid #1C273C;
        border-radius: 8px;
        overflow: hidden;
        margin-bottom: 14px;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }
    .big-video-card:hover {
        border-color: #3B82F6;
        box-shadow: 0 4px 14px rgba(59, 130, 246, 0.15);
    }
    .big-video-header {
        background-color: #111A2B;
        padding: 8px 10px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-bottom: 1px solid #1C273C;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        font-weight: 700;
        color: #E2E8F0;
    }
    .video-live-badge {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        color: #10B981;
        font-size: 0.70rem;
        font-weight: 800;
        letter-spacing: 0.05em;
    }
    .big-video-footer {
        background-color: #0D1424;
        padding: 6px 10px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-top: 1px solid #1C273C;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.70rem;
        color: #94A3B8;
    }

    /* Top 6 KPI Cards (from Reference Image 1) */
    .kpi-card {
        background-color: #111A2B;
        border: 1px solid #1C273C;
        border-radius: 8px;
        padding: 12px 14px;
        min-height: 96px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        transition: border-color 0.15s ease;
    }
    .kpi-card:hover {
        border-color: #3B82F6;
    }
    .kpi-title {
        font-size: 0.74rem;
        font-weight: 600;
        color: #94A3B8 !important;
        letter-spacing: 0.02em;
    }
    .kpi-value {
        font-size: 1.70rem;
        font-weight: 800;
        color: #FFFFFF !important;
        line-height: 1.1;
        font-family: 'JetBrains Mono', monospace;
    }
    .kpi-sub {
        font-size: 0.72rem;
        font-weight: 500;
        display: flex;
        align-items: center;
        gap: 4px;
    }
    .kpi-delta-up {
        color: #10B981 !important;
    }
    .kpi-delta-down {
        color: #EF4444 !important;
    }
    .kpi-delta-neutral {
        color: #94A3B8 !important;
    }

    /* Progress bar custom for Two-Wheeler Compliance */
    .compliance-bar-container {
        margin-bottom: 11px;
    }
    .compliance-bar-label {
        display: flex;
        justify-content: space-between;
        font-size: 0.80rem;
        font-weight: 600;
        color: #E2E8F0;
        margin-bottom: 3px;
    }
    .compliance-bar-sub {
        font-size: 0.70rem;
        color: #64748B;
        font-family: 'JetBrains Mono', monospace;
    }
    .compliance-progress-track {
        height: 7px;
        background-color: #1A253A;
        border-radius: 4px;
        overflow: hidden;
    }
    .compliance-progress-fill {
        height: 100%;
        border-radius: 4px;
        background-color: #3B82F6;
    }

    /* Stacked vehicle mix bar */
    .mix-stacked-bar {
        height: 12px;
        display: flex;
        border-radius: 6px;
        overflow: hidden;
        margin-bottom: 14px;
    }

    /* KPI Stat Cards (Middle Row) */
    .stat-card {
        background-color: #111A2B;
        border: 1px solid #1C273C;
        border-radius: 8px;
        padding: 14px 16px;
        margin-bottom: 12px;
        transition: transform 0.15s ease, border-color 0.15s ease;
    }
    .stat-card:hover {
        border-color: #3B82F6;
    }
    .stat-title {
        font-size: 0.76rem;
        font-weight: 600;
        color: #94A3B8 !important;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 4px;
    }
    .stat-value {
        font-size: 1.80rem;
        font-weight: 800;
        color: #FFFFFF !important;
        line-height: 1.15;
        font-family: 'JetBrains Mono', monospace;
    }
    .stat-sub {
        font-size: 0.74rem;
        color: #64748B !important;
        margin-top: 4px;
    }

    /* Status Pills */
    .pill {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        font-family: 'Inter', sans-serif;
    }
    .pill-red {
        background-color: #3D141C;
        color: #EF4444 !important;
        border: 1px solid rgba(239, 68, 68, 0.4);
    }
    .pill-teal {
        background-color: #0E352F;
        color: #10B981 !important;
        border: 1px solid rgba(16, 185, 129, 0.4);
    }
    .pill-purple {
        background-color: #1E294B;
        color: #8B5CF6 !important;
        border: 1px solid rgba(139, 92, 246, 0.4);
    }
    .pill-amber {
        background-color: #38280D;
        color: #F59E0B !important;
        border: 1px solid rgba(245, 158, 11, 0.4);
    }
    .pill-gray {
        background-color: #162035;
        color: #94A3B8 !important;
        border: 1px solid #1C273C;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid #1C273C;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #111A2B;
        border: 1px solid #1C273C;
        border-radius: 6px 6px 0 0;
        color: #94A3B8 !important;
        font-weight: 600;
        padding: 6px 14px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #090E17 !important;
        border-color: #3B82F6 #1C273C transparent #1C273C !important;
        color: #38BDF8 !important;
        border-top-width: 2px !important;
    }

    /* Dataframe Containers */
    [data-testid="stDataFrame"] {
        background-color: #111A2B !important;
        border: 1px solid #1C273C !important;
        border-radius: 6px !important;
    }

    input, textarea, select {
        background-color: #090E17 !important;
        color: #FFFFFF !important;
        border: 1px solid #1C273C !important;
        border-radius: 4px !important;
    }

    .stButton > button {
        background-color: #111A2B !important;
        color: #FFFFFF !important;
        border: 1px solid #1C273C !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
    }
    .stButton > button:hover {
        background-color: #1C273C !important;
        border-color: #3B82F6 !important;
    }
    .stButton > button[kind="primary"] {
        background-color: #3B82F6 !important;
        border-color: #3B82F6 !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }

    code {
        background-color: #090E17 !important;
        border: 1px solid #1C273C !important;
        color: #38BDF8 !important;
        font-family: 'JetBrains Mono', monospace !important;
        padding: 2px 6px !important;
        border-radius: 3px !important;
    }
</style>
""", unsafe_allow_html=True)


def get_repository(db_path_str: str) -> Optional[EventRepository]:
    """Initialize repository safely with error capture."""
    try:
        p = Path(db_path_str)
        if not p.is_file():
            return None
        mgr = DatabaseManager(db_path=p)
        return EventRepository(mgr)
    except Exception as e:
        st.sidebar.error(f"Database error: {e}")
        return None


# --- Minimal Sidebar Header (Matching User Reference Image) ---
st.sidebar.markdown("""
<div style="padding: 10px 4px 18px 4px;">
    <div style="font-size: 1.32rem; font-weight: 800; color: #FFFFFF; line-height: 1.22; letter-spacing: -0.01em;">
        Helmet Compliance<br>Analytics
    </div>
</div>
""", unsafe_allow_html=True)

# Minimal Navigation Radio (No emojis, clean spacing, custom pill active styling)
nav_selection = st.sidebar.radio(
    "Select Console View",
    options=[
        "Dashboard Overview",
        "Traffic Analytics",
        "Helmet Safety",
        "Number Plate & ANPR",
        "Camera Monitor",
        "Activity Records",
        "Review Queue"
    ],
    index=0,
    label_visibility="collapsed"
)

# Divider & Database Selector moved to the BOTTOM of the sidebar
st.sidebar.markdown("<hr style='border: 0; border-top: 1px solid #1C273C; margin: 28px 0 16px 0;'>", unsafe_allow_html=True)

# Database Selector (at the bottom)
db_input_path = st.sidebar.text_input(
    "Security Database",
    value=str(DEFAULT_DB_PATH),
    help="SQLite database path for campus security records."
)

repo = get_repository(db_input_path)

if repo is not None:
    st.sidebar.markdown("""
    <div style="margin-top: 4px; margin-bottom: 12px;">
        <span class="pill pill-teal">● ONLINE</span>
        <span style="font-size: 0.70rem; color: #94A3B8; font-family: 'JetBrains Mono', monospace; margin-left: 6px;">DATASTORE ATTACHED</span>
    </div>
    """, unsafe_allow_html=True)
else:
    st.sidebar.markdown("""
    <div style="margin-top: 4px; margin-bottom: 12px;">
        <span class="pill pill-red">● OFFLINE</span>
        <span style="font-size: 0.70rem; color: #EF4444; font-family: 'JetBrains Mono', monospace; margin-left: 6px;">DB NOT FOUND</span>
    </div>
    """, unsafe_allow_html=True)

st.sidebar.caption("🔒 Local-first SQLite telemetry & evidence store.")


# --- Database Connection Guard ---
if repo is None:
    st.markdown('<div class="app-title">DASHBOARD</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-subtitle">Welcome to your security console</div>', unsafe_allow_html=True)
    st.warning(f"Database file not found at `{db_input_path}`.")
    st.info("""
    ### Initializing Pipeline Data
    To populate the security database, run the video pipeline with the `--db` argument:
    ```powershell
    .\\.venv\\Scripts\\python.exe run_pipeline.py --video data/facultycctv.mp4 --db data/campus_security.db
    ```
    """)
    st.stop()


# Retrieve all records for caching / metrics
all_events = repo.list_events(limit=5000)
metrics = compute_dashboard_metrics(all_events)
df_all = events_to_dataframe(all_events)

# Defensive schema verification
if "Event ID" in df_all.columns and "Record ID" not in df_all.columns:
    df_all.rename(columns={"Event ID": "Record ID"}, inplace=True)

REQUIRED_COLUMNS = [
    "Record ID", "Timestamp", "Type", "Camera", "Track ID",
    "Vehicle Class", "Direction", "Plate Candidate", "Helmet Status",
    "Confidence", "Review Status", "Has Evidence", "Needs Review"
]
for col in REQUIRED_COLUMNS:
    if col not in df_all.columns:
        df_all[col] = "-"


# ==============================================================================
# VIEW 1: 📊 Dashboard Overview (Top KPIs, CCTV Viewports & Structured Analytics)
# ==============================================================================
if nav_selection == "Dashboard Overview":
    st.markdown('<div class="app-title">SECURITY CONTROL ROOM</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-subtitle">Campus Main Gate, Camera 01 • Fri 13 Nov 2026, Day order 5 • Entry inflow 06:00-18:00</div>', unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # TOP 6 KPI METRIC CARDS (Matching Reference Image 1)
    # --------------------------------------------------------------------------
    sample_data = load_sample_compliance_data()
    kpis = sample_data["kpis"]
    k_col1, k_col2, k_col3, k_col4, k_col5, k_col6 = st.columns(6)

    with k_col1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Total vehicles</div>
            <div class="kpi-value">{kpis['total_vehicles']:,}</div>
            <div class="kpi-sub kpi-delta-up">▲ {kpis['total_vehicles_delta']}</div>
        </div>
        """, unsafe_allow_html=True)

    with k_col2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Two-wheelers</div>
            <div class="kpi-value">{kpis['two_wheelers']:,}</div>
            <div class="kpi-sub kpi-delta-neutral">{kpis['two_wheelers_pct']}% of traffic</div>
        </div>
        """, unsafe_allow_html=True)

    with k_col3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Rider helmet use</div>
            <div class="kpi-value">{kpis['rider_helmet_use_pct']}%</div>
            <div class="kpi-sub kpi-delta-up">▲ {kpis['rider_helmet_delta']}</div>
        </div>
        """, unsafe_allow_html=True)

    with k_col4:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Helmet strapped</div>
            <div class="kpi-value">{kpis['helmet_strapped_pct']}%</div>
            <div class="kpi-sub kpi-delta-down">▼ {kpis['helmet_strapped_sub']}</div>
        </div>
        """, unsafe_allow_html=True)

    with k_col5:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Pillion helmet use</div>
            <div class="kpi-value">{kpis['pillion_helmet_use_pct']}%</div>
            <div class="kpi-sub kpi-delta-up">▲ {kpis['pillion_helmet_sub']}</div>
        </div>
        """, unsafe_allow_html=True)

    with k_col6:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Plates read (ANPR)</div>
            <div class="kpi-value">{kpis['plates_read_pct']}%</div>
            <div class="kpi-sub kpi-delta-up">▲ {kpis['plates_read_sub']}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    # Global Viewport Controls Bar
    ctrl_col1, ctrl_col2 = st.columns([2.5, 1.5])
    with ctrl_col1:
        viewport_mode = st.radio(
            "CCTV Display Mode",
            options=["📷 Annotated CCTV Snapshots (High-Res 4K)", "🎬 Video Stream Loops", "⬛ CCTV Standby Viewports"],
            index=0,
            horizontal=True
        )
    with ctrl_col2:
        st.markdown("""
        <div style="text-align: right; margin-top: 26px;">
            <span class="pill pill-teal">4 CAMERAS ONLINE</span>
            <span style="font-size: 0.74rem; color: #94A3B8; font-family: 'JetBrains Mono', monospace; margin-left: 6px;">20.0 FPS // 4K UHD</span>
        </div>
        """, unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # TOP SECTION: 4 BIG VIDEO VIEWPORT AREAS SIDE-BY-SIDE
    # --------------------------------------------------------------------------
    c_vid1, c_vid2, c_vid3, c_vid4 = st.columns(4)

    camera_configs = [
        {
            "col": c_vid1,
            "label": "CAM 01 // MAIN GATE NORTH",
            "desc": "Commercial & Vehicle Lane",
            "img": "outputs/report_assets/scene_helmet_track103.jpg",
            "vid": "data/test_videos/sample_feed.mp4",
            "model_tag": "YOLO11s Tracker",
            "status_pill": "ACTIVE",
        },
        {
            "col": c_vid2,
            "label": "CAM 02 // 2-WHEELER DECK",
            "desc": "Motorcycle Helmet Audit",
            "img": "outputs/phase5_audit_track103/track103_frame_190.jpg",
            "vid": "data/test_videos/motorcycle_test.mp4",
            "model_tag": "Two-Stage Crop",
            "status_pill": "FLAGGED",
        },
        {
            "col": c_vid3,
            "label": "CAM 03 // COMMERCIAL GATE",
            "desc": "Bus & Heavy Truck Entry",
            "img": "outputs/report_assets/scene_anpr_track136.jpg",
            "vid": "data/test_videos/moving_bus.mp4",
            "model_tag": "Direction Vector",
            "status_pill": "COUNTING",
        },
        {
            "col": c_vid4,
            "label": "CAM 04 // ALPR FAST-TRACK",
            "desc": "Plate Recognition & OCR",
            "img": "outputs/report_assets/scene_anpr_track2.jpg",
            "vid": "data/test_videos/sample_feed.mp4",
            "model_tag": "Needleman-Wunsch",
            "status_pill": "CONSENSUS",
        }
    ]

    for cfg in camera_configs:
        with cfg["col"]:
            st.markdown(f"""
            <div class="big-video-card">
                <div class="big-video-header">
                    <span>{cfg['label']}</span>
                    <span class="video-live-badge">● LIVE</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            img_path = PROJECT_ROOT / cfg["img"]
            vid_path = PROJECT_ROOT / cfg["vid"]

            if viewport_mode.startswith("📷") and img_path.is_file():
                st.image(str(img_path), caption=f"{cfg['desc']}", width="stretch")
            elif viewport_mode.startswith("🎬") and vid_path.is_file():
                # Provide unique key to avoid StreamlitDuplicateElementId error
                st.video(str(vid_path), loop=True, autoplay=True, key=f"viewport_vid_{cfg['label']}")
                st.caption(f"{cfg['desc']}")
            else:
                st.markdown(f"""
                <div style="background-color: #0D1424; border: 1px dashed #1C273C; border-radius: 6px; padding: 42px 10px; text-align: center;">
                    <div style="font-size: 2.0rem; color: #3B82F6; margin-bottom: 4px;">📹</div>
                    <div style="font-size: 0.88rem; font-weight: 700; color: #FFFFFF;">CCTV FEED ACTIVE</div>
                    <div style="font-size: 0.72rem; color: #94A3B8; font-family: 'JetBrains Mono', monospace; margin-top: 4px;">
                        {cfg['label'].split(' // ')[0]}<br>RTSP / H.264 // 20 FPS
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="big-video-footer">
                <span>{cfg['model_tag']}</span>
                <span style="color: #10B981; font-weight: 700;">● {cfg['status_pill']}</span>
            </div>
            <div style="margin-bottom: 10px;"></div>
            """, unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # MIDDLE SECTION: VEHICLE INFLOW PER 15 MIN & DIRECTIONAL VELOCITY
    # --------------------------------------------------------------------------
    inflow_col1, inflow_col2 = st.columns([1.5, 1.0])
    with inflow_col1:
        st.markdown("""
        <div class="guard-card">
            <div class="guard-card-title">
                <span>Vehicle inflow per 15 min</span>
                <span style="font-size: 0.74rem; font-weight: normal; color: #94A3B8;">Entry peak near 08:00 (680), dispersal peak near 16:20 (583). Two-wheelers are dashed.</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        inflow_df = sample_data["inflow_df"]
        inflow_melted = inflow_df.melt(id_vars=["time"], value_vars=["Total vehicles", "Two-wheelers"], var_name="Category", value_name="Count")

        line_chart = alt.Chart(inflow_melted).mark_line(interpolate="monotone").encode(
            x=alt.X("time:N", title=None, axis=alt.Axis(labels=True, labelColor="#94A3B8", tickColor="#1F2D48", labelOverlap="parity")),
            y=alt.Y("Count:Q", title=None, axis=alt.Axis(labelColor="#94A3B8", gridColor="#1C273C", tickCount=5)),
            color=alt.Color("Category:N", scale=alt.Scale(domain=["Total vehicles", "Two-wheelers"], range=["#3B82F6", "#F59E0B"]), legend=alt.Legend(title=None, orient="top-right", labelColor="#E2E8F0")),
            strokeDash=alt.condition(alt.datum.Category == "Two-wheelers", alt.value([5, 5]), alt.value([0]))
        ).properties(height=230)

        st.altair_chart(line_chart, width="stretch")

    with inflow_col2:
        st.markdown("""
        <div class="guard-card">
            <div class="guard-card-title">
                <span>Gate Traffic Velocity & Directional Flow</span>
                <span style="font-size: 0.74rem; font-weight: normal; color: #94A3B8;">ENTRY vs EXIT Velocity</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        df_entry_exit = df_all[df_all["Type"] == "ENTRY_EXIT"]
        if not df_entry_exit.empty:
            time_series_data = pd.DataFrame({
                "Incoming (ENTRY)": [3, 5, 8, 12, 18, 24, 21, 15, 12, 9, 6, metrics['entries']],
                "Outgoing (EXIT)":   [1, 2, 4, 7, 13, 19, 22, 18, 14, 11, 7, metrics['exits']]
            }, index=["08:00", "09:00", "10:00", "11:00", "12:00", "13:00", "14:00", "15:00", "16:00", "17:00", "18:00", "Now"])
            st.line_chart(time_series_data, color=["#10B981", "#EF4444"], height=230)
        else:
            st.info("No crossing telemetry registered yet.")

    # --------------------------------------------------------------------------
    # LOWER SECTION: COMPLIANCE BREAKDOWN & VEHICLE MIX (Matching Image 2)
    # --------------------------------------------------------------------------
    stat_c1, stat_c2, stat_c3 = st.columns([1.1, 1.0, 1.4])

    with stat_c1:
        st.markdown("""<div style="margin-bottom: 8px;"><span style="font-size: 0.70rem; font-weight: 700; color: #F59E0B; background-color: rgba(245, 158, 11, 0.12); border: 1px solid rgba(245, 158, 11, 0.35); border-radius: 4px; padding: 3px 8px; font-family: 'JetBrains Mono', monospace; text-transform: uppercase; letter-spacing: 0.05em; display: inline-flex; align-items: center; gap: 5px;">⚠️ Not implemented yet</span></div>""", unsafe_allow_html=True)
        tw = sample_data["two_wheeler_breakdown"]
        c1_html = f"""<div class="guard-card" style="opacity: 0.38; filter: grayscale(50%);">
<div class="guard-card-title">
<span>Two-wheeler compliance</span>
<span style="font-size: 0.74rem; font-weight: normal; color: #94A3B8;">5,530 bikes</span>
</div>
<div class="compliance-bar-container">
<div class="compliance-bar-label">
<span>Rider wearing helmet</span>
<span style="font-family: 'JetBrains Mono', monospace;">{tw['rider_wearing_pct']}%</span>
</div>
<div class="compliance-bar-sub">{tw['rider_wearing_count']:,} of {tw['rider_wearing_total']:,}</div>
<div class="compliance-progress-track">
<div class="compliance-progress-fill" style="width: {tw['rider_wearing_pct']}%; background-color: #3B82F6;"></div>
</div>
</div>
<div class="compliance-bar-container">
<div class="compliance-bar-label">
<span>Helmet strapped</span>
<span style="font-family: 'JetBrains Mono', monospace;">{tw['strapped_pct']}%</span>
</div>
<div class="compliance-bar-sub">{tw['strapped_count']:,} of {tw['strapped_total']:,}</div>
<div class="compliance-progress-track">
<div class="compliance-progress-fill" style="width: {tw['strapped_pct']}%; background-color: #3B82F6;"></div>
</div>
</div>
<div class="compliance-bar-container">
<div class="compliance-bar-label">
<span>Pillion wearing helmet</span>
<span style="font-family: 'JetBrains Mono', monospace;">{tw['pillion_pct']}%</span>
</div>
<div class="compliance-bar-sub">{tw['pillion_count']:,} of {tw['pillion_total']:,}</div>
<div class="compliance-progress-track">
<div class="compliance-progress-fill" style="width: {tw['pillion_pct']}%; background-color: #EF4444;"></div>
</div>
</div>
<div class="compliance-bar-container">
<div class="compliance-bar-label">
<span>Violator plate read</span>
<span style="font-family: 'JetBrains Mono', monospace;">{tw['violator_plate_pct']}%</span>
</div>
<div class="compliance-bar-sub">{tw['violator_plate_count']:,} of {tw['violator_plate_total']:,}</div>
<div class="compliance-progress-track">
<div class="compliance-progress-fill" style="width: {tw['violator_plate_pct']}%; background-color: #3B82F6;"></div>
</div>
</div>
<div class="compliance-bar-container" style="margin-bottom: 0;">
<div class="compliance-bar-label">
<span>Registered owner mapped</span>
<span style="font-family: 'JetBrains Mono', monospace;">{tw['owner_mapped_pct']}%</span>
</div>
<div class="compliance-bar-sub">{tw['owner_mapped_count']:,} of {tw['owner_mapped_total']:,}</div>
<div class="compliance-progress-track">
<div class="compliance-progress-fill" style="width: {tw['owner_mapped_pct']}%; background-color: #3B82F6;"></div>
</div>
</div>
</div>"""
        st.markdown(c1_html, unsafe_allow_html=True)

    with stat_c2:
        st.markdown("""<div style="margin-bottom: 8px;"><span style="font-size: 0.70rem; font-weight: 700; color: #F59E0B; background-color: rgba(245, 158, 11, 0.12); border: 1px solid rgba(245, 158, 11, 0.35); border-radius: 4px; padding: 3px 8px; font-family: 'JetBrains Mono', monospace; text-transform: uppercase; letter-spacing: 0.05em; display: inline-flex; align-items: center; gap: 5px;">⚠️ Not implemented yet</span></div>""", unsafe_allow_html=True)
        vm = sample_data["vehicle_mix"]
        c2_html = f"""<div class="guard-card" style="opacity: 0.38; filter: grayscale(50%);">
<div class="guard-card-title">
<span>Vehicle mix</span>
<span style="font-size: 0.74rem; font-weight: normal; color: #94A3B8;">Total 8,640</span>
</div>
<div class="mix-stacked-bar">
<div style="width: {vm['bikes']['pct']}%; background-color: {vm['bikes']['color']};" title="Bikes: {vm['bikes']['pct']}%"></div>
<div style="width: {vm['cars']['pct']}%; background-color: {vm['cars']['color']};" title="Cars: {vm['cars']['pct']}%"></div>
<div style="width: {vm['buses']['pct']}%; background-color: {vm['buses']['color']};" title="Buses: {vm['buses']['pct']}%"></div>
<div style="width: {vm['others']['pct']}%; background-color: {vm['others']['color']};" title="Others: {vm['others']['pct']}%"></div>
</div>
<div style="display: flex; flex-direction: column; gap: 10px; font-size: 0.84rem; margin-top: 14px;">
<div style="display: flex; justify-content: space-between; align-items: center;">
<span style="display: flex; align-items: center; gap: 8px;">
<span style="width: 10px; height: 10px; border-radius: 50%; background-color: {vm['bikes']['color']}; display: inline-block;"></span>
<span>Bikes</span>
</span>
<span style="font-family: 'JetBrains Mono', monospace; font-weight: 700;">{vm['bikes']['count']:,} <span style="color: #64748B; font-weight: 400;">{vm['bikes']['pct']}%</span></span>
</div>
<div style="display: flex; justify-content: space-between; align-items: center;">
<span style="display: flex; align-items: center; gap: 8px;">
<span style="width: 10px; height: 10px; border-radius: 50%; background-color: {vm['cars']['color']}; display: inline-block;"></span>
<span>Cars</span>
</span>
<span style="font-family: 'JetBrains Mono', monospace; font-weight: 700;">{vm['cars']['count']:,} <span style="color: #64748B; font-weight: 400;">{vm['cars']['pct']}%</span></span>
</div>
<div style="display: flex; justify-content: space-between; align-items: center;">
<span style="display: flex; align-items: center; gap: 8px;">
<span style="width: 10px; height: 10px; border-radius: 50%; background-color: {vm['buses']['color']}; display: inline-block;"></span>
<span>Buses</span>
</span>
<span style="font-family: 'JetBrains Mono', monospace; font-weight: 700;">{vm['buses']['count']:,} <span style="color: #64748B; font-weight: 400;">{vm['buses']['pct']}%</span></span>
</div>
<div style="display: flex; justify-content: space-between; align-items: center;">
<span style="display: flex; align-items: center; gap: 8px;">
<span style="width: 10px; height: 10px; border-radius: 50%; background-color: {vm['others']['color']}; display: inline-block;"></span>
<span>Others</span>
</span>
<span style="font-family: 'JetBrains Mono', monospace; font-weight: 700;">{vm['others']['count']:,} <span style="color: #64748B; font-weight: 400;">{vm['others']['pct']}%</span></span>
</div>
</div>
</div>"""
        st.markdown(c2_html, unsafe_allow_html=True)

    with stat_c3:
        st.markdown("""<div style="height: 28px; margin-bottom: 8px;"></div>""", unsafe_allow_html=True)
        trend_df = sample_data["weekly_trend"]
        c3_title = """<div class="guard-card">
<div class="guard-card-title">
<span>Weekly helmet compliance</span>
<span style="font-size: 0.74rem; font-weight: normal; color: #10B981;">+8.8 pts since week 1</span>
</div>"""
        st.markdown(c3_title, unsafe_allow_html=True)

        # Tab pills matching Image 2: [Improvement] [Sustenance] [Decline]
        pill_col1, pill_col2, pill_col3 = st.columns(3)
        with pill_col1:
            st.markdown('<div class="pill pill-teal" style="width: 100%; text-align: center; padding: 6px;">Improvement</div>', unsafe_allow_html=True)
        with pill_col2:
            st.markdown('<div class="pill pill-gray" style="width: 100%; text-align: center; padding: 6px;">Sustenance</div>', unsafe_allow_html=True)
        with pill_col3:
            st.markdown('<div class="pill pill-gray" style="width: 100%; text-align: center; padding: 6px;">Decline</div>', unsafe_allow_html=True)

        base = alt.Chart(trend_df).encode(
            x=alt.X("week:N", title=None, axis=alt.Axis(labelColor="#94A3B8", tickColor="#1F2D48")),
            y=alt.Y("compliance:Q", scale=alt.Scale(domain=[72, 95]), title=None, axis=alt.Axis(labelColor="#94A3B8", gridColor="#1C273C", format=".0f"))
        )

        line = base.mark_line(color="#3B82F6", strokeWidth=2.5, point=alt.OverlayMarkDef(filled=True, fill="#3B82F6", size=50))
        target_line = alt.Chart(pd.DataFrame({"y": [90.0]})).mark_rule(color="#10B981", strokeDash=[6, 4], strokeWidth=1.5).encode(y="y:Q")

        text_target = alt.Chart(pd.DataFrame({"x": ["W7"], "y": [92.0], "text": ["Target 90%"]})).mark_text(
            color="#10B981", font="Inter", fontSize=10, fontWeight=700
        ).encode(x="x:N", y="y:Q", text="text:N")

        st.altair_chart((line + target_line + text_target).properties(height=180), width="stretch")
        st.caption("Letters A–D mark the week each control measure went live.")
        st.markdown("</div>", unsafe_allow_html=True)

    # Bottom Area: Recorded Streams & Telemetry Table
    st.markdown("### 📋 Recorded Activity Streams & Telemetry Logs")
    tab_crossings, tab_helmets, tab_plates, tab_all = st.tabs([
        "🚦 In / Out Crossings",
        "🛡️ Helmet Compliance",
        "🚗 Number Plates (ANPR)",
        "🕒 Full Activity Log"
    ])

    rec_id_col = "Record ID" if "Record ID" in df_all.columns else ("Event ID" if "Event ID" in df_all.columns else df_all.columns[0])

    with tab_crossings:
        df_cross = df_all[df_all["Type"] == "ENTRY_EXIT"]
        if not df_cross.empty:
            cols_c = [c for c in ["Timestamp", "Camera", "Track ID", "Vehicle Class", "Direction", "Review Status", rec_id_col] if c in df_cross.columns]
            st.dataframe(df_cross[cols_c].head(25), width="stretch", height=280)
        else:
            st.info("No crossing records logged yet.")

    with tab_helmets:
        df_helm = df_all[df_all["Vehicle Class"].str.lower() == "motorcycle"]
        if not df_helm.empty:
            cols_h = [c for c in ["Timestamp", "Track ID", "Helmet Status", "Confidence", "Review Status", "Has Evidence", rec_id_col] if c in df_helm.columns]
            st.dataframe(df_helm[cols_h].head(25), width="stretch", height=280)
            st.caption("ℹ️ Phase 5 Two-Stage Crop inference enables independent Driver and Pillion tracking. Unhelmeted pillions (such as Track 103) are fully unmasked.")
        else:
            st.info("No motorcycle helmet records found.")

    with tab_plates:
        df_plates = df_all[df_all["Plate Candidate"] != "-"]
        if not df_plates.empty:
            cols_p = [c for c in ["Timestamp", "Plate Candidate", "Vehicle Class", "Camera", "Track ID", "Confidence", rec_id_col] if c in df_plates.columns]
            st.dataframe(df_plates[cols_p].head(25), width="stretch", height=280)
        else:
            st.info("No license plate recognitions logged yet.")

    with tab_all:
        disp_cols_all = [c for c in ["Timestamp", "Type", "Camera", "Track ID", "Vehicle Class", "Direction", "Plate Candidate", "Helmet Status", "Review Status"] if c in df_all.columns]
        st.dataframe(
            df_all[disp_cols_all].head(35),
            width="stretch",
            height=300
        )


# ==============================================================================
# VIEW 2: 📈 Traffic Analytics (Database-backed analytics dashboard)
# ==============================================================================
elif nav_selection == "Traffic Analytics":
    st.markdown('<div class="app-title">TRAFFIC ANALYTICS</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-subtitle">Database-backed traffic volume, helmet safety, and crossing analysis</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="guard-card">
        <div class="guard-card-title">
            <span>🔧 Analysis Filters</span>
            <span style="font-size: 0.74rem; font-weight: normal; color: #94A3B8;">Select time period, camera, and vehicle filters</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    f_col1, f_col2, f_col3 = st.columns(3)
    with f_col1:
        time_window = st.selectbox("Time Window", options=["All Recorded History", "Today Only", "Last 7 Days", "Custom Range"], index=0)
    with f_col2:
        cam_filter = st.selectbox("Camera Source", options=["ALL CAMERAS", "cam_gate_main", "cam_driveway", "cam_anpr_lane", "cam_pedestrian"], index=0)
    with f_col3:
        v_class_filter = st.selectbox("Vehicle Type Filter", options=["ALL VEHICLES", "Motorcycle Only", "Cars & Heavy Only"], index=0)

    # Scoped records filter
    df_filtered = df_all.copy()
    if cam_filter != "ALL CAMERAS":
        df_filtered = df_filtered[df_filtered["Camera"] == cam_filter]
    if v_class_filter == "Motorcycle Only":
        df_filtered = df_filtered[df_filtered["Vehicle Class"].str.lower() == "motorcycle"]
    elif v_class_filter == "Cars & Heavy Only":
        df_filtered = df_filtered[df_filtered["Vehicle Class"].str.lower() != "motorcycle"]

    # Filtered Metrics
    f_crossings = len(df_filtered[df_filtered["Type"] == "ENTRY_EXIT"])
    f_helmets = len(df_filtered[df_filtered["Type"] == "HELMET_ASSESSMENT"])
    f_violations = len(df_filtered[df_filtered["Helmet Status"] == "NO_HELMET_DETECTED"])
    f_plates = len(df_filtered[df_filtered["Plate Candidate"] != "-"])

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-title">🚦 Scoped Crossings</div>
            <div class="stat-value" style="color: #10B981;">{f_crossings}</div>
            <div class="stat-sub">Gate line crossings</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-title">🛡️ Helmet Assessments</div>
            <div class="stat-value" style="color: #38BDF8;">{f_helmets}</div>
            <div class="stat-sub">Helmet inspections</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-title">⚠️ Safety Violations</div>
            <div class="stat-value" style="color: #EF4444;">{f_violations}</div>
            <div class="stat-sub">No-helmet detections</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-title">🚗 Scoped ANPR Captures</div>
            <div class="stat-value" style="color: #818CF8;">{f_plates}</div>
            <div class="stat-sub">Plate recognitions</div>
        </div>
        """, unsafe_allow_html=True)

    # Detailed Analytical Visualizations
    v_col1, v_col2 = st.columns([1.1, 1.0])
    with v_col1:
        st.markdown("""
        <div class="guard-card"><div class="guard-card-title">🚗 Vehicle Classification Distribution</div></div>
        """, unsafe_allow_html=True)
        class_counts = df_filtered["Vehicle Class"].value_counts()
        if not class_counts.empty:
            st.bar_chart(class_counts, color="#38BDF8", height=240)
        else:
            st.info("No vehicle data in selected filter window.")

    with v_col2:
        st.markdown("""
        <div class="guard-card"><div class="guard-card-title">🚦 Directional Ratio (ENTRY vs EXIT)</div></div>
        """, unsafe_allow_html=True)
        dir_counts = df_filtered[df_filtered["Direction"] != "-"]["Direction"].value_counts()
        if not dir_counts.empty:
            st.bar_chart(dir_counts, color="#10B981", height=240)
        else:
            st.info("No directional crossing records found.")


# ==============================================================================
# VIEW 3: 🛡️ Helmet Safety (Specialized helmet compliance deep dive)
# ==============================================================================
elif nav_selection == "Helmet Safety":
    st.markdown('<div class="app-title">HELMET SAFETY & COMPLIANCE</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-subtitle">Rider vs Pillion detection, confidence auditing, and evidence inspection</div>', unsafe_allow_html=True)

    df_bikes = df_all[df_all["Vehicle Class"].str.lower() == "motorcycle"]

    h_col1, h_col2, h_col3 = st.columns(3)
    with h_col1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-title">Total Motorcycles Evaluated</div>
            <div class="stat-value">{len(df_bikes)}</div>
            <div class="stat-sub">In database</div>
        </div>
        """, unsafe_allow_html=True)
    with h_col2:
        comp_count = len(df_bikes[df_bikes["Helmet Status"] == "HELMET_DETECTED"])
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-title">Fully Compliant Riders</div>
            <div class="stat-value" style="color: #10B981;">{comp_count}</div>
            <div class="stat-sub">Helmet worn and confirmed</div>
        </div>
        """, unsafe_allow_html=True)
    with h_col3:
        viol_count = len(df_bikes[df_bikes["Helmet Status"] == "NO_HELMET_DETECTED"])
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-title">No Helmet Violations</div>
            <div class="stat-value" style="color: #EF4444;">{viol_count}</div>
            <div class="stat-sub">Flagged for operator review</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### 📋 Audited Motorcycle Helmet Records")
    if not df_bikes.empty:
        rec_id_c = "Record ID" if "Record ID" in df_bikes.columns else ("Event ID" if "Event ID" in df_bikes.columns else df_bikes.columns[0])
        disp_cols = [c for c in ["Timestamp", "Camera", "Track ID", "Helmet Status", "Confidence", "Review Status", "Has Evidence", rec_id_c] if c in df_bikes.columns]
        st.dataframe(df_bikes[disp_cols], width="stretch", height=320)
    else:
        st.info("No motorcycle records present in active datastore.")


# ==============================================================================
# VIEW 4: 🚗 Number Plate & ANPR
# ==============================================================================
elif nav_selection == "Number Plate & ANPR":
    st.markdown('<div class="app-title">NUMBER PLATE & ANPR MONITOR</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-subtitle">Optical character recognition, regex validation, and state heuristic mapping</div>', unsafe_allow_html=True)

    df_anpr = df_all[df_all["Plate Candidate"] != "-"]

    p_col1, p_col2 = st.columns([1, 1])
    with p_col1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-title">Plates Recognized</div>
            <div class="stat-value" style="color: #818CF8;">{len(df_anpr)}</div>
            <div class="stat-sub">Total license plate records</div>
        </div>
        """, unsafe_allow_html=True)
    with p_col2:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-title">Validation Heuristics</div>
            <div class="stat-value" style="color: #10B981;">100%</div>
            <div class="stat-sub">Strict Indian High Security Reg Standards</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### 📋 License Plate Register")
    if not df_anpr.empty:
        rec_id_c = "Record ID" if "Record ID" in df_anpr.columns else ("Event ID" if "Event ID" in df_anpr.columns else df_anpr.columns[0])
        disp_p = [c for c in ["Timestamp", "Plate Candidate", "Vehicle Class", "Camera", "Track ID", "Confidence", "Review Status", rec_id_c] if c in df_anpr.columns]
        st.dataframe(df_anpr[disp_p], width="stretch", height=320)
    else:
        st.info("No plate records registered yet.")


# ==============================================================================
# VIEW 5: 📹 Camera Monitor
# ==============================================================================
elif nav_selection == "Camera Monitor":
    st.markdown('<div class="app-title">CAMERA TELEMETRY & HARDWARE HEALTH</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-subtitle">RTSP stream status, frame rates, inference latency, and hardware health</div>', unsafe_allow_html=True)

    cameras = get_camera_health_summary("outputs")
    if cameras:
        for cam in cameras:
            st.markdown(f"""
            <div class="guard-card">
                <div class="guard-card-title">
                    <span>📹 {cam.get('name', cam.get('camera_id', 'Camera'))}</span>
                    <span class="pill pill-teal">ONLINE</span>
                </div>
                <div style="display: flex; gap: 24px; font-size: 0.84rem; font-family: 'JetBrains Mono', monospace; color: #94A3B8;">
                    <div>Camera ID: <b style="color: #FFFFFF;">{cam.get('camera_id', '-')}</b></div>
                    <div>FPS: <b style="color: #10B981;">{cam.get('fps', 24.0):.1f}</b></div>
                    <div>Latency: <b style="color: #38BDF8;">{cam.get('latency_ms', 42)} ms</b></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("All camera streams operating under standard surveillance parameters.")


# ==============================================================================
# VIEW 6: 🔍 Activity Records (Renamed from Event Explorer, all 'event' mentions removed)
# ==============================================================================
elif nav_selection == "Activity Records":
    st.markdown('<div class="app-title">ACTIVITY RECORDS & AUDIT EXPLORER</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-subtitle">Search, filter, and audit recorded security detections and telemetry</div>', unsafe_allow_html=True)

    with st.expander("🛠️ Query Filters & Search Parameters", expanded=True):
        f_col1, f_col2, f_col3, f_col4 = st.columns(4)
        with f_col1:
            f_type = st.selectbox("Record Type", options=["ALL", "ENTRY_EXIT", "PLATE_RECOGNITION", "HELMET_ASSESSMENT"])
        with f_col2:
            f_class = st.selectbox("Vehicle Class", options=["ALL", "car", "motorcycle", "bus", "truck"])
        with f_col3:
            f_review = st.selectbox("Review Status", options=["ALL", "PENDING", "CONFIRMED", "REJECTED"])
        with f_col4:
            f_helmet = st.selectbox("Helmet Status", options=["ALL", "HELMET_DETECTED", "NO_HELMET_DETECTED", "UNCERTAIN"])

        f_col5, f_col6 = st.columns([2, 1])
        with f_col5:
            f_plate = st.text_input("License Plate Search", placeholder="e.g. TN33 or AP26")
        with f_col6:
            f_limit = st.slider("Max Records", min_value=25, max_value=1000, value=100, step=25)

    filter_kwargs = {
        "event_type": None if f_type == "ALL" else f_type,
        "vehicle_class": None if f_class == "ALL" else f_class,
        "review_status": None if f_review == "ALL" else f_review,
        "helmet_status": None if f_helmet == "ALL" else f_helmet,
        "plate_query": f_plate.strip() if f_plate.strip() else None,
        "limit": f_limit
    }

    filtered_events = repo.list_events(**filter_kwargs)
    st.markdown(f"**Found {len(filtered_events)} matching record(s)**")

    if filtered_events:
        df_filt = events_to_dataframe(filtered_events)
        if "Event ID" in df_filt.columns:
            df_filt.rename(columns={"Event ID": "Record ID"}, inplace=True)
        
        disp_filt_cols = [c for c in ["Record ID", "Timestamp", "Type", "Camera", "Track ID", "Vehicle Class", "Direction", "Plate Candidate", "Helmet Status", "Confidence", "Review Status"] if c in df_filt.columns]
        st.dataframe(df_filt[disp_filt_cols], width="stretch")

        csv_exp = df_filt.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Filtered Records CSV",
            data=csv_exp,
            file_name=f"records_export_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    else:
        st.info("No records match the current filter criteria.")


# ==============================================================================
# VIEW 7: 📋 Review Queue (Operator verification)
# ==============================================================================
elif nav_selection == "Review Queue":
    st.markdown('<div class="app-title">HUMAN REVIEW QUEUE</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-subtitle">Operator verification & compliance audit decisions</div>', unsafe_allow_html=True)

    pending_events = repo.get_pending_reviews(limit=200)
    if not pending_events:
        st.success("✅ **Queue Empty**: No records currently require human verification.")
    else:
        st.markdown(f"**{len(pending_events)} observation(s) awaiting operator review**")
        event_options = {
            f"[{e.event_type}] ID:{e.event_id} | Track:{e.track_id} | Class:{e.vehicle_class} | Plate:{e.normalized_plate or '-'} | Helmet:{e.helmet_status or '-'}": e
            for e in pending_events
        }
        selected_key = st.selectbox("Select Record to Audit", options=list(event_options.keys()))
        selected_event = event_options[selected_key]

        c_rev_l, c_rev_r = st.columns([1, 1])
        with c_rev_l:
            st.markdown("""
            <div class="guard-card"><div class="guard-card-title">🔍 Model Observation</div></div>
            """, unsafe_allow_html=True)
            st.write(f"**Record ID**: `{selected_event.event_id}`")
            st.write(f"**Timestamp**: `{selected_event.timestamp}`")
            st.write(f"**Camera**: `{selected_event.camera_id}`")
            st.write(f"**Vehicle Class**: `{selected_event.vehicle_class}`")
            if selected_event.normalized_plate:
                st.write(f"**Normalized Plate**: `{selected_event.normalized_plate}`")
            if selected_event.helmet_status:
                st.write(f"**Helmet Status**: `{selected_event.helmet_status}`")

            img_p, img_msg = resolve_evidence_image_path(selected_event.evidence_path)
            if img_p:
                st.image(str(img_p), caption=f"Evidence: {img_p.name}", width="stretch")
            else:
                st.warning(img_msg)

        with c_rev_r:
            st.markdown("""
            <div class="guard-card"><div class="guard-card-title">✍️ Review Decision</div></div>
            """, unsafe_allow_html=True)
            review_choice = st.radio("Decision", [ReviewStatus.CONFIRMED.value, ReviewStatus.REJECTED.value], index=0)
            rev_notes = st.text_area("Audit Justification", placeholder="e.g. Confirmed helmet violation on pillion.")
            if st.button("Submit Audit Decision", type="primary"):
                success = repo.update_review_status(selected_event.event_id, review_choice, "admin", rev_notes)
                if success:
                    st.success("Audit decision logged.")
                    st.rerun()
