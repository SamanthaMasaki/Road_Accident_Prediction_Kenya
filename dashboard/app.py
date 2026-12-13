from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import plotly.express as px
import plotly.graph_objects as go
import geopandas as gpd
import folium
from streamlit_folium import st_folium

warnings.filterwarnings("ignore")


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Kenya Road Accident Intelligence System",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
MAPS_DIR = OUTPUT_DIR / "maps"
REPORTS_DIR = OUTPUT_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"

FEATURE_FILE = DATA_DIR / "reported_crash_feature_dataset.csv"
ROAD_SEGMENT_MAP_FILE = (
    DATA_DIR / "road_segments_historical_crash_intensity.gpkg"
)

MAP_FILES = {
    "Accident Distribution": MAPS_DIR / "final_accident_distribution_map.html",
    "Accident Heatmap": MAPS_DIR / "final_accident_heatmap.html",
    "Historical Concentration": MAPS_DIR / "final_accident_concentration_map.html",
    "Top 20 Concentration Areas": MAPS_DIR / "final_top_20_accident_concentration_areas.html"
}

TOP_GRIDS_FILE = REPORTS_DIR / "final_top_20_reported_accident_grids.csv"
SUMMARY_FILE = REPORTS_DIR / "final_project_summary_statistics.csv"
COVERAGE_FILE = REPORTS_DIR / "final_geographical_coverage_summary.csv"
CONCENTRATION_FILE = REPORTS_DIR / "final_spatial_concentration_summary.csv"
EVALUATION_FILE = REPORTS_DIR / "notebook9_holdout_evaluation_metrics.csv"
PREDICTIONS_FILE = REPORTS_DIR / "notebook9_actual_vs_predicted.csv"
MODEL_COMPARISON_FILE = REPORTS_DIR / "notebook9_holdout_model_comparison.csv"
FORECAST_FILE = REPORTS_DIR / "next_month_report_count_forecast.csv"
MODEL_FILE = MODELS_DIR / "evaluated_monthly_report_forecast_model.joblib"
METHODOLOGY_FILE = REPORTS_DIR / "final_methodology_and_limitations.json"



# ============================================================
# 2. PROFESSIONAL HIGH-CONTRAST DASHBOARD DESIGN
# ============================================================

st.markdown(
    """
    <style>

    /* -----------------------------------------------------
       GLOBAL COLOURS
    ----------------------------------------------------- */

    :root {
        --navy: #10243A;
        --navy-light: #183B5B;
        --teal: #087E8B;
        --teal-light: #D9F0F0;
        --green: #16803C;
        --amber: #F4B942;
        --coral: #D95D39;
        --background: #F1F5F9;
        --white: #FFFFFF;
        --text: #243447;
        --muted: #526174;
        --border: #CBD5E1;
    }

    /* Main application background */

    .stApp {
        background: #F1F5F9;
        color: #243447;
    }

    /* Main content area */

    [data-testid="stMain"] {
        background: #F1F5F9;
    }

    [data-testid="stMainBlockContainer"] {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    /* Global text visibility */

    html, body, [class*="css"], p, label, li {
        color: #243447;
    }

    [data-testid="stMarkdownContainer"] p {
        color: #243447;
    }

    h1, h2, h3, h4, h5, h6 {
        color: #10243A !important;
        font-weight: 750 !important;
    }

    /* Secondary text */

    .stCaption, small {
        color: #526174 !important;
    }

    /* -----------------------------------------------------
       SIDEBAR
    ----------------------------------------------------- */

    [data-testid="stSidebar"] {
        background: #10243A;
        border-right: 2px solid #087E8B;
    }

    [data-testid="stSidebar"] * {
        color: #FFFFFF !important;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #DCE7F2 !important;
    }

    [data-testid="stSidebar"] hr {
        border-color: #49627B;
    }

    /* Navigation radio buttons */

    [data-testid="stSidebar"] [role="radiogroup"] label {
        background: transparent;
        border-radius: 8px;
        padding: 8px 10px;
        margin-bottom: 5px;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: #183B5B;
    }

    [data-testid="stSidebar"] [role="radiogroup"] p {
        color: #FFFFFF !important;
        font-weight: 600;
    }

    /* -----------------------------------------------------
       HEADER
    ----------------------------------------------------- */

    .main-header {
        background: linear-gradient(
            115deg,
            #10243A 0%,
            #183B5B 65%,
            #087E8B 100%
        );
        padding: 32px 36px;
        border-radius: 18px;
        color: #FFFFFF;
        margin-bottom: 25px;
        box-shadow: 0 8px 25px rgba(16, 36, 58, 0.15);
    }

    .main-header h1 {
        font-size: 30px;
        font-weight: 800;
        margin: 0;
        color: #FFFFFF !important;
    }

    .main-header p {
        color: #E2F0F5 !important;
    }

    /* -----------------------------------------------------
       METRIC CARDS
    ----------------------------------------------------- */

    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-left: 5px solid #087E8B;
        border-radius: 12px;
        padding: 17px 19px;
        box-shadow: 0 3px 12px rgba(16, 36, 58, 0.06);
    }

    [data-testid="stMetricLabel"] {
        color: #526174 !important;
        font-weight: 700 !important;
    }

    [data-testid="stMetricValue"] {
        color: #10243A !important;
        font-size: 28px !important;
        font-weight: 800 !important;
    }

    [data-testid="stMetricDelta"] {
        color: #16803C !important;
    }

    /* -----------------------------------------------------
       CONTENT CARDS
    ----------------------------------------------------- */

    .content-card {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 14px;
        padding: 22px;
        margin-bottom: 18px;
        box-shadow: 0 3px 12px rgba(16, 36, 58, 0.05);
    }

    /* -----------------------------------------------------
       SECTION HEADINGS
    ----------------------------------------------------- */

    .section-heading {
        color: #10243A;
        font-size: 23px;
        font-weight: 800;
        margin-bottom: 6px;
    }

    .section-description {
        color: #526174;
        font-size: 14px;
        margin-bottom: 20px;
    }

    /* -----------------------------------------------------
       NOTICE PANELS
    ----------------------------------------------------- */

    .notice-panel {
        background: #E5F1F7;
        border-left: 5px solid #087E8B;
        border-radius: 9px;
        padding: 17px 20px;
        margin: 15px 0 22px 0;
        color: #10243A !important;
        font-size: 14px;
        line-height: 1.7;
    }

    .notice-panel b {
        color: #10243A !important;
    }

    /* -----------------------------------------------------
       BUTTONS
    ----------------------------------------------------- */

    .stButton > button,
    .stDownloadButton > button {
        background: #087E8B;
        color: #FFFFFF !important;
        border: 1px solid #087E8B;
        border-radius: 9px;
        font-weight: 750;
        min-height: 43px;
        transition: 0.2s ease;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        background: #065F69;
        color: #FFFFFF !important;
        border-color: #065F69;
    }

    .stButton > button p,
    .stDownloadButton > button p {
        color: #FFFFFF !important;
    }

    /* -----------------------------------------------------
       INPUTS AND SELECT BOXES
    ----------------------------------------------------- */

    .stTextInput input,
    .stNumberInput input,
    .stDateInput input,
    .stTextArea textarea {
        background: #FFFFFF !important;
        color: #10243A !important;
        border: 1px solid #94A3B8 !important;
        border-radius: 8px;
    }

    .stSelectbox div[data-baseweb="select"] > div,
    .stMultiSelect div[data-baseweb="select"] > div {
        background: #FFFFFF !important;
        color: #10243A !important;
        border: 1px solid #94A3B8 !important;
    }

    .stSelectbox div,
    .stMultiSelect div {
        color: #10243A;
    }

    [data-baseweb="popover"] {
        background: #FFFFFF !important;
    }

    [data-baseweb="menu"] {
        background: #FFFFFF !important;
    }

    [role="option"] {
        color: #10243A !important;
        background: #FFFFFF !important;
    }

    [role="option"]:hover {
        background: #D9F0F0 !important;
    }

    /* -----------------------------------------------------
       DATA TABLES
    ----------------------------------------------------- */

    [data-testid="stDataFrame"] {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 10px;
        overflow: hidden;
    }

    /* -----------------------------------------------------
       TABS
    ----------------------------------------------------- */

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }

    .stTabs [data-baseweb="tab"] {
        background: #E2E8F0;
        border-radius: 7px 7px 0 0;
        color: #243447 !important;
        font-weight: 700;
    }

    .stTabs [aria-selected="true"] {
        background: #087E8B !important;
        color: #FFFFFF !important;
    }

    /* -----------------------------------------------------
       EXPANDERS
    ----------------------------------------------------- */

    [data-testid="stExpander"] {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 10px;
    }

    [data-testid="stExpander"] summary {
        color: #10243A !important;
        font-weight: 700;
    }

    /* -----------------------------------------------------
       ALERTS
    ----------------------------------------------------- */

    [data-testid="stAlert"] {
        border-radius: 10px;
        border: 1px solid #CBD5E1;
    }

    /* -----------------------------------------------------
       DIVIDERS
    ----------------------------------------------------- */

    hr {
        border-color: #CBD5E1 !important;
    }

    /* -----------------------------------------------------
       CHART CONTAINERS
    ----------------------------------------------------- */

    [data-testid="stPlotlyChart"] {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 12px;
        padding: 8px;
        box-shadow: 0 2px 9px rgba(16, 36, 58, 0.04);
    }

    /* -----------------------------------------------------
       FOOTER
    ----------------------------------------------------- */

    .dashboard-footer {
        text-align: center;
        color: #526174;
        font-size: 12px;
        padding: 20px;
        border-top: 1px solid #CBD5E1;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def file_exists(path):
    return path.exists() and path.is_file()


def read_csv_safely(path):
    if not file_exists(path):
        return pd.DataFrame()

    try:
        return pd.read_csv(path)
    except Exception as error:
        st.warning(f"Could not read {path.name}: {error}")
        return pd.DataFrame()


def find_column(data, candidates):
    """Find a column without depending on capitalisation."""

    if data.empty:
        return None

    lookup = {str(c).lower().strip(): c for c in data.columns}

    for candidate in candidates:
        if candidate.lower().strip() in lookup:
            return lookup[candidate.lower().strip()]

    return None


def get_date_column(data):
    return find_column(
        data,
        [
            "crash_datetime",
            "date_time",
            "datetime",
            "date",
            "crash_date",
            "Date DD/MM/YYYY"
        ]
    )


def get_latitude_column(data):
    return find_column(
        data,
        ["latitude", "lat", "Latitude", "LATITUDE"]
    )


def get_longitude_column(data):
    return find_column(
        data,
        ["longitude", "lon", "lng", "Longitude", "LONGITUDE"]
    )


def get_accident_data():
    if not file_exists(FEATURE_FILE):
        return pd.DataFrame()

    data = read_csv_safely(FEATURE_FILE)

    if data.empty:
        return data

    date_col = get_date_column(data)

    if date_col:
        data["_dashboard_date"] = pd.to_datetime(
            data[date_col],
            errors="coerce",
            dayfirst=True
        )

    year_col = find_column(data, ["year"])

    if "_dashboard_date" in data.columns:
        if year_col is None:
            data["year"] = data["_dashboard_date"].dt.year
            year_col = "year"

        month_col = find_column(data, ["month"])

        if month_col is None:
            data["month"] = data["_dashboard_date"].dt.month

    elif year_col is not None:
        data[year_col] = pd.to_numeric(
            data[year_col], errors="coerce"
        )

    lat_col = get_latitude_column(data)
    lon_col = get_longitude_column(data)

    if lat_col:
        data[lat_col] = pd.to_numeric(
            data[lat_col], errors="coerce"
        )

    if lon_col:
        data[lon_col] = pd.to_numeric(
            data[lon_col], errors="coerce"
        )

    return data


def make_metric(label, value, note=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def section_title(title, description=None):
    st.markdown(
        f'<div class="section-heading">{title}</div>',
        unsafe_allow_html=True
    )

    if description:
        st.markdown(
            f'<div class="section-description">{description}</div>',
            unsafe_allow_html=True
        )


def show_map(map_name):
    map_path = MAP_FILES.get(map_name)

    if map_path and file_exists(map_path):
        with open(map_path, "r", encoding="utf-8") as file:
            html = file.read()

        components.html(
            html,
            height=650,
            scrolling=True
        )
    else:
        st.warning(
            f"The map file for '{map_name}' was not found. "
            "Check the outputs/maps folder."
        )


def format_number(value):
    try:
        return f"{int(value):,}"
    except (ValueError, TypeError, OverflowError):
        return "N/A"


def show_empty_message(message):
    st.info(message)


def make_download_button(data, filename, label):
    if not data.empty:
        st.download_button(
            label=label,
            data=data.to_csv(index=False).encode("utf-8"),
            file_name=filename,
            mime="text/csv"
        )


# ============================================================
# 4. LOAD PROJECT DATA
# ============================================================

@st.cache_data(show_spinner="Loading accident records...")
def load_main_dataset():
    return get_accident_data()


@st.cache_data(show_spinner=False)
def load_report(path_string):
    return read_csv_safely(Path(path_string))


accidents = load_main_dataset()

top_grids = load_report(str(TOP_GRIDS_FILE))
project_summary = load_report(str(SUMMARY_FILE))
coverage = load_report(str(COVERAGE_FILE))
concentration = load_report(str(CONCENTRATION_FILE))
evaluation = load_report(str(EVALUATION_FILE))
predictions = load_report(str(PREDICTIONS_FILE))
model_comparison = load_report(str(MODEL_COMPARISON_FILE))
forecast = load_report(str(FORECAST_FILE))


# ============================================================
# 5. DATA PREPARATION
# ============================================================

lat_col = get_latitude_column(accidents)
lon_col = get_longitude_column(accidents)
year_col = find_column(accidents, ["year"])
month_col = find_column(accidents, ["month"])
date_col = get_date_column(accidents)

if not accidents.empty and lat_col and lon_col:

    accidents = accidents.dropna(
        subset=[lat_col, lon_col]
    ).copy()

    accidents = accidents[
        accidents[lat_col].between(-5, 6)
        & accidents[lon_col].between(33, 42)
    ].copy()




# ============================================================
# 6. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding: 12px 0 22px 0;">
            <div style="font-size:30px;">🛣️</div>
            <div style="font-size:19px;font-weight:800;">
                KENYA ROAD
            </div>
            <div style="font-size:19px;font-weight:800;">
                INTELLIGENCE
            </div>
            <div style="font-size:10px;color:#AFC0D6;">
                ACCIDENT ANALYTICS & RISK MAPPING
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
           "Executive Overview",
            "Accident Explorer",
            "Interactive Maps",
            "Hotspot Intelligence",
            "Machine Learning",
            "Monthly Forecast",
            "Road Risk Predictor",
            "Data & Methodology"
        ],
        label_visibility="visible"
    )

    st.markdown("---")

    st.markdown("### DATA FILTERS")

    filtered_accidents = accidents.copy()

    if not accidents.empty and year_col:

        available_years = sorted(
            pd.to_numeric(
                accidents[year_col],
                errors="coerce"
            ).dropna().astype(int).unique().tolist()
        )

        selected_years = st.multiselect(
            "Select reporting year",
            options=available_years,
            default=available_years
        )

        if selected_years:
            filtered_accidents = filtered_accidents[
                pd.to_numeric(
                    filtered_accidents[year_col],
                    errors="coerce"
                ).isin(selected_years)
            ]

    else:
        st.caption("Year filter unavailable.")

    if not filtered_accidents.empty and month_col:

        available_months = sorted(
            pd.to_numeric(
                filtered_accidents[month_col],
                errors="coerce"
            ).dropna().astype(int).unique().tolist()
        )

        selected_months = st.multiselect(
            "Select month",
            options=available_months,
            default=available_months,
            format_func=lambda x: pd.Timestamp(
                year=2024, month=x, day=1
            ).strftime("%B")
        )

        if selected_months:
            filtered_accidents = filtered_accidents[
                pd.to_numeric(
                    filtered_accidents[month_col],
                    errors="coerce"
                ).isin(selected_months)
            ]

    st.markdown("---")

    st.markdown(
        """
        <div class="sidebar-footer">
            <b>RESEARCH PROJECT</b><br>
            AI-Powered Road Accident Prediction
            and Risk Mapping System for Kenya<br><br>
            <b>DATA PERIOD</b><br>
            August 2012 – July 2023<br><br>
            <b>PLATFORM</b><br>
            Python · Streamlit · Machine Learning · GIS
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 7. MAIN HEADER
# ============================================================

st.markdown(
    """
    <div class="main-header">
        <h1>Kenya Road Accident Intelligence System</h1>
        <p>
            AI-powered analytics, historical accident concentration
            mapping and monthly reported-crash forecasting.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.caption(
    "Research analytics platform | Historical reported-crash data | "
    "Interactive geospatial intelligence"
)


# ============================================================
# 8. EXECUTIVE OVERVIEW
# ============================================================

if page == "Executive Overview":

    section_title(
        "Executive Overview",
        "A high-level view of the available reported road accident records."
    )

    if accidents.empty:
        st.error(
            "The main accident dataset could not be loaded. "
            "Check data/processed/reported_crash_feature_dataset.csv."
        )
        st.stop()

    total_records = len(filtered_accidents)

    unique_locations = (
        filtered_accidents[[lat_col, lon_col]]
        .drop_duplicates()
        .shape[0]
        if lat_col and lon_col else 0
    )

    total_years = (
        filtered_accidents[year_col].nunique()
        if year_col else 0
    )

    total_grids = (
        len(top_grids)
        if not top_grids.empty else 0
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        make_metric(
            "REPORTED ACCIDENT RECORDS",
            format_number(total_records),
            "Records matching selected filters"
        )

    with c2:
        make_metric(
            "UNIQUE COORDINATE PAIRS",
            format_number(unique_locations),
            "Distinct recorded locations"
        )

    with c3:
        make_metric(
            "YEARS REPRESENTED",
            format_number(total_years),
            "Years in selected records"
        )

    with c4:
        make_metric(
            "TOP GRID AREAS",
            format_number(total_grids),
            "Highest concentration areas report"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    left, right = st.columns([1.55, 1])

    with left:

        section_title(
            "Reported Accident Trend",
            "Number of recorded reports over time."
        )

        if year_col:

            yearly = (
                filtered_accidents
                .groupby(year_col)
                .size()
                .reset_index(name="reported_records")
            )

            yearly[year_col] = pd.to_numeric(
                yearly[year_col],
                errors="coerce"
            )

            yearly = yearly.dropna().sort_values(year_col)

            fig = px.line(
                yearly,
                x=year_col,
                y="reported_records",
                markers=True,
                template="plotly_white",
                labels={
                    year_col: "Year",
                    "reported_records": "Reported records"
                }
            )

            fig.update_traces(
                line=dict(color="#2363A6", width=3),
                marker=dict(size=8)
            )

            fig.update_layout(
                height=350,
                margin=dict(l=15, r=15, t=20, b=15)
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            show_empty_message(
                "Year information is unavailable."
            )

    with right:

        section_title(
            "Top Road Classes",
            "Reported records by nearest matched road classification."
        )

        road_col = find_column(
            filtered_accidents,
            ["road_class", "fclass", "road_type"]
        )

        if road_col:

            road_data = (
                filtered_accidents[road_col]
                .fillna("Unknown")
                .astype(str)
                .value_counts()
                .head(8)
                .reset_index()
            )

            road_data.columns = [
                "road_class",
                "reported_records"
            ]

            fig = px.bar(
                road_data,
                x="reported_records",
                y="road_class",
                orientation="h",
                template="plotly_white",
                color="reported_records",
                color_continuous_scale="Blues"
            )

            fig.update_layout(
                height=350,
                showlegend=False,
                coloraxis_showscale=False,
                margin=dict(l=10, r=10, t=20, b=15),
                yaxis=dict(categoryorder="total ascending")
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            show_empty_message(
                "Road classification information is unavailable."
            )

    section_title(
        "Geographical Snapshot",
        "A sample of the reported accident locations."
    )

    if lat_col and lon_col and not filtered_accidents.empty:

        map_points = filtered_accidents[
            [lat_col, lon_col]
        ].dropna().rename(
            columns={
                lat_col: "latitude",
                lon_col: "longitude"
            }
        )

        st.map(
            map_points.sample(
                n=min(3000, len(map_points)),
                random_state=42
            ),
            zoom=5
        )

    st.markdown(
        """
        <div class="notice-panel">
            <b>Research interpretation:</b>
            These statistics describe recorded reports in the
            available dataset. They should not be interpreted as
            complete official national accident totals.
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 9. ACCIDENT EXPLORER
# ============================================================

elif page == "Accident Explorer":

    section_title(
        "Accident Explorer",
        "Explore and filter the individual reported accident records."
    )

    if filtered_accidents.empty:
        show_empty_message("No records are available for these filters.")
        st.stop()

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Records displayed",
            format_number(len(filtered_accidents))
        )

    with c2:
        if year_col:
            st.metric(
                "Reporting years",
                filtered_accidents[year_col].nunique()
            )

    with c3:
        if month_col:
            st.metric(
                "Months represented",
                filtered_accidents[month_col].nunique()
            )

    st.markdown("---")

    search_text = st.text_input(
        "Search records",
        placeholder="Search available text fields..."
    )

    explorer_data = filtered_accidents.copy()

    if search_text.strip():

        text_columns = explorer_data.select_dtypes(
            include=["object", "string"]
        ).columns.tolist()

        if text_columns:

            mask = explorer_data[
                text_columns
            ].fillna("").astype(str).apply(
                lambda col: col.str.contains(
                    search_text,
                    case=False,
                    regex=False
                )
            ).any(axis=1)

            explorer_data = explorer_data[mask]

    st.write(
        f"Displaying **{len(explorer_data):,}** records."
    )

    display_columns = [
        col for col in explorer_data.columns
        if not col.startswith("_dashboard")
        and col != "geometry"
    ]

    st.dataframe(
        explorer_data[display_columns],
        use_container_width=True,
        height=480,
        hide_index=True
    )

    make_download_button(
        explorer_data[display_columns],
        "filtered_reported_accidents.csv",
        "⬇ Download filtered accident records"
    )

    section_title(
        "Record Distribution",
        "Explore the temporal distribution of the filtered records."
    )

    if month_col:

        month_counts = (
            explorer_data
            .groupby(month_col)
            .size()
            .reset_index(name="records")
        )

        fig = px.bar(
            month_counts,
            x=month_col,
            y="records",
            template="plotly_white",
            labels={
                month_col: "Month",
                "records": "Reported records"
            }
        )

        fig.update_traces(marker_color="#3478B8")

        st.plotly_chart(
            fig,
            use_container_width=True
        )



# ============================================================
# 10. INTERACTIVE MAPS
# ============================================================

elif page == "Interactive Maps":

    section_title(
        "Interactive Accident and Road Segment Maps",
        "Explore historical accident locations and road segments "
        "with matched crowdsourced crash reports."
    )

    accident_tab, road_tab = st.tabs([
        "Historical Accident Maps",
        "Road Segment Report Intensity"
    ])

    # ========================================================
    # TAB 1: EXISTING ACCIDENT MAPS
    # ========================================================

    with accident_tab:

        st.markdown("### Historical Accident Visualisations")

        available_maps = [
            name for name, path in MAP_FILES.items()
            if file_exists(path)
        ]

        if not available_maps:

            st.warning(
                "No saved historical accident maps were found. "
                "Check the outputs/maps folder."
            )

        else:

            selected_map = st.selectbox(
                "Select accident map",
                available_maps,
                key="historical_accident_map_select"
            )

            show_map(selected_map)

            descriptions = {
                "Accident Distribution":
                    "Individual reported accident locations, grouped "
                    "for interactive exploration.",

                "Accident Heatmap":
                    "A density visualisation showing where reported "
                    "accident records are concentrated.",

                "Historical Concentration":
                    "Approximately 1 km grid cells classified by "
                    "relative reported-crash concentration.",

                "Top 20 Concentration Areas":
                    "The twenty occupied grid cells with the highest "
                    "reported accident counts."
            }

            st.info(descriptions.get(selected_map, ""))

    # ========================================================
    # TAB 2: ROAD SEGMENT HISTORICAL REPORT INTENSITY
    # ========================================================

    with road_tab:

        st.markdown("### Road Segment Historical Report Intensity")

        st.markdown(
            """
            Explore road segments matched to historical Ma3Route
            crash reports. Select report-intensity categories and
            search for individual road names.
            """
        )

        if not ROAD_SEGMENT_MAP_FILE.exists():

            st.error(
                "Road-segment geographical data was not found."
            )

            st.write(
                "Expected file: "
                "data/processed/"
                "road_segments_historical_crash_intensity.gpkg"
            )

        else:

            @st.cache_data(show_spinner="Loading road-segment geographical data...")
            def load_road_segment_data(file_path):

                road_data = gpd.read_file(file_path)

                if road_data.crs is None:
                    raise ValueError(
                        "Road geographical data has no CRS."
                    )

                road_data = road_data.to_crs(epsg=4326)

                road_data["reported_crash_count"] = (
                    pd.to_numeric(
                        road_data["reported_crash_count"],
                        errors="coerce"
                    ).fillna(0).astype(int)
                )

                road_data["road_name"] = (
                    road_data["name"]
                    .fillna("Unnamed road segment")
                    .astype(str)
                )

                road_data["road_class"] = (
                    road_data["road_class"]
                    .fillna("Unknown")
                    .astype(str)
                )

                def classify_report_intensity(count):

                    if count <= 1:
                        return "1 report"

                    elif count <= 5:
                        return "2–5 reports"

                    elif count <= 20:
                        return "6–20 reports"

                    return "More than 20 reports"

                road_data["map_category"] = (
                    road_data["reported_crash_count"]
                    .apply(classify_report_intensity)
                )

                return road_data

            try:

                road_data = load_road_segment_data(
                    str(ROAD_SEGMENT_MAP_FILE)
                )

                # ------------------------------------------------
                # SUMMARY METRICS
                # ------------------------------------------------

                total_segments = len(road_data)

                total_reports = int(
                    road_data["reported_crash_count"].sum()
                )

                high_intensity_segments = int(
                    (
                        road_data["reported_crash_count"] > 20
                    ).sum()
                )

                metric1, metric2, metric3 = st.columns(3)

                with metric1:
                    st.metric(
                        "Mapped road segments",
                        f"{total_segments:,}"
                    )

                with metric2:
                    st.metric(
                        "Matched historical reports",
                        f"{total_reports:,}"
                    )

                with metric3:
                    st.metric(
                        "Segments with over 20 reports",
                        f"{high_intensity_segments:,}"
                    )

                st.markdown("---")

                # ------------------------------------------------
                # FILTER CONTROLS
                # ------------------------------------------------

                st.markdown("### Explore and Filter Road Segments")

                filter_col1, filter_col2 = st.columns(2)

                intensity_options = [
                    "1 report",
                    "2–5 reports",
                    "6–20 reports",
                    "More than 20 reports"
                ]

                with filter_col1:

                    selected_categories = st.multiselect(
                        "Historical report intensity",
                        options=intensity_options,
                        default=intensity_options,
                        key="road_intensity_filter"
                    )

                with filter_col2:

                    road_search = st.text_input(
                        "Search road name",
                        placeholder="e.g. Waiyaki Way",
                        key="road_name_search"
                    )

                filtered_roads = road_data[
                    road_data["map_category"].isin(
                        selected_categories
                    )
                ].copy()

                if road_search.strip():

                    filtered_roads = filtered_roads[
                        filtered_roads["road_name"].str.contains(
                            road_search.strip(),
                            case=False,
                            na=False,
                            regex=False
                        )
                    ]

                st.write(
                    f"Showing **{len(filtered_roads):,}** "
                    f"of **{total_segments:,}** road segments."
                )

                # ------------------------------------------------
                # COLOUR DEFINITIONS
                # ------------------------------------------------

                category_colours = {
                    "1 report": "#16A34A",
                    "2–5 reports": "#EAB308",
                    "6–20 reports": "#F97316",
                    "More than 20 reports": "#DC2626"
                }

                # ------------------------------------------------
                # MAP DISPLAY
                # ------------------------------------------------

                if filtered_roads.empty:

                    st.warning(
                        "No road segments match the selected filters."
                    )

                else:

                    bounds = filtered_roads.total_bounds

                    min_lon, min_lat, max_lon, max_lat = bounds

                    centre_lat = (min_lat + max_lat) / 2
                    centre_lon = (min_lon + max_lon) / 2

                    road_map = folium.Map(
                        location=[centre_lat, centre_lon],
                        zoom_start=11,
                        tiles="OpenStreetMap",
                        control_scale=True
                    )

                    def road_style(feature):

                        category = feature["properties"].get(
                            "map_category",
                            "1 report"
                        )

                        return {
                            "color": category_colours.get(
                                category,
                                "#64748B"
                            ),
                            "weight": 3,
                            "opacity": 0.85
                        }

                    road_tooltip = folium.GeoJsonTooltip(
                        fields=[
                            "road_name",
                            "road_class",
                            "reported_crash_count",
                            "map_category"
                        ],
                        aliases=[
                            "Road:",
                            "Road class:",
                            "Historical reports:",
                            "Report intensity:"
                        ],
                        localize=True,
                        sticky=True
                    )

                    road_popup = folium.GeoJsonPopup(
                        fields=[
                            "osm_id",
                            "road_name",
                            "road_class",
                            "reported_crash_count",
                            "segment_length_m"
                        ],
                        aliases=[
                            "OSM road ID:",
                            "Road name:",
                            "Road class:",
                            "Historical reports:",
                            "Segment length (m):"
                        ],
                        localize=True
                    )

                    folium.GeoJson(
                        filtered_roads,
                        name="Historical Report Intensity",
                        style_function=road_style,
                        highlight_function=lambda feature: {
                            "weight": 6,
                            "opacity": 1
                        },
                        tooltip=road_tooltip,
                        popup=road_popup
                    ).add_to(road_map)

                    folium.LayerControl(
                        collapsed=True
                    ).add_to(road_map)

                    road_map.fit_bounds([
                        [min_lat, min_lon],
                        [max_lat, max_lon]
                    ])

                    st_folium(
                        road_map,
                        width=None,
                        height=620,
                        returned_objects=[],
                        key="road_segment_intensity_map"
                    )

                    # --------------------------------------------
                    # MAP LEGEND
                    # --------------------------------------------

                    st.markdown("### Map Legend")

                    legend_columns = st.columns(4)

                    legend_items = [
                        ("1 report", "#16A34A"),
                        ("2–5 reports", "#EAB308"),
                        ("6–20 reports", "#F97316"),
                        ("More than 20", "#DC2626")
                    ]

                    for column, item in zip(
                        legend_columns,
                        legend_items
                    ):

                        label, colour = item

                        with column:

                            st.markdown(
                                f"""
                                <div style="
                                    background:white;
                                    border:1px solid #CBD5E1;
                                    border-radius:8px;
                                    padding:10px;
                                    color:#243447;
                                    text-align:center;
                                ">
                                    <span style="
                                        color:{colour};
                                        font-size:20px;
                                    ">■</span>
                                    <br>
                                    <b>{label}</b>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )

                # ------------------------------------------------
                # ROAD SEGMENT TABLE
                # ------------------------------------------------

                st.markdown("---")
                st.markdown("### Road Segment Records")

                if not filtered_roads.empty:

                    display_columns = [
                        "osm_id",
                        "road_name",
                        "road_class",
                        "reported_crash_count",
                        "map_category",
                        "segment_length_m"
                    ]

                    display_table = (
                        filtered_roads[display_columns]
                        .sort_values(
                            "reported_crash_count",
                            ascending=False
                        )
                        .rename(
                            columns={
                                "osm_id": "OSM ID",
                                "road_name": "Road Name",
                                "road_class": "Road Class",
                                "reported_crash_count":
                                    "Historical Reports",
                                "map_category": "Intensity",
                                "segment_length_m":
                                    "Segment Length (m)"
                            }
                        )
                    )

                    st.dataframe(
                        display_table,
                        use_container_width=True,
                        hide_index=True
                    )

                    csv_data = display_table.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "Download Filtered Road Segments",
                        data=csv_data,
                        file_name="filtered_road_segment_reports.csv",
                        mime="text/csv",
                        use_container_width=False
                    )

                # ------------------------------------------------
                # RESEARCH INTERPRETATION
                # ------------------------------------------------

                st.markdown(
                    """
                    <div class="notice-panel">
                        <b>Research interpretation and limitations:</b>
                        <br><br>
                        These categories represent historical
                        crowdsourced crash-report counts matched to
                        OpenStreetMap road segments. They are not
                        calibrated accident probabilities, exposure-
                        adjusted rates, or official road safety ratings.
                        A road with no matched reports must not be
                        interpreted as a road with zero accidents.
                        <br><br>
                        The underlying Ma3Route dataset covers
                        8 August 2012 to 12 July 2023 and is
                        geographically concentrated around Nairobi
                        and nearby areas.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            except Exception as error:

                st.error(
                    "Unable to load the road-segment map."
                )

                st.exception(error)



# ============================================================
# 11. HOTSPOT INTELLIGENCE
# ============================================================

elif page == "Hotspot Intelligence":

    section_title(
        "Historical Hotspot Intelligence",
        "Identify locations with high concentrations of reported accident records."
    )

    if top_grids.empty:

        st.warning(
            "The top concentration report was not found. "
            "Check Notebook 10 outputs."
        )

    else:

        count_col = find_column(
            top_grids,
            ["reported_accident_count", "accident_count", "count"]
        )

        grid_col = find_column(
            top_grids,
            ["grid_id"]
        )

        category_col = find_column(
            top_grids,
            ["concentration_category"]
        )

        if count_col:

            highest_count = pd.to_numeric(
                top_grids[count_col],
                errors="coerce"
            ).max()

            average_count = pd.to_numeric(
                top_grids[count_col],
                errors="coerce"
            ).mean()

            c1, c2, c3 = st.columns(3)

            with c1:
                st.metric(
                    "Grid cells in top areas report",
                    len(top_grids)
                )

            with c2:
                st.metric(
                    "Highest grid count",
                    format_number(highest_count)
                )

            with c3:
                st.metric(
                    "Average count in top 20",
                    f"{average_count:.1f}"
                )

        st.markdown("---")

        if count_col and grid_col:

            top_data = top_grids.copy()

            top_data[count_col] = pd.to_numeric(
                top_data[count_col],
                errors="coerce"
            )

            top_data = top_data.sort_values(
                count_col,
                ascending=True
            )

            fig = px.bar(
                top_data,
                x=count_col,
                y=grid_col,
                orientation="h",
                color=count_col,
                color_continuous_scale="OrRd",
                template="plotly_white",
                labels={
                    count_col: "Reported accident records",
                    grid_col: "Grid identifier"
                }
            )

            fig.update_layout(
                height=650,
                coloraxis_showscale=False,
                margin=dict(l=20, r=20, t=20, b=20)
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.markdown("### Top concentration areas")

        st.dataframe(
            top_grids,
            use_container_width=True,
            hide_index=True
        )

        make_download_button(
            top_grids,
            "top_reported_accident_concentration_areas.csv",
            "⬇ Download hotspot report"
        )

    if not concentration.empty:

        section_title(
            "Concentration Category Summary",
            "Distribution of occupied grid cells across relative concentration categories."
        )

        st.dataframe(
            concentration,
            use_container_width=True,
            hide_index=True
        )

    st.markdown(
        """
        <div class="notice-panel">
            <b>Important:</b>
            A high historical report count does not necessarily mean
            a road is intrinsically more dangerous. Traffic exposure,
            reporting coverage and road usage are not controlled for
            in this concentration analysis.
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 12. MACHINE LEARNING
# ============================================================

elif page == "Machine Learning":

    section_title(
        "Machine Learning Model Evaluation",
        "Review the monthly reported-crash forecasting model and its evaluation."
    )

    if not evaluation.empty:

        st.markdown("### Holdout evaluation metrics")

        st.dataframe(
            evaluation,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.warning(
            "Notebook 9 evaluation metrics were not found."
        )

    if not model_comparison.empty:

        st.markdown("### Model comparison")

        st.dataframe(
            model_comparison,
            use_container_width=True,
            hide_index=True
        )

    if not predictions.empty:

        st.markdown("---")
        st.markdown("### Actual versus predicted reports")

        actual_col = find_column(
            predictions,
            ["actual", "y_true", "actual_count", "actual_reports"]
        )

        predicted_col = find_column(
            predictions,
            ["predicted", "y_pred", "predicted_count", "predicted_reports"]
        )

        period_col = find_column(
            predictions,
            ["month", "date", "period", "ds", "crash_month"]
        )

        if actual_col and predicted_col:

            chart_data = predictions.copy()

            chart_data[actual_col] = pd.to_numeric(
                chart_data[actual_col],
                errors="coerce"
            )

            chart_data[predicted_col] = pd.to_numeric(
                chart_data[predicted_col],
                errors="coerce"
            )

            chart_data["Test observation"] = np.arange(
                len(chart_data)
            )

            x_col = period_col if period_col else "Test observation"

            chart_long = chart_data.melt(
                id_vars=[x_col],
                value_vars=[actual_col, predicted_col],
                var_name="Series",
                value_name="Reported records"
            )

            chart_long["Series"] = chart_long["Series"].replace(
                {
                    actual_col: "Actual reports",
                    predicted_col: "Predicted reports"
                }
            )

            fig = px.line(
                chart_long,
                x=x_col,
                y="Reported records",
                color="Series",
                markers=True,
                template="plotly_white",
                color_discrete_map={
                    "Actual reports": "#2363A6",
                    "Predicted reports": "#E69A35"
                }
            )

            fig.update_layout(
                height=430,
                margin=dict(l=15, r=15, t=20, b=15)
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.info(
                "The prediction file was found, but its actual and "
                "predicted columns could not be identified automatically."
            )

        st.markdown("### Prediction output")

        st.dataframe(
            predictions,
            use_container_width=True,
            hide_index=True
        )

        make_download_button(
            predictions,
            "model_holdout_predictions.csv",
            "⬇ Download prediction results"
        )

    if file_exists(MODEL_FILE):

        st.success(
            "The evaluated monthly forecasting model file is available."
        )

    else:

        st.warning(
            "The saved evaluated model file was not found."
        )

    st.markdown(
        """
        <div class="notice-panel">
            <b>Model scope:</b>
            The model forecasts monthly reported accident counts.
            It is not a crash/no-crash classifier and does not generate
            accident probabilities for individual roads.
        </div>
        """,
        unsafe_allow_html=True
    )



# ============================================================
# 13. MONTHLY FORECAST
# ============================================================

elif page == "Monthly Forecast":

    import sys

    if str(BASE_DIR) not in sys.path:
        sys.path.insert(0, str(BASE_DIR))

    from src.monthly_forecasting import (
        generate_forecast,
        get_historical_data
    )

    section_title(
        "Interactive Monthly Accident Forecast",
        "Select a target month, generate a forecast, inspect the forecast path "
        "and review the historical model evaluation."
    )

    st.markdown(
        """
        <div class="notice-panel">
            <b>Important data limitation:</b>
            The Ma3Route crash-report dataset ends on 12 July 2023.
            Forecasts after July 2023 are model-generated extrapolations,
            not live observations or verified forecasts of all crashes in Kenya.
            The source reports are concentrated around Nairobi and nearby areas.
        </div>
        """,
        unsafe_allow_html=True
    )

    # --------------------------------------------------------
    # 1. LOAD HISTORICAL MONTHLY DATA
    # --------------------------------------------------------

    try:
        historical = get_historical_data().copy()

        if historical.empty:
            st.error("The historical monthly dataset is empty.")
            st.stop()

        if not {"month", "reported_crash_count"}.issubset(historical.columns):
            st.error(
                "The historical monthly dataset must contain "
                "'month' and 'reported_crash_count' columns."
            )
            st.stop()

        historical["month"] = pd.to_datetime(
            historical["month"],
            errors="coerce"
        )

        historical["reported_crash_count"] = pd.to_numeric(
            historical["reported_crash_count"],
            errors="coerce"
        )

        historical = (
            historical.dropna(
                subset=["month", "reported_crash_count"]
            )
            .sort_values("month")
            .reset_index(drop=True)
        )

        if historical.empty:
            st.error("No valid monthly observations were found.")
            st.stop()

        latest_historical_month = (
            historical["month"].max().to_period("M").to_timestamp()
        )

        first_forecast_month = (
            latest_historical_month + pd.offsets.MonthBegin(1)
        ).date()

    except Exception as error:
        st.error(f"Could not load historical monthly data: {error}")
        st.stop()

    # --------------------------------------------------------
    # 2. FORECAST ENGINE STATUS
    # --------------------------------------------------------

    status1, status2, status3, status4 = st.columns(4)

    with status1:
        st.metric("Forecasting model", "Ridge Regression")

    with status2:
        st.metric("Preprocessing", "StandardScaler")

    with status3:
        st.metric(
            "Historical data ends",
            latest_historical_month.strftime("%b %Y")
        )

    with status4:
        st.metric(
            "Historical observations",
            f"{len(historical):,}"
        )

    st.markdown("---")

    # --------------------------------------------------------
    # 3. INTERACTIVE FORECAST CONTROLS
    # --------------------------------------------------------

    st.markdown("### Generate a forecast for your selected month")

    st.write(
        "Choose any month after the last available historical month. "
        "For targets several months ahead, the engine recursively "
        "generates intermediate monthly estimates."
    )

    selected_forecast_month = st.date_input(
        "Select target forecast month",
        value=first_forecast_month,
        min_value=first_forecast_month,
        help=(
            "The first available forecast month is the month immediately "
            "after the historical data ends."
        ),
        key="monthly_forecast_target_date"
    )

    selected_forecast_month = pd.Timestamp(
        selected_forecast_month
    ).to_period("M").to_timestamp()

    forecast_horizon = (
        selected_forecast_month.to_period("M")
        - latest_historical_month.to_period("M")
    ).n

    horizon_label = (
        "One-month-ahead forecast"
        if forecast_horizon == 1
        else f"{forecast_horizon}-month recursive forecast"
    )

    st.info(
        f"Selected target: **{selected_forecast_month.strftime('%B %Y')}** "
        f"| Forecast horizon: **{forecast_horizon} month(s)** "
        f"| Type: **{horizon_label}**"
    )

    if st.button(
        "GENERATE FORECAST",
        type="primary",
        use_container_width=True,
        key="generate_selected_month_forecast"
    ):
        try:
            with st.spinner(
                "Running the forecasting model for the selected month..."
            ):
                result = generate_forecast(
                    target_month=selected_forecast_month
                )

            st.session_state["monthly_forecast_result"] = result
            st.session_state["monthly_forecast_target_key"] = (
                selected_forecast_month.strftime("%Y-%m")
            )

            st.success(
                f"Forecast generated for {result['forecast_month']}."
            )

        except Exception as error:
            st.error(f"Forecast generation failed: {error}")

    # --------------------------------------------------------
    # 4. DISPLAY FORECAST RESULT
    # --------------------------------------------------------

    result = st.session_state.get("monthly_forecast_result")
    result_target_key = st.session_state.get(
        "monthly_forecast_target_key"
    )

    current_target_key = selected_forecast_month.strftime("%Y-%m")

    if result is not None and result_target_key == current_target_key:

        st.markdown("---")
        st.markdown("### Forecast result")

        result1, result2, result3 = st.columns(3)

        with result1:
            st.metric(
                "Target month",
                result.get(
                    "forecast_month",
                    selected_forecast_month.strftime("%B %Y")
                )
            )

        with result2:
            st.metric(
                "Predicted reported crash records",
                f"{int(round(float(result['predicted_reported_crash_count']))):,}"
            )

        with result3:
            st.metric(
                "Forecast horizon",
                f"{result.get('forecast_horizon_months', forecast_horizon)} month(s)"
            )

        st.caption(
            "Unrounded model output: "
            f"{float(result['predicted_reported_crash_count']):,.2f}"
        )

        # ----------------------------------------------------
        # 5. FORECAST PATH CHART
        # ----------------------------------------------------

        forecast_path = result.get("forecast_path", [])

        path_rows = []

        if isinstance(forecast_path, list):
            for item in forecast_path:
                if isinstance(item, dict):
                    date_value = (
                        item.get("forecast_month")
                        or item.get("forecast_month_date")
                        or item.get("month")
                        or item.get("date")
                    )

                    count_value = (
                        item.get("predicted_reported_crash_count")
                        if item.get("predicted_reported_crash_count") is not None
                        else item.get("rounded_prediction")
                    )

                    if count_value is None:
                        count_value = (
                            item.get("predicted_count")
                            if item.get("predicted_count") is not None
                            else item.get("prediction")
                        )

                    if date_value is not None and count_value is not None:
                        path_rows.append({
                            "month": pd.to_datetime(
                                date_value,
                                errors="coerce"
                            ),
                            "predicted_reports": pd.to_numeric(
                                count_value,
                                errors="coerce"
                            )
                        })

        path_data = pd.DataFrame(path_rows)

        if not path_data.empty:
            path_data = path_data.dropna().sort_values("month")

            if not path_data.empty:
                st.markdown("### Forecast path")

                path_figure = px.line(
                    path_data,
                    x="month",
                    y="predicted_reports",
                    markers=True,
                    template="plotly_white",
                    labels={
                        "month": "Forecast month",
                        "predicted_reports": "Predicted reported records"
                    },
                    title="Recursive monthly forecast path"
                )

                path_figure.update_traces(
                    line=dict(width=3, color="#087E8B"),
                    marker=dict(size=9)
                )

                path_figure.update_layout(
                    height=380,
                    hovermode="x unified",
                    margin=dict(l=20, r=20, t=55, b=20)
                )

                st.plotly_chart(
                    path_figure,
                    use_container_width=True
                )

        else:
            st.caption(
                "The forecasting engine did not return an intermediate "
                "forecast path in a chartable format. The target-month "
                "prediction above is still displayed."
            )

        # ----------------------------------------------------
        # 6. HISTORICAL HOLDOUT MODEL EVALUATION
        # ----------------------------------------------------

        st.markdown("### Historical model evaluation")

        evaluation1, evaluation2, evaluation3, evaluation4 = st.columns(4)

        with evaluation1:
            st.metric(
                "Holdout MAE",
                f"{float(result['holdout_mae']):.2f}"
            )

        with evaluation2:
            st.metric(
                "Holdout RMSE",
                f"{float(result['holdout_rmse']):.2f}"
            )

        with evaluation3:
            st.metric(
                "Holdout WAPE",
                f"{float(result['holdout_wape_percent']):.2f}%"
            )

        with evaluation4:
            st.metric(
                "Holdout R²",
                f"{float(result.get('holdout_r2', 0)):.3f}"
            )

        st.caption(
            "These metrics describe historical holdout performance. "
            "They do not guarantee future accuracy, especially for "
            "longer recursive forecast horizons."
        )

        # ----------------------------------------------------
        # 7. MODEL INPUT FEATURES
        # ----------------------------------------------------

        with st.expander("Inspect model input features"):
            features = result.get("features", {})

            if isinstance(features, dict) and features:
                feature_table = pd.DataFrame(
                    list(features.items()),
                    columns=["Feature", "Value"]
                )

                st.dataframe(
                    feature_table,
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info("Feature details were not returned by the engine.")

        # ----------------------------------------------------
        # 8. DOWNLOAD FORECAST RESULT
        # ----------------------------------------------------

        download_result = {
            key: value
            for key, value in result.items()
            if key not in ["features", "forecast_path"]
        }

        download_result["features_json"] = json.dumps(
            result.get("features", {}),
            default=str
        )

        download_result["forecast_path_json"] = json.dumps(
            result.get("forecast_path", []),
            default=str
        )

        forecast_download = pd.DataFrame([download_result])

        st.download_button(
            label="DOWNLOAD FORECAST RESULT",
            data=forecast_download.to_csv(index=False).encode("utf-8"),
            file_name="kenya_monthly_reported_crash_forecast.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.warning(
            "Interpretation: this is a model estimate of crowdsourced "
            "reported crash records. It is not a prediction of every "
            "actual crash in Kenya, an individual road-risk probability, "
            "or a live December 2026 observation. Recursive uncertainty "
            "can increase with each additional forecast month."
        )

    elif result is not None:
        st.info(
            "You changed the target month. Select GENERATE FORECAST "
            "to calculate a result for the new month."
        )

    # --------------------------------------------------------
    # 9. HISTORICAL MONTHLY TREND
    # --------------------------------------------------------

    st.markdown("---")
    st.markdown("### Historical monthly reported-crash trend")

    historical_figure = px.line(
        historical,
        x="month",
        y="reported_crash_count",
        markers=True,
        template="plotly_white",
        labels={
            "month": "Month",
            "reported_crash_count": "Reported crash records"
        },
        title="Monthly Ma3Route reported crash records"
    )

    historical_figure.update_traces(
        line=dict(width=2.5, color="#2363A6"),
        marker=dict(size=5)
    )

    historical_figure.update_layout(
        height=430,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=55, b=20)
    )

    st.plotly_chart(
        historical_figure,
        use_container_width=True
    )

    st.caption(
        "The final observation, July 2023, is partial because the "
        "available crash reports end on 12 July 2023."
    )

    # --------------------------------------------------------
    # 10. HISTORICAL DATA SUMMARY
    # --------------------------------------------------------

    summary1, summary2, summary3 = st.columns(3)

    with summary1:
        st.metric(
            "Monthly observations",
            f"{len(historical):,}"
        )

    with summary2:
        st.metric(
            "First historical month",
            historical["month"].min().strftime("%b %Y")
        )

    with summary3:
        st.metric(
            "Last historical month",
            historical["month"].max().strftime("%b %Y")
        )

    st.markdown("---")
    st.markdown("### Forecast methodology")

    st.write(
        """
        The selected model is Ridge Regression with StandardScaler.
        Its time-series predictors include:

        - Previous monthly reported-crash counts (lag features).
        - Rolling averages and rolling standard deviation.
        - Calendar month and seasonal sine/cosine terms.
        - A chronological historical evaluation approach.

        Forecasts beyond the first month are generated recursively:
        each predicted month becomes an input to later forecast months.
        This means forecast uncertainty can compound as the horizon grows.
        """
    )


elif page == "Data & Methodology":

    section_title(
        "Data, Methodology and Research Limitations",
        "Transparency about the datasets, analytical procedures and scope of the system."
    )

    st.markdown("### Main data asset")

    data_information = {
        "Main dataset": "Ma3Route Kenya road traffic crash reports",
        "Record type": "Individual reported crash events",
        "Main date coverage": "8 August 2012 – 12 July 2023",
        "Main geographical coverage": "Concentrated around Nairobi and nearby areas",
        "Road network": "OpenStreetMap / Geofabrik Kenya extract",
        "Rainfall data": "Monthly administrative-area rainfall records, 2015–2025",
        "Supplementary accident data": "Kenya accident dataset, April–June 2016"
    }

    st.dataframe(
        pd.DataFrame(
            list(data_information.items()),
            columns=["Data element", "Description"]
        ),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Geographical coverage")

    if not coverage.empty:

        st.dataframe(
            coverage,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "Geographical coverage summary is unavailable."
        )

    st.markdown("### Project summary statistics")

    if not project_summary.empty:

        st.dataframe(
            project_summary,
            use_container_width=True,
            hide_index=True
        )

    st.markdown("### Methodology")

    methodology = None

    if file_exists(METHODOLOGY_FILE):

        try:
            with open(
                METHODOLOGY_FILE,
                "r",
                encoding="utf-8"
            ) as file:
                methodology = json.load(file)

        except Exception:
            methodology = None

    if methodology:

        for key, value in methodology.items():

            with st.expander(
                key.replace("_", " ").title()
            ):

                if isinstance(value, list):

                    for item in value:
                        st.markdown(f"- {item}")

                else:

                    st.write(value)

    else:

        st.markdown(
            """
            The project applies data cleaning, exploratory data analysis,
            geospatial integration, feature engineering, historical
            concentration analysis, monthly reported-crash forecasting
            and chronological model evaluation.
            """
        )

    st.markdown("### Research limitations")

    limitations = [
        "The main crash dataset is based on crowdsourced reports.",
        "Its geographical coverage is concentrated around Nairobi and nearby areas.",
        "The crash reporting data ends on 12 July 2023.",
        "Missing reports cannot be interpreted as verified zero accidents.",
        "The 1 km grid cells are analytical areas, not official road segments.",
        "Nearest-road matching is approximate.",
        "The road network represents a later OpenStreetMap snapshot.",
        "The spatial analysis is not adjusted for traffic exposure.",
        "The model forecasts reported monthly counts, not true national crash incidence.",
        "The available data does not support a defensible road-segment crash/no-crash classifier."
    ]

    for item in limitations:
        st.markdown(f"- {item}")

    st.markdown("### Responsible interpretation")

    st.info(
        "This platform is a research decision-support prototype. "
        "It is intended to support exploration of reported accident "
        "patterns and historical concentrations. It should not be "
        "used as an official road-safety rating or as a substitute "
        "for verified national accident records."
    )



# ============================================================
# 15. EXPERIMENTAL ROAD INTELLIGENCE
# ============================================================

elif page == "Road Risk Predictor":

    import joblib

    section_title(
        "Experimental Road Risk Intelligence",
        "Filter historical road-segment records, select a road and "
        "run the experimental historical report-intensity classifier."
    )

    # --------------------------------------------------------
    # 1. PROJECT FILE LOCATIONS
    # --------------------------------------------------------

    MODEL_REPORT = REPORTS_DIR / "improved_road_model_evaluation.json"
    GEO_REPORT = REPORTS_DIR / "geographical_validation_metrics.json"
    ROAD_DATA_FILE = DATA_DIR / "road_segments_historical_crash_intensity.csv"
    ROAD_MODEL_FILE = MODELS_DIR / "improved_road_intensity_model.joblib"

    # --------------------------------------------------------
    # 2. LOAD DATA AND MODEL EVALUATION REPORTS
    # --------------------------------------------------------

    try:
        required_files = [
            MODEL_REPORT,
            GEO_REPORT,
            ROAD_DATA_FILE
        ]

        missing_files = [
            str(path)
            for path in required_files
            if not path.exists()
        ]

        if missing_files:
            st.error("The following required files were not found:")
            for missing_file in missing_files:
                st.write(f"- `{missing_file}`")
            st.stop()

        with open(MODEL_REPORT, "r", encoding="utf-8") as file:
            model_results = json.load(file)

        with open(GEO_REPORT, "r", encoding="utf-8") as file:
            geo_results = json.load(file)

        road_data = pd.read_csv(ROAD_DATA_FILE)

    except Exception as error:
        st.error(f"Unable to load road-intelligence data: {error}")
        st.stop()

    if road_data.empty:
        st.error("The road-segment dataset contains no records.")
        st.stop()

    # --------------------------------------------------------
    # 3. VALIDATE REQUIRED DATA COLUMNS
    # --------------------------------------------------------

    required_columns = [
        "osm_id",
        "reported_crash_count",
        "reported_crash_intensity",
        "road_class",
        "oneway",
        "bridge",
        "tunnel",
        "maxspeed_numeric",
        "segment_length_m"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in road_data.columns
    ]

    if missing_columns:
        st.error(
            "The road-segment dataset is missing required columns: "
            f"{missing_columns}"
        )
        st.stop()

    road_data = road_data.copy()

    road_data["osm_id"] = road_data["osm_id"].astype(str)

    road_data["reported_crash_count"] = pd.to_numeric(
        road_data["reported_crash_count"],
        errors="coerce"
    )

    road_data["segment_length_m"] = pd.to_numeric(
        road_data["segment_length_m"],
        errors="coerce"
    )

    road_data["maxspeed_numeric"] = pd.to_numeric(
        road_data["maxspeed_numeric"],
        errors="coerce"
    )

    road_data["road_class"] = (
        road_data["road_class"]
        .fillna("Unknown")
        .astype(str)
    )

    if "road_name" not in road_data.columns:
        road_data["road_name"] = road_data.get(
            "name",
            pd.Series("Unnamed road", index=road_data.index)
        )

    road_data["road_name"] = (
        road_data["road_name"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    road_data.loc[
        road_data["road_name"].eq(""),
        "road_name"
    ] = "Unnamed road"

    road_data["reported_crash_intensity"] = (
        road_data["reported_crash_intensity"]
        .fillna("Unknown")
        .astype(str)
        .str.replace("–", "-", regex=False)
        .str.replace("—", "-", regex=False)
        .str.strip()
    )

    # --------------------------------------------------------
    # 4. MODEL STATUS AND RANDOM HOLDOUT PERFORMANCE
    # --------------------------------------------------------

    st.markdown("### Model development and validation status")

    st.markdown(
        """
        <div style="
            background-color:#FFF4E5;
            border-left:6px solid #D97706;
            padding:18px;
            border-radius:8px;
            margin-bottom:15px;
        ">
            <h4 style="color:#92400E;margin:0;">
                EXPERIMENTAL CLASSIFICATION — WEAK GEOGRAPHICAL GENERALISATION
            </h4>
            <p style="color:#78350F;margin-top:8px;">
                This model classifies historical Ma3Route crash-report
                intensity on matched road segments. It does not estimate
                the probability of a future accident and is not an official
                road-safety rating.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("#### Experimental random-split performance")

    performance_columns = st.columns(4)

    performance_metrics = [
        ("Random-split accuracy", "accuracy"),
        ("Balanced accuracy", "balanced_accuracy"),
        ("Random-split Macro F1", "macro_f1"),
        ("Cross-validation Macro F1", "cross_validation_macro_f1_mean")
    ]

    for column, (label, key) in zip(
        performance_columns,
        performance_metrics
    ):
        value = model_results.get(key)

        with column:
            if value is not None:
                st.metric(label, f"{float(value) * 100:.2f}%")
            else:
                st.metric(label, "Unavailable")

    st.caption(
        "Random holdout and cross-validation results are experimental "
        "performance estimates. They do not establish reliable prediction "
        "for new roads or future crashes."
    )

    # --------------------------------------------------------
    # 5. GEOGRAPHICAL VALIDATION
    # --------------------------------------------------------

    st.markdown("---")
    st.markdown("### Geographical validation")

    geo_accuracy = geo_results.get("accuracy")
    geo_balanced_accuracy = geo_results.get("balanced_accuracy")
    geo_macro_f1 = geo_results.get("macro_f1")

    geo_columns = st.columns(3)

    with geo_columns[0]:
        st.metric(
            "Geographical accuracy",
            f"{float(geo_accuracy) * 100:.2f}%"
            if geo_accuracy is not None else "Unavailable"
        )

    with geo_columns[1]:
        st.metric(
            "Geographical balanced accuracy",
            f"{float(geo_balanced_accuracy) * 100:.2f}%"
            if geo_balanced_accuracy is not None else "Unavailable"
        )

    with geo_columns[2]:
        st.metric(
            "Geographical Macro F1",
            f"{float(geo_macro_f1) * 100:.2f}%"
            if geo_macro_f1 is not None else "Unavailable"
        )

    if geo_macro_f1 is not None:
        st.warning(
            f"Geographical validation Macro F1 was "
            f"{float(geo_macro_f1) * 100:.2f}%. This indicates weak "
            "classification performance on geographically separated "
            "data. Treat individual predictions as experimental."
        )

    with st.expander("View geographical validation details"):
        st.write(
            "**Validation method:**",
            geo_results.get("validation_type", "Not recorded")
        )
        st.write(
            "**Held-out geographical cell:**",
            geo_results.get("held_out_group", "Not recorded")
        )

        training_records = geo_results.get("training_records")
        testing_records = geo_results.get("testing_records")

        if training_records is not None:
            st.write(f"**Training road segments:** {int(training_records):,}")

        if testing_records is not None:
            st.write(f"**Testing road segments:** {int(testing_records):,}")

    # --------------------------------------------------------
    # 6. DATASET OVERVIEW
    # --------------------------------------------------------

    st.markdown("---")
    st.markdown("### Historical road-segment dataset")

    total_segments = len(road_data)

    total_reports = int(
        road_data["reported_crash_count"].fillna(0).sum()
    )

    unique_classes = road_data["road_class"].nunique()

    overview1, overview2, overview3 = st.columns(3)

    with overview1:
        st.metric("Matched road segments", f"{total_segments:,}")

    with overview2:
        st.metric("Historical reported crashes", f"{total_reports:,}")

    with overview3:
        st.metric("Road classifications", f"{unique_classes:,}")

    st.caption(
        "The Ma3Route crash reports cover 8 August 2012 to 12 July 2023 "
        "and are concentrated around Nairobi and nearby areas. They are "
        "not a complete national crash register."
    )

    # --------------------------------------------------------
    # 7. INTERACTIVE FILTERS
    # --------------------------------------------------------

    st.markdown("---")
    st.markdown("### Filter the road-segment dataset")

    filter_column1, filter_column2 = st.columns(2)

    road_classes = sorted(
        road_data["road_class"].dropna().astype(str).unique().tolist()
    )

    intensity_categories = [
        "1 report",
        "2-5 reports",
        "6-20 reports",
        "More than 20 reports"
    ]

    with filter_column1:
        selected_class = st.selectbox(
            "Filter by road classification",
            options=["All road classes"] + road_classes,
            key="road_predictor_class_filter"
        )

    with filter_column2:
        selected_intensity = st.selectbox(
            "Filter by historical report intensity",
            options=["All intensity categories"] + intensity_categories,
            key="road_predictor_intensity_filter"
        )

    search_term = st.text_input(
        "Search by road name or OSM road ID",
        placeholder="Enter a road name or OSM ID",
        key="road_predictor_search"
    )

    # IMPORTANT: filtered_data is created BEFORE it is displayed or used.
    filtered_data = road_data.copy()

    if selected_class != "All road classes":
        filtered_data = filtered_data[
            filtered_data["road_class"].astype(str) == selected_class
        ]

    if selected_intensity != "All intensity categories":
        filtered_data = filtered_data[
            filtered_data["reported_crash_intensity"].astype(str)
            == selected_intensity
        ]

    if search_term.strip():
        term = search_term.strip()

        name_match = (
            filtered_data["road_name"]
            .fillna("")
            .astype(str)
            .str.contains(
                term,
                case=False,
                regex=False
            )
        )

        id_match = (
            filtered_data["osm_id"]
            .fillna("")
            .astype(str)
            .str.contains(
                term,
                case=False,
                regex=False
            )
        )

        filtered_data = filtered_data[name_match | id_match]

    st.metric(
        "Road segments matching your filters",
        f"{len(filtered_data):,}"
    )

    # --------------------------------------------------------
    # 8. FILTER-BASED ROAD SEGMENT CLASSIFICATION
    # --------------------------------------------------------

    st.markdown("---")
    st.markdown("### Predict the historical intensity category of a road")

    st.write(
        "The selector below uses the filtered road dataset. Change the "
        "filters above to narrow the roads available for selection."
    )

    if filtered_data.empty:

        st.warning(
            "No road segments match the selected filters. "
            "Change the road class, intensity category or search term."
        )

    else:

        selectable_roads = (
            filtered_data.drop_duplicates(subset=["osm_id"])
            .copy()
            .reset_index(drop=True)
        )

        road_labels = {}

        for _, road in selectable_roads.iterrows():
            road_id = str(road["osm_id"])
            road_name = road.get("road_name", "Unnamed road")

            road_labels[road_id] = (
                f"{road_name} | "
                f"{road.get('road_class', 'Unknown')} | "
                f"OSM ID: {road_id}"
            )

        selected_road_id = st.selectbox(
            "Select a road segment from the filtered results",
            options=selectable_roads["osm_id"].astype(str).tolist(),
            format_func=lambda road_id: road_labels.get(
                str(road_id),
                str(road_id)
            ),
            key="road_predictor_selected_osm_id"
        )

        selected_road = selectable_roads.loc[
            selectable_roads["osm_id"].astype(str) == str(selected_road_id)
        ].iloc[0]

        # ----------------------------------------------------
        # SELECTED ROAD SUMMARY
        # ----------------------------------------------------

        st.markdown("#### Selected road characteristics")

        road_detail1, road_detail2, road_detail3 = st.columns(3)

        with road_detail1:
            st.metric(
                "Road classification",
                str(selected_road.get("road_class", "Unknown"))
            )

        with road_detail2:
            selected_report_count = selected_road.get(
                "reported_crash_count"
            )

            st.metric(
                "Historical reports matched",
                f"{int(selected_report_count):,}"
                if pd.notna(selected_report_count)
                else "Unavailable"
            )

        with road_detail3:
            st.metric(
                "Historical intensity category",
                str(
                    selected_road.get(
                        "reported_crash_intensity",
                        "Unknown"
                    )
                )
            )

        # ----------------------------------------------------
        # PREPARE THE EXACT SIX MODEL FEATURES
        # ----------------------------------------------------

        model_feature_names = [
            "road_class",
            "oneway",
            "bridge",
            "tunnel",
            "maxspeed_numeric",
            "segment_length_m"
        ]

        prediction_input = pd.DataFrame([{
            "road_class": selected_road.get("road_class"),
            "oneway": selected_road.get("oneway"),
            "bridge": selected_road.get("bridge"),
            "tunnel": selected_road.get("tunnel"),
            "maxspeed_numeric": pd.to_numeric(
                pd.Series([selected_road.get("maxspeed_numeric")]),
                errors="coerce"
            ).iloc[0],
            "segment_length_m": pd.to_numeric(
                pd.Series([selected_road.get("segment_length_m")]),
                errors="coerce"
            ).iloc[0]
        }], columns=model_feature_names)

        with st.expander("Inspect the six model input features"):
            st.dataframe(
                prediction_input,
                use_container_width=True,
                hide_index=True
            )

        
        missing_numeric_features = [
            column
            for column in ["maxspeed_numeric", "segment_length_m"]
            if pd.isna(prediction_input.loc[0, column])
        ]

        if missing_numeric_features:
            st.info(
                "Some numeric road attributes are unavailable. "
                "The trained model will use its training-data median "
                "imputation to handle these missing values."
            )

        # ------------------------------------------------
        # RUN THE EXPERIMENTAL CLASSIFIER
        # ------------------------------------------------

        if st.button(
            "PREDICT SELECTED ROAD SEGMENT",
            type="primary",
            use_container_width=True,
            key="run_road_segment_prediction"
        ):

            try:
                if not ROAD_MODEL_FILE.exists():
                    st.error(
                        "The trained model file was not found: "
                        f"{ROAD_MODEL_FILE}"
                    )

                else:
                    prediction_model = joblib.load(ROAD_MODEL_FILE)

                    predicted_category = prediction_model.predict(
                        prediction_input
                    )[0]

                    st.session_state["road_segment_prediction_result"] = {
                        "osm_id": str(selected_road_id),
                        "road_name": str(
                            selected_road.get("road_name", "Unnamed road")
                        ),
                        "predicted_category": str(predicted_category),
                        "historical_category": str(
                            selected_road.get(
                                "reported_crash_intensity",
                                "Unknown"
                            )
                        ),
                        "reported_crash_count": (
                            int(selected_report_count)
                            if pd.notna(selected_report_count)
                            else None
                        )
                    }

                    st.success(
                        "Experimental classification completed."
                    )

            except Exception as error:
                st.error(
                    f"Road classification failed: {error}"
                )

        # ----------------------------------------------------
        # DISPLAY RESULT FOR THE CURRENTLY SELECTED ROAD ONLY
        # ----------------------------------------------------

        prediction_result = st.session_state.get(
            "road_segment_prediction_result"
        )

        if (
            prediction_result is not None
            and prediction_result.get("osm_id") == str(selected_road_id)
        ):

            st.markdown("---")
            st.markdown("### Classification result")

            result_column1, result_column2 = st.columns(2)

            with result_column1:
                st.metric(
                    "Model-predicted historical intensity",
                    prediction_result["predicted_category"]
                )

            with result_column2:
                st.metric(
                    "Observed historical dataset category",
                    prediction_result["historical_category"]
                )

            st.write(
                f"**Selected road:** {prediction_result['road_name']}"
            )

            st.write(
                f"**OSM road ID:** {prediction_result['osm_id']}"
            )

            geo_f1_text = (
                f"{float(geo_macro_f1) * 100:.2f}%"
                if geo_macro_f1 is not None
                else "unavailable"
            )

            st.warning(
                "This result is a classification of historical report "
                "intensity, not a forecast of future crashes or an "
                "accident probability. Geographical validation Macro F1 "
                f"was {geo_f1_text}, indicating weak performance "
                "on geographically separated data. Do not use this "
                "classification as a definitive road-safety rating."
            )

    # --------------------------------------------------------
    # 9. HISTORICAL INTENSITY DISTRIBUTION
    # --------------------------------------------------------

    st.markdown("---")
    st.markdown("### Historical report-intensity distribution")

    if filtered_data.empty:
        st.info("There are no matching road segments to chart.")

    else:
        intensity_counts = (
            filtered_data["reported_crash_intensity"]
            .value_counts()
            .reindex(intensity_categories, fill_value=0)
            .rename_axis("Historical intensity")
            .reset_index(name="Road segments")
        )

        intensity_figure = px.bar(
            intensity_counts,
            x="Historical intensity",
            y="Road segments",
            color="Historical intensity",
            template="plotly_white",
            title="Filtered road segments by historical report intensity",
            color_discrete_map={
                "1 report": "#16A34A",
                "2-5 reports": "#EAB308",
                "6-20 reports": "#F97316",
                "More than 20 reports": "#DC2626"
            }
        )

        intensity_figure.update_layout(
            height=390,
            showlegend=False,
            margin=dict(l=20, r=20, t=55, b=20)
        )

        st.plotly_chart(
            intensity_figure,
            use_container_width=True
        )

    # --------------------------------------------------------
    # 10. FILTERED ROAD SEGMENT TABLE
    # --------------------------------------------------------

    st.markdown("### Filtered road-segment records")

    display_columns = [
        column
        for column in [
            "osm_id",
            "road_name",
            "road_class",
            "oneway",
            "bridge",
            "tunnel",
            "maxspeed_numeric",
            "reported_crash_count",
            "reported_crash_intensity",
            "first_reported_crash",
            "last_reported_crash",
            "segment_length_m"
        ]
        if column in filtered_data.columns
    ]

    if filtered_data.empty:
        st.info("No road-segment records match the current filters.")

    else:
        table_data = (
            filtered_data[display_columns]
            .sort_values(
                "reported_crash_count",
                ascending=False,
                na_position="last"
            )
            .copy()
        )

        table_data = table_data.rename(
            columns={
                "osm_id": "OSM ID",
                "road_name": "Road name",
                "road_class": "Road class",
                "oneway": "One-way status",
                "bridge": "Bridge",
                "tunnel": "Tunnel",
                "maxspeed_numeric": "Speed limit (km/h)",
                "reported_crash_count": "Historical reports",
                "reported_crash_intensity": "Historical intensity",
                "first_reported_crash": "First reported crash",
                "last_reported_crash": "Last reported crash",
                "segment_length_m": "Segment length (m)"
            }
        )

        st.dataframe(
            table_data,
            use_container_width=True,
            hide_index=True,
            height=450
        )

        st.download_button(
            label="DOWNLOAD FILTERED ROAD SEGMENTS",
            data=table_data.to_csv(index=False).encode("utf-8"),
            file_name="filtered_historical_road_segments.csv",
            mime="text/csv",
            use_container_width=True
        )

    # --------------------------------------------------------
    # 11. MODEL CONFIGURATION AND RESEARCH LIMITATIONS
    # --------------------------------------------------------

    st.markdown("---")
    st.markdown("### Model methodology and research limitations")

    with st.expander("View model configuration"):
        st.write(
            "**Model:**",
            model_results.get("model", "Improved road-intensity model")
        )

        training_records = model_results.get("training_records")

        if training_records is not None:
            st.write(
                "**Training records:**",
                f"{int(training_records):,}"
            )

        st.write("**Model input features:**")

        for feature in model_results.get(
            "features",
            [
                "road_class",
                "oneway",
                "bridge",
                "tunnel",
                "maxspeed_numeric",
                "segment_length_m"
            ]
        ):
            st.markdown(f"- `{feature}`")

    with st.expander("Important research limitations"):
        limitations = [
            "The model target is historical reported-crash intensity, not future accident probability.",
            "Ma3Route records are crowdsourced and may not represent every crash.",
            "The crash dataset is concentrated around Nairobi and nearby areas.",
            "The available crash-report period ends on 12 July 2023.",
            "Traffic volume and road-user exposure are not incorporated.",
            "The geographical validation result indicates weak generalisation.",
            "Missing reports must not be interpreted as verified zero accidents.",
            "Historical report counts are not exposure-adjusted road-safety risk rates.",
            "The current evidence does not support a defensible road-segment crash/no-crash classifier."
        ]

        for limitation in limitations:
            st.markdown(f"- {limitation}")

    st.info(
        "This is a research decision-support prototype for exploring "
        "historical reported-crash patterns. Reliable future accident "
        "probability prediction would require verified crash and "
        "non-crash observations, traffic-exposure data, and stronger "
        "independent spatial and temporal validation."
    )


# ============================================================
# 16. FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div style="
        text-align:center;
        color:#7B8798;
        font-size:12px;
        padding:15px 0 25px 0;
    ">
        <b>KENYA ROAD ACCIDENT INTELLIGENCE SYSTEM</b><br>
        AI-Powered Road Accident Prediction and Risk Mapping System for Kenya<br>
        Research Analytics Prototype · Built with Python and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
