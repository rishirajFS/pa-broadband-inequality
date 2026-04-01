"""
Shared utilities for the Streamlit dashboard.
"""

import json
import pickle
from pathlib import Path

import pandas as pd
import geopandas as gpd
import streamlit as st

PROJECT_ROOT = Path(__file__).parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "data" / "models"

# Color palettes - consistent across all pages
SEQUENTIAL_COLORSCALE = "YlGnBu"
DIVERGING_COLORSCALE = "RdYlGn"
AREA_COLORS = {"Urban": "#E91E63", "Suburban": "#FF9800", "Rural": "#4CAF50", "Unknown": "#9E9E9E"}
CATEGORY_COLORS = {
    "Income": "#E91E63",
    "Race": "#9C27B0",
    "Education": "#3F51B5",
    "Geography": "#009688",
    "Demographics": "#FF9800",
    "Internet Access": "#2196F3",
    "Infrastructure": "#795548",
}

VARIABLE_LABELS = {
    "median_download_mbps": "Median Download Speed (Mbps)",
    "median_upload_mbps": "Median Upload Speed (Mbps)",
    "avg_latency_ms": "Average Latency (ms)",
    "total_tests": "Total Speedtests",
    "median_household_income": "Median Household Income ($)",
    "total_population": "Total Population",
    "median_age": "Median Age",
    "pop_density": "Population Density (per km2)",
    "pct_white": "% White",
    "pct_black": "% Black",
    "pct_asian": "% Asian",
    "pct_minority": "% Minority",
    "pct_bachelors_plus": "% Bachelor's Degree+",
    "pct_broadband": "% With Broadband",
    "pct_no_internet": "% No Internet",
    "pct_below_poverty": "% Below Poverty Line",
    "total_housing_units": "Total Housing Units",
    "area_type": "Area Type",
    "county_name": "County",
    "provider_count": "ISP Provider Count",
    "fcc_max_advertised_down": "FCC Max Advertised Download (Mbps)",
    "speed_gap_mbps": "Speed Gap: Advertised - Measured (Mbps)",
    "gap_ratio": "Speed Gap Ratio (Advertised / Measured)",
}


@st.cache_data
def load_data():
    """Load the merged broadband demographics dataset."""
    df = pd.read_csv(PROCESSED_DIR / "pa_broadband_demographics.csv")
    df["zcta"] = df["zcta"].astype(str)
    return df


@st.cache_data
def load_geodata():
    """Load the GeoJSON with all attributes."""
    geo = gpd.read_file(PROCESSED_DIR / "pa_zcta_with_data.geojson")
    geo["zcta"] = geo["zcta"].astype(str)
    return geo


@st.cache_data
def load_model_artifacts():
    """Load trained model and associated artifacts."""
    with open(MODELS_DIR / "xgb_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open(MODELS_DIR / "metrics.json") as f:
        metrics = json.load(f)

    importances = pd.read_csv(MODELS_DIR / "feature_importances.csv")

    with open(MODELS_DIR / "pdp_data.json") as f:
        pdp_data = json.load(f)

    predictions = pd.read_csv(MODELS_DIR / "predictions.csv")

    return model, metrics, importances, pdp_data, predictions


def get_label(col_name):
    """Get human-readable label for a column."""
    return VARIABLE_LABELS.get(col_name, col_name.replace("_", " ").title())


def apply_sidebar_filters(df):
    """Apply standard sidebar filters and return filtered dataframe."""
    st.sidebar.header("Filters")

    # County filter
    counties = sorted(df["county_name"].dropna().unique())
    selected_counties = st.sidebar.multiselect(
        "County", counties, default=[],
        help="Select one or more counties. Leave empty for all."
    )

    # Speed range
    speed_min = float(df["median_download_mbps"].min())
    speed_max = float(df["median_download_mbps"].max())
    speed_range = st.sidebar.slider(
        "Download Speed Range (Mbps)",
        min_value=speed_min, max_value=speed_max,
        value=(speed_min, speed_max),
        help="Filter ZCTAs by measured download speed"
    )

    # Area type
    area_types = st.sidebar.multiselect(
        "Area Type",
        ["Urban", "Suburban", "Rural"],
        default=["Urban", "Suburban", "Rural"],
        help="Urban (>1000/km2), Suburban (200-1000/km2), Rural (<200/km2)"
    )

    # Minimum test count
    min_tests = st.sidebar.number_input(
        "Minimum Test Count",
        min_value=0, max_value=int(df["total_tests"].max()),
        value=0,
        help="Exclude ZCTAs with fewer speedtests (data quality filter)"
    )

    # Apply filters
    filtered = df.copy()
    if selected_counties:
        filtered = filtered[filtered["county_name"].isin(selected_counties)]
    filtered = filtered[
        (filtered["median_download_mbps"] >= speed_range[0]) &
        (filtered["median_download_mbps"] <= speed_range[1])
    ]
    filtered = filtered[filtered["area_type"].isin(area_types)]
    filtered = filtered[filtered["total_tests"] >= min_tests]

    st.sidebar.markdown("---")
    st.sidebar.caption(f"Showing {len(filtered)} of {len(df)} ZCTAs")

    return filtered
