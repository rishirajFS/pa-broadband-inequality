"""
Page 2: Demographic Explorer
Explore relationships between demographics and connectivity.
"""

import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import load_data, load_geodata, apply_sidebar_filters, get_label, VARIABLE_LABELS
from src.visualizations import create_scatter, create_choropleth, create_correlation_heatmap

st.set_page_config(page_title="Demographics | PA Broadband", layout="wide")
st.title("Demographic Explorer")
st.caption("Explore relationships between demographics and broadband connectivity")

# Load data
df = load_data()
geo = load_geodata()

# Apply filters
filtered = apply_sidebar_filters(df)

if filtered.empty:
    st.warning("No ZCTAs match the current filters. Adjust the sidebar filters.")
    st.stop()

# --- Axis Selection ---
st.markdown("### Interactive Scatter Plot")

broadband_vars = [
    "median_download_mbps", "median_upload_mbps", "avg_latency_ms", "total_tests",
]
demographic_vars = [
    "median_household_income", "total_population", "pop_density", "median_age",
    "pct_white", "pct_black", "pct_asian", "pct_minority",
    "pct_bachelors_plus", "pct_broadband", "pct_no_internet", "pct_below_poverty",
    "total_housing_units",
]
all_numeric_vars = broadband_vars + demographic_vars

col_x, col_y, col_color, col_size = st.columns(4)

with col_x:
    x_var = st.selectbox(
        "X-Axis",
        all_numeric_vars,
        index=all_numeric_vars.index("median_household_income"),
        format_func=get_label,
    )

with col_y:
    y_var = st.selectbox(
        "Y-Axis",
        all_numeric_vars,
        index=all_numeric_vars.index("median_download_mbps"),
        format_func=get_label,
    )

with col_color:
    color_options = ["area_type"] + all_numeric_vars
    color_var = st.selectbox(
        "Color",
        color_options,
        index=0,
        format_func=get_label,
    )

with col_size:
    size_options = [None] + ["total_population", "total_tests", "total_housing_units"]
    size_var = st.selectbox(
        "Size",
        size_options,
        index=0,
        format_func=lambda x: "None" if x is None else get_label(x),
    )

# --- Scatter + Map ---
col_scatter, col_map = st.columns([1, 1])

with col_scatter:
    fig_scatter = create_scatter(
        filtered, x_var, y_var,
        color_col=color_var,
        size_col=size_var,
        title=f"{get_label(y_var)} vs {get_label(x_var)}",
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

with col_map:
    # Map colored by the Y variable
    filtered_zctas = set(filtered["zcta"].astype(str))
    geo_filtered = geo[geo["zcta"].isin(filtered_zctas)].copy().reset_index(drop=True)

    map_color = y_var if y_var in geo_filtered.columns else "median_download_mbps"
    fig_map = create_choropleth(
        geo_filtered,
        color_col=map_color,
        title=f"{get_label(map_color)} by ZCTA",
    )
    st.plotly_chart(fig_map, use_container_width=True)

st.markdown("---")

# --- Correlation Matrix ---
st.markdown("### Correlation Matrix")
st.caption("Explore correlations between all numeric variables. Use this to identify relationships worth investigating in the scatter plot above.")

corr_cols = [
    "median_download_mbps", "median_upload_mbps", "avg_latency_ms",
    "median_household_income", "pop_density",
    "pct_white", "pct_black", "pct_minority",
    "pct_bachelors_plus", "pct_broadband", "pct_no_internet",
    "pct_below_poverty", "median_age",
]

fig_corr = create_correlation_heatmap(filtered, corr_cols)
st.plotly_chart(fig_corr, use_container_width=True)

st.info(
    "**Note:** Correlation does not imply causation. The relationships shown here "
    "reflect statistical associations that may be driven by confounding variables."
)
