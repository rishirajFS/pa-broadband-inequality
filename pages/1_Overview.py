"""
Page 1: Overview Dashboard
At-a-glance broadband landscape of Pennsylvania.
"""

import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import load_data, load_geodata, apply_sidebar_filters
from src.visualizations import create_choropleth, create_histogram, create_box_plot

st.set_page_config(page_title="Overview | PA Broadband", layout="wide")
st.title("Overview Dashboard")
st.caption("At-a-glance broadband landscape across Pennsylvania")

# Load data
df = load_data()
geo = load_geodata()

# Apply filters
filtered = apply_sidebar_filters(df)

if filtered.empty:
    st.warning("No ZCTAs match the current filters. Adjust the sidebar filters.")
    st.stop()

# --- KPI Cards ---
st.markdown("### Key Metrics")
col1, col2, col3, col4 = st.columns(4)

with col1:
    median_speed = filtered["median_download_mbps"].median()
    st.metric("Median Download Speed", f"{median_speed:.0f} Mbps")

with col2:
    underserved_count = (filtered["median_download_mbps"] < 25).sum()
    st.metric("Underserved ZCTAs (<25 Mbps)", f"{underserved_count}")

with col3:
    if "speed_gap_mbps" in filtered.columns:
        max_gap = filtered["speed_gap_mbps"].max()
        st.metric("Largest Speed Gap", f"{max_gap:.0f} Mbps")
    else:
        st.metric("Largest Speed Gap", "N/A")

with col4:
    underserved_pop = filtered.loc[filtered["median_download_mbps"] < 25, "total_population"].sum()
    st.metric("Underserved Population", f"{underserved_pop:,.0f}")

st.markdown("---")

# --- Choropleth Map ---
st.markdown("### Broadband Speed Map")

with st.spinner("Rendering map..."):
    # Filter geodata to match
    filtered_zctas = set(filtered["zcta"].astype(str))
    geo_filtered = geo[geo["zcta"].isin(filtered_zctas)].copy()
    geo_filtered = geo_filtered.reset_index(drop=True)

    fig_map = create_choropleth(
        geo_filtered,
        color_col="median_download_mbps",
        title="Median Download Speed by ZCTA",
        color_scale="RdYlGn",
    )
    st.plotly_chart(fig_map, use_container_width=True)

st.markdown("---")

# --- Distribution Panel ---
st.markdown("### Speed Distribution")
col_hist, col_box = st.columns(2)

with col_hist:
    fig_hist = create_histogram(
        filtered, "median_download_mbps",
        title="Download Speed Distribution Across ZCTAs",
        show_threshold=25,
    )
    st.plotly_chart(fig_hist, use_container_width=True)

with col_box:
    fig_box = create_box_plot(
        filtered, "area_type", "median_download_mbps",
        title="Download Speed by Area Type",
    )
    st.plotly_chart(fig_box, use_container_width=True)

# --- Additional insights ---
st.markdown("### County Rankings")
col_best, col_worst = st.columns(2)

county_speeds = (
    filtered.groupby("county_name")["median_download_mbps"]
    .median()
    .sort_values(ascending=False)
)

with col_best:
    st.markdown("**Fastest Counties (Median Download)**")
    top = county_speeds.head(10).reset_index()
    top.columns = ["County", "Median Speed (Mbps)"]
    top["Median Speed (Mbps)"] = top["Median Speed (Mbps)"].round(1)
    st.dataframe(top, use_container_width=True, hide_index=True)

with col_worst:
    st.markdown("**Slowest Counties (Median Download)**")
    bottom = county_speeds.tail(10).sort_values().reset_index()
    bottom.columns = ["County", "Median Speed (Mbps)"]
    bottom["Median Speed (Mbps)"] = bottom["Median Speed (Mbps)"].round(1)
    st.dataframe(bottom, use_container_width=True, hide_index=True)
