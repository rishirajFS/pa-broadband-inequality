"""
Page 3: FCC vs Reality
Compare ISP-advertised speeds against measured performance.
"""

import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import load_data, load_geodata, apply_sidebar_filters, get_label
from src.visualizations import create_choropleth, create_bar_chart

st.set_page_config(page_title="FCC vs Reality | PA Broadband", layout="wide")
st.title("FCC vs Reality")
st.caption("Comparing ISP-advertised speeds against actual measured performance")

# Load data
df = load_data()
geo = load_geodata()

# Apply filters
filtered = apply_sidebar_filters(df)

if filtered.empty:
    st.warning("No ZCTAs match the current filters. Adjust the sidebar filters.")
    st.stop()

# --- Side-by-side maps ---
st.markdown("### Side-by-Side Speed Comparison")

# Determine common color range for both maps
speed_cols = ["fcc_max_advertised_down", "median_download_mbps"]
available_cols = [c for c in speed_cols if c in filtered.columns]

if len(available_cols) == 2:
    all_speeds = filtered[available_cols].values.flatten()
    all_speeds = all_speeds[~(all_speeds != all_speeds)]  # remove NaN
    vmin, vmax = float(all_speeds.min()), float(all_speeds.max())

    filtered_zctas = set(filtered["zcta"].astype(str))
    geo_filtered = geo[geo["zcta"].isin(filtered_zctas)].copy().reset_index(drop=True)

    col_fcc, col_ookla = st.columns(2)

    with col_fcc:
        fig_fcc = create_choropleth(
            geo_filtered,
            color_col="fcc_max_advertised_down",
            title="FCC Max Advertised Download Speed",
            color_scale="RdYlGn",
            range_color=(vmin, vmax),
        )
        st.plotly_chart(fig_fcc, use_container_width=True)

    with col_ookla:
        fig_measured = create_choropleth(
            geo_filtered,
            color_col="median_download_mbps",
            title="Ookla Measured Median Download Speed",
            color_scale="RdYlGn",
            range_color=(vmin, vmax),
        )
        st.plotly_chart(fig_measured, use_container_width=True)
else:
    st.warning("FCC comparison data not available for current selection.")

st.markdown("---")

# --- Gap Analysis ---
st.markdown("### Speed Gap Analysis")

if "speed_gap_mbps" in filtered.columns:
    col_controls, _ = st.columns([1, 3])
    with col_controls:
        top_n = st.slider("Number of ZCTAs to show", 10, 50, 20)
        sort_order = st.radio("Sort by", ["Largest Gap", "Smallest Gap"])

    gap_df = filtered[["zcta", "county_name", "area_type", "speed_gap_mbps",
                        "fcc_max_advertised_down", "median_download_mbps",
                        "total_population"]].dropna(subset=["speed_gap_mbps"]).copy()

    ascending = sort_order == "Smallest Gap"
    gap_df = gap_df.sort_values("speed_gap_mbps", ascending=ascending).head(top_n)
    gap_df["label"] = gap_df["zcta"] + " (" + gap_df["county_name"].fillna("") + ")"

    fig_gap = create_bar_chart(
        gap_df,
        x_col="label",
        y_col="speed_gap_mbps",
        color_col="area_type",
        title=f"Top {top_n} ZCTAs by Speed Gap (Advertised - Measured)",
    )
    fig_gap.update_layout(xaxis_tickangle=-45, height=500)
    st.plotly_chart(fig_gap, use_container_width=True)

    st.markdown("---")

    # --- Detailed Table ---
    st.markdown("### Detailed Comparison Table")

    table_df = filtered[["zcta", "county_name", "area_type",
                          "fcc_max_advertised_down", "median_download_mbps",
                          "speed_gap_mbps", "gap_ratio", "provider_count",
                          "primary_technology", "total_population"]].copy()

    table_df = table_df.rename(columns={
        "zcta": "ZCTA",
        "county_name": "County",
        "area_type": "Area Type",
        "fcc_max_advertised_down": "Advertised (Mbps)",
        "median_download_mbps": "Measured (Mbps)",
        "speed_gap_mbps": "Gap (Mbps)",
        "gap_ratio": "Gap Ratio",
        "provider_count": "Providers",
        "primary_technology": "Technology",
        "total_population": "Population",
    })

    # Search filter
    search = st.text_input("Search by ZCTA or County")
    if search:
        mask = (
            table_df["ZCTA"].str.contains(search, case=False, na=False) |
            table_df["County"].str.contains(search, case=False, na=False)
        )
        table_df = table_df[mask]

    st.dataframe(
        table_df.sort_values("Gap (Mbps)", ascending=False),
        use_container_width=True,
        hide_index=True,
        height=400,
    )

else:
    st.warning("FCC gap data not available.")

st.info(
    "**Note:** FCC advertised speeds represent the maximum speed a provider claims to offer "
    "in a given area, not the typical speed experienced by consumers. The gap between "
    "advertised and measured speeds highlights where marketing claims diverge from reality."
)
