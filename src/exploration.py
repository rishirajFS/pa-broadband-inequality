"""
Data exploration and wireframe sketch generation for Milestone 2.
"""

import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SKETCHES_DIR = PROJECT_ROOT / "sketches"

sns.set_theme(style="whitegrid", font_scale=1.1)
plt.rcParams["figure.dpi"] = 150


def load_data():
    df = pd.read_csv(PROCESSED_DIR / "pa_broadband_demographics.csv")
    geo = gpd.read_file(PROCESSED_DIR / "pa_zcta_with_data.geojson")
    return df, geo


# ---------------------------------------------------------------------------
# Exploration Plots (Task 2A-4)
# ---------------------------------------------------------------------------

def plot_data_head(df):
    """Save styled table of first 10 rows."""
    cols = ["zcta", "county_name", "median_download_mbps", "median_upload_mbps",
            "avg_latency_ms", "total_tests", "total_population",
            "median_household_income", "pct_broadband", "area_type"]
    subset = df[cols].head(10)

    fig, ax = plt.subplots(figsize=(16, 4))
    ax.axis("off")
    table = ax.table(
        cellText=subset.values,
        colLabels=[c.replace("_", " ").title() for c in subset.columns],
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.5)
    plt.title("Sample of Merged PA Broadband + Demographics Dataset", fontsize=14, pad=20)
    plt.tight_layout()
    plt.savefig(SKETCHES_DIR / "01_data_head.png", bbox_inches="tight")
    plt.close()
    print("Saved: 01_data_head.png")


def plot_speed_histogram(df):
    """Histogram of median download speeds across PA ZCTAs."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(df["median_download_mbps"].dropna(), bins=50, color="#2196F3", edgecolor="white", alpha=0.8)
    ax.axvline(25, color="red", linestyle="--", linewidth=2, label="FCC Broadband Threshold (25 Mbps)")
    ax.axvline(df["median_download_mbps"].median(), color="orange", linestyle="--", linewidth=2,
               label=f"PA Median ({df['median_download_mbps'].median():.0f} Mbps)")
    ax.set_xlabel("Median Download Speed (Mbps)")
    ax.set_ylabel("Number of ZCTAs")
    ax.set_title("Distribution of Median Download Speeds Across PA ZCTAs")
    ax.legend()
    plt.tight_layout()
    plt.savefig(SKETCHES_DIR / "02_speed_histogram.png")
    plt.close()
    print("Saved: 02_speed_histogram.png")


def plot_choropleth(geo):
    """Basic choropleth of PA showing download speeds by ZCTA."""
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))
    geo.plot(
        column="median_download_mbps",
        cmap="RdYlGn",
        legend=True,
        legend_kwds={"label": "Median Download Speed (Mbps)", "shrink": 0.6},
        missing_kwds={"color": "lightgrey", "label": "No Data"},
        ax=ax,
    )
    ax.set_title("Pennsylvania Broadband Speeds by ZCTA", fontsize=16)
    ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(SKETCHES_DIR / "03_choropleth.png")
    plt.close()
    print("Saved: 03_choropleth.png")


def plot_income_vs_speed(df):
    """Scatter plot: median income vs. median download speed."""
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = {"Urban": "#E91E63", "Suburban": "#FF9800", "Rural": "#4CAF50", "Unknown": "grey"}
    for area_type, color in colors.items():
        mask = df["area_type"] == area_type
        if mask.any():
            ax.scatter(
                df.loc[mask, "median_household_income"],
                df.loc[mask, "median_download_mbps"],
                c=color, alpha=0.5, s=15, label=area_type
            )
    ax.set_xlabel("Median Household Income ($)")
    ax.set_ylabel("Median Download Speed (Mbps)")
    ax.set_title("Income vs. Broadband Speed Across PA ZCTAs")
    ax.legend(title="Area Type")
    plt.tight_layout()
    plt.savefig(SKETCHES_DIR / "04_income_vs_speed.png")
    plt.close()
    print("Saved: 04_income_vs_speed.png")


def plot_correlation_heatmap(df):
    """Correlation heatmap of key features."""
    cols = [
        "median_download_mbps", "median_upload_mbps", "avg_latency_ms",
        "median_household_income", "total_population", "pop_density",
        "pct_white", "pct_black", "pct_minority",
        "pct_bachelors_plus", "pct_broadband", "pct_no_internet",
        "pct_below_poverty", "median_age",
    ]
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
        square=True, linewidths=0.5, ax=ax,
        xticklabels=[c.replace("_", " ").title() for c in cols],
        yticklabels=[c.replace("_", " ").title() for c in cols],
    )
    ax.set_title("Correlation Matrix: Broadband & Demographic Variables", fontsize=14)
    plt.tight_layout()
    plt.savefig(SKETCHES_DIR / "05_correlation_heatmap.png")
    plt.close()
    print("Saved: 05_correlation_heatmap.png")


def plot_summary_stats(df):
    """Summary statistics table for key columns."""
    cols = [
        "median_download_mbps", "median_upload_mbps", "avg_latency_ms",
        "total_tests", "median_household_income", "total_population",
        "pop_density", "pct_broadband", "pct_no_internet",
        "pct_below_poverty", "pct_bachelors_plus",
    ]
    stats = df[cols].describe().round(1)
    stats = stats.loc[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]

    fig, ax = plt.subplots(figsize=(18, 5))
    ax.axis("off")
    col_labels = [c.replace("_", " ").title() for c in stats.columns]
    table = ax.table(
        cellText=stats.values,
        colLabels=col_labels,
        rowLabels=stats.index,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.scale(1, 1.4)
    plt.title("Summary Statistics for Key Variables", fontsize=14, pad=20)
    plt.tight_layout()
    plt.savefig(SKETCHES_DIR / "06_summary_stats.png", bbox_inches="tight")
    plt.close()
    print("Saved: 06_summary_stats.png")


# ---------------------------------------------------------------------------
# Wireframe Sketches (Task 2B-1)
# ---------------------------------------------------------------------------

def sketch_overview_page():
    """Wireframe for Page 1: Overview Dashboard."""
    fig = plt.figure(figsize=(14, 10))
    fig.suptitle("WIREFRAME: Overview Dashboard (Page 1)", fontsize=16, fontweight="bold")

    # Sidebar
    ax_sidebar = fig.add_axes([0.02, 0.05, 0.2, 0.85])
    ax_sidebar.set_xlim(0, 1)
    ax_sidebar.set_ylim(0, 1)
    ax_sidebar.set_facecolor("#f0f0f0")
    ax_sidebar.text(0.5, 0.95, "FILTERS", ha="center", fontweight="bold", fontsize=11)
    ax_sidebar.text(0.5, 0.85, "[County Multi-Select]", ha="center", fontsize=9, style="italic")
    ax_sidebar.add_patch(mpatches.FancyBboxPatch((0.1, 0.78), 0.8, 0.05, boxstyle="round,pad=0.01", fc="white", ec="grey"))
    ax_sidebar.text(0.5, 0.72, "[Speed Range Slider]", ha="center", fontsize=9, style="italic")
    ax_sidebar.add_patch(mpatches.FancyBboxPatch((0.1, 0.65), 0.8, 0.05, boxstyle="round,pad=0.01", fc="white", ec="grey"))
    ax_sidebar.text(0.5, 0.58, "[Urban/Rural Toggle]", ha="center", fontsize=9, style="italic")
    ax_sidebar.add_patch(mpatches.FancyBboxPatch((0.1, 0.51), 0.8, 0.05, boxstyle="round,pad=0.01", fc="white", ec="grey"))
    ax_sidebar.text(0.5, 0.44, "[Min Test Count]", ha="center", fontsize=9, style="italic")
    ax_sidebar.add_patch(mpatches.FancyBboxPatch((0.1, 0.37), 0.8, 0.05, boxstyle="round,pad=0.01", fc="white", ec="grey"))
    ax_sidebar.set_xticks([])
    ax_sidebar.set_yticks([])

    # KPI Cards
    kpi_labels = ["Median Speed\n105 Mbps", "Underserved\n35 ZCTAs", "Largest Gap\n180 Mbps", "Underserved Pop\n52,000"]
    for i, label in enumerate(kpi_labels):
        ax = fig.add_axes([0.25 + i * 0.18, 0.78, 0.16, 0.12])
        ax.set_facecolor("#e3f2fd")
        ax.text(0.5, 0.5, label, ha="center", va="center", fontsize=10, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    # Map
    ax_map = fig.add_axes([0.25, 0.3, 0.7, 0.45])
    ax_map.set_facecolor("#e8f5e9")
    ax_map.text(0.5, 0.5, "CHOROPLETH MAP\nPA ZCTAs colored by download speed\n(hover for details, click to filter)",
                ha="center", va="center", fontsize=12, style="italic")
    ax_map.set_xticks([])
    ax_map.set_yticks([])
    ax_map.set_title("Interactive Map", fontsize=12)

    # Distribution
    ax_dist = fig.add_axes([0.25, 0.05, 0.33, 0.22])
    ax_dist.text(0.5, 0.5, "HISTOGRAM\nDownload Speed Distribution", ha="center", va="center", fontsize=10, style="italic")
    ax_dist.set_facecolor("#fff3e0")
    ax_dist.set_xticks([])
    ax_dist.set_yticks([])

    ax_box = fig.add_axes([0.62, 0.05, 0.33, 0.22])
    ax_box.text(0.5, 0.5, "BOX PLOTS\nUrban vs Rural Speeds", ha="center", va="center", fontsize=10, style="italic")
    ax_box.set_facecolor("#fff3e0")
    ax_box.set_xticks([])
    ax_box.set_yticks([])

    plt.savefig(SKETCHES_DIR / "sketch_01_overview.png", bbox_inches="tight")
    plt.close()
    print("Saved: sketch_01_overview.png")


def sketch_demographics_page():
    """Wireframe for Page 2: Demographic Explorer."""
    fig = plt.figure(figsize=(14, 10))
    fig.suptitle("WIREFRAME: Demographic Explorer (Page 2)", fontsize=16, fontweight="bold")

    # Controls
    ax_ctrl = fig.add_axes([0.05, 0.88, 0.9, 0.07])
    ax_ctrl.set_facecolor("#f0f0f0")
    ax_ctrl.text(0.15, 0.5, "X-Axis: [Dropdown]", ha="center", va="center", fontsize=10)
    ax_ctrl.text(0.4, 0.5, "Y-Axis: [Dropdown]", ha="center", va="center", fontsize=10)
    ax_ctrl.text(0.65, 0.5, "Color: [Dropdown]", ha="center", va="center", fontsize=10)
    ax_ctrl.text(0.85, 0.5, "Size: [Dropdown]", ha="center", va="center", fontsize=10)
    ax_ctrl.set_xticks([])
    ax_ctrl.set_yticks([])

    # Scatter
    ax_scatter = fig.add_axes([0.05, 0.35, 0.43, 0.5])
    ax_scatter.set_facecolor("#e8eaf6")
    ax_scatter.text(0.5, 0.5, "SCATTER PLOT\n(user-selected axes)\n\nBrush/Lasso select\nhighlights on map",
                    ha="center", va="center", fontsize=11, style="italic")
    ax_scatter.set_xticks([])
    ax_scatter.set_yticks([])
    ax_scatter.set_title("Interactive Scatter", fontsize=12)

    # Map
    ax_map = fig.add_axes([0.52, 0.35, 0.43, 0.5])
    ax_map.set_facecolor("#e8f5e9")
    ax_map.text(0.5, 0.5, "LINKED CHOROPLETH\n\nHighlights ZCTAs\nselected in scatter\n\nColor = scatter encoding",
                ha="center", va="center", fontsize=11, style="italic")
    ax_map.set_xticks([])
    ax_map.set_yticks([])
    ax_map.set_title("Linked Map", fontsize=12)

    # Correlation matrix
    ax_corr = fig.add_axes([0.05, 0.05, 0.9, 0.27])
    ax_corr.set_facecolor("#fce4ec")
    ax_corr.text(0.5, 0.5, "CORRELATION MATRIX HEATMAP\n(click cell to set scatter axes)",
                 ha="center", va="center", fontsize=12, style="italic")
    ax_corr.set_xticks([])
    ax_corr.set_yticks([])
    ax_corr.set_title("Correlation Explorer", fontsize=12)

    plt.savefig(SKETCHES_DIR / "sketch_02_demographics.png", bbox_inches="tight")
    plt.close()
    print("Saved: sketch_02_demographics.png")


def sketch_fcc_page():
    """Wireframe for Page 3: FCC vs Reality."""
    fig = plt.figure(figsize=(14, 10))
    fig.suptitle("WIREFRAME: FCC vs Reality (Page 3)", fontsize=16, fontweight="bold")

    # Side-by-side maps
    ax_map1 = fig.add_axes([0.05, 0.5, 0.43, 0.4])
    ax_map1.set_facecolor("#e8f5e9")
    ax_map1.text(0.5, 0.5, "FCC ADVERTISED SPEED\n(Max Advertised Download)\n\nSame color scale as right",
                 ha="center", va="center", fontsize=11, style="italic")
    ax_map1.set_xticks([])
    ax_map1.set_yticks([])
    ax_map1.set_title("FCC Advertised Speeds", fontsize=12)

    ax_map2 = fig.add_axes([0.52, 0.5, 0.43, 0.4])
    ax_map2.set_facecolor("#e8f5e9")
    ax_map2.text(0.5, 0.5, "OOKLA MEASURED SPEED\n(Median Measured Download)\n\nSame color scale as left",
                 ha="center", va="center", fontsize=11, style="italic")
    ax_map2.set_xticks([])
    ax_map2.set_yticks([])
    ax_map2.set_title("Measured Speeds (Ookla)", fontsize=12)

    # Bar chart
    ax_bar = fig.add_axes([0.05, 0.05, 0.55, 0.4])
    ax_bar.set_facecolor("#fff3e0")
    ax_bar.text(0.5, 0.5, "GAP ANALYSIS BAR CHART\nTop N ZCTAs by (Advertised - Measured)\n\nSortable, colored by area type",
                ha="center", va="center", fontsize=11, style="italic")
    ax_bar.set_xticks([])
    ax_bar.set_yticks([])
    ax_bar.set_title("Speed Gap Analysis", fontsize=12)

    # Table
    ax_table = fig.add_axes([0.65, 0.05, 0.3, 0.4])
    ax_table.set_facecolor("#f3e5f5")
    ax_table.text(0.5, 0.5, "ISP TABLE\n\nFilterable\nSortable\n\nISP | Advertised\nMeasured | Gap\nTechnology",
                  ha="center", va="center", fontsize=10, style="italic")
    ax_table.set_xticks([])
    ax_table.set_yticks([])
    ax_table.set_title("ISP Performance", fontsize=12)

    plt.savefig(SKETCHES_DIR / "sketch_03_fcc.png", bbox_inches="tight")
    plt.close()
    print("Saved: sketch_03_fcc.png")


def sketch_model_page():
    """Wireframe for Page 4: Model Insights."""
    fig = plt.figure(figsize=(14, 10))
    fig.suptitle("WIREFRAME: Model Insights (Page 4)", fontsize=16, fontweight="bold")

    # Feature importance
    ax_fi = fig.add_axes([0.05, 0.55, 0.43, 0.35])
    ax_fi.set_facecolor("#e3f2fd")
    ax_fi.text(0.5, 0.5, "FEATURE IMPORTANCE\n(Top 15 features)\n\nHorizontal bar chart\nColor by category",
               ha="center", va="center", fontsize=11, style="italic")
    ax_fi.set_xticks([])
    ax_fi.set_yticks([])
    ax_fi.set_title("Feature Importance (XGBoost)", fontsize=12)

    # PDP
    ax_pdp = fig.add_axes([0.52, 0.55, 0.43, 0.35])
    ax_pdp.set_facecolor("#e8eaf6")
    ax_pdp.text(0.5, 0.5, "PARTIAL DEPENDENCE PLOT\n\n[Feature Dropdown]\n\nMarginal effect on\npredicted speed",
                ha="center", va="center", fontsize=11, style="italic")
    ax_pdp.set_xticks([])
    ax_pdp.set_yticks([])
    ax_pdp.set_title("Partial Dependence", fontsize=12)

    # Predicted vs Actual
    ax_pva = fig.add_axes([0.05, 0.05, 0.55, 0.43])
    ax_pva.set_facecolor("#e8f5e9")
    ax_pva.text(0.5, 0.5, "PREDICTED vs ACTUAL SCATTER\n\nX: Actual speed\nY: Predicted speed\nColor: Residual\n\n45-degree reference line\nR2, RMSE, MAE shown",
                ha="center", va="center", fontsize=11, style="italic")
    ax_pva.set_xticks([])
    ax_pva.set_yticks([])
    ax_pva.set_title("Model Performance", fontsize=12)

    # Metrics cards
    ax_metrics = fig.add_axes([0.65, 0.05, 0.3, 0.43])
    ax_metrics.set_facecolor("#fff8e1")
    ax_metrics.text(0.5, 0.5, "MODEL METRICS\n\nR-squared: 0.XX\nRMSE: XX.X Mbps\nMAE: XX.X Mbps\n\n+ SHAP Summary\n(optional bonus)",
                    ha="center", va="center", fontsize=11, style="italic")
    ax_metrics.set_xticks([])
    ax_metrics.set_yticks([])
    ax_metrics.set_title("Evaluation Metrics", fontsize=12)

    plt.savefig(SKETCHES_DIR / "sketch_04_model.png", bbox_inches="tight")
    plt.close()
    print("Saved: sketch_04_model.png")


def generate_all():
    """Generate all exploration plots and wireframe sketches."""
    SKETCHES_DIR.mkdir(parents=True, exist_ok=True)

    df, geo = load_data()

    print("Generating exploration plots...")
    plot_data_head(df)
    plot_speed_histogram(df)
    plot_choropleth(geo)
    plot_income_vs_speed(df)
    plot_correlation_heatmap(df)
    plot_summary_stats(df)

    print("\nGenerating wireframe sketches...")
    sketch_overview_page()
    sketch_demographics_page()
    sketch_fcc_page()
    sketch_model_page()

    print("\nAll plots and sketches generated!")


if __name__ == "__main__":
    generate_all()
