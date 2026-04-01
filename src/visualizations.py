"""
Reusable visualization functions for the Streamlit dashboard.
All charts use Plotly for interactivity.
"""

import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from src.utils import DIVERGING_COLORSCALE, SEQUENTIAL_COLORSCALE, AREA_COLORS, get_label


def create_choropleth(geo_df, color_col, title="", color_scale=None, range_color=None):
    """Create a Plotly choropleth map of PA ZCTAs."""
    if color_scale is None:
        color_scale = DIVERGING_COLORSCALE

    fig = px.choropleth_mapbox(
        geo_df,
        geojson=geo_df.geometry.__geo_interface__,
        locations=geo_df.index,
        color=color_col,
        color_continuous_scale=color_scale,
        range_color=range_color,
        mapbox_style="carto-positron",
        center={"lat": 40.9, "lon": -77.8},
        zoom=6,
        opacity=0.7,
        hover_data={
            "zcta": True,
            "county_name": True,
            color_col: ":.1f",
            "total_population": ":,",
            "median_download_mbps": ":.1f",
        },
        labels={col: get_label(col) for col in geo_df.columns if col != "geometry"},
    )
    fig.update_layout(
        title=title,
        margin={"r": 0, "t": 40, "l": 0, "b": 0},
        height=500,
    )
    return fig


def create_scatter(df, x_col, y_col, color_col=None, size_col=None, title=""):
    """Create an interactive scatter plot."""
    hover_data = ["zcta", "county_name"]
    if color_col and color_col not in hover_data:
        hover_data.append(color_col)

    labels = {col: get_label(col) for col in [x_col, y_col] + ([color_col] if color_col else [])}

    fig = px.scatter(
        df,
        x=x_col,
        y=y_col,
        color=color_col,
        size=size_col,
        hover_data=hover_data,
        labels=labels,
        title=title,
        color_discrete_map=AREA_COLORS if color_col == "area_type" else None,
        opacity=0.6,
    )
    fig.update_layout(height=450)
    return fig


def create_histogram(df, col, title="", nbins=50, show_threshold=None):
    """Create a histogram with optional threshold line."""
    fig = px.histogram(
        df, x=col, nbins=nbins,
        labels={col: get_label(col)},
        title=title,
        color_discrete_sequence=["#2196F3"],
    )

    if show_threshold is not None:
        fig.add_vline(
            x=show_threshold, line_dash="dash", line_color="red",
            annotation_text=f"Threshold: {show_threshold}",
        )

    median_val = df[col].median()
    fig.add_vline(
        x=median_val, line_dash="dash", line_color="orange",
        annotation_text=f"Median: {median_val:.0f}",
    )

    fig.update_layout(height=350)
    return fig


def create_box_plot(df, x_col, y_col, title=""):
    """Create a box plot comparing groups."""
    fig = px.box(
        df, x=x_col, y=y_col,
        color=x_col,
        labels={x_col: get_label(x_col), y_col: get_label(y_col)},
        title=title,
        color_discrete_map=AREA_COLORS if x_col == "area_type" else None,
    )
    fig.update_layout(height=350, showlegend=False)
    return fig


def create_bar_chart(df, x_col, y_col, color_col=None, title="", orientation="v"):
    """Create a bar chart."""
    fig = px.bar(
        df, x=x_col, y=y_col, color=color_col,
        labels={x_col: get_label(x_col), y_col: get_label(y_col)},
        title=title,
        orientation=orientation,
        color_discrete_map=AREA_COLORS if color_col == "area_type" else None,
    )
    fig.update_layout(height=400)
    return fig


def create_correlation_heatmap(df, columns):
    """Create a correlation heatmap."""
    corr = df[columns].corr()
    labels = [get_label(c) for c in columns]

    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=labels,
        y=labels,
        colorscale="RdBu_r",
        zmid=0,
        text=np.round(corr.values, 2),
        texttemplate="%{text}",
        textfont={"size": 9},
    ))
    fig.update_layout(
        height=600,
        width=700,
        title="Correlation Matrix",
        xaxis_tickangle=-45,
    )
    return fig


def create_feature_importance_chart(importances_df, category_colors):
    """Create horizontal bar chart of feature importances."""
    df = importances_df.sort_values("importance", ascending=True)

    fig = px.bar(
        df, x="importance", y="feature", color="category",
        orientation="h",
        title="Feature Importance (XGBoost Gain)",
        labels={"importance": "Importance", "feature": "Feature", "category": "Category"},
        color_discrete_map=category_colors,
    )
    fig.update_yaxes(ticktext=[get_label(f) for f in df["feature"]], tickvals=df["feature"])
    fig.update_layout(height=500)
    return fig


def create_pdp_plot(pdp_data, feature_name):
    """Create partial dependence plot for a single feature."""
    values = pdp_data[feature_name]["values"]
    predictions = pdp_data[feature_name]["avg_predictions"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=values, y=predictions,
        mode="lines+markers",
        line={"color": "#2196F3", "width": 3},
        marker={"size": 6},
        name="Partial Dependence",
    ))
    fig.update_layout(
        title=f"Partial Dependence: {get_label(feature_name)}",
        xaxis_title=get_label(feature_name),
        yaxis_title="Predicted Download Speed (Mbps)",
        height=400,
    )
    return fig


def create_predicted_vs_actual(predictions_df):
    """Create predicted vs actual scatter with 45-degree line."""
    fig = px.scatter(
        predictions_df,
        x="actual", y="predicted",
        color="residual",
        color_continuous_scale="RdBu_r",
        color_continuous_midpoint=0,
        labels={
            "actual": "Actual Download Speed (Mbps)",
            "predicted": "Predicted Download Speed (Mbps)",
            "residual": "Residual (Mbps)",
        },
        title="Predicted vs Actual Download Speeds",
        opacity=0.7,
    )

    # Add 45-degree reference line
    min_val = min(predictions_df["actual"].min(), predictions_df["predicted"].min())
    max_val = max(predictions_df["actual"].max(), predictions_df["predicted"].max())
    fig.add_trace(go.Scatter(
        x=[min_val, max_val], y=[min_val, max_val],
        mode="lines", line={"dash": "dash", "color": "grey"},
        name="Perfect Prediction",
    ))

    fig.update_layout(height=500)
    return fig
