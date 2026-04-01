"""
Page 4: Model Insights
Predictive modeling results and key drivers of broadband speed.
"""

import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import load_model_artifacts, get_label, CATEGORY_COLORS
from src.visualizations import (
    create_feature_importance_chart,
    create_pdp_plot,
    create_predicted_vs_actual,
)

st.set_page_config(page_title="Model Insights | PA Broadband", layout="wide")
st.title("Model Insights")
st.caption("Predictive modeling: what demographic factors predict broadband speed?")

# Load model artifacts
model, metrics, importances, pdp_data, predictions = load_model_artifacts()

# --- Model Performance Metrics ---
st.markdown("### Model Performance")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("R-squared (Test)", f"{metrics['test_r2']:.3f}")
with col2:
    st.metric("RMSE", f"{metrics['test_rmse']:.1f} Mbps")
with col3:
    st.metric("MAE", f"{metrics['test_mae']:.1f} Mbps")
with col4:
    st.metric("Training Samples", f"{metrics['n_train']:,}")

st.markdown("---")

# --- Feature Importance + PDP ---
col_fi, col_pdp = st.columns([1, 1])

with col_fi:
    st.markdown("### Feature Importance")
    fig_fi = create_feature_importance_chart(importances, CATEGORY_COLORS)
    st.plotly_chart(fig_fi, use_container_width=True)

with col_pdp:
    st.markdown("### Partial Dependence")
    available_features = list(pdp_data.keys())
    selected_feature = st.selectbox(
        "Select Feature",
        available_features,
        format_func=get_label,
    )
    fig_pdp = create_pdp_plot(pdp_data, selected_feature)
    st.plotly_chart(fig_pdp, use_container_width=True)

    st.caption(
        "Partial dependence shows the marginal effect of a single feature on the "
        "predicted download speed, averaging over all other features."
    )

st.markdown("---")

# --- Predicted vs Actual ---
st.markdown("### Predicted vs Actual Speeds")

col_scatter, col_info = st.columns([2, 1])

with col_scatter:
    fig_pva = create_predicted_vs_actual(predictions)
    st.plotly_chart(fig_pva, use_container_width=True)

with col_info:
    st.markdown("#### Model Details")
    st.markdown(f"""
    - **Algorithm:** XGBoost (XGBRegressor)
    - **Target:** Median download speed (Mbps)
    - **Features:** {len(metrics['feature_cols'])} demographic/geographic variables
    - **Train/Test Split:** 80/20 ({metrics['n_train']}/{metrics['n_test']} samples)
    - **Best Parameters:**
    """)
    for param, value in metrics["best_params"].items():
        st.markdown(f"  - `{param}`: {value}")

    st.markdown("---")
    st.markdown("#### Interpretation")
    st.markdown("""
    The model explains approximately **{r2}%** of the variance in broadband
    speeds using demographic features alone. Key findings:

    - **Population density** is the strongest predictor, reflecting that
      urban areas have faster infrastructure
    - **Racial composition** is the second strongest predictor, indicating
      systemic disparities in broadband investment
    - **Education** and **internet access rates** are also significant
    """.format(r2=round(metrics["test_r2"] * 100, 1)))

st.markdown("---")

st.info(
    "**Causation Caveat:** This model identifies *statistical associations* between "
    "demographic features and broadband speed. It does NOT prove that any demographic "
    "factor directly causes faster or slower internet. Many of these variables are "
    "correlated with each other and with unmeasured factors like ISP investment decisions."
)
