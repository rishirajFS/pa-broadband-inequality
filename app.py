"""
Pennsylvania Broadband Inequality Dashboard
Main entry point for the Streamlit application.
"""

import streamlit as st

st.set_page_config(
    page_title="PA Broadband Inequality Dashboard",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Mapping the Digital Divide")
st.subheader("Pennsylvania Broadband Inequality Dashboard")

st.markdown("""
This dashboard explores broadband inequality across Pennsylvania by combining
three data sources:

- **Ookla Speedtest Data** -- Crowdsourced measurements of actual internet speeds
- **U.S. Census ACS** -- Demographic and socioeconomic indicators at the ZIP code level
- **FCC Broadband Data** -- ISP-reported advertised speeds and coverage

Use the pages in the sidebar to explore different aspects of the digital divide.
""")

st.markdown("---")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.page_link("pages/1_Overview.py", label="Overview Dashboard", icon="🗺️")
    st.caption("Statewide broadband landscape with interactive map and filters")

with col2:
    st.page_link("pages/2_Demographics.py", label="Demographic Explorer", icon="📊")
    st.caption("Explore relationships between demographics and connectivity")

with col3:
    st.page_link("pages/3_FCC_Comparison.py", label="FCC vs Reality", icon="⚖️")
    st.caption("Compare ISP-advertised speeds against measured performance")

with col4:
    st.page_link("pages/4_Model_Insights.py", label="Model Insights", icon="🤖")
    st.caption("Predictive modeling results and key drivers of broadband speed")

st.markdown("---")

st.info(
    "**Data Quality Note:** Ookla data is crowdsourced from voluntary speedtests, "
    "which may introduce selection bias toward areas with more tech-savvy populations. "
    "FCC advertised speeds represent maximum available, not typical experience. "
    "All findings should be interpreted with these caveats in mind."
)

st.caption("CMU Interactive Data Science | Rishiraj Nagarajan, Sandeep Kumar, Nikkita Batra")
