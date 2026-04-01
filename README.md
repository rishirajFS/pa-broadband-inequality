# Mapping the Digital Divide: PA Broadband Inequality Dashboard

An interactive Streamlit dashboard analyzing broadband inequality across Pennsylvania, combining Ookla speedtest data, U.S. Census demographics, and FCC broadband coverage data.

**Team:** Rishiraj Nagarajan, Sandeep Kumar, Nikkita Batra
**Course:** Interactive Data Science, Carnegie Mellon University

## Setup

### Prerequisites

- Python 3.10+
- AWS CLI (for Ookla data download)
- Census API key ([register here](https://api.census.gov/data/key_signup.html))

### Installation

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Configuration

Copy the environment template and add your Census API key:

```bash
cp .env.example .env
# Edit .env and set CENSUS_API_KEY=your_key_here
```

### Data Pipeline

Run the data pipeline to download and process all datasets:

```bash
python -m src.data_pipeline
```

This downloads Ookla tiles from AWS, Census ACS data via API, ZCTA/county shapefiles from TIGER/Line, and produces merged output in `data/processed/`.

### Train Model

```bash
python -m src.modeling
```

### Run Dashboard

```bash
streamlit run app.py
```

The dashboard will open at http://localhost:8501 with four pages:

1. **Overview** -- Statewide choropleth map, KPI cards, speed distributions
2. **Demographics** -- Interactive scatter plot linked to a map, correlation heatmap
3. **FCC vs Reality** -- Side-by-side advertised vs. measured speed comparison
4. **Model Insights** -- XGBoost feature importance, partial dependence, predicted vs. actual

## Data Sources

| Dataset | Source | Format |
|---------|--------|--------|
| Ookla Speedtest | [AWS Open Data](https://registry.opendata.aws/speedtest-global-performance/) | Parquet |
| Census ACS 5-Year | [Census API](https://api.census.gov) | JSON API |
| FCC Broadband | [FCC BDC](https://broadbandmap.fcc.gov/data-download) | CSV |
| ZCTA Boundaries | [Census TIGER/Line](https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html) | Shapefile |

## Project Structure

```
app.py                          # Streamlit entry point
pages/
  1_Overview.py                 # Choropleth + KPIs
  2_Demographics.py             # Scatter + linked map
  3_FCC_Comparison.py           # Advertised vs measured
  4_Model_Insights.py           # ML model results
src/
  data_pipeline.py              # ETL pipeline
  modeling.py                   # XGBoost training
  visualizations.py             # Reusable Plotly chart functions
  utils.py                      # Shared helpers
  exploration.py                # Data exploration plots
data/
  processed/                    # Cleaned, merged datasets
  models/                       # Trained model artifacts
sketches/                       # Exploration plots and wireframes
Proposal.md                     # Project writeup
```
