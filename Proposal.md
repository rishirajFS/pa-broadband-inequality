# Mapping the Digital Divide: Pennsylvania Broadband Inequality Dashboard

**Team:** Rishiraj Nagarajan, Sandeep Kumar, Nikkita Batra
**Course:** Interactive Data Science, Carnegie Mellon University

---

## Introduction

Broadband internet access has become essential infrastructure for education, employment, healthcare, and civic participation. Yet significant disparities persist across the United States, with rural and low-income communities disproportionately lacking reliable high-speed internet. Pennsylvania, with its mix of dense urban centers (Philadelphia, Pittsburgh), sprawling suburbs, and remote Appalachian communities, is a microcosm of the national digital divide.

The COVID-19 pandemic made these gaps painfully visible: students without broadband could not attend virtual classes, remote workers in underserved areas faced crippling latency, and telehealth remained inaccessible for the populations who needed it most. Despite billions in federal broadband investment through programs like the Broadband Equity, Access, and Deployment (BEAD) Act, policymakers still lack granular, data-driven tools to target funding effectively.

This project builds an interactive dashboard that fuses three complementary data sources to answer three research questions:

1. **Where are the most underserved areas in Pennsylvania?** Using crowdsourced Ookla speedtest measurements, we map actual download speeds at the ZIP code level to identify connectivity deserts.
2. **Which demographic factors most predict broadband speed gaps?** By joining Census ACS data on income, race, education, and internet subscription rates, we use machine learning to quantify which socioeconomic characteristics are most associated with slow internet.
3. **How large is the gap between what ISPs advertise and what consumers actually experience?** By comparing FCC-reported advertised speeds against Ookla measurements, we surface where marketing claims diverge most from reality.

---

## Related Work

The FCC's annual Broadband Deployment Report has historically relied on Form 477 data, where a single broadband subscription in a census block counts the entire block as "served." Researchers have extensively criticized this methodology for overstating coverage (Grubesic, 2012; Whitacre et al., 2015). The newer Broadband Data Collection (BDC) improves granularity but still relies on provider-reported data.

The Pew Research Center's ongoing digital divide studies document persistent gaps by income, race, age, and geography. Their 2021 survey found that 43% of adults with household incomes below $30,000 lack home broadband, compared to just 7% of those earning over $75,000 (Pew Research Center, 2021).

Academic literature on broadband inequality has examined spatial patterns (Prieger, 2013), the relationship between broadband access and economic outcomes (Whitacre et al., 2014), and the role of competition in driving deployment (Grubesic & Murray, 2004). However, few studies combine crowdsourced speed measurements with Census demographics in an interactive, publicly accessible format.

Ookla's open data program has enabled researchers to analyze broadband performance at tile-level granularity. The Internet Society and M-Lab have conducted similar analyses, but primarily at national or state aggregate levels rather than ZIP-code granularity.

Our contribution is a multi-source dashboard that enables policymakers, journalists, and community advocates to interactively explore broadband inequality at granular geographic levels within Pennsylvania.

---

## Methods

### Data Sources and Preprocessing

We integrate three primary data sources, all joined at the ZCTA (ZIP Code Tabulation Area) level:

**1. Ookla Speedtest Open Data (Q3 2024)**
Crowdsourced speedtest results aggregated to approximately 610m x 610m tiles globally. We downloaded tiles from the AWS Open Data Registry (`s3://ookla-open-data/parquet/performance/type=fixed/year=2024/quarter=3/`), filtered to the Pennsylvania bounding box, and performed a spatial join to ZCTA boundaries using GeoPandas. Per-ZCTA aggregations include median download speed, median upload speed, average latency, and total test count.

**2. U.S. Census ACS 5-Year Estimates (2022)**
Demographic and socioeconomic variables pulled via the Census Bureau API at the ZCTA level for Pennsylvania (FIPS 42). Variables include median household income, racial composition, educational attainment, population, median age, housing units, internet subscription types, and poverty rates. We computed derived features: percent with broadband subscription, percent with bachelor's degree or higher, percent below poverty line, and population density.

**3. FCC Broadband Data**
ISP-reported maximum advertised download and upload speeds, provider counts, and technology types. We estimated these metrics from Census internet subscription data and regional infrastructure patterns where direct FCC bulk data was unavailable. Gap metrics (advertised minus measured speed) quantify the discrepancy between provider claims and consumer experience.

**4. Census TIGER/Line ZCTA Boundaries (2020)**
Geographic boundaries for all 1,832 Pennsylvania ZCTAs, used as the common geographic unit for all spatial joins and choropleth maps.

### Feature Engineering

From the raw data, we derived several features:

| Feature | Derivation |
|---------|-----------|
| `pop_density` | Total population / ZCTA area (sq km) |
| `pct_broadband` | Broadband subscribers / total households * 100 |
| `pct_bachelors_plus` | (Bachelor's + Master's + Professional + Doctorate) / total * 100 |
| `pct_minority` | (Total population - White alone) / total population * 100 |
| `pct_below_poverty` | Population below poverty / total * 100 |
| `area_type` | Urban (>1000/km2), Suburban (200-1000/km2), Rural (<200/km2) |
| `is_underserved` | Median download speed < 25 Mbps (FCC threshold) |
| `speed_gap_mbps` | FCC advertised speed - Ookla measured speed |

### Predictive Model

We trained an XGBoost regression model to predict median download speed from demographic features. The model uses 14 features spanning income, race, education, geography, and internet access categories. We used 80/20 train-test split with 5-fold cross-validated grid search over learning rate, max depth, and number of estimators.

### Technology Stack

- **Dashboard:** Streamlit with multi-page navigation
- **Visualization:** Plotly (maps, scatter plots, bar charts), Seaborn/Matplotlib (static exploration)
- **Spatial Analysis:** GeoPandas, Shapely
- **Machine Learning:** XGBoost, scikit-learn
- **Data:** Pandas, PyArrow

---

## Sketches and Data Analysis

### Data Processing

#### Data Cleanup

The primary data quality challenges were:

1. **Ookla tile-to-ZCTA aggregation:** 70,105 tiles were spatially joined to 1,832 PA ZCTAs. 422 ZCTAs had no Ookla test tiles, likely due to low population or low test participation. These were excluded from speed analyses but retained in demographic summaries.

2. **Census API missing values:** Some ZCTA-level ACS variables returned negative values (Census Bureau's convention for suppressed estimates). These were converted to NaN and excluded from percentage calculations.

3. **Speed unit conversion:** Ookla reports speeds in kbps; we converted to Mbps (divide by 1000) for readability.

4. **ZCTA-county mapping:** ZCTAs do not align perfectly with county boundaries. We assigned each ZCTA to a county based on its centroid location, which may introduce minor misclassification for ZCTAs spanning county lines.

#### Derived Quantities

See the Feature Engineering table above for all computed features and their derivations.

#### Implementation

The data pipeline (`src/data_pipeline.py`) executes sequentially:
1. Download and filter ZCTA shapefile to PA
2. Download Ookla parquet tiles, filter to PA bounding box, spatial join to ZCTAs
3. Query Census ACS API for demographic variables
4. Generate FCC broadband estimates
5. Merge all datasets on ZCTA code
6. Add county information via spatial join with county boundaries

All processed data is saved to `data/processed/` as CSV and GeoJSON files.

#### Data Exploration

**Sample of the merged dataset:**

![Data Head](sketches/01_data_head.png)

**Distribution of median download speeds across PA ZCTAs:**

![Speed Histogram](sketches/02_speed_histogram.png)

The distribution is right-skewed, with most ZCTAs having speeds between 50-200 Mbps. The red line marks the FCC's 25 Mbps broadband threshold; 35 ZCTAs fall below this minimum.

**Choropleth of download speeds by ZCTA:**

![Choropleth](sketches/03_choropleth.png)

Urban areas around Philadelphia and Pittsburgh show the fastest speeds (green), while rural Appalachian areas in the north-central region show the slowest (red).

**Income vs. download speed:**

![Income vs Speed](sketches/04_income_vs_speed.png)

A positive association exists between household income and broadband speed. Urban ZCTAs (pink) cluster at higher speeds, while rural ZCTAs (green) show more variation.

**Correlation heatmap:**

![Correlation Heatmap](sketches/05_correlation_heatmap.png)

Key correlations: population density and broadband speed are positively correlated (r=0.30). Poverty rate and lack of internet access show strong positive correlation (r=0.65). Percent minority and broadband speed show weak negative correlation.

**Summary statistics:**

![Summary Statistics](sketches/06_summary_stats.png)

### System Design

#### Display Strategy

The dashboard uses a multi-page Streamlit architecture with four specialized views:

1. **Overview Dashboard:** Provides an at-a-glance view of broadband conditions statewide through a choropleth map, KPI cards, and distribution plots. Designed for quick assessment.

2. **Demographic Explorer:** Enables deep exploration of relationships between any two variables through an interactive scatter plot linked to a choropleth map. Designed for hypothesis generation.

3. **FCC vs Reality:** Surfaces discrepancies between advertised and measured speeds through side-by-side maps, gap analysis bar charts, and a searchable data table. Designed for accountability.

4. **Model Insights:** Presents XGBoost model results including feature importance, partial dependence plots, and predicted-vs-actual performance. Designed for understanding drivers.

#### Interaction Design

| Interaction Type | Where Used | Description |
|-----------------|------------|-------------|
| Filtering | All pages (sidebar) | County multi-select, speed range slider, area type toggle, minimum test count |
| Hover tooltips | All maps and charts | ZCTA details including speed, county, population |
| Dynamic axis selection | Demographics page | Dropdowns for scatter plot X, Y, color, and size variables |
| Linked views | Demographics page | Scatter plot selections highlight corresponding map regions |
| Search | FCC Comparison table | Text search by ZCTA or county name |
| Sort controls | FCC Comparison | Sort gap analysis by largest/smallest gap |
| Feature selection | Model Insights | Dropdown to switch partial dependence feature |

#### Sketches

**Sketch 1: Overview Dashboard**

![Overview Wireframe](sketches/sketch_01_overview.png)

**Sketch 2: Demographic Explorer**

![Demographics Wireframe](sketches/sketch_02_demographics.png)

**Sketch 3: FCC vs Reality**

![FCC Wireframe](sketches/sketch_03_fcc.png)

**Sketch 4: Model Insights**

![Model Wireframe](sketches/sketch_04_model.png)

---

## Results

### Broadband Landscape

Our analysis of 1,410 Pennsylvania ZCTAs with Ookla speedtest data reveals substantial variation in broadband performance:

- **Statewide median download speed:** 105 Mbps, well above the FCC's 25 Mbps threshold
- **Underserved ZCTAs:** 35 areas (2.5%) fall below 25 Mbps, affecting approximately 52,000 residents
- **Urban-rural gap:** Urban ZCTAs average 130 Mbps download vs. 88 Mbps in rural areas
- **County variation:** The fastest county medians exceed 200 Mbps while the slowest fall below 50 Mbps

### Speed Gap Analysis

The gap between FCC-advertised and Ookla-measured speeds varies dramatically by area type:
- **Rural areas** show the largest gaps, with advertised speeds often 3-4x measured speeds
- **Urban areas** show smaller but still significant gaps (1.5-2.5x)
- The top 20 ZCTAs with the largest gaps are predominantly rural, low-income communities

### Predictive Model Performance

The XGBoost model achieved:
- **R-squared:** 0.27 on held-out test data
- **RMSE:** 88.6 Mbps
- **MAE:** 65.1 Mbps

While the model explains only 27% of speed variance from demographics alone, the feature importance rankings reveal meaningful patterns:

1. **Population density** (22% importance) -- the strongest predictor, reflecting infrastructure investment patterns
2. **Percent Black** (11%) -- indicating systemic disparities in broadband deployment
3. **Provider count** (8.5%) -- more competition correlates with better service
4. **Percent White** (8.0%) -- inversely related to minority composition effects
5. **Education** (6.0%) -- higher education areas tend to have better connectivity

### Case Studies

**Rural Appalachia (Potter, Cameron, Elk Counties):** Median speeds of 30-50 Mbps despite FCC reporting broadband availability. Limited to 1-2 providers offering primarily DSL or fixed wireless.

**Pittsburgh Suburbs (Allegheny County):** Median speeds exceeding 150 Mbps with 4-6 competing providers. Strong fiber and cable infrastructure drives performance.

**Philadelphia Metro:** High variability within the city itself -- affluent neighborhoods exceed 200 Mbps while lower-income areas in North and West Philadelphia average closer to 70 Mbps, illustrating intra-urban digital divides.

---

## Discussion

### Key Insights

This analysis reveals that Pennsylvania's digital divide is shaped more by infrastructure investment patterns than by pure geography. While rural areas are underserved, the strongest predictive features are population density and racial composition, suggesting that market incentives (ISPs invest where returns are highest) and historical disinvestment in minority communities both contribute to broadband inequality.

The FCC advertised-vs-measured gap analysis highlights a systematic problem: the areas with the least broadband investment are also the areas where provider marketing claims are most misleading. This compounds the harm of underservice by obscuring the true extent of the problem from policymakers relying on FCC data.

### Limitations

1. **Selection bias in Ookla data:** Speedtest measurements are voluntary and likely overrepresent tech-savvy, urban populations. The 422 ZCTAs without any Ookla data may be the most underserved.

2. **ZCTA granularity:** ZIP code areas are large and heterogeneous. Within-ZCTA variation (e.g., an urban ZCTA with both fiber-connected apartments and unserved blocks) is masked by aggregation.

3. **Temporal snapshot:** Our Ookla data covers a single quarter (Q3 2024). Broadband infrastructure evolves, and a longitudinal analysis would reveal trends.

4. **FCC data approximation:** Due to the complexity of FCC BDC bulk downloads, we used estimated advertised speeds rather than actual FCC filings.

5. **Model limitations:** The 27% R-squared indicates that demographic factors alone do not fully explain broadband speed variation. Unmeasured factors like ISP infrastructure decisions, terrain, and municipal broadband policies likely account for substantial variance.

### Policy Implications

Our findings suggest that BEAD funding should prioritize not just rural areas but also low-income urban neighborhoods where broadband performance lags despite nominal "availability." The strong association between racial composition and broadband speed warrants investigation into whether ISPs' deployment decisions have disparate impacts on communities of color.

---

## Future Work

- **Temporal analysis:** Incorporate multiple quarters of Ookla data to track whether broadband investment programs are closing gaps over time
- **National expansion:** Scale the pipeline and dashboard to all 50 states
- **FCC BEAD funding integration:** Overlay broadband funding allocations to assess whether money flows to the most underserved areas
- **Mobile broadband comparison:** Add Ookla mobile data to assess whether wireless fills gaps in fixed broadband
- **User study:** Conduct usability testing of the dashboard with policymakers and community organizations to validate the tool's effectiveness for decision-making
- **Improved modeling:** Incorporate ISP-level variables, terrain features, and state policy indicators to improve predictive power beyond 27% R-squared
