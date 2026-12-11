# Niobium Strategic Intelligence

**English** | [Português](README.pt-BR.md)

A strategic operations dashboard for a niobium mining and processing operation. It covers market, logistics, finance, operations and ESG in one place and embeds Prophet, Random Forest and XGBoost models in the pages. It is built with Dash and runs on a seeded, simulated dataset of 128 months (Jan 2015 – Aug 2025).

## Overview

Leaders of a mining operation need to see how outside conditions affect the business. In this dashboard, those conditions are global manufacturing PMI, the niobium spot price and the diesel price. The pages trace their effect through demand, production, shipments, costs, profit and environmental indicators.

The app has a "mission control" layout: a summary page that links to six detail pages, each with its own date-range filter. It is meant for executives, strategy and planning analysts, and operations managers.

The sidebar labels the operation as a niobium site in Catalão, Goiás (Brazil). The UI text is in Brazilian Portuguese.

## Key features

The main application is `dashboard_final_CMOC_ML.py`. Every page has a collapsible date-range filter.

| Page (route) | What it shows |
|---|---|
| **Main Panel** `/` | Six summary cards, each with a mini chart and a link to its detail page: cumulative net profit, average niobium spot price, shipped volume by flow type, ore moved, average renewable-energy share (gauge) and global demand by sector. |
| **Global Scenario** `/global` | Map of the operating sites (mine, chemical plant, port). PMI, niobium price and diesel price cards with min/max. Total production and average PMI. Global demand compared year over year. Production vs. PMI on two axes. Total demand by sector. |
| **Logistics** `/logistica` | Export vs. domestic volume KPIs. A route map from the chemical plant to each destination, with line width proportional to volume (port route in cyan, domestic customers in magenta). Volume by destination. |
| **Financial Analysis** `/financeiro` | Total profit and average monthly revenue. What-if sliders (±20 % variable cost, ±20 % revenue) redraw a simulated cumulative-profit curve against the base. A 12-month **Prophet** profit forecast with external regressors (spot price, PMI, diesel price, production lagged one month) shows a forecast band and in-sample R². The forecast needs at least 24 months in the selected range. |
| **Operational Optimization** `/operacional` | Ore moved and average ore grade. **Random Forest** feature importance for variable operating cost, using ore mass, excavator hours, truck kilometers and diesel. An **XGBoost** maintenance-cost model with a chronological 80/20 train/test split, plotted as actual vs. predicted with the test R². |
| **Sustainability (ESG)** `/esg` | Total CO₂ emissions and average renewable share. Monthly emissions area chart. A toggle between water intensity (m³ of new water per ton of niobium) and waste-recycling rate, each with a 12-month moving average. |
| **Market Demand** `/mercado` | Market-share pie by end-use sector (fixed shares). Stacked area chart of monthly demand by sector. |

## Synthetic data generation

The databases are built by seeded simulation scripts (`np.random.seed(42)`):

- **Macro drivers.** PMI, diesel price and niobium spot price follow mean-reverting Ornstein–Uhlenbeck processes.
- **Demand.** There are five end-use sectors: construction, oil and gas, automotive, stainless steel and chemicals. Their shocks are correlated through a Cholesky factor. Each sector has its own sensitivity to PMI and its own price elasticity.
- **Production.** Production follows demand. In any month there is a 5 % chance of an operational shock that cuts output by 10–30 %. Output for 2021 is then scaled to a fixed annual total.
- **Derived variables.** Ore moved, excavator hours, truck km, diesel and electricity use, water, waste, emissions, revenue (contract + spot mix), variable, maintenance and fixed costs, and net profit.
- **Logistics.** Each month has 2–5 shipment rounds. 70 % of production goes by rail to a port complex for export, and 30 % goes by road to five domestic industrial customer locations.

## Tech stack

- **Python**, **Dash 3**, **Dash Bootstrap Components** (Cyborg theme, Font Awesome icons)
- **Plotly**: Mapbox maps (`scattermapbox`), subplots and indicators
- **pandas** and **NumPy**
- **Prophet** (forecasting), **scikit-learn** (Random Forest, R²), **XGBoost**
- **SQLite** through the standard-library `sqlite3` module
- **gunicorn** for serving `server` in deployment

## Data model (`niobio_final_db.sqlite`)

| Table | Grain | Main fields |
|---|---|---|
| `dados_producao` | One row per month (128 rows) | PMI, diesel and spot prices, demand by sector, production, ore moved and grade, equipment hours and km, energy/water/waste, revenue, costs, net profit, CO₂ |
| `locais_operacionais` | One row per site (8 rows) | Name, city, type (mine, chemical plant, port complex, domestic customer), latitude/longitude |
| `fluxo_logistico` | One row per shipment (2,634 rows) | Order ID, month, origin, destination, flow type (export/domestic), volume, mode (rail/road), order and ship dates |

## Project structure

```
dashboard_final_CMOC_ML.py          # Main app (7 pages, ML models, exposes `server`)
generate_db_logistics.py            # Builds niobio_final_db.sqlite (production + sites + shipments)
generate_db_econometric.py          # Builds niobio_econometric_db.sqlite (production + 3 sites)
niobio_final_db.sqlite              # Data used by the main app
niobio_econometric_db.sqlite        # Data used by the earlier iterations below
dashboard_final_CMOC.py             # Earlier iteration: Prophet without regressors, XGBoost scored in-sample
dashboard_final_enterprise.py       # Earlier iteration: 6 pages, animated logistics map
dashboard_final_enterprise_full.py  # Earlier iteration: 6 pages on niobio_final_db.sqlite
python dashboard_mission_control.py # Earlier iteration: 5 pages, no logistics page
assets/                             # Static assets
requirements.txt
```

## Getting started

Requirements: Python 3.11 or newer (the pinned NumPy 2.3 needs it).

```bash
git clone https://github.com/anielloheronville/CMOC.git
cd CMOC
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python generate_db_logistics.py        # optional: regenerate niobio_final_db.sqlite
python dashboard_final_CMOC_ML.py      # http://127.0.0.1:8050
```

- Run the commands from the repository root, because the database path is relative.
- On Linux/macOS you can serve the app with `gunicorn dashboard_final_CMOC_ML:server`.

## Data

**All data is synthetic.** Every series comes from the generator scripts in this repository, not from operational records. Site names and coordinates only place the simulated flows on the map.

## Limitations and next steps

- **Models fit on synthetic data.** Maintenance and variable costs are generated as deterministic functions of the same operational inputs the models use. High R² values therefore validate the pipeline, not real-world predictive power. Prophet's R² is in-sample.
- **Simplified forecast inputs.** Future regressor values are carried forward flat from the last observed month.
- **Scenario baseline mismatch.** The scenario curve is revenue minus variable and maintenance costs and leaves out fixed costs, so it does not match the base profit curve at 0 %/0 %.
- **Unfinished and inconsistent UI.** Clicking a logistics route opens a modal that has no content yet. The main-panel profit card shows "R$" although the data is in USD. The market-share pie uses fixed shares and ignores the date filter.
- **Slow page updates.** Models are retrained on every filter change, and three callbacks include an artificial one-second delay.
- **Repository hygiene.** There are five dashboard variants, an empty `niobio_logistics_db.sqlite` and a file name containing a space. Consolidating into one app with modules per page would simplify maintenance.
- **Engineering gaps.** There are no automated tests and no authentication.

## Author

[anielloheronville](https://github.com/anielloheronville) on GitHub
