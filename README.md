# Lower Shire Climate Intelligence

Rainfall, drought and climate-variability monitoring for **Chikwawa** and **Nsanje** districts (Lower Shire Valley, Malawi):
satellite and reanalysis data, SPI/SPEI, vegetation and soil-moisture indicators, trend and extreme analysis, validated
machine-learning forecasts, interactive maps, exports and PDF reports.

**Principle:** every map, statistic and forecast is computed from retrieved data. There is no sample data in the app. Anything
not retrieved is shown as unavailable, never simulated. Version 1.12.0.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
0. Open **System Check** (or run `python scripts/check_setup.py`) to confirm every data source and Earth Engine collection is reachable; it names any setting to correct.
1. On the main page click **Retrieve / update CHIRPS monthly** (no account needed).
2. For PET/SPEI, vegetation, soil moisture, temperature and daily extremes, set up Earth Engine once ([docs/GEE_AUTH.md](docs/GEE_AUTH.md))
   and retrieve each dataset from its page, or run `python scripts/update_data.py --all`.

## The 23 sections
Overview · Rainfall Monitoring · Rainfall Anomalies and Trends · Drought Monitoring (SPI/SPEI) · Agricultural Drought ·
Evapotranspiration and Water Balance · Climate Variability and Change · Rainfall Forecasting · Drought Prediction ·
Spatial Analysis · Data Explorer (incl. station validation) · Reports and Downloads · Methodology and Data Sources ·
Exposure and Land Context (DEM, WorldCover land cover, WorldPop population × drought hazard) ·
Sentinel-1 Flood Monitor (remotely sensed flood extent; needs Earth Engine; see [docs/FLOOD_MODULE.md](docs/FLOOD_MODULE.md)) ·
Gridded Forecast Maps (per-cell validated rainfall and SPI forecasts with skill maps) ·
PET and ET Cross-check (ERA5-Land vs MOD16, and how much the PET source changes SPEI) ·
GPM IMERG Cross-check (CHIRPS vs IMERG: agreement, trends, SPI, daily extremes; IMERG also appears as map layers) ·
Sentinel-2 Indices (field-scale NDVI/EVI/NDMI time series with cloud-contamination reporting, 10 m maps, MODIS cross-check; needs Earth Engine) ·
SMAP Soil Moisture (SMAP L4 root-zone/surface soil moisture, recent daily status, cross-check vs ERA5-Land; also an extra indicator in Agricultural Drought) ·
WaPOR ET and Biomass (FAO WaPOR v3/v2: ET, relative ET, NPP and carbon water productivity, cross-check with MOD16/ERA5-Land, field AOI series) ·
System Check (first-run diagnostics for data sources and Earth Engine assets) ·
ERA5-Land Rainfall Cross-check (third rainfall product: CHIRPS vs ERA5-Land vs IMERG, long model-only record).

## Reports
The Reports page builds a PDF from computed results and can include saved analyses from the cross-check, gridded-forecast, flood and Sentinel-2 pages (tick the ones you want; each is dated and labelled).

## Documentation
| Document | Contents |
|---|---|
| [docs/INSTALL.md](docs/INSTALL.md) | Installation, first run, troubleshooting |
| [docs/GEE_AUTH.md](docs/GEE_AUTH.md) | Earth Engine registration and authentication |
| [docs/DATASETS.md](docs/DATASETS.md) | Source, resolution, units, coverage, limitations of every dataset |
| [docs/METHODOLOGY.md](docs/METHODOLOGY.md) | Scientific methods and validation design |
| [docs/UPDATING.md](docs/UPDATING.md) | Adding new observations; scheduled updates |
| [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | Docker and Streamlit Community Cloud |
| [docs/VALIDATION.md](docs/VALIDATION.md) | Testing, quality control and a pre-publication checklist |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Code layout and data flow |

## Tests
```bash
python -m pytest                 # fast unit and reference tests (~30 s)
python -m pytest -m slow         # end-to-end: every page on a synthetic cache (~1 min)
```
Synthetic arrays appear only in `tests/` to verify code; the application never uses them.
