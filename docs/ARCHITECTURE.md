# Architecture

```
app.py                    entry page: data status, CHIRPS retrieval
pages/01–23               Streamlit pages (thin; logic lives in modules/ and utils/)
modules/
  data_acquisition.py     CHIRPS monthly windows -> data/cache/chirps_monthly/*.tif
  gee_connection.py       Earth Engine init (env/service account); sampleRectangle helper
  evapotranspiration.py   ERA5-Land PET/AET (cache npz), regridding, P-PET
  era5_land.py            generic ERA5-Land band retrieval (2 m temperature)
  soil_moisture.py        ERA5-Land soil layers, persistent-deficit runs
  vegetation_analysis.py  MODIS composites on the CHIRPS grid; VCI/TCI/VHI; z-scores
  rainfall_analysis.py    district series, anomalies, seasons, pixel trends (+FDR)
  rainfall_extremes.py    daily CHIRPS via EE; ETCCDI indices
  drought_indices.py      SPI, SPEI, categories, events
  agri_drought.py         multi-indicator counting (no blending), lagged correlation
  climate_analysis.py     trend tables, period comparison, drought frequency
  machine_learning.py     walk-forward ML (MLR, RF, XGBoost, SVR) + baselines, SHAP
  enso.py                 optional Niño 3.4 predictor
  mapping.py              GeoTIFF / GeoJSON / PNG / GIF
  summaries.py            timestamped JSON summaries saved by analysis pages for inclusion in reports
  report_generation.py    PDF builder and rule-based key findings
  station_validation.py   CHIRPS vs user-supplied station CSV
  validation.py           QC checks, inventory
  static_layers.py        DEM, WorldCover fractions, WorldPop on the CHIRPS grid (one-off, cached)
  exposure.py             hazard x exposure tables, frequency maps, hotspots
  system_check.py         first-run diagnostics: packages, folders, network sources, every configured Earth Engine asset
  wapor.py                WaPOR v3/v2 dekadal ET/RET/NPP: monthly totals on the CHIRPS grid, field AOI series
  wapor_analysis.py       relative ET, seasonal productivity, three-way ET comparison, AOI monthly/anomalies
  smap.py                 SMAP L4 monthly soil moisture on the CHIRPS grid; recent-daily district view
  soil_crosscheck.py      ERA5-Land vs SMAP agreement (values, anomalies, drought months), rainfall response
  sentinel2.py            Sentinel-2 L2A NDVI/EVI/NDMI: SCL masking, per-AOI acquisition statistics, cleaning, monthly medians, anomalies, MODIS comparison
  era5_precip.py          ERA5-Land monthly precipitation (native-grid cache, mm conversion, negative clipping)
  imerg.py                GPM IMERG monthly/daily via Earth Engine (native 0.1 deg cache, unit conversion on load)
  rainfall_crosscheck.py  CHIRPS vs IMERG: annual/trend/SPI agreement, daily categorical skill, extremes
  mod16.py                MOD16A2GF monthly ET/PET on the CHIRPS grid (exact composite weighting)
  et_crosscheck.py        ERA5-Land vs MOD16 agreement, PET variants, SPEI sensitivity
  gridded_forecast.py     per-cell ridge forecasts, walk-forward skill maps, field-skill rule
  sar_flood.py            Sentinel-1 change-detection flood extent (Earth Engine), statistics, sensitivity, run record
utils/                    statistics, geospatial, layers registry, visualization, report_builder, helpers (cached loaders), provenance
scripts/                  update_data.py, generate_docs.py
tests/                    unit, reference, leakage and (slow) page smoke tests; synthetic.py is test-only
data/                     boundaries/, cache/ (retrieved datasets), processed/ (ML summaries used by reports)
```
**Data flow:** retrieval writes per-month/year files to `data/cache` → `utils/helpers.py` loads them into xarray stacks on the CHIRPS grid
(cached per session; keys change when file counts change) → `utils/layers.py` derives layers on demand → pages render, export and report.
All gridded layers share the CHIRPS 0.05° grid, so layers align pixel-for-pixel.
