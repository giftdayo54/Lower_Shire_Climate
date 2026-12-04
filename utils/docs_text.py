"""Methodology text shared by the Methodology page and PDF reports."""
METHODOLOGY_MD = """
**Study area.** Chikwawa and Nsanje districts from geoBoundaries gbOpen (Malawi ADM2), cached locally; names are matched
exactly and the app stops if they are not found (no geometry is constructed by hand).

**Rainfall.** CHIRPS v2.0 monthly (0.05°, mm/month), read as cloud-optimised GeoTIFF windows around the study area.
Area means use pixels whose centres fall inside each district. Missing months are reported, never interpolated.

**Anomalies.** Relative to the calendar-month mean of the baseline (default 1991–2020):
anomaly = x − μ; % deviation = (x − μ)/μ × 100 (undefined where μ < 0.5 mm); z = (x − μ)/σ.
Map anomalies compare the accumulation over the selected period with the sum of baseline monthly means.

**Seasons and years.** Seasons wrap year-end (Nov–Apr is labelled by its start year). Seasons or years with any
missing month are excluded rather than partially summed.

**Trends.** Mann-Kendall (tie-corrected variance, continuity correction), Sen's slope with 95% CI,
OLS slope/R², and coefficient of variation (sample SD / mean). Observed trends over ≤35 years are not climate-change attribution.

**SPI.** k-month rolling sums (k = 1, 3, 6, 12; NaN if any month is missing), fitted per calendar month on the
1991–2020 baseline: gamma (Thom MLE approximation) on non-zero totals, zero-rainfall probability q mixed in
(H = q + (1−q)G), then SPI = Φ⁻¹(H). Pixels or areas with <20 baseline years or <10 non-zero values return no value.
Categories follow the project table. Events use run theory (start SPI ≤ −1, end when SPI > 0); severity = Σ|SPI|.
The app shows the baseline mean/SD of SPI as a standardisation check. Area-mean SPI is computed on district-mean rainfall.

**PET and SPEI.** ERA5-Land monthly `potential_evaporation_sum` (PET) and `total_evaporation_sum` (AET) from Earth Engine,
converted from metres (negative upward) to positive mm/month, regridded by nearest neighbour from ~0.1° to the CHIRPS grid.
D = P − PET; k-month sums; 3-parameter log-logistic per calendar month fitted by unbiased probability-weighted moments
(Vicente-Serrano et al. 2010), SPEI = Φ⁻¹(F). Where the fit is invalid (β ≤ 1) or poor (its CDF departs from the baseline's empirical CDF by more than 0.2, typical of near-symmetric dry-season water balances) the empirical normal score (Gringorten positions) of the baseline is used instead and its share is reported on the drought page; its extremes are capped near ±2.2. Pixels with gaps in the baseline or <20 baseline years return no value.
ERA5-Land PET has known high bias in dry climates; standardisation reduces but does not remove this. MOD16 comparison is pending.

**Vegetation, LST, soil moisture (Stages 5–6).** MODIS MOD13Q1 NDVI/EVI (SummaryQA ≤ 1) and MOD11A2 daytime LST (QC ≤ 1)
are averaged per month in Earth Engine and area-averaged onto the exact CHIRPS grid. Because MODIS starts in 2000,
MODIS indices use a 2001–2020 baseline (not 1991–2020). VCI = 100·(NDVI − min)/(max − min) and TCI = 100·(max − LST)/(max − min),
min/max per calendar month and pixel (≥15 baseline years); VHI = a·VCI + (1 − a)·TCI with a configurable (0.5 default); VHI < 30 is moderate
drought or worse (Kogan). Standardised anomalies (NDVI, EVI, LST, soil moisture, AET) are (x − μ)/σ per calendar month.
Soil moisture is ERA5-Land layers 1–3 (3 = 28–100 cm); SMAP is not used because its record (2015–) cannot support a 30-year baseline.
Persistent deficit = longest run of months with anomaly ≤ −1σ and the share of months inside runs ≥ 3.

**Multi-indicator assessment.** SPI-3, SPEI-3, NDVI z, VHI, soil-moisture z and AET z are shown separately, each with its own
drought rule. The combined view only counts how many indicators are in drought; indicators are never averaged, because they
measure different processes and respond with different lags (see the lagged-correlation table).

**Climate variability and change (Stage 7).** Each annual variable (rainfall, rainy/dry-season rainfall, PET, AET, P−PET,
2 m temperature, MODIS LST, drought frequency) is tested separately with Mann-Kendall, Sen's slope (95% CI), OLS and CV. The
lag-1 autocorrelation of the detrended series is reported and the verdict is downgraded when it exceeds 0.3, because serial
correlation inflates Mann-Kendall significance. Period comparisons use the project periods (1991–2000, 2001–2010, 2011–2020, 2021–2025)
with Mann-Whitney U against the previous period. A significant trend over ≤35 years describes observed variability in that window;
it is not climate-change attribution. Pixel trend maps apply Benjamini-Hochberg false-discovery-rate control.

**Rainfall extremes.** Computed from daily CHIRPS retrieved through Earth Engine (never inferred from monthly data), following ETCCDI:
wet day ≥ 1 mm; RX1day; RX5day; CDD/CWD (longest dry/wet runs); R95p (total rain on days above the per-pixel 95th percentile of
baseline wet-day rain); SDII; PRCPTOT. Years/seasons with any missing day are excluded. Daily CHIRPS smooths convective peaks, so
absolute extremes are likely underestimated; use for relative change.

**Machine-learning forecasts (Stage 8).** Targets: k-month rainfall total ending at t+h (learned as an anomaly from the training
calendar-month climatology) or SPI/SPEI-3/6 at t+h (category derived from the predicted value, so category and severity agree).
Models: multiple linear regression, random forest, XGBoost, support vector regression. Predictors: lagged and accumulated rainfall,
fold-fitted SPI/SPEI, optional ERA5-Land PET/AET/soil moisture/2 m temperature, optional MODIS NDVI/LST, optional Niño 3.4 (lagged ≥ 1 month), month harmonics.
Validation: walk-forward with annual refit starting 2012; each fold uses only origins whose target month is before the test year, and
re-computes climatologies, z-scores and SPI/SPEI distribution fits from that training period only (no random splits, no leakage;
unit tests perturb future data and confirm no past feature changes, and a pure-noise series gives no skill).
Baselines: climatology and persistence. Metrics: RMSE, MAE, R², MSE skill score vs climatology with a moving-block bootstrap 90% interval, anomaly correlation;
for drought also category accuracy, drought-event precision/recall/F1 and confusion matrices. Forecasts are issued only if the best model has positive
out-of-sample skill, with an 80% interval from its validation errors, and are labelled as model output. SHAP is used for tree models.
LSTM is not trained at ~400 monthly samples per area; the app states this instead of reporting unreliable skill.
Seasonal rainfall forecasts at monthly resolution are expected to have little skill beyond ENSO-related signal; a result of "no skill" is a valid finding.

**Maps, exports and reports (Stage 9).** Every layer is a view of a computed or retrieved dataset on the 0.05-degree CHIRPS grid; nothing is drawn
from placeholder values. Season/annual views sum accumulating quantities (rainfall, PET, AET, P−PET) and average the others, and are blank for any pixel
with a missing month; SPI/SPEI are shown monthly only because they describe a rolling window. Rainfall anomaly/deviation over a period compares the period
total with the sum of the baseline monthly means. Exports: GeoTIFF (EPSG:4326, float32, tags for units/source/date), GeoJSON (pixel polygons or district
statistics), PNG (title, legend, units, date, source) and animated GIF. PDF reports contain only computed content; key-findings sentences are generated
by rules that fire only when the underlying number exists, and machine-learning results appear only if a validation was run.

**Exposure and land context.** Copernicus GLO-30 elevation/slope, ESA WorldCover 2021 class fractions and WorldPop population are aggregated in Earth
Engine onto the CHIRPS grid in two exact steps (population summed, others averaged; min/max elevation kept). Checks: grid population is compared with an
independent Earth Engine total and with polygon-exact district totals. Exposure = the sum of population (or cropland area = cropland fraction x cell
area) in cells where a hazard indicator meets its drought rule (SPI/SPEI/anomaly z <= -1, VHI < 30), using only cells with data that month. Layers are static snapshots,
so exposure describes who and what lies in affected cells now, not historical populations. Hotspots are cells in the top quartile of both drought frequency and exposure;
they indicate where to look and are not loss estimates. Elevation bands describe broad terrain only.

**Spatial trend maps.** For rainfall (season, year, dry season), PET, AET, P−PET, temperature, LST, soil moisture and drought frequency (share of months per year at or
below -1), each cell's complete-year series gets a Mann-Kendall test and Sen's slope. Seasons/years with any missing month are excluded. Because neighbouring cells are
spatially correlated, uncorrected counts overstate field significance, so Benjamini-Hochberg false-discovery-rate control is applied and reported; % change per decade is slope x 10 / period mean.

**Gridded forecast maps.** Each cell gets a ridge-regression model (month harmonics, the cell's own rainfall anomalies and SPI-1/3/6/12, optional lagged Niño 3.4) with the same
walk-forward design as the district models (annual refits; climatologies, z-scores and SPI fits recomputed from training data only). Skill is the MSE skill score against climatology with a
12-month block-bootstrap 90% interval (resampling shared across cells). A forecast is drawn only in cells whose lower bound exceeds zero, and only if at least 10% of cells qualify
(about 5% would by chance); otherwise no map is issued.

**MOD16 cross-check.** MOD16A2GF (500 m, 8-day, gap-filled) ET and PET are converted to monthly mm on the CHIRPS grid. Each composite contributes value x (days overlapping
the month / days in the composite) (the last composite of a year is 5-6 days), a cell-month is kept only when valid composites cover every day, and cells with under half valid
500 m pixels are masked. ERA5-Land PET and AET are compared on common months with bias, RMSE, correlation, correlation of deseasonalised anomalies (the honest measure of month-to-month
agreement) and KGE. SPEI is then recomputed with each PET source (identical months and cells, 2001-2020 baseline) and compared by cell correlation, drought-month agreement (critical
success index) and drought-frequency difference; a PET scaled to MOD16 by monthly baseline factors (clipped 0.3-3) is offered as a sensitivity option. MOD16 is itself a model
estimate, so agreement indicates consistency, not accuracy; a goodness-of-fit gate prevents unstable log-logistic fits from confounding the comparison.

**GPM IMERG.** IMERG V07 Final Run is retrieved through Earth Engine at its native 0.1 degrees. Monthly values come from the monthly collection's mean rate (mm/hr) converted with
the true month length (24 x days); daily values sum the half-hourly rates x 0.5 h and are kept only if all 48 half-hours are present. IMERG is repeated onto the 0.05-degree CHIRPS grid
(nearest cell), so cell-level maps carry CHIRPS detail and area statistics are the meaningful comparison. The CHIRPS-vs-IMERG cross-check reports monthly bias, RMSE, correlation of
deseasonalised anomalies and KGE; annual totals and trends (Mann-Kendall, Sen's slope) per product; SPI recomputed from each product on identical months with a common 2001-2022 baseline
(drought-month agreement by critical success index); and, where daily data exist, event detection (POD, false-alarm ratio, CSI, frequency bias at 1/10/25/50 mm/day) and annual maxima.
Both products are gauge-adjusted, so agreement shows consistency, not accuracy; station data remain the reference and can be compared with both products on identical station-months.

**Sentinel-2 indices.** Level-2A surface reflectance (harmonised collection) with the Scene Classification Layer as cloud mask (vegetation, bare soil and water kept; cloud, shadow, cirrus, snow,
saturated, dark and unclassified pixels masked). NDVI, EVI (values outside -1..1 masked) and NDMI (B8, B11) are computed per image. For each user polygon and acquisition the app records the mean of
valid pixels, the cloud-free fraction and the share of the polygon inside the image footprint; acquisitions below the user's thresholds are rejected and reported (never filled), and monthly values are medians
of accepted acquisitions. Anomalies are z-scores against a user-chosen baseline of the same calendar month and are blank with fewer than 3 baseline values. A cross-sensor check compares monthly Sentinel-2
district NDVI with MODIS (correlation, anomaly correlation, bias, slope). A full-district 10 m monthly grid is intentionally not built; 10 m layers are evaluated lazily for inspection and district means use 100 m.

**SMAP soil moisture.** SMAP Level-4 (SPL4SMGP v7: NASA Catchment land-surface model assimilating SMAP L-band brightness temperatures; 9 km, 3-hourly, gap-free) gives surface (0-5 cm) and root-zone (0-100 cm)
soil moisture. Monthly means require at least 90% of the 3-hourly steps and are placed on the 0.05-degree grid by nearest cell. Because the record starts in 2015, anomalies use a 2016-2023 same-month baseline with at
least 6 years per month and are indicative; ERA5-Land (1991 baseline) remains the long-record soil-moisture indicator. The cross-check depth-weights ERA5-Land layers 1-3 to 0-100 cm and compares values, anomalies and
drought months (z <= -1 of the area-mean series) on identical months, and checks the lagged response of each product to the CHIRPS rainfall anomaly. SMAP L4 is a model, so agreement shows consistency, not accuracy;
irrigation is not represented, so irrigated cane may be wetter than SMAP suggests. A recent-daily view (district means, last 30-180 days) is fetched on demand for monitoring between monthly updates.

**Report integration.** Analysis pages (PET/ET and rainfall cross-checks, SMAP cross-check, gridded forecasts, Sentinel-1 flood extent, Sentinel-2 time series) save a small timestamped summary
(title, area, parameters, computed tables, rule-generated key points and any labelling banner) to data/processed when they compute. The Reports page lists these summaries with their computation time and
includes only the ones you tick, each as its own section followed by Limitations. Key points also appear in the report's Key findings, attributed to their analysis. Summaries are snapshots: re-run the
page after updating data. The flood section always carries the remotely-sensed banner and states that flooded cropland is a minimum; gridded forecasts are labelled model-generated.

**WaPOR ET and biomass.** FAO WaPOR Level 1 (about 250 m, dekadal) via Earth Engine: v3 (2018-present) actual ET (AETI) and reference ET, and v2 (2009-March 2023) actual ET and NPP. Dekad values are mean daily rates
(scale 0.1 for ET and reference ET, 0.001 for NPP, as listed in the Earth Engine catalogue); a month's total is the sum over its three dekads (starting on days 1, 11, 21) of rate x days in the dekad,
the dekad start dates are checked before aggregating, and only months with all three dekads are kept. v2 and v3 are different processing generations and are never mixed; v3 has no NPP collection configured. Relative ET is
monthly ET / reference ET (masked where reference ET < 10 mm). Carbon water productivity = seasonal NPP (g C/m2) / seasonal ET (mm) = kg C per m3 of ET: a landscape indicator, not a yield-based crop water productivity.
WaPOR ET is compared with MOD16 ET and ERA5-Land AET on common months (bias, correlation, anomaly correlation). Field polygons get dekadal series, monthly totals, anomalies against a short baseline
(v3 2018-2023, v2 2010-2021) and season totals. WaPOR is a model at a resolution that does not resolve fields; verify NPP unit conventions against the FAO methodology before publication.

**System check.** A diagnostic page and command (scripts/check_setup.py) that verifies Python packages, writable data folders, the district boundaries, the CHIRPS server, the geoBoundaries API, the Nino 3.4 file and, with Earth Engine
authenticated, that every collection named in config.py exists, is non-empty, and has the bands and properties the code relies on (including the WaPOR dekad start dates and WorldPop coverage of Malawi). Failures name the setting to correct.

**ERA5-Land precipitation.** ERA5-Land `total_precipitation_sum` (monthly sum in metres of water equivalent, the Earth Engine MONTHLY_AGGR convention) is cached at its native 0.1 degrees, converted to mm (x1000)
and placed on the CHIRPS grid by nearest cell; the small negative accumulations that ECMWF documents are set to zero and counted. Unlike CHIRPS and IMERG it is reanalysis output from a forecast model, not
satellite- or gauge-adjusted, so it is a model-based check, not an independent observation. The cross-check compares CHIRPS with ERA5-Land (and IMERG when cached) by relative bias, RMSE, correlation of
deseasonalised anomalies and KGE; shows annual totals and trends per product on common complete years; computes the pairwise anomaly correlation and bias between all products and the per-cell spread of mean annual rainfall
across products; recomputes SPI from CHIRPS and ERA5-Land with the common 1991-2020 baseline; and, when the cache starts before 1981, shows the longer model-only ERA5-Land record, clearly marked as such.

**Sentinel-1 flood module.** Remotely sensed open-water flood extent from Sentinel-1 GRD (IW) processed in Earth Engine: median dB backscatter of a dry reference
window and of the event window from the same orbit pass direction, median speckle filter, then flooded = event backscatter below the water threshold AND a drop
larger than the change threshold AND not water in the reference window AND not permanent water (JRC occurrence) AND slope below the limit AND a connected patch of
at least the minimum size. Areas are estimated by sampling at the statistics scale; observation coverage (share of each district seen in both windows) is reported;
flooded cropland and built-up use ESA WorldCover 2021 and flooded population uses WorldPop weighted by the flooded fraction of each 100 m cell. A threshold sensitivity
table, an event time series and a run record (parameters and image IDs) accompany every result. The module reports observed (remotely sensed) extent only; it never
blends it with modelled or forecast extents. Flooded vegetation (including sugarcane) is under-detected, so flooded cropland is a minimum.

**Remaining:** none of the original stages; see the README for optional extensions.
"""
