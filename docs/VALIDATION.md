# Testing, quality control and pre-publication checklist

## Automated tests
* `python -m pytest`: unit and reference tests (statistics checked against SciPy; SPI against a direct gamma MLE; the SPEI log-logistic CDF
  against `scipy.stats.fisk`; ETCCDI indices on hand-computed sequences; leakage tests for the ML pipeline; GeoTIFF/GeoJSON round-trips;
  report generation).
* `python -m pytest -m slow`: every page executes end-to-end on a synthetic cache.
Synthetic data are used only in tests to verify code behaviour, never in the application.

## Runtime quality control (Data Explorer → Quality control)
Missing time steps, no-data fractions, unit/range plausibility, boundary-clipping area ratios, robust outlier flags, MODIS
cloud-contamination counts, resolution notes, and dataset provenance (what is cached and when it was written). Data are reported on, never edited.

## Scientific safeguards built in
* SPI: gamma + zero-rainfall mixture; SPEI: log-logistic (PWM) with an empirical fallback that is reported; baseline standardisation check displayed.
* Trend verdicts are downgraded under serial correlation; pixel maps use false-discovery-rate control; no climate-change attribution is claimed.
* Forecasts: walk-forward validation, per-fold standardisation, comparison with climatology and persistence, bootstrap skill interval, and
  no forecast issued when skill is not positive. LSTM is not trained at this sample size and the app says why.

## Pre-publication checklist
0. Run the System Check and keep its JSON report with your project records (it documents which collections and versions were reachable on the day).
1. **Validate rainfall against stations** (Data Explorer → Station validation, which also scores IMERG on the same station-months) for at least the main stations in both districts; report bias, r, KGE. Use the GPM IMERG Cross-check page to show how far CHIRPS-based drought and trend conclusions depend on the rainfall product.
   Consider bias-correcting CHIRPS if relative bias is large.
2. **Check ERA5-Land PET** against FAO-56 PET from station data, and use the PET and ET Cross-check page (MOD16) to see how much the PET source changes SPEI; ERA5-Land PET is known to run high in dry regions. MOD16 is itself a model, so it supplements, not replaces, station data.
3. **Check temperature trends** against station records before stating any warming.
4. **Review boundaries** with the Malawi government/HDX source your institution recognises; geoBoundaries is not an official survey.
5. **Record versions**: app version, retrieval dates (Data Explorer → Catalogue), and the baselines used. Final CHIRPS replaces preliminary values.
6. **Report limitations** from `docs/DATASETS.md` and the PDF report section 10; state the length of record and that ENSO dominates variability.
7. **Forecasts**: publish skill and interval, not just the point forecast; state when no model beat climatology.
8. **Flood extent**: compare the Sentinel-1 result with an independent reference (optical imagery such as Sentinel-2 water indices on a clear day, gauge levels, or field/agency reports) for at least one known event before quoting areas; report the sensitivity range and S1 coverage; state that flooded vegetation is under-detected.
9. **Sentinel-2 indices**: inspect the cloud-contamination table for the months you rely on, state the accepted-acquisition counts, check the cross-sensor result against MODIS, and avoid quoting NDVI differences over dense cane where NDVI saturates.
10. **Soil moisture**: report ERA5-Land and SMAP side by side for key statements (SMAP page, cross-check tab), state that SMAP L4 is a model with a short baseline, and prefer field probes or irrigation-scheduling records for field-scale conclusions.
11. **Reports**: summaries in a PDF are snapshots; re-run each analysis page after retrieving new data, and check the 'computed' timestamp in each report section before circulating it.
12. **WaPOR**: state the version (v2 and v3 are not comparable), quote ET as a range across WaPOR, MOD16 and ERA5-Land, do not describe carbon water productivity as crop water productivity, and verify NPP units against the FAO methodology.
13. **Rainfall products**: state that ERA5-Land is model output (not gauge-adjusted); where CHIRPS, IMERG and ERA5-Land disagree on a conclusion, report the range, and prefer station validation to decide.
14. **Cite data**: CHIRPS (Funk et al. 2015), ERA5-Land (Muñoz-Sabater et al. 2021), MODIS (NASA LP DAAC), geoBoundaries (Runfola et al. 2020).
