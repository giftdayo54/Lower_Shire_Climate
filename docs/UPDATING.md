# Updating the application with new observations

All retrievals are incremental: only months or years missing from `data/cache/` are fetched, and the current (incomplete) year is
re-checked so new months are added when the source publishes them.

## From the UI
Re-click the retrieve buttons: main page (CHIRPS), Water Balance (ERA5-Land PET/AET), Agricultural Drought (MODIS, soil moisture),
WaPOR ET and Biomass (`--wapor --wapor-version v3|v2|both`), SMAP Soil Moisture (SMAP monthly; `--smap` on the command line), Climate Variability and Change (daily CHIRPS, 2 m temperature), PET and ET Cross-check (MOD16), ERA5-Land Rainfall Cross-check (`--era5precip`), GPM IMERG Cross-check (monthly and daily; or `--imerg` / `--imerg-daily --daily-from YEAR` on the command line; daily retrieval is slow).

## From the command line (and cron)
```bash
python scripts/update_data.py --all                # everything
python scripts/update_data.py --rainfall --era5    # a subset; add --dry-run to preview
```
Exit code 1 means at least one retrieval failed (nothing is ever estimated). Example weekly cron line:
`0 5 * * 1 cd /srv/lower_shire && .venv/bin/python scripts/update_data.py --all >> update.log 2>&1`
Restart or clear the Streamlit cache (the app re-reads caches when file counts change) to see new data.

Static context layers (DEM, land cover, population) are retrieved once from the Exposure page (or `--static`); refresh only when you want a newer WorldPop year.

## Source latencies
CHIRPS monthly about 1 month; ERA5-Land about 2–3 months; MODIS a few weeks (the last incomplete month is skipped); CHIRPS daily a few days
(preliminary until final). Indices for the newest months can change when final data replace preliminary values.

## Changing the study area or baselines
`config.py`: `DISTRICTS`, `BASELINE` (1991–2020), `MODIS_BASELINE`, `CHANGE_PERIODS`, season months. After changing a baseline, no cached
data need to be re-downloaded; boundary changes require deleting `data/cache/chirps_monthly` (the clipped window depends on the bounds).

## Regenerating documentation
`python scripts/generate_docs.py` rewrites `docs/DATASETS.md` and `docs/METHODOLOGY.md` from the code.
