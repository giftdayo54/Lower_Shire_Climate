# Installation

**Requirements:** Python 3.10–3.12, about 2 GB free disk for caches, internet access for data retrieval.

```bash
git clone <your repository> lower_shire_climate && cd lower_shire_climate
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py          # http://localhost:8501
```
`rasterio` and `geopandas` install from binary wheels on Windows, macOS and Linux. If a wheel is unavailable for your Python version,
use Python 3.11 or conda (`conda install -c conda-forge geopandas rasterio`).

## First run
0. **System Check:** open the *System Check* page (or run `python scripts/check_setup.py --json report.json`). It tests packages, folders, boundaries, the CHIRPS server, geoBoundaries, the Niño 3.4 file and, with Earth Engine set up, every configured Earth Engine collection, band and property. Each FAIL names the `config.py` setting to correct; share `report.json` when asking for help.
1. **Main page:** *Retrieve / update CHIRPS monthly*. This reads only the study-area window of each monthly cloud-optimised
   GeoTIFF from the CHC server (about 420 small windows from 1991) and caches them in `data/cache/`.
2. Open *Rainfall Monitoring*, *Rainfall Anomalies and Trends* and *Drought Monitoring* (SPI works with CHIRPS alone).
3. Set up Earth Engine ([GEE_AUTH.md](GEE_AUTH.md)), then retrieve: ERA5-Land PET/AET (Water Balance page), MODIS and soil moisture
   (Agricultural Drought page), daily CHIRPS and 2 m temperature (Climate Variability and Change page).

## Troubleshooting
| Symptom | Likely cause and action |
|---|---|
| CHIRPS months listed as failed | The CHC URL pattern or network blocked. Check `config.CHIRPS_MONTHLY_COG` in a browser; the error text is shown in the app. Re-run: only missing months are fetched. |
| "District boundaries could not be loaded" | geoBoundaries download blocked. Download `geoBoundaries-MWI-ADM2.geojson` (gbOpen) manually into `data/boundaries/` as `geoBoundaries_MWI_ADM2.geojson`. |
| "Expected ['Chikwawa','Nsanje'], found …" | The boundary file names differ. The error lists the available names; adjust `config.DISTRICTS`. |
| Earth Engine warnings on pages | See GEE_AUTH.md; the rest of the app keeps working without it. |
| "grid mismatch" during MODIS/daily retrieval | Clear `data/cache/modis_monthly` (or `chirps_daily_ee`) and retry; if it persists report the message. |
| Slow first load | Layers (SPI, SPEI) are computed once and cached for the session. |
