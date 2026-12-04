"""Dataset documentation (streamlit-free)."""
PROVENANCE = {
    "CHIRPS v2.0 monthly": dict(
        source="Climate Hazards Center, UC Santa Barbara (Funk et al. 2015, doi:10.1038/sdata.2015.66)",
        resolution="0.05° (~5.5 km), monthly sum", units="mm/month", coverage="1981–present (~1 month latency)",
        limitations="Blend of satellite IR, station data and model fields; sparse station coverage in the "
                    "Lower Shire means local convective/orographic extremes may be under- or over-estimated; "
                    "pixel-scale values are less reliable than area means."),
    "geoBoundaries gbOpen MWI ADM2": dict(
        source="geoBoundaries (William & Mary geoLab), open licence", resolution="vector, district level",
        units="degrees (EPSG:4326)", coverage="Malawi",
        limitations="District polygons are not an official survey product; Traditional Authority (ADM3) "
                    "boundaries are not used until a verified source is added."),
}

PROVENANCE["ERA5-Land monthly (PET, AET)"] = dict(
    source="ECMWF/Copernicus ERA5-Land via Google Earth Engine (ECMWF/ERA5_LAND/MONTHLY_AGGR)",
    resolution="~0.1° (≈11 km), monthly sum", units="mm/month (converted from m; sign flipped to positive)",
    coverage="1950–present (~2–3 month latency)",
    limitations="Reanalysis, not observation. ERA5-Land potential evaporation is known to run high in dry "
                "climates, which makes SPEI/water-deficit magnitudes too negative in absolute terms; the "
                "standardised SPEI is less affected than raw P−PET. PET and AET are different quantities. "
                "Regridded to 0.05° by nearest neighbour, so SPEI detail follows the 0.1° PET field.")

PROVENANCE["MODIS NDVI/EVI (MOD13Q1 v061)"] = dict(
    source="NASA LP DAAC MOD13Q1 via Google Earth Engine; SummaryQA ≤ 1 (good/marginal) kept",
    resolution="250 m, 16-day → monthly mean → 0.05° area mean", units="index (scaled ×0.0001 applied)",
    coverage="Feb 2000–present",
    limitations="Cloud/aerosol gaps leave months empty (count layer provided); sugarcane, grassland and cropland mix within "
                "a 5.5 km cell, so values describe the cell, not individual fields. Record is too short for 1991–2020 "
                "baselines; 2001–2020 is used.")
PROVENANCE["MODIS LST (MOD11A2 v061)"] = dict(
    source="NASA LP DAAC MOD11A2 via Google Earth Engine; QC_Day ≤ 1 kept", resolution="1 km, 8-day → monthly mean → 0.05°",
    units="°C (clear-sky daytime surface temperature)", coverage="Feb 2000–present",
    limitations="Clear-sky bias: cloudy days are missing, so wet-season means are warm-biased; LST is not air temperature. "
                "Baseline 2001–2020.")
PROVENANCE["ERA5-Land soil moisture"] = dict(
    source="ECMWF ERA5-Land volumetric_soil_water_layer_1–3 via Google Earth Engine", resolution="~0.1°, monthly mean",
    units="m³/m³ (layers: 0–7, 7–28, 28–100 cm)", coverage="1950–present",
    limitations="Model-based, not measured; no irrigation represented, so irrigated cane areas are not reflected. "
                "SMAP (2015–) is too short for a 30-year baseline and is not used here.")

PROVENANCE["CHIRPS v2.0 daily"] = dict(
    source="CHC/UCSB CHIRPS v2.0 daily via Earth Engine (UCSB-CHG/CHIRPS/DAILY)", resolution="0.05°, daily", units="mm/day",
    coverage="1981–present (~2-day latency, preliminary until final)",
    limitations="Daily values are less reliable than monthly totals: satellite/gauge blending smooths convective peaks, so "
                "RX1day/RX5day are likely underestimated and wet-day frequency overestimated (drizzle). Indices are "
                "suited to relative change, not absolute extremes.")
PROVENANCE["ERA5-Land 2 m temperature"] = dict(
    source="ECMWF ERA5-Land temperature_2m via Earth Engine", resolution="~0.1°, monthly mean", units="°C (converted from K)",
    coverage="1950–present", limitations="Reanalysis, not station observation; trends can reflect changes in assimilated "
                                          "data. Verify against local station records before publication.")

PROVENANCE["Copernicus GLO-30 DEM"] = dict(
    source="Copernicus DEM GLO-30 via Google Earth Engine (COPERNICUS/DEM/GLO30)", resolution="~30 m → 0.05° (mean/min/max; slope computed at 30 m then averaged)",
    units="m above the EGM2008 geoid; slope in degrees", coverage="Global, single epoch",
    limitations="A surface model (includes tree canopy and buildings). Vertical accuracy is at the few-metre level, which is comparable to "
                "floodplain relief in the Lower Shire, so elevation bands here describe broad terrain, not flood depth.")
PROVENANCE["ESA WorldCover 2021"] = dict(
    source="ESA WorldCover v200 via Google Earth Engine (ESA/WorldCover/v200)", resolution="10 m → 0.05° class fractions (mean of class indicators)",
    units="fraction of the 0.05° cell (0–1) per class", coverage="2021 snapshot",
    limitations="Single-year classification; producer-reported accuracy is roughly three-quarters overall and lower for cropland vs grassland/shrub "
                "separation. Not for change detection against other versions. Irrigated sugarcane is within 'Cropland'.")
PROVENANCE["WorldPop population (100 m)"] = dict(
    source="WorldPop Global Project via Google Earth Engine (WorldPop/GP/100m/pop), latest year available for Malawi", resolution="100 m → 0.05° cell totals (summed)",
    units="persons per cell", coverage="2020 (latest in the collection at retrieval; the year is recorded in the cache)",
    limitations="Modelled gridded estimates, not a census count; static, so it ignores seasonal movement, displacement and growth after the "
                "population year. Grid totals are checked against an independent Earth Engine sum and polygon-exact district totals.")

PROVENANCE["Sentinel-1 GRD (SAR)"] = dict(
    source="Copernicus Sentinel-1 C-band SAR, GRD, IW mode, via Google Earth Engine (COPERNICUS/S1_GRD); backscatter in dB (thermal-noise removed, calibrated, terrain-corrected)",
    resolution="10 m (analysis aggregated at 20–50 m)", units="dB (VV or VH backscatter)", coverage="2014–present; revisit of a few days to ~12 days depending on satellites and orbit",
    limitations="Detects open water as low backscatter. Flooded vegetation (e.g. sugarcane, trees) and some urban flooding are under-detected; wind-roughened water, "
                "radar shadow, dry sand and smooth surfaces cause errors; images are not simultaneous with peak flooding; thresholds are generic, not locally calibrated; "
                "results are not validated against ground or optical reference unless you supply it.")
PROVENANCE["JRC Global Surface Water"] = dict(
    source="EC JRC Global Surface Water v1.4 via Google Earth Engine (JRC/GSW1_4/GlobalSurfaceWater)", resolution="30 m", units="% of valid observations with water (occurrence)",
    coverage="1984–2021 observation record", limitations="Landsat-based; misses water obscured by cloud or vegetation; used here only to mask permanent water (occurrence threshold set by the user).")

PROVENANCE["MODIS MOD16A2GF ET/PET"] = dict(
    source="NASA LP DAAC MOD16A2GF v061 (gap-filled 8-day evapotranspiration and potential evapotranspiration) via Google Earth Engine (MODIS/061/MOD16A2GF)",
    resolution="500 m, 8-day → monthly (composites split exactly across month boundaries) → 0.05° area mean of valid pixels", units="mm/month (kg/m²/8-day × 0.1)", coverage="2000–present (weeks of latency)",
    limitations="A model estimate (Penman-Monteith driven by NASA GMAO meteorology and MODIS vegetation inputs), not a measurement, so agreement with ERA5-Land is not accuracy. "
                "Only vegetated land has values (water, urban, barren are fill and masked); cells with under half valid pixels are masked; irrigated cropland is not specifically represented. "
                "Record starts 2000, so MOD16-based indices use a 2001–2020 baseline.")

PROVENANCE["GPM IMERG V07 (Final Run)"] = dict(
    source="NASA GPM IMERG V07 via Google Earth Engine (NASA/GPM_L3/IMERG_MONTHLY_V07 and NASA/GPM_L3/IMERG_V07); multi-satellite microwave/infrared estimates calibrated to GPCC gauges at monthly scale",
    resolution="0.1° (≈11 km), monthly (mean rate × hours) or daily (sum of half-hourly rates × 0.5 h)", units="mm/month, mm/day", coverage="June 2000–present (Final Run latency of a few months)",
    limitations="A satellite-gauge product with coarser resolution than CHIRPS (0.1° vs 0.05°); sparse gauges in the Lower Shire limit the calibration; orographic and convective extremes are smoothed, "
                "and light-rain frequency is typically overestimated. Compared with CHIRPS it is an independent-ish estimate (both are gauge-adjusted), so agreement is not proof of accuracy. "
                "Daily values keep only days with all 48 half-hours present.")

PROVENANCE["Sentinel-2 L2A (surface reflectance)"] = dict(
    source="Copernicus Sentinel-2 MSI Level-2A (Sen2Cor) via Google Earth Engine (COPERNICUS/S2_SR_HARMONIZED, harmonised across processing baselines)", resolution="10 m (B2, B3, B4, B8), 20 m (B11); ~5-day revisit with two satellites",
    units="reflectance (×0.0001); NDVI, EVI, NDMI dimensionless", coverage="Systematic L2A over Africa from about late 2018 (check coverage in your AOI)",
    limitations="Clouds and shadows are masked with the Scene Classification Layer (SCL), which misses thin cloud and haze and over-masks some bright surfaces; wet-season gaps are common. NDVI saturates over dense canopy "
                "(mature sugarcane), where EVI and NDMI respond better; NDMI uses 20 m B11 resampled to 10 m. The record is short (about 6 years), so anomaly baselines are indicative only. "
                "Area means over a polygon mix land covers: use field-scale polygons for field-scale interpretation.")

PROVENANCE["NASA SMAP L4 soil moisture"] = dict(
    source="NASA SMAP Level-4 Global 3-hourly 9 km Surface and Root Zone Soil Moisture (SPL4SMGP) via Google Earth Engine (NASA/SMAP/SPL4SMGP/007)", resolution="9 km, 3-hourly → monthly mean (≥90% of steps) → 0.05° grid (nearest)",
    units="m³/m³ (surface 0–5 cm; root zone 0–100 cm)", coverage="31 March 2015–present (latency of a few days)",
    limitations="A model (NASA Catchment land-surface model) that assimilates SMAP L-band brightness temperatures, not a direct measurement; gap-free by construction. 9 km cannot resolve fields; irrigation is not modelled, "
                "so irrigated sugarcane may be drier in SMAP than in reality. The record is about ten years, so anomalies use a short 2016–2023 baseline and are indicative only. "
                "Absolute levels depend on model soil parameters and differ from ERA5-Land; compare anomalies, not raw values.")

PROVENANCE["FAO WaPOR v3 (AETI, RET)"] = dict(
    source="FAO WaPOR v3 Level 1 via Google Earth Engine (FAO/WAPOR/3/L1_AETI_D, FAO/WAPOR/3/L1_RET_D)", resolution="AETI 248 m, dekadal (mean daily mm) → monthly totals → 0.05° area mean; RET is coarse (km-scale)",
    units="mm/month (dekad mean daily rate × days in the dekad)", coverage="2018–present (updated every 10 days)",
    limitations="A model (ETLook-based) driven by satellite and meteorological inputs, not a measurement; Level 1 (continental) detail does not resolve individual fields; irrigation is represented only through "
                "its satellite signature; reference ET is coarse; the record is short, so anomalies use a 2018–2023 baseline and are indicative. v3 and v2 are different processing generations: do not splice them.")
PROVENANCE["FAO WaPOR v2 (AETI, NPP)"] = dict(
    source="FAO WaPOR v2 Level 1 via Google Earth Engine (FAO/WAPOR/2/L1_AETI_D, FAO/WAPOR/2/L1_NPP_D)", resolution="248 m, dekadal (mean daily) → monthly totals → 0.05° area mean",
    units="ET mm/month; NPP g/m² per month (catalogue unit 'g/m²', mean daily NPP per dekad × days; verify unit conventions against the FAO methodology before publication)", coverage="2009–March 2023 (end of the v2 series in Earth Engine)",
    limitations="Model-based ET and NPP at 250 m (ETLook and a light-use-efficiency NPP model); not field-resolving; NPP is not crop yield; v2 ended in 2023, so it cannot monitor the present; "
                "carbon water productivity here (NPP per unit ET) is a landscape indicator, not a yield-based crop water productivity.")

PROVENANCE["ERA5-Land precipitation"] = dict(
    source="ECMWF ERA5-Land monthly aggregates via Google Earth Engine (ECMWF/ERA5_LAND/MONTHLY_AGGR, total_precipitation_sum)", resolution="~0.1° (≈11 km), monthly sum → 0.05° grid (nearest)",
    units="mm/month (converted from metres of water equivalent ×1000; small negative accumulations clipped to 0 and counted)", coverage="1950–present (about three months of latency)",
    limitations="Reanalysis precipitation produced by a forecast model, not satellite- or gauge-adjusted as CHIRPS and IMERG are, so it is a different kind of estimate: expect larger errors in convective rainfall and "
                "timing of individual months. It is useful for long baselines and as a model-based check on the observation-based products. ECMWF documents Known Issues for ERA5-Land "
                "(including swapped evapotranspiration components, which this app does not use) and small negative accumulations.")
