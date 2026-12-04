"""Central configuration. No credentials live here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
BOUNDARY_DIR = DATA / "boundaries"
CACHE_DIR = DATA / "cache"
PROCESSED_DIR = DATA / "processed"

DISTRICTS = ["Chikwawa", "Nsanje"]
STUDY_ISO3 = "MWI"
BOUNDARY_LEVEL = "ADM2"          # Malawi districts in geoBoundaries
BOUNDARY_API = "https://www.geoboundaries.org/api/current/gbOpen/{iso}/{lvl}/"
BOUNDARY_FALLBACK = ("https://media.githubusercontent.com/media/wmgeolab/geoBoundaries/"
                     "main/releaseData/gbOpen/{iso}/{lvl}/geoBoundaries-{iso}-{lvl}.geojson")

# CHIRPS v2.0 (CHC/UCSB). Cloud-optimised GeoTIFFs allow windowed reads (no full download).
CHIRPS_MONTHLY_COG = ("https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_monthly/cogs/"
                      "chirps-v2.0.{year}.{month:02d}.cog")
CHIRPS_DAILY_COG = ("https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_daily/cogs/p05/"
                    "{year}/chirps-v2.0.{year}.{month:02d}.{day:02d}.cog")
CHIRPS_NODATA = -9999.0
CHIRPS_START_YEAR = 1991          # spec: 1991-2025 analysis window
BASELINE = (1991, 2020)           # spec: WMO-style 30-yr baseline
BBOX_PAD_DEG = 0.1                # padding around district bounds when reading windows

RAINY_SEASON = (11, 4)            # Nov-Apr
DRY_SEASON = (6, 9)               # Jun-Sep

# --- Earth Engine / ERA5-Land (Stage 4b) ---
ERA5_COLLECTION = "ECMWF/ERA5_LAND/MONTHLY_AGGR"
ERA5_BANDS = {"pet": "potential_evaporation_sum", "aet": "total_evaporation_sum"}  # metres, negative = upward flux
ERA5_CACHE = CACHE_DIR / "era5land_monthly"

# --- Stages 5-6: vegetation, LST, soil moisture ---
MODIS_NDVI = "MODIS/061/MOD13Q1"      # 250 m, 16-day
MODIS_LST = "MODIS/061/MOD11A2"       # 1 km, 8-day
MODIS_START_YEAR = 2000               # MODIS Terra record begins Feb 2000
MODIS_BASELINE = (2001, 2020)         # MODIS is too short for 1991-2020; min/max indices use this window
VEG_CACHE = CACHE_DIR / "modis_monthly"
SOIL_CACHE = CACHE_DIR / "era5land_soil"
SOIL_BANDS = {"sm1": "volumetric_soil_water_layer_1",   # 0-7 cm
              "sm2": "volumetric_soil_water_layer_2",   # 7-28 cm
              "sm3": "volumetric_soil_water_layer_3"}   # 28-100 cm (main sugarcane root zone)

# --- Stage 7: climate change / extremes ---
CHIRPS_DAILY_EE = "UCSB-CHG/CHIRPS/DAILY"
DAILY_CACHE = CACHE_DIR / "chirps_daily_ee"
T2M_CACHE = CACHE_DIR / "era5land_t2m"
WET_DAY_MM = 1.0                                   # ETCCDI wet-day threshold
CHANGE_PERIODS = [(1991, 2000), (2001, 2010), (2011, 2020), (2021, 2025)]

# --- Stage 8: machine learning ---
ENSO_URL = "https://psl.noaa.gov/data/correlation/nina34.anom.data"   # NOAA PSL Nino 3.4 anomaly (ERSST), monthly
ENSO_CACHE = CACHE_DIR / "nino34_monthly.csv"
ML_FIRST_TEST_YEAR = 2012          # earliest walk-forward test year (SPI-12 needs >= 20 complete baseline years: 1992-2011)
ML_SEED = 42

VERSION = "1.12.0"

# --- Exposure and land context ---
STATIC_CACHE = CACHE_DIR / "static_layers.npz"
DEM_COLLECTION = "COPERNICUS/DEM/GLO30"            # Copernicus GLO-30 DEM, ~30 m
LANDCOVER_COLLECTION = "ESA/WorldCover/v200"       # ESA WorldCover 2021, 10 m
WORLDPOP_COLLECTION = "WorldPop/GP/100m/pop"       # WorldPop 100 m population counts
LC_CLASSES = {10: ("Tree cover", "#006400"), 20: ("Shrubland", "#ffbb22"), 30: ("Grassland", "#ffff4c"), 40: ("Cropland", "#f096ff"),
              50: ("Built-up", "#fa0000"), 60: ("Bare / sparse vegetation", "#b4b4b4"), 70: ("Snow and ice", "#f0f0f0"),
              80: ("Permanent water", "#0064c8"), 90: ("Herbaceous wetland", "#0096a0"), 95: ("Mangroves", "#00cf75"),
              100: ("Moss and lichen", "#fae6a0")}
ELEVATION_BANDS = [0, 100, 200, 400, 800, 5000]    # m

# --- Sentinel-1 flood module ---
S1_COLLECTION = "COPERNICUS/S1_GRD"
GSW_IMAGE = "JRC/GSW1_4/GlobalSurfaceWater"

# --- MOD16 cross-check ---
MOD16_COLLECTION = "MODIS/061/MOD16A2GF"          # gap-filled 8-day ET/PET, 500 m
MOD16_CACHE = CACHE_DIR / "mod16_monthly"
MOD16_START_YEAR = 2000
MOD16_FILL = 32760                                  # values above this are fill (water, urban, barren, snow)
MOD16_MIN_VALID_FRACTION = 0.5                      # cells with fewer valid 500 m pixels are masked

# --- GPM IMERG ---
IMERG_MONTHLY = "NASA/GPM_L3/IMERG_MONTHLY_V07"     # monthly mean rate (mm/hr), 0.1 deg
IMERG_HALFHOURLY = "NASA/GPM_L3/IMERG_V07"          # half-hourly rate (mm/hr), 0.1 deg
IMERG_MONTHLY_CACHE = CACHE_DIR / "imerg_monthly"
IMERG_DAILY_CACHE = CACHE_DIR / "imerg_daily"
IMERG_START_YEAR = 2000                             # data begin June 2000
IMERG_BASELINE = (2001, 2020)

# --- Sentinel-2 indices ---
S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"       # Level-2A surface reflectance, harmonised across processing baselines
S2_KEEP_SCL = [4, 5, 6]                             # vegetation, bare soil, water (clouds, shadow, cirrus, snow, no-data, saturated, dark, unclassified masked)
S2_DEFAULT_START = "2019-01-01"                     # systematic L2A coverage over Africa; check your AOI
S2_MAX_AOIS = 30

# --- SMAP ---
SMAP_L4 = "NASA/SMAP/SPL4SMGP/007"                  # SMAP Level-4 global 3-hourly 9 km (model assimilating SMAP brightness temperature)
SMAP_CACHE = CACHE_DIR / "smap_monthly"
SMAP_START_YEAR = 2015                              # data begin 31 March 2015
SMAP_BASELINE = (2016, 2023)                        # short: anomalies are indicative
SMAP_MIN_BASELINE = 6                               # minimum baseline years per calendar month for a z-score
SMAP_MIN_COVERAGE = 0.9                             # share of expected 3-hourly steps required for a monthly mean

# --- FAO WaPOR (Level 1, ~250 m, dekadal). Collection IDs, bands and scale factors verified against the Earth Engine catalogue. ---
WAPOR = {
    "v3": dict(label="WaPOR v3 (2018-present)", aeti="FAO/WAPOR/3/L1_AETI_D", aeti_band="L1-AETI-D", aeti_scale=0.1,
               ret="FAO/WAPOR/3/L1_RET_D", ret_band="L1-RET-D", ret_scale=0.1,
               npp=None, npp_band=None, npp_scale=None),      # no v3 NPP collection is listed in the catalogue: left disabled until you add one
    "v2": dict(label="WaPOR v2 (2009 - March 2023)", aeti="FAO/WAPOR/2/L1_AETI_D", aeti_band="L1_AETI_D", aeti_scale=0.1,
               ret=None, ret_band=None, ret_scale=None,
               npp="FAO/WAPOR/2/L1_NPP_D", npp_band="L1_NPP_D", npp_scale=0.001),
}
WAPOR_CACHE = {"v3": CACHE_DIR / "wapor_v3_monthly", "v2": CACHE_DIR / "wapor_v2_monthly"}
WAPOR_START_YEAR = {"v3": 2018, "v2": 2009}
WAPOR_BASELINE = {"v3": (2018, 2023), "v2": (2010, 2021)}
WAPOR_MIN_BASELINE = 4

# --- ERA5-Land total precipitation (third rainfall product) ---
ERA5_PRECIP_BANDS = {"pr": "total_precipitation_sum"}    # metres of water equivalent, monthly sum (Earth Engine MONTHLY_AGGR '_sum' convention)
ERA5_PRECIP_CACHE = CACHE_DIR / "era5land_precip"
ERA5_PRECIP_START_YEAR = 1981                              # matches CHIRPS; the reanalysis itself begins in 1950
