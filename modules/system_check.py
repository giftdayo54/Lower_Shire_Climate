"""First-run diagnostics: does this installation reach every data source, and do the configured Earth Engine collections, bands and
properties exist? Each failed check names the config setting to correct. Network and Earth Engine calls are injectable for testing."""
from __future__ import annotations
import importlib
import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone

import pandas as pd

import config

PASS, FAIL, WARN, SKIP = "PASS", "FAIL", "WARN", "SKIP"

PACKAGES = [("numpy", True), ("pandas", True), ("scipy", True), ("xarray", True), ("rasterio", True), ("geopandas", True), ("shapely", True), ("streamlit", True),
            ("plotly", True), ("folium", True), ("streamlit_folium", True), ("matplotlib", True), ("sklearn", True), ("xgboost", True), ("shap", False), ("reportlab", True),
            ("PIL", True), ("requests", True), ("ee", False)]


@dataclass
class Check:
    group: str
    name: str
    status: str
    detail: str = ""
    fix: str = ""


def _collections() -> list[dict]:
    """Every Earth Engine asset the app relies on, from config (so edits to config are what get tested)."""
    c = []
    add = lambda label, aid, bands=(), props=(), single=False, fix="": c.append(dict(label=label, id=aid, bands=list(bands), props=list(props), single=single, fix=fix))
    add("ERA5-Land monthly (PET, AET, soil, temperature)", config.ERA5_COLLECTION, list(config.ERA5_BANDS.values()) + list(config.SOIL_BANDS.values()) + list(config.ERA5_PRECIP_BANDS.values()) + ["temperature_2m"], fix="config.ERA5_COLLECTION / ERA5_BANDS / SOIL_BANDS")
    add("MODIS NDVI/EVI", config.MODIS_NDVI, ["NDVI", "EVI", "SummaryQA"], fix="config.MODIS_NDVI")
    add("MODIS LST", config.MODIS_LST, ["LST_Day_1km", "QC_Day"], fix="config.MODIS_LST")
    add("MODIS MOD16 ET/PET", config.MOD16_COLLECTION, ["ET", "PET"], fix="config.MOD16_COLLECTION")
    add("CHIRPS daily (Earth Engine)", config.CHIRPS_DAILY_EE, ["precipitation"], fix="config.CHIRPS_DAILY_EE")
    add("GPM IMERG monthly", config.IMERG_MONTHLY, ["precipitation"], fix="config.IMERG_MONTHLY")
    add("GPM IMERG half-hourly", config.IMERG_HALFHOURLY, ["precipitation"], fix="config.IMERG_HALFHOURLY")
    add("SMAP L4", config.SMAP_L4, ["sm_surface", "sm_rootzone"], fix="config.SMAP_L4")
    add("Sentinel-2 L2A", config.S2_COLLECTION, ["B2", "B3", "B4", "B8", "B11", "SCL"], ["MGRS_TILE", "CLOUDY_PIXEL_PERCENTAGE"], fix="config.S2_COLLECTION")
    add("Sentinel-1 GRD", config.S1_COLLECTION, ["VV", "VH"], ["instrumentMode", "orbitProperties_pass", "transmitterReceiverPolarisation", "relativeOrbitNumber_start"], fix="config.S1_COLLECTION")
    add("Copernicus DEM", config.DEM_COLLECTION, ["DEM"], fix="config.DEM_COLLECTION")
    add("ESA WorldCover", config.LANDCOVER_COLLECTION, ["Map"], fix="config.LANDCOVER_COLLECTION")
    add("WorldPop", config.WORLDPOP_COLLECTION, ["population"], ["country", "year"], fix="config.WORLDPOP_COLLECTION")
    add("JRC Global Surface Water", config.GSW_IMAGE, ["occurrence"], single=True, fix="config.GSW_IMAGE")
    for v, c_ in config.WAPOR.items():
        add(f"WaPOR {v} actual ET", c_["aeti"], [c_["aeti_band"]], fix=f"config.WAPOR['{v}']")
        if c_["ret"]: add(f"WaPOR {v} reference ET", c_["ret"], [c_["ret_band"]], fix=f"config.WAPOR['{v}']")
        if c_["npp"]: add(f"WaPOR {v} NPP", c_["npp"], [c_["npp_band"]], fix=f"config.WAPOR['{v}']")
    return c


def check_packages() -> list[Check]:
    out = []
    for name, required in PACKAGES:
        try:
            m = importlib.import_module(name)
            out.append(Check("Python", name, PASS, getattr(m, "__version__", "")))
        except Exception as e:
            out.append(Check("Python", name, FAIL if required else WARN, f"{type(e).__name__}: {e}", "pip install -r requirements.txt" if required else "needed only for Earth Engine features: pip install earthengine-api"))
    return out


def check_local() -> list[Check]:
    out = []
    for label, d in (("data/cache", config.CACHE_DIR), ("data/processed", config.PROCESSED_DIR), ("data/boundaries", config.BOUNDARY_DIR)):
        try:
            d.mkdir(parents=True, exist_ok=True); t = d / ".write_test"; t.write_text("x"); t.unlink()
            out.append(Check("Local", f"{label} writable", PASS))
        except Exception as e:
            out.append(Check("Local", f"{label} writable", FAIL, str(e), "check folder permissions"))
    try:
        from utils.geospatial import load_districts
        g = load_districts()
        out.append(Check("Local", "District boundaries", PASS, ", ".join(g["district"])))
    except Exception as e:
        out.append(Check("Local", "District boundaries", FAIL, str(e)[:200], "see docs/INSTALL.md (manual boundary download) or config.DISTRICTS"))
    return out


def _default_get(url, headers=None, timeout=30):
    import requests
    return requests.get(url, headers=headers or {}, timeout=timeout)


def check_network(http_get=None) -> list[Check]:
    http_get = http_get or _default_get          # resolved at call time so tests and callers can substitute it
    out = []
    url = config.CHIRPS_MONTHLY_COG.format(year=2020, month=1)
    try:
        r = http_get(url, headers={"Range": "bytes=0-1023", "User-Agent": "lower-shire-climate/diagnostic"})
        ok = r.status_code in (200, 206)
        out.append(Check("Network", "CHIRPS monthly COG (CHC)", PASS if ok else FAIL, f"HTTP {r.status_code} for {url}", "" if ok else "config.CHIRPS_MONTHLY_COG (or the CHC server is unavailable)"))
    except Exception as e:
        out.append(Check("Network", "CHIRPS monthly COG (CHC)", FAIL, f"{type(e).__name__}: {e}", "check internet access / proxy; config.CHIRPS_MONTHLY_COG"))
    try:
        r = http_get(config.BOUNDARY_API.format(iso=config.STUDY_ISO3, lvl=config.BOUNDARY_LEVEL))
        out.append(Check("Network", "geoBoundaries API", PASS if r.status_code == 200 else WARN, f"HTTP {r.status_code}", "" if r.status_code == 200 else "use the manual boundary download in docs/INSTALL.md"))
    except Exception as e:
        out.append(Check("Network", "geoBoundaries API", WARN, f"{type(e).__name__}: {e}", "use the manual boundary download in docs/INSTALL.md"))
    try:
        from modules.enso import parse_psl
        r = http_get(config.ENSO_URL)
        s = parse_psl(r.text) if r.status_code == 200 else None
        good = s is not None and s.notna().sum() > 100
        out.append(Check("Network", "Nino 3.4 (NOAA PSL)", PASS if good else WARN, f"HTTP {r.status_code}; {int(s.notna().sum()) if s is not None else 0} values parsed", "" if good else "config.ENSO_URL (forecasts run without ENSO if unavailable)"))
    except Exception as e:
        out.append(Check("Network", "Nino 3.4 (NOAA PSL)", WARN, f"{type(e).__name__}: {e}", "config.ENSO_URL (forecasts run without ENSO if unavailable)"))
    return out


def _ee_fetch(obj, key=None):
    return obj.getInfo()


def check_collection(ee, spec: dict, fetch=_ee_fetch) -> Check:
    g, name = "Earth Engine", spec["label"]
    try:
        if spec["single"]:
            bands = fetch(ee.Image(spec["id"]).bandNames(), ("bands", spec["id"]))
            n, props, tmin, tmax = 1, [], None, None
        else:
            col = ee.ImageCollection(spec["id"])
            n = int(fetch(col.size(), ("size", spec["id"])))
            if n == 0:
                return Check(g, name, FAIL, f"{spec['id']} exists but is empty", f"check {spec['fix']}")
            first = col.first()
            bands = fetch(first.bandNames(), ("bands", spec["id"]))
            props = fetch(first.propertyNames(), ("props", spec["id"]))
            tmin = fetch(col.aggregate_min("system:time_start"), ("tmin", spec["id"])); tmax = fetch(col.aggregate_max("system:time_start"), ("tmax", spec["id"]))
    except Exception as e:
        return Check(g, name, FAIL, f"{spec['id']}: {type(e).__name__}: {str(e)[:160]}", f"asset not found or not accessible: correct {spec['fix']}")
    miss_b = [b for b in spec["bands"] if b not in bands]
    miss_p = [p for p in spec["props"] if p not in props]
    span = ""
    if tmin and tmax:
        span = f"; data {pd.Timestamp(tmin, unit='ms'):%Y-%m-%d} to {pd.Timestamp(tmax, unit='ms'):%Y-%m-%d}"
    if miss_b or miss_p:
        return Check(g, name, FAIL, f"{spec['id']}: missing bands {miss_b}, properties {miss_p}; actual bands: {list(bands)[:12]}", f"correct {spec['fix']} (the code relies on these names)")
    return Check(g, name, PASS, f"{spec['id']}: {n if n != 1 else 'image'} {'images' if n != 1 else ''}{span}".replace("image images", "image"))


def check_earth_engine(ee=None, fetch=_ee_fetch, only: list[str] | None = None) -> list[Check]:
    out = []
    if ee is None:
        from modules.gee_connection import init_ee
        ok, msg = init_ee()
        if not ok:
            return [Check("Earth Engine", "Connection", FAIL, msg, "docs/GEE_AUTH.md")]
        import ee as _ee
        ee = _ee
        out.append(Check("Earth Engine", "Connection", PASS, msg))
    for spec in _collections():
        if only and spec["label"] not in only:
            continue
        out.append(check_collection(ee, spec, fetch))
    try:
        from modules.wapor import check_dekad_starts
        for v, c_ in config.WAPOR.items():
            try:
                check_dekad_starts(ee, c_["aeti"], fetch=lambda o: fetch(o, ("dekad", v)))
                out.append(Check("Earth Engine", f"WaPOR {v} dekad start dates", PASS, "dekads start on days 1, 11, 21"))
            except Exception as e:
                out.append(Check("Earth Engine", f"WaPOR {v} dekad start dates", FAIL, str(e)[:200], "monthly weighting would be wrong; report this"))
    except Exception:
        pass
    try:
        n = int(fetch(ee.ImageCollection(config.WORLDPOP_COLLECTION).filter(ee.Filter.eq("country", config.STUDY_ISO3)).size(), ("worldpop_country", None)))
        out.append(Check("Earth Engine", "WorldPop has Malawi", PASS if n > 0 else FAIL, f"{n} images for country {config.STUDY_ISO3}", "" if n > 0 else "WorldPop country filter in modules/static_layers.py and modules/sar_flood.py"))
    except Exception as e:
        out.append(Check("Earth Engine", "WorldPop has Malawi", WARN, f"{type(e).__name__}: {str(e)[:120]}"))
    return out


def run_checks(include_network: bool = True, include_ee: bool = True, ee=None, fetch=_ee_fetch, http_get=None) -> list[Check]:
    out = check_packages() + check_local()
    if include_network:
        out += check_network(http_get)
    if include_ee:
        out += check_earth_engine(ee, fetch)
    else:
        out.append(Check("Earth Engine", "All collection checks", SKIP, "skipped"))
    return out


def to_frame(checks: list[Check]) -> pd.DataFrame:
    return pd.DataFrame([asdict(c) for c in checks])


def to_json(checks: list[Check]) -> str:
    return json.dumps(dict(app_version=config.VERSION, generated=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), checks=[asdict(c) for c in checks]), indent=1)


def summary(checks: list[Check]) -> dict:
    d = {s: 0 for s in (PASS, WARN, FAIL, SKIP)}
    for c in checks:
        d[c.status] = d.get(c.status, 0) + 1
    return d
