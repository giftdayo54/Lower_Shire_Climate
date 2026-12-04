"""ERA5-Land monthly PET / AET via Earth Engine, cached per year; regridded onto the CHIRPS grid.

ERA5-Land sign convention: evaporation is negative (upward). We store positive mm/month.
PET = ERA5-Land `potential_evaporation_sum`; AET = `total_evaporation_sum`. They are NOT interchangeable."""
from __future__ import annotations
import re
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import xarray as xr

import config


def _year_file(year):
    config.ERA5_CACHE.mkdir(parents=True, exist_ok=True)
    return config.ERA5_CACHE / f"{year}.npz"


def _fetch_year(ee, year, bounds):
    rect = ee.Geometry.Rectangle(list(bounds), "EPSG:4326", False)
    col = (ee.ImageCollection(config.ERA5_COLLECTION).filterDate(f"{year}-01-01", f"{year + 1}-01-01")
           .sort("system:time_start").select(list(config.ERA5_BANDS.values())))
    times = col.aggregate_array("system:time_start").getInfo()
    if not times:
        return None
    img = col.toBands().addBands(ee.Image.pixelLonLat())
    props = img.sampleRectangle(region=rect, defaultValue=-9999).getInfo()["properties"]
    names = [k for k in props if re.match(r".+_(%s)$" % "|".join(config.ERA5_BANDS.values()), k)]
    out = {}
    for var, band in config.ERA5_BANDS.items():
        keys = [k for k in names if k.endswith("_" + band)]
        # toBands preserves collection (time) order; verify count before trusting it
        if len(keys) != len(times):
            raise RuntimeError(f"{year}: {len(keys)} {band} bands but {len(times)} images")
        arr = np.array([props[k] for k in keys], dtype="float64")
        arr[arr == -9999] = np.nan
        out[var] = -arr * 1000.0                       # m (negative) -> mm (positive)
    months = np.array([datetime.fromtimestamp(t / 1000, timezone.utc).strftime("%Y-%m") for t in times])
    return dict(months=months, lon=np.array(props["longitude"]), lat=np.array(props["latitude"]), **out)


def fetch_era5(bounds, start_year=config.CHIRPS_START_YEAR, progress=None):
    """Download missing/incomplete years. Returns {'ok': years, 'failed': [(year, err)]}."""
    from modules.gee_connection import init_ee
    ok, msg = init_ee()
    if not ok:
        raise RuntimeError(msg)
    import ee
    now = pd.Timestamp.today()
    ok_years, failed = [], []
    years = list(range(start_year, now.year + 1))
    for i, y in enumerate(years):
        f = _year_file(y)
        try:
            n_have = len(np.load(f)["months"]) if f.exists() else 0
            n_avail = ee.ImageCollection(config.ERA5_COLLECTION).filterDate(f"{y}-01-01", f"{y + 1}-01-01").size().getInfo()
            if n_avail and n_have < n_avail:
                data = _fetch_year(ee, y, bounds)
                if data:
                    np.savez_compressed(f, **data)
            if f.exists():
                ok_years.append(y)
        except Exception as e:
            failed.append((y, f"{type(e).__name__}: {e}"))
        if progress:
            progress((i + 1) / len(years), str(y))
    return dict(ok=ok_years, failed=failed)


def load_era5(var: str) -> xr.DataArray:
    """(time, lat, lon) mm/month at ERA5-Land native ~0.1 deg."""
    files = sorted(config.ERA5_CACHE.glob("*.npz"))
    if not files:
        raise FileNotFoundError("No cached ERA5-Land data. Retrieve it from the Water Balance page.")
    arrs, times, lon, lat = [], [], None, None
    for f in files:
        d = np.load(f)
        arrs.append(d[var]); times += [pd.Timestamp(m + "-01") for m in d["months"]]
        lon, lat = d["lon"][0, :], d["lat"][:, 0]
    return xr.DataArray(np.concatenate(arrs), dims=("time", "y", "x"),
                        coords=dict(time=times, y=lat, x=lon), name=var,
                        attrs=dict(units="mm/month", source=f"ECMWF ERA5-Land ({config.ERA5_COLLECTION})",
                                   resolution="~0.1 deg", variable=config.ERA5_BANDS[var]))


def regrid_to(da: xr.DataArray, target: xr.DataArray) -> xr.DataArray:
    """Nearest-neighbour ERA5-Land (0.1 deg) -> CHIRPS (0.05 deg) grid. No smoothing is invented:
    each CHIRPS pixel takes the value of the ERA5-Land cell containing it."""
    return da.sel(y=target.y, x=target.x, method="nearest").assign_coords(y=target.y, x=target.x)


def water_balance(p: xr.DataArray, pet: xr.DataArray) -> xr.DataArray:
    """D = P - PET on common months (mm/month)."""
    common = p.time.to_index().intersection(pet.time.to_index())
    d = p.sel(time=common) - pet.sel(time=common)
    d.name = "P_minus_PET"; d.attrs.update(units="mm/month")
    return d
