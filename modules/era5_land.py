"""Generic ERA5-Land monthly band retrieval (Earth Engine) with per-year caching. Used for 2 m temperature."""
from __future__ import annotations
import numpy as np
import pandas as pd
import xarray as xr

import config


def fetch_bands(bounds, bands: dict, cache_dir, start_year=config.CHIRPS_START_YEAR, progress=None) -> dict:
    from modules.gee_connection import init_ee, sample_rectangle
    ok, msg = init_ee()
    if not ok:
        raise RuntimeError(msg)
    import ee
    cache_dir.mkdir(parents=True, exist_ok=True)
    col = ee.ImageCollection(config.ERA5_COLLECTION)
    ok_y, failed = [], []
    years = list(range(start_year, pd.Timestamp.today().year + 1))
    for i, y in enumerate(years):
        try:
            f = cache_dir / f"{y}.npz"
            ys = col.filterDate(f"{y}-01-01", f"{y + 1}-01-01")
            times = ys.sort("system:time_start").aggregate_array("system:time_start").getInfo()
            months = [pd.Timestamp(t, unit="ms").month for t in times]
            have = len(np.load(f)["months"]) if f.exists() else 0
            if months and have < len(months):
                parts = [ys.filter(ee.Filter.calendarRange(m, m, "month")).first().select(list(bands.values()))
                         .rename([f"m{m:02d}_{k}" for k in bands]) for m in months]
                props = sample_rectangle(ee.Image.cat(parts + [ee.Image.pixelLonLat()]), bounds)
                out = {k: np.stack([np.array(props[f"m{m:02d}_{k}"], dtype="float64") for m in months]) for k in bands}
                for k in out:
                    out[k][out[k] == -9999] = np.nan
                np.savez_compressed(f, months=np.array([f"{y}-{m:02d}" for m in months]),
                                    lon=np.array(props["longitude"]), lat=np.array(props["latitude"]), **out)
            if f.exists():
                ok_y.append(y)
        except Exception as e:
            failed.append((y, f"{type(e).__name__}: {e}"))
        if progress:
            progress((i + 1) / len(years), str(y))
    return dict(ok=ok_y, failed=failed)


def load_var(cache_dir, var: str, target: xr.DataArray, convert=lambda a: a, units="", source="") -> xr.DataArray:
    files = sorted(cache_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No cached data in {cache_dir.name}.")
    arrs, times, lon, lat = [], [], None, None
    for f in files:
        d = np.load(f); arrs.append(d[var]); times += [pd.Timestamp(m + "-01") for m in d["months"]]
        lon, lat = d["lon"][0, :], d["lat"][:, 0]
    da = xr.DataArray(convert(np.concatenate(arrs)), dims=("time", "y", "x"), coords=dict(time=times, y=lat, x=lon),
                      name=var, attrs=dict(units=units, source=source, resolution="~0.1 deg"))
    return da.sel(y=target.y, x=target.x, method="nearest").assign_coords(y=target.y, x=target.x)
