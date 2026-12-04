"""ERA5-Land volumetric soil water (m3/m3) monthly via Earth Engine, at native ~0.1 deg, plus deficit persistence.
SMAP (2015-present) is too short for a 1991-2020 baseline and is not used for anomalies here."""
from __future__ import annotations
import numpy as np
import pandas as pd
import xarray as xr

import config


def _year_file(y):
    config.SOIL_CACHE.mkdir(parents=True, exist_ok=True)
    return config.SOIL_CACHE / f"{y}.npz"


def fetch_soil(bounds, start_year=config.CHIRPS_START_YEAR - 10, progress=None) -> dict:
    from modules.gee_connection import init_ee, sample_rectangle
    ok, msg = init_ee()
    if not ok:
        raise RuntimeError(msg)
    import ee
    col = ee.ImageCollection(config.ERA5_COLLECTION)
    ok_y, failed = [], []
    years = list(range(start_year, pd.Timestamp.today().year + 1))
    for i, y in enumerate(years):
        try:
            f = _year_file(y)
            ys = col.filterDate(f"{y}-01-01", f"{y + 1}-01-01")
            times = ys.sort("system:time_start").aggregate_array("system:time_start").getInfo()
            months = [pd.Timestamp(t, unit="ms").month for t in times]
            have = len(np.load(f)["months"]) if f.exists() else 0
            if months and have < len(months):
                parts = []
                for m in months:
                    im = ys.filter(ee.Filter.calendarRange(m, m, "month")).first().select(list(config.SOIL_BANDS.values()))
                    parts.append(im.rename([f"m{m:02d}_{k}" for k in config.SOIL_BANDS]))
                img = ee.Image.cat(parts + [ee.Image.pixelLonLat()])
                props = sample_rectangle(img, bounds)
                out = {k: np.stack([np.array(props[f"m{m:02d}_{k}"], dtype="float64") for m in months]) for k in config.SOIL_BANDS}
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


def load_soil(var: str, target: xr.DataArray) -> xr.DataArray:
    files = sorted(config.SOIL_CACHE.glob("*.npz"))
    if not files:
        raise FileNotFoundError("No cached soil-moisture data.")
    arrs, times, lon, lat = [], [], None, None
    for f in files:
        d = np.load(f); arrs.append(d[var]); times += [pd.Timestamp(m + "-01") for m in d["months"]]
        lon, lat = d["lon"][0, :], d["lat"][:, 0]
    da = xr.DataArray(np.concatenate(arrs), dims=("time", "y", "x"), coords=dict(time=times, y=lat, x=lon), name=var,
                      attrs=dict(units="m3/m3", source=f"ERA5-Land {config.SOIL_BANDS[var]}", resolution="~0.1 deg"))
    return da.sel(y=target.y, x=target.x, method="nearest").assign_coords(y=target.y, x=target.x)


def persistent_deficit(z: np.ndarray, thr=-1.0, min_run=3):
    """z: (T, N). Returns (longest run in months of z <= thr, % of valid months lying in runs >= min_run) per pixel."""
    T, N = z.shape
    below = np.where(np.isfinite(z), z <= thr, False)
    cur = np.zeros(N, dtype=int); longest = np.zeros(N, dtype=int); flag = np.zeros((T, N), dtype=bool)
    for t in range(T):
        cur = np.where(below[t], cur + 1, 0)
        longest = np.maximum(longest, cur)
        flag[t] = cur >= min_run
    for t in range(T - 2, -1, -1):                       # extend the flag back over the whole run
        flag[t] |= flag[t + 1] & below[t]
    valid = np.isfinite(z).sum(0)
    with np.errstate(all="ignore"):
        share = np.where(valid > 0, flag.sum(0) / valid * 100, np.nan)
    return longest.astype(float), share
