"""GPM IMERG V07 monthly and daily rainfall via Earth Engine, cached per year at the native 0.1 deg grid.

Monthly: the Earth Engine monthly collection holds a mean RATE (mm/hr); the cache stores the rate and conversion to mm/month (rate x 24 x days in month) happens on load.
Daily: sum of half-hourly rates x 0.5 h; a day is kept only if all 48 half-hours are present."""
from __future__ import annotations
import calendar
import numpy as np
import pandas as pd
import xarray as xr

import config


def rate_to_month_mm(rate_mm_hr: np.ndarray, months: list[str]) -> np.ndarray:
    """mm/hr mean rate -> mm/month using the true month length (leap years included)."""
    hours = np.array([24 * calendar.monthrange(int(m[:4]), int(m[5:7]))[1] for m in months], dtype=float)
    return rate_mm_hr * hours[:, None, None]


def _mfile(y):
    config.IMERG_MONTHLY_CACHE.mkdir(parents=True, exist_ok=True)
    return config.IMERG_MONTHLY_CACHE / f"{y}.npz"


def _dfile(y):
    config.IMERG_DAILY_CACHE.mkdir(parents=True, exist_ok=True)
    return config.IMERG_DAILY_CACHE / f"{y}.npz"


def fetch_monthly(bounds, start_year=config.IMERG_START_YEAR, progress=None) -> dict:
    from modules.gee_connection import init_ee, sample_rectangle
    ok, msg = init_ee()
    if not ok:
        raise RuntimeError(msg)
    import ee
    col = ee.ImageCollection(config.IMERG_MONTHLY).select("precipitation")
    ok_y, failed = [], []
    years = list(range(start_year, pd.Timestamp.today().year + 1))
    for i, y in enumerate(years):
        try:
            f = _mfile(y)
            ys = col.filterDate(f"{y}-01-01", f"{y + 1}-01-01")
            times = ys.sort("system:time_start").aggregate_array("system:time_start").getInfo()
            months = [pd.Timestamp(t, unit="ms").month for t in times]
            have = len(np.load(f)["months"]) if f.exists() else 0
            if months and have < len(months):
                parts = [ys.filter(ee.Filter.calendarRange(m, m, "month")).first().rename(f"m{m:02d}_rate") for m in months]
                props = sample_rectangle(ee.Image.cat(parts + [ee.Image.pixelLonLat()]), bounds)
                rate = np.stack([np.array(props[f"m{m:02d}_rate"], dtype="float64") for m in months]); rate[rate == -9999] = np.nan
                np.savez_compressed(f, months=np.array([f"{y}-{m:02d}" for m in months]), lon=np.array(props["longitude"]), lat=np.array(props["latitude"]), rate=rate)
            if f.exists():
                ok_y.append(y)
        except Exception as e:
            failed.append((y, f"{type(e).__name__}: {e}"))
        if progress:
            progress((i + 1) / len(years), str(y))
    return dict(ok=ok_y, failed=failed)


def fetch_daily(bounds, years: list[int], progress=None) -> dict:
    """Daily totals for the requested years (slow: 48 half-hourly images per day are summed in Earth Engine)."""
    from modules.gee_connection import init_ee, sample_rectangle
    ok, msg = init_ee()
    if not ok:
        raise RuntimeError(msg)
    import ee
    col = ee.ImageCollection(config.IMERG_HALFHOURLY).select("precipitation")
    last = pd.Timestamp(col.aggregate_max("system:time_start").getInfo(), unit="ms").normalize() - pd.Timedelta(days=1)
    ok_y, failed = [], []
    for i, y in enumerate(years):
        try:
            f = _dfile(y)
            need = pd.date_range(f"{y}-01-01", min(pd.Timestamp(y, 12, 31), last))
            have = len(np.load(f)["days"]) if f.exists() else 0
            if len(need) and have < len(need):
                days, vals, lon, lat = [], [], None, None
                for m in range(1, 13):
                    dd = [d for d in need if d.month == m]
                    if not dd:
                        continue
                    imgs = []
                    for d in dd:
                        a = ee.Date(d.strftime("%Y-%m-%d")); c = col.filterDate(a, a.advance(1, "day"))
                        imgs.append(c.sum().multiply(0.5).updateMask(c.count().gte(48)).rename(f"d{d.day:02d}"))
                    props = sample_rectangle(ee.Image.cat(imgs + [ee.Image.pixelLonLat()]), bounds)
                    lon, lat = np.array(props["longitude"]), np.array(props["latitude"])
                    for d in dd:
                        v = np.array(props[f"d{d.day:02d}"], dtype="float64"); v[v == -9999] = np.nan
                        days.append(d.strftime("%Y%m%d")); vals.append(v)
                np.savez_compressed(f, days=np.array(days), precip=np.stack(vals), lon=lon, lat=lat)
            if f.exists():
                ok_y.append(y)
        except Exception as e:
            failed.append((y, f"{type(e).__name__}: {e}"))
        if progress:
            progress((i + 1) / len(years), str(y))
    return dict(ok=ok_y, failed=failed)


def _regrid(da: xr.DataArray, target: xr.DataArray) -> xr.DataArray:
    return da.sel(y=target.y, x=target.x, method="nearest").assign_coords(y=target.y, x=target.x)


def load_monthly(target: xr.DataArray) -> xr.DataArray:
    files = sorted(config.IMERG_MONTHLY_CACHE.glob("*.npz"))
    if not files:
        raise FileNotFoundError("No cached IMERG monthly data.")
    arrs, months, lon, lat = [], [], None, None
    for f in files:
        d = np.load(f); arrs.append(d["rate"]); months += list(d["months"]); lon, lat = d["lon"][0, :], d["lat"][:, 0]
    mm = rate_to_month_mm(np.concatenate(arrs), months)
    da = xr.DataArray(mm, dims=("time", "y", "x"), coords=dict(time=[pd.Timestamp(m + "-01") for m in months], y=lat, x=lon), name="imerg",
                      attrs=dict(units="mm/month", source="GPM IMERG V07 (via Earth Engine)", resolution="0.1 deg -> 0.05 deg (nearest)"))
    return _regrid(da, target)


def load_daily(target: xr.DataArray) -> xr.DataArray:
    files = sorted(config.IMERG_DAILY_CACHE.glob("*.npz"))
    if not files:
        raise FileNotFoundError("No cached IMERG daily data.")
    arrs, days, lon, lat = [], [], None, None
    for f in files:
        d = np.load(f); arrs.append(d["precip"]); days += list(pd.to_datetime(d["days"], format="%Y%m%d")); lon, lat = d["lon"][0, :], d["lat"][:, 0]
    da = xr.DataArray(np.concatenate(arrs), dims=("time", "y", "x"), coords=dict(time=days, y=lat, x=lon), name="imerg_daily",
                      attrs=dict(units="mm/day", source="GPM IMERG V07 half-hourly summed (via Earth Engine)", resolution="0.1 deg -> 0.05 deg (nearest)"))
    return _regrid(da, target)
