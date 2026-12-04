"""MODIS NDVI/EVI (MOD13Q1) and LST (MOD11A2) monthly composites on the CHIRPS grid, plus VCI/TCI/VHI.

Composites are built in Earth Engine: quality-masked, averaged per month, then area-averaged
(reduceResolution mean) onto the exact CHIRPS 0.05 deg grid so every layer aligns pixel-for-pixel."""
from __future__ import annotations
import numpy as np
import pandas as pd
import xarray as xr
from affine import Affine

import config


def _grid(target: xr.DataArray):
    tr = Affine(*target.attrs["transform"]); h, w = target.sizes["y"], target.sizes["x"]
    west, north = tr.c, tr.f
    return tr, (west, north + h * tr.e, west + w * tr.a, north), (h, w)


def _veg_month(ee, y, m, tr):
    start = ee.Date.fromYMD(y, m, 1); end = start.advance(1, "month")
    ct = [tr.a, 0, tr.c, 0, tr.e, tr.f]
    tag = f"m{m:02d}"

    v = ee.ImageCollection(config.MODIS_NDVI)
    vp = v.first().projection()
    vc = v.filterDate(start, end).map(lambda i: i.select(["NDVI", "EVI"]).multiply(0.0001)
                                      .updateMask(i.select("SummaryQA").lte(1)))
    veg = ee.Image.cat([vc.mean(), vc.select("NDVI").count().rename("n")]).rename(
        [f"{tag}_ndvi", f"{tag}_evi", f"{tag}_ndvi_n"]).setDefaultProjection(vp)

    t = ee.ImageCollection(config.MODIS_LST)
    tp = t.first().projection()
    tc = t.filterDate(start, end).map(lambda i: i.select("LST_Day_1km").multiply(0.02).subtract(273.15)
                                      .updateMask(i.select("QC_Day").bitwiseAnd(3).lte(1)))
    lst = ee.Image.cat([tc.mean(), tc.count().rename("n")]).rename(
        [f"{tag}_lst", f"{tag}_lst_n"]).setDefaultProjection(tp)

    red = lambda im: im.reduceResolution(ee.Reducer.mean(), maxPixels=4096).reproject("EPSG:4326", ct)
    return ee.Image.cat([red(veg), red(lst)])


def _last_obs(ee):
    out = []
    for c in (config.MODIS_NDVI, config.MODIS_LST):
        out.append(pd.Timestamp(ee.ImageCollection(c).aggregate_max("system:time_start").getInfo(), unit="ms"))
    return min(out)


def _year_file(y):
    config.VEG_CACHE.mkdir(parents=True, exist_ok=True)
    return config.VEG_CACHE / f"{y}.npz"


def fetch_modis(target: xr.DataArray, start_year=config.MODIS_START_YEAR, progress=None) -> dict:
    from modules.gee_connection import init_ee, sample_rectangle
    ok, msg = init_ee()
    if not ok:
        raise RuntimeError(msg)
    import ee
    tr, bounds, (h, w) = _grid(target)
    last = _last_obs(ee)
    ok_y, failed = [], []
    years = list(range(start_year, last.year + 1))
    for i, y in enumerate(years):
        try:
            f = _year_file(y)
            months = [m for m in range(1, 13)
                      if not (y == 2000 and m < 3) and pd.Timestamp(y, m, 1) + pd.offsets.MonthEnd(0) <= last]
            have = len(np.load(f)["months"]) if f.exists() else 0
            if months and have < len(months):
                img = ee.Image.cat([_veg_month(ee, y, m, tr) for m in months])
                props = sample_rectangle(img, bounds)
                out = {k: [] for k in ("ndvi", "evi", "ndvi_n", "lst", "lst_n")}
                for m in months:
                    for k in out:
                        a = np.array(props[f"m{m:02d}_{k}"], dtype="float64")
                        if a.shape != (h, w):
                            raise RuntimeError(f"grid mismatch {a.shape} vs {(h, w)}; clear modis cache and retry")
                        a[a == -9999] = np.nan
                        out[k].append(a)
                np.savez_compressed(f, months=np.array([f"{y}-{m:02d}" for m in months]),
                                    **{k: np.stack(v) for k, v in out.items()})
            if f.exists():
                ok_y.append(y)
        except Exception as e:
            failed.append((y, f"{type(e).__name__}: {e}"))
        if progress:
            progress((i + 1) / len(years), str(y))
    return dict(ok=ok_y, failed=failed)


def load_modis(var: str, target: xr.DataArray) -> xr.DataArray:
    files = sorted(config.VEG_CACHE.glob("*.npz"))
    if not files:
        raise FileNotFoundError("No cached MODIS data.")
    arrs, times = [], []
    for f in files:
        d = np.load(f); arrs.append(d[var]); times += [pd.Timestamp(m + "-01") for m in d["months"]]
    units = {"ndvi": "index", "evi": "index", "lst": "degC", "ndvi_n": "composites/month", "lst_n": "composites/month"}[var]
    return xr.DataArray(np.concatenate(arrs), dims=("time", "y", "x"), coords=dict(time=times, y=target.y, x=target.x),
                        name=var, attrs=dict(units=units, source="MODIS Terra MOD13Q1/MOD11A2 v061 (via Earth Engine)"))


# ------------------------------------------------------------------ indices (numpy, (T, N))
def _month_stat(values, dates, baseline, fn, min_n):
    months, years = dates.month.values, dates.year.values
    inb = (years >= baseline[0]) & (years <= baseline[1])
    out = {}
    for m in range(1, 13):
        b = values[(months == m) & inb]
        n = np.isfinite(b).sum(0)
        with np.errstate(all="ignore"):
            r = fn(b)
        out[m] = tuple(np.where(n >= min_n, x, np.nan) for x in r)
    return out


def monthly_zscore(values, dates, baseline, min_n=15):
    """Standardised anomaly vs calendar-month baseline mean/SD (ddof=1)."""
    st = _month_stat(values, dates, baseline, lambda b: (np.nanmean(b, 0), np.nanstd(b, 0, ddof=1)), min_n)
    z = np.full_like(values, np.nan, dtype=float)
    for m in range(1, 13):
        sel = dates.month.values == m
        mu, sd = st[m]
        with np.errstate(all="ignore"):
            z[sel] = np.where(sd > 0, (values[sel] - mu) / sd, np.nan)
    return z


def minmax_index(values, dates, baseline, invert=False, min_n=15):
    """VCI (invert=False): 100*(x-min)/(max-min). TCI (invert=True): 100*(max-x)/(max-min). Per calendar month."""
    st = _month_stat(values, dates, baseline, lambda b: (np.nanmin(b, 0), np.nanmax(b, 0)), min_n)
    out = np.full_like(values, np.nan, dtype=float)
    for m in range(1, 13):
        sel = dates.month.values == m
        lo, hi = st[m]
        with np.errstate(all="ignore"):
            r = (hi - values[sel]) / (hi - lo) if invert else (values[sel] - lo) / (hi - lo)
            out[sel] = np.where(hi > lo, 100 * r, np.nan)
    return out


def vhi(vci, tci, a=0.5):
    """Kogan VHI = a*VCI + (1-a)*TCI; a is configurable (0.5 default)."""
    return a * vci + (1 - a) * tci


VHI_CLASSES = [(10, "Extreme drought"), (20, "Severe drought"), (30, "Moderate drought"), (40, "Mild drought")]


def classify_vhi(v):
    if v is None or np.isnan(v):
        return "No data"
    for lim, name in VHI_CLASSES:
        if v < lim:
            return name
    return "No drought"


def stack_index(da: xr.DataArray, fn, name, **attrs) -> xr.DataArray:
    T, ny, nx = da.shape
    out = fn(da.values.reshape(T, -1), pd.DatetimeIndex(da.time.values)).reshape(T, ny, nx)
    r = xr.DataArray(out, dims=da.dims, coords=da.coords, name=name); r.attrs.update(attrs)
    return r
