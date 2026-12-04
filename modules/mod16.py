"""MODIS MOD16A2GF monthly ET and PET on the CHIRPS grid (Earth Engine), cached per year.

8-day composites do not align with months, and the last composite of each year is 5-6 days. Each composite contributes
value x (days overlapping the month / days in the composite), and a cell-month is kept only if every day of the month is covered by valid composites."""
from __future__ import annotations
from datetime import date, datetime, timedelta, timezone
import numpy as np
import pandas as pd
import xarray as xr

import config


# ---------------------------------------------------------------- reference arithmetic (mirrors the Earth Engine expressions)
def composite_length(start: date) -> int:
    """Days in the 8-day composite beginning at `start` (shortened at year end)."""
    return min(8, (date(start.year + 1, 1, 1) - start).days)


def overlap_days(start: date, month_start: date, month_end_excl: date) -> float:
    e = start + timedelta(days=composite_length(start))
    lo, hi = max(start, month_start), min(e, month_end_excl)
    return float(max((hi - lo).days, 0))


def monthly_total(values: dict[date, float], month_start: date, month_end_excl: date) -> float:
    """Sum over composites (start date -> mm per composite) of value x overlap / length. Used to test the temporal weighting."""
    return sum(v * overlap_days(s, month_start, month_end_excl) / composite_length(s) for s, v in values.items())


def last_covered_end(last_start_ms: int) -> date:
    """Exclusive end date of the last available composite."""
    s = datetime.fromtimestamp(last_start_ms / 1000, timezone.utc).date()
    return s + timedelta(days=composite_length(s))


# ---------------------------------------------------------------- retrieval
def _month_image(ee, y, m, tr):
    start = ee.Date.fromYMD(y, m, 1); end = start.advance(1, "month")
    ndays = end.difference(start, "day")
    coll = ee.ImageCollection(config.MOD16_COLLECTION)
    proj = coll.first().projection()

    def comp(img):
        s = ee.Date(img.get("system:time_start"))
        length = ee.Date.fromYMD(s.get("year").add(1), 1, 1).difference(s, "day").min(8)
        e = s.advance(length, "day")
        lo = ee.Number(s.millis()).max(start.millis()); hi = ee.Number(e.millis()).min(end.millis())
        days = hi.subtract(lo).max(0).divide(86400000)
        out = []
        for band in ("ET", "PET"):
            raw = img.select(band)
            ok = raw.lte(config.MOD16_FILL).unmask(0)
            out += [raw.updateMask(ok).multiply(0.1).multiply(days.divide(length)).rename(band.lower()), ok.multiply(days).rename(band.lower() + "_days")]
        return ee.Image.cat(out)

    tot = coll.filterDate(start.advance(-8, "day"), end).map(comp).sum()
    full = lambda band: tot.select(band + "_days").gte(ndays.subtract(0.01))
    tag = f"m{m:02d}"
    img = ee.Image.cat([tot.select("et").updateMask(full("et")).rename(f"{tag}_et"), tot.select("pet").updateMask(full("pet")).rename(f"{tag}_pet"),
                        full("et").rename(f"{tag}_etv"), full("pet").rename(f"{tag}_petv")]).setDefaultProjection(proj)
    return img.reduceResolution(ee.Reducer.mean(), maxPixels=1024).reproject("EPSG:4326", [tr.a, 0, tr.c, 0, tr.e, tr.f])


def _file(y):
    config.MOD16_CACHE.mkdir(parents=True, exist_ok=True)
    return config.MOD16_CACHE / f"{y}.npz"


def fetch_mod16(target: xr.DataArray, start_year=config.MOD16_START_YEAR, progress=None) -> dict:
    from modules.gee_connection import init_ee, sample_rectangle
    from modules.vegetation_analysis import _grid
    ok, msg = init_ee()
    if not ok:
        raise RuntimeError(msg)
    import ee
    tr, bounds, (h, w) = _grid(target)
    last_end = last_covered_end(int(ee.ImageCollection(config.MOD16_COLLECTION).aggregate_max("system:time_start").getInfo()))
    ok_y, failed = [], []
    years = list(range(start_year, last_end.year + 1))
    for i, y in enumerate(years):
        try:
            f = _file(y)
            months = [m for m in range(1, 13) if (pd.Timestamp(y, m, 1) + pd.offsets.MonthBegin(1)).date() <= last_end]
            have = len(np.load(f)["months"]) if f.exists() else 0
            if months and have < len(months):
                props = sample_rectangle(ee.Image.cat([_month_image(ee, y, m, tr) for m in months]), bounds)
                out = {k: [] for k in ("et", "pet", "etv", "petv")}
                for m in months:
                    for k in out:
                        a = np.array(props[f"m{m:02d}_{k}"], dtype="float64")
                        if a.shape != (h, w):
                            raise RuntimeError(f"grid mismatch {a.shape} vs {(h, w)}; clear mod16_monthly and retry")
                        a[a == -9999] = np.nan
                        out[k].append(a)
                np.savez_compressed(f, months=np.array([f"{y}-{m:02d}" for m in months]), **{k: np.stack(v) for k, v in out.items()})
            if f.exists():
                ok_y.append(y)
        except Exception as e:
            failed.append((y, f"{type(e).__name__}: {e}"))
        if progress:
            progress((i + 1) / len(years), str(y))
    return dict(ok=ok_y, failed=failed)


def load_mod16(var: str, target: xr.DataArray, min_valid: float = config.MOD16_MIN_VALID_FRACTION) -> xr.DataArray:
    """var in {'et','pet'}: (time, y, x) mm/month; cells with less than min_valid valid 500 m pixels are NaN."""
    files = sorted(config.MOD16_CACHE.glob("*.npz"))
    if not files:
        raise FileNotFoundError("No cached MOD16 data.")
    arrs, vf, times = [], [], []
    for f in files:
        d = np.load(f); arrs.append(d[var]); vf.append(d[var + "v"]); times += [pd.Timestamp(m + "-01") for m in d["months"]]
    a, v = np.concatenate(arrs), np.concatenate(vf)
    a = np.where(v >= min_valid, a, np.nan)
    return xr.DataArray(a, dims=("time", "y", "x"), coords=dict(time=times, y=target.y, x=target.x), name=f"mod16_{var}",
                        attrs=dict(units="mm/month", source=f"MOD16A2GF {var.upper()} (via Earth Engine)", resolution="500 m -> 0.05 deg"))
