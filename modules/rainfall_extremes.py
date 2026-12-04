"""Daily CHIRPS (via Earth Engine) and ETCCDI-style rainfall extreme indices.

Definitions (wet day = >= 1 mm):
  RX1day  max 1-day precipitation          RX5day  max 5-day precipitation sum
  CDD     longest run of dry days (<1 mm)  CWD     longest run of wet days
  R95p    total precipitation on days above the 95th percentile of baseline WET-day precipitation (per pixel)
  SDII    mean precipitation on wet days   PRCPTOT total precipitation
Groups are calendar years or seasons (labelled by start year). Groups with any missing day are NaN, never partial."""
from __future__ import annotations
import re
import numpy as np
import pandas as pd
import xarray as xr

import config


# --------------------------------------------------------------- retrieval
def _file(y):
    config.DAILY_CACHE.mkdir(parents=True, exist_ok=True)
    return config.DAILY_CACHE / f"{y}.npz"


def fetch_daily(target: xr.DataArray, start_year=config.CHIRPS_START_YEAR, progress=None) -> dict:
    from modules.gee_connection import init_ee, sample_rectangle
    from modules.vegetation_analysis import _grid
    ok, msg = init_ee()
    if not ok:
        raise RuntimeError(msg)
    import ee
    tr, bounds, (h, w) = _grid(target)
    ct = [tr.a, 0, tr.c, 0, tr.e, tr.f]
    col = ee.ImageCollection(config.CHIRPS_DAILY_EE).select("precipitation")
    last = pd.Timestamp(col.aggregate_max("system:time_start").getInfo(), unit="ms")
    ok_y, failed = [], []
    years = list(range(start_year, last.year + 1))
    for i, y in enumerate(years):
        try:
            f = _file(y)
            expected = (min(pd.Timestamp(y, 12, 31), last) - pd.Timestamp(y, 1, 1)).days + 1
            have = len(np.load(f)["days"]) if f.exists() else 0
            if have < expected:
                days, vals = [], []
                for q0 in (1, 4, 7, 10):                                  # quarterly chunks keep responses small
                    a = ee.Date.fromYMD(y, q0, 1); b = a.advance(3, "month")
                    if pd.Timestamp(y, q0, 1) > last:
                        break
                    img = col.filterDate(a, b).toBands().reproject("EPSG:4326", ct)
                    props = sample_rectangle(img, bounds)
                    for k, v in props.items():
                        m = re.match(r"^(\d{8})_", k)
                        if not m:
                            continue
                        arr = np.array(v, dtype="float32")
                        if arr.shape != (h, w):
                            raise RuntimeError(f"grid mismatch {arr.shape} vs {(h, w)}; clear chirps_daily_ee and retry")
                        arr[arr == -9999] = np.nan
                        days.append(m.group(1)); vals.append(arr)
                if not days:
                    raise RuntimeError("no daily bands parsed (unexpected band names)")
                order = np.argsort(days)
                np.savez_compressed(f, days=np.array(days)[order], precip=np.stack(vals)[order])
            if f.exists():
                ok_y.append(y)
        except Exception as e:
            failed.append((y, f"{type(e).__name__}: {e}"))
        if progress:
            progress((i + 1) / len(years), str(y))
    return dict(ok=ok_y, failed=failed)


def load_daily(target: xr.DataArray) -> xr.DataArray:
    files = sorted(config.DAILY_CACHE.glob("*.npz"))
    if not files:
        raise FileNotFoundError("No cached daily CHIRPS.")
    arrs, days = [], []
    for f in files:
        d = np.load(f); arrs.append(d["precip"]); days += list(pd.to_datetime(d["days"], format="%Y%m%d"))
    return xr.DataArray(np.concatenate(arrs), dims=("time", "y", "x"), coords=dict(time=days, y=target.y, x=target.x),
                        name="precip", attrs=dict(units="mm/day", source="CHIRPS v2.0 daily (via Earth Engine)", resolution="0.05 deg"))


# --------------------------------------------------------------- indices
def _longest_run(flag: np.ndarray) -> np.ndarray:
    cur = np.zeros(flag.shape[1], dtype=int); best = cur.copy()
    for t in range(flag.shape[0]):
        cur = np.where(flag[t], cur + 1, 0)
        best = np.maximum(best, cur)
    return best.astype(float)


def r95_threshold(values: np.ndarray, dates: pd.DatetimeIndex, baseline=config.BASELINE, wet=config.WET_DAY_MM):
    """Per-pixel 95th percentile of wet-day precipitation over the baseline years (ETCCDI definition)."""
    inb = (dates.year >= baseline[0]) & (dates.year <= baseline[1])
    b = values[inb]
    thr = np.full(values.shape[1], np.nan)
    for j in range(values.shape[1]):
        v = b[:, j]; v = v[np.isfinite(v) & (v >= wet)]
        if len(v) >= 100:
            thr[j] = np.percentile(v, 95)
    return thr


def group_indices(d: np.ndarray, thr95: np.ndarray, wet=config.WET_DAY_MM) -> dict[str, np.ndarray]:
    """d: (days, N) for one year/season. Returns each index as (N,). Any missing day -> NaN."""
    bad = np.isnan(d).any(axis=0)
    dd = np.nan_to_num(d, nan=0.0)
    iswet = dd >= wet
    nw = iswet.sum(0)
    with np.errstate(all="ignore"):
        sdii = np.where(nw > 0, np.where(iswet, dd, 0).sum(0) / nw, np.nan)
        win = np.lib.stride_tricks.sliding_window_view(dd, 5, axis=0).sum(-1)
        r95 = np.where(dd > thr95[None, :], dd, 0).sum(0)
    out = dict(RX1day=dd.max(0), RX5day=win.max(0), CDD=_longest_run(~iswet), CWD=_longest_run(iswet),
               R95p=r95, SDII=sdii, PRCPTOT=dd.sum(0))
    for k in out:
        out[k] = np.where(bad, np.nan, out[k])
    out["R95p"] = np.where(np.isfinite(thr95), out["R95p"], np.nan)
    return out


def extreme_indices(da: xr.DataArray, season: tuple[int, int] | None = None, baseline=config.BASELINE) -> xr.Dataset:
    """season=None -> calendar years; season=(11, 4) -> Nov-Apr labelled by start year."""
    T, ny, nx = da.shape
    vals = da.values.reshape(T, -1).astype(float)
    dates = pd.DatetimeIndex(da.time.values)
    thr = r95_threshold(vals, dates, baseline)
    names = ["RX1day", "RX5day", "CDD", "CWD", "R95p", "SDII", "PRCPTOT"]
    groups = sorted(set(dates.year))
    rows = {k: [] for k in names}; labels = []
    for g in groups:
        if season is None:
            lo, hi = pd.Timestamp(g, 1, 1), pd.Timestamp(g, 12, 31)
        else:
            sm, em = season
            lo = pd.Timestamp(g, sm, 1)
            hi = (pd.Timestamp(g + 1, em, 1) if sm > em else pd.Timestamp(g, em, 1)) + pd.offsets.MonthEnd(0)
        sel = (dates >= lo) & (dates <= hi)
        n_expected = (hi - lo).days + 1
        if sel.sum() != n_expected:
            continue                                              # incomplete group: excluded, never partial
        res = group_indices(vals[sel], thr)
        for k in names:
            rows[k].append(res[k].reshape(ny, nx))
        labels.append(g)
    if not labels:
        raise ValueError("No complete years/seasons in the cached daily record.")
    ds = xr.Dataset({k: (("year", "y", "x"), np.stack(v)) for k, v in rows.items()},
                    coords=dict(year=labels, y=da.y, x=da.x))
    ds.attrs.update(season=str(season), wet_day_mm=config.WET_DAY_MM, baseline=f"{baseline[0]}-{baseline[1]}")
    return ds
