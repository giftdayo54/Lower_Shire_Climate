"""Rainfall aggregation, climatology, anomalies and seasonal/annual totals (CHIRPS monthly)."""
from __future__ import annotations
import numpy as np
import pandas as pd
import xarray as xr

import config
from utils.statistics import mann_kendall, sens_slope


def district_series(da: xr.DataArray, masks: dict) -> pd.DataFrame:
    """Spatial mean monthly rainfall (mm) per area over valid pixels. Columns = area names."""
    out = {}
    for name, m in masks.items():
        if name.startswith("__"):
            continue
        out[name] = np.nanmean(da.values[:, m], axis=1)
    return pd.DataFrame(out, index=pd.DatetimeIndex(da.time.values, name="date"))


def monthly_climatology(df: pd.DataFrame, baseline=config.BASELINE) -> pd.DataFrame:
    b = df[(df.index.year >= baseline[0]) & (df.index.year <= baseline[1])]
    return b.groupby(b.index.month).agg(["mean", "std"])


def monthly_anomalies(df: pd.DataFrame, baseline=config.BASELINE) -> dict[str, pd.DataFrame]:
    """Anomaly (mm), % deviation and standardised anomaly relative to the calendar-month baseline."""
    clim = monthly_climatology(df, baseline)
    out = {}
    for col in df.columns:
        mean = df.index.month.map(clim[(col, "mean")]).to_numpy()
        std = df.index.month.map(clim[(col, "std")]).to_numpy()
        x = df[col].to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            out[col] = pd.DataFrame(dict(rain_mm=x, normal_mm=mean, anomaly_mm=x - mean,
                                         pct_dev=np.where(mean > 0.5, (x - mean) / mean * 100, np.nan),
                                         z=(x - mean) / std), index=df.index)
    return out


def season_totals(df: pd.DataFrame, start_month: int, end_month: int) -> pd.DataFrame:
    """Seasonal totals. A season is labelled by the year in which it starts (Nov-Apr 2019 = Nov 2019-Apr 2020).
    Incomplete seasons (missing months) are dropped, never summed partially."""
    months = (list(range(start_month, end_month + 1)) if start_month <= end_month
              else list(range(start_month, 13)) + list(range(1, end_month + 1)))
    wraps = start_month > end_month
    season = df.index.year - ((df.index.month < start_month) & wraps).astype(int)
    sel = df[df.index.month.isin(months)].copy()
    sel["season"] = season[df.index.month.isin(months)]
    g = sel.groupby("season")
    totals, counts = g.sum(min_count=len(months)), g.size()
    totals = totals[counts == len(months)]
    totals.index.name = "season_start_year"
    return totals


def annual_totals(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(df.index.year)
    tot = g.sum(min_count=12)
    tot = tot[g.size() == 12]
    tot.index.name = "year"
    return tot


def raster_aggregate(da: xr.DataArray, start: str, end: str, how: str = "sum") -> xr.DataArray:
    sel = da.sel(time=slice(start, end))
    return sel.sum("time", skipna=False) if how == "sum" else sel.mean("time", skipna=True)


def raster_anomaly(da: xr.DataArray, start: str, end: str, baseline=config.BASELINE, pct: bool = False):
    """Accumulated rainfall over [start,end] minus the same calendar months' baseline mean accumulation."""
    period = da.sel(time=slice(start, end))
    months = pd.DatetimeIndex(period.time.values).month
    base = da.sel(time=slice(f"{baseline[0]}-01", f"{baseline[1]}-12"))
    clim = base.groupby("time.month").mean("time")
    normal = clim.sel(month=xr.DataArray(months, dims="time")).sum("time")
    obs = period.sum("time", skipna=False)
    return (obs - normal) / normal * 100 if pct else obs - normal


def pixel_trends(annual: xr.DataArray, alpha: float = 0.05) -> xr.Dataset:
    """Per-pixel Mann-Kendall + Sen's slope (mm/yr) on annual totals."""
    yrs = annual.year.values
    ny, nx = annual.shape[1:]
    slope, p = np.full((ny, nx), np.nan), np.full((ny, nx), np.nan)
    for i in range(ny):
        for j in range(nx):
            y = annual.values[:, i, j]
            if np.isnan(y).all():
                continue
            slope[i, j] = sens_slope(y, yrs)["slope"]
            p[i, j] = mann_kendall(y, alpha)["p"]
    from utils.statistics import benjamini_hochberg
    return xr.Dataset(dict(sen_slope_mm_per_yr=(("y", "x"), slope), mk_p=(("y", "x"), p),
                           significant=(("y", "x"), p < alpha),
                           significant_fdr=(("y", "x"), benjamini_hochberg(p, alpha))),
                      coords=dict(y=annual.y, x=annual.x))


def annual_raster(da: xr.DataArray) -> xr.DataArray:
    """Annual totals (mm/yr) for complete calendar years only (12 monthly steps, no missing pixels' months dropped)."""
    yr = da.groupby("time.year")
    tot = yr.sum("time", skipna=False)
    steps = da.time.groupby("time.year").count()
    return tot.sel(year=steps.year[(steps == 12).values])
