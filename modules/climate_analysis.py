"""Variability and change: trend tables, period comparison, drought frequency by period, rolling variability."""
from __future__ import annotations
import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

import config
from utils.statistics import trend_summary
from modules import drought_indices as di


def annual_from_monthly(s: pd.Series, how="sum", min_months=12) -> pd.Series:
    """Complete calendar years only."""
    g = s.groupby(s.index.year)
    out = (g.sum(min_count=min_months) if how == "sum" else g.mean())
    cnt = g.count()
    out = out[cnt >= min_months]
    out.index.name = "year"
    return out


def trend_table(series: dict[str, pd.Series], y0: int, y1: int, alpha=0.05) -> pd.DataFrame:
    rows = {}
    for name, s in series.items():
        s = s.dropna(); s = s[(s.index >= y0) & (s.index <= y1)]
        r = trend_summary(s.values, s.index.values.astype(float), alpha)
        r["first_year"], r["last_year"] = (int(s.index.min()), int(s.index.max())) if len(s) else (None, None)
        rows[name] = r
    return pd.DataFrame(rows).T


def period_table(s: pd.Series, periods=config.CHANGE_PERIODS) -> pd.DataFrame:
    """Mean/SD per period, change vs the previous period and Mann-Whitney U p-value (needs >=5 values in each)."""
    rows, prev = [], None
    for a, b in periods:
        v = s[(s.index >= a) & (s.index <= b)].dropna()
        row = dict(period=f"{a}–{b}", n=len(v), mean=v.mean() if len(v) else np.nan, sd=v.std(ddof=1) if len(v) > 1 else np.nan)
        if prev is not None and len(v) and len(prev):
            row["change_vs_prev"] = row["mean"] - prev.mean()
            row["pct_change"] = row["change_vs_prev"] / prev.mean() * 100 if prev.mean() else np.nan
            row["mannwhitney_p"] = float(stats.mannwhitneyu(v, prev, alternative="two-sided").pvalue) if len(v) >= 5 and len(prev) >= 5 else np.nan
        rows.append(row); prev = v if len(v) else prev
    return pd.DataFrame(rows).set_index("period")


def drought_frequency_by_period(z: pd.Series, periods=config.CHANGE_PERIODS, thr=-1.0) -> pd.DataFrame:
    rows = []
    for a, b in periods:
        v = z[(z.index.year >= a) & (z.index.year <= b)]
        ev = di.drought_events(v, thr)
        valid = v.dropna()
        rows.append(dict(period=f"{a}–{b}", months=len(valid),
                         pct_months_in_drought=float((valid <= thr).mean() * 100) if len(valid) else np.nan,
                         events=len(ev), mean_severity=float(ev.severity.mean()) if len(ev) else np.nan,
                         mean_duration_months=float(ev.duration_months.mean()) if len(ev) else np.nan))
    return pd.DataFrame(rows).set_index("period")


def rolling_variability(s: pd.Series, window=10) -> pd.DataFrame:
    r = s.rolling(window, min_periods=window)
    return pd.DataFrame({"rolling_mean": r.mean(), "rolling_sd": r.std(ddof=1), "rolling_cv_pct": r.std(ddof=1) / r.mean() * 100})


def period_difference_map(annual: xr.DataArray, p1: tuple[int, int], p2: tuple[int, int], pct=False) -> xr.DataArray:
    """mean(p2) - mean(p1) of an (year, y, x) array (or % of p1)."""
    a = annual.sel(year=slice(*p1)).mean("year"); b = annual.sel(year=slice(*p2)).mean("year")
    return (b - a) / a * 100 if pct else b - a


def area_year_series(ds_var: xr.DataArray, mask: np.ndarray) -> pd.Series:
    return pd.Series(np.nanmean(ds_var.values[:, mask], axis=1), index=ds_var.year.values, name=ds_var.name)


# ------------------------------------------------------------------ spatial (pixel-level) trends
def season_raster(da: xr.DataArray, start_m: int, end_m: int, how: str = "sum") -> xr.DataArray:
    """(year, y, x) seasonal totals/means from a monthly stack. Seasons wrap year-end (Nov-Apr is labelled by its start year);
    a season with any missing month is NaN/excluded, never partially summed."""
    months = list(range(start_m, end_m + 1)) if start_m <= end_m else list(range(start_m, 13)) + list(range(1, end_m + 1))
    wraps = start_m > end_m
    t = pd.DatetimeIndex(da.time.values)
    sub = da.isel(time=np.isin(t.month, months))
    ts = pd.DatetimeIndex(sub.time.values)
    label = ts.year - ((ts.month < start_m) & wraps).astype(int)
    sub = sub.assign_coords(season=("time", label))
    g = sub.groupby("season")
    red = g.sum("time", skipna=False) if how == "sum" else g.mean("time", skipna=False)
    cnt = xr.DataArray(np.ones(sub.sizes["time"]), dims="time", coords=dict(season=("time", label))).groupby("season").sum()
    keep = cnt.season[(cnt == len(months)).values]
    return red.sel(season=keep).rename(season="year")


def drought_frequency_raster(index_maps: xr.DataArray, thr: float = -1.0, min_valid_months: int = 10) -> xr.DataArray:
    """(year, y, x) percentage of months per calendar year with the index at or below thr (years with < min_valid_months valid months are NaN)."""
    v = index_maps.values
    flag = xr.DataArray(np.where(np.isfinite(v), (v <= thr).astype(float), np.nan), dims=index_maps.dims, coords=index_maps.coords)
    g = flag.groupby("time.year")
    fr = g.mean("time", skipna=True) * 100
    n = flag.notnull().groupby("time.year").sum("time")
    return fr.where(n >= min_valid_months)


def trend_maps(stack: xr.DataArray, y0: int, y1: int, alpha: float = 0.05) -> xr.Dataset:
    """Per-pixel Sen slope / Mann-Kendall on a (year, y, x) stack over [y0, y1], with FDR control and % change per decade."""
    from modules import rainfall_analysis as ra
    s = stack.sel(year=slice(y0, y1))
    if s.sizes["year"] < 8:
        raise ValueError(f"Only {s.sizes['year']} complete years in {y0}-{y1}; trend tests need at least 8.")
    tr = ra.pixel_trends(s, alpha)
    mean = s.mean("year", skipna=True)
    with np.errstate(all="ignore"):
        pct = xr.where(np.abs(mean) > 1e-9, tr["sen_slope_mm_per_yr"] * 10 / mean * 100, np.nan)
    tr = tr.rename(sen_slope_mm_per_yr="slope")
    tr["mean"], tr["pct_per_decade"], tr["n_years"] = mean, pct, s.notnull().sum("year")
    return tr
