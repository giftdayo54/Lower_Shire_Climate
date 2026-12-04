"""Multi-indicator agricultural drought assessment.

Indicators are kept separate: each has its own rule and is shown on its own. The combined view only COUNTS how many
independent indicators are in drought at a pixel/month; it never averages them into one number, because they measure
different processes (rain deficit, evaporative demand, vegetation response, root-zone moisture, evaporation)."""
from __future__ import annotations
import numpy as np
import pandas as pd
import xarray as xr

RULES = {
    "SPI-3": ("SPI ≤ -1", lambda x: x <= -1.0),
    "SPEI-3": ("SPEI ≤ -1", lambda x: x <= -1.0),
    "NDVI z": ("NDVI standardised anomaly ≤ -1", lambda x: x <= -1.0),
    "VHI": ("VHI < 30 (moderate or worse, Kogan)", lambda x: x < 30.0),
    "Soil moisture z": ("Soil-moisture standardised anomaly ≤ -1", lambda x: x <= -1.0),
    "AET z": ("AET standardised anomaly ≤ -1", lambda x: x <= -1.0),
    "SMAP root-zone z": ("SMAP root-zone anomaly ≤ -1 (short 2016–2023 baseline)", lambda x: x <= -1.0),
}


def common_times(indicators: dict[str, xr.DataArray]) -> pd.DatetimeIndex:
    idx = None
    for da in indicators.values():
        t = pd.DatetimeIndex(da.time.values)
        idx = t if idx is None else idx.intersection(t)
    return idx


def drought_flags(indicators: dict[str, xr.DataArray], times) -> dict[str, np.ndarray]:
    """name -> float array (T, y, x): 1 drought, 0 not, NaN no data."""
    out = {}
    for k, da in indicators.items():
        v = da.sel(time=times).values
        out[k] = np.where(np.isfinite(v), RULES[k][1](v).astype(float), np.nan)
    return out


def combined_count(flags: dict[str, np.ndarray]):
    """(# indicators in drought, # indicators with data) per (T, y, x). Count only; never a blended score."""
    stack = np.stack(list(flags.values()))
    return np.nansum(stack, axis=0), np.isfinite(stack).sum(axis=0)


def pct_area(flag: np.ndarray, mask: np.ndarray) -> np.ndarray:
    v = flag[:, mask]
    n = np.isfinite(v).sum(1)
    with np.errstate(all="ignore"):
        return np.where(n > 0, np.nansum(v, axis=1) / n * 100, np.nan)


def lagged_correlation(x: pd.Series, y: pd.Series, max_lag=4) -> pd.DataFrame:
    """Pearson r between x(t) and y(t+lag): does y (e.g. NDVI anomaly) respond to x (e.g. SPI-3) with a delay?
    Uses only months present in both. Monthly series are autocorrelated, so p-values are not reported."""
    rows = []
    for lag in range(max_lag + 1):
        d = pd.concat([x, y.shift(-lag)], axis=1).dropna()
        rows.append(dict(lag_months=lag, r=float(d.corr().iloc[0, 1]) if len(d) > 12 else np.nan, n=len(d)))
    return pd.DataFrame(rows)
