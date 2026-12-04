"""Compare gridded monthly rainfall with station records the user supplies (CSV). Nothing is bundled or assumed."""
from __future__ import annotations
import numpy as np
import pandas as pd
import xarray as xr

REQUIRED = ["date", "station", "lat", "lon", "rain_mm"]


def parse_upload(raw: pd.DataFrame, daily: bool = False, min_days: int = 25) -> tuple[pd.DataFrame, list[str]]:
    """Validate and return monthly station totals (station, month, lat, lon, obs_mm) plus warnings.
    Daily input is aggregated to months; months with fewer than `min_days` valid days are dropped (never prorated)."""
    notes = []
    cols = {c.lower().strip(): c for c in raw.columns}
    missing = [c for c in REQUIRED if c not in cols]
    if missing:
        raise ValueError(f"Missing columns: {missing}. Required: {REQUIRED}")
    d = raw.rename(columns={cols[c]: c for c in REQUIRED})[REQUIRED].copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d["rain_mm"] = pd.to_numeric(d["rain_mm"], errors="coerce")
    bad = d["date"].isna() | d[["lat", "lon"]].isna().any(axis=1)
    if bad.any():
        notes.append(f"{int(bad.sum())} rows with unreadable date/coordinates were dropped.")
    d = d[~bad]
    neg = d["rain_mm"] < 0
    if neg.any():
        notes.append(f"{int(neg.sum())} negative rainfall values were treated as missing.")
        d.loc[neg, "rain_mm"] = np.nan
    d["month"] = d["date"].dt.to_period("M").dt.to_timestamp()
    g = d.groupby(["station", "month"])
    if daily:
        out = g.agg(lat=("lat", "first"), lon=("lon", "first"), n=("rain_mm", "count"), obs_mm=("rain_mm", "sum")).reset_index()
        short = out["n"] < min_days
        if short.any():
            notes.append(f"{int(short.sum())} station-months with < {min_days} valid days were dropped.")
        out = out[~short].drop(columns="n")
    else:
        out = g.agg(lat=("lat", "first"), lon=("lon", "first"), obs_mm=("rain_mm", "mean")).reset_index().dropna(subset=["obs_mm"])
        if g.size().max() > 1:
            notes.append("Several values per station-month were averaged; use daily mode if these are daily data.")
    return out, notes


def match_to_grid(stations: pd.DataFrame, da: xr.DataArray, max_offset_deg: float = 0.06) -> tuple[pd.DataFrame, list[str]]:
    """Attach the nearest CHIRPS pixel value for each station-month. Stations outside the grid are excluded and reported."""
    notes, rows = [], []
    x0, x1, y0, y1 = float(da.x.min()), float(da.x.max()), float(da.y.min()), float(da.y.max())
    half = max(abs(float(da.x[1] - da.x[0])), abs(float(da.y[1] - da.y[0]))) / 2
    for st, g in stations.groupby("station"):
        lat, lon = float(g["lat"].iloc[0]), float(g["lon"].iloc[0])
        if not (x0 - half <= lon <= x1 + half and y0 - half <= lat <= y1 + half):
            notes.append(f"Station {st} ({lat:.3f}, {lon:.3f}) is outside the retrieved grid and was excluded.")
            continue
        ts = da.sel(y=lat, x=lon, method="nearest").to_series()
        m = g.set_index("month")["obs_mm"]
        j = pd.DataFrame({"obs_mm": m}).join(ts.rename("sat_mm"), how="inner").dropna()
        j["station"] = st
        rows.append(j.reset_index().rename(columns={"index": "month"}))
    if not rows:
        return pd.DataFrame(columns=["month", "obs_mm", "sat_mm", "station"]), notes + ["No overlapping station and satellite months."]
    return pd.concat(rows, ignore_index=True), notes


def kge(obs: np.ndarray, sim: np.ndarray) -> float:
    """Kling-Gupta efficiency (Gupta et al. 2009); 1 is perfect."""
    if len(obs) < 3 or np.std(obs) == 0 or np.std(sim) == 0 or np.mean(obs) == 0:
        return np.nan
    r = np.corrcoef(obs, sim)[0, 1]
    return float(1 - np.sqrt((r - 1) ** 2 + (np.std(sim) / np.std(obs) - 1) ** 2 + (np.mean(sim) / np.mean(obs) - 1) ** 2))


def metrics(df: pd.DataFrame) -> dict:
    o, s = df["obs_mm"].values, df["sat_mm"].values
    if len(o) < 3:
        return dict(n=len(o))
    return dict(n=len(o), mean_obs=float(o.mean()), mean_sat=float(s.mean()), bias_mm=float((s - o).mean()),
                rel_bias_pct=float((s.mean() / o.mean() - 1) * 100) if o.mean() else np.nan, rmse=float(np.sqrt(np.mean((s - o) ** 2))),
                mae=float(np.mean(np.abs(s - o))), r=float(np.corrcoef(o, s)[0, 1]), kge=kge(o, s))


def per_station(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({st: metrics(g) for st, g in df.groupby("station")}).T


def compare_products(stations: pd.DataFrame, grids: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Metrics of several gridded products against the SAME station-months (inner join across products). Returns (metrics by product, matched rows)."""
    merged = None
    for name, da in grids.items():
        j, _ = match_to_grid(stations, da)
        j = j[["station", "month", "obs_mm", "sat_mm"]].rename(columns={"sat_mm": name})
        merged = j if merged is None else merged.merge(j.drop(columns="obs_mm"), on=["station", "month"])
    merged = merged.dropna().reset_index(drop=True) if merged is not None else pd.DataFrame()
    res = {name: metrics(merged.rename(columns={name: "sat_mm"})[["obs_mm", "sat_mm", "station"]]) for name in grids} if len(merged) >= 3 else {}
    return pd.DataFrame(res), merged
