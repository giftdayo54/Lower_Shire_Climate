"""Hazard x exposure analysis on the CHIRPS grid. Exposure layers are static snapshots (population year and land-cover year are
reported), so results describe 'who and what lies in areas where the hazard indicator is in drought', not past or future populations."""
from __future__ import annotations
import numpy as np
import pandas as pd
import xarray as xr

import config


def cell_area_km2(da2d: xr.DataArray) -> np.ndarray:
    dx, dy = abs(float(da2d.x[1] - da2d.x[0])), abs(float(da2d.y[1] - da2d.y[0]))
    lat = np.repeat(da2d.y.values[:, None], da2d.sizes["x"], 1)
    return dx * 111.32 * np.cos(np.radians(lat)) * dy * 110.57


def lc_fraction(static: xr.Dataset, code: int) -> np.ndarray:
    return static[f"lc{code}"].values


def cropland_km2(static: xr.Dataset) -> np.ndarray:
    return lc_fraction(static, 40) * cell_area_km2(static["pop"])


def dominant_lc(static: xr.Dataset) -> np.ndarray:
    codes = [c for c in config.LC_CLASSES if f"lc{c}" in static]
    st = np.stack([static[f"lc{c}"].values for c in codes])
    dom = np.array(codes)[np.nanargmax(np.where(np.isnan(st), -1, st), axis=0)]
    return np.where(np.isnan(st).all(axis=0), 0, dom)


def lc_name(code: int) -> str:
    return config.LC_CLASSES.get(int(code), ("No data", ""))[0]


def drought_flag(layer: xr.DataArray, name: str, thr: float | None = None) -> xr.DataArray:
    """1 = indicator in drought, 0 = not, NaN = no data. VHI < thr (default 30); z-type and SPI/SPEI <= thr (default -1)."""
    v = layer.values
    if name == "VHI":
        t = 30.0 if thr is None else thr
        f = np.where(np.isfinite(v), (v < t).astype(float), np.nan)
    else:
        t = -1.0 if thr is None else thr
        f = np.where(np.isfinite(v), (v <= t).astype(float), np.nan)
    return layer.copy(data=f)


def exposed_series(flag: xr.DataArray, weight: np.ndarray, mask: np.ndarray) -> pd.DataFrame:
    """Per month: exposed weight (flag==1) and the weight with data; pct uses only pixels that have data that month."""
    f = flag.values[:, mask]; w = weight[mask][None, :]
    valid = np.isfinite(f) & np.isfinite(w)
    exposed = np.where(valid, f * w, 0).sum(1)
    covered = np.where(valid, w, 0).sum(1)
    total = np.nansum(weight[mask])
    out = pd.DataFrame(dict(exposed=exposed, covered=covered), index=pd.DatetimeIndex(flag.time.values))
    with np.errstate(all="ignore"):
        out["pct_exposed"] = np.where(covered > 0, exposed / covered * 100, np.nan)
        out["data_coverage_pct"] = np.where(total > 0, covered / total * 100, np.nan)
    return out.where(out.covered > 0)


def frequency_map(flag: xr.DataArray, start, end, min_valid_frac: float = 0.8) -> xr.DataArray:
    """% of valid months in drought per pixel over [start, end]; NaN where less than min_valid_frac of months have data."""
    f = flag.sel(time=slice(start, end)).values
    n = f.shape[0]
    valid = np.isfinite(f).sum(0)
    with np.errstate(all="ignore"):
        fr = np.where(valid >= min_valid_frac * n, np.nansum(f, axis=0) / valid * 100, np.nan)
    return xr.DataArray(fr, dims=("y", "x"), coords=dict(y=flag.y, x=flag.x), name="drought_frequency_pct")


def district_exposure(flag2d: np.ndarray, static: xr.Dataset, masks: dict, names=("Lower Shire", "Chikwawa", "Nsanje")) -> pd.DataFrame:
    """Exposure in one month: population and cropland (km2) where flag==1, with district totals."""
    pop, crop = static["pop"].values, cropland_km2(static)
    rows = {}
    for d in names:
        m = masks[d]; valid = m & np.isfinite(flag2d)
        pe = float(np.nansum(np.where(valid & (flag2d == 1), pop, 0))); ce = float(np.nansum(np.where(valid & (flag2d == 1), crop, 0)))
        pt, ct = float(np.nansum(pop[m])), float(np.nansum(crop[m]))
        rows[d] = {"Population exposed": pe, "Population total (grid)": pt, "% population exposed": pe / pt * 100 if pt else np.nan,
                   "Cropland exposed (km²)": ce, "Cropland total (km²)": ct, "% cropland exposed": ce / ct * 100 if ct else np.nan,
                   "Cells with data (%)": float(valid.sum() / max(m.sum(), 1) * 100)}
    return pd.DataFrame(rows).T


def by_land_cover(freq: xr.DataArray, static: xr.Dataset, mask: np.ndarray) -> pd.DataFrame:
    dom = dominant_lc(static); pop, crop, area = static["pop"].values, cropland_km2(static), cell_area_km2(static["pop"])
    rows = []
    for c in sorted(set(dom[mask].tolist())):
        m = mask & (dom == c)
        f = freq.values[m]
        rows.append({"Dominant land cover": lc_name(c), "Cells": int(m.sum()), "Area (km²)": float(area[m].sum()),
                     "Mean drought frequency (%)": float(np.nanmean(f)) if np.isfinite(f).any() else np.nan,
                     "Population": float(np.nansum(pop[m])), "Cropland (km²)": float(np.nansum(crop[m]))})
    return pd.DataFrame(rows).set_index("Dominant land cover")


def by_elevation(static: xr.Dataset, mask: np.ndarray, freq: xr.DataArray | None = None, bands=config.ELEVATION_BANDS) -> pd.DataFrame:
    e, pop, crop, area = static["elev_mean"].values, static["pop"].values, cropland_km2(static), cell_area_km2(static["pop"])
    rows = []
    for lo, hi in zip(bands[:-1], bands[1:]):
        m = mask & (e >= lo) & (e < hi)
        if not m.any():
            continue
        r = {"Elevation (m)": f"{lo}–{hi}", "Cells": int(m.sum()), "Area (km²)": float(area[m].sum()),
             "Population": float(np.nansum(pop[m])), "Cropland (km²)": float(np.nansum(crop[m]))}
        if freq is not None:
            r["Mean drought frequency (%)"] = float(np.nanmean(freq.values[m])) if np.isfinite(freq.values[m]).any() else np.nan
        rows.append(r)
    return pd.DataFrame(rows).set_index("Elevation (m)")


def hotspots(freq: xr.DataArray, static: xr.Dataset, mask: np.ndarray, weight: str = "pop", q: float = 0.75, top: int = 10) -> pd.DataFrame:
    """Cells that are BOTH in the top quartile of drought frequency AND of exposure (population or cropland); ranked by exposure x frequency."""
    w = static["pop"].values if weight == "pop" else cropland_km2(static)
    f = freq.values
    ok = mask & np.isfinite(f) & np.isfinite(w)
    if ok.sum() < 8:
        return pd.DataFrame()
    fq, wq = np.quantile(f[ok], q), np.quantile(w[ok], q)
    sel = ok & (f >= fq) & (w >= wq) & (w > 0)
    ys, xs = np.where(sel)
    df = pd.DataFrame(dict(lat=freq.y.values[ys], lon=freq.x.values[xs], drought_frequency_pct=f[sel], exposure=w[sel],
                           elevation_m=static["elev_mean"].values[sel], dominant=[lc_name(c) for c in dominant_lc(static)[sel]]))
    df["score"] = df["drought_frequency_pct"] * df["exposure"]
    return df.sort_values("score", ascending=False).head(top).reset_index(drop=True).rename(columns={"exposure": "population" if weight == "pop" else "cropland_km2"})


def conservation_check(meta: dict) -> dict:
    """Grid-summed population vs the independent Earth Engine total over the same rectangle, and per-district grid vs polygon-exact."""
    out = dict(pop_total_ratio=meta["pop_total_grid"] / meta["pop_total_ee"] if meta.get("pop_total_ee") else np.nan)
    return out


def grid_vs_exact(static: xr.Dataset, masks: dict, meta: dict) -> pd.DataFrame:
    rows = {}
    crop = cropland_km2(static)
    for d, ex in meta.get("district_exact", {}).items():
        gp, gc = float(np.nansum(static["pop"].values[masks[d]])), float(np.nansum(crop[masks[d]]))
        rows[d] = {"Population (grid)": gp, "Population (polygon exact)": ex["pop"], "ratio pop": gp / ex["pop"] if ex["pop"] else np.nan,
                   "Cropland km² (grid)": gc, "Cropland km² (polygon)": ex["cropland_km2"], "ratio cropland": gc / ex["cropland_km2"] if ex["cropland_km2"] else np.nan}
    return pd.DataFrame(rows).T
