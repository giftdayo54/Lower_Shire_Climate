"""Data quality checks that are surfaced in the UI (never silently ignored)."""
from __future__ import annotations
import numpy as np
import pandas as pd
import xarray as xr


def check_stack(da: xr.DataArray, mask: np.ndarray, expected_freq: str = "MS") -> dict:
    t = pd.DatetimeIndex(da.time.values)
    full = pd.date_range(t.min(), t.max(), freq=expected_freq)
    missing_dates = [d.strftime("%Y-%m") for d in full.difference(t)]
    inside = da.values[:, mask]
    nan_frac = float(np.isnan(inside).mean())
    neg = int((inside < 0).sum())
    mx = float(np.nanmax(inside))
    res_x = abs(float(da.x[1] - da.x[0]))
    issues = []
    if missing_dates:
        issues.append(f"{len(missing_dates)} missing time steps (e.g. {missing_dates[:3]})")
    if nan_frac > 0:
        issues.append(f"{nan_frac:.2%} no-data pixels inside the study area")
    if neg:
        issues.append(f"{neg} negative precipitation values")
    if mx > 1500 and da.attrs.get("units", "").startswith("mm/month"):
        issues.append(f"Maximum monthly total {mx:.0f} mm is implausibly high; check units")
    return dict(n_steps=len(t), start=str(t.min().date()), end=str(t.max().date()),
                missing_dates=missing_dates, nodata_fraction=nan_frac, negative_values=neg,
                max_value=mx, resolution_deg=res_x, n_pixels=int(mask.sum()), issues=issues)


def zscore_outliers(series: pd.Series, z: float = 3.5) -> pd.Series:
    """Flag outliers with a robust (median/MAD) z-score; flagged values are reported, not removed."""
    med = series.median()
    mad = (series - med).abs().median()
    if mad == 0:
        return pd.Series(False, index=series.index)
    return (0.6745 * (series - med) / mad).abs() > z


RANGES = {"P": (0, 1500, "mm/month"), "imerg": (0, 1500, "mm/month"), "era5p": (0, 1500, "mm/month"), "wapor_et": (0, 350, "mm/month"), "wapor_ret": (0, 400, "mm/month"), "wapor_npp": (0, 1200, "g/m2/month"), "smap_root": (0.0, 0.8, "m3/m3"), "smap_surf": (0.0, 0.8, "m3/m3"), "pet": (0, 400, "mm/month"), "aet": (0, 300, "mm/month"), "sm": (0.0, 0.8, "m3/m3"),
          "t2m": (0, 50, "degC"), "ndvi": (-0.2, 1.0, "index"), "evi": (-0.2, 1.0, "index"), "lst": (0, 70, "degC")}


def plausibility(key: str, da: xr.DataArray, mask: np.ndarray | None = None) -> dict:
    """Unit/range sanity check against physically plausible bounds; reports, never edits, the data."""
    lo, hi, units = RANGES[key]
    v = da.values[:, mask] if mask is not None else da.values
    fin = v[np.isfinite(v)]
    out_of = int(((fin < lo) | (fin > hi)).sum())
    return dict(dataset=key, expected_units=units, declared_units=da.attrs.get("units", ""), min=float(fin.min()) if fin.size else np.nan,
                max=float(fin.max()) if fin.size else np.nan, nodata_pct=float(np.isnan(v).mean() * 100), out_of_range=out_of,
                status="OK" if out_of == 0 and fin.size else ("CHECK UNITS" if out_of else "NO DATA"))


def boundary_clipping_report(gdf, masks: dict, da: xr.DataArray) -> pd.DataFrame:
    """Compare polygon area with the area of the pixels assigned to it (cos-latitude corrected)."""
    dx, dy = abs(float(da.x[1] - da.x[0])), abs(float(da.y[1] - da.y[0]))
    rows = []
    for _, r in gdf.iterrows():
        m = masks[r["district"]]
        lat = np.repeat(da.y.values[:, None], da.sizes["x"], 1)[m]
        px_km2 = float((dx * 111.32 * np.cos(np.radians(lat)) * dy * 110.57).sum())
        rows.append(dict(district=r["district"], polygon_km2=float(r["area_km2"]), pixels=int(m.sum()), pixel_area_km2=px_km2,
                         ratio=px_km2 / float(r["area_km2"]), status="OK" if 0.7 <= px_km2 / float(r["area_km2"]) <= 1.3 else "CHECK"))
    return pd.DataFrame(rows).set_index("district")


def dataset_inventory() -> pd.DataFrame:
    """Provenance tracking from the cache folders: what is stored, its time span and when it was written."""
    import config, datetime as dt
    rows = []
    for label, d, kind in (("CHIRPS monthly", config.CACHE_DIR / "chirps_monthly", "tif"), ("ERA5-Land PET/AET", config.ERA5_CACHE, "npz"),
                           ("ERA5-Land soil moisture", config.SOIL_CACHE, "npz"), ("ERA5-Land 2 m temperature", config.T2M_CACHE, "npz"),
                           ("MODIS NDVI/EVI/LST", config.VEG_CACHE, "npz"), ("CHIRPS daily (Earth Engine)", config.DAILY_CACHE, "npz"), ("GPM IMERG monthly", config.IMERG_MONTHLY_CACHE, "npz"),
                           ("GPM IMERG daily", config.IMERG_DAILY_CACHE, "npz"), ("MOD16 ET/PET", config.MOD16_CACHE, "npz"), ("ERA5-Land precipitation", config.ERA5_PRECIP_CACHE, "npz"), ("SMAP L4 soil moisture", config.SMAP_CACHE, "npz"), ("WaPOR v3 ET/RET", config.WAPOR_CACHE["v3"], "npz"), ("WaPOR v2 ET/NPP", config.WAPOR_CACHE["v2"], "npz")):
        files = sorted(d.glob(f"*.{kind}")) if d.exists() else []
        if files:
            rows.append(dict(dataset=label, files=len(files), first=files[0].stem, last=files[-1].stem,
                             last_written=dt.datetime.fromtimestamp(max(f.stat().st_mtime for f in files)).strftime("%Y-%m-%d %H:%M")))
        else:
            rows.append(dict(dataset=label, files=0, first="–", last="–", last_written="not retrieved"))
    return pd.DataFrame(rows).set_index("dataset")
