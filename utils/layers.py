"""Registry of map layers derived from the cached datasets. Pure functions: pass the stacks in ctx; nothing is simulated.

ctx keys (all DataArrays on the CHIRPS grid, dims time/y/x): P (required), optional pet, aet, sm, t2m, ndvi, evi, lst."""
from __future__ import annotations
import numpy as np
import pandas as pd
import xarray as xr

import config
from modules import drought_indices as di, vegetation_analysis as va

SPEC = {  # name: (units, cmap, diverging, vmin, vmax, source, requires)
    "Rainfall (mm/month)":        ("mm/month", "YlGnBu", False, 0, None, "CHIRPS v2.0, 0.05°, monthly", ["P"]),
    "Rainfall anomaly (mm)":      ("mm", "BrBG", True, None, None, f"CHIRPS v2.0 vs {config.BASELINE[0]}–{config.BASELINE[1]}", ["P"]),
    "Rainfall deviation (%)":     ("%", "BrBG", True, None, None, f"CHIRPS v2.0 vs {config.BASELINE[0]}–{config.BASELINE[1]}", ["P"]),
    **{f"SPI-{k}": ("σ", "BrBG", True, -3, 3, "CHIRPS v2.0 (computed)", ["P"]) for k in (1, 3, 6, 12)},
    **{f"SPEI-{k}": ("σ", "BrBG", True, -3, 3, "CHIRPS v2.0 + ERA5-Land PET (computed)", ["P", "pet"]) for k in (1, 3, 6, 12)},
    "IMERG rainfall (mm/month)":  ("mm/month", "YlGnBu", False, 0, None, "GPM IMERG V07, 0.1° → 0.05° (nearest)", ["imerg"]),
    "IMERG rainfall anomaly (mm)": ("mm", "BrBG", True, None, None, f"GPM IMERG V07 vs {config.IMERG_BASELINE[0]}–{config.IMERG_BASELINE[1]}", ["imerg"]),
    "ERA5-Land rainfall (mm/month)": ("mm/month", "YlGnBu", False, 0, None, "ERA5-Land reanalysis, 0.1° → 0.05° (nearest)", ["era5p"]),
    "ERA5-Land rainfall anomaly (mm)": ("mm", "BrBG", True, None, None, f"ERA5-Land vs {config.BASELINE[0]}–{config.BASELINE[1]}", ["era5p"]),
    "PET (mm/month)":             ("mm/month", "YlOrRd", False, 0, None, "ERA5-Land, ~0.1° → 0.05° (nearest)", ["pet"]),
    "AET (mm/month)":             ("mm/month", "YlGnBu", False, 0, None, "ERA5-Land, ~0.1° → 0.05° (nearest)", ["aet"]),
    "AET anomaly (z)":            ("σ", "BrBG", True, -3, 3, "ERA5-Land (computed)", ["aet"]),
    "P − PET (mm/month)":         ("mm/month", "BrBG", True, None, None, "CHIRPS − ERA5-Land PET", ["P", "pet"]),
    "Soil moisture 28–100 cm (m³/m³)": ("m³/m³", "YlGnBu", False, None, None, "ERA5-Land layer 3", ["sm"]),
    "Soil moisture anomaly (z)":  ("σ", "BrBG", True, -3, 3, "ERA5-Land (computed)", ["sm"]),
    "SMAP root-zone soil moisture (m³/m³)": ("m³/m³", "YlGnBu", False, None, None, "NASA SMAP L4 (model), 9 km → 0.05°", ["smap_root"]),
    "SMAP surface soil moisture (m³/m³)": ("m³/m³", "YlGnBu", False, None, None, "NASA SMAP L4 (model), 9 km → 0.05°", ["smap_surf"]),
    "SMAP root-zone anomaly (z)": ("σ", "BrBG", True, -3, 3, f"NASA SMAP L4 vs {config.SMAP_BASELINE[0]}–{config.SMAP_BASELINE[1]} (short baseline)", ["smap_root"]),
    "SMAP surface anomaly (z)":   ("σ", "BrBG", True, -3, 3, f"NASA SMAP L4 vs {config.SMAP_BASELINE[0]}–{config.SMAP_BASELINE[1]} (short baseline)", ["smap_surf"]),
    "WaPOR ET (mm/month)":        ("mm/month", "YlGnBu", False, 0, None, "FAO WaPOR Level 1 (model), 250 m → 0.05°", ["wapor_et"]),
    "WaPOR ET anomaly (z)":       ("σ", "BrBG", True, -3, 3, "FAO WaPOR vs its short baseline (indicative)", ["wapor_et"]),
    "WaPOR relative ET (ET/RET)": ("ratio", "RdYlGn", False, 0, 1.2, "FAO WaPOR v3 actual / reference ET", ["wapor_et", "wapor_ret"]),
    "WaPOR NPP (g/m²/month)":     ("g/m²/month", "YlGn", False, 0, None, "FAO WaPOR v2 NPP (model)", ["wapor_npp"]),
    "2 m temperature (°C)":       ("°C", "YlOrRd", False, None, None, "ERA5-Land", ["t2m"]),
    "NDVI":                       ("index", "YlGn", False, 0, 1, "MODIS MOD13Q1, 250 m → 0.05°", ["ndvi"]),
    "EVI":                        ("index", "YlGn", False, 0, 1, "MODIS MOD13Q1, 250 m → 0.05°", ["evi"]),
    "NDVI anomaly (z)":           ("σ", "BrBG", True, -3, 3, f"MODIS vs {config.MODIS_BASELINE[0]}–{config.MODIS_BASELINE[1]}", ["ndvi"]),
    "VCI":                        ("0–100", "RdYlGn", False, 0, 100, "MODIS (computed)", ["ndvi"]),
    "TCI":                        ("0–100", "RdYlGn", False, 0, 100, "MODIS LST (computed)", ["lst"]),
    "VHI":                        ("0–100", "RdYlGn", False, 0, 100, "MODIS (computed, a=0.5)", ["ndvi", "lst"]),
    "LST (°C)":                   ("°C", "YlOrRd", False, None, None, "MODIS MOD11A2 clear-sky day, 1 km → 0.05°", ["lst"]),
    "LST anomaly (z)":            ("σ", "BrBG", True, -3, 3, f"MODIS vs {config.MODIS_BASELINE[0]}–{config.MODIS_BASELINE[1]}", ["lst"]),
}
DATASET_FOR_KEY = {"P": "CHIRPS v2.0 monthly", "imerg": "GPM IMERG V07 (Final Run)", "era5p": "ERA5-Land precipitation", "smap_root": "NASA SMAP L4 soil moisture", "smap_surf": "NASA SMAP L4 soil moisture", "wapor_et": "FAO WaPOR v3 (AETI, RET)", "wapor_ret": "FAO WaPOR v3 (AETI, RET)", "wapor_npp": "FAO WaPOR v2 (AETI, NPP)", "pet": "ERA5-Land monthly (PET, AET)", "aet": "ERA5-Land monthly (PET, AET)",
                   "sm": "ERA5-Land soil moisture", "t2m": "ERA5-Land 2 m temperature", "ndvi": "MODIS NDVI/EVI (MOD13Q1 v061)", "evi": "MODIS NDVI/EVI (MOD13Q1 v061)",
                   "lst": "MODIS LST (MOD11A2 v061)"}
INDEX_LAYERS = tuple(n for n in SPEC if n.startswith(("SPI", "SPEI")))


def available(ctx: dict) -> list[str]:
    return [n for n, s in SPEC.items() if all(k in ctx and ctx[k] is not None for k in s[6])]


def meta(name: str) -> dict:
    u, cmap, div, vmin, vmax, src, _ = SPEC[name]
    return dict(units=u, cmap=cmap, diverging=div, vmin=vmin, vmax=vmax, source=src, name=name)


def _month_anom(da, baseline, pct=False):
    base = da.sel(time=slice(f"{baseline[0]}-01", f"{baseline[1]}-12"))
    clim = base.groupby("time.month").mean("time")
    out = da.groupby("time.month") - clim
    if pct:
        c = clim.sel(month=da.time.dt.month)
        out = xr.where(c > 0.5, out / c * 100, np.nan)
    return out.drop_vars("month", errors="ignore").transpose("time", "y", "x")


def _z(da, baseline, min_n=15):
    return va.stack_index(da, lambda v, d: va.monthly_zscore(v, d, baseline, min_n), "z")


def compute(name: str, ctx: dict) -> xr.DataArray:
    P = ctx["P"]
    if name == "Rainfall (mm/month)": out = P
    elif name == "Rainfall anomaly (mm)": out = _month_anom(P, config.BASELINE)
    elif name == "Rainfall deviation (%)": out = _month_anom(P, config.BASELINE, pct=True)
    elif name.startswith("SPI-"): out = di.spi_maps(P, int(name.split("-")[1]))
    elif name.startswith("SPEI-"):
        from modules.evapotranspiration import water_balance
        out = di.spei_maps(water_balance(P, ctx["pet"]), int(name.split("-")[1]))
    elif name == "ERA5-Land rainfall (mm/month)": out = ctx["era5p"]
    elif name == "ERA5-Land rainfall anomaly (mm)": out = _month_anom(ctx["era5p"], config.BASELINE)
    elif name == "IMERG rainfall (mm/month)": out = ctx["imerg"]
    elif name == "IMERG rainfall anomaly (mm)": out = _month_anom(ctx["imerg"], config.IMERG_BASELINE)
    elif name == "PET (mm/month)": out = ctx["pet"]
    elif name == "AET (mm/month)": out = ctx["aet"]
    elif name == "AET anomaly (z)": out = _z(ctx["aet"], config.BASELINE)
    elif name == "P − PET (mm/month)":
        from modules.evapotranspiration import water_balance
        out = water_balance(P, ctx["pet"])
    elif name.startswith("Soil moisture 28"): out = ctx["sm"]
    elif name == "Soil moisture anomaly (z)": out = _z(ctx["sm"], config.BASELINE)
    elif name == "SMAP root-zone soil moisture (m³/m³)": out = ctx["smap_root"]
    elif name == "SMAP surface soil moisture (m³/m³)": out = ctx["smap_surf"]
    elif name == "SMAP root-zone anomaly (z)": out = _z(ctx["smap_root"], config.SMAP_BASELINE, config.SMAP_MIN_BASELINE)
    elif name == "SMAP surface anomaly (z)": out = _z(ctx["smap_surf"], config.SMAP_BASELINE, config.SMAP_MIN_BASELINE)
    elif name == "WaPOR ET (mm/month)": out = ctx["wapor_et"]
    elif name == "WaPOR ET anomaly (z)":
        out = _z(ctx["wapor_et"], config.WAPOR_BASELINE[ctx["wapor_et"].attrs.get("version", "v3")], config.WAPOR_MIN_BASELINE)
    elif name == "WaPOR relative ET (ET/RET)":
        from modules.wapor_analysis import relative_et
        out = relative_et(ctx["wapor_et"], ctx["wapor_ret"])
    elif name == "WaPOR NPP (g/m²/month)": out = ctx["wapor_npp"]
    elif name == "2 m temperature (°C)": out = ctx["t2m"]
    elif name == "NDVI": out = ctx["ndvi"]
    elif name == "EVI": out = ctx["evi"]
    elif name == "NDVI anomaly (z)": out = _z(ctx["ndvi"], config.MODIS_BASELINE)
    elif name == "LST (°C)": out = ctx["lst"]
    elif name == "LST anomaly (z)": out = _z(ctx["lst"], config.MODIS_BASELINE)
    elif name in ("VCI", "TCI", "VHI"):
        MB = config.MODIS_BASELINE
        vci = va.stack_index(ctx["ndvi"], lambda v, d: va.minmax_index(v, d, MB), "VCI") if name != "TCI" else None
        tci = va.stack_index(ctx["lst"], lambda v, d: va.minmax_index(v, d, MB, invert=True), "TCI") if name != "VCI" else None
        if name == "VCI": out = vci
        elif name == "TCI": out = tci
        else:
            t = vci.time.to_index().intersection(tci.time.to_index())
            out = 0.5 * vci.sel(time=t) + 0.5 * tci.sel(time=t)
    else:
        raise KeyError(name)
    out = out.rename(name)
    out.attrs.update(units=SPEC[name][0])
    return out


def mask_series(da: xr.DataArray, mask: np.ndarray) -> pd.Series:
    return pd.Series(np.nanmean(da.values[:, mask], axis=1), index=pd.DatetimeIndex(da.time.values), name=da.name)


ACCUMULATING = {"Rainfall (mm/month)", "ERA5-Land rainfall (mm/month)", "ERA5-Land rainfall anomaly (mm)", "WaPOR ET (mm/month)", "WaPOR NPP (g/m²/month)", "IMERG rainfall (mm/month)", "IMERG rainfall anomaly (mm)", "PET (mm/month)", "AET (mm/month)", "P − PET (mm/month)"}
NO_AGGREGATION = set(INDEX_LAYERS)          # SPI/SPEI describe a rolling window ending in a month; only monthly values are meaningful


def dataset_for(key: str, ctx: dict) -> str:
    """Provenance entry for a context key; WaPOR layers follow the version actually loaded."""
    if key.startswith("wapor") and ctx.get(key) is not None:
        ver = ctx[key].attrs.get("version", "v3")
        return "FAO WaPOR v3 (AETI, RET)" if ver == "v3" else "FAO WaPOR v2 (AETI, NPP)"
    return DATASET_FOR_KEY[key]


def can_aggregate(name: str) -> bool:
    return name not in NO_AGGREGATION


def aggregate(name: str, ctx: dict, da: xr.DataArray, start, end=None):
    """Raster for one month (end None) or a complete month range (sum for accumulating layers, mean otherwise).
    Ranges with any missing month return NaN for that pixel. Returns (raster, units_label)."""
    from modules import rainfall_analysis as ra
    u = SPEC[name][0]
    if end is None:
        return da.sel(time=pd.Timestamp(start)), u          # exact month -> 2-D raster (a string would keep a time dimension)
    period = da.sel(time=slice(start, end))
    n = int(period.sizes["time"])
    if n == 0:
        raise ValueError("no months in the selected range")
    if name in ("Rainfall anomaly (mm)", "Rainfall deviation (%)"):
        pct = name.endswith("(%)")
        return ra.raster_anomaly(ctx["P"], start, end, pct=pct), ("%" if pct else "mm")
    if name == "WaPOR relative ET (ET/RET)":
        e, r = ctx["wapor_et"].sel(time=slice(start, end)), ctx["wapor_ret"].sel(time=slice(start, end))
        ok = (e.count("time") == n) & (r.count("time") == n)
        rs = r.sum("time", skipna=False)
        return (e.sum("time", skipna=False) / rs).where(ok & (rs >= 10)), "ratio of totals"
    full = period.count("time") == n
    if name in ACCUMULATING:
        return period.sum("time", skipna=False).where(full), "mm (total)"
    return period.mean("time", skipna=False).where(full), u + " (mean)"
