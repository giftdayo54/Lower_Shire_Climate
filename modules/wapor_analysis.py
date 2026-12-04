"""WaPOR analyses: three-way ET comparison, relative ET, seasonal ET/NPP and carbon water productivity, and field-AOI monthly series with anomalies."""
from __future__ import annotations
import numpy as np
import pandas as pd
import xarray as xr

import config
from modules import et_crosscheck as xc, climate_analysis as ca, rainfall_analysis as ra, wapor


def pair_tables(wapor_et: xr.DataArray, others: dict[str, xr.DataArray], masks: dict, names=("Lower Shire", "Chikwawa", "Nsanje")) -> dict[str, pd.DataFrame]:
    """Agreement of WaPOR ET (candidate) with each other product (reference) on identical months and cells."""
    return {k: xc.area_table(wapor_et, v, masks, names, ref_name=k) for k, v in others.items()}


def relative_et(et: xr.DataArray, ret: xr.DataArray, min_ret: float = 10.0) -> xr.DataArray:
    """ETa / ET0 (monthly totals). Masked where reference ET is too small to give a meaningful ratio; values are not clipped."""
    a, b = xc.joint(et, ret)
    out = (a / b).where(b >= min_ret)
    out.attrs.update(units="ratio", description="WaPOR actual ET / reference ET")
    return out


def season_stack(da: xr.DataArray, start_m: int, end_m: int) -> xr.DataArray:
    return ca.season_raster(da, start_m, end_m, "sum")


def productivity_maps(et: xr.DataArray, npp: xr.DataArray, start_m: int, end_m: int) -> dict:
    """(year, y, x) seasonal ET (mm), NPP (g/m2) and carbon water productivity (kg C per m3 ET) over complete common seasons."""
    a, b = xc.joint(et, npp)
    se, sn = season_stack(a, start_m, end_m), season_stack(b, start_m, end_m)
    yrs = se.year.to_index().intersection(sn.year.to_index())
    se, sn = se.sel(year=yrs), sn.sel(year=yrs)
    cwp = xr.DataArray(wapor.carbon_water_productivity(sn.values, se.values), dims=se.dims, coords=se.coords, name="cwp")
    return dict(et=se, npp=sn, cwp=cwp)


def district_productivity(maps: dict, masks: dict, names=("Chikwawa", "Nsanje")) -> pd.DataFrame:
    rows = []
    for y in maps["et"].year.values:
        for d in names:
            m = masks[d]
            e, n = float(np.nanmean(maps["et"].sel(year=y).values[m])), float(np.nanmean(maps["npp"].sel(year=y).values[m]))
            rows.append(dict(season_start_year=int(y), area=d, ET_mm=e, NPP_g_m2=n, CWP_kgC_m3=float(wapor.carbon_water_productivity(n, e))))
    return pd.DataFrame(rows)


def aoi_monthly(dek: pd.DataFrame) -> pd.DataFrame:
    """Monthly totals per AOI for every variable present (complete months only), plus relative ET when reference ET exists."""
    out = None
    for col in [c for c in ("et", "ret", "npp") if c in dek.columns]:
        m = wapor.monthly_from_dekads(dek, col, by="aoi")
        out = m if out is None else out.merge(m, on=["aoi", "month"], how="outer")
    if out is None:
        return pd.DataFrame(columns=["aoi", "month"])
    if {"et", "ret"} <= set(out.columns):
        out["relative_et"] = np.where(out["ret"] >= 10, out["et"] / out["ret"], np.nan)
    return out.sort_values(["aoi", "month"]).reset_index(drop=True)


def aoi_anomalies(m: pd.DataFrame, cols: list[str], baseline: tuple[int, int], min_years: int = config.WAPOR_MIN_BASELINE) -> pd.DataFrame:
    out = m.copy()
    for c in cols:
        out[c + "_z"] = np.nan
    for (aoi, mon), g in out.groupby(["aoi", out["month"].dt.month]):
        base = g[(g["month"].dt.year >= baseline[0]) & (g["month"].dt.year <= baseline[1])]
        for c in cols:
            v = base[c].dropna()
            if len(v) >= min_years and v.std(ddof=1) > 0:
                out.loc[g.index, c + "_z"] = (g[c] - v.mean()) / v.std(ddof=1)
    return out


def aoi_season_productivity(m: pd.DataFrame, start_m: int, end_m: int) -> pd.DataFrame:
    """Season totals per AOI (complete seasons only) and carbon water productivity when NPP exists."""
    rows = []
    for aoi, g in m.groupby("aoi"):
        g = g.set_index("month")
        cols = [c for c in ("et", "ret", "npp") if c in g.columns]
        s = ra.season_totals(g[cols].rename_axis("date").reindex(pd.date_range(g.index.min(), g.index.max(), freq="MS")), start_m, end_m)
        for y, r in s.iterrows():
            rec = dict(aoi=aoi, season_start_year=int(y), **{c: float(r[c]) for c in cols})
            if "npp" in cols and "et" in cols:
                rec["cwp_kgC_m3"] = float(wapor.carbon_water_productivity(rec["npp"], rec["et"]))
            if "et" in cols and "ret" in cols and rec["ret"] > 0:
                rec["relative_et"] = rec["et"] / rec["ret"]
            rows.append(rec)
    return pd.DataFrame(rows)


def recommendations(tables: dict[str, pd.DataFrame], area: str) -> list[str]:
    out = []
    for ref, t in tables.items():
        r = t.loc[area]; rb, ra = r["Relative bias (%)"], r["r (anomalies)"]
        out.append(f"WaPOR ET vs {ref}: relative bias {rb:+.0f}% and anomaly correlation {ra:.2f} over {int(r['Months'])} common months"
                   + (" (consistent)." if abs(rb) < 15 and ra >= 0.6 else " (notable disagreement: ET products differ here, so quote ranges across products)." if abs(rb) >= 25 or ra < 0.4 else " (moderate agreement)."))
    out.append("Short WaPOR v3 records give indicative anomalies only; prefer relative differences and agreement across products over any single product's absolute ET.")
    return out
