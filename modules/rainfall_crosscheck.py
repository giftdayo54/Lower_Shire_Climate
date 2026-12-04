"""CHIRPS vs GPM IMERG: monthly agreement, annual totals and trends, SPI agreement, and daily detection/extremes.
Both products are gauge-adjusted satellite estimates, so agreement indicates consistency, not accuracy; station data remain the reference."""
from __future__ import annotations
import numpy as np
import pandas as pd
import xarray as xr

import config
from modules import drought_indices as di, climate_analysis as ca
from modules.et_crosscheck import joint, index_agreement
from utils.statistics import trend_summary


def spi_agreement(a: xr.DataArray, b: xr.DataArray, scale: int = 3, baseline=config.IMERG_BASELINE, thr: float = -1.0) -> dict:
    pa, pb = joint(a, b)
    return index_agreement(di.spi_maps(pa, scale, baseline), di.spi_maps(pb, scale, baseline), thr)


def annual_table(a: xr.DataArray, b: xr.DataArray, mask: np.ndarray, names=("CHIRPS", "IMERG")) -> pd.DataFrame:
    """Annual totals (mm) of the area mean over complete common years, with the difference."""
    pa, pb = joint(a, b)
    sa = pd.Series(np.nanmean(pa.values[:, mask], axis=1), index=pd.DatetimeIndex(pa.time.values))
    sb = pd.Series(np.nanmean(pb.values[:, mask], axis=1), index=sa.index)
    A, B = ca.annual_from_monthly(sa), ca.annual_from_monthly(sb)
    t = pd.DataFrame({names[0]: A, names[1]: B}).dropna()
    t["difference"] = t[names[0]] - t[names[1]]; t["ratio"] = t[names[0]] / t[names[1]]
    return t


def trend_compare(t: pd.DataFrame, names=("CHIRPS", "IMERG"), alpha: float = 0.05) -> pd.DataFrame:
    rows = {}
    for n in names:
        r = trend_summary(t[n].values, t.index.values.astype(float), alpha)
        rows[n] = dict(years=int(r["n"]), mean_mm=r["mean"], sen_slope_mm_per_yr=r["sen_slope"], ci_low=r["sen_lo"], ci_high=r["sen_hi"], mk_p=r["mk_p"], verdict=r["verdict"])
    return pd.DataFrame(rows).T


def categorical(a: np.ndarray, b: np.ndarray, thresholds=(1.0, 10.0, 25.0, 50.0)) -> pd.DataFrame:
    """Daily event detection pooled over cells: a = candidate (CHIRPS), b = reference (IMERG). POD, FAR, CSI, frequency bias."""
    ok = np.isfinite(a) & np.isfinite(b)
    rows = {}
    for t in thresholds:
        ea, eb = (a >= t) & ok, (b >= t) & ok
        hits, fa, miss = int((ea & eb).sum()), int((ea & ~eb).sum()), int((~ea & eb).sum())
        cn = int((~ea & ~eb & ok).sum())
        with np.errstate(all="ignore"):
            rows[f">= {t:g} mm/day"] = dict(hits=hits, misses=miss, false_alarms=fa, correct_negatives=cn,
                                            POD=hits / (hits + miss) if hits + miss else np.nan, FAR=fa / (hits + fa) if hits + fa else np.nan,
                                            CSI=hits / (hits + miss + fa) if hits + miss + fa else np.nan,
                                            frequency_bias=(hits + fa) / (hits + miss) if hits + miss else np.nan)
    return pd.DataFrame(rows).T


def daily_area(a: xr.DataArray, b: xr.DataArray, mask: np.ndarray) -> pd.DataFrame:
    pa, pb = joint(a, b)
    return pd.DataFrame({"CHIRPS": np.nanmean(pa.values[:, mask], axis=1), "IMERG": np.nanmean(pb.values[:, mask], axis=1)}, index=pd.DatetimeIndex(pa.time.values))


def annual_extremes(daily: pd.DataFrame, min_days: int = 350) -> pd.DataFrame:
    """RX1day of the area-mean daily series for years with enough valid days."""
    g = daily.dropna().groupby(daily.dropna().index.year)
    cnt = g.size()
    out = g.max()[cnt >= min_days]
    out.index.name = "year"
    return out


def top_events(daily: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    d = daily.dropna().sort_values("CHIRPS", ascending=False).head(n).copy()
    d["IMERG / CHIRPS"] = d["IMERG"] / d["CHIRPS"]
    return d


def recommendations_rain(area_row: pd.Series, spi_summary: dict, trends: pd.DataFrame, cat: pd.DataFrame | None = None, other: str = "IMERG") -> list[str]:
    out = []
    rb, ra = area_row["Relative bias (%)"], area_row["r (anomalies)"]
    out.append(f"CHIRPS is {rb:+.0f}% relative to {other} on average ({'consistent within 10%' if abs(rb) < 10 else 'a notable offset' if abs(rb) < 25 else 'a large offset: check both against stations'}); "
               f"month-to-month anomaly correlation {ra:.2f}" + (" (good)." if ra >= 0.8 else " (moderate)." if ra >= 0.6 else " (weak: the products disagree on which months are wet or dry)."))
    s = spi_summary
    if np.isfinite(s.get("median_cell_r", np.nan)):
        out.append(f"SPI-3 from CHIRPS and {other}: median cell correlation {s['median_cell_r']:.2f}, drought-month agreement (CSI) {s['csi']:.2f}; "
                   + ("drought conclusions are robust to the rainfall source." if s["median_cell_r"] >= 0.9 and (s["csi"] or 0) >= 0.6 else "drought months differ between products, so report both for key findings."))
    if len(trends) == 2:
        v = list(trends["verdict"]); sl = list(trends["sen_slope_mm_per_yr"])
        same = (("no statistically" in v[0]) == ("no statistically" in v[1])) and (np.sign(sl[0]) == np.sign(sl[1]))
        out.append("Annual-rainfall trends " + ("agree in direction and significance across the products." if same else "differ between the products (direction or significance), so do not quote a single trend without caveats."))
    if cat is not None and len(cat):
        r = cat.iloc[min(2, len(cat) - 1)]
        out.append(f"Heavy-rain days ({cat.index[min(2, len(cat) - 1)]}): detection rate {r['POD']:.2f}, false-alarm ratio {r['FAR']:.2f}, frequency bias {r['frequency_bias']:.2f}; "
                   "daily extremes differ substantially between products, so use them for relative change, not absolute magnitude.")
    return out


def product_spread(products: dict[str, xr.DataArray]) -> xr.DataArray:
    """Per-cell spread of the mean annual rainfall across products on their common months: (max - min) / mean x 100 (%). It shows where the products disagree about the rainfall LEVEL."""
    t = None
    for da in products.values():
        ti = da.time.to_index()
        t = ti if t is None else t.intersection(ti)
    means = np.stack([da.sel(time=t).mean("time", skipna=True).values * 12 for da in products.values()])
    with np.errstate(all="ignore"):
        spread = (means.max(0) - means.min(0)) / means.mean(0) * 100
    any_da = next(iter(products.values()))
    return xr.DataArray(spread, dims=("y", "x"), coords=dict(y=any_da.y, x=any_da.x), name="spread_pct")


def pairwise_matrix(products: dict[str, xr.DataArray], mask: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Anomaly correlation and relative bias (row product vs column product) of the area-mean monthly series on common months."""
    from modules.et_crosscheck import agreement
    names = list(products); r = pd.DataFrame(np.nan, index=names, columns=names); b = r.copy()
    for a in names:
        for c in names:
            if a == c:
                r.loc[a, c], b.loc[a, c] = 1.0, 0.0; continue
            pa, pc = joint(products[a], products[c]); dates = pd.DatetimeIndex(pa.time.values)
            sa, sc = np.nanmean(pa.values[:, mask], axis=1)[:, None], np.nanmean(pc.values[:, mask], axis=1)[:, None]
            m = agreement(sa, sc, dates, min_n=24)
            r.loc[a, c], b.loc[a, c] = m["r_anom"][0], m["rel_bias_pct"][0]
    return r, b


def annual_multi(products: dict[str, xr.DataArray], mask: np.ndarray) -> pd.DataFrame:
    """Annual totals (mm) of the area mean for several products over complete years common to all of them."""
    t = None
    for da in products.values():
        ti = da.time.to_index(); t = ti if t is None else t.intersection(ti)
    cols = {}
    for k, da in products.items():
        s = pd.Series(np.nanmean(da.sel(time=t).values[:, mask], axis=1), index=t)
        cols[k] = ca.annual_from_monthly(s)
    return pd.DataFrame(cols).dropna()


def three_way_text(r: pd.DataFrame, b: pd.DataFrame, spread_mean: float) -> list[str]:
    """Rule-based statements from the pairwise agreement matrices and product spread."""
    names = list(r.index); pairs = [(a, c) for i, a in enumerate(names) for c in names[i + 1:]]
    best = max(pairs, key=lambda p: r.loc[p]); worst = min(pairs, key=lambda p: r.loc[p])
    out = [f"The products agree most on month-to-month anomalies for {best[0]} vs {best[1]} (r = {r.loc[best]:.2f}) and least for {worst[0]} vs {worst[1]} (r = {r.loc[worst]:.2f})."]
    big = max(pairs, key=lambda p: abs(b.loc[p]))
    out.append(f"The largest level difference is {big[0]} vs {big[1]} ({b.loc[big]:+.0f}% relative bias).")
    out.append(f"Mean annual rainfall differs across products by {spread_mean:.0f}% on average over cells" + (" (small: conclusions about wetness level are product-robust)." if spread_mean < 10 else
               " (moderate)." if spread_mean < 25 else " (large: report rainfall levels as a range across products)."))
    return out
