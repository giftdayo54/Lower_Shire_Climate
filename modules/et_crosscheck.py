"""Cross-check ERA5-Land PET/AET against MOD16A2GF PET/ET, and test how much the PET source changes SPEI.

Neither product is truth: MOD16 is also a model estimate. Agreement indicates consistency, disagreement flags where the PET chain is uncertain;
station FAO-56 PET (or flux tower ET) remains the real reference."""
from __future__ import annotations
import numpy as np
import pandas as pd
import xarray as xr

import config
from modules import drought_indices as di
from modules.evapotranspiration import water_balance

SCALED = "ERA5-Land PET scaled to MOD16 (monthly factors)"
OPTIONS = ["ERA5-Land PET", "MOD16 PET", SCALED]


def joint(a: xr.DataArray, b: xr.DataArray) -> tuple[xr.DataArray, xr.DataArray]:
    t = a.time.to_index().intersection(b.time.to_index())
    a, b = a.sel(time=t), b.sel(time=t)
    ok = a.notnull() & b.notnull()
    return a.where(ok), b.where(ok)


def _anom(x: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=float)
    for m in range(1, 13):
        sel = dates.month == m
        with np.errstate(all="ignore"):
            out[sel] = x[sel] - np.nanmean(x[sel], axis=0)
    return out


def agreement(a: np.ndarray, b: np.ndarray, dates: pd.DatetimeIndex, min_n: int = 36) -> dict[str, np.ndarray]:
    """Cell-wise agreement of candidate a (ERA5-Land) with reference b (MOD16), arrays (T, N): bias, relative bias, RMSE, MAE, r, r on
    deseasonalised anomalies (the honest measure of month-to-month agreement), and KGE."""
    ok = np.isfinite(a) & np.isfinite(b)
    n = ok.sum(0)
    a, b = np.where(ok, a, np.nan), np.where(ok, b, np.nan)
    with np.errstate(all="ignore"):
        ma, mb = np.nanmean(a, 0), np.nanmean(b, 0)
        d = a - b
        rmse, mae = np.sqrt(np.nanmean(d ** 2, 0)), np.nanmean(np.abs(d), 0)

        def corr(x, y):
            xm, ym = x - np.nanmean(x, 0), y - np.nanmean(y, 0)
            return np.nansum(xm * ym, 0) / np.sqrt(np.nansum(xm ** 2, 0) * np.nansum(ym ** 2, 0))
        r = corr(a, b); ra = corr(_anom(a, dates), _anom(b, dates))
        kge = 1 - np.sqrt((r - 1) ** 2 + (np.nanstd(a, 0) / np.nanstd(b, 0) - 1) ** 2 + (ma / mb - 1) ** 2)
    res = dict(n=n, mean_cand=ma, mean_ref=mb, bias=ma - mb, rel_bias_pct=(ma / mb - 1) * 100, rmse=rmse, mae=mae, r=r, r_anom=ra, kge=kge)
    return {k: (v if k == "n" else np.where(n >= min_n, v, np.nan)) for k, v in res.items()}


def area_table(cand: xr.DataArray, ref: xr.DataArray, masks: dict, names=("Lower Shire", "Chikwawa", "Nsanje"), ref_name: str = "MOD16") -> pd.DataFrame:
    a, b = joint(cand, ref); dates = pd.DatetimeIndex(a.time.values); rows = {}
    for nme in names:
        m = masks[nme]
        sa, sb = np.nanmean(a.values[:, m], axis=1)[:, None], np.nanmean(b.values[:, m], axis=1)[:, None]
        r = agreement(sa, sb, dates)
        rows[nme] = {"Mean candidate (mm/mo)": r["mean_cand"][0], f"Mean {ref_name} (mm/mo)": r["mean_ref"][0], "Bias (mm/mo)": r["bias"][0], "Relative bias (%)": r["rel_bias_pct"][0],
                     "RMSE (mm/mo)": r["rmse"][0], "r (monthly)": r["r"][0], "r (anomalies)": r["r_anom"][0], "KGE": r["kge"][0], "Months": int(r["n"][0])}
    return pd.DataFrame(rows).T


def cell_maps(cand: xr.DataArray, ref: xr.DataArray) -> dict[str, xr.DataArray]:
    a, b = joint(cand, ref); T, ny, nx = a.shape; dates = pd.DatetimeIndex(a.time.values)
    r = agreement(a.values.reshape(T, -1), b.values.reshape(T, -1), dates)
    return {k: xr.DataArray(v.reshape(ny, nx), dims=("y", "x"), coords=dict(y=a.y, x=a.x), name=k) for k, v in r.items()}


def seasonal_cycle(cand: xr.DataArray, ref: xr.DataArray, mask: np.ndarray, names=("ERA5-Land", "MOD16")) -> pd.DataFrame:
    a, b = joint(cand, ref)
    sa = pd.Series(np.nanmean(a.values[:, mask], axis=1), index=pd.DatetimeIndex(a.time.values))
    sb = pd.Series(np.nanmean(b.values[:, mask], axis=1), index=sa.index)
    return pd.DataFrame({names[0]: sa.groupby(sa.index.month).mean(), names[1]: sb.groupby(sb.index.month).mean()}).rename_axis("month")


def monthly_scale_factors(cand: xr.DataArray, ref: xr.DataArray, baseline=config.MODIS_BASELINE, lo: float = 0.3, hi: float = 3.0) -> np.ndarray:
    """(12, N) factors: baseline mean of the reference / baseline mean of the candidate for each calendar month (clipped, NaN where unreliable)."""
    a, b = joint(cand, ref); T, ny, nx = a.shape; dates = pd.DatetimeIndex(a.time.values)
    inb = (dates.year >= baseline[0]) & (dates.year <= baseline[1])
    f = np.full((12, ny * nx), np.nan)
    A, B = a.values.reshape(T, -1), b.values.reshape(T, -1)
    for m in range(1, 13):
        sel = inb & (dates.month == m)
        if sel.sum() >= 10:
            with np.errstate(all="ignore"):
                f[m - 1] = np.nanmean(B[sel], 0) / np.nanmean(A[sel], 0)
    return np.clip(f, lo, hi)


def apply_scale(cand: xr.DataArray, factors: np.ndarray) -> xr.DataArray:
    T, ny, nx = cand.shape
    m = pd.DatetimeIndex(cand.time.values).month.values - 1
    out = cand.values.reshape(T, -1) * factors[m]
    return cand.copy(data=out.reshape(T, ny, nx))


def pet_variant(option: str, era5_pet: xr.DataArray, mod16_pet: xr.DataArray | None, baseline=config.MODIS_BASELINE) -> xr.DataArray:
    """The PET field used for SPEI under each option. MOD16-based options need the MOD16 record (2000+), so use the 2001-2020 baseline."""
    if option == "ERA5-Land PET" or mod16_pet is None:
        return era5_pet
    if option == "MOD16 PET":
        return mod16_pet
    return apply_scale(era5_pet, monthly_scale_factors(era5_pet, mod16_pet, baseline))


def index_agreement(sa: xr.DataArray, sb: xr.DataArray, thr: float = -1.0) -> dict:
    """Agreement of two SPI/SPEI stacks on identical months and cells: per-cell correlation, drought-flag agreement, frequency difference."""
    T, ny, nx = sa.shape; A, B = sa.values.reshape(T, -1), sb.values.reshape(T, -1)
    ok = np.isfinite(A) & np.isfinite(B)
    A, B = np.where(ok, A, np.nan), np.where(ok, B, np.nan)
    with np.errstate(all="ignore"):
        am, bm = A - np.nanmean(A, 0), B - np.nanmean(B, 0)
        r = np.nansum(am * bm, 0) / np.sqrt(np.nansum(am ** 2, 0) * np.nansum(bm ** 2, 0))
        fa, fb = np.nanmean(np.where(ok, A <= thr, np.nan), 0) * 100, np.nanmean(np.where(ok, B <= thr, np.nan), 0) * 100
        mad = np.nanmean(np.abs(A - B), 0)
    da_, db_ = (A <= thr) & ok, (B <= thr) & ok
    hits, a_only, b_only = int((da_ & db_).sum()), int((da_ & ~db_).sum()), int((~da_ & db_).sum())
    csi = hits / (hits + a_only + b_only) if hits + a_only + b_only else np.nan
    g = lambda v, n: xr.DataArray(v.reshape(ny, nx), dims=("y", "x"), coords=dict(y=sa.y, x=sa.x), name=n)
    return dict(maps=dict(r=g(r, "r"), freq_a=g(fa, "freq_a"), freq_b=g(fb, "freq_b"), mad=g(mad, "mad")), spei_a=sa, spei_b=sb,
                summary=dict(median_cell_r=float(np.nanmedian(r)), mean_abs_diff=float(np.nanmean(mad)), hits=hits, only_a=a_only, only_b=b_only, csi=csi,
                             recall_of_b=hits / (hits + b_only) if hits + b_only else np.nan, precision_of_a=hits / (hits + a_only) if hits + a_only else np.nan,
                             freq_a=float(np.nanmean(fa)), freq_b=float(np.nanmean(fb)), fallback_a=sa.attrs.get("fallback_share"), fallback_b=sb.attrs.get("fallback_share")))


def spei_sensitivity(P: xr.DataArray, pet_a: xr.DataArray, pet_b: xr.DataArray, scale: int = 3, baseline=config.MODIS_BASELINE, thr: float = -1.0) -> dict:
    """SPEI from PET source a vs b on identical months and cells."""
    pa, pb = joint(pet_a, pet_b)
    return index_agreement(di.spei_maps(water_balance(P, pa), scale, baseline), di.spei_maps(water_balance(P, pb), scale, baseline), thr)


def recommendations(pet_row: pd.Series, sens: dict) -> list[str]:
    """Rule-based guidance computed from the numbers only."""
    out = []
    rb, ra = pet_row["Relative bias (%)"], pet_row["r (anomalies)"]
    if abs(rb) >= 25:
        out.append(f"ERA5-Land PET is {rb:+.0f}% relative to MOD16 PET: raw P − PET deficits are likely biased. Prefer standardised indices (SPEI) over raw water-balance magnitudes, and consider the scaled-PET option.")
    elif abs(rb) >= 10:
        out.append(f"ERA5-Land PET differs from MOD16 PET by {rb:+.0f}% on average: moderate offset; standardisation mostly absorbs it.")
    else:
        out.append(f"Mean PET agrees within {abs(rb):.0f}% between the two products.")
    out.append(("Month-to-month PET anomalies agree well" if ra >= 0.7 else "Month-to-month PET anomalies agree only moderately" if ra >= 0.4 else
                "Month-to-month PET anomalies disagree") + f" (anomaly correlation {ra:.2f}).")
    s = sens["summary"]
    if s["median_cell_r"] >= 0.95 and (s["csi"] or 0) >= 0.8:
        out.append(f"SPEI is insensitive to the PET source (median cell correlation {s['median_cell_r']:.2f}, drought-month agreement CSI {s['csi']:.2f}); the PET choice does not drive SPEI conclusions.")
    elif s["median_cell_r"] >= 0.85:
        out.append(f"SPEI is moderately sensitive to the PET source (median correlation {s['median_cell_r']:.2f}, CSI {s['csi']:.2f}); report SPEI results under both sources for key findings.")
    else:
        out.append(f"SPEI is strongly sensitive to the PET source (median correlation {s['median_cell_r']:.2f}, CSI {s['csi']:.2f}); validate PET against station FAO-56 data before relying on SPEI-based statements.")
    return out
