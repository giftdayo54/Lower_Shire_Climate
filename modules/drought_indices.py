"""SPI (McKee et al. 1993) with gamma fit + zero-rainfall mixture, vectorised over pixels/areas.

Method per calendar month m and accumulation scale k:
  1. k-month rolling sum (NaN if any month in the window is missing).
  2. Fit gamma(alpha, beta) to the NON-ZERO baseline accumulations (Thom 1958 MLE approximation).
  3. H(x) = q + (1-q) G(x; alpha, beta), q = share of zeros in the baseline sample.
  4. SPI = Phi^-1(H). Baseline default 1991-2020 (WMO-style 30 years).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import xarray as xr
from scipy.special import gammainc, ndtri

import config

MIN_BASELINE_YEARS = 20
MIN_POSITIVE = 10

CATEGORIES = [(2.0, "Extremely wet"), (1.5, "Very wet"), (1.0, "Moderately wet"), (-0.99999, "Near normal"),
              (-1.5, "Moderate drought"), (-2.0, "Severe drought"), (-np.inf, "Extreme drought")]
# Spec table: >=2 EW; 1.5-1.99 VW; 1.0-1.49 MW; -0.99..0.99 NN; -1.0..-1.49 MD; -1.5..-1.99 SD; <=-2 ED
CAT_ORDER = ["Extremely wet", "Very wet", "Moderately wet", "Near normal",
             "Moderate drought", "Severe drought", "Extreme drought"]
CAT_COLORS = {"Extremely wet": "#0b3c8c", "Very wet": "#2c7fb8", "Moderately wet": "#a6cee3",
              "Near normal": "#d9d9d9", "Moderate drought": "#fdae61", "Severe drought": "#e34a33",
              "Extreme drought": "#7f0000"}


def classify(z: float) -> str:
    if z is None or np.isnan(z):
        return "No data"
    if z >= 2.0: return "Extremely wet"
    if z >= 1.5: return "Very wet"
    if z >= 1.0: return "Moderately wet"
    if z > -1.0: return "Near normal"
    if z > -1.5: return "Moderate drought"
    if z > -2.0: return "Severe drought"
    return "Extreme drought"


def accumulate(x: np.ndarray, k: int) -> np.ndarray:
    """Rolling k-step sum along axis 0, aligned to the window end; NaN if any member is NaN."""
    out = np.full(x.shape, np.nan)
    if k == 1:
        return x.astype(float).copy()
    w = np.lib.stride_tricks.sliding_window_view(x.astype(float), k, axis=0)  # (T-k+1, N, k)
    out[k - 1:] = w.sum(axis=-1)
    return out


def _gamma_params(pos_mean, pos_logmean):
    A = np.log(pos_mean) - pos_logmean
    A = np.where(A > 1e-9, A, np.nan)
    alpha = (1 + np.sqrt(1 + 4 * A / 3)) / (4 * A)
    return alpha, pos_mean / alpha


def spi_array(values: np.ndarray, dates: pd.DatetimeIndex, scale: int, baseline=config.BASELINE) -> np.ndarray:
    """values: (T, N) monthly precipitation. Returns SPI (T, N); NaN where the fit is not reliable."""
    values = np.asarray(values, dtype=float)
    acc = accumulate(values, scale)
    spi = np.full_like(acc, np.nan)
    months, years = dates.month.values, dates.year.values
    in_base = (years >= baseline[0]) & (years <= baseline[1])
    for m in range(1, 13):
        sel = np.where(months == m)[0]
        x = acc[sel]                                   # (n_m, N)
        b = x[in_base[sel]]                            # baseline sample
        valid = np.isfinite(b)
        n_valid = valid.sum(0)
        zeros = ((b == 0) & valid).sum(0)
        pos = (b > 0) & valid
        n_pos = pos.sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean_pos = np.where(pos, b, 0).sum(0) / n_pos
            logmean = np.where(pos, np.log(np.where(pos, b, 1)), 0).sum(0) / n_pos
            alpha, beta = _gamma_params(mean_pos, logmean)
            q = zeros / n_valid
            G = gammainc(alpha, np.where(np.isfinite(x), x, 0) / beta)
            H = q + (1 - q) * G
        H = np.clip(H, 1e-6, 1 - 1e-6)
        z = ndtri(H)
        ok = (n_valid >= MIN_BASELINE_YEARS) & (n_pos >= MIN_POSITIVE) & np.isfinite(alpha)
        z = np.where(ok & np.isfinite(x), z, np.nan)
        spi[sel] = z
    return spi


def spi_series(df: pd.DataFrame, scale: int, baseline=config.BASELINE) -> pd.DataFrame:
    return pd.DataFrame(spi_array(df.values, df.index, scale, baseline), index=df.index, columns=df.columns)


def spi_maps(da: xr.DataArray, scale: int, baseline=config.BASELINE) -> xr.DataArray:
    T, ny, nx = da.shape
    z = spi_array(da.values.reshape(T, -1), pd.DatetimeIndex(da.time.values), scale, baseline).reshape(T, ny, nx)
    out = xr.DataArray(z, dims=da.dims, coords=da.coords, name=f"SPI-{scale}")
    out.attrs.update(units="standard deviations", baseline=f"{baseline[0]}-{baseline[1]}", scale_months=scale)
    return out


def verify_standardisation(spi: pd.DataFrame, baseline=config.BASELINE) -> pd.DataFrame:
    """Over the baseline, SPI should be ~N(0,1) per calendar month. Returns mean/std summary."""
    b = spi[(spi.index.year >= baseline[0]) & (spi.index.year <= baseline[1])]
    return pd.DataFrame({c: dict(mean=b[c].mean(), std=b[c].std(), n=int(b[c].notna().sum())) for c in b}).T


def drought_events(z: pd.Series, onset: float = -1.0) -> pd.DataFrame:
    """Run theory (McKee 1993): event begins when SPI <= onset, ends when SPI turns positive.
    Duration in months, severity = sum(|SPI|) over the event, intensity = severity/duration, peak = min SPI."""
    ev, cur = [], None
    for t, v in z.items():
        if np.isnan(v):
            if cur: ev.append(cur); cur = None
            continue
        if cur is None and v <= onset:
            cur = dict(start=t, vals=[v], end=t)
        elif cur is not None:
            if v < 0:
                cur["vals"].append(v); cur["end"] = t
            else:
                ev.append(cur); cur = None
    if cur: ev.append(cur)
    rows = [dict(start=e["start"].strftime("%Y-%m"), end=e["end"].strftime("%Y-%m"), duration_months=len(e["vals"]),
                 severity=float(-np.sum(e["vals"])), intensity=float(-np.mean(e["vals"])),
                 peak_spi=float(np.min(e["vals"])), peak_category=classify(float(np.min(e["vals"])))) for e in ev]
    return pd.DataFrame(rows)


def drought_summary(z: pd.Series, threshold: float = -1.0) -> dict:
    v = z.dropna()
    ev = drought_events(z, threshold)
    return dict(months_assessed=len(v), pct_months_in_drought=float((v <= threshold).mean() * 100) if len(v) else np.nan,
                n_events=len(ev), mean_duration=float(ev.duration_months.mean()) if len(ev) else np.nan,
                longest=int(ev.duration_months.max()) if len(ev) else 0,
                recurrence_years=float(len(v) / 12 / len(ev)) if len(ev) else np.nan)


def pct_area_in_drought(spi_da: xr.DataArray, mask: np.ndarray, threshold: float = -1.0) -> pd.Series:
    vals = spi_da.values[:, mask]
    valid = np.isfinite(vals)
    frac = np.where(valid.sum(1) > 0, ((vals <= threshold) & valid).sum(1) / np.maximum(valid.sum(1), 1) * 100, np.nan)
    return pd.Series(frac, index=pd.DatetimeIndex(spi_da.time.values), name="pct_area_in_drought")


# ---------------------------------------------------------------- SPEI
from scipy.special import gamma as _gamma


def _loglogistic_params(b: np.ndarray):
    """3-parameter log-logistic via unbiased PWMs (Singh et al. 1993; Vicente-Serrano et al. 2010).
    b: (n, N) baseline samples, NaN allowed (per-pixel n = number of finite values). Returns alpha, beta, gamma, n."""
    nv = np.isfinite(b).sum(axis=0)
    x = np.sort(b, axis=0)                                   # NaNs sort to the end
    i = np.arange(1, b.shape[0] + 1)[:, None]
    valid = i <= nv[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        F = (i - 0.35) / nv[None, :]
        w = [np.where(valid, (1 - F) ** s * np.where(valid, x, 0.0), 0.0).sum(axis=0) / nv for s in (0, 1, 2)]
        w0, w1, w2 = w
        beta = (2 * w1 - w0) / (6 * w1 - w0 - 6 * w2)
        beta = np.where(beta > 1.0, beta, np.nan)          # Gamma(1-1/beta) needs beta > 1
        g1, g2 = _gamma(1 + 1 / beta), _gamma(1 - 1 / beta)
        alpha = (w0 - 2 * w1) * beta / (g1 * g2)
        gam = w0 - alpha * g1 * g2
    return alpha, beta, gam, nv


KS_MAX = 0.20      # a log-logistic fit whose CDF departs from the baseline's empirical CDF by more than this is not trusted


def _fit_quality(b: np.ndarray, alpha, beta, gam) -> np.ndarray:
    """Kolmogorov-Smirnov-type distance between the fitted CDF and the baseline plotting positions, per pixel (NaN if the fit is invalid)."""
    nv = np.isfinite(b).sum(axis=0)
    x = np.sort(b, axis=0)
    i = np.arange(1, b.shape[0] + 1)[:, None]
    valid = i <= nv[None, :]
    with np.errstate(all="ignore"):
        t = x - gam
        F = np.where(t > 0, 1.0 / (1.0 + (alpha / t) ** beta), 0.0)
        Fe = (i - 0.35) / nv[None, :]
        ks = np.nanmax(np.where(valid, np.abs(F - Fe), np.nan), axis=0)
    return ks


def spei_array(d: np.ndarray, dates: pd.DatetimeIndex, scale: int, baseline=config.BASELINE,
               return_info: bool = False):
    """SPEI from the climatic water balance D = P - PET (T, N). Per calendar month, log-logistic fit on the
    baseline (unbiased PWM); SPEI = Phi^-1(F(x)).

    Fallback: where the log-logistic fit is invalid (beta <= 1) or poor (CDF departs from the baseline's empirical CDF by more than KS_MAX; typical for
    near-symmetric dry-season water balances), SPEI is the empirical normal score (Gringorten plotting position) of x within
    the baseline sample. This never produces extrapolated extremes beyond about +/-2.2 with a 30-year baseline.
    Gaps are tolerated but each calendar month needs >=20 finite baseline values. info['fallback_share'] = share of valid
    estimates that used the fallback."""
    d = np.asarray(d, dtype=float)
    acc = accumulate(d, scale)
    out = np.full_like(acc, np.nan)
    months, years = dates.month.values, dates.year.values
    in_base = (years >= baseline[0]) & (years <= baseline[1])
    n_param = n_fall = 0
    for m in range(1, 13):
        sel = np.where(months == m)[0]
        x, b = acc[sel], acc[sel][in_base[sel]]
        alpha, beta, gam, nb = _loglogistic_params(b)
        complete = nb >= MIN_BASELINE_YEARS
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            t = x - gam
            F = np.where(t > 0, 1.0 / (1.0 + (alpha / t) ** beta), 0.0)
        fit_ok = np.isfinite(alpha) & np.isfinite(beta) & np.isfinite(gam)
        fit_ok &= _fit_quality(b, alpha, beta, gam) <= KS_MAX                    # ill-conditioned fits (typically near-symmetric dry-season D) fall back
        # empirical fallback (Gringorten): F = (rank - 0.44)/(n + 0.12), rank = #baseline values <= x
        rank = (b[:, None, :] <= np.where(np.isfinite(x), x, np.inf)[None, :, :]).sum(axis=0)   # NaN compares False
        F_emp = (rank - 0.44) / (nb[None, :] + 0.12)
        F = np.where(fit_ok[None, :], F, F_emp)
        z = ndtri(np.clip(F, 1e-6, 1 - 1e-6))
        ok = complete[None, :] & np.isfinite(x)
        out[sel] = np.where(ok, z, np.nan)
        n_param += int((ok & fit_ok[None, :]).sum()); n_fall += int((ok & ~fit_ok[None, :]).sum())
    if return_info:
        tot = max(n_param + n_fall, 1)
        return out, dict(fallback_share=n_fall / tot)
    return out


def spei_maps(d: xr.DataArray, scale: int, baseline=config.BASELINE) -> xr.DataArray:
    T, ny, nx = d.shape
    z, info = spei_array(d.values.reshape(T, -1), pd.DatetimeIndex(d.time.values), scale, baseline, return_info=True)
    out = xr.DataArray(z.reshape(T, ny, nx), dims=d.dims, coords=d.coords, name=f"SPEI-{scale}")
    out.attrs.update(units="standard deviations", baseline=f"{baseline[0]}-{baseline[1]}", scale_months=scale,
                     fallback_share=info["fallback_share"])
    return out


def spei_series(d: pd.DataFrame, scale: int, baseline=config.BASELINE) -> pd.DataFrame:
    return pd.DataFrame(spei_array(d.values, d.index, scale, baseline), index=d.index, columns=d.columns)
