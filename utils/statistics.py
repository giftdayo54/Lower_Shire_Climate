"""Trend statistics. Implemented directly so every step is auditable."""
from __future__ import annotations
import numpy as np
from scipy import stats


def mann_kendall(x, alpha: float = 0.05) -> dict:
    """Mann-Kendall test with tie-corrected variance and continuity correction.

    Returns S, Z, two-sided p, trend ('increasing'|'decreasing'|'no trend'), Kendall tau.
    NaNs are dropped; fewer than 8 values -> result flagged insufficient.
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 8:
        return dict(n=n, S=np.nan, Z=np.nan, p=np.nan, tau=np.nan, trend="insufficient data")
    diff = x[None, :] - x[:, None]
    s = int(np.sign(diff[np.triu_indices(n, k=1)]).sum())
    _, counts = np.unique(x, return_counts=True)
    ties = counts[counts > 1]
    var_s = (n * (n - 1) * (2 * n + 5) - np.sum(ties * (ties - 1) * (2 * ties + 5))) / 18.0
    z = 0.0 if s == 0 else (s - np.sign(s)) / np.sqrt(var_s)
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    tau = s / (0.5 * n * (n - 1))
    trend = "no trend" if p >= alpha else ("increasing" if z > 0 else "decreasing")
    return dict(n=n, S=s, Z=float(z), p=float(p), tau=float(tau), trend=trend)


def sens_slope(x, t=None) -> dict:
    """Theil-Sen slope (median of pairwise slopes) with 95% CI (Sen 1968 / Gilbert 1987)."""
    y = np.asarray(x, dtype=float)
    t = np.arange(len(y), dtype=float) if t is None else np.asarray(t, dtype=float)
    ok = ~np.isnan(y)
    y, t = y[ok], t[ok]
    if len(y) < 8:
        return dict(slope=np.nan, intercept=np.nan, lo=np.nan, hi=np.nan)
    i, j = np.triu_indices(len(y), k=1)
    dt = t[j] - t[i]
    keep = dt != 0
    slopes = (y[j] - y[i])[keep] / dt[keep]
    med = float(np.median(slopes))
    lo, hi = stats.theilslopes(y, t, 0.95)[2:4]
    return dict(slope=med, intercept=float(np.median(y - med * t)), lo=float(lo), hi=float(hi))


def linear_regression(x, t=None) -> dict:
    y = np.asarray(x, dtype=float)
    t = np.arange(len(y), dtype=float) if t is None else np.asarray(t, dtype=float)
    ok = ~np.isnan(y)
    if ok.sum() < 8:
        return dict(slope=np.nan, intercept=np.nan, r2=np.nan, p=np.nan)
    r = stats.linregress(t[ok], y[ok])
    return dict(slope=float(r.slope), intercept=float(r.intercept), r2=float(r.rvalue**2), p=float(r.pvalue))


def coefficient_of_variation(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(np.std(x, ddof=1) / np.mean(x) * 100) if len(x) > 1 and np.mean(x) != 0 else np.nan


def standardized_anomaly(x, ref_mask=None):
    """(x - mean_ref) / std_ref. ref_mask selects the baseline samples (default: all)."""
    x = np.asarray(x, dtype=float)
    ref = x if ref_mask is None else x[np.asarray(ref_mask)]
    sd = np.nanstd(ref, ddof=1)
    return (x - np.nanmean(ref)) / sd if sd > 0 else np.full_like(x, np.nan)


def benjamini_hochberg(p, alpha: float = 0.05):
    """FDR control (BH 1995). p may contain NaN. Returns boolean array: True = rejected at FDR alpha."""
    p = np.asarray(p, dtype=float)
    out = np.zeros(p.shape, dtype=bool)
    ok = np.isfinite(p)
    pv = p[ok]
    m = len(pv)
    if m == 0:
        return out
    order = np.argsort(pv)
    passed = pv[order] <= (np.arange(1, m + 1) / m) * alpha
    k = np.max(np.where(passed)[0]) + 1 if passed.any() else 0
    rej = np.zeros(m, dtype=bool)
    rej[order[:k]] = True
    out[ok] = rej
    return out


def lag1_autocorr_detrended(y, t=None) -> float:
    y = np.asarray(y, dtype=float)
    t = np.arange(len(y), dtype=float) if t is None else np.asarray(t, dtype=float)
    ok = ~np.isnan(y)
    if ok.sum() < 8:
        return np.nan
    y, t = y[ok], t[ok]
    res = y - np.polyval(np.polyfit(t, y, 1), t)
    return float(np.corrcoef(res[:-1], res[1:])[0, 1])


def trend_summary(y, t=None, alpha: float = 0.05) -> dict:
    """Combined trend diagnostics + a cautious verdict. Serial correlation inflates Mann-Kendall significance,
    so it is reported and the verdict is downgraded when lag-1 autocorrelation of the detrended series exceeds 0.3."""
    y = np.asarray(y, dtype=float)
    t = np.arange(len(y), dtype=float) if t is None else np.asarray(t, dtype=float)
    mk, sen, lr = mann_kendall(y, alpha), sens_slope(y, t), linear_regression(y, t)
    r1 = lag1_autocorr_detrended(y, t)
    if mk["trend"] == "insufficient data":
        verdict = "insufficient data"
    elif mk["p"] >= alpha:
        verdict = "no statistically significant trend (consistent with natural variability)"
    elif np.isfinite(r1) and abs(r1) > 0.3:
        verdict = f"{mk['trend']} trend, but serial correlation (r1={r1:.2f}) weakens the significance"
    else:
        verdict = f"statistically significant {mk['trend']} trend over this record"
    return dict(n=mk["n"], mean=float(np.nanmean(y)) if mk["n"] else np.nan, mk_p=mk["p"], mk_tau=mk["tau"],
                sen_slope=sen["slope"], sen_lo=sen["lo"], sen_hi=sen["hi"], ols_slope=lr["slope"], ols_r2=lr["r2"],
                lag1_r=r1, cv_pct=coefficient_of_variation(y), verdict=verdict)
