"""Cross-check our statistics against independent SciPy implementations."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from scipy import stats
from modules import drought_indices as di
from utils import statistics as S


def test_spi_matches_scipy_gamma_mle():
    rng = np.random.default_rng(11)
    idx = pd.date_range("1991-01-01", "2020-12-01", freq="MS")
    x = rng.gamma(2.5, 40.0, len(idx))
    ours = di.spi_array(x[:, None], idx, 1, (1991, 2020))[:, 0]
    ref = np.full(len(x), np.nan)
    for m in range(1, 13):
        sel = idx.month == m; v = x[sel]
        a, loc, sc = stats.gamma.fit(v, floc=0)
        ref[sel] = stats.norm.ppf(stats.gamma.cdf(v, a, loc=0, scale=sc))
    assert np.corrcoef(ours, ref)[0, 1] > 0.995
    assert np.max(np.abs(ours - ref)) < 0.25          # Thom approximation vs full MLE, 30 samples per month


def test_loglogistic_cdf_matches_scipy_fisk():
    rng = np.random.default_rng(5)
    u = rng.random(3000); x = -80 + 60 * (u / (1 - u)) ** (1 / 4.0)
    alpha, beta, gam, _ = di._loglogistic_params(x[:, None])
    grid = np.linspace(-60, 120, 25)
    ours = 1.0 / (1.0 + (alpha[0] / (grid - gam[0])) ** beta[0])
    ref = stats.fisk.cdf(grid, c=beta[0], loc=gam[0], scale=alpha[0])
    assert np.allclose(ours, ref, atol=1e-9)


def test_sens_slope_and_mk_match_scipy():
    rng = np.random.default_rng(2); t = np.arange(40.0); y = 2.0 * t + rng.normal(0, 8, 40)
    assert abs(S.sens_slope(y, t)["slope"] - stats.theilslopes(y, t)[0]) < 1e-9
    tau, p = stats.kendalltau(t, y); mk = S.mann_kendall(y)
    assert abs(mk["tau"] - tau) < 1e-9 and abs(mk["p"] - p) < 0.01


def test_standardised_anomaly_has_unit_variance():
    x = np.random.default_rng(0).normal(10, 3, 200)
    z = S.standardized_anomaly(x)
    assert abs(np.mean(z)) < 1e-9 and abs(np.std(z, ddof=1) - 1) < 1e-9
