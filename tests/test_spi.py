import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from modules import drought_indices as di


def _synthetic(n_years=40, zero_dry=True, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1986-01-01", periods=n_years * 12, freq="MS")
    base = np.where(idx.month.isin([12, 1, 2, 3]), 180.0, 8.0)
    x = rng.gamma(shape=4.0, scale=base / 4.0)
    if zero_dry:
        dry = idx.month.isin([7, 8]); x[dry & (rng.random(len(x)) < 0.6)] = 0.0
    return pd.DataFrame({"a": x}, index=idx)


def test_spi_standardised_over_baseline():
    df = _synthetic()
    for k in (1, 3, 6, 12):
        s = di.spi_series(df, k)
        v = di.verify_standardisation(s).loc["a"]
        assert abs(v["mean"]) < 0.15 and abs(v["std"] - 1) < 0.15, (k, v.to_dict())


def test_zero_rain_months_share_one_finite_value_below_wet_months():
    df = _synthetic()
    s = di.spi_series(df, 1)
    jul = pd.DataFrame({"x": df["a"], "z": s["a"]})[df.index.month == 7].dropna()
    zero_z, pos_z = jul[jul.x == 0].z, jul[jul.x > 0].z
    assert np.isfinite(jul.z).all() and zero_z.nunique() == 1       # all zeros map to Phi^-1(q)
    assert zero_z.iloc[0] < pos_z.min()                               # and sit below every non-zero month


def test_classification_matches_spec():
    cases = {2.3: "Extremely wet", 2.0: "Extremely wet", 1.7: "Very wet", 1.2: "Moderately wet", 0.99: "Near normal",
             -0.99: "Near normal", -1.0: "Moderate drought", -1.49: "Moderate drought", -1.5: "Severe drought",
             -1.99: "Severe drought", -2.0: "Extreme drought", -3.0: "Extreme drought"}
    for z, c in cases.items():
        assert di.classify(z) == c, z
    assert di.classify(np.nan) == "No data"


def test_accumulation_needs_full_window():
    x = np.array([[1.], [2.], [np.nan], [4.], [5.], [6.]])
    a = di.accumulate(x, 3)[:, 0]
    assert np.isnan(a[:2]).all() and np.isnan(a[2:5]).all() and a[5] == 15.0


def test_events_run_theory():
    idx = pd.date_range("2000-01-01", periods=8, freq="MS")
    z = pd.Series([0.5, -1.2, -0.4, -1.6, 0.2, -0.3, -0.6, 1.0], index=idx)
    ev = di.drought_events(z)
    assert len(ev) == 1 and ev.duration_months[0] == 3 and abs(ev.severity[0] - 3.2) < 1e-9
    assert ev.peak_category[0] == "Severe drought"


def test_short_baseline_returns_nan_not_garbage():
    df = _synthetic(n_years=12)
    assert di.spi_series(df, 3, baseline=(1991, 2020))["a"].isna().all()


def _loglogistic_sample(n, alpha, beta, gamma, rng):
    u = rng.random(n)
    return gamma + alpha * (u / (1 - u)) ** (1 / beta)


def test_spei_standardised_and_recovers_parameters():
    rng = np.random.default_rng(5)
    idx = pd.date_range("1986-01-01", periods=40 * 12, freq="MS")
    d = np.concatenate([_loglogistic_sample(40, 60, 4.0, -80 + 10 * (m % 5), rng) for m in range(12)])
    # arrange month-major samples into time order
    x = np.empty(len(idx)); 
    for m in range(12):
        x[idx.month == m + 1] = d[m * 40:(m + 1) * 40]
    df = pd.DataFrame({"a": x}, index=idx)
    for k in (1, 3, 6):
        v = di.verify_standardisation(di.spei_series(df, k)).loc["a"]
        assert abs(v["mean"]) < 0.2 and abs(v["std"] - 1) < 0.2, (k, v.to_dict())
    alpha, beta, gam, _ = di._loglogistic_params(rng.permutation(_loglogistic_sample(4000, 60, 4.0, -80, rng))[:, None])
    assert abs(beta[0] - 4.0) < 0.4 and abs(alpha[0] - 60) < 8 and abs(gam[0] + 80) < 8


def test_spei_tolerates_one_gap_but_not_too_few_values():
    rng = np.random.default_rng(1)
    idx = pd.date_range("1986-01-01", periods=40 * 12, freq="MS")
    x = _loglogistic_sample(len(idx), 60, 4.0, -80, rng)
    x[(idx.year == 2000) & (idx.month == 5)] = np.nan
    s = di.spei_series(pd.DataFrame({"a": x}, index=idx), 1)["a"]
    assert s[s.index.month == 5].notna().sum() >= 35                # one gap does not wipe the month
    x[(idx.year >= 1995) & (idx.year <= 2020) & (idx.month == 6)] = np.nan   # leaves < 20 baseline values
    s2 = di.spei_series(pd.DataFrame({"a": x}, index=idx), 1)["a"]
    assert s2[s2.index.month == 6].isna().all()


def test_spei_fallback_used_when_fit_invalid_and_finite():
    rng = np.random.default_rng(2)
    idx = pd.date_range("1986-01-01", periods=40 * 12, freq="MS")
    x = rng.gamma(4, 40, len(idx)) - rng.normal(140, 15, len(idx))
    z, info = di.spei_array(x[:, None], idx, 1, return_info=True)
    b = pd.Series(z[:, 0], index=idx)["1991":"2020"].dropna()
    assert 0 <= info["fallback_share"] <= 1 and len(b) == 360 and np.isfinite(b).all()
    assert abs(b.mean()) < 0.15 and 0.8 < b.std() < 1.2
