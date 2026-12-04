"""Unit tests use synthetic arrays ONLY to verify the maths; the app itself never uses synthetic data."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, xarray as xr
from scipy import stats
from utils.statistics import mann_kendall, sens_slope, linear_regression, coefficient_of_variation
from modules import rainfall_analysis as ra


def test_mk_matches_scipy_kendall():
    rng = np.random.default_rng(1)
    y = np.arange(30) * 0.5 + rng.normal(0, 2, 30)
    r = mann_kendall(y)
    tau, p = stats.kendalltau(np.arange(30), y)
    assert abs(r["tau"] - tau) < 1e-9 and r["trend"] == "increasing"
    assert abs(r["p"] - p) < 0.01


def test_mk_no_trend_and_ties():
    assert mann_kendall(np.ones(20))["trend"] == "no trend"
    assert mann_kendall([1, 2, 3])["trend"] == "insufficient data"


def test_sen_slope_exact_line():
    t = np.arange(20); y = 3.0 * t + 5
    s = sens_slope(y, t)
    assert abs(s["slope"] - 3.0) < 1e-9 and abs(linear_regression(y, t)["slope"] - 3.0) < 1e-9


def test_cv():
    assert abs(coefficient_of_variation([90, 110]) - 14.142135) < 1e-4


def _monthly(years=(1991, 2022)):
    idx = pd.date_range(f"{years[0]}-01-01", f"{years[1]}-12-01", freq="MS")
    return pd.DataFrame({"A": np.where(idx.month.isin([11, 12, 1, 2, 3, 4]), 100.0, 5.0)}, index=idx)


def test_season_wraps_and_drops_incomplete():
    df = _monthly()
    s = ra.season_totals(df, 11, 4)
    assert (s["A"] == 600.0).all()
    assert 1991 in s.index and 2022 not in s.index  # Nov-Dec 2022 present but Jan-Apr 2023 missing
    assert 1990 not in s.index


def test_annual_complete_only_and_anomaly_zero_on_constant_climate():
    df = _monthly((1991, 2022)).iloc[:-3]
    a = ra.annual_totals(df)
    assert 2022 not in a.index and (a["A"] == 630.0).all()
    an = ra.monthly_anomalies(df)["A"]
    assert np.allclose(an["anomaly_mm"].dropna(), 0)


def test_raster_anomaly():
    idx = pd.date_range("1991-01-01", "2020-12-01", freq="MS")
    da = xr.DataArray(np.full((len(idx), 2, 2), 10.0), dims=("time", "y", "x"),
                      coords=dict(time=idx, y=[1, 0], x=[0, 1]))
    assert float(ra.raster_anomaly(da, "2019-01", "2019-03").mean()) == 0.0


def test_annual_raster_complete_years_only():
    idx = pd.date_range("1999-01-01", "2001-06-01", freq="MS")
    da = xr.DataArray(np.ones((len(idx), 2, 2)), dims=("time", "y", "x"), coords=dict(time=idx, y=[1, 0], x=[0, 1]))
    a = ra.annual_raster(da)
    assert list(a.year.values) == [1999, 2000] and float(a.isel(year=0).mean()) == 12.0
