import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, xarray as xr
from modules import rainfall_extremes as rx, climate_analysis as ca
from utils import statistics as S


def test_extreme_indices_known_sequence():
    d = np.zeros((365, 1)); d[10:14, 0] = [5, 20, 10, 2]; d[100, 0] = 50; d[200:203, 0] = [3, 3, 3]
    r = rx.group_indices(d, np.array([15.0]))
    assert r["RX1day"][0] == 50 and r["RX5day"][0] == 50          # best 5-day window holds the single 50 mm day
    assert r["CWD"][0] == 4                                         # days 10-13
    assert r["CDD"][0] == 162                                       # longest dry gap: days 203-364
    assert r["SDII"][0] == 96 / 8                                   # 8 wet days, 96 mm total
    assert r["R95p"][0] == 20 + 50                                  # only days above the 15 mm threshold
    assert r["PRCPTOT"][0] == 96


def test_cdd_exact():
    d = np.zeros((20, 1)); d[[4, 5, 15], 0] = 3.0
    r = rx.group_indices(d, np.array([np.inf]))
    assert r["CDD"][0] == 9 and r["CWD"][0] == 2        # dry runs: 0-3 (4), 6-14 (9), 16-19 (4)


def test_missing_day_makes_group_nan():
    d = np.ones((365, 1)) * 2; d[50, 0] = np.nan
    assert np.isnan(rx.group_indices(d, np.array([10.0]))["RX1day"][0])


def test_extreme_indices_season_wrap_and_incomplete_dropped():
    t = pd.date_range("1991-01-01", "1993-12-31", freq="D"); rng = np.random.default_rng(0)
    da = xr.DataArray(rng.gamma(0.5, 8, (len(t), 2, 2)), dims=("time", "y", "x"), coords=dict(time=t, y=[1, 0], x=[0, 1]))
    cal = rx.extreme_indices(da, None, baseline=(1991, 1993))
    sea = rx.extreme_indices(da, (11, 4), baseline=(1991, 1993))
    assert list(cal.year.values) == [1991, 1992, 1993]
    assert list(sea.year.values) == [1991, 1992]        # Nov93-Apr94 is incomplete; Nov90-Apr91 starts before data


def test_benjamini_hochberg():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216, np.nan])
    rej = S.benjamini_hochberg(p, 0.05)
    assert rej.tolist() == [True, True, False, False, False, False, False, False, False, False, False]


def test_trend_summary_verdicts():
    rng = np.random.default_rng(3); t = np.arange(35.0)
    assert "no statistically significant" in S.trend_summary(rng.normal(800, 100, 35), t)["verdict"]
    assert "significant increasing" in S.trend_summary(800 + 8 * t + rng.normal(0, 20, 35), t)["verdict"]
    assert S.trend_summary([1, 2, 3], None)["verdict"] == "insufficient data"


def test_period_table_and_drought_frequency():
    yrs = np.arange(1991, 2026); s = pd.Series(np.where(yrs <= 2000, 900.0, 800.0) + np.sin(yrs), index=yrs)
    pt = ca.period_table(s)
    assert pt.loc["2001–2010", "change_vs_prev"] < -90 and pt.loc["2001–2010", "mannwhitney_p"] < 0.01
    idx = pd.date_range("1991-01-01", "2025-12-01", freq="MS")
    z = pd.Series(np.where(idx.year >= 2011, -1.2, 0.3), index=idx)
    f = ca.drought_frequency_by_period(z)
    assert f.loc["1991–2000", "pct_months_in_drought"] == 0 and f.loc["2011–2020", "pct_months_in_drought"] == 100


def test_period_difference_map():
    a = xr.DataArray(np.stack([np.full((2, 2), 100.0)] * 5 + [np.full((2, 2), 120.0)] * 5), dims=("year", "y", "x"),
                     coords=dict(year=list(range(2000, 2010)), y=[1, 0], x=[0, 1]))
    assert float(ca.period_difference_map(a, (2000, 2004), (2005, 2009)).mean()) == 20.0
    assert float(ca.period_difference_map(a, (2000, 2004), (2005, 2009), pct=True).mean()) == 20.0


def test_season_raster_wrap_and_incomplete_dropped():
    idx = pd.date_range("1999-01-01", "2002-04-01", freq="MS")
    da = xr.DataArray(np.ones((len(idx), 2, 2)), dims=("time", "y", "x"), coords=dict(time=idx, y=[1, 0], x=[0, 1]))
    s = ca.season_raster(da, 11, 4, "sum")
    assert list(s.year.values) == [1999, 2000, 2001] and (s.values == 6).all()       # Nov99-Apr00 ... Nov01-Apr02; Nov98 start is incomplete
    m = ca.season_raster(da, 6, 9, "mean")
    assert list(m.year.values) == [1999, 2000, 2001] and (m.values == 1).all()
    da2 = da.copy(); da2.values[(idx.year == 2000) & (idx.month == 2)] = np.nan
    assert np.isnan(ca.season_raster(da2, 11, 4, "sum").sel(year=1999).values).all()


def test_trend_maps_detects_planted_trend_and_controls_false_discoveries():
    rng = np.random.default_rng(0); ny, nx, n = 12, 12, 35; yrs = np.arange(1991, 1991 + n)
    base = rng.normal(800, 100, (n, ny, nx))
    base[:, :, :6] += (yrs - yrs[0])[:, None, None] * 12.0                            # strong trend in the left half only
    st = xr.DataArray(base, dims=("year", "y", "x"), coords=dict(year=yrs, y=np.arange(ny)[::-1], x=np.arange(nx)))
    tm = ca.trend_maps(st, 1991, 2025)
    left, right = tm["significant_fdr"].values[:, :6], tm["significant_fdr"].values[:, 6:]
    assert left.mean() > 0.95 and right.mean() < 0.05                                 # detected where planted, few false positives elsewhere
    assert abs(float(tm["slope"].values[:, :6].mean()) - 12.0) < 1.5
    assert float(tm["pct_per_decade"].values[:, :6].mean()) > 10                       # ~ +12 mm/yr on a ~1000 mm mean ~ +12 %/decade
    try:
        ca.trend_maps(st.isel(year=slice(0, 5)), 1991, 1995); assert False
    except ValueError as e:
        assert "at least 8" in str(e)


def test_drought_frequency_raster():
    idx = pd.date_range("2000-01-01", "2001-12-01", freq="MS")
    v = np.full((len(idx), 1, 2), 0.5); v[:6, 0, 0] = -1.5; v[:, 0, 1] = np.nan; v[12:15, 0, 1] = -2.0
    da = xr.DataArray(v, dims=("time", "y", "x"), coords=dict(time=idx, y=[0], x=[0, 1]))
    f = ca.drought_frequency_raster(da, -1.0, 10)
    assert float(f.sel(year=2000).values[0, 0]) == 50.0 and float(f.sel(year=2001).values[0, 0]) == 0.0
    assert np.isnan(f.values[:, 0, 1]).all()                                           # fewer than 10 valid months -> NaN
