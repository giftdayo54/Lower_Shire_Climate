import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, xarray as xr
from modules import imerg, rainfall_crosscheck as rc, et_crosscheck as xc


def test_rate_to_month_mm_uses_true_month_length():
    rate = np.full((3, 1, 1), 0.1)                       # 0.1 mm/hr
    mm = imerg.rate_to_month_mm(rate, ["2020-02", "2021-02", "2021-03"])[:, 0, 0]
    assert np.allclose(mm, [0.1 * 24 * 29, 0.1 * 24 * 28, 0.1 * 24 * 31])


def _monthly(T=300, ny=4, nx=4, factor=1.0, noise=10.0, seed=0, start="2001-01-01"):
    rng = np.random.default_rng(seed); idx = pd.date_range(start, periods=T, freq="MS")
    base = np.where(idx.month.isin([12, 1, 2, 3]), 170, 12.0)[:, None, None]
    truth = rng.gamma(4, base / 4, (T, ny, nx))
    mk = lambda v: xr.DataArray(v, dims=("time", "y", "x"), coords=dict(time=idx, y=np.arange(ny)[::-1], x=np.arange(nx)))
    return mk(truth), mk(truth * factor + rng.normal(0, noise, truth.shape).clip(-5, None)), idx


def test_annual_trend_and_area_agreement_known_bias():
    a, b, idx = _monthly(factor=1 / 1.2, noise=0.0)       # IMERG = CHIRPS / 1.2
    masks = {"Lower Shire": np.ones((4, 4), bool)}
    t = xc.area_table(a, b, masks, ("Lower Shire",), ref_name="IMERG")
    assert abs(t.loc["Lower Shire", "Relative bias (%)"] - 20) < 1e-6 and "Mean IMERG (mm/mo)" in t.columns
    ann = rc.annual_table(a, b, masks["Lower Shire"])
    assert np.allclose(ann["ratio"], 1.2) and len(ann) == 25
    tr = rc.trend_compare(ann)
    assert list(tr.index) == ["CHIRPS", "IMERG"]


def test_spi_agreement_identical_and_independent():
    a, b, _ = _monthly(factor=1.0, noise=0.0, seed=1)
    same = rc.spi_agreement(a, b, 3, (2001, 2022))
    assert same["summary"]["median_cell_r"] > 0.999 and same["summary"]["csi"] == 1.0
    _, c, _ = _monthly(seed=7)                              # independent realisation
    ind = rc.spi_agreement(a, c, 3, (2001, 2022))
    assert ind["summary"]["median_cell_r"] < 0.3


def test_categorical_metrics_known_counts():
    a = np.array([0, 2, 30, 30, 60, 0.5]); b = np.array([0, 2, 30, 5, 20, 40.0])
    t = rc.categorical(a, b, (1.0, 25.0))
    r1, r25 = t.loc[">= 1 mm/day"], t.loc[">= 25 mm/day"]
    assert (r1["hits"], r1["false_alarms"], r1["misses"]) == (4, 0, 1)
    assert (r25["hits"], r25["false_alarms"], r25["misses"]) == (1, 2, 1)
    assert abs(r25["POD"] - 0.5) < 1e-12 and abs(r25["FAR"] - 2 / 3) < 1e-12 and abs(r25["CSI"] - 0.25) < 1e-12 and abs(r25["frequency_bias"] - 1.5) < 1e-12


def test_daily_extremes_and_events():
    idx = pd.date_range("2018-01-01", "2020-12-31", freq="D"); rng = np.random.default_rng(0)
    d = pd.DataFrame({"CHIRPS": rng.gamma(0.5, 5, len(idx)), "IMERG": rng.gamma(0.5, 5, len(idx))}, index=idx)
    d.iloc[500, 0] = 120.0
    ex = rc.annual_extremes(d)
    assert list(ex.index) == [2018, 2019, 2020] and ex.loc[2019, "CHIRPS"] == 120.0
    assert rc.top_events(d, 3).iloc[0]["CHIRPS"] == 120.0
    short = d.iloc[:200]
    assert len(rc.annual_extremes(short)) == 0                      # incomplete years are not reported


def test_recommendations_rules():
    row = pd.Series({"Relative bias (%)": 30.0, "r (anomalies)": 0.55})
    tr = pd.DataFrame({"verdict": ["no statistically significant trend", "statistically significant increasing trend"], "sen_slope_mm_per_yr": [1.0, 5.0]}, index=["CHIRPS", "IMERG"])
    t = " ".join(rc.recommendations_rain(row, dict(median_cell_r=0.8, csi=0.4), tr))
    assert "+30%" in t and "large offset" in t and "weak" in t and "differ between the products" in t and "report both" in t
