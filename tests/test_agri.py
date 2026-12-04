import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, xarray as xr
from modules import vegetation_analysis as va, soil_moisture as sm, agri_drought as ag


def _dates(y0=2000, y1=2024):
    return pd.date_range(f"{y0}-01-01", f"{y1}-12-01", freq="MS")


def test_vci_tci_vhi_known_values():
    d = _dates(2001, 2020)
    base = np.tile(np.linspace(0.2, 0.8, 20), 12)[:, None]          # per month: 0.2 ... 0.8
    vals = np.concatenate([np.linspace(0.2, 0.8, 20)[:, None] for _ in range(12)])
    x = pd.DataFrame(index=d, data={"v": np.repeat(np.linspace(0.2, 0.8, 20), 12)})
    arr = x.values.astype(float)
    vci = va.minmax_index(arr, d, (2001, 2020))
    assert abs(np.nanmin(vci)) < 1e-9 and abs(np.nanmax(vci) - 100) < 1e-9
    tci = va.minmax_index(arr, d, (2001, 2020), invert=True)
    assert np.allclose(vci + tci, 100, equal_nan=True)
    assert np.allclose(va.vhi(vci, tci, 0.5), 50)
    assert va.classify_vhi(25) == "Moderate drought" and va.classify_vhi(45) == "No drought" and va.classify_vhi(5) == "Extreme drought"


def test_zscore_baseline_unit_variance_and_min_n():
    d = _dates(2001, 2020); rng = np.random.default_rng(0)
    x = rng.normal(5, 2, (len(d), 3))
    z = va.monthly_zscore(x, d, (2001, 2020))
    assert abs(np.nanmean(z)) < 1e-9 and np.allclose(np.nanstd(z[d.month == 3], axis=0, ddof=1), 1.0)
    z2 = va.monthly_zscore(x[:10 * 12], d[:10 * 12], (2001, 2020))        # only 10 years -> below min_n
    assert np.isnan(z2).all()


def test_persistent_deficit_runs():
    z = np.array([0, -1.2, -1.5, -1.1, 0, -1.3, -1.4, 0, -2, -2, -2, -2.0]).reshape(-1, 1)
    longest, share = sm.persistent_deficit(z, -1.0, 3)
    assert longest[0] == 4
    assert abs(share[0] - (3 + 4) / 12 * 100) < 1e-9              # runs of 3 and 4 months; the 2-month run is excluded


def test_combined_count_is_count_not_blend():
    t = pd.date_range("2020-01-01", periods=2, freq="MS")
    mk = lambda v: xr.DataArray(np.array(v, float).reshape(2, 1, 1), dims=("time", "y", "x"), coords=dict(time=t, y=[0], x=[0]))
    ind = {"SPI-3": mk([-1.5, 0.2]), "VHI": mk([25, 60]), "NDVI z": mk([-0.5, np.nan])}
    f = ag.drought_flags(ind, ag.common_times(ind))
    n, avail = ag.combined_count(f)
    assert n[:, 0, 0].tolist() == [2, 0] and avail[:, 0, 0].tolist() == [3, 2]


def test_lagged_correlation_finds_known_lag():
    rng = np.random.default_rng(1); idx = pd.date_range("2000-01-01", periods=240, freq="MS")
    x = pd.Series(rng.normal(size=240), index=idx); y = x.shift(2) + rng.normal(0, 0.1, 240)
    r = ag.lagged_correlation(x, y.shift(0))
    assert int(r.loc[r.r.idxmax(), "lag_months"]) == 2
