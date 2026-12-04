import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, xarray as xr
import config
from modules import era5_precip as ep, rainfall_crosscheck as rc
from utils import layers as L


def _cache(tmp_path, monkeypatch, neg=True):
    monkeypatch.setattr(config, "ERA5_PRECIP_CACHE", tmp_path)
    lon = np.arange(34.4, 34.9, 0.1); lat = np.arange(-15.9, -16.4, -0.1); LON, LAT = np.meshgrid(lon, lat)
    pr = np.full((2,) + LON.shape, 0.1)                       # 0.1 m = 100 mm
    if neg: pr[0, 0, 0] = -2e-6                               # a tiny negative accumulation
    np.savez_compressed(tmp_path / "2020.npz", months=np.array(["2020-01", "2020-02"]), lon=LON, lat=LAT, pr=pr)
    return LON.shape


def test_precip_units_negative_clipping_and_grid(tmp_path, monkeypatch):
    shape = _cache(tmp_path, monkeypatch)
    target = xr.DataArray(np.zeros((1, 4, 6)), dims=("time", "y", "x"), coords=dict(time=[pd.Timestamp("2020-01-01")], y=[-15.95, -16.0, -16.05, -16.1], x=[34.45, 34.5, 34.55, 34.6, 34.65, 34.7]))
    da = ep.load_precip(target)
    assert da.shape == (2, 4, 6) and da.attrs["units"] == "mm/month"
    assert abs(float(da.sel(time="2020-02").mean()) - 100.0) < 1e-9                      # metres -> mm
    assert float(da.min()) >= 0.0 and da.attrs["negative_values_clipped"] == 1 and da.attrs["most_negative_mm"] < 0     # clipped and reported, not hidden


def test_product_spread_and_pairwise_matrix():
    rng = np.random.default_rng(0); idx = pd.date_range("2001-01-01", periods=120, freq="MS")
    base = np.where(idx.month.isin([12, 1, 2, 3]), 170, 12.0)[:, None, None]
    core = rng.gamma(4, base / 4, (120, 3, 3))
    mk = lambda v: xr.DataArray(v, dims=("time", "y", "x"), coords=dict(time=idx, y=[2, 1, 0], x=[0, 1, 2]))
    prods = {"A": mk(core), "B": mk(core * 1.2), "C": mk(core * 0.9 + rng.normal(0, 25, core.shape).clip(-5, None))}
    sp = rc.product_spread({"A": prods["A"], "B": prods["B"]})
    assert np.allclose(sp.values, 0.2 / 1.1 * 100, atol=1e-6)                           # (1.2-1.0)/1.1
    r, b = rc.pairwise_matrix(prods, np.ones((3, 3), bool))
    assert list(r.index) == ["A", "B", "C"] and r.loc["A", "A"] == 1.0 and r.loc["A", "B"] > 0.999 and abs(b.loc["A", "B"] - (1 / 1.2 - 1) * 100) < 1e-6
    assert r.loc["A", "C"] < r.loc["A", "B"]


def test_layers_registry_and_other_label():
    P = xr.DataArray(np.random.default_rng(1).gamma(4, 20, (420, 3, 3)), dims=("time", "y", "x"), coords=dict(time=pd.date_range("1991-01-01", periods=420, freq="MS"), y=[2, 1, 0], x=[0, 1, 2]))
    ctx = {"P": P, "era5p": P * 1.1}
    av = L.available(ctx)
    assert "ERA5-Land rainfall (mm/month)" in av and "ERA5-Land rainfall anomaly (mm)" in av
    an = L.compute("ERA5-Land rainfall anomaly (mm)", ctx).sel(time=slice("1991", "2020"))
    assert abs(float(an.groupby("time.month").mean().mean())) < 1e-9
    row = pd.Series({"Relative bias (%)": 5.0, "r (anomalies)": 0.9})
    t = " ".join(rc.recommendations_rain(row, dict(median_cell_r=0.95, csi=0.7), pd.DataFrame(), None, other="ERA5-Land"))
    assert "relative to ERA5-Land" in t and "CHIRPS and ERA5-Land" in t and "IMERG" not in t


def test_annual_multi_and_three_way_text():
    rng = np.random.default_rng(2); idx = pd.date_range("2001-01-01", periods=60, freq="MS")
    base = np.where(idx.month.isin([12, 1, 2, 3]), 170, 12.0)[:, None, None]
    core = rng.gamma(4, base / 4, (60, 2, 2))
    mk = lambda v: xr.DataArray(v, dims=("time", "y", "x"), coords=dict(time=idx, y=[1, 0], x=[0, 1]))
    prods = {"CHIRPS": mk(core), "IMERG": mk(core * 1.1), "ERA5-Land": mk(core * 0.7 + rng.normal(0, 30, core.shape).clip(-5, None))}
    ann = rc.annual_multi(prods, np.ones((2, 2), bool))
    assert list(ann.columns) == ["CHIRPS", "IMERG", "ERA5-Land"] and len(ann) == 5 and np.allclose(ann["IMERG"], ann["CHIRPS"] * 1.1)
    r, b = rc.pairwise_matrix(prods, np.ones((2, 2), bool))
    txt = rc.three_way_text(r, b, 35.0)
    assert "CHIRPS vs IMERG" in txt[0] and "ERA5-Land" in txt[1] and "large" in txt[2]
    assert "robust" in rc.three_way_text(r, b, 4.0)[2]
