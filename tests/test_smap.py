import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from unittest.mock import MagicMock
import numpy as np, pandas as pd, xarray as xr
import config
from modules import smap, soil_crosscheck as sc


def _stack(T=96, ny=4, nx=4, level=0.25, amp=0.05, noise=0.01, seed=0, start="2016-01-01"):
    rng = np.random.default_rng(seed); idx = pd.date_range(start, periods=T, freq="MS")
    season = amp * np.sin(2 * np.pi * (idx.month.values - 3) / 12)[:, None, None]
    core = rng.normal(0, 0.03, (T, ny, nx))
    mk = lambda v: xr.DataArray(v, dims=("time", "y", "x"), coords=dict(time=idx, y=np.arange(ny)[::-1], x=np.arange(nx)))
    return mk, level + season + core, idx


def test_era5_rootzone_is_depth_weighted():
    ones = xr.DataArray(np.ones((1, 1, 1)), dims=("time", "y", "x"), coords=dict(time=[pd.Timestamp("2020-01-01")], y=[0], x=[0]))
    rz = sc.era5_rootzone(ones * 0.1, ones * 0.2, ones * 0.3)
    assert abs(float(rz.values.ravel()[0]) - (0.07 * 0.1 + 0.21 * 0.2 + 0.72 * 0.3)) < 1e-12 and abs(sum(sc.ERA5_LAYER_DEPTH_CM.values()) - 100) < 1e-12


def test_agreement_is_blind_to_level_offset_and_detects_independence():
    mk, core, _ = _stack()
    era5, smap_ = mk(core + 0.10), mk(core)                       # same variability, different level
    m = {"Lower Shire": np.ones((4, 4), bool)}
    t = sc.area_table(era5, smap_, m, ("Lower Shire",), baseline=(2016, 2022))
    r = t.loc["Lower Shire"]
    assert abs(r["Bias (m³/m³)"] - 0.10) < 1e-9 and r["r (anomalies)"] > 0.999 and r["Drought-month agreement (CSI)"] == 1.0 and abs(r["Anomaly SD ratio (ERA5/SMAP)"] - 1) < 1e-9
    _, other, _ = _stack(seed=9)
    t2 = sc.area_table(era5, mk(other), m, ("Lower Shire",), baseline=(2016, 2022)).loc["Lower Shire"]
    assert t2["r (anomalies)"] < 0.5 and t2["Drought-month agreement (CSI)"] < 0.5


def test_short_baseline_gives_blank_not_garbage():
    mk, core, _ = _stack(T=30)                                    # 2.5 years: fewer than the minimum baseline years
    z = sc.zstack(mk(core), (2016, 2018))
    assert np.isnan(z.values).all()


def test_cell_agreement_and_recommendations():
    mk, core, _ = _stack(); other = core * 1.0
    c = sc.cell_agreement(mk(core + 0.05), mk(other), (2016, 2022))
    assert float(c["maps"]["r_z"].mean()) > 0.99 and c["summary"]["csi"] == 1.0
    row = pd.Series({"r (anomalies)": 0.3, "Bias (m³/m³)": 0.08, "Anomaly SD ratio (ERA5/SMAP)": 2.0, "Drought-month agreement (CSI)": 0.3})
    t = " ".join(sc.recommendations(row, c["summary"]))
    assert "disagree" in t and "+0.080" in t and "2.0x" in t and "report both products" in t


def test_rainfall_response_finds_planted_lag():
    rng = np.random.default_rng(0); idx = pd.date_range("2016-01-01", periods=96, freq="MS")
    rain = pd.Series(rng.normal(size=96), index=idx); soil = rain.shift(1).fillna(0) + rng.normal(0, 0.1, 96)
    r = sc.rainfall_response(rain, soil)
    assert int(r.loc[r.r.idxmax(), "lag_months"]) == 1


def test_fetch_and_load_smap_with_stand_in_ee(tmp_path, monkeypatch):
    import sys
    import modules.gee_connection as gc
    monkeypatch.setattr(config, "SMAP_CACHE", tmp_path)
    fake_ee = MagicMock()
    last_ms = int(pd.Timestamp("2016-03-20", tz="UTC").timestamp() * 1000)
    fake_ee.ImageCollection.return_value.aggregate_max.return_value.getInfo.return_value = last_ms
    monkeypatch.setitem(sys.modules, "ee", fake_ee)
    monkeypatch.setattr(gc, "init_ee", lambda project=None: (True, "stand-in"))
    ny, nx = 3, 4
    target = xr.DataArray(np.zeros((1, ny, nx)), dims=("time", "y", "x"), coords=dict(time=[pd.Timestamp("2016-01-01")], y=[-16.0, -16.05, -16.1], x=[34.5, 34.55, 34.6, 34.65]),
                          attrs=dict(transform=(0.05, 0, 34.475, 0, -0.05, -15.975)))
    def fake_sample(img, bounds):
        out = {}
        for m in range(1, 13):
            out[f"m{m:02d}_surf"] = np.full((ny, nx), 0.2 + 0.01 * m).tolist(); out[f"m{m:02d}_root"] = np.full((ny, nx), 0.3 + 0.01 * m).tolist()
        return out
    monkeypatch.setattr(gc, "sample_rectangle", fake_sample)
    r = smap.fetch_smap(target, 2015)
    assert r["failed"] == [] and set(r["ok"]) >= {2015, 2016}
    d15, d16 = np.load(tmp_path / "2015.npz"), np.load(tmp_path / "2016.npz")
    assert list(d15["months"])[0] == "2015-04" and list(d16["months"]) == ["2016-01", "2016-02"]           # April 2015 start; March 2016 incomplete at 20 March
    da = smap.load_smap("root", target)
    assert da.shape == (len(d15["months"]) + 2, ny, nx) and abs(float(da.sel(time="2016-02").mean()) - 0.32) < 1e-12


def test_recent_daily_parses_canned_features():
    ee = MagicMock()
    feats = {"features": [{"properties": dict(area="A", date="2026-01-01", sm_surface=0.21, sm_rootzone=0.31)}, {"properties": dict(area="A", date="2026-01-02", sm_surface=0.2, sm_rootzone=0.3)}]}
    df = smap.recent_daily(ee, {"A": MagicMock()}, pd.Timestamp("2026-01-02"), days=2, fetch=lambda o, k=None: feats)
    assert list(df["date"].dt.strftime("%Y-%m-%d")) == ["2026-01-01", "2026-01-02"] and df["rootzone"].iloc[0] == 0.31
