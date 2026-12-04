import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, xarray as xr
from modules import station_validation as sv


def _grid():
    idx = pd.date_range("2018-01-01", periods=24, freq="MS"); rng = np.random.default_rng(0)
    return xr.DataArray(rng.gamma(4, 20, (24, 6, 6)), dims=("time", "y", "x"), coords=dict(time=idx, y=np.linspace(-16.0, -16.25, 6), x=np.linspace(34.5, 34.75, 6)))


def test_station_monthly_and_daily_parsing():
    raw = pd.DataFrame(dict(Date=["2018-01-15", "2018-02-15", "bad"], Station=["A"] * 3, LAT=[-16.1] * 3, LON=[34.6] * 3, rain_mm=[100, -5, 3]))
    out, notes = sv.parse_upload(raw)
    assert len(out) == 1 and any("unreadable" in n for n in notes) and any("negative" in n for n in notes)
    days = pd.date_range("2018-03-01", "2018-04-30")
    d = pd.DataFrame(dict(date=days, station="B", lat=-16.1, lon=34.6, rain_mm=1.0))
    d.loc[(d.date.dt.month == 4) & (d.date.dt.day > 10), "rain_mm"] = np.nan          # April has only 10 valid days
    out, notes = sv.parse_upload(d, daily=True)
    assert list(out["obs_mm"]) == [31.0] and any("dropped" in n for n in notes)


def test_station_matching_and_metrics():
    da = _grid(); lat, lon = -16.1, 34.6
    sat = da.sel(y=lat, x=lon, method="nearest").to_series()
    st = pd.DataFrame(dict(station="A", month=sat.index, lat=lat, lon=lon, obs_mm=sat.values * 1.2))       # satellite = 0.833 x truth
    far = pd.DataFrame(dict(station="Far", month=sat.index, lat=-10.0, lon=30.0, obs_mm=1.0))
    j, notes = sv.match_to_grid(pd.concat([st, far]), da)
    assert any("outside" in n for n in notes) and set(j.station) == {"A"}
    m = sv.metrics(j)
    assert abs(m["rel_bias_pct"] - (1 / 1.2 - 1) * 100) < 1e-6 and m["r"] > 0.999 and m["kge"] < 1
    assert abs(sv.kge(np.arange(1.0, 10), np.arange(1.0, 10)) - 1) < 1e-12


def test_update_script_plan():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
    import update_data as ud
    assert ud.main(["--rainfall", "--era5", "--dry-run"]) == 0
    assert ud.main([]) == 2


def test_docs_generation(tmp_path):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
    import generate_docs as gd
    gd.build(tmp_path)
    t = (tmp_path / "DATASETS.md").read_text()
    assert "CHIRPS v2.0 monthly" in t and "ERA5-Land soil moisture" in t and "Limitations" in t
    assert "Machine-learning forecasts" in (tmp_path / "METHODOLOGY.md").read_text()


def test_compare_products_uses_identical_station_months():
    da = _grid(); other = da * 1.5
    lat, lon = -16.1, 34.6
    sat = da.sel(y=lat, x=lon, method="nearest").to_series()
    st = pd.DataFrame(dict(station="A", month=sat.index, lat=lat, lon=lon, obs_mm=sat.values))
    drop = other.copy(); drop.loc[dict(time=drop.time[:6])] = np.nan                         # second product misses six months
    res, rows = sv.compare_products(st, {"P1": da, "P2": drop})
    assert len(rows) == 18 and abs(res.loc["rel_bias_pct", "P1"]) < 1e-9 and abs(res.loc["rel_bias_pct", "P2"] - 50) < 1e-6
