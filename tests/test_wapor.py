import sys, pathlib, calendar
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from unittest.mock import MagicMock
import numpy as np, pandas as pd, xarray as xr
import config
from modules import wapor, wapor_analysis as wa


def test_dekad_lengths_cover_each_month_exactly():
    for y in (2020, 2021):
        for m in range(1, 13):
            L = [wapor.dekad_length(pd.Timestamp(y, m, d)) for d in (1, 11, 21)]
            assert sum(L) == calendar.monthrange(y, m)[1] and L[:2] == [10, 10] and 8 <= L[2] <= 11
    try:
        wapor.dekad_length("2020-03-05"); assert False
    except ValueError as e:
        assert "dekad start" in str(e)


def test_monthly_totals_are_rate_times_days_and_incomplete_months_dropped():
    rows = []
    for m in (1, 2, 3):
        for d in (1, 11, 21):
            if (m, d) == (3, 21): continue                                 # March is missing its third dekad
            rows.append(dict(aoi="A", date=pd.Timestamp(2021, m, d), et=3.0))
    out = wapor.monthly_from_dekads(pd.DataFrame(rows), "et", by="aoi")
    assert list(out["month"].dt.month) == [1, 2] and np.allclose(out["et"], [3.0 * 31, 3.0 * 28])


def test_carbon_water_productivity_units_and_guard():
    # 1200 g C/m2 with 1000 mm ET -> 1.2 kg C per m3
    assert abs(float(wapor.carbon_water_productivity(1200.0, 1000.0)) - 1.2) < 1e-12
    assert np.isnan(float(wapor.carbon_water_productivity(10.0, 5.0)))      # ET too small to be meaningful


def _grid_stack(T=96, scale=1.0, noise=3.0, seed=0, start="2018-01-01", ny=4, nx=4):
    rng = np.random.default_rng(seed); idx = pd.date_range(start, periods=T, freq="MS")
    base = (80 + 40 * np.sin(2 * np.pi * (idx.month.values - 3) / 12))[:, None, None]
    core = rng.normal(0, 6, (T, ny, nx))
    mk = lambda v: xr.DataArray(v, dims=("time", "y", "x"), coords=dict(time=idx, y=np.arange(ny)[::-1], x=np.arange(nx)))
    return mk, base + core, idx


def test_relative_et_and_productivity_maps():
    mk, core, idx = _grid_stack()
    et, ret = mk(core * 0.6), mk(core * 1.0 + 40)
    rel = wa.relative_et(et, ret)
    assert float(rel.min()) > 0 and rel.attrs["units"] == "ratio"
    npp = mk(np.abs(core) * 0.8)
    pm = wa.productivity_maps(et, npp, 11, 4)
    assert set(pm) == {"et", "npp", "cwp"} and pm["cwp"].shape == pm["et"].shape and np.nanmax(pm["cwp"].values) < 5
    masks = {"Chikwawa": np.ones((4, 4), bool), "Nsanje": np.ones((4, 4), bool)}
    dp = wa.district_productivity(pm, masks)
    assert {"ET_mm", "NPP_g_m2", "CWP_kgC_m3"} <= set(dp.columns) and len(dp) == 2 * pm["et"].sizes["year"]


def test_pair_tables_and_recommendations():
    mk, core, _ = _grid_stack(seed=1)
    w, other = mk(core), mk(core * 1.3)                                    # other is 30% higher, same variability
    m = {"Lower Shire": np.ones((4, 4), bool)}
    t = wa.pair_tables(w, {"MOD16": other}, m, ("Lower Shire",))
    r = t["MOD16"].loc["Lower Shire"]
    assert abs(r["Relative bias (%)"] - (1 / 1.3 - 1) * 100) < 1e-6 and r["r (anomalies)"] > 0.99 and "Mean MOD16 (mm/mo)" in t["MOD16"].columns
    txt = " ".join(wa.recommendations(t, "Lower Shire"))
    assert "-23%" in txt and "moderate agreement" in txt


def test_aoi_monthly_anomalies_and_season_productivity():
    rows = []
    for y in range(2018, 2025):
        for m in range(1, 13):
            for d in (1, 11, 21):
                rows.append(dict(aoi="F1", date=pd.Timestamp(y, m, d), et=2.0 + 0.5 * np.sin(m) + 0.05 * (y - 2018), ret=5.0, npp=1.5))
    dek = pd.DataFrame(rows)
    m = wa.aoi_monthly(dek)
    assert len(m) == 7 * 12 and abs(m.loc[0, "et"] - dek[dek.date.dt.to_period("M") == "2018-01"]["et"].mean() * 31) < 1e-9
    assert (m["relative_et"] < 1).all()
    z = wa.aoi_anomalies(m, ["et"], (2018, 2023))
    assert abs(z[(z.month.dt.month == 6) & (z.month.dt.year <= 2023)]["et_z"].mean()) < 1e-9
    sp = wa.aoi_season_productivity(m, 11, 4)
    assert "cwp_kgC_m3" in sp.columns and (sp["season_start_year"] >= 2018).all() and sp["cwp_kgC_m3"].notna().all()


def test_fetch_wapor_with_stand_in_ee_and_dekad_guard(tmp_path, monkeypatch):
    import sys
    import modules.gee_connection as gc
    monkeypatch.setitem(config.WAPOR_CACHE, "v2", tmp_path / "v2")
    fake_ee = MagicMock()
    ok_times = [int(pd.Timestamp(d, tz="UTC").timestamp() * 1000) for d in ("2009-01-01", "2009-01-11", "2009-01-21")]
    fake_ee.ImageCollection.return_value.limit.return_value.aggregate_array.return_value.getInfo.return_value = ok_times
    fake_ee.ImageCollection.return_value.aggregate_max.return_value.getInfo.return_value = int(pd.Timestamp("2009-03-25", tz="UTC").timestamp() * 1000)
    monkeypatch.setitem(sys.modules, "ee", fake_ee); monkeypatch.setattr(gc, "init_ee", lambda project=None: (True, "stand-in"))
    ny, nx = 3, 4
    target = xr.DataArray(np.zeros((1, ny, nx)), dims=("time", "y", "x"), coords=dict(time=[pd.Timestamp("2016-01-01")], y=[-16.0, -16.05, -16.1], x=[34.5, 34.55, 34.6, 34.65]),
                          attrs=dict(transform=(0.05, 0, 34.475, 0, -0.05, -15.975)))
    def fake_sample(img, bounds):
        return {f"m{m:02d}_{t}": np.full((ny, nx), v).tolist() for m in range(1, 13) for t, v in (("et", 60.0), ("npp", 90.0))}
    monkeypatch.setattr(gc, "sample_rectangle", fake_sample)
    r = wapor.fetch_wapor(target, "v2")
    assert r["failed"] == [] and 2009 in r["ok"]
    d = np.load(tmp_path / "v2" / "2009.npz")
    assert list(d["months"]) == ["2009-01", "2009-02", "2009-03"] and set(d.files) >= {"et", "npp"}
    et = wapor.load_wapor("et", "v2", target); npp = wapor.load_wapor("npp", "v2", target)
    assert et.attrs["units"] == "mm/month" and npp.attrs["units"] == "g/m2/month" and float(et.mean()) == 60.0
    assert wapor.load_wapor("ret", "v2", target) is None                                        # v2 has no reference-ET collection
    bad = [int(pd.Timestamp(d, tz="UTC").timestamp() * 1000) for d in ("2009-01-03", "2009-01-13")]
    fake_ee.ImageCollection.return_value.limit.return_value.aggregate_array.return_value.getInfo.return_value = bad
    try:
        wapor.fetch_wapor(target, "v2"); assert False
    except RuntimeError as e:
        assert "Unexpected dekad start" in str(e)


def test_aoi_dekads_parses_canned_features():
    ee = MagicMock()
    def fake(o, k):
        tag, y = k
        ts = int(pd.Timestamp("2022-01-11", tz="UTC").timestamp() * 1000)
        return {"features": [{"properties": dict(aoi="A", ts=ts, **{tag: {"et": 3.2, "ret": 5.0}[tag]})}]} if y == 2022 else {"features": []}
    df = wapor.aoi_dekads(ee, {"A": MagicMock()}, "v3", "2022-01-01", "2022-03-31", fetch=fake)
    assert list(df.columns) == ["aoi", "date", "et", "ret"] and df.loc[0, "et"] == 3.2 and df.loc[0, "ret"] == 5.0 and df.loc[0, "date"] == pd.Timestamp("2022-01-11")
