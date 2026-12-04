"""Python-side processing is tested on synthetic tables; Earth Engine calls use a stand-in 'ee' with canned results."""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from unittest.mock import MagicMock
import numpy as np, pandas as pd
import config
from modules import sentinel2 as s2


def _p(**kw):
    b = dict(start="2019-01-01", end="2020-12-31"); b.update(kw); return s2.S2Params(**b)


def test_param_validation():
    assert _p().validate() == []
    assert any("Start must be before" in e for e in _p(start="2021-01-01", end="2020-01-01").validate())
    assert any("begins in 2017" in e for e in _p(start="2015-01-01").validate())
    assert any("Scale" in e for e in _p(scale_m=5).validate())
    assert s2.S2Params(start="x", end="y").validate() == ["Dates must be YYYY-MM-DD."]


def _acq(seed=0, years=range(2019, 2025)):
    rng = np.random.default_rng(seed); rows = []
    for y in years:
        for d in pd.date_range(f"{y}-01-01", f"{y}-12-31", freq="5D"):
            wet = d.month in (12, 1, 2, 3)
            vf = rng.uniform(0.0, 0.5) if wet else rng.uniform(0.6, 1.0)
            ndvi = 0.45 + 0.25 * np.sin(2 * np.pi * (d.month - 2) / 12) + rng.normal(0, 0.03)
            rows.append(dict(aoi="A", date=d, tile="36LXQ", ndvi=ndvi, evi=ndvi * 0.7, ndmi=ndvi * 0.4, valid_frac=vf, coverage=1.0 if rng.random() > 0.05 else 0.5))
    return pd.DataFrame(rows)


def test_clean_cloud_report_and_monthly_composite():
    d = s2.clean(_acq(), _p())
    assert d["accepted"].sum() < len(d) and (d.loc[d["accepted"], "valid_frac"] >= 0.5).all() and (d.loc[d["accepted"], "coverage"] >= 0.8).all()
    rep = s2.cloud_report(d)
    assert rep.loc[1, "accepted_pct"] < rep.loc[7, "accepted_pct"]                 # wet-season months lose more acquisitions
    m = s2.monthly(d)
    assert (m["n_acq"] >= 1).all() and m["month"].dt.day.eq(1).all()
    bad = d.copy(); bad.loc[:, "accepted"] = False
    assert len(s2.monthly(bad)) == 0                                               # nothing is invented when everything is rejected


def test_anomalies_need_enough_baseline_and_are_standardised():
    m = s2.monthly(s2.clean(_acq(), _p()))
    z = s2.anomalies(m, (2019, 2023), min_years=3)
    base = z[(z["month"].dt.year <= 2023) & (z["month"].dt.month == 7)]["ndvi_z"].dropna()
    assert abs(base.mean()) < 1e-9 and abs(base.std(ddof=1) - 1) < 1e-9
    few = s2.anomalies(m, (2019, 2020), min_years=3)
    assert few["ndvi_z"].isna().all()


def test_compare_with_modis_recovers_known_relation():
    m = s2.monthly(s2.clean(_acq(seed=2), _p()))
    mod = m[m.aoi == "A"].set_index("month")["ndvi"] * 0.8 + 0.05 + np.random.default_rng(1).normal(0, 0.005, m[m.aoi == "A"].shape[0])
    r = s2.compare_with_modis(m, mod, "A")
    assert r["r"] > 0.99 and abs(r["slope"] - 1 / 0.8) < 0.1 and r["bias"] != 0
    assert s2.compare_with_modis(m.head(5), mod.head(5), "A") == dict(n=5)


def test_masked_indices_uses_configured_scl_classes():
    ee = MagicMock(); img = MagicMock()
    out = s2.masked_indices(ee, img)
    scl_calls = [c.args[0] for c in img.select.return_value.eq.call_args_list]
    assert scl_calls == config.S2_KEEP_SCL and out is not None


def test_aoi_timeseries_parses_canned_features():
    ee = MagicMock()
    def fake(obj, key):
        q = key[1]
        if q != "2019Q1": return {"features": []}
        ts = int(pd.Timestamp("2019-02-03", tz="UTC").timestamp() * 1000)
        return {"features": [{"properties": dict(aoi="A", ndvi=0.6, evi=0.4, ndmi=0.2, valid=0.9, ts=ts, tile="36LXQ", cov=1.0)},
                             {"properties": dict(aoi="B", ndvi=None, evi=None, ndmi=None, valid=0.0, ts=ts, tile="36LXQ", cov=0.7)}]}
    df = s2.aoi_timeseries(ee, {"A": MagicMock(), "B": MagicMock()}, _p(end="2019-06-30"), fetch=fake)
    assert list(df["aoi"]) == ["A", "B"] and df.loc[0, "date"] == pd.Timestamp("2019-02-03") and np.isnan(df.loc[1, "ndvi"])
    assert s2.clean(df, _p())["accepted"].tolist() == [True, False]


def test_district_stats_and_run_record():
    ee = MagicMock()
    t = s2.district_month_stats(ee, {"A": MagicMock()}, 2023, 3, fetch=lambda o, k: dict(ndvi=0.5, evi=0.3, ndmi=0.1))
    assert t.loc["A", "ndvi"] == 0.5
    rec = json.loads(s2.run_record(_p(), ["A", "B"]))
    assert rec["aois"] == ["A", "B"] and rec["keep_scl_classes"] == config.S2_KEEP_SCL and rec["parameters"]["min_valid_frac"] == 0.5
