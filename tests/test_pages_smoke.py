"""End-to-end smoke test: every page must execute on a synthetic cache (slow: pytest -m slow)."""
import os, sys, pathlib
import pytest
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
st_testing = pytest.importorskip("streamlit.testing.v1")
pytest.importorskip("geopandas"); pytest.importorskip("rasterio"); pytest.importorskip("streamlit_folium")

PAGES = ["app.py"] + sorted(f"pages/{p}" for p in os.listdir(ROOT / "pages") if p[0].isdigit())


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    import config, streamlit as st, synthetic
    tmp = tmp_path_factory.mktemp("lsci")
    saved_wapor = dict(config.WAPOR_CACHE)
    saved = {k: getattr(config, k) for k in ("BOUNDARY_DIR", "CACHE_DIR", "PROCESSED_DIR", "ERA5_CACHE", "SOIL_CACHE", "VEG_CACHE", "DAILY_CACHE", "T2M_CACHE", "ENSO_CACHE", "STATIC_CACHE", "MOD16_CACHE", "IMERG_MONTHLY_CACHE", "IMERG_DAILY_CACHE", "SMAP_CACHE", "ERA5_PRECIP_CACHE")}
    config.BOUNDARY_DIR, config.CACHE_DIR, config.PROCESSED_DIR = tmp / "b", tmp / "c", tmp / "p"
    config.ERA5_CACHE, config.SOIL_CACHE, config.VEG_CACHE = tmp / "c" / "era5", tmp / "c" / "soil", tmp / "c" / "veg"
    config.DAILY_CACHE, config.T2M_CACHE, config.ENSO_CACHE = tmp / "c" / "daily", tmp / "c" / "t2m", tmp / "c" / "nino.csv"
    config.STATIC_CACHE = tmp / "c" / "static.npz"; config.MOD16_CACHE = tmp / "c" / "mod16"; config.IMERG_MONTHLY_CACHE = tmp / "c" / "im_m"; config.IMERG_DAILY_CACHE = tmp / "c" / "im_d"; config.SMAP_CACHE = tmp / "c" / "smap"; config.ERA5_PRECIP_CACHE = tmp / "c" / "e5p"
    config.WAPOR_CACHE["v3"], config.WAPOR_CACHE["v2"] = tmp / "c" / "wv3", tmp / "c" / "wv2"
    synthetic.build(config); st.cache_data.clear(); st.cache_resource.clear()
    yield config
    for k, v in saved.items(): setattr(config, k, v)
    config.WAPOR_CACHE.update(saved_wapor)
    st.cache_data.clear(); st.cache_resource.clear()


@pytest.mark.slow
@pytest.mark.parametrize("page", PAGES)
def test_page_runs_without_exception(env, page):
    from streamlit.testing.v1 import AppTest
    os.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / page), default_timeout=600).run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.slow
def test_sar_flood_page_flow_with_stand_in_ee(env, monkeypatch):
    """Exercises the page's state flow with a stand-in 'ee' and canned results (Earth Engine itself is not contacted)."""
    from unittest.mock import MagicMock
    import pandas as pd
    from streamlit.testing.v1 import AppTest
    import modules.gee_connection as gc, modules.sar_flood as sf
    fake_ee = MagicMock()
    fake_ee.ImageCollection.return_value.filterBounds.return_value.filter.return_value.aggregate_max.return_value.getInfo.return_value = 1769904000000
    monkeypatch.setitem(sys.modules, "ee", fake_ee)
    monkeypatch.setattr(gc, "init_ee", lambda project=None: (True, "stand-in Earth Engine"))

    def acq(ee, region, start, end, pol="VV", fetch=None):
        return pd.DataFrame(dict(date=pd.to_datetime([start, end]), pass_=["DESCENDING", "DESCENDING"], relative_orbit=[14, 14], image=[f"img_{start}", f"img_{end}"]))
    monkeypatch.setattr(sf, "acquisitions", acq)
    monkeypatch.setattr(sf, "compute_stats", lambda ee, imgs, geoms, p, fetch=None: pd.DataFrame({
        "Area (km²)": [3000.0, 1500.0, 1500.0], "Observed by S1 (% of area)": [95.0, 100.0, 80.0], "Flooded area (km²)": [40.0, 10.0, 30.0],
        "Flooded (% of observed area)": [1.4, 0.7, 2.5], "Flooded cropland (km²)": [5.0, 1.0, 4.0], "Flooded built-up (km²)": [0.5, 0.1, 0.4],
        "Population in flooded cells (WorldPop 2020)": [1200.0, 300.0, 900.0]}, index=["Lower Shire", "Chikwawa", "Nsanje"]))
    from types import SimpleNamespace

    class FakeImg:                                   # behaves like an ee.Image for the calls the page makes
        def unmask(self, *a): return self
        def selfMask(self): return self
        def toByte(self): return self
        def getMapId(self, vis=None): return {"tile_fetcher": SimpleNamespace(url_format="https://example.invalid/{z}/{x}/{y}")}
        def getDownloadURL(self, params): return "https://example.invalid/download.tif"
    monkeypatch.setattr(sf, "build_flood", lambda ee, region, p: {k: FakeImg() for k in ("before", "after", "diff", "valid", "flood", "preexisting", "permanent")} | {"proj": None})
    os.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "pages/15_sar_flood.py"), default_timeout=600).run()
    assert not at.exception, [e.value for e in at.exception]
    [b for b in at.button if b.label.startswith("List Sentinel-1")][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    [b for b in at.button if b.label == "Run flood detection"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Observed by S1" in str(df.value.columns) for df in at.dataframe)
    assert any("less than 90%" in w.value for w in at.warning)                     # Nsanje coverage warning shown
    assert any("Remotely sensed" in e.value for e in at.error)                      # labelling banner present


@pytest.mark.slow
def test_gridded_forecast_page_runs(env):
    from streamlit.testing.v1 import AppTest
    os.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "pages/16_gridded_forecast.py"), default_timeout=900).run()
    assert not at.exception
    [c for c in at.sidebar.checkbox if c.label.startswith("Use Niño")][0].set_value(False)         # offline: no ENSO download
    at.run(); [b for b in at.button if b.label.startswith("Run gridded")][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Cells with demonstrated skill" in m.label for m in at.metric)
    assert any("Model-generated" in w.value for w in at.warning)


@pytest.mark.slow
def test_sentinel2_page_flow_with_stand_in_ee(env, monkeypatch):
    """State flow of the Sentinel-2 page with a stand-in 'ee' and canned results (Earth Engine itself is not contacted)."""
    from unittest.mock import MagicMock
    from types import SimpleNamespace
    import numpy as np, pandas as pd
    from streamlit.testing.v1 import AppTest
    import modules.gee_connection as gc, modules.sentinel2 as s2
    monkeypatch.setitem(sys.modules, "ee", MagicMock())
    monkeypatch.setattr(gc, "init_ee", lambda project=None: (True, "stand-in Earth Engine"))

    class FakeImg:
        def getMapId(self, vis=None): return {"tile_fetcher": SimpleNamespace(url_format="https://example.invalid/{z}/{x}/{y}")}
    rng = np.random.default_rng(0); rows = []
    for a in ("Chikwawa", "Nsanje"):
        for d in pd.date_range("2019-01-01", "2024-12-31", freq="5D"):
            vf = rng.uniform(0, 1); nd = 0.5 + 0.2 * np.sin(2 * np.pi * d.month / 12) + rng.normal(0, 0.03)
            rows.append(dict(aoi=a, date=d, tile="36LXQ", ndvi=nd, evi=nd * 0.7, ndmi=nd * 0.4, valid_frac=vf, coverage=1.0))
    monkeypatch.setattr(s2, "aoi_timeseries", lambda ee, aois, p, fetch=None, progress=None: pd.DataFrame(rows))
    monkeypatch.setattr(s2, "true_color", lambda *a, **k: FakeImg()); monkeypatch.setattr(s2, "month_composite", lambda *a, **k: MagicMock(select=lambda x: FakeImg()))
    monkeypatch.setattr(s2, "anomaly_image", lambda *a, **k: FakeImg())
    monkeypatch.setattr(s2, "district_month_stats", lambda *a, **k: pd.DataFrame({"ndvi": [0.5, 0.6], "evi": [0.3, 0.4], "ndmi": [0.1, 0.2]}, index=["Chikwawa", "Nsanje"]))
    os.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "pages/19_sentinel2.py"), default_timeout=600).run()
    assert not at.exception, [e.value for e in at.exception]
    [b for b in at.button if b.label.startswith("Retrieve Sentinel-2")][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("accepted" in m.value for m in at.markdown)
    [b for b in at.button if b.label == "Show map"][0].click().run()
    [b for b in at.button if b.label.startswith("District means")][0].click().run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.slow
def test_saved_analyses_flow_into_the_report(env):
    from streamlit.testing.v1 import AppTest
    import config
    os.chdir(ROOT)
    for p in ("17_pet_crosscheck", "18_imerg_crosscheck", "20_smap"):
        at = AppTest.from_file(str(ROOT / f"pages/{p}.py"), default_timeout=900).run()
        assert not at.exception, (p, [e.value for e in at.exception])
    names = {f.stem for f in config.PROCESSED_DIR.glob("summary_*.json")}
    assert {"summary_pet_crosscheck", "summary_imerg_crosscheck", "summary_smap_crosscheck"} <= names, names
    at = AppTest.from_file(str(ROOT / "pages/12_reports.py"), default_timeout=900).run()
    assert not at.exception and len([c for c in at.checkbox if c.key and c.key.startswith("sum_")]) >= 3
    [b for b in at.button if b.label.startswith("Generate")][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    heads = [s["heading"] for s in at.session_state["report"]["sections"]]
    assert any("Rainfall cross-check" in h for h in heads) and any("PET and ET cross-check" in h for h in heads) and any("Soil-moisture cross-check" in h for h in heads)
    assert heads[-1].endswith("Limitations")


@pytest.mark.slow
def test_wapor_page_versions_and_aoi_flow(env, monkeypatch):
    from unittest.mock import MagicMock
    import numpy as np, pandas as pd
    from streamlit.testing.v1 import AppTest
    import modules.gee_connection as gc, modules.wapor as wp
    monkeypatch.setitem(sys.modules, "ee", MagicMock()); monkeypatch.setattr(gc, "init_ee", lambda project=None: (True, "stand-in Earth Engine"))
    rows = []
    for a in ("Chikwawa", "Nsanje"):
        for d in pd.date_range("2022-01-01", "2023-12-31", freq="D"):
            if d.day in (1, 11, 21): rows.append(dict(aoi=a, date=d, et=2.5 + 0.5 * np.sin(d.month), ret=5.0))
    monkeypatch.setattr(wp, "aoi_dekads", lambda ee, aois, ver, start, end, scale=250, fetch=None, progress=None: pd.DataFrame(rows))
    os.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "pages/21_wapor.py"), default_timeout=900).run()
    assert not at.exception, [e.value for e in at.exception]
    ver = [r for r in at.sidebar.radio if r.label == "WaPOR version"][0]
    assert len(ver.options) == 2 and "v3" in ver.options[0] and "v2" in ver.options[1]
    for v in ("v2", "v3"):
        at.sidebar.radio[[r.label for r in at.sidebar.radio].index("WaPOR version")].set_value(v).run()
        assert not at.exception, (v, [e.value for e in at.exception])
    [b for b in at.button if b.label == "Retrieve dekadal series"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Season totals" in s.value for s in at.subheader)
    import config
    assert (config.PROCESSED_DIR / "summary_wapor.json").exists()


@pytest.mark.slow
def test_system_check_page_runs_checks(env, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import modules.system_check as sc

    class R:
        def __init__(self, code, text=""): self.status_code, self.text = code, text
    monkeypatch.setattr(sc, "_default_get", lambda url, headers=None, timeout=30: R(206) if "chirps" in url.lower() else R(503))
    os.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "pages/22_system_check.py"), default_timeout=300).run()
    assert not at.exception
    [b for b in at.button if b.label.startswith("Run local")][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    labels = {m.label: m.value for m in at.metric}
    assert int(labels["Passed"]) > 10 and int(labels["Failed"]) == 0 and int(labels["Warnings"]) >= 1          # network sources unavailable -> warnings, not failures


@pytest.mark.slow
def test_era5_rainfall_page_and_layers(env):
    from streamlit.testing.v1 import AppTest
    import config
    os.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "pages/23_era5_rainfall.py"), default_timeout=900).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("negative" in c.value for c in at.caption)                                   # the clipped-negatives note is shown, not hidden
    assert (config.PROCESSED_DIR / "summary_rainfall_products.json").exists()
    at = AppTest.from_file(str(ROOT / "pages/10_spatial_analysis.py"), default_timeout=900).run()
    opts = [x for x in at.sidebar.selectbox if x.label == "Layer"][0].options
    assert "ERA5-Land rainfall (mm/month)" in opts and "ERA5-Land rainfall anomaly (mm)" in opts
    for o in ("ERA5-Land rainfall (mm/month)", "ERA5-Land rainfall anomaly (mm)"):
        at.sidebar.selectbox[0].set_value(o).run(); assert not at.exception, (o, [e.value for e in at.exception])
