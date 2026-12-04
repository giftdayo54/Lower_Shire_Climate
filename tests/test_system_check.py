import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from unittest.mock import MagicMock
import pandas as pd
import config
from modules import system_check as sc


def _spec(**kw):
    d = dict(label="X", id="A/B", bands=["b1"], props=["p1"], single=False, fix="config.X"); d.update(kw); return d


def _fake(bands=("b1", "b2"), props=("p1",), n=5):
    def f(obj, key):
        k = key[0]
        return {"size": n, "bands": list(bands), "props": list(props), "tmin": 1_500_000_000_000, "tmax": 1_700_000_000_000}[k]
    return f


def test_collection_check_pass_and_failure_modes():
    ee = MagicMock()
    ok = sc.check_collection(ee, _spec(), _fake())
    assert ok.status == sc.PASS and "2017" in ok.detail and "5" in ok.detail
    assert sc.check_collection(ee, _spec(bands=["missing"]), _fake()).status == sc.FAIL
    bad = sc.check_collection(ee, _spec(props=["nope"]), _fake())
    assert bad.status == sc.FAIL and "nope" in bad.detail and "config.X" in bad.fix
    assert "empty" in sc.check_collection(ee, _spec(), _fake(n=0)).detail

    def boom(obj, key): raise RuntimeError("Collection.load: Collection asset 'A/B' not found")
    r = sc.check_collection(ee, _spec(), boom)
    assert r.status == sc.FAIL and "not found" in r.detail and "config.X" in r.fix
    single = sc.check_collection(ee, _spec(single=True, props=[]), lambda o, k: ["b1"])
    assert single.status == sc.PASS


def test_every_configured_asset_is_checked():
    ids = {s["id"] for s in sc._collections()}
    expected = {config.ERA5_COLLECTION, config.MODIS_NDVI, config.MODIS_LST, config.MOD16_COLLECTION, config.CHIRPS_DAILY_EE, config.IMERG_MONTHLY, config.IMERG_HALFHOURLY, config.SMAP_L4,
                config.S2_COLLECTION, config.S1_COLLECTION, config.DEM_COLLECTION, config.LANDCOVER_COLLECTION, config.WORLDPOP_COLLECTION, config.GSW_IMAGE,
                config.WAPOR["v3"]["aeti"], config.WAPOR["v3"]["ret"], config.WAPOR["v2"]["aeti"], config.WAPOR["v2"]["npp"]}
    assert expected <= ids
    assert all(s["bands"] for s in sc._collections())                      # every asset has at least one band the code relies on


def test_network_checks_with_stand_in_http():
    class R:
        def __init__(self, code, text=""): self.status_code, self.text = code, text
    enso = "1950 2024\n" + "\n".join(f"{y} " + " ".join(["0.1"] * 12) for y in range(1950, 1975))
    def get(url, headers=None, timeout=30):
        if "chc" in url or "CHIRPS" in url: return R(206)
        if "geoboundaries" in url: return R(200)
        return R(200, enso)
    out = sc.check_network(get)
    assert [c.status for c in out] == [sc.PASS, sc.PASS, sc.PASS]
    def down(url, headers=None, timeout=30): raise ConnectionError("offline")
    out = sc.check_network(down)
    assert out[0].status == sc.FAIL and out[1].status == sc.WARN and out[2].status == sc.WARN and "config.CHIRPS_MONTHLY_COG" in out[0].fix


def test_packages_local_and_summary(tmp_path, monkeypatch):
    pk = sc.check_packages()
    assert all(c.status == sc.PASS for c in pk if c.name in ("numpy", "pandas", "xarray")) and {c.name for c in pk} >= {"rasterio", "streamlit", "reportlab"}
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "c"); monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "p"); monkeypatch.setattr(config, "BOUNDARY_DIR", tmp_path / "b")
    (tmp_path / "b").mkdir()
    feat = lambda n, b: {"type": "Feature", "properties": {"shapeName": n}, "geometry": {"type": "Polygon", "coordinates": [[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]], [b[0], b[1]]]]}}
    (tmp_path / "b" / f"geoBoundaries_{config.STUDY_ISO3}_{config.BOUNDARY_LEVEL}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [feat("Chikwawa", (34.5, -16.5, 35, -15.9)), feat("Nsanje", (34.6, -17.2, 35.4, -16.5))]}))
    loc = sc.check_local()
    assert all(c.status == sc.PASS for c in loc), [(c.name, c.detail) for c in loc if c.status != sc.PASS]
    allc = sc.run_checks(include_network=False, include_ee=False)
    s = sc.summary(allc)
    assert s[sc.FAIL] == 0 and s[sc.SKIP] == 1
    j = json.loads(sc.to_json(allc)); assert j["app_version"] == config.VERSION and len(j["checks"]) == len(allc)


def test_cli_writes_report_and_exit_code(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "c"); monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "p"); monkeypatch.setattr(config, "BOUNDARY_DIR", tmp_path / "b")
    (tmp_path / "b").mkdir()
    feat = lambda n, b: {"type": "Feature", "properties": {"shapeName": n}, "geometry": {"type": "Polygon", "coordinates": [[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]], [b[0], b[1]]]]}}
    (tmp_path / "b" / f"geoBoundaries_{config.STUDY_ISO3}_{config.BOUNDARY_LEVEL}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [feat("Chikwawa", (34.5, -16.5, 35, -15.9)), feat("Nsanje", (34.6, -17.2, 35.4, -16.5))]}))
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
    import check_setup
    out = tmp_path / "r.json"
    code = check_setup.main(["--no-network", "--no-ee", "--json", str(out)])
    assert code == 0 and out.exists() and "Passed" not in capsys.readouterr().out
