"""Logic around the Earth Engine calls is tested with a stand-in 'ee' (MagicMock) and canned results; the real service is not contacted."""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from datetime import date
from unittest.mock import MagicMock
import pandas as pd
from modules import sar_flood as sf


def _p(**kw):
    base = dict(event_start="2026-02-01", event_end="2026-02-12", ref_start="2025-06-01", ref_end="2025-09-30")
    base.update(kw); return sf.FloodParams(**base)


def test_validation_rules():
    assert _p().validate() == []
    assert any("before the event" in e for e in _p(ref_end="2026-02-05").validate())
    assert any("longer than 31" in e for e in _p(event_end="2026-04-01").validate())
    assert any("at least" in e for e in _p(ref_start="2025-09-20").validate())
    assert any("Change threshold" in e for e in _p(diff_db=1.0).validate())
    assert any("Water threshold" in e for e in _p(water_db=-5).validate())
    assert _p(event_start="bad").validate() == ["Dates must be YYYY-MM-DD."]


def test_default_reference_window_is_previous_dry_season():
    assert sf.default_reference_window(date(2026, 2, 10)) == ("2025-06-01", "2025-09-30")
    assert sf.default_reference_window(date(2025, 11, 5)) == ("2025-06-01", "2025-09-30")
    assert sf.default_reference_window(date(2026, 1, 20)) == ("2025-06-01", "2025-09-30")


def test_windows_and_sensitivity_grid():
    w = sf.make_windows(date(2026, 1, 1), date(2026, 3, 1), 12, 12)
    assert w[0] == ("2026-01-01", "2026-01-12") and w[1][0] == "2026-01-13" and len(w) == 5 and w[-1][1] <= "2026-03-01"
    assert len(sf.make_windows(date(2020, 1, 1), date(2026, 1, 1), 1, 1)) == 25               # capped
    g = sf.sensitivity_grid(_p())
    assert len(g) == 9 and len({(x.diff_db, x.water_db) for x in g}) == 9 and all(x.event_start == "2026-02-01" for x in g)


def test_choose_pass_needs_both_windows():
    mk = lambda *p: pd.DataFrame(dict(pass_=list(p)))
    assert sf.choose_pass(mk("DESCENDING", "DESCENDING", "ASCENDING"), mk("DESCENDING", "ASCENDING", "ASCENDING")) in ("DESCENDING", "ASCENDING")
    assert sf.choose_pass(mk("DESCENDING"), mk("ASCENDING")) is None
    assert sf.choose_pass(mk("ASCENDING", "ASCENDING", "DESCENDING"), mk("ASCENDING", "ASCENDING")) == "ASCENDING"


def test_acquisitions_table_from_canned_results():
    ee = MagicMock()
    def fake(obj, key):
        k, pas = key
        return {"times": [1769904000000, 1770249600000], "orbits": [14, 14], "ids": ["S1A_x", "S1A_y"]}[k] if pas == "DESCENDING" else []
    a = sf.acquisitions(ee, MagicMock(), "2026-02-01", "2026-02-12", fetch=fake)
    assert list(a.pass_.unique()) == ["DESCENDING"] and len(a) == 2 and a["date"].is_monotonic_increasing


def test_build_flood_assembles_pipeline_without_error():
    ee = MagicMock(); imgs = sf.build_flood(ee, MagicMock(), _p())
    assert {"before", "after", "diff", "valid", "flood", "preexisting", "permanent"} <= set(imgs)
    # the collections were filtered for the right pass, window and polarisation
    flt = [c.args for c in ee.Filter.eq.call_args_list] + [c.args for c in ee.Filter.listContains.call_args_list]
    assert ("orbitProperties_pass", "DESCENDING") in flt and ("transmitterReceiverPolarisation", "VV") in flt and ("instrumentMode", "IW") in flt
    dates = [c.args for c in ee.ImageCollection.return_value.filterBounds.return_value.filterDate.call_args_list]
    assert ("2025-06-01", "2025-10-01") in dates and ("2026-02-01", "2026-02-13") in dates          # end date is made exclusive


def test_compute_stats_arithmetic_from_canned_results():
    ee = MagicMock(); imgs = sf.build_flood(ee, MagicMock(), _p())
    def fake(obj, key):
        if key[0] == "pop_year": return 2020
        v = dict(area=1000e6, flood=50e6, cov=800e6, crop=10e6, built=1e6, pop=12345.0)[key[0]]
        return {"x": v}
    t = sf.compute_stats(ee, imgs, {"A": MagicMock()}, _p(), fetch=fake)
    r = t.loc["A"]
    assert r["Area (km²)"] == 1000 and r["Flooded area (km²)"] == 50 and abs(r["Observed by S1 (% of area)"] - 80) < 1e-9
    assert abs(r["Flooded (% of observed area)"] - 50 / 800 * 100) < 1e-9 and r["Flooded cropland (km²)"] == 10
    assert r["Population in flooded cells (WorldPop 2020)"] == 12345.0


def test_run_record_contains_parameters_and_images():
    ref = pd.DataFrame(dict(pass_=["DESCENDING", "ASCENDING"], image=["r1", "r2"])); evt = pd.DataFrame(dict(pass_=["DESCENDING"], image=["e1"]))
    rec = json.loads(sf.run_record(_p(), ref, evt, {"note2": "x"}))
    assert rec["reference_images"] == ["r1"] and rec["event_images"] == ["e1"] and rec["parameters"]["diff_db"] == -3.0 and "Not a modelled" in rec["note"] and rec["note2"] == "x"


def test_quick_area_from_canned_results():
    ee = MagicMock(); imgs = sf.build_flood(ee, MagicMock(), _p())
    fake = lambda obj, key: {"x": dict(area=400e6, flood=20e6, cov=300e6)[key[0]]}
    t = sf.quick_area(ee, imgs, {"A": MagicMock(), "B": MagicMock()}, 60, fetch=fake)
    assert t.loc["A", "Flooded area (km²)"] == 20 and abs(t.loc["B", "Observed by S1 (% of area)"] - 75) < 1e-9
