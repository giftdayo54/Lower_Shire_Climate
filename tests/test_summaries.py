import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import config
from modules import summaries as sm, sar_flood as sf, gridded_forecast as gf, report_generation as rg


def test_roundtrip_and_change_detection(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    df = pd.DataFrame({"a": [1.5, np.nan], "b": ["x", "y"]}, index=["r1", "r2"])
    assert sm.save_summary("t1", "Title", "Lower Shire", dict(k=1, d=pd.Timestamp("2026-01-01")), ["point"], [("Cap", df)], banner="B") is True
    assert sm.save_summary("t1", "Title", "Lower Shire", dict(k=1, d=pd.Timestamp("2026-01-01")), ["point"], [("Cap", df)], banner="B") is False      # unchanged -> not rewritten
    assert sm.save_summary("t1", "Title", "Lower Shire", dict(k=2), ["point"], [("Cap", df)], banner="B") is True                                      # changed
    d = sm.load_summaries(["t1"])[0]
    t = sm.table_to_df(d["tables"][0])
    assert d["banner"] == "B" and d["params"]["k"] == 2 and t.loc["r1", "a"] == 1.5 and pd.isna(t.loc["r2", "a"]) and "generated" in d
    assert sm.load_summaries(["nope"]) == [] and len(sm.load_summaries()) == 1


def test_flood_key_points_only_state_computed_numbers():
    stats = pd.DataFrame({"Observed by S1 (% of area)": [95.0, 70.0], "Flooded area (km²)": [40.0, 25.0], "Flooded (% of observed area)": [1.4, 4.2],
                          "Flooded cropland (km²)": [5.0, 3.0], "Flooded built-up (km²)": [0.5, 0.2], "Population in flooded cells (WorldPop 2020)": [1200.0, 800.0]}, index=["Chikwawa", "Nsanje"])
    p = sf.FloodParams("2026-02-01", "2026-02-12", "2025-06-01", "2025-09-30")
    kp = sf.key_points(stats, p)
    assert len(kp) == 3 and "40 km²" in kp[0] and "minimum" in kp[0] and "Nsanje" in kp[2] and "below 90%" in kp[2]


def test_gridded_key_points():
    R = dict(years=(2012, 2025), share_skillful=0.04, mean_skill=-0.01, issued=False, target_date=pd.Timestamp("2026-03-01"))
    kp = gf.key_points(R, "rain", 1, 1)
    assert "4%" in kp[0] and "No forecast map was issued" in kp[1]
    R2 = dict(R, share_skillful=0.4, issued=True, mean_skill=0.05)
    assert "March 2026" in gf.key_points(R2, "drought", 3, 3)[1] and "SPI-3" in gf.key_points(R2, "drought", 3, 3)[0]


def test_report_includes_only_chosen_summaries_with_labels(tmp_path, monkeypatch):
    from tests.test_stage9 import _ctx_and_geo
    from utils import report_builder as rb
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    ctx, gdf, masks = _ctx_and_geo()
    df = pd.DataFrame({"Flooded area (km²)": [12.0]}, index=["Lower Shire"])
    sm.save_summary("sar_flood", "Sentinel-1 flood extent (remotely sensed)", "Lower Shire", dict(scale_m=30), ["Lower Shire: 12 km² flooded."], [("Flood statistics", df)], banner="REMOTELY SENSED extent. Not a modelled or forecast flood map.")
    sm.save_summary("smap_crosscheck", "Soil-moisture cross-check", "Lower Shire", {}, ["ERA5-Land and SMAP agree."], [("t", df)])
    s_all, *_ = rb.assemble("Lower Shire", ctx, masks, gdf, [])
    heads = [s["heading"] for s in s_all]
    assert heads[-1].endswith("Limitations") and any("flood extent" in h for h in heads) and len(heads) == 12
    flood = next(s for s in s_all if "flood extent" in s["heading"])
    assert flood["paragraphs"][0].startswith("REMOTELY SENSED") and "Computed" in flood["paragraphs"][1]
    assert any(b.startswith("Sentinel-1 flood extent") and "12 km²" in b for b in s_all[0]["bullets"])
    lim = s_all[-1]["bullets"]; assert any("Sentinel-1 GRD" in b for b in lim) and any("NASA SMAP L4" in b for b in lim)
    s_one, *_ = rb.assemble("Lower Shire", ctx, masks, gdf, [], summaries=["smap_crosscheck"])
    assert len(s_one) == 11 and not any("flood extent" in s["heading"] for s in s_one)
    s_none, *_ = rb.assemble("Lower Shire", ctx, masks, gdf, [], summaries=[])
    assert len(s_none) == 10
    pdf = rg.build_pdf("T", "S", s_all, compress=False)
    assert pdf[:5] == b"%PDF-" and b"REMOTELY SENSED" in pdf
