"""Synthetic arrays verify export correctness only; nothing here is used by the app."""
import sys, pathlib, json, io
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, xarray as xr, geopandas as gpd
from shapely.geometry import box
from modules import mapping as mp, report_generation as rg
from utils import layers as L


def _da(T=420, ny=6, nx=5, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1991-01-01", periods=T, freq="MS")
    base = np.where(idx.month.isin([12, 1, 2, 3]), 170, 10)[:, None, None]
    return xr.DataArray(rng.gamma(4, base / 4, (T, ny, nx)), dims=("time", "y", "x"),
                        coords=dict(time=idx, y=np.linspace(-16.0, -16.25, ny), x=np.linspace(34.5, 34.7, nx)), name="P")


def test_geotiff_roundtrip_preserves_values_and_georeferencing():
    import rasterio
    from rasterio.io import MemoryFile
    d = _da().isel(time=5)
    b = mp.to_geotiff_bytes(d, "mm", "CHIRPS", "1991-06", "Rainfall")
    with MemoryFile(b) as mf, mf.open() as src:
        arr = src.read(1)
        assert src.crs.to_string() == "EPSG:4326" and src.tags()["units"] == "mm"
        assert np.allclose(arr, d.sortby("y", ascending=False).values, equal_nan=True)
        t = src.transform; x0, y0 = t.c + t.a * 0.5, t.f + t.e * 0.5     # centre of the NW pixel
        assert abs(x0 - float(d.x.min())) < 1e-6 and abs(y0 - float(d.y.max())) < 1e-6


def test_geojson_pixels_and_zonal():
    d = _da().isel(time=0); mask = np.zeros((6, 5), bool); mask[1:4, 1:3] = True
    gj = json.loads(mp.to_geojson_pixels(d, mask, "mm", "1991-01", "Rainfall"))
    assert len(gj["features"]) == 6 and all(f["geometry"]["type"] == "Polygon" for f in gj["features"])
    gdf = gpd.GeoDataFrame({"district": ["A"]}, geometry=[box(34.45, -16.3, 34.75, -15.95)], crs="EPSG:4326")
    z = json.loads(mp.zonal_geojson(d, gdf, {"A": mask}, "mm", "1991-01", "Rainfall"))
    assert abs(z["features"][0]["properties"]["mean"] - float(d.values[mask].mean())) < 1e-9


def test_png_and_gif_render():
    das = _da(); gdf = gpd.GeoDataFrame({"district": ["A"]}, geometry=[box(34.45, -16.3, 34.75, -15.95)], crs="EPSG:4326")
    png = mp.render_png(das.isel(time=0), gdf, "Rainfall", "mm", "CHIRPS", "1991-01")
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    gif = mp.make_gif([(das.isel(time=i), f"1991-{i+1:02d}") for i in range(3)], gdf, "Rainfall", "mm", "CHIRPS", "YlGnBu", None, None, False)
    assert gif[:6] in (b"GIF89a", b"GIF87a")


def test_layer_registry_requires_inputs_and_computes():
    P = _da(); ctx = {"P": P}
    av = L.available(ctx)
    assert "SPI-3" in av and "SPEI-3" not in av and "NDVI" not in av
    for n in ("Rainfall anomaly (mm)", "Rainfall deviation (%)", "SPI-3"):
        out = L.compute(n, ctx)
        assert out.shape == P.shape
    an = L.compute("Rainfall anomaly (mm)", ctx).sel(time=slice("1991", "2020"))
    assert abs(float(an.groupby("time.month").mean().mean())) < 1e-9          # anomalies average to zero over the baseline
    pet = P.copy(data=np.random.default_rng(1).normal(140, 10, P.shape)); ctx["pet"] = pet
    assert "SPEI-3" in L.available(ctx) and L.compute("SPEI-3", ctx).shape[1:] == P.shape[1:]


def test_auto_summary_only_states_computed_facts():
    assert rg.auto_summary({}) == ["No computed results were available to summarise."]
    s = rg.auto_summary(dict(area="Chikwawa", latest_month="Oct 2026", rain_mm=40.0, normal_mm=50.0, spi3=(-1.3, "Moderate drought")))
    txt = " ".join(s)
    assert "Chikwawa" in txt and "-20%" in txt and "SPI-3" in txt and "SPEI" not in txt and "soil" not in txt.lower()
    s = rg.auto_summary(dict(trends=[("Annual rainfall", "no statistically significant trend (consistent with natural variability)", 1.0, "mm"),
                                     ("Temperature", "statistically significant increasing trend over this record", 0.03, "°C")],
                             ml=[dict(task="rainfall", model="XGBoost", lead=1, skill=-0.04)]))
    t = " ".join(s)
    assert "Temperature" in t and "Annual rainfall:" not in t and "no validated rainfall model beat climatology".lower() in t.lower()


def test_pdf_builds_and_contains_sections():
    das = _da(); png = mp.render_png(das.isel(time=0), None, "Rain", "mm", "CHIRPS", "1991-01")
    pdf = rg.build_pdf("Test report", "Area", [dict(heading="Key findings", bullets=["alpha finding"], paragraphs=["Body text here."],
                       tables=[("Table 1", pd.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"]}))], images=[("Fig 1", png)])],
                       watermark="TEST WATERMARK", compress=False)
    assert pdf[:5] == b"%PDF-" and b"Key findings" in pdf and b"TEST WATERMARK" in pdf and b"alpha finding" in pdf


def _ctx_and_geo():
    from utils.geospatial import district_masks
    P = _da(T=36 * 12 - 4, ny=12, nx=10)
    P = P.assign_coords(y=np.linspace(-16.0, -16.55, 12), x=np.linspace(34.5, 34.95, 10))
    rng = np.random.default_rng(2)
    ctx = {"P": P, "pet": P.copy(data=rng.normal(140, 12, P.shape)), "t2m": P.copy(data=rng.normal(26, 1, P.shape) + 0.02 * np.arange(P.sizes["time"])[:, None, None] / 12),
           "sm": P.copy(data=rng.normal(0.25, 0.03, P.shape))}
    gdf = gpd.GeoDataFrame({"district": ["Chikwawa", "Nsanje"], "area_km2": [1000.0, 800.0]},
                           geometry=[box(34.47, -16.3, 34.97, -15.97), box(34.47, -16.57, 34.97, -16.3)], crs="EPSG:4326")
    tr = mp.grid_transform(P.isel(time=0))
    return ctx, gdf, district_masks(gdf, tr, (12, 10))


def test_report_assembly_end_to_end(tmp_path, monkeypatch):
    import config
    from utils import report_builder as rb
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    ctx, gdf, masks = _ctx_and_geo()
    sections, facts, tabs, df = rb.assemble("Lower Shire", ctx, masks, gdf, ["Rainfall (mm/month)", "SPI-3", "SPEI-3", "VHI"])
    heads = [s["heading"] for s in sections]
    assert heads[0] == "1. Key findings" and len(heads) == 10
    assert "spi3" in facts and "spei3" in facts and "sm_z" in facts and "vhi" not in facts        # VHI needs MODIS: not invented
    maps = next(s for s in sections if s["heading"] == "5. Maps")
    assert len(maps["images"]) == 3                                                               # VHI skipped, not faked
    assert "No machine-learning validation" in next(s for s in sections if s["heading"].startswith("9"))["paragraphs"][0]
    (tmp_path / "ml_rain_Lower_Shire_h1.json").write_text('{"task_label": "rainfall", "area": "Lower Shire", "lead": 1, "best": "XGBoost", "skill": -0.02, "metrics": {"Climatology": {"RMSE": 1.0}}}')
    sections2, facts2, _, _ = rb.assemble("Lower Shire", ctx, masks, gdf, [])
    assert any("beat climatology" in b for b in sections2[0]["bullets"])
    pdf = rg.build_pdf("T", "S", sections2, compress=False)
    assert pdf[:5] == b"%PDF-" and b"Model evaluation" in pdf


def test_validation_helpers():
    from modules import validation as vd
    ctx, gdf, masks = _ctx_and_geo()
    ok = vd.plausibility("P", ctx["P"], masks["Lower Shire"]); assert ok["status"] == "OK"
    bad = ctx["P"].copy(); bad.values[0, 0, 0] = 99999.0
    assert vd.plausibility("P", bad)["status"] == "CHECK UNITS"
    rep = vd.boundary_clipping_report(gdf.assign(area_km2=[2000.0, 1600.0]), masks, ctx["P"])
    assert set(rep.index) == {"Chikwawa", "Nsanje"} and (rep["ratio"] > 0).all()


def test_aggregate_sum_and_incomplete_range():
    ctx, _, _ = _ctx_and_geo()
    P = ctx["P"]; r, u = L.aggregate("Rainfall (mm/month)", ctx, P, "2000-11", "2001-04")
    assert u == "mm (total)" and np.allclose(r.values, P.sel(time=slice("2000-11", "2001-04")).sum("time").values)
    r2, _ = L.aggregate("NDVI", {**ctx, "ndvi": P}, P, "2000-11", "2001-04")
    assert np.allclose(r2.values, P.sel(time=slice("2000-11", "2001-04")).mean("time").values)
    assert not L.can_aggregate("SPI-3") and L.can_aggregate("VHI")


def test_aggregate_single_month_is_2d_for_string_and_timestamp():
    ctx, _, _ = _ctx_and_geo(); P = ctx["P"]
    for t in ("2000-03", pd.Timestamp("2000-03-01")):
        r, _ = L.aggregate("Rainfall (mm/month)", ctx, P, t)
        assert r.ndim == 2


def test_report_includes_exposure_only_when_static_layers_exist(tmp_path, monkeypatch):
    import config
    from utils import report_builder as rb
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    ctx, gdf, masks = _ctx_and_geo()
    s0, f0, t0, _ = rb.assemble("Lower Shire", ctx, masks, gdf, [])
    assert "exposure" not in f0 and not any("people" in b for b in s0[0]["bullets"])
    P = ctx["P"].isel(time=0); rng = np.random.default_rng(4)
    st = xr.Dataset(coords=dict(y=P.y, x=P.x)); st["pop"] = (("y", "x"), rng.integers(100, 5000, P.shape).astype(float))
    st["lc40"] = (("y", "x"), rng.uniform(0, 1, P.shape)); st.attrs["meta"] = dict(pop_year=2020)
    ctx["static"] = st
    s1, f1, t1, _ = rb.assemble("Lower Shire", ctx, masks, gdf, [])
    assert "exposure" in f1 and f1["exposure"]["pop"] <= float(st["pop"].values[masks["Lower Shire"]].sum()) + 1e-6
    assert any("people" in b and "WorldPop 2020" in b for b in s1[0]["bullets"])
    assert any("Population and cropland" in cap for cap, _ in next(s for s in s1 if s["heading"].startswith("8"))["tables"])


def test_every_layer_requirement_has_documented_provenance():
    from utils.helpers_prov import PROVENANCE
    keys = {k for spec in L.SPEC.values() for k in spec[6]}
    assert keys <= set(L.DATASET_FOR_KEY), keys - set(L.DATASET_FOR_KEY)
    assert all(v in PROVENANCE for v in L.DATASET_FOR_KEY.values()), [v for v in L.DATASET_FOR_KEY.values() if v not in PROVENANCE]


def test_layer_available_ignores_missing_variables():
    ctx = {"P": _da(), "wapor_et": _da()}                      # reference ET and NPP absent (e.g. WaPOR v2 without RET)
    av = L.available(ctx)
    assert "WaPOR ET (mm/month)" in av and "WaPOR relative ET (ET/RET)" not in av and "WaPOR NPP (g/m²/month)" not in av
    ctx["wapor_ret"] = None
    assert "WaPOR relative ET (ET/RET)" not in L.available(ctx)
