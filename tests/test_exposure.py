"""Synthetic arrays verify the exposure arithmetic only."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, xarray as xr
from modules import exposure as ex
import config


def _static(ny=4, nx=5, seed=0):
    rng = np.random.default_rng(seed)
    y = np.linspace(-16.0, -16.15, ny); x = np.linspace(34.5, 34.7, nx)
    ds = xr.Dataset(coords=dict(y=y, x=x))
    ds["pop"] = (("y", "x"), rng.integers(100, 5000, (ny, nx)).astype(float))
    fr = rng.dirichlet(np.ones(4), (ny, nx))                      # fractions over 4 classes sum to 1
    for c, k in zip((10, 40, 50, 80), range(4)):
        ds[f"lc{c}"] = (("y", "x"), fr[..., k])
    ds["elev_mean"] = (("y", "x"), rng.uniform(50, 500, (ny, nx)))
    ds["slope_mean"] = (("y", "x"), rng.uniform(0, 5, (ny, nx)))
    return ds


def _flag(static, T=6, p=0.4, seed=1):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2020-01-01", periods=T, freq="MS")
    f = (rng.random((T, static.sizes["y"], static.sizes["x"])) < p).astype(float)
    f[0, 0, 0] = np.nan
    return xr.DataArray(f, dims=("time", "y", "x"), coords=dict(time=t, y=static.y, x=static.x))


def test_cell_area_reasonable():
    s = _static(); a = ex.cell_area_km2(s["pop"])
    assert 28 < a.mean() < 32                                    # 0.05 deg ~ 5.5 x 5.5 km ~ 30 km2 at 16 S


def test_exposed_series_known_values_and_nodata_handling():
    s = _static(); mask = np.ones((4, 5), bool); fl = _flag(s)
    es = ex.exposed_series(fl, s["pop"].values, mask)
    m0 = np.isfinite(fl.values[0])
    exp0 = float((fl.values[0][m0] * s["pop"].values[m0]).sum()); cov0 = float(s["pop"].values[m0].sum())
    assert abs(es["exposed"].iloc[0] - exp0) < 1e-9 and abs(es["pct_exposed"].iloc[0] - exp0 / cov0 * 100) < 1e-9
    assert es["data_coverage_pct"].iloc[0] < 100 and abs(es["data_coverage_pct"].iloc[1] - 100) < 1e-9     # pixel (0,0) missing only in month 0


def test_frequency_map_and_min_valid():
    s = _static(); fl = _flag(s)
    fr = ex.frequency_map(fl, "2020-01", "2020-06", min_valid_frac=0.8)
    assert np.isclose(fr.values[1, 1], fl.values[:, 1, 1].mean() * 100)
    fr2 = ex.frequency_map(fl, "2020-01", "2020-06", min_valid_frac=1.0)
    assert np.isnan(fr2.values[0, 0])                            # one missing month out of six, below 100% valid


def test_drought_flag_rules():
    t = pd.date_range("2020-01-01", periods=1, freq="MS")
    mk = lambda v: xr.DataArray(np.array(v, float).reshape(1, 1, -1), dims=("time", "y", "x"), coords=dict(time=t, y=[0], x=range(len(v))))
    assert ex.drought_flag(mk([-1.0, -0.9, np.nan]), "SPI-3").values[0, 0].tolist()[:2] == [1.0, 0.0]
    assert np.isnan(ex.drought_flag(mk([-1.0, -0.9, np.nan]), "SPI-3").values[0, 0, 2])
    assert ex.drought_flag(mk([29.9, 30.0]), "VHI").values[0, 0].tolist() == [1.0, 0.0]


def test_district_exposure_arithmetic():
    s = _static(); m = np.zeros((4, 5), bool); m[:2] = True
    masks = {"Lower Shire": np.ones((4, 5), bool), "Chikwawa": m, "Nsanje": ~m}
    f2 = np.zeros((4, 5)); f2[0, :] = 1
    t = ex.district_exposure(f2, s, masks)
    assert abs(t.loc["Chikwawa", "Population exposed"] - s["pop"].values[0].sum()) < 1e-9
    assert t.loc["Nsanje", "Population exposed"] == 0
    assert abs(t.loc["Lower Shire", "Population total (grid)"] - s["pop"].values.sum()) < 1e-6
    assert abs(t.loc["Chikwawa", "Cropland exposed (km²)"] - ex.cropland_km2(s)[0].sum()) < 1e-9


def test_land_cover_elevation_and_hotspots():
    s = _static(); mask = np.ones((4, 5), bool)
    fr = xr.DataArray(np.random.default_rng(3).uniform(0, 100, (4, 5)), dims=("y", "x"), coords=dict(y=s.y, x=s.x))
    lc = ex.by_land_cover(fr, s, mask)
    assert abs(lc["Population"].sum() - s["pop"].values.sum()) < 1e-6 and lc["Cells"].sum() == 20
    el = ex.by_elevation(s, mask, fr)
    assert abs(el["Population"].sum() - s["pop"].values.sum()) < 1e-6
    hs = ex.hotspots(fr, s, mask, "pop", 0.5, 5)
    assert len(hs) and (hs["drought_frequency_pct"] >= np.quantile(fr.values, 0.5)).all() and "population" in hs
    assert ex.lc_name(40) == "Cropland" and ex.lc_name(0) == "No data"


def test_grid_vs_exact_and_conservation():
    s = _static(); mask = np.ones((4, 5), bool); masks = {"A": mask}
    meta = dict(pop_total_grid=float(s["pop"].sum()), pop_total_ee=float(s["pop"].sum()) * 1.01,
                district_exact={"A": dict(pop=float(s["pop"].sum()), cropland_km2=float(ex.cropland_km2(s).sum()))})
    assert abs(ex.conservation_check(meta)["pop_total_ratio"] - 1 / 1.01) < 1e-9
    g = ex.grid_vs_exact(s, masks, meta)
    assert abs(g.loc["A", "ratio pop"] - 1) < 1e-9 and abs(g.loc["A", "ratio cropland"] - 1) < 1e-9
