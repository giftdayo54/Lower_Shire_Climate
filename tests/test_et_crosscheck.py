import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from datetime import date, timedelta
import numpy as np, pandas as pd, xarray as xr
from modules import mod16, et_crosscheck as xc


def test_composite_partition_is_exact_for_constant_daily_rate():
    rate = 2.5
    for year in (2021, 2020):                                       # leap and non-leap (last composite 5 or 6 days)
        starts = [date(year, 1, 1) + timedelta(days=8 * i) for i in range(46) if (date(year, 1, 1) + timedelta(days=8 * i)).year == year]
        vals = {s: rate * mod16.composite_length(s) for s in starts}
        assert mod16.composite_length(starts[-1]) == (5 if year == 2021 else 6) and len(starts) == 46
        tot = 0.0
        for m in range(1, 13):
            ms, me = date(year, m, 1), (date(year + (m == 12), m % 12 + 1, 1))
            mt = mod16.monthly_total(vals, ms, me)
            assert abs(mt - rate * (me - ms).days) < 1e-9, (year, m)
            tot += mt
        assert abs(tot - rate * (366 if year == 2020 else 365)) < 1e-9


def test_last_covered_end():
    import calendar
    ms = int(pd.Timestamp("2021-12-27", tz="UTC").timestamp() * 1000)
    assert mod16.last_covered_end(ms) == date(2022, 1, 1)
    ms = int(pd.Timestamp("2026-03-14", tz="UTC").timestamp() * 1000)
    assert mod16.last_covered_end(ms) == date(2026, 3, 22)


def _pair(T=240, N=6, bias=1.25, noise=5.0, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2001-01-01", periods=T, freq="MS")
    season = 100 + 40 * np.sin(2 * np.pi * (idx.month.values - 3) / 12)
    ref = season[:, None] + rng.normal(0, 8, (T, N))
    cand = ref * bias + rng.normal(0, noise, (T, N))
    mk = lambda v: xr.DataArray(v.reshape(T, 2, N // 2), dims=("time", "y", "x"), coords=dict(time=idx, y=[1, 0], x=range(N // 2)))
    return mk(cand), mk(ref), idx


def test_agreement_known_bias_and_anomaly_correlation():
    cand, ref, idx = _pair(bias=1.25, noise=1.0)
    m = xc.cell_maps(cand, ref)
    assert abs(float(m["rel_bias_pct"].mean()) - 25) < 2 and float(m["r_anom"].mean()) > 0.95
    cand2, ref2, _ = _pair(bias=1.0, noise=60.0, seed=3)                         # large independent noise: seasonal r stays high, anomaly r low
    m2 = xc.cell_maps(cand2, ref2)
    assert float(m2["r"].mean()) > float(m2["r_anom"].mean()) + 0.2 and float(m2["r_anom"].mean()) < 0.35


def test_scaling_reproduces_reference_means_and_variant_options():
    cand, ref, idx = _pair(bias=1.4, noise=2.0)
    f = xc.monthly_scale_factors(cand, ref, (2001, 2020))
    scaled = xc.apply_scale(cand, f)
    assert abs(float((scaled - ref).sel(time=slice("2001", "2020")).mean())) < 1.0
    assert xc.pet_variant("ERA5-Land PET", cand, ref) is cand and xc.pet_variant("MOD16 PET", cand, ref) is ref
    assert float(abs(xc.pet_variant(xc.SCALED, cand, ref).mean() - ref.mean())) < 5


def test_spei_sensitivity_invariance_and_sensitivity():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2000-01-01", "2024-12-01", freq="MS")
    P = xr.DataArray(rng.gamma(4, np.where(idx.month.isin([12, 1, 2, 3]), 40, 3)[:, None, None] * np.ones((1, 3, 3)), (len(idx), 3, 3)),
                     dims=("time", "y", "x"), coords=dict(time=idx, y=[2, 1, 0], x=[0, 1, 2]))
    pet = P.copy(data=130 + 25 * np.sin(2 * np.pi * (idx.month.values[:, None, None] - 3) / 12) + rng.normal(0, 6, P.shape))
    same = xc.spei_sensitivity(P, pet, pet.copy(), 3)
    assert same["summary"]["csi"] == 1.0 and same["summary"]["median_cell_r"] > 0.999
    shifted = xc.spei_sensitivity(P, pet, pet + 30.0, 3)                                 # constant offset is absorbed by standardisation
    assert shifted["summary"]["median_cell_r"] > 0.98
    other = pet.copy(data=130 + 25 * np.sin(2 * np.pi * (idx.month.values[:, None, None] - 3) / 12) + rng.normal(0, 30, P.shape))
    diff = xc.spei_sensitivity(P, pet, other, 3)
    assert diff["summary"]["median_cell_r"] < shifted["summary"]["median_cell_r"] and diff["summary"]["csi"] < 1.0


def test_recommendations_rules():
    row = pd.Series({"Relative bias (%)": 40.0, "r (anomalies)": 0.8})
    sens = dict(summary=dict(median_cell_r=0.97, csi=0.9))
    t = " ".join(xc.recommendations(row, sens))
    assert "+40%" in t and "insensitive" in t
    t2 = " ".join(xc.recommendations(pd.Series({"Relative bias (%)": 3.0, "r (anomalies)": 0.2}), dict(summary=dict(median_cell_r=0.7, csi=0.4))))
    assert "within 3%" in t2 and "disagree" in t2 and "strongly sensitive" in t2
