"""Synthetic fields verify leakage control and skill detection only; the app trains on retrieved data."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, xarray as xr
from modules import gridded_forecast as gf


def _field(ny=8, nx=8, signal_cols=0, signal=3.0, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1991-01-01", "2025-12-01", freq="MS")
    nino = pd.Series(rng.normal(0, 1, len(idx)), index=idx).rolling(3, min_periods=1).mean()
    base = np.where(idx.month.isin([12, 1, 2, 3]), 170.0, 12.0)[:, None, None]
    P = rng.gamma(4, base / 4, (len(idx), ny, nx))
    drive = (signal * nino.shift(2).fillna(0).values)[:, None] * (base[:, :, 0] / 170.0) * 60
    P[:, :, :signal_cols] += drive[:, :, None]
    P = np.clip(P, 0, None)
    da = xr.DataArray(P, dims=("time", "y", "x"), coords=dict(time=idx, y=np.linspace(-16, -16.35, ny), x=np.linspace(34.5, 34.85, nx)))
    return da, nino


def test_features_use_only_past_data():
    da, nino = _field(4, 4, 2); T0 = pd.Timestamp("2010-12-01")
    P = da.values.reshape(da.sizes["time"], -1); d = pd.DatetimeIndex(da.time.values)
    a, _ = gf.build_features(P[d <= T0], d[d <= T0], nino, T0, True)
    long_mask = d <= T0 + pd.DateOffset(years=5)
    b, _ = gf.build_features(P[long_mask], d[long_mask], nino, T0, True)
    np.testing.assert_allclose(a, b[:a.shape[0]], equal_nan=True, atol=1e-9)
    P2 = P.copy(); P2[d > T0] *= 5
    c, _ = gf.build_features(P2[long_mask], d[long_mask], nino, T0, True)
    np.testing.assert_allclose(a, c[:a.shape[0]], equal_nan=True, atol=1e-9)


def test_ridge_matches_sklearn():
    from sklearn.linear_model import Ridge
    rng = np.random.default_rng(1); X = rng.normal(size=(200, 6)); y = X @ rng.normal(size=6) + rng.normal(size=200); Xt = rng.normal(size=(20, 6))
    mu, sd = X.mean(0), X.std(0)
    ref = Ridge(alpha=10.0).fit((X - mu) / sd, y).predict((Xt - mu) / sd)
    np.testing.assert_allclose(gf.ridge_fit_predict(X, y, Xt, 10.0), ref, atol=1e-9)


def test_detects_planted_signal_only_where_it_exists():
    da, nino = _field(8, 8, signal_cols=4)
    r = gf.run(da, nino, "rain", 1, 1, use_enso=True)
    sk = r["maps"]["skill"].values; sig = r["maps"]["skillful"].values
    assert np.nanmedian(sk[:, :4]) > 0.1 and sig[:, :4].mean() > 0.8
    assert sig[:, 4:].mean() < 0.15 and r["issued"] and r["share_skillful"] > 0.3
    fv = r["maps"]["forecast_value"].values
    assert np.isfinite(fv[sig == 1]).any() and np.isnan(fv[sig == 0]).all()           # forecast only where skill is demonstrated
    assert (r["maps"]["skill_lo"].values[sig == 1] > 0).all()


def test_pure_noise_issues_no_map():
    da, nino = _field(10, 10, signal_cols=0, seed=5)
    r = gf.run(da, nino, "rain", 1, 1, use_enso=True)
    assert abs(r["mean_skill"]) < 0.05 and r["share_skillful"] < gf.FIELD_SKILL_MIN_SHARE and not r["issued"]
    assert np.isnan(r["maps"]["forecast_value"].values).all()


def test_drought_task_and_pct_of_normal():
    da, nino = _field(6, 6, signal_cols=3, seed=2)
    r = gf.run(da, nino, "drought", 3, 3, use_enso=True)
    assert r["maps"]["climatology"].values.max() == 0 and r["target_date"] == pd.Timestamp("2026-03-01")
    r2 = gf.run(da, nino, "rain", 1, 3, use_enso=True)
    pn = r2["maps"]["forecast_pct_of_normal"].values
    assert np.isnan(pn[np.isnan(r2["maps"]["forecast_value"].values)]).all()


def test_metrics_shapes_and_climatology_skill_zero():
    da, nino = _field(4, 4, 2)
    P = da.values.reshape(da.sizes["time"], -1); d = pd.DatetimeIndex(da.time.values)
    oos = gf.walk_forward_grid(P, d, nino, "rain", 2, 1, True)
    assert oos["pred"].shape == oos["truth"].shape == (len(oos["origin"]), 16)
    assert (oos["target_date"] == oos["origin"] + pd.DateOffset(months=2)).all() and oos["years"][0] == 2012
    m = gf.cell_metrics({**oos, "pred": oos["clim"]})
    assert np.allclose(m["skill"][np.isfinite(m["skill"])], 0.0)
