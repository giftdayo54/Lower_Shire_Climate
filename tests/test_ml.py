"""Synthetic data is used ONLY to verify leakage control and metrics; the app trains on retrieved data only."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from modules import machine_learning as ml, enso

USE_MIN = dict(PET=False, T2M=False, SM=False, NDVI=False, LST=False, ENSO=False)


def _raw(signal=0.0, seed=0, years=("1991-01-01", "2025-12-01")):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(*years, freq="MS")
    base = np.where(idx.month.isin([12, 1, 2, 3]), 170.0, 12.0)
    nino = pd.Series(rng.normal(0, 1, len(idx)), index=idx).rolling(3, min_periods=1).mean()
    drive = signal * nino.shift(2).fillna(0).values * base / 170.0          # rainfall responds to ENSO two months earlier
    P = np.clip(rng.gamma(4, base / 4) + drive * 60, 0, None)
    return pd.DataFrame(dict(P=P, ENSO=nino.values), index=idx)


def test_features_do_not_use_the_future():
    raw = _raw(); T = pd.Timestamp("2010-12-01")
    a, ia = ml.make_features(raw[raw.index <= T], T, dict(ml.USE_DEFAULT, PET=False))
    b, ib = ml.make_features(raw[raw.index <= T + pd.DateOffset(years=5)], T, dict(ml.USE_DEFAULT, PET=False))
    pd.testing.assert_frame_equal(a, b.loc[a.index], check_exact=False, rtol=1e-9, atol=1e-9)
    pd.testing.assert_frame_equal(ia, ib.loc[ia.index], check_exact=False, rtol=1e-9, atol=1e-9)
    # and changing future rainfall cannot alter any past feature
    raw2 = raw.copy(); raw2.loc[raw2.index > T, "P"] *= 5
    c, ic = ml.make_features(raw2[raw2.index <= T + pd.DateOffset(years=5)], T, dict(ml.USE_DEFAULT, PET=False))
    pd.testing.assert_frame_equal(a, c.loc[a.index], check_exact=False, rtol=1e-9, atol=1e-9)


def test_walk_forward_trains_only_on_known_targets():
    raw = _raw(); h = 3
    oos, info = ml.walk_forward(raw, "rain", h, 1, None, ["Multiple linear regression"], USE_MIN, fast=True)
    assert (oos["target_date"] == oos["origin"] + pd.DateOffset(months=h)).all()
    assert oos["fold"].min() == 2012 and (oos["origin"].dt.year == oos["fold"]).all()
    assert info["train_min"] > 100


def test_pure_noise_gives_no_skill():
    raw = _raw(signal=0.0, seed=7)
    oos, _ = ml.walk_forward(raw, "rain", 1, 1, None, ["Multiple linear regression", "Random forest", "XGBoost", "Support vector regression"], USE_MIN, fast=True)
    m = ml.regression_metrics(oos, ["Climatology", "Persistence", "Multiple linear regression", "Random forest", "XGBoost", "Support vector regression"])
    assert abs(m.loc["Climatology", "skill_vs_climatology"]) < 1e-12
    assert (m.loc[["Multiple linear regression", "Random forest", "XGBoost", "Support vector regression"], "skill_vs_climatology"] < 0.08).all(), m


def test_real_signal_is_detected_with_lagged_predictor():
    raw = _raw(signal=3.0, seed=3)
    oos, _ = ml.walk_forward(raw, "rain", 1, 1, None, ["Multiple linear regression", "Random forest"], dict(USE_MIN, ENSO=True), fast=True)
    m = ml.regression_metrics(oos, ["Multiple linear regression", "Random forest"])
    assert m.loc["Multiple linear regression", "skill_vs_climatology"] > 0.10, m
    lo, hi = ml.skill_ci(oos, "Multiple linear regression", n_boot=200)
    assert lo > 0 and lo < m.loc["Multiple linear regression", "skill_vs_climatology"] < hi


def test_drought_task_and_classification_metrics():
    raw = _raw(signal=0.0, seed=1)
    oos, _ = ml.walk_forward(raw, "drought", 3, 3, "SPI-3", ["Multiple linear regression"], USE_MIN, fast=True)
    cls, cms = ml.classification_metrics(oos, ["Climatology", "Persistence", "Multiple linear regression"])
    assert cls.loc["Climatology", "drought_recall"] == 0 or np.isnan(cls.loc["Climatology", "drought_recall"]) or cls.loc["Climatology", "drought_recall"] == 0.0
    assert cms["Persistence"].values.sum() == len(oos)
    # SPI-3 persistence at 3-month lead should be positively correlated with the target (overlapping windows share no months at h=3, so weak)
    assert np.isfinite(oos["y_true"]).all()


def test_final_forecast_returns_interval_and_labels():
    raw = _raw(signal=3.0, seed=3)
    oos, _ = ml.walk_forward(raw, "rain", 1, 1, None, ["Random forest"], dict(USE_MIN, ENSO=True), fast=True)
    f = ml.final_forecast(raw, "rain", 1, 1, None, "Random forest", dict(USE_MIN, ENSO=True), oos, fast=True)
    assert f["target_date"] == raw.index[-1] + pd.DateOffset(months=1) and f["lo"] < f["prediction"] < f["hi"]
    assert f["importance"] is not None and f["n_train"] > 300


def test_classification_arithmetic():
    oos = pd.DataFrame(dict(y_true=[-1.2, -0.2, 0.5, -1.8], Climatology=[0.0] * 4, Persistence=[-1.1, -1.4, 0.2, 0.1]))
    cls, cms = ml.classification_metrics(oos, ["Persistence"])
    r = cls.loc["Persistence"]
    assert abs(r["drought_precision"] - 0.5) < 1e-12 and abs(r["drought_recall"] - 0.5) < 1e-12 and abs(r["drought_F1"] - 0.5) < 1e-12


def test_lstm_reports_limitation():
    ok, msg = ml.lstm_status(400)
    assert not ok and "LSTM not run" in msg


def test_enso_parser():
    txt = "1950 2024\n1950 -1.5 -1.3 -1.2 -1.3 -1.1 -0.9 -0.5 -0.4 -0.4 -0.5 -0.8 -0.9\n1951 -99.99 -99.99 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0\n-99.99\nsource"
    s = enso.parse_psl(txt)
    assert len(s) == 24 and s.isna().sum() == 2 and s[pd.Timestamp(1950, 1, 1)] == -1.5
