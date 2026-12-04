"""Rainfall and drought forecasting with strict time-series validation.

Leakage controls
  * Walk-forward (rolling-origin, annual refit): for test year Y the models are trained only on origins whose TARGET
    month is <= Dec(Y-1); test origins are the months of Y.
  * Every fold re-computes calendar-month climatologies, z-scores and the SPI/SPEI distribution fits from data up to
    Dec(Y-1) only, so no information from the test period enters features, targets' standardisation or baselines.
  * Features at origin t use data <= t only (lags, trailing sums; Nino3.4 lagged >= 1 month).
Baselines: climatology (training calendar-month mean; SPI/SPEI = 0) and persistence of the current anomaly/index.
Forecasts are model output, never observations; they are shown only if the model beats climatology out of sample."""
from __future__ import annotations
import numpy as np
import pandas as pd

import config
from modules import drought_indices as di

MODEL_NAMES = ["Multiple linear regression", "Random forest", "XGBoost", "Support vector regression"]
USE_DEFAULT = dict(PET=True, AET=False, T2M=True, SM=True, NDVI=False, LST=False, ENSO=True)


# ------------------------------------------------------------------ features / targets
def _cal_stats(s: pd.Series, ref_end):
    ref = s[(s.index <= ref_end)].dropna()
    g = ref.groupby(ref.index.month)
    return g.mean(), g.std(ddof=1)


def _z(s: pd.Series, ref_end) -> pd.Series:
    mu, sd = _cal_stats(s, ref_end)
    m = s.index.month
    return (s - m.map(mu).to_numpy()) / m.map(sd).to_numpy()


def make_features(raw: pd.DataFrame, train_end: pd.Timestamp, use: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """X (features at each origin month) and idx (SPI/SPEI series), all fitted with data <= train_end only."""
    P = raw["P"]
    X = pd.DataFrame(index=raw.index)
    m = raw.index.month
    X["sin_m"], X["cos_m"] = np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)
    for lag in range(4):
        X[f"P_lag{lag}"] = P.shift(lag)
    for k in (3, 6, 12):
        X[f"P_sum{k}"] = P.rolling(k, min_periods=k).sum()
    X["P_z"] = _z(P, train_end)
    for k in (3, 6):
        X[f"P{k}_z"] = _z(P.rolling(k, min_periods=k).sum(), train_end)
    base = (int(raw.index.year.min()), int(train_end.year))
    idx = pd.DataFrame(index=raw.index)
    for k in (1, 3, 6, 12):
        idx[f"SPI-{k}"] = di.spi_array(P.values[:, None], raw.index, k, base)[:, 0]
    if "PET" in raw and use.get("PET"):
        D = (P - raw["PET"]).values[:, None]
        for k in (1, 3, 6):
            idx[f"SPEI-{k}"] = di.spei_array(D, raw.index, k, base)[:, 0]
        X["PET_z"] = _z(raw["PET"], train_end)
    for c in ("AET", "T2M", "SM", "NDVI", "LST"):
        if c in raw and use.get(c):
            X[f"{c}_z"] = _z(raw[c], train_end)
    if "ENSO" in raw and use.get("ENSO"):
        X["ENSO_L1"], X["ENSO_L4"] = raw["ENSO"].shift(1), raw["ENSO"].shift(4)
    for c in ("SPI-1", "SPI-3", "SPI-6", "SPI-12", "SPEI-1", "SPEI-3", "SPEI-6"):
        if c in idx:
            X[c] = idx[c]
    return X, idx


def make_target(raw, idx, task: str, h: int, k: int, index_name: str, train_end) -> pd.DataFrame:
    """y = anomaly target in the space the models learn; y_raw / clim / persist are in reporting units.
    rain: k-month rainfall total ending at t+h (mm); drought: SPI/SPEI value at t+h."""
    t_date = raw.index + pd.DateOffset(months=h)
    if task == "rain":
        acc = raw["P"].rolling(k, min_periods=k).sum()
        mu, _ = _cal_stats(acc, train_end)
        clim = pd.Series(t_date.month.map(mu).to_numpy(), index=raw.index)
        y_raw = acc.shift(-h)
        persist_anom = acc - raw.index.month.map(mu).to_numpy()
        return pd.DataFrame(dict(y=y_raw - clim, y_raw=y_raw, clim=clim, persist=clim + persist_anom, target_date=t_date))
    s = idx[index_name]
    return pd.DataFrame(dict(y=s.shift(-h), y_raw=s.shift(-h), clim=0.0, persist=s, target_date=t_date), index=raw.index)


# ------------------------------------------------------------------ models
def make_model(name: str, fast: bool = False):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    ne = 60 if fast else 300
    if name == "Multiple linear regression":
        from sklearn.linear_model import LinearRegression
        return make_pipeline(StandardScaler(), LinearRegression())
    if name == "Random forest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=ne, min_samples_leaf=3, max_features=0.5, n_jobs=-1, random_state=config.ML_SEED)
    if name == "XGBoost":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=ne, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                            reg_lambda=1.0, n_jobs=1, random_state=config.ML_SEED, verbosity=0)
    if name == "Support vector regression":
        from sklearn.svm import SVR
        from sklearn.compose import TransformedTargetRegressor
        return TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), SVR(C=1.0, epsilon=0.1, gamma="scale")),
                                          transformer=StandardScaler())
    raise ValueError(name)


def lstm_status(n_samples: int) -> tuple[bool, str]:
    if n_samples < 1000:
        return False, (f"LSTM not run: only {n_samples} monthly training samples per area (strongly seasonal, with overlapping "
                       "targets, so the effective sample is smaller still). Recurrent networks typically need thousands of "
                       "independent samples; training one here would produce misleading skill. Tree, kernel and linear models with "
                       "baselines are used instead.")
    return True, "enough samples"


# ------------------------------------------------------------------ walk-forward validation
def _rows(X, tgt, train_end=None, year=None):
    ok = X.notna().all(axis=1) & tgt["y"].notna()
    if train_end is not None:
        ok &= tgt["target_date"] <= train_end
    if year is not None:
        ok &= X.index.year == year
    return ok


def walk_forward(raw, task, h, k, index_name, models, use, first_test_year=config.ML_FIRST_TEST_YEAR, fast=False, progress=None):
    last_year = int(raw.index.year.max())
    years = list(range(max(first_test_year, int(raw.index.year.min()) + 21), last_year + 1))
    recs, nfit = [], []
    for i, ty in enumerate(years):
        train_end = pd.Timestamp(ty - 1, 12, 1)
        X, idx = make_features(raw, train_end, use)
        tgt = make_target(raw, idx, task, h, k, index_name, train_end)
        tr, te = _rows(X, tgt, train_end=train_end), _rows(X, tgt, year=ty)
        if tr.sum() < 60 or te.sum() == 0:
            continue
        nfit.append(int(tr.sum()))
        out = pd.DataFrame(dict(origin=X.index[te], target_date=tgt.loc[te, "target_date"].values, fold=ty,
                                y_true=tgt.loc[te, "y_raw"].values, Climatology=tgt.loc[te, "clim"].values,
                                Persistence=tgt.loc[te, "persist"].values))
        for name in models:
            mdl = make_model(name, fast)
            mdl.fit(X[tr].values, tgt.loc[tr, "y"].values)
            out[name] = mdl.predict(X[te].values) + tgt.loc[te, "clim"].values
        recs.append(out)
        if progress:
            progress((i + 1) / len(years), f"fold {ty}")
    if not recs:
        raise ValueError("Not enough history for walk-forward validation (needs >= 21 years of history before the first test year and >= 60 training samples).")
    oos = pd.concat(recs, ignore_index=True)
    return oos, dict(n_folds=len(recs), train_min=min(nfit), train_max=max(nfit), n_test=len(oos), years=(years[0], years[-1]))


# ------------------------------------------------------------------ metrics
def regression_metrics(oos: pd.DataFrame, predictors: list[str]) -> pd.DataFrame:
    y = oos["y_true"].values; clim = oos["Climatology"].values
    sse_c = np.sum((y - clim) ** 2); sst = np.sum((y - y.mean()) ** 2)
    rows = {}
    for p in predictors:
        e = y - oos[p].values
        rows[p] = dict(RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(np.abs(e))),
                       R2=float(1 - np.sum(e ** 2) / sst) if sst > 0 else np.nan,
                       skill_vs_climatology=float(1 - np.sum(e ** 2) / sse_c) if sse_c > 0 else np.nan,
                       r_anomaly=float(np.corrcoef(y - clim, oos[p].values - clim)[0, 1]) if np.std(oos[p].values - clim) > 0 else np.nan)
    return pd.DataFrame(rows).T


def skill_ci(oos: pd.DataFrame, predictor: str, block=12, n_boot=500, level=0.90, seed=config.ML_SEED):
    """Moving-block bootstrap interval for the MSE skill score of `predictor` vs climatology (autocorrelated errors)."""
    o = oos.sort_values("target_date"); y = o["y_true"].values
    em, ec = (y - o[predictor].values) ** 2, (y - o["Climatology"].values) ** 2
    n = len(y); rng = np.random.default_rng(seed); nb = int(np.ceil(n / block)); sk = []
    for _ in range(n_boot):
        st = rng.integers(0, max(n - block, 1), nb)
        ix = np.concatenate([np.arange(s, min(s + block, n)) for s in st])[:n]
        sk.append(1 - em[ix].sum() / ec[ix].sum())
    a = (1 - level) / 2
    return float(np.quantile(sk, a)), float(np.quantile(sk, 1 - a))


def classification_metrics(oos: pd.DataFrame, predictors: list[str], thr=-1.0):
    """Drought categories (project table) and the binary drought event (index <= thr)."""
    truth = oos["y_true"].map(di.classify); rows, cms = {}, {}
    for p in predictors:
        pred = oos[p].map(di.classify)
        yt, yp = oos["y_true"].values <= thr, oos[p].values <= thr
        tp, fp, fn = int((yt & yp).sum()), int((~yt & yp).sum()), int((yt & ~yp).sum())
        prec = tp / (tp + fp) if tp + fp else np.nan; rec = tp / (tp + fn) if tp + fn else np.nan
        f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and (prec + rec) > 0 else np.nan
        rows[p] = dict(category_accuracy=float((truth == pred).mean()), drought_precision=prec, drought_recall=rec, drought_F1=f1)
        cms[p] = pd.crosstab(truth.rename("observed"), pred.rename("predicted"))
    return pd.DataFrame(rows).T, cms


# ------------------------------------------------------------------ operational forecast + explanation
def final_forecast(raw, task, h, k, index_name, model_name, use, oos, fast=False):
    train_end = raw.index.max()
    X, idx = make_features(raw, train_end, use)
    tgt = make_target(raw, idx, task, h, k, index_name, train_end)
    tr = _rows(X, tgt, train_end=train_end)
    mdl = make_model(model_name, fast).fit(X[tr].values, tgt.loc[tr, "y"].values)
    last = X.iloc[[-1]]
    if last.isna().any(axis=1).iloc[0]:
        return dict(error=f"Latest predictors are incomplete ({', '.join(last.columns[last.isna().iloc[0]])}); no forecast issued.")
    t_date = raw.index[-1] + pd.DateOffset(months=h)
    if task == "rain":
        acc = raw["P"].rolling(k, min_periods=k).sum(); mu, _ = _cal_stats(acc, train_end); clim = float(mu[t_date.month])
    else:
        clim = 0.0
    pred = float(mdl.predict(last.values)[0]) + clim
    resid = oos["y_true"].values - oos[model_name].values
    lo, hi = np.quantile(resid, [0.10, 0.90])
    imp = None
    if hasattr(mdl, "feature_importances_"):
        imp = pd.Series(mdl.feature_importances_, index=X.columns).sort_values(ascending=False)
    shap_imp = None
    if hasattr(mdl, "feature_importances_"):
        try:
            import shap
            sv = shap.TreeExplainer(mdl).shap_values(X[tr].values)
            shap_imp = pd.Series(np.abs(sv).mean(axis=0), index=X.columns).sort_values(ascending=False)
        except Exception:
            shap_imp = None
    return dict(origin=raw.index[-1], target_date=t_date, prediction=pred, climatology=clim, lo=pred + float(lo), hi=pred + float(hi),
                importance=imp, shap=shap_imp, n_train=int(tr.sum()), features=list(X.columns))
