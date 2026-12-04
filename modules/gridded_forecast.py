"""Per-cell (gridded) rainfall and drought-index forecasts with strict walk-forward validation and skill maps.

Model per cell: ridge regression on standardised predictors (month harmonics, the cell's own rainfall anomalies and SPI-1/3/6/12,
optional lagged Nino 3.4). Same leakage controls as the district models: for test year Y, every climatology, z-score and SPI fit uses data
up to Dec(Y-1) only, and training rows are origins whose target month is before Y.
Forecasts are shown ONLY in cells whose out-of-sample skill beats climatology with 90% block-bootstrap confidence; the share of such cells is
compared with the ~5% expected by chance, and no map is issued if the field has no demonstrable skill."""
from __future__ import annotations
import numpy as np
import pandas as pd
import xarray as xr

import config
from modules import drought_indices as di, vegetation_analysis as va

FIELD_SKILL_MIN_SHARE = 0.10      # no gridded forecast is issued unless >= 10% of cells are skillful (chance level is ~5%)


def _month_mean(values: np.ndarray, dates: pd.DatetimeIndex, train_end: pd.Timestamp) -> np.ndarray:
    """(12, N) calendar-month means over rows <= train_end (NaN-aware)."""
    out = np.full((12, values.shape[1]), np.nan)
    inb = dates <= train_end
    for m in range(1, 13):
        sel = inb & (dates.month == m)
        if sel.any():
            with np.errstate(all="ignore"):
                out[m - 1] = np.nanmean(values[sel], axis=0)
    return out


def build_features(P: np.ndarray, dates: pd.DatetimeIndex, enso: pd.Series | None, train_end: pd.Timestamp, use_enso: bool) -> tuple[np.ndarray, list[str]]:
    """(T, N, F) features known at each origin, fitted with data <= train_end only."""
    T, N = P.shape
    base = (int(dates.year.min()), int(train_end.year))
    feats, names = [], []
    m = dates.month.values
    for nm, v in (("sin_m", np.sin(2 * np.pi * m / 12)), ("cos_m", np.cos(2 * np.pi * m / 12))):
        feats.append(np.repeat(v[:, None], N, 1)); names.append(nm)
    for nm, k in (("P_z", 1), ("P3_z", 3), ("P6_z", 6)):
        feats.append(va.monthly_zscore(di.accumulate(P, k), dates, base)); names.append(nm)
    for k in (1, 3, 6, 12):
        feats.append(di.spi_array(P, dates, k, base)); names.append(f"SPI-{k}")
    if use_enso and enso is not None:
        e = enso.reindex(dates)
        for lag in (1, 4):
            feats.append(np.repeat(e.shift(lag).values[:, None], N, 1)); names.append(f"ENSO_L{lag}")
    return np.stack(feats, axis=2), names


def build_target(P, dates, task: str, h: int, k: int, train_end: pd.Timestamp, base) -> dict:
    """y (anomaly or index), reporting-unit arrays, persistence baseline; all (T, N), aligned to the ORIGIN row."""
    T, N = P.shape
    if task == "rain":
        acc = di.accumulate(P, k)
        mu = _month_mean(acc, dates, train_end)                                   # (12, N)
        mu_t = mu[(dates + pd.DateOffset(months=h)).month.values - 1]            # climatology of the target month
        y_raw = np.full((T, N), np.nan); y_raw[:T - h] = acc[h:]
        persist = acc - mu[dates.month.values - 1] + mu_t
        return dict(y=y_raw - mu_t, y_raw=y_raw, clim=mu_t, persist=persist)
    spi = di.spi_array(P, dates, k, base)
    y = np.full((T, N), np.nan); y[:T - h] = spi[h:]
    return dict(y=y, y_raw=y, clim=np.zeros((T, N)), persist=spi)


def ridge_fit_predict(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, alpha: float) -> np.ndarray:
    """Closed-form ridge on standardised predictors with an unpenalised intercept."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    A = (Xtr - mu) / sd
    ym = ytr.mean()
    beta = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (ytr - ym))
    return ((Xte - mu) / sd) @ beta + ym


def walk_forward_grid(P: np.ndarray, dates: pd.DatetimeIndex, enso: pd.Series | None, task: str, h: int, k: int, use_enso: bool = True,
                      alpha: float = 10.0, first_test_year: int = config.ML_FIRST_TEST_YEAR, progress=None) -> dict:
    """Out-of-sample predictions for every cell. Returns arrays of shape (n_test, N) plus bookkeeping."""
    T, N = P.shape
    years = list(range(max(first_test_year, int(dates.year.min()) + 21), int(dates.year.max()) + 1))
    rec = dict(origin=[], truth=[], pred=[], clim=[], persist=[])
    for i, ty in enumerate(years):
        train_end = pd.Timestamp(ty - 1, 12, 1)
        X, _ = build_features(P, dates, enso, train_end, use_enso)
        tg = build_target(P, dates, task, h, k, train_end, (int(dates.year.min()), int(train_end.year)))
        tdate = dates + pd.DateOffset(months=h)
        tr_rows = np.where((tdate <= train_end))[0]
        te_rows = np.where(dates.year == ty)[0]
        te_rows = te_rows[te_rows < T - h]
        if len(te_rows) == 0:
            continue
        pred = np.full((len(te_rows), N), np.nan)
        for c in range(N):
            Xc, yc = X[tr_rows, c, :], tg["y"][tr_rows, c]
            ok = np.isfinite(Xc).all(1) & np.isfinite(yc)
            if ok.sum() < 60:
                continue
            Xt = X[te_rows, c, :]
            okt = np.isfinite(Xt).all(1)
            if okt.any():
                pred[okt, c] = ridge_fit_predict(Xc[ok], yc[ok], Xt[okt], alpha)
        rec["origin"].append(dates[te_rows]); rec["truth"].append(tg["y_raw"][te_rows]); rec["clim"].append(tg["clim"][te_rows])
        rec["persist"].append(tg["persist"][te_rows]); rec["pred"].append(pred + tg["clim"][te_rows])
        if progress:
            progress((i + 1) / len(years), f"fold {ty}")
    if not rec["origin"]:
        raise ValueError("Not enough history for walk-forward validation (needs >= 21 years before the first test year).")
    out = {k_: np.concatenate(v) for k_, v in rec.items() if k_ != "origin"}
    out["origin"] = pd.DatetimeIndex(np.concatenate([o.values for o in rec["origin"]]))
    out["target_date"] = out["origin"] + pd.DateOffset(months=h)
    out["years"] = (years[0], years[-1])
    return out


def cell_metrics(oos: dict) -> dict[str, np.ndarray]:
    y, p, c, ps = oos["truth"], oos["pred"], oos["clim"], oos["persist"]
    ok = np.isfinite(y) & np.isfinite(p) & np.isfinite(c)
    n = ok.sum(0)
    e_m, e_c = np.where(ok, (y - p) ** 2, 0).sum(0), np.where(ok, (y - c) ** 2, 0).sum(0)
    okp = ok & np.isfinite(ps)
    e_p = np.where(okp, (y - ps) ** 2, 0).sum(0)
    with np.errstate(all="ignore"):
        skill = np.where(e_c > 0, 1 - e_m / e_c, np.nan)
        skill_p = np.where(e_c > 0, 1 - e_p / e_c, np.nan)
        rmse = np.sqrt(e_m / n)
        ya, pa = np.where(ok, y - c, np.nan), np.where(ok, p - c, np.nan)
        ya0, pa0 = ya - np.nanmean(ya, 0), pa - np.nanmean(pa, 0)
        r = np.nansum(ya0 * pa0, 0) / np.sqrt(np.nansum(ya0 ** 2, 0) * np.nansum(pa0 ** 2, 0))
    return dict(skill=np.where(n >= 24, skill, np.nan), skill_persistence=np.where(n >= 24, skill_p, np.nan), rmse=np.where(n >= 24, rmse, np.nan),
                r_anomaly=np.where(n >= 24, r, np.nan), n=n)


def skill_ci_cells(oos: dict, block: int = 12, n_boot: int = 300, level: float = 0.90, seed: int = config.ML_SEED):
    """Moving-block bootstrap interval for every cell's MSE skill vs climatology; resampling indices are shared across cells (keeps spatial structure)."""
    order = np.argsort(oos["target_date"].values)
    y, p, c = oos["truth"][order], oos["pred"][order], oos["clim"][order]
    ok = np.isfinite(y) & np.isfinite(p) & np.isfinite(c)
    em, ec = np.where(ok, (y - p) ** 2, 0.0), np.where(ok, (y - c) ** 2, 0.0)
    n = len(y); rng = np.random.default_rng(seed); nb = int(np.ceil(n / block)); sk = np.empty((n_boot, y.shape[1]))
    for b in range(n_boot):
        st = rng.integers(0, max(n - block, 1), nb)
        ix = np.concatenate([np.arange(s, min(s + block, n)) for s in st])[:n]
        with np.errstate(all="ignore"):
            sk[b] = 1 - em[ix].sum(0) / ec[ix].sum(0)
    a = (1 - level) / 2
    return np.nanquantile(sk, a, axis=0), np.nanquantile(sk, 1 - a, axis=0)


def operational_forecast(P, dates, enso, task, h, k, use_enso, alpha) -> dict:
    """Train on all rows with known targets and forecast from the latest origin; returns (N,) anomaly, raw value and the climatology."""
    train_end = dates.max()
    X, names = build_features(P, dates, enso, train_end, use_enso)
    tg = build_target(P, dates, task, h, k, train_end, (int(dates.year.min()), int(train_end.year)))
    T, N = P.shape
    tr_rows = np.where((dates + pd.DateOffset(months=h)) <= train_end)[0]
    last = X[T - 1]                                                          # (N, F)
    anom = np.full(N, np.nan)
    for c in range(N):
        Xc, yc = X[tr_rows, c, :], tg["y"][tr_rows, c]
        ok = np.isfinite(Xc).all(1) & np.isfinite(yc)
        if ok.sum() >= 60 and np.isfinite(last[c]).all():
            anom[c] = ridge_fit_predict(Xc[ok], yc[ok], last[c][None, :], alpha)[0]
    if task == "rain":
        acc = di.accumulate(P, k); mu = _month_mean(acc, dates, train_end)
        clim = mu[(dates[-1] + pd.DateOffset(months=h)).month - 1]
    else:
        clim = np.zeros(N)
    return dict(anomaly=anom, value=anom + clim, clim=clim, target_date=dates[-1] + pd.DateOffset(months=h), origin=dates[-1], features=names)


def to_grid(vec: np.ndarray, like: xr.DataArray, name: str) -> xr.DataArray:
    return xr.DataArray(vec.reshape(like.sizes["y"], like.sizes["x"]), dims=("y", "x"), coords=dict(y=like.y, x=like.x), name=name)


def run(da: xr.DataArray, enso: pd.Series | None, task: str, h: int, k: int, use_enso=True, alpha=10.0, progress=None) -> dict:
    T, ny, nx = da.shape
    P = da.values.reshape(T, -1).astype(float); dates = pd.DatetimeIndex(da.time.values)
    oos = walk_forward_grid(P, dates, enso, task, h, k, use_enso, alpha, progress=progress)
    met = cell_metrics(oos); lo, hi = skill_ci_cells(oos)
    valid = np.isfinite(met["skill"])
    skillful = valid & (lo > 0)
    share = float(skillful.sum() / max(valid.sum(), 1))
    issued = share >= FIELD_SKILL_MIN_SHARE
    fc = operational_forecast(P, dates, enso, task, h, k, use_enso, alpha)
    show = skillful & np.isfinite(fc["anomaly"]) if issued else np.zeros_like(skillful)
    maps = {n: to_grid(v, da.isel(time=0), n) for n, v in dict(skill=met["skill"], skill_lo=lo, skill_hi=hi, skill_persistence=met["skill_persistence"],
                                                                 r_anomaly=met["r_anomaly"], rmse=met["rmse"]).items()}
    maps["skillful"] = to_grid(skillful.astype(float), da.isel(time=0), "skillful")
    maps["forecast_anomaly"] = to_grid(np.where(show, fc["anomaly"], np.nan), da.isel(time=0), "forecast_anomaly")
    maps["forecast_value"] = to_grid(np.where(show, fc["value"], np.nan), da.isel(time=0), "forecast_value")
    maps["climatology"] = to_grid(fc["clim"], da.isel(time=0), "climatology")
    with np.errstate(all="ignore"):
        maps["forecast_pct_of_normal"] = to_grid(np.where(show & (fc["clim"] > 0.5), fc["value"] / fc["clim"] * 100, np.nan), da.isel(time=0), "pct_normal")
    return dict(maps=maps, share_skillful=share, issued=issued, expected_by_chance=0.05, target_date=fc["target_date"], origin=fc["origin"],
                years=oos["years"], n_test=int(len(oos["origin"])), features=fc["features"], mean_skill=float(np.nanmean(met["skill"])))


def key_points(R: dict, task: str, h: int, k: int) -> list[str]:
    tgt = f"{k}-month rainfall total" if task == "rain" else f"SPI-{k}"
    out = [f"Gridded {tgt} forecasts at {h}-month lead were validated out of sample over {R['years'][0]}-{R['years'][1]}: {R['share_skillful'] * 100:.0f}% of cells show 90%-confident skill "
           f"against climatology (about 5% would by chance; mean skill {R['mean_skill']:+.3f})."]
    out.append(f"A forecast map was issued for {R['target_date']:%B %Y}, drawn only in skillful cells." if R["issued"] else
               "No forecast map was issued because too few cells show demonstrable skill; climatology is the honest expectation at this lead.")
    return out
