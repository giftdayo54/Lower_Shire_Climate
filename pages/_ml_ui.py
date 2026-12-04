"""Shared UI for the rainfall-forecast and drought-prediction pages."""
import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
import config
from pages._common import require_data
from modules import machine_learning as ml, rainfall_analysis as ra
from modules.enso import get_enso
from modules.evapotranspiration import regrid_to
from utils.helpers import (provenance_panel, get_era5, era5_cache_count, get_soil, soil_cache_count, get_t2m, t2m_cache_count,
                           get_modis, veg_cache_count)


def _area(x, mask):
    return pd.Series(np.nanmean(x.values[:, mask], axis=1), index=pd.DatetimeIndex(x.time.values))


@st.cache_data(show_spinner="Assembling predictor table…")
def build_raw(area, n_chirps, n_era5, n_soil, n_t2m, n_veg, use_enso):
    da, masks = require_data()
    m = masks[area]
    raw = pd.DataFrame({"P": _area(da, m)})
    notes = []
    if n_era5:
        raw["PET"] = _area(regrid_to(get_era5("pet", n_era5), da), m); raw["AET"] = _area(regrid_to(get_era5("aet", n_era5), da), m)
    if n_soil: raw["SM"] = _area(get_soil("sm3", n_soil), m)
    if n_t2m: raw["T2M"] = _area(get_t2m(n_t2m), m)
    if n_veg: raw["NDVI"] = _area(get_modis("ndvi", n_veg), m); raw["LST"] = _area(get_modis("lst", n_veg), m)
    if use_enso:
        s, msg = get_enso()
        notes.append(msg)
        if s is not None: raw["ENSO"] = s.reindex(raw.index)
    raw = raw.loc[raw["P"].first_valid_index():raw["P"].last_valid_index()]
    return raw, notes


@st.cache_data(show_spinner="Running walk-forward validation (this can take a minute)…")
def run_validation(raw, task, h, k, index_name, models, use_items, first_year, fast):
    return ml.walk_forward(raw, task, h, k, index_name, list(models), dict(use_items), first_year, fast)


def render(task: str):
    da, masks = require_data()
    is_rain = task == "rain"
    st.title("Rainfall Forecasting" if is_rain else "Drought Prediction")
    st.warning("**Model-generated forecasts, not observations.** They are shown only when a model beats climatology out of "
               "sample, with uncertainty and the validation behind them. Historical estimates and current observations live on other pages.")

    st.sidebar.header("Forecast settings")
    area = st.sidebar.selectbox("Area", ["Lower Shire", "Chikwawa", "Nsanje"])
    h = st.sidebar.slider("Lead time (months)", 1, 6, 1 if is_rain else 3)
    if is_rain:
        k = st.sidebar.selectbox("Rainfall total over (months ending at the target month)", [1, 3, 6], index=0); index_name = None
        target_txt = f"{k}-month rainfall total (mm)"
    else:
        fam = st.sidebar.radio("Index", ["SPI", "SPEI"], horizontal=True)
        k = st.sidebar.selectbox("Accumulation (months)", [3, 6], index=0); index_name = f"{fam}-{k}"
        target_txt = f"{index_name} (σ)"
    models = st.sidebar.multiselect("Models", ml.MODEL_NAMES, default=ml.MODEL_NAMES)
    st.sidebar.caption("Predictor groups")
    n_e, n_s, n_t, n_v = era5_cache_count(), soil_cache_count(), t2m_cache_count(), veg_cache_count()
    use = dict(PET=st.sidebar.checkbox("ERA5-Land PET (adds SPEI predictors)", bool(n_e), disabled=not n_e),
               AET=st.sidebar.checkbox("ERA5-Land AET", False, disabled=not n_e),
               SM=st.sidebar.checkbox("ERA5-Land soil moisture", bool(n_s), disabled=not n_s),
               T2M=st.sidebar.checkbox("ERA5-Land 2 m temperature", bool(n_t), disabled=not n_t),
               ENSO=st.sidebar.checkbox("Niño 3.4 (ENSO), lagged ≥ 1 month", True),
               NDVI=st.sidebar.checkbox("MODIS NDVI (restricts training to 2000+)", False, disabled=not n_v),
               LST=st.sidebar.checkbox("MODIS LST (restricts training to 2000+)", False, disabled=not n_v))
    use["NDVI"] = use["LST"] = use["NDVI"] or use["LST"]
    fast = st.sidebar.checkbox("Fast mode (fewer trees; for quick checks)", False)

    if task == "drought" and fam == "SPEI" and not use["PET"]:
        st.error("SPEI targets need ERA5-Land PET. Retrieve it on the Water Balance page and tick the PET predictor."); st.stop()
    if not models:
        st.info("Select at least one model."); st.stop()

    raw, notes = build_raw(area, len(list((config.CACHE_DIR / "chirps_monthly").glob("*.tif"))), n_e, n_s, n_t, n_v, use["ENSO"])
    for n in notes: st.caption(n)
    ok_l, why = ml.lstm_status(len(raw))
    st.caption(f"{len(raw)} monthly samples, {raw.index.min():%Y-%m} to {raw.index.max():%Y-%m}. " + ("" if ok_l else why))
    if len(raw) < 12 * 25:
        st.error("The record is shorter than 25 years, so a reliable forecast model cannot be validated. Retrieve more history."); st.stop()

    if not st.button("Run validation and forecast", type="primary"):
        st.info("Choose settings, then run. Validation refits every year from 2012 on and scores only unseen months."); st.stop()

    bar = st.progress(0.0)
    oos, info = run_validation(raw, task, h, k, index_name, tuple(models), tuple(sorted(use.items())), config.ML_FIRST_TEST_YEAR, fast)
    bar.empty()
    preds = ["Climatology", "Persistence"] + models
    st.subheader("Validation (out-of-sample, walk-forward)")
    st.caption(f"{info['n_folds']} annual refits, test years {info['years'][0]}–{info['years'][1]}, {info['n_test']} forecasts, "
               f"{info['train_min']}–{info['train_max']} training samples per fold. Climatologies, standardisation and SPI/SPEI fits use "
               "training data only in every fold.")
    reg = ml.regression_metrics(oos, preds)
    cis = {m: ml.skill_ci(oos, m) for m in models}
    reg["skill 90% CI"] = [("–" if p not in cis else f"[{cis[p][0]:.2f}, {cis[p][1]:.2f}]") for p in reg.index]
    st.dataframe(reg.style.format({c: "{:.3f}" for c in ["RMSE", "MAE", "R2", "skill_vs_climatology", "r_anomaly"]}, na_rep="–"), width="stretch")
    st.caption("skill_vs_climatology = 1 − MSE/MSE(climatology); > 0 beats climatology. The interval is a moving-block bootstrap (12-month blocks) "
               "because forecast errors are autocorrelated. R² is on raw values and is inflated by seasonality for rainfall; use the skill score.")

    if not is_rain:
        cls, cms = ml.classification_metrics(oos, preds)
        st.subheader("Drought category skill")
        st.dataframe(cls.style.format("{:.2f}", na_rep="–"), width="stretch")
        pick_cm = st.selectbox("Confusion matrix for", preds, index=min(2, len(preds) - 1))
        order = [c for c in ["Extremely wet", "Very wet", "Moderately wet", "Near normal", "Moderate drought", "Severe drought", "Extreme drought"]]
        cm = cms[pick_cm].reindex(index=order, columns=order, fill_value=0)
        cm = cm.loc[(cm.sum(1) > 0) | (cm.sum(0) > 0), (cm.sum(1) > 0) | (cm.sum(0) > 0)]
        st.dataframe(cm, width="stretch")

    st.subheader("Out-of-sample forecasts vs observations")
    best = reg.loc[models, "skill_vs_climatology"].idxmax()
    pm = st.selectbox("Model to plot", models, index=models.index(best))
    o = oos.sort_values("target_date")
    fig = go.Figure([go.Scatter(x=o.target_date, y=o.y_true, name="Observed (CHIRPS-derived)", line=dict(color="#222")),
                     go.Scatter(x=o.target_date, y=o[pm], name=f"{pm} (hindcast)", line=dict(color="#d95f02", dash="dot")),
                     go.Scatter(x=o.target_date, y=o["Climatology"], name="Climatology", line=dict(color="#999"))])
    fig.update_layout(height=340, yaxis_title=target_txt, margin=dict(l=10, r=10, t=20, b=10), hovermode="x unified"); st.plotly_chart(fig, width="stretch")
    import json
    sk0 = float(reg.loc[best, "skill_vs_climatology"])
    (config.PROCESSED_DIR).mkdir(parents=True, exist_ok=True)
    (config.PROCESSED_DIR / f"ml_{task}-{index_name or str(k) + 'm'}_{area.replace(' ', '_')}_h{h}.json").write_text(json.dumps(dict(
        task_label=("rainfall (" + target_txt + ")") if is_rain else f"drought ({index_name})", area=area, lead=h, best=best, skill=sk0,
        skill_ci=list(cis[best]), n_test=info["n_test"], test_years=list(info["years"]),
        metrics=json.loads(reg.drop(columns=["skill 90% CI"]).round(4).to_json(orient="index")))))
    st.download_button("Download validation forecasts (CSV)", oos.to_csv(index=False).encode(), f"validation_{task}_{area}_h{h}.csv")
    st.download_button("Download metrics (CSV)", reg.to_csv().encode(), f"metrics_{task}_{area}_h{h}.csv")

    st.subheader("Operational forecast")
    sk, (lo_ci, _) = reg.loc[best, "skill_vs_climatology"], cis[best]
    if sk <= 0:
        st.error(f"No forecast issued: the best model ({best}) does not beat climatology out of sample (skill {sk:.2f}). "
                 "Issuing it would be misleading. The climatological expectation is the honest forecast at this lead time.")
    else:
        f = ml.final_forecast(raw, task, h, k, index_name, best, dict(use), oos, fast)
        if "error" in f:
            st.warning(f["error"])
        else:
            c1, c2, c3 = st.columns(3)
            unit = " mm" if is_rain else ""
            c1.metric(f"MODEL FORECAST {f['target_date']:%b %Y}", f"{f['prediction']:.1f}{unit}" if is_rain else f"{f['prediction']:.2f}")
            c2.metric("80% interval (from validation errors)", f"{f['lo']:.1f} to {f['hi']:.1f}" if is_rain else f"{f['lo']:.2f} to {f['hi']:.2f}")
            c3.metric("Climatology", f"{f['climatology']:.1f}{unit}" if is_rain else "0.00")
            if not is_rain:
                from modules.drought_indices import classify
                st.write(f"Forecast category: **{classify(f['prediction'])}**")
            if lo_ci > 0:
                st.success(f"{best}: skill {sk:.2f} (90% CI {lo_ci:.2f}–{cis[best][1]:.2f}); distinguishable from climatology at this lead.")
            else:
                st.warning(f"{best}: skill {sk:.2f}, but its 90% interval includes zero ({lo_ci:.2f}–{cis[best][1]:.2f}); treat the forecast as "
                           "not clearly better than climatology.")
            st.caption(f"Origin {f['origin']:%Y-%m}; trained on {f['n_train']} samples. Model-generated; not a satellite measurement.")
            imp = f["shap"] if f["shap"] is not None else f["importance"]
            if imp is not None:
                st.subheader("What drives the model" + (" (mean |SHAP|)" if f["shap"] is not None else " (impurity importance)"))
                st.bar_chart(imp.head(12)[::-1])
            else:
                st.caption("Feature importance is shown for tree models; select Random forest or XGBoost for explanations.")
    provenance_panel(["CHIRPS v2.0 monthly"] + (["ERA5-Land monthly (PET, AET)"] if n_e else []))
