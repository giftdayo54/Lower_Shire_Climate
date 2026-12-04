import json
import numpy as np, pandas as pd, streamlit as st
from streamlit_folium import st_folium
import config
from pages._common import require_data
from modules import gridded_forecast as gf, mapping as mp, drought_indices as di
from modules.enso import get_enso
from utils.helpers import get_districts, provenance_panel, cache_count
from utils.visualization import raster_overlay_map

st.title("Gridded Forecast Maps")
st.warning("**Model-generated, not observed.** Each 0.05° cell has its own ridge-regression model, validated out of sample with yearly walk-forward refits. "
           "A forecast is drawn **only in cells where the model beats climatology with 90% confidence**, and no map is issued unless a meaningful share of cells show skill.")
da, masks = require_data(); gdf = get_districts()

st.sidebar.header("Forecast settings")
task_l = st.sidebar.radio("Target", ["Rainfall total", "Drought index (SPI)"])
task = "rain" if task_l.startswith("Rain") else "drought"
h = st.sidebar.slider("Lead time (months)", 1, 6, 1 if task == "rain" else 3)
k = st.sidebar.selectbox("Accumulation (months)", [1, 3, 6] if task == "rain" else [3, 6], index=0 if task == "rain" else 0)
use_enso = st.sidebar.checkbox("Use Niño 3.4 (lagged ≥ 1 month)", True)
alpha = st.sidebar.select_slider("Ridge penalty", [1.0, 10.0, 100.0], 10.0)
area = st.sidebar.selectbox("Area", ["Lower Shire", "Chikwawa", "Nsanje"])
opacity = st.sidebar.slider("Raster opacity", 0.1, 1.0, 0.8)
sel = gdf if area == "Lower Shire" else gdf[gdf.district == area]
unit = "mm" if task == "rain" else "σ"
tgt = f"{k}-month rainfall total ending at the target month" if task == "rain" else f"SPI-{k}"

enso, note = (None, "ENSO predictor switched off.") if not use_enso else get_enso()
st.caption(note)
st.caption(f"Target: {tgt}; lead {h} months. Predictors per cell: month harmonics, the cell's own rainfall anomalies and SPI-1/3/6/12" + (", lagged Niño 3.4" if enso is not None else "") + ".")


@st.cache_resource(show_spinner="Validating every cell (walk-forward) and forecasting…")
def _run(task_, h_, k_, en, alpha_, n_files):
    return gf.run(da, enso if en else None, task_, h_, k_, en, alpha_)


if not st.button("Run gridded validation and forecast", type="primary"):
    st.info("Choose settings, then run. Every fold refits using only data available before the test year."); st.stop()
try:
    R = _run(task, h, k, enso is not None, alpha, cache_count())
except ValueError as e:
    st.error(str(e)); st.stop()
M = R["maps"]; m_ = masks[area]

c1, c2, c3 = st.columns(3)
c1.metric("Cells with demonstrated skill", f"{R['share_skillful'] * 100:.0f}%", help="Lower 90% bound of the skill score above 0. About 5% would pass by chance alone.")
c2.metric("Mean skill vs climatology", f"{R['mean_skill']:+.3f}")
c3.metric("Validation", f"{R['years'][0]}–{R['years'][1]}", f"{R['n_test']} forecasts per cell")

tabs = st.tabs(["Forecast map", "Skill map", "Districts", "Downloads and method"])
with tabs[1]:
    st_folium(raster_overlay_map(M["skill"].clip(-1, 1), sel, f"Skill vs climatology (MSE skill score), lead {h} m", "skill score", diverging=True, vmax=1.0, opacity=opacity, source="walk-forward validation"),
              height=470, use_container_width=True, returned_objects=[], key="gskill")
    st.caption("Above 0 = better than climatology; below 0 = worse (blank/brown cells should not be trusted). Skill at monthly rainfall is usually small and patchy; ENSO-related signal drives most of it.")
    st_folium(raster_overlay_map(M["skillful"].where(M["skill"].notnull()), sel, "Cells with 90%-confident skill", "1 = skillful", cmap="Greens", vmin=0, vmax=1, opacity=opacity, source="block bootstrap"),
              height=420, use_container_width=True, returned_objects=[], key="gsig")
with tabs[0]:
    st.subheader(f"MODEL FORECAST for {R['target_date']:%B %Y} (from data to {R['origin']:%B %Y})")
    if not R["issued"]:
        st.error(f"No forecast map issued: only {R['share_skillful'] * 100:.0f}% of cells show demonstrable skill (≈5% is expected by chance; the threshold is "
                 f"{gf.FIELD_SKILL_MIN_SHARE * 100:.0f}%). Climatology is the honest expectation at this lead.")
    else:
        which = st.radio("Show", ["Forecast anomaly", "Forecast value", "% of normal"] if task == "rain" else ["Forecast anomaly (SPI)"], horizontal=True)
        layer, lab = {"Forecast anomaly": (M["forecast_anomaly"], f"Forecast anomaly ({unit})"), "Forecast value": (M["forecast_value"], f"Forecast {unit}"),
                      "% of normal": (M["forecast_pct_of_normal"], "% of normal"), "Forecast anomaly (SPI)": (M["forecast_anomaly"], "Forecast SPI")}[which]
        div = which != "Forecast value"
        st_folium(raster_overlay_map(layer, sel, f"MODEL FORECAST {R['target_date']:%Y-%m}: {lab}", lab.split("(")[-1].strip(")") if "(" in lab else lab, diverging=div, cmap="YlGnBu", opacity=opacity, source="gridded ridge model (validated cells only)"),
                  height=480, use_container_width=True, returned_objects=[], key="gfc")
        st.caption("Only cells with demonstrated skill are coloured; blank means no reliable forecast, not a normal forecast. The model forecast is not a satellite observation. "
                   + ("SPI forecast categories: " + ", ".join(f"{c}" for c in ("≤ -1 moderate drought", "≤ -1.5 severe", "≤ -2 extreme")) if task == "drought" else ""))
with tabs[2]:
    rows = {}
    for d in ("Lower Shire", "Chikwawa", "Nsanje"):
        mm = masks[d]; sk = M["skillful"].values[mm]; v = M["skill"].values[mm]; fa = M["forecast_anomaly"].values[mm]
        rows[d] = dict(cells=int(mm.sum()), mean_skill=float(np.nanmean(v)), pct_cells_skillful=float(np.nanmean(sk[np.isfinite(v)]) * 100) if np.isfinite(v).any() else np.nan,
                       mean_forecast_anomaly_in_skillful_cells=float(np.nanmean(fa)) if np.isfinite(fa).any() else np.nan)
    st.dataframe(pd.DataFrame(rows).T.style.format({"mean_skill": "{:+.3f}", "pct_cells_skillful": "{:.0f}", "mean_forecast_anomaly_in_skillful_cells": "{:+.2f}"}, na_rep="–"), width="stretch")
    if task == "drought" and np.isfinite(M["forecast_value"].values[m_]).any():
        from collections import Counter
        cats = Counter(di.classify(float(v)) for v in M["forecast_value"].values[m_] if np.isfinite(v))
        st.write("Forecast categories (skillful cells in this area): " + ", ".join(f"{c}: {n}" for c, n in cats.most_common()))
with tabs[3]:
    gj = lambda a, n, u: mp.to_geotiff_bytes(a, u, "gridded ridge model, walk-forward validated", f"lead {h} m, target {R['target_date']:%Y-%m}", n)
    d1, d2 = st.columns(2)
    d1.download_button("Skill map (GeoTIFF)", gj(M["skill"], "skill score", "score"), "gridded_skill.tif", "image/tiff")
    d2.download_button("Skill lower bound (GeoTIFF)", gj(M["skill_lo"], "skill lower 90% bound", "score"), "gridded_skill_lower.tif", "image/tiff")
    if R["issued"]:
        d1.download_button("Forecast (GeoTIFF, skillful cells only)", gj(M["forecast_value"], "MODEL FORECAST", unit), "gridded_forecast.tif", "image/tiff")
    yy, xx = np.meshgrid(M["skill"].y.values, M["skill"].x.values, indexing="ij")
    tbl = pd.DataFrame(dict(lat=yy.ravel(), lon=xx.ravel(), skill=M["skill"].values.ravel(), skill_lo90=M["skill_lo"].values.ravel(), skill_hi90=M["skill_hi"].values.ravel(),
                            skillful=M["skillful"].values.ravel(), forecast_value=M["forecast_value"].values.ravel(), climatology=M["climatology"].values.ravel()))
    d2.download_button("Cell table (CSV)", tbl.to_csv(index=False).encode(), "gridded_cells.csv")
    st.markdown("""
**Method.** Per cell, ridge regression (standardised predictors, unpenalised intercept). For each test year the model is refit using only origins whose target month precedes that year; climatologies, z-scores and
SPI fits are recomputed from the same period. Skill = 1 − MSE(model)/MSE(climatology) on the pooled out-of-sample forecasts, with a 12-month moving-block bootstrap (shared across cells) for the 90% interval.
**Field rule:** with ~5% of cells passing by chance and strong spatial correlation, a map is issued only if at least 10% of cells show 90%-confident skill. Outside skillful cells nothing is drawn.
**Limits:** one model family; predictors are rainfall-derived and Niño 3.4 only (no sea-surface-temperature dipoles or dynamical forecasts); monthly rainfall is intrinsically hard to forecast, so low skill is a valid result.
""")
    st.session_state["gridded_summary"] = dict(task=task, lead=h, k=k, share_skillful=R["share_skillful"], issued=R["issued"])
from modules.summaries import save_summary
save_summary("gridded_forecast", "Gridded forecast skill (per-cell validation)", "Lower Shire", dict(target=tgt, lead_months=h, accumulation=k, enso=enso is not None, ridge_penalty=alpha, validation=f"{R['years'][0]}-{R['years'][1]}"),
             gf.key_points(R, task, h, k), [("Skill by district", pd.DataFrame(rows).T)],
             banner="MODEL-GENERATED forecasts (per-cell ridge regression), validated out of sample; drawn only in cells with demonstrated skill. Not observations.")
provenance_panel(["CHIRPS v2.0 monthly"])
