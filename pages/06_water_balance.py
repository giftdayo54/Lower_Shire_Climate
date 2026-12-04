import numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go
import config
from pages._common import require_data
from modules import rainfall_analysis as ra
from modules.evapotranspiration import fetch_era5, regrid_to, water_balance
from modules.gee_connection import init_ee
from utils.geospatial import region_bounds
from utils.helpers import get_districts, get_era5, era5_cache_count, provenance_panel
from utils.visualization import line_chart

st.title("Evapotranspiration and Water Balance")
da, masks = require_data()
gdf = get_districts()

ok, msg = init_ee()
(st.success if ok else st.warning)(msg)
if not ok:
    st.markdown("**Setup:** register a Cloud project for Earth Engine, run `earthengine authenticate`, then set "
                "`EE_PROJECT=<project-id>` before `streamlit run app.py` (see README).")
st.write(f"Cached ERA5-Land years: **{era5_cache_count()}**")
if st.button("Retrieve / update ERA5-Land PET and AET", disabled=not ok, type="primary"):
    bar = st.progress(0.0)
    res = fetch_era5(region_bounds(gdf), progress=lambda f, y: bar.progress(f, text=f"ERA5-Land {y}"))
    st.success(f"Years available: {len(res['ok'])}")
    if res["failed"]:
        st.warning(f"{len(res['failed'])} years failed (nothing was estimated). First error: {res['failed'][0]}")
    st.cache_resource.clear()
if era5_cache_count() == 0:
    st.stop()

n = era5_cache_count()
pet = regrid_to(get_era5("pet", n), da); aet = regrid_to(get_era5("aet", n), da)
d = water_balance(da, pet)


def series(x):
    return pd.DataFrame({k: np.nanmean(x.values[:, m], axis=1) for k, m in masks.items() if not k.startswith("__")},
                        index=pd.DatetimeIndex(x.time.values))


area = st.sidebar.selectbox("Area", ["Lower Shire", "Chikwawa", "Nsanje"])
P, PET, AET, D = series(da)[area], series(pet)[area], series(aet)[area], series(d)[area]
tab = pd.DataFrame({"Rainfall P": P, "PET (potential)": PET, "AET (actual)": AET}).dropna()
st.plotly_chart(line_chart(tab.loc[str(tab.index.year.max() - 4):], "P, PET and AET (mm/month)", "mm"), width="stretch")
st.caption("PET = atmospheric evaporative demand; AET = water actually evaporated. AET can never exceed available water, so AET ≪ PET in the dry season.")

clim = tab[(tab.index.year >= config.BASELINE[0]) & (tab.index.year <= config.BASELINE[1])].groupby(lambda t: t.month).mean()
fig = go.Figure([go.Bar(x=clim.index, y=clim["Rainfall P"], name="P"), go.Scatter(x=clim.index, y=clim["PET (potential)"], name="PET"),
                 go.Scatter(x=clim.index, y=clim["AET (actual)"], name="AET")])
fig.update_layout(title=f"Monthly climatology {config.BASELINE[0]}–{config.BASELINE[1]}", xaxis_title="Month", yaxis_title="mm", height=360)
st.plotly_chart(fig, width="stretch")

st.subheader("Climatic water balance D = P − PET")
ann = D.groupby(D.index.year).agg(["sum", "count"]); ann = ann[ann["count"] == 12]["sum"]
st.plotly_chart(line_chart(ann.to_frame("Annual P−PET (mm)"), "Annual climatic water balance", "mm", "bar"), width="stretch")
a1, a2 = st.columns(2)
a1.metric("Mean annual P (baseline)", f"{clim['Rainfall P'].sum():.0f} mm"); a2.metric("Mean annual PET (baseline)", f"{clim['PET (potential)'].sum():.0f} mm")
st.download_button("Download P, PET, AET (CSV)", tab.to_csv().encode(), f"water_balance_{area}.csv")
st.info("MOD16 ET (an independent satellite AET/PET estimate) is not yet included; compare ERA5-Land PET against it before relying on absolute deficits.")
provenance_panel(["CHIRPS v2.0 monthly", "ERA5-Land monthly (PET, AET)"])
