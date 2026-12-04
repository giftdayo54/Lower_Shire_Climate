import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from streamlit_folium import st_folium
import config
from pages._common import require_data
from modules import et_crosscheck as xc, rainfall_crosscheck as rc, climate_analysis as ca, era5_precip, mapping as mp
from modules.gee_connection import init_ee
from utils.geospatial import region_bounds
from utils.helpers import get_districts, provenance_panel, era5_precip_count, get_era5_precip, imerg_cache_count, get_imerg_monthly, cache_count
from utils.visualization import raster_overlay_map

st.title("ERA5-Land Rainfall Cross-check (CHIRPS, IMERG, ERA5-Land)")
st.info("ERA5-Land precipitation is **reanalysis output from a forecast model**, not satellite- or gauge-adjusted like CHIRPS and IMERG, so it is a different kind of estimate. Its value here is a long, independent, "
        "model-based check on the observation-based products; agreement shows consistency, not accuracy, and station data remain the reference.")
da, masks = require_data(); gdf = get_districts()

with st.expander("Retrieve ERA5-Land precipitation (Earth Engine)", expanded=era5_precip_count() == 0):
    ok, msg = init_ee(); (st.success if ok else st.warning)(msg)
    st.write(f"Cached years: **{era5_precip_count()}**")
    y0 = st.number_input("First year to retrieve", 1950, 1991, config.ERA5_PRECIP_START_YEAR, help="The reanalysis starts in 1950; CHIRPS in 1981. Earlier years give a longer model-only record.")
    if st.button("Retrieve / update ERA5-Land precipitation", disabled=not ok, type="primary"):
        bar = st.progress(0.0); r = era5_precip.fetch_precip(region_bounds(gdf), int(y0), progress=lambda f, y: bar.progress(f, text=f"ERA5-Land {y}"))
        st.success(f"{len(r['ok'])} years available"); [st.warning(f"{y}: {e}") for y, e in r["failed"][:3]]; st.cache_resource.clear()
if era5_precip_count() == 0:
    st.info("Retrieve ERA5-Land precipitation to use this page. Nothing is estimated in its place."); st.stop()

er = get_era5_precip(era5_precip_count())
if er.attrs.get("negative_values_clipped"):
    st.caption(f"{er.attrs['negative_values_clipped']} small negative ERA5-Land accumulations (most negative {er.attrs['most_negative_mm']:.3f} mm) were set to 0, as documented by ECMWF.")
area = st.sidebar.selectbox("Area", ["Lower Shire", "Chikwawa", "Nsanje"]); opacity = st.sidebar.slider("Raster opacity", 0.1, 1.0, 0.8)
sel = gdf if area == "Lower Shire" else gdf[gdf.district == area]
prods = {"CHIRPS": da, "ERA5-Land": er}
if imerg_cache_count(): prods["IMERG"] = get_imerg_monthly(imerg_cache_count())
tabs = st.tabs(["CHIRPS vs ERA5-Land", "All products", "Drought (SPI)", "Long record", "Summary"])
tab_m = xc.area_table(da, er, masks, ref_name="ERA5-Land")

with tabs[0]:
    fmt = {"Mean CHIRPS (mm/mo)": "{:.0f}", "Mean ERA5-Land (mm/mo)": "{:.0f}", "Bias (mm/mo)": "{:+.1f}", "Relative bias (%)": "{:+.1f}", "RMSE (mm/mo)": "{:.0f}", "r (monthly)": "{:.2f}", "r (anomalies)": "{:.2f}", "KGE": "{:.2f}", "Months": "{:.0f}"}
    st.dataframe(tab_m.rename(columns={"Mean candidate (mm/mo)": "Mean CHIRPS (mm/mo)"}).style.format(fmt, na_rep="–"), width="stretch")
    st.caption("Bias is CHIRPS minus ERA5-Land; r (anomalies) removes the shared seasonal cycle and is the honest agreement measure.")
    w = st.radio("Map", ["Relative bias (%)", "Anomaly correlation"], horizontal=True); cm = xc.cell_maps(da, er)
    if w.startswith("Rel"): st_folium(raster_overlay_map(cm["rel_bias_pct"].clip(-60, 60), sel, "CHIRPS vs ERA5-Land: relative bias", "%", diverging=True, vmax=60, opacity=opacity, source="common months"), height=420, use_container_width=True, returned_objects=[], key="e5b")
    else: st_folium(raster_overlay_map(cm["r_anom"], sel, "CHIRPS vs ERA5-Land: anomaly correlation", "r", cmap="RdYlGn", vmin=0, vmax=1, opacity=opacity, source="common months"), height=420, use_container_width=True, returned_objects=[], key="e5r")
    cyc = xc.seasonal_cycle(da, er, masks[area], ("CHIRPS", "ERA5-Land"))
    st.plotly_chart(go.Figure([go.Scatter(x=cyc.index, y=cyc[k], name=k, mode="lines+markers") for k in cyc]).update_layout(height=280, title=f"Mean monthly rainfall, {area}", xaxis_title="Month", yaxis_title="mm", margin=dict(l=10, r=10, t=40, b=10)), width="stretch")

with tabs[1]:
    if len(prods) < 3: st.info("Add IMERG (GPM IMERG Cross-check page) to compare all three products. Showing CHIRPS vs ERA5-Land only on the other tabs.")
    ann = rc.annual_multi(prods, masks[area])
    st.plotly_chart(go.Figure([go.Scatter(x=ann.index, y=ann[k], name=k, mode="lines+markers") for k in ann]).update_layout(height=300, title=f"Annual rainfall, {area} (years common to all products)", yaxis_title="mm", margin=dict(l=10, r=10, t=40, b=10)), width="stretch")
    r, b = rc.pairwise_matrix(prods, masks[area])
    c1, c2 = st.columns(2)
    c1.write("Anomaly correlation (row vs column)"); c1.dataframe(r.style.format("{:.2f}"), width="stretch"); c2.write("Relative bias % (row vs column)"); c2.dataframe(b.style.format("{:+.1f}"), width="stretch")
    sp = rc.product_spread(prods)
    st_folium(raster_overlay_map(sp.clip(0, 60), sel, "Spread of mean annual rainfall across products", "% of mean", cmap="OrRd", vmin=0, opacity=opacity, source=", ".join(prods)), height=420, use_container_width=True, returned_objects=[], key="spread")
    tr = rc.trend_compare(ann, list(ann.columns)); st.subheader("Annual-rainfall trend by product (common years)")
    st.dataframe(tr.style.format({"mean_mm": "{:.0f}", "sen_slope_mm_per_yr": "{:+.1f}", "ci_low": "{:+.1f}", "ci_high": "{:+.1f}", "mk_p": "{:.3f}"}, na_rep="–"), width="stretch")
    st.caption(f"{len(ann)} common complete years. Trends describe this window only and are not climate-change attribution.")
    st.session_state["rp"] = dict(r=r, b=b, spread=float(np.nanmean(sp.values[masks[area]])), ann=ann, tr=tr)

with tabs[2]:
    scale = st.selectbox("SPI accumulation", [1, 3, 6, 12], 1)

    @st.cache_resource(show_spinner="Computing SPI from CHIRPS and ERA5-Land…")
    def _spi(sc, n1, n2):
        return rc.spi_agreement(da, er, sc, config.BASELINE)
    S = _spi(scale, era5_precip_count(), cache_count()); s = S["summary"]
    k1, k2, k3 = st.columns(3); k1.metric("Median cell correlation", f"{s['median_cell_r']:.2f}"); k2.metric("Drought-month agreement (CSI)", f"{s['csi']:.2f}"); k3.metric("Drought freq. CHIRPS / ERA5-Land", f"{s['freq_a']:.1f}% / {s['freq_b']:.1f}%")
    st.caption(f"SPI baseline {config.BASELINE[0]}–{config.BASELINE[1]} (both products cover it). Months with SPI ≤ −1: both {s['hits']}, only CHIRPS {s['only_a']}, only ERA5-Land {s['only_b']}.")
    w = st.radio("Map ", ["Correlation of the two SPI series", "Drought frequency difference (CHIRPS − ERA5-Land, % of months)"], horizontal=True)
    if w.startswith("Corr"): st_folium(raster_overlay_map(S["maps"]["r"], sel, w, "r", cmap="RdYlGn", vmin=0, vmax=1, opacity=opacity, source="SPI recomputed"), height=400, use_container_width=True, returned_objects=[], key="e5sr")
    else: st_folium(raster_overlay_map(S["maps"]["freq_a"] - S["maps"]["freq_b"], sel, w, "% of months", diverging=True, opacity=opacity, source="SPI recomputed"), height=400, use_container_width=True, returned_objects=[], key="e5sf")
    st.session_state["e5_spi"] = s

with tabs[3]:
    first = int(pd.DatetimeIndex(er.time.values).min().year)
    if first >= 1981: st.info("The cached ERA5-Land record starts in 1981 or later. Retrieve from an earlier year (above) for a longer model-only record.")
    else:
        sm_ = pd.Series(np.nanmean(er.values[:, masks[area]], axis=1), index=pd.DatetimeIndex(er.time.values))
        a_ = ca.annual_from_monthly(sm_).dropna()
        st.plotly_chart(go.Figure([go.Bar(x=a_.index, y=a_.values, marker_color=["#bbb" if y < 1981 else "#1f77b4" for y in a_.index])]).update_layout(height=300, title=f"ERA5-Land annual rainfall, {area} (grey = before CHIRPS exists)", yaxis_title="mm", margin=dict(l=10, r=10, t=40, b=10)), width="stretch")
        t = ca.trend_table({"ERA5-Land annual rainfall": a_}, int(a_.index.min()), int(a_.index.max()))
        st.dataframe(t[["first_year", "last_year", "n", "mean", "sen_slope", "mk_p", "verdict"]].style.format({"mean": "{:.0f}", "sen_slope": "{:+.2f}", "mk_p": "{:.3f}"}), width="stretch")
        st.caption("Model-only before 1981: use for context and baseline sensitivity, not for observation-based claims. Reanalysis trends can reflect changes in assimilated observations.")

with tabs[4]:
    st.subheader("What this means (computed from the numbers above)")
    rp = st.session_state.get("rp")
    kp = rc.recommendations_rain(tab_m.loc[area], st.session_state.get("e5_spi", dict(median_cell_r=np.nan, csi=np.nan)), pd.DataFrame(), None, other="ERA5-Land")
    if rp: kp = kp + rc.three_way_text(rp["r"], rp["b"], rp["spread"])
    for t in kp: st.markdown(f"- {t}")
    from modules.summaries import save_summary
    tbls = [("Monthly agreement, CHIRPS vs ERA5-Land", tab_m)]
    if rp: tbls += [("Annual totals (common complete years)", rp["ann"]), ("Annual-rainfall trend by product", rp["tr"]), ("Anomaly correlation between products", rp["r"]), ("Relative bias % between products", rp["b"])]
    save_summary("rainfall_products", "Rainfall products cross-check (CHIRPS, IMERG, ERA5-Land)", area, dict(products=", ".join(prods), spi_baseline=f"{config.BASELINE[0]}-{config.BASELINE[1]}"), kp, tbls,
                 banner="CHIRPS and IMERG are gauge-adjusted satellite estimates; ERA5-Land is reanalysis model output. Agreement indicates consistency, not accuracy.")
    d1, d2 = st.columns(2); d1.download_button("Monthly agreement (CSV)", tab_m.to_csv().encode(), "chirps_vs_era5land.csv")
    d2.download_button("Relative bias map (GeoTIFF)", mp.to_geotiff_bytes(xc.cell_maps(da, er)["rel_bias_pct"], "%", "CHIRPS vs ERA5-Land", "common months", "relative bias"), "chirps_era5land_rel_bias.tif", "image/tiff")
provenance_panel(["CHIRPS v2.0 monthly", "ERA5-Land precipitation"] + (["GPM IMERG V07 (Final Run)"] if "IMERG" in prods else []))
