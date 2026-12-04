import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from streamlit_folium import st_folium
import config
from pages._common import require_data
from modules import et_crosscheck as xc, rainfall_crosscheck as rc, mapping as mp, imerg
from modules.gee_connection import init_ee
from utils.geospatial import region_bounds
from utils.helpers import (get_districts, provenance_panel, imerg_cache_count, imerg_daily_count, get_imerg_monthly, get_imerg_daily, get_daily, daily_cache_count)
from utils.visualization import raster_overlay_map

st.title("GPM IMERG Cross-check (CHIRPS vs IMERG)")
st.info("Both are gauge-adjusted satellite rainfall estimates, so agreement shows consistency, not accuracy. Use this page to see where CHIRPS-based conclusions depend on the rainfall product; "
        "station data (Data Explorer → Station validation) remain the reference.")
da, masks = require_data(); gdf = get_districts()

with st.expander("Retrieve IMERG (Earth Engine)", expanded=imerg_cache_count() == 0):
    ok, msg = init_ee(); (st.success if ok else st.warning)(msg)
    st.write(f"Cached monthly years: **{imerg_cache_count()}** · daily years: **{imerg_daily_count()}**")
    c1, c2 = st.columns(2)
    if c1.button("Retrieve / update IMERG monthly", disabled=not ok, type="primary"):
        bar = st.progress(0.0); r = imerg.fetch_monthly(region_bounds(gdf), progress=lambda f, y: bar.progress(f, text=f"IMERG {y}"))
        st.success(f"{len(r['ok'])} years available"); [st.warning(f"{y}: {e}") for y, e in r["failed"][:3]]; st.cache_resource.clear()
    yrs = c2.multiselect("Daily years to retrieve (slow: 48 half-hourly images per day)", list(range(2001, pd.Timestamp.today().year + 1))[::-1], default=[pd.Timestamp.today().year - 1])
    if c2.button("Retrieve IMERG daily for these years", disabled=not (ok and yrs)):
        bar = st.progress(0.0); r = imerg.fetch_daily(region_bounds(gdf), sorted(yrs), progress=lambda f, y: bar.progress(f, text=f"IMERG daily {y}"))
        st.success(f"{len(r['ok'])} years available"); [st.warning(f"{y}: {e}") for y, e in r["failed"][:3]]; st.cache_resource.clear()
if imerg_cache_count() == 0:
    st.info("Retrieve IMERG monthly to use this page. Nothing is estimated in its place."); st.stop()

im = get_imerg_monthly(imerg_cache_count())
area = st.sidebar.selectbox("Area", ["Lower Shire", "Chikwawa", "Nsanje"]); opacity = st.sidebar.slider("Raster opacity", 0.1, 1.0, 0.8)
sel = gdf if area == "Lower Shire" else gdf[gdf.district == area]
tabs = st.tabs(["Monthly agreement", "Seasonal and annual", "Drought (SPI)", "Daily and extremes", "Downloads"])
tab_m = xc.area_table(da, im, masks, ref_name="IMERG")

with tabs[0]:
    fmt = {"Mean candidate (mm/mo)": "{:.0f}", "Mean IMERG (mm/mo)": "{:.0f}", "Bias (mm/mo)": "{:+.1f}", "Relative bias (%)": "{:+.1f}", "RMSE (mm/mo)": "{:.0f}", "r (monthly)": "{:.2f}", "r (anomalies)": "{:.2f}", "KGE": "{:.2f}", "Months": "{:.0f}"}
    st.dataframe(tab_m.rename(columns={"Mean candidate (mm/mo)": "Mean CHIRPS (mm/mo)"}).style.format({("Mean CHIRPS (mm/mo)" if k.startswith("Mean cand") else k): v for k, v in fmt.items()}, na_rep="–"), width="stretch")
    st.caption("Bias is CHIRPS minus IMERG. r (anomalies) removes the shared seasonal cycle and is the honest agreement measure. IMERG is 0.1°, CHIRPS 0.05°: IMERG values are repeated onto the finer grid, so map detail is CHIRPS-driven.")
    which = st.radio("Map", ["Relative bias (%)", "Anomaly correlation"], horizontal=True); cm = xc.cell_maps(da, im)
    if which.startswith("Rel"): st_folium(raster_overlay_map(cm["rel_bias_pct"].clip(-60, 60), sel, "CHIRPS vs IMERG: relative bias", "%", diverging=True, vmax=60, opacity=opacity, source="common months"), height=440, use_container_width=True, returned_objects=[], key="ib")
    else: st_folium(raster_overlay_map(cm["r_anom"], sel, "CHIRPS vs IMERG: anomaly correlation", "r", cmap="RdYlGn", vmin=0, vmax=1, opacity=opacity, source="common months"), height=440, use_container_width=True, returned_objects=[], key="ir")

with tabs[1]:
    cyc = xc.seasonal_cycle(da, im, masks[area], ("CHIRPS", "IMERG"))
    st.plotly_chart(go.Figure([go.Scatter(x=cyc.index, y=cyc[k], name=k, mode="lines+markers") for k in cyc]).update_layout(height=300, title=f"Mean monthly rainfall, {area}", xaxis_title="Month", yaxis_title="mm", margin=dict(l=10, r=10, t=40, b=10)), width="stretch")
    ann = rc.annual_table(da, im, masks[area])
    st.plotly_chart(go.Figure([go.Bar(x=ann.index, y=ann[k], name=k) for k in ("CHIRPS", "IMERG")]).update_layout(height=300, barmode="group", title="Annual totals (complete common years)", yaxis_title="mm", margin=dict(l=10, r=10, t=40, b=10)), width="stretch")
    trends = rc.trend_compare(ann)
    st.subheader("Annual-rainfall trend in each product")
    st.dataframe(trends.style.format({"mean_mm": "{:.0f}", "sen_slope_mm_per_yr": "{:+.1f}", "ci_low": "{:+.1f}", "ci_high": "{:+.1f}", "mk_p": "{:.3f}"}, na_rep="–"), width="stretch")
    st.caption(f"{len(ann)} common complete years. A short record; trends describe this window and are not climate-change attribution.")

with tabs[2]:
    scale = st.selectbox("SPI accumulation", [1, 3, 6, 12], 1)

    @st.cache_resource(show_spinner="Computing SPI from both products…")
    def _spi(sc, n1, n2):
        return rc.spi_agreement(da, im, sc)
    S = _spi(scale, imerg_cache_count(), len(list((config.CACHE_DIR / "chirps_monthly").glob("*.tif")))); s = S["summary"]
    k1, k2, k3 = st.columns(3); k1.metric("Median cell correlation", f"{s['median_cell_r']:.2f}"); k2.metric("Drought-month agreement (CSI)", f"{s['csi']:.2f}"); k3.metric("Drought freq. CHIRPS / IMERG", f"{s['freq_a']:.1f}% / {s['freq_b']:.1f}%")
    st.caption(f"SPI baseline {config.IMERG_BASELINE[0]}–{config.IMERG_BASELINE[1]} (IMERG's record is short, so this is not the 30-year baseline). Months with SPI ≤ −1: both {s['hits']}, only CHIRPS {s['only_a']}, only IMERG {s['only_b']}.")
    w = st.radio("Map", ["Correlation of the two SPI series", "Drought frequency difference (CHIRPS − IMERG, % of months)"], horizontal=True)
    if w.startswith("Corr"): st_folium(raster_overlay_map(S["maps"]["r"], sel, w, "r", cmap="RdYlGn", vmin=0, vmax=1, opacity=opacity, source="SPI recomputed"), height=420, use_container_width=True, returned_objects=[], key="spr")
    else: st_folium(raster_overlay_map(S["maps"]["freq_a"] - S["maps"]["freq_b"], sel, w, "% of months", diverging=True, opacity=opacity, source="SPI recomputed"), height=420, use_container_width=True, returned_objects=[], key="spf")
    st.session_state["imerg_spi"] = s

with tabs[3]:
    if imerg_daily_count() == 0 or daily_cache_count() == 0:
        st.info("Daily comparison needs IMERG daily (retrieve above) and CHIRPS daily (Climate Variability and Change page). Nothing is estimated in their place.")
    else:
        cd, idd = get_daily(daily_cache_count()), get_imerg_daily(imerg_daily_count())
        a_, b_ = xc.joint(cd, idd); n_days = int(a_.sizes["time"])
        if n_days < 30: st.warning(f"Only {n_days} overlapping days; statistics would be unreliable.")
        else:
            d_area = rc.daily_area(cd, idd, masks[area])
            c1, c2, c3 = st.columns(3)
            c1.metric("Overlapping days", f"{n_days}"); c2.metric("Daily area-mean correlation", f"{d_area.corr().iloc[0, 1]:.2f}"); c3.metric("Bias (CHIRPS − IMERG)", f"{(d_area['CHIRPS'] - d_area['IMERG']).mean():+.2f} mm/day")
            cat = rc.categorical(a_.values.reshape(n_days, -1)[:, masks[area].ravel()], b_.values.reshape(n_days, -1)[:, masks[area].ravel()])
            st.subheader("Event detection (cells pooled; CHIRPS vs IMERG as reference)")
            st.dataframe(cat.style.format({"POD": "{:.2f}", "FAR": "{:.2f}", "CSI": "{:.2f}", "frequency_bias": "{:.2f}"}, na_rep="–"), width="stretch")
            st.caption("POD = share of IMERG events CHIRPS also shows; FAR = share of CHIRPS events IMERG does not; frequency bias > 1 means CHIRPS has more events than IMERG. Neither product is the truth.")
            ex = rc.annual_extremes(d_area)
            if len(ex): st.plotly_chart(go.Figure([go.Bar(x=ex.index, y=ex[k], name=k) for k in ex]).update_layout(barmode="group", height=280, title="RX1day of the area-mean daily rainfall (complete years)", yaxis_title="mm/day", margin=dict(l=10, r=10, t=40, b=10)), width="stretch")
            st.subheader("Largest CHIRPS area-mean days and the IMERG value"); te = rc.top_events(d_area, 10); st.dataframe(te.style.format("{:.1f}"), width="stretch")
            days = list(pd.DatetimeIndex(a_.time.values)); day = st.select_slider("Day", options=days, value=te.index[0] if te.index[0] in days else days[-1], format_func=lambda t: f"{t:%Y-%m-%d}")
            m1, m2 = st.columns(2)
            vmx = float(np.nanmax([a_.sel(time=day).values, b_.sel(time=day).values]) or 1)
            for col, arr, nm in ((m1, a_, "CHIRPS"), (m2, b_, "IMERG")):
                with col: st_folium(raster_overlay_map(arr.sel(time=day), sel, f"{nm} {day:%Y-%m-%d}", "mm/day", vmin=0, vmax=vmx, opacity=opacity, source=nm), height=330, use_container_width=True, returned_objects=[], key=f"dm{nm}")
            st.session_state["imerg_cat"] = cat

with tabs[4]:
    st.subheader("What this means (computed from the numbers above)")
    s_ = st.session_state.get("imerg_spi"); ann_ = rc.annual_table(da, im, masks[area]); tr_ = rc.trend_compare(ann_)
    if s_ is not None:
        for t in rc.recommendations_rain(tab_m.loc[area], s_, tr_, st.session_state.get("imerg_cat")): st.markdown(f"- {t}")
        from modules.summaries import save_summary
        _kp = rc.recommendations_rain(tab_m.loc[area], s_, tr_, st.session_state.get("imerg_cat"))
        _tbl = [("Monthly agreement, CHIRPS vs IMERG", tab_m), ("Annual totals (complete common years)", ann_), ("Annual-rainfall trend by product", tr_)]
        if st.session_state.get("imerg_cat") is not None: _tbl.append(("Daily event detection (CHIRPS vs IMERG)", st.session_state["imerg_cat"]))
        save_summary("imerg_crosscheck", "Rainfall cross-check (CHIRPS vs GPM IMERG)", area, dict(spi_baseline=f"{config.IMERG_BASELINE[0]}-{config.IMERG_BASELINE[1]}"), _kp, _tbl,
                     banner="Both products are gauge-adjusted satellite estimates: agreement indicates consistency, not accuracy.")
    else: st.caption("Open the Drought (SPI) tab first to compute the SPI agreement.")
    d1, d2 = st.columns(2)
    d1.download_button("Monthly agreement table (CSV)", tab_m.to_csv().encode(), "chirps_vs_imerg_monthly.csv")
    d2.download_button("Annual totals (CSV)", ann_.to_csv().encode(), "chirps_vs_imerg_annual.csv")
    cm = xc.cell_maps(da, im)
    d1.download_button("Relative bias map (GeoTIFF)", mp.to_geotiff_bytes(cm["rel_bias_pct"], "%", "CHIRPS vs IMERG", "common months", "relative bias"), "chirps_imerg_rel_bias.tif", "image/tiff")
provenance_panel(["CHIRPS v2.0 monthly", "GPM IMERG V07 (Final Run)"] + (["CHIRPS v2.0 daily"] if daily_cache_count() else []))
