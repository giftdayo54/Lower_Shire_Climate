import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from datetime import date
from shapely.geometry import mapping
from streamlit_folium import st_folium
import config
from pages._common import require_data
from modules import wapor, wapor_analysis as wa, et_crosscheck as xc, mapping as mp
from modules.gee_connection import init_ee
from utils.aoi import choose_aois, utm_area_km2
from utils.helpers import (get_districts, provenance_panel, wapor_cache_count, wapor_versions, get_wapor, get_mod16, mod16_cache_count, get_era5, era5_cache_count, cache_count)
from modules.evapotranspiration import regrid_to
from utils.visualization import raster_overlay_map

st.title("WaPOR Evapotranspiration and Biomass")
st.info("FAO WaPOR Level 1 (about 250 m, dekadal): actual ET (and reference ET in v3, net primary production in v2). **Model estimates, not measurements**, at a resolution that does not resolve fields. "
        "v2 (2009–March 2023) and v3 (2018–present) are different processing generations and are never mixed; carbon water productivity (NPP per unit ET) is a landscape indicator, not a yield-based crop water productivity.")
da, masks = require_data(); gdf = get_districts()

with st.expander("Retrieve WaPOR monthly totals (Earth Engine)", expanded=not wapor_versions()):
    ok, msg = init_ee(); (st.success if ok else st.warning)(msg)
    st.write({v: f"{wapor_cache_count(v)} years cached" for v in ("v3", "v2")})
    c1, c2 = st.columns(2)
    for col, v in ((c1, "v3"), (c2, "v2")):
        if col.button(f"Retrieve / update {config.WAPOR[v]['label']}", disabled=not ok):
            bar = st.progress(0.0); r = wapor.fetch_wapor(da, v, progress=lambda f, y: bar.progress(f, text=f"WaPOR {v} {y}"))
            st.success(f"{v}: {len(r['ok'])} years available"); [st.warning(f"{y}: {e}") for y, e in r["failed"][:3]]; st.cache_resource.clear()

tabs = st.tabs(["Maps and seasons", "Cross-check ET products", "Field AOIs (dekadal)", "Method and limits"])
vers = wapor_versions()
area = st.sidebar.selectbox("Area", ["Lower Shire", "Chikwawa", "Nsanje"]); opacity = st.sidebar.slider("Raster opacity", 0.1, 1.0, 0.8)
sel = gdf if area == "Lower Shire" else gdf[gdf.district == area]
if vers:
    ver = st.sidebar.radio("WaPOR version", vers, format_func=lambda v: config.WAPOR[v]["label"])
    n = wapor_cache_count(ver); et = get_wapor("et", ver, n); ret = get_wapor("ret", ver, n); npp = get_wapor("npp", ver, n)
    st.sidebar.caption(f"{ver}: ET" + (", reference ET" if ret is not None else "") + (", NPP" if npp is not None else ""))

with tabs[0]:
    if not vers: st.info("Retrieve WaPOR first (above). Nothing is estimated in its place.")
    else:
        opts = {"ET (mm/month)": et}
        if ret is not None: opts["Relative ET (ET/RET)"] = wa.relative_et(et, ret)
        if npp is not None: opts["NPP (g/m²/month)"] = npp
        name = st.selectbox("Layer", list(opts)); arr = opts[name]
        valid = [t for t in pd.DatetimeIndex(arr.time.values) if np.isfinite(arr.sel(time=t).values[masks[area]]).any()]
        d_ = st.select_slider("Month", options=valid, value=valid[-1], format_func=lambda t: f"{t:%Y-%m}")
        un = {"ET (mm/month)": "mm/month", "Relative ET (ET/RET)": "ratio", "NPP (g/m²/month)": "g/m²/month"}[name]
        st_folium(raster_overlay_map(arr.sel(time=d_), sel, f"WaPOR {ver} {name}, {d_:%Y-%m}", un, cmap="RdYlGn" if "Relative" in name else "YlGnBu", vmin=0, vmax=1.2 if "Relative" in name else None, opacity=opacity, source=config.WAPOR[ver]["label"]),
                  height=440, use_container_width=True, returned_objects=[], key="wmap")
        ts = pd.Series(np.nanmean(arr.values[:, masks[area]], axis=1), index=pd.DatetimeIndex(arr.time.values)).dropna()
        st.plotly_chart(go.Figure(go.Scatter(x=ts.index, y=ts.values, mode="lines")).update_layout(height=260, title=f"{name}, {area} mean", margin=dict(l=10, r=10, t=40, b=10)), width="stretch")
        st.download_button("Map for this month (GeoTIFF)", mp.to_geotiff_bytes(arr.sel(time=d_), un, config.WAPOR[ver]["label"], f"{d_:%Y-%m}", name), f"wapor_{ver}_{d_:%Y%m}.tif", "image/tiff")
        st.subheader("Seasonal totals and carbon water productivity")
        c1, c2 = st.columns(2); sm_ = c1.number_input("Season start month", 1, 12, config.RAINY_SEASON[0]); em_ = c2.number_input("Season end month", 1, 12, config.RAINY_SEASON[1])
        if npp is None:
            st.info(f"{config.WAPOR[ver]['label']} has no NPP in this app, so productivity needs WaPOR v2 (2009–March 2023). Seasonal ET totals are shown instead.")
            se = wa.season_stack(et, sm_, em_)
            tt = pd.DataFrame({d: [float(np.nanmean(se.sel(year=y).values[masks[d]])) for y in se.year.values] for d in ("Chikwawa", "Nsanje")}, index=se.year.values).rename_axis("season start year")
            st.dataframe(tt.style.format("{:.0f}"), width="stretch"); st.caption("Season ET totals (mm), complete seasons only.")
        else:
            pm = wa.productivity_maps(et, npp, sm_, em_)
            if pm["et"].sizes["year"] == 0: st.warning("No complete common seasons.")
            else:
                yrs = list(pm["et"].year.values); y_ = st.selectbox("Season starting in", yrs[::-1])
                w = st.radio("Map", ["Carbon water productivity (kg C/m³)", "Season ET (mm)", "Season NPP (g/m²)"], horizontal=True)
                m_, u_ = {"Carbon water productivity (kg C/m³)": (pm["cwp"], "kg C/m³"), "Season ET (mm)": (pm["et"], "mm"), "Season NPP (g/m²)": (pm["npp"], "g/m²")}[w]
                st_folium(raster_overlay_map(m_.sel(year=y_), sel, f"{w}, season {y_}", u_, cmap="YlGn", vmin=0, opacity=opacity, source=config.WAPOR[ver]["label"]), height=420, use_container_width=True, returned_objects=[], key="wcwp")
                dp = wa.district_productivity(pm, masks); st.dataframe(dp.style.format({"ET_mm": "{:.0f}", "NPP_g_m2": "{:.0f}", "CWP_kgC_m3": "{:.2f}"}), width="stretch")
                st.download_button("Season productivity (CSV)", dp.to_csv(index=False).encode(), f"wapor_{ver}_season_productivity.csv")
                st.caption("CWP = seasonal NPP (g C/m²) ÷ seasonal ET (mm) = kg C per m³ of evapotranspired water. It describes landscape carbon uptake per unit water, not crop yield.")

with tabs[1]:
    if not vers: st.info("Retrieve WaPOR first.")
    else:
        others = {}
        if mod16_cache_count(): others["MOD16"] = get_mod16("et", mod16_cache_count())
        if era5_cache_count(): others["ERA5-Land"] = regrid_to(get_era5("aet", era5_cache_count()), da)
        if not others: st.info("Needs MOD16 (PET and ET Cross-check page) and/or ERA5-Land AET (Water Balance page) to compare against.")
        else:
            tabs_ = wa.pair_tables(et, others, masks)
            fmt = {"Mean candidate (mm/mo)": "{:.0f}", "Bias (mm/mo)": "{:+.1f}", "Relative bias (%)": "{:+.1f}", "RMSE (mm/mo)": "{:.0f}", "r (monthly)": "{:.2f}", "r (anomalies)": "{:.2f}", "KGE": "{:.2f}", "Months": "{:.0f}"}
            for k, t in tabs_.items():
                st.subheader(f"WaPOR {ver} ET vs {k}"); st.dataframe(t.rename(columns={"Mean candidate (mm/mo)": "Mean WaPOR (mm/mo)"}).style.format({("Mean WaPOR (mm/mo)" if c.startswith("Mean cand") else c): v for c, v in fmt.items()} | {f"Mean {k} (mm/mo)": "{:.0f}"}, na_rep="–"), width="stretch")
            cyc = pd.DataFrame({"WaPOR": xc.seasonal_cycle(et, list(others.values())[0], masks[area])["ERA5-Land"]})
            for k, v in others.items(): cyc[k] = xc.seasonal_cycle(et, v, masks[area])["MOD16"]
            st.plotly_chart(go.Figure([go.Scatter(x=cyc.index, y=cyc[c], name=c, mode="lines+markers") for c in cyc]).update_layout(height=300, title=f"Mean monthly ET, {area} (each product on months shared with WaPOR)", xaxis_title="Month", yaxis_title="mm", margin=dict(l=10, r=10, t=40, b=10)), width="stretch")
            ref = st.selectbox("Map against", list(others)); cm = xc.cell_maps(et, others[ref])
            st_folium(raster_overlay_map(cm["rel_bias_pct"].clip(-60, 60), sel, f"WaPOR vs {ref}: relative bias", "%", diverging=True, vmax=60, opacity=opacity, source="common months"), height=420, use_container_width=True, returned_objects=[], key="wrb")
            st.subheader("What this means (computed from the numbers above)")
            kp = wa.recommendations(tabs_, area)
            for t in kp: st.markdown(f"- {t}")
            from modules.summaries import save_summary
            _dp = wa.district_productivity(wa.productivity_maps(et, npp, config.RAINY_SEASON[0], config.RAINY_SEASON[1]), masks) if npp is not None else None
            save_summary("wapor", f"WaPOR ET cross-check ({config.WAPOR[ver]['label']})", area, dict(version=ver), kp,
                         [(f"WaPOR vs {k}", t) for k, t in tabs_.items()] + ([("Season productivity (Nov-Apr)", _dp.round(2))] if _dp is not None and len(_dp) else []),
                         banner="WaPOR is a model estimate at ~250 m; agreement with other products indicates consistency, not accuracy.")

with tabs[2]:
    st.write("Dekadal ET, reference ET and NPP for field polygons (e.g. sugarcane blocks). A 250 m pixel is far larger than a field: use blocks of several hectares, and treat results as the surrounding landscape signal.")
    ok2, _ = init_ee()
    if not ok2: st.info("Needs Earth Engine (see docs/GEE_AUTH.md).")
    else:
        import ee
        aoi_gdf = choose_aois(gdf, "wapor_aoi")
        if aoi_gdf is not None:
            areas = {r["aoi"]: utm_area_km2(r.geometry) for _, r in aoi_gdf.iterrows()}
            st.dataframe(pd.DataFrame({"Area (km²)": areas}).style.format("{:,.2f}"), width="stretch")
            v2 = st.radio("Version", ["v3", "v2"], horizontal=True, format_func=lambda v: config.WAPOR[v]["label"], key="aoi_ver")
            lo = date(config.WAPOR_START_YEAR[v2], 1, 1); hi = date(2023, 3, 1) if v2 == "v2" else date.today()
            rng = st.date_input("Date range", (max(lo, date(hi.year - 2, 1, 1)), hi), min_value=lo, max_value=hi)
            if isinstance(rng, tuple) and len(rng) == 2 and st.button("Retrieve dekadal series", type="primary"):
                geoms = {r["aoi"]: ee.Geometry(mapping(r.geometry)) for _, r in aoi_gdf.iterrows()}
                bar = st.progress(0.0)
                try:
                    dek = wapor.aoi_dekads(ee, geoms, v2, rng[0].isoformat(), rng[1].isoformat(), progress=lambda f, t: bar.progress(f, text=t))
                    st.session_state["wapor_aoi"] = dict(dek=dek, ver=v2)
                except Exception as e:
                    st.error(f"Earth Engine error: {type(e).__name__}: {e}")
            S = st.session_state.get("wapor_aoi")
            if S is not None and len(S["dek"]):
                dek, v2 = S["dek"], S["ver"]; mon = wa.aoi_monthly(dek); names = sorted(dek["aoi"].unique())
                pick = st.multiselect("Areas to plot", names, default=names[:3])
                fig = go.Figure()
                for a in pick:
                    g = dek[dek.aoi == a]; fig.add_trace(go.Scatter(x=g["date"], y=g["et"], name=f"{a} ET", mode="lines+markers"))
                    if "ret" in g: fig.add_trace(go.Scatter(x=g["date"], y=g["ret"], name=f"{a} reference ET", mode="lines", line=dict(dash="dot")))
                fig.update_layout(height=340, yaxis_title="mm/day (dekad mean)", hovermode="x unified", margin=dict(l=10, r=10, t=20, b=10)); st.plotly_chart(fig, width="stretch")
                if "relative_et" in mon:
                    st.plotly_chart(go.Figure([go.Scatter(x=g["month"], y=g["relative_et"], name=a, mode="lines+markers") for a, g in mon[mon.aoi.isin(pick)].groupby("aoi")]).update_layout(height=280, yaxis_title="ET / reference ET (monthly)", margin=dict(l=10, r=10, t=20, b=10)), width="stretch")
                    st.caption("Relative ET near 1 means ET meets atmospheric demand; persistently low values indicate water or vegetation limitation (reference ET is coarse, so use as an indicator).")
                sp = wa.aoi_season_productivity(mon, config.RAINY_SEASON[0], config.RAINY_SEASON[1])
                if len(sp): st.subheader("Season totals (Nov–Apr, complete seasons)"); st.dataframe(sp.style.format("{:.2f}", subset=[c for c in sp.columns if c not in ("aoi", "season_start_year")]), width="stretch")
                c1, c2 = st.columns(2); c1.download_button("Dekadal series (CSV)", dek.to_csv(index=False).encode(), "wapor_aoi_dekadal.csv"); c2.download_button("Monthly totals (CSV)", mon.to_csv(index=False).encode(), "wapor_aoi_monthly.csv")
            elif S is not None: st.warning("No WaPOR values were returned for these areas and dates.")

with tabs[3]:
    st.markdown("""
**Product.** WaPOR Level 1 provides, at about 250 m: actual evapotranspiration and interception (AETI, an ETLook-based model), reference ET (v3, coarse) and net primary production (v2). Dekad values are *mean daily* rates (scale 0.1 for ET and reference ET, 0.001 for NPP);
a month's total is the sum over its three dekads of rate × days in the dekad (dekads start on the 1st, 11th and 21st). The app checks the dekad start dates before aggregating and keeps only months with all three dekads.

**Versions.** v3 (2018–present) and v2 (2009–March 2023) are separate generations; the app never splices them. v3 has no NPP collection configured, so carbon water productivity uses v2 only. Anomalies use short baselines (v3 2018–2023, v2 2010–2021) and are indicative.

**Carbon water productivity.** Seasonal NPP (g C/m²) ÷ seasonal ET (mm) = kg C per m³ of ET (1 mm over 1 m² = 1 L). It is a landscape indicator of carbon uptake per unit water, not yield per unit water; yield-based crop water productivity needs field yield data.

**Limits.** Model outputs, not measurements; 250 m cannot resolve fields (use block-scale polygons); irrigation is captured only through its satellite signature; check NPP units against the FAO methodology before publishing.
""")
provenance_panel(["FAO WaPOR v3 (AETI, RET)"] * (not vers or "v3" in vers) + ["FAO WaPOR v2 (AETI, NPP)"] * ("v2" in vers))
