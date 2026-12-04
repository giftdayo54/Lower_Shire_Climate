import json
from datetime import date, timedelta
import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
import folium
from shapely.geometry import mapping
from streamlit_folium import st_folium
import config
from modules import sar_flood as sf
from modules.gee_connection import init_ee
from utils.geospatial import region_bounds
from utils.helpers import get_districts, provenance_panel, cache_count

st.title("Sentinel-1 Flood Monitor")
st.error("**Remotely sensed flood extent.** Open-water extent derived from Sentinel-1 radar by threshold change detection. It is not a modelled "
         "(hydraulic) or forecast flood map, not an official flood declaration, and is not validated unless you supply reference data.")
st.dataframe(pd.DataFrame({"Type": ["Observed (gauges)", "Remotely sensed", "Modelled", "Forecast"],
                           "In this module": ["not included", "Sentinel-1 (this page)", "not included (reserved for hydraulic model output)", "not included"]}).set_index("Type"), width="stretch")

gdf = get_districts()
ok, msg = init_ee(); (st.success if ok else st.warning)(msg)
if not ok:
    st.info("This module processes Sentinel-1 in Earth Engine and has no substitute data source. Set up Earth Engine (docs/GEE_AUTH.md) to use it.")
    st.stop()
import ee
geoms = {"Lower Shire": ee.Geometry(mapping(gdf.geometry.union_all() if hasattr(gdf.geometry, "union_all") else gdf.unary_union))}
for _, r in gdf.iterrows():
    geoms[r["district"]] = ee.Geometry(mapping(r.geometry))
region = geoms["Lower Shire"]; bounds = region_bounds(gdf, 0.0)


@st.cache_data(show_spinner="Checking the latest Sentinel-1 acquisition…", ttl=3600)
def latest_s1():
    t = ee.ImageCollection(config.S1_COLLECTION).filterBounds(region).filter(ee.Filter.eq("instrumentMode", "IW")).aggregate_max("system:time_start").getInfo()
    return pd.Timestamp(t, unit="ms").date()


last = latest_s1()
tabs = st.tabs(["1 Windows", "2 Run", "3 Map", "4 Results", "5 Event monitor", "Method and limits"])

with tabs[0]:
    st.caption(f"Latest Sentinel-1 IW acquisition over the Lower Shire in Earth Engine: **{last}**.")
    c1, c2 = st.columns(2)
    ev = c1.date_input("Event window", (last - timedelta(days=11), last), max_value=last)
    d_ref = sf.default_reference_window(ev[1] if isinstance(ev, tuple) and len(ev) == 2 else last)
    rf = c2.date_input("Reference window (should be dry and not flooded)", (date.fromisoformat(d_ref[0]), date.fromisoformat(d_ref[1])))
    pol = st.radio("Polarisation", ["VV", "VH"], horizontal=True, help="VV is standard for open water; VH is less sensitive to wind roughening.")
    if isinstance(ev, tuple) and len(ev) == 2 and isinstance(rf, tuple) and len(rf) == 2:
        if st.button("List Sentinel-1 acquisitions in both windows"):
            with st.spinner("Querying Earth Engine…"):
                ra_, ea_ = sf.acquisitions(ee, region, rf[0].isoformat(), rf[1].isoformat(), pol), sf.acquisitions(ee, region, ev[0].isoformat(), ev[1].isoformat(), pol)
            st.session_state["acq"] = dict(ref=ra_, evt=ea_, ev=ev, rf=rf, pol=pol, pas=sf.choose_pass(ra_, ea_))
    A = st.session_state.get("acq")
    if A:
        st.write(f"Reference window: **{len(A['ref'])}** acquisitions · Event window: **{len(A['evt'])}** acquisitions")
        if A["pas"] is None:
            st.error("No orbit pass has acquisitions in BOTH windows, so before/after images cannot be compared consistently. Widen the windows or change dates. Nothing is substituted.")
        else:
            st.success(f"Pass direction with images in both windows: {A['pas']} (used by default so geometry is consistent).")
        a, b = st.columns(2); a.dataframe(A["ref"].tail(15), width="stretch"); b.dataframe(A["evt"], width="stretch")

with tabs[1]:
    A = st.session_state.get("acq")
    if not A or A["pas"] is None:
        st.info("List acquisitions first (tab 1) and make sure a pass has images in both windows.")
    else:
        c1, c2, c3 = st.columns(3)
        pas = c1.selectbox("Orbit pass", ["DESCENDING", "ASCENDING"], index=0 if A["pas"] == "DESCENDING" else 1)
        diff = c2.slider("Change threshold (dB, after − before below)", -8.0, -1.0, -3.0, 0.5)
        water = c3.slider("Open-water threshold (dB)", -22.0, -10.0, -15.0, 0.5)
        c1, c2, c3 = st.columns(3)
        speck = c1.slider("Speckle filter radius (m)", 0, 150, 50, 10); slope = c2.slider("Exclude slope above (°)", 1.0, 15.0, 5.0, 0.5); occ = c3.slider("Permanent water: JRC occurrence ≥ (%)", 50, 100, 90, 5)
        c1, c2 = st.columns(2); minpx = c1.slider("Minimum connected pixels", 1, 50, 8); scale = c2.select_slider("Statistics scale (m)", [20, 30, 50, 100], 30)
        p = sf.FloodParams(A["ev"][0].isoformat(), A["ev"][1].isoformat(), A["rf"][0].isoformat(), A["rf"][1].isoformat(), pas, A["pol"], diff, water, speck, slope, occ, minpx, scale)
        errs = p.validate()
        for e in errs: st.error(e)
        if not errs and st.button("Run flood detection", type="primary"):
            with st.spinner("Building the analysis and computing district statistics (can take a minute or two)…"):
                try:
                    imgs = sf.build_flood(ee, region, p)
                    stats = sf.compute_stats(ee, imgs, geoms, p)
                    st.session_state["flood"] = dict(p=p, imgs=imgs, stats=stats, tiles=None)
                    from modules.summaries import save_summary
                    save_summary("sar_flood", "Sentinel-1 flood extent (remotely sensed)", "Lower Shire", dict(p.__dict__), sf.key_points(stats, p),
                                 [("Flood statistics (km², % and counts as labelled)", stats)],
                                 banner="REMOTELY SENSED open-water flood extent from Sentinel-1 by threshold change detection. Not a modelled or forecast flood map, not an official flood declaration, and not validated against reference data. "
                                        "Flooded vegetation (including sugarcane) is under-detected, so flooded cropland is a minimum.")
                    st.success("Done. See the Map and Results tabs.")
                except Exception as e:
                    st.error(f"Earth Engine error: {type(e).__name__}: {e}")

F = st.session_state.get("flood")

with tabs[2]:
    if not F: st.info("Run the detection first.")
    else:
        imgs, p = F["imgs"], F["p"]
        if F["tiles"] is None:
            def url(img, vis): return img.getMapId(vis)["tile_fetcher"].url_format
            with st.spinner("Preparing map layers…"):
                F["tiles"] = {
                    f"Sentinel-1 {p.polarization} after (dB)": (url(imgs["after"], dict(min=-25, max=0)), False),
                    f"Sentinel-1 {p.polarization} before (dB)": (url(imgs["before"], dict(min=-25, max=0)), False),
                    "Change (after − before, dB)": (url(imgs["diff"], dict(min=-8, max=8, palette=["#b2182b", "#f7f7f7", "#2166ac"])), False),
                    "Permanent water (JRC, masked out)": (url(imgs["permanent"].selfMask(), dict(palette=["#08306b"])), True),
                    "Water in reference window (excluded)": (url(imgs["preexisting"].selfMask(), dict(palette=["#9ecae1"])), True),
                    "REMOTELY SENSED FLOOD EXTENT (Sentinel-1)": (url(imgs["flood"].selfMask(), dict(palette=["#e6194b"])), True)}
        minx, miny, maxx, maxy = gdf.total_bounds
        m = folium.Map(location=[(miny + maxy) / 2, (minx + maxx) / 2], zoom_start=9, tiles="OpenStreetMap")
        for name, (u, show) in F["tiles"].items():
            folium.TileLayer(tiles=u, attr="Copernicus Sentinel-1 / JRC GSW via Google Earth Engine", name=name, overlay=True, show=show, opacity=0.8).add_to(m)
        folium.GeoJson(gdf.to_json(), name="Districts", style_function=lambda f: dict(color="#222", weight=2, fillOpacity=0), tooltip=folium.GeoJsonTooltip(["district"])).add_to(m)
        folium.LayerControl(collapsed=False).add_to(m)
        st_folium(m, height=560, use_container_width=True, returned_objects=[], key="floodmap")
        st.caption(f"Event {p.event_start} to {p.event_end}; reference {p.ref_start} to {p.ref_end}; {p.orbit_pass} {p.polarization}. Red = newly inundated open water (remotely sensed). "
                   "Areas Sentinel-1 did not observe are blank, not dry.")

with tabs[3]:
    if not F: st.info("Run the detection first.")
    else:
        p, stats = F["p"], F["stats"]
        st.subheader("Flood statistics")
        st.dataframe(stats.style.format("{:,.1f}", na_rep="–"), width="stretch")
        low = stats[stats["Observed by S1 (% of area)"] < 90]
        if len(low): st.warning("Sentinel-1 observed less than 90% of: " + ", ".join(low.index) + ". Flooded areas there are minimums, not totals.")
        st.caption("Areas are estimated by sampling the 10 m result every few tens of metres (statistics scale). Population is the WorldPop count in 100 m cells weighted by the flooded fraction "
                   "of each cell. Flooded cropland uses ESA WorldCover 2021 (irrigated cane counts as cropland); flooded vegetation is largely not detected, so cropland losses are minimums.")
        fig = go.Figure(go.Bar(x=stats.index, y=stats["Flooded area (km²)"])); fig.update_layout(height=280, yaxis_title="km²", margin=dict(l=10, r=10, t=20, b=10)); st.plotly_chart(fig, width="stretch")
        st.download_button("Download statistics (CSV)", stats.to_csv().encode(), "sar_flood_stats.csv")
        A = st.session_state.get("acq")
        rec = sf.run_record(p, A["ref"], A["evt"]) if A else json.dumps(dict(parameters=p.__dict__), indent=2)
        st.download_button("Download run record (JSON: parameters + image IDs)", rec.encode(), "sar_flood_run_record.json")
        st.subheader("Rainfall context (CHIRPS, if retrieved)")
        if cache_count():
            from utils.helpers import get_chirps
            from modules import rainfall_analysis as ra
            da, masks = get_chirps(cache_count()); dfm = ra.district_series(da, masks); t1 = pd.Timestamp(p.event_end)
            sub = dfm.loc[t1 - pd.DateOffset(months=5):t1.replace(day=1), ["Chikwawa", "Nsanje"]]
            if len(sub) and sub.index.max() < t1.replace(day=1): st.caption(f"CHIRPS monthly ends {sub.index.max():%Y-%m}; the event month is not yet available.")
            st.plotly_chart(go.Figure([go.Bar(x=sub.index, y=sub[c], name=c) for c in sub]).update_layout(height=260, yaxis_title="mm/month", margin=dict(l=10, r=10, t=20, b=10)), width="stretch")
        else: st.caption("Retrieve CHIRPS on the main page to see rainfall preceding the event.")
        st.subheader("Threshold sensitivity")
        st.caption("Flooded area under alternative thresholds (Lower Shire, coarser scale). A wide spread means the estimate is threshold-dependent.")
        if st.button("Run sensitivity analysis (9 runs)"):
            rows, bar = [], st.progress(0.0)
            grid = sf.sensitivity_grid(p)
            for i, q in enumerate(grid):
                q.scale_m = max(q.scale_m, 60)
                try:
                    r = sf.quick_area(ee, sf.build_flood(ee, region, q), {"Lower Shire": geoms["Lower Shire"]}, q.scale_m)
                    rows.append(dict(change_db=q.diff_db, water_db=q.water_db, flooded_km2=float(r.iloc[0, 0])))
                except Exception as e:
                    rows.append(dict(change_db=q.diff_db, water_db=q.water_db, flooded_km2=np.nan))
                bar.progress((i + 1) / len(grid))
            sens = pd.DataFrame(rows).pivot(index="change_db", columns="water_db", values="flooded_km2")
            st.dataframe(sens.style.format("{:,.1f}", na_rep="failed"), width="stretch")
            vals = sens.values[np.isfinite(sens.values)]
            if vals.size: st.write(f"Range across thresholds: **{vals.min():,.0f}–{vals.max():,.0f} km²**.")
        st.subheader("Download the flood raster")
        sc = st.select_slider("Raster scale (m)", [30, 60, 100], 60)
        w_km, h_km = (bounds[2] - bounds[0]) * 111.32 * np.cos(np.radians(16.5)), (bounds[3] - bounds[1]) * 110.57
        npx = (w_km * 1000 / sc) * (h_km * 1000 / sc); st.caption(f"About {npx / 1e6:.1f} million pixels (Earth Engine allows about 32 MB per direct download).")
        if st.button("Create GeoTIFF download link"):
            try:
                u = F["imgs"]["flood"].unmask(0).toByte().getDownloadURL(dict(scale=sc, region=ee.Geometry.Rectangle(list(bounds), "EPSG:4326", False), format="GEO_TIFF", crs="EPSG:4326"))
                st.link_button("Download flood extent GeoTIFF (1 = flooded)", u)
            except Exception as e:
                st.error(f"Could not create the download: {e}. Try a coarser scale.")

with tabs[4]:
    st.write("Flooded area through time with a fixed reference window and the thresholds chosen in tab 2.")
    A = st.session_state.get("acq")
    if not F or not A: st.info("Run the detection once first (it provides the reference window and thresholds).")
    else:
        c1, c2, c3 = st.columns(3)
        s0 = c1.date_input("From", F["p"].event_start and date.fromisoformat(F["p"].event_start) - timedelta(days=60), key="ms0"); s1 = c2.date_input("To", date.fromisoformat(F["p"].event_end), key="ms1")
        step = c3.select_slider("Window (days)", [6, 12, 24], 12)
        wins = sf.make_windows(s0, s1, step, step)
        st.caption(f"{len(wins)} windows (max 25). Windows without images in the chosen pass are skipped, not filled.")
        if st.button("Run event monitor"):
            rows, bar = [], st.progress(0.0)
            for i, (a, b) in enumerate(wins):
                q = sf.FloodParams(**{**F["p"].__dict__, "event_start": a, "event_end": b, "scale_m": max(F["p"].scale_m, 50)})
                try:
                    n = int(ee.ImageCollection(sf.s1_collection(ee, region, a, b, q.orbit_pass, q.polarization)).size().getInfo())
                    if n == 0: rows.append(dict(window=f"{a} to {b}", images=0)); bar.progress((i + 1) / len(wins)); continue
                    r = sf.quick_area(ee, sf.build_flood(ee, region, q), {k: geoms[k] for k in ("Chikwawa", "Nsanje")}, q.scale_m)
                    rows.append(dict(window=f"{a} to {b}", images=n, **{f"{k} flooded km²": float(r.loc[k, "Flooded area (km²)"]) for k in r.index}, **{f"{k} observed %": float(r.loc[k, "Observed by S1 (% of area)"]) for k in r.index}))
                except Exception as e:
                    rows.append(dict(window=f"{a} to {b}", images=-1))
                bar.progress((i + 1) / len(wins))
            ts = pd.DataFrame(rows); st.dataframe(ts, width="stretch")
            cols = [c for c in ts.columns if c.endswith("flooded km²")]
            if cols and ts[cols].notna().any().any():
                st.plotly_chart(go.Figure([go.Scatter(x=ts["window"], y=ts[c], name=c.replace(" flooded km²", ""), mode="lines+markers") for c in cols]).update_layout(height=320, yaxis_title="km²", margin=dict(l=10, r=10, t=20, b=10)), width="stretch")
            st.download_button("Download time series (CSV)", ts.to_csv(index=False).encode(), "sar_flood_timeseries.csv")
            st.caption("images = -1 means that window failed in Earth Engine. Low 'observed %' windows understate flooding.")

with tabs[5]:
    st.markdown("""
**Method.** Median Sentinel-1 backscatter (dB) of a dry *reference* window and of the *event* window from the **same orbit pass direction**; speckle is reduced with a
median filter. A pixel is flooded if the event backscatter is below the open-water threshold, it fell by more than the change threshold, it was not water in the reference window,
it is not permanent water (JRC occurrence), the slope is below the limit (radar shadow/steep terrain), and it belongs to a connected patch of at least the minimum size.

**Limitations that matter in the Lower Shire.**
- Flooded vegetation, including sugarcane and trees, often raises rather than lowers backscatter, so inundation under crops is **under-detected**; treat flooded cropland as a minimum.
- Wind-roughened water is missed; smooth dry sand, tarmac and some burnt or fallow ground can look like water (partly handled by the change test).
- Sentinel-1 images are snapshots; the peak may fall between acquisitions. Partial swath coverage is reported as *Observed by S1 (%)*.
- Thresholds are generic and not locally calibrated; use the sensitivity table, and validate against optical imagery, gauges, or field reports before relying on numbers.
- Urban and built-up flooding is poorly captured by single-polarisation thresholding.
- This module produces **observed (remotely sensed)** extent only. Modelled and forecast flood extents (for example HEC-HMS/HEC-RAS output) would be separate layers and are not part of it.
""")

provenance_panel(["Sentinel-1 GRD (SAR)", "JRC Global Surface Water", "Copernicus GLO-30 DEM", "ESA WorldCover 2021", "WorldPop population (100 m)"])
