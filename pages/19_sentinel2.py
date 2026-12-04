import io, json, os, tempfile, zipfile
from datetime import date
import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
import folium
import geopandas as gpd
from shapely.geometry import mapping
from streamlit_folium import st_folium
import config
from modules import sentinel2 as s2
from modules.gee_connection import init_ee
from utils.helpers import get_districts, provenance_panel, get_modis, veg_cache_count, get_chirps, cache_count

st.title("Sentinel-2 Indices")
st.caption("Field-scale NDVI, EVI and NDMI from Sentinel-2 L2A with cloud masking and contamination reporting. Complements MODIS (district scale, since 2000); "
           "the Sentinel-2 record is short, so anomalies are indicative.")
gdf = get_districts()
ok, msg = init_ee(); (st.success if ok else st.warning)(msg)
if not ok:
    st.info("This module processes Sentinel-2 in Earth Engine and has no substitute data source. Set up Earth Engine (docs/GEE_AUTH.md) to use it."); st.stop()
import ee

# ------------------------------------------------------------------ AOIs
def utm_area_km2(g):
    return gpd.GeoSeries([g], crs="EPSG:4326").to_crs("EPSG:32736").area.iloc[0] / 1e6

src = st.radio("Areas of interest", ["Districts (Chikwawa, Nsanje)", "Upload polygons (GeoJSON, zipped shapefile, GeoPackage)"], horizontal=True)
aoi_gdf = None
if src.startswith("Districts"):
    aoi_gdf = gdf[["district", "geometry"]].rename(columns={"district": "aoi"})
else:
    up = st.file_uploader("Polygon file", type=["geojson", "json", "zip", "gpkg"])
    if up is not None:
        try:
            with tempfile.TemporaryDirectory() as td:
                path = os.path.join(td, up.name); open(path, "wb").write(up.getvalue())
                g = gpd.read_file(f"zip://{path}" if up.name.endswith(".zip") else path)
            if g.crs is None: st.warning("No CRS in the file; assuming EPSG:4326.") ; g = g.set_crs("EPSG:4326")
            g = g.to_crs("EPSG:4326"); g = g[g.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
            if g.empty: st.error("No polygon features found."); st.stop()
            namecol = next((c for c in ("name", "Name", "NAME", "field", "id", "ID") if c in g.columns), None)
            g["aoi"] = g[namecol].astype(str) if namecol else [f"AOI {i + 1}" for i in range(len(g))]
            if g["aoi"].duplicated().any(): g["aoi"] = g["aoi"] + "_" + g.groupby("aoi").cumcount().astype(str)
            if len(g) > config.S2_MAX_AOIS: st.warning(f"Using the first {config.S2_MAX_AOIS} of {len(g)} polygons (Earth Engine response limits)."); g = g.head(config.S2_MAX_AOIS)
            aoi_gdf = g[["aoi", "geometry"]].reset_index(drop=True)
        except Exception as e:
            st.error(f"Could not read the file: {e}"); st.stop()
if aoi_gdf is None:
    st.info("Upload a polygon file to continue."); st.stop()
areas = {r["aoi"]: utm_area_km2(r.geometry) for _, r in aoi_gdf.iterrows()}
st.dataframe(pd.DataFrame({"Area (km²)": areas}).style.format("{:,.2f}"), width="stretch")
big = max(areas.values())
geoms = {r["aoi"]: ee.Geometry(mapping(r.geometry)) for _, r in aoi_gdf.iterrows()}
region = ee.Geometry(mapping(aoi_gdf.geometry.union_all() if hasattr(aoi_gdf.geometry, "union_all") else aoi_gdf.unary_union))

tabs = st.tabs(["Time series", "Maps", "Cross-sensor check (MODIS)", "Method and limits"])

with tabs[0]:
    c1, c2 = st.columns(2)
    rng = c1.date_input("Date range", (date.fromisoformat(config.S2_DEFAULT_START), date.today()), min_value=date(2017, 3, 28), max_value=date.today())
    scale = c2.select_slider("Statistics scale (m)", [10, 20, 30, 50, 100], 100 if big > 100 else 20, help="Smaller is more precise but slower; large polygons need 50–100 m.")
    c1, c2, c3 = st.columns(3)
    maxcl = c1.slider("Scene cloud pre-filter (%)", 20, 100, 80, 5); minv = c2.slider("Minimum cloud-free fraction in the AOI", 0.1, 1.0, 0.5, 0.05); minc = c3.slider("Minimum footprint coverage of the AOI", 0.3, 1.0, 0.8, 0.05)
    if big > 100 and scale < 50: st.warning("A polygon over 100 km² at this scale may be slow or hit Earth Engine limits; use 50–100 m.")
    if isinstance(rng, tuple) and len(rng) == 2:
        p = s2.S2Params(rng[0].isoformat(), rng[1].isoformat(), scale, maxcl, minv, minc)
        for e in p.validate(): st.error(e)
        if not p.validate() and st.button("Retrieve Sentinel-2 time series", type="primary"):
            bar = st.progress(0.0)
            try:
                raw = s2.aoi_timeseries(ee, geoms, p, progress=lambda f, q: bar.progress(f, text=f"Quarter {q}"))
                st.session_state["s2"] = dict(p=p, raw=raw, names=list(geoms))
            except Exception as e:
                st.error(f"Earth Engine error: {type(e).__name__}: {e}")
    S = st.session_state.get("s2")
    if S and len(S["raw"]):
        d = s2.clean(S["raw"], S["p"]); m = s2.monthly(d)
        st.write(f"**{len(d)}** acquisitions found; **{int(d['accepted'].sum())}** accepted (≥{S['p'].min_valid_frac:.0%} cloud-free, ≥{S['p'].min_coverage:.0%} coverage). Rejected acquisitions are reported, never filled.")
        ix = st.radio("Index", s2.INDICES, horizontal=True, format_func=str.upper)
        sel_aois = st.multiselect("AOIs to plot", S["names"], default=S["names"][:3])
        fig = go.Figure()
        for a in sel_aois:
            da_ = d[d.aoi == a]; fig.add_trace(go.Scatter(x=da_[~da_["accepted"]]["date"], y=da_[~da_["accepted"]][ix], mode="markers", marker=dict(color="#bbb", size=4), name=f"{a} rejected", showlegend=False))
            fig.add_trace(go.Scatter(x=da_[da_["accepted"]]["date"], y=da_[da_["accepted"]][ix], mode="markers", marker=dict(size=5), name=f"{a} accepted"))
            mm = m[m.aoi == a]; fig.add_trace(go.Scatter(x=mm["month"], y=mm[ix], mode="lines", name=f"{a} monthly median"))
        fig.update_layout(height=380, yaxis_title=ix.upper(), hovermode="x unified", margin=dict(l=10, r=10, t=20, b=10)); st.plotly_chart(fig, width="stretch")
        yrs = sorted(m["month"].dt.year.unique())
        if len(yrs) >= 3:
            b0, b1 = st.select_slider("Anomaly baseline years", yrs, (yrs[0], yrs[min(len(yrs) - 2, 4)]))
            z = s2.anomalies(m, (b0, b1)); fz = go.Figure()
            for a in sel_aois:
                zz = z[z.aoi == a]; fz.add_trace(go.Bar(x=zz["month"], y=zz[ix + "_z"], name=a))
            fz.update_layout(height=300, barmode="group", yaxis_title=f"{ix.upper()} z-score", margin=dict(l=10, r=10, t=20, b=10)); st.plotly_chart(fz, width="stretch")
            st.caption(f"Baseline {b0}–{b1} ({b1 - b0 + 1} years): a short baseline makes z-scores indicative only; calendar months with fewer than 3 baseline values are blank.")
        else: st.info("At least 3 years of data are needed for anomalies.")
        st.subheader("Cloud contamination"); st.dataframe(s2.cloud_report(d[d.aoi.isin(sel_aois)] if sel_aois else d).style.format({"accepted_pct": "{:.0f}", "mean_valid_frac": "{:.2f}"}), width="stretch")
        from modules.summaries import save_summary
        _last = m.sort_values("month").groupby("aoi").tail(6)[["aoi", "month", "ndvi", "evi", "ndmi", "n_acq"]].set_index("aoi"); _last = _last.assign(**{c: _last[c].round(3) for c in ("ndvi", "evi", "ndmi")})
        save_summary("sentinel2", "Sentinel-2 indices (field-scale time series)", None, dict(S["p"].__dict__), [f"{len(d)} acquisitions found over {len(S['names'])} area(s); {int(d['accepted'].sum())} accepted after cloud/coverage screening."],
                     [("Cloud contamination by calendar month", s2.cloud_report(d)), ("Latest monthly medians per area (up to 6 months)", _last)],
                     banner="Sentinel-2 L2A with SCL cloud masking; NDVI saturates over dense canopy; short record, so anomalies are indicative.")
        st.caption("Months with a low accepted share (usually the wet season) have sparse or missing observations.")
        z_all = s2.anomalies(m, (yrs[0], yrs[min(len(yrs) - 1, 4)])) if len(yrs) >= 3 else m
        a1, a2, a3 = st.columns(3)
        a1.download_button("Acquisitions (CSV)", d.to_csv(index=False).encode(), "s2_acquisitions.csv"); a2.download_button("Monthly medians (CSV)", z_all.to_csv(index=False).encode(), "s2_monthly.csv")
        a3.download_button("Run record (JSON)", s2.run_record(S["p"], S["names"], dict(accepted=int(d["accepted"].sum()), found=len(d))).encode(), "s2_run_record.json")
    elif S: st.warning("No Sentinel-2 acquisitions were returned for these areas and dates.")

with tabs[1]:
    st.write("Lazy 10 m layers for visual inspection (computed by Earth Engine as you pan; not stored).")
    c1, c2, c3 = st.columns(3)
    yr = c1.number_input("Year", 2019, date.today().year, date.today().year - 1); mo = c2.number_input("Month", 1, 12, 3)
    layer = c3.selectbox("Layer", ["True colour", "NDVI", "EVI", "NDMI", "NDVI anomaly vs baseline", "EVI anomaly vs baseline", "NDMI anomaly vs baseline"])
    bl0, bl1 = st.slider("Baseline years for anomaly layers", 2019, max(2020, int(yr) - 1), (2019, max(2020, min(int(yr) - 1, 2023)))) if "anomaly" in layer else (None, None)
    if st.button("Show map"):
        def url(img, vis): return img.getMapId(vis)["tile_fetcher"].url_format
        with st.spinner("Preparing layers…"):
            if layer == "True colour": u = url(s2.true_color(ee, region, int(yr), int(mo)), dict(min=0, max=3000, bands=["B4", "B3", "B2"]))
            elif "anomaly" in layer:
                ix = layer.split()[0].lower(); u = url(s2.anomaly_image(ee, region, int(yr), int(mo), list(range(bl0, bl1 + 1)), ix), dict(min=-0.3, max=0.3, palette=["#b2182b", "#f7f7f7", "#2166ac"]))
            else:
                ix = layer.lower(); u = url(s2.month_composite(ee, region, int(yr), int(mo)).select(ix), dict(min=0, max=0.9 if ix != "ndmi" else 0.6, palette=["#8c510a", "#f6e8c3", "#c7eae5", "#01665e"]))
        st.session_state["s2map"] = (u, f"{layer}, {int(yr)}-{int(mo):02d}")
    mp_ = st.session_state.get("s2map")
    if mp_:
        minx, miny, maxx, maxy = aoi_gdf.total_bounds
        m = folium.Map(location=[(miny + maxy) / 2, (minx + maxx) / 2], zoom_start=10, tiles="OpenStreetMap")
        folium.TileLayer(tiles=mp_[0], attr="Copernicus Sentinel-2 via Google Earth Engine", name=mp_[1], overlay=True, opacity=0.9).add_to(m)
        folium.GeoJson(aoi_gdf.to_json(), name="AOIs", style_function=lambda f: dict(color="#e6194b", weight=2, fillOpacity=0)).add_to(m); folium.LayerControl().add_to(m)
        st_folium(m, height=520, use_container_width=True, returned_objects=[], key="s2map_view"); st.caption(f"{mp_[1]}. Masked pixels (cloud, shadow, no data) are transparent. Anomaly layers use a short multi-year baseline of monthly medians.")
    if st.button("District means for this month (100 m)"):
        dg = {r["district"]: ee.Geometry(mapping(r.geometry)) for _, r in gdf.iterrows()}
        try: st.dataframe(s2.district_month_stats(ee, dg, int(yr), int(mo)).style.format("{:.3f}", na_rep="–"), width="stretch")
        except Exception as e: st.error(f"Earth Engine error: {e}")

with tabs[2]:
    S = st.session_state.get("s2")
    if not S or not len(S["raw"]): st.info("Retrieve the time series first (Time series tab).")
    elif veg_cache_count() == 0 or cache_count() == 0: st.info("Needs cached MODIS NDVI (Agricultural Drought page) to compare.")
    else:
        da_, masks = get_chirps(cache_count()); nd = get_modis("ndvi", veg_cache_count()); mons = s2.monthly(s2.clean(S["raw"], S["p"]))
        rows = {}
        for a in S["names"]:
            if a in masks:
                ser = pd.Series(np.nanmean(nd.values[:, masks[a]], axis=1), index=pd.DatetimeIndex(nd.time.values))
                rows[a] = s2.compare_with_modis(mons, ser, a, "ndvi")
        if rows:
            st.dataframe(pd.DataFrame(rows).T.style.format({"r": "{:.2f}", "r_anomaly": "{:.2f}", "bias": "{:+.3f}", "slope": "{:.2f}"}, na_rep="–"), width="stretch")
            st.caption("Monthly Sentinel-2 median NDVI vs MODIS 0.05° area-mean NDVI over the same district. Different sensors, bands, resolutions and masking give an offset and slope; the anomaly correlation tests whether both see the same month-to-month changes. Only districts available on the MODIS grid are compared.")
        else: st.info("The cross-sensor check is available for the district AOIs (it uses the MODIS grid masks).")

with tabs[3]:
    st.markdown("""
**Method.** L2A surface reflectance (harmonised collection). Pixels are kept if the Scene Classification Layer says vegetation, bare soil or water; cloud, shadow, cirrus, snow, saturated, dark and unclassified pixels are masked.
NDVI = (B8−B4)/(B8+B4); EVI = 2.5·(B8−B4)/(B8+6·B4−7.5·B2+1) (values outside −1…1 masked); NDMI = (B8−B11)/(B8+B11). For each acquisition and polygon the app takes the mean of valid pixels, the cloud-free fraction and the share of
the polygon covered by the image footprint; acquisitions below your thresholds are rejected and reported. Monthly values are medians of accepted acquisitions.

**Limitations.** SCL misses thin cloud and haze and sometimes over-masks bright surfaces, so wet-season gaps are common. NDVI saturates over dense canopy (mature sugarcane); EVI and NDMI respond better there. The record is about six years, so baselines are short.
A polygon mixing land covers blends them; use field-scale polygons for field-scale interpretation. Sentinel-2 and MODIS differ in bands, resolution and masking, so use the cross-sensor check before combining them.
""")
provenance_panel(["Sentinel-2 L2A (surface reflectance)"] + (["MODIS NDVI/EVI (MOD13Q1 v061)"] if veg_cache_count() else []))
