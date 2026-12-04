import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
import xarray as xr
import config
from streamlit_folium import st_folium
from pages._common import require_data
from modules import exposure as ex, mapping as mp
from modules.gee_connection import init_ee
from utils import layers as L
from utils.helpers import (get_districts, provenance_panel, layer_ctx, get_layer, counts, static_available, get_static, static_stamp)
from utils.visualization import raster_overlay_map

st.title("Exposure and Land Context")
st.caption("Who and what lies where a hazard indicator is in drought. Population (WorldPop) and land cover (ESA WorldCover 2021) are static "
           "snapshots: results are 'exposed under today's layout', not historical or projected populations.")
da0, masks = require_data(); gdf = get_districts(); C = counts(); ctx = layer_ctx(*C)

with st.expander("Retrieve DEM, land cover and population (Earth Engine, one-off)", expanded=not static_available()):
    ok, msg = init_ee(); (st.success if ok else st.warning)(msg)
    st.write("Cached: **" + ("yes" if static_available() else "no") + "**")
    if st.button("Retrieve / refresh static layers", disabled=not ok, type="primary"):
        with st.spinner("Aggregating 10–100 m data onto the 0.05° grid and checking totals…"):
            try:
                from modules.static_layers import fetch_static
                fetch_static(da0, gdf); st.cache_resource.clear(); st.success("Retrieved.")
            except Exception as e:
                st.error(f"{type(e).__name__}: {e}")
if not static_available():
    st.info("Retrieve the static layers to use this page. Nothing is estimated in their place."); st.stop()

S = get_static(static_stamp()); meta = S.attrs["meta"]
area = st.sidebar.selectbox("Area", ["Lower Shire", "Chikwawa", "Nsanje"])
opacity = st.sidebar.slider("Raster opacity", 0.1, 1.0, 0.75)
sel = gdf if area == "Lower Shire" else gdf[gdf.district == area]
tabs = st.tabs(["Context layers and checks", "Drought exposure", "Land cover, terrain and hotspots"])

with tabs[0]:
    st.write(f"Population year {meta['pop_year']} · land cover {meta['landcover_year']} · DEM {meta['dem']}")
    which = st.selectbox("Layer", ["Population (persons per cell)", "Cropland fraction", "Tree cover fraction", "Elevation (m)", "Slope (°)"])
    layer = {"Population (persons per cell)": (S["pop"], "persons", "YlOrRd"), "Cropland fraction": (S["lc40"], "fraction", "PuRd"),
             "Tree cover fraction": (S["lc10"], "fraction", "Greens"), "Elevation (m)": (S["elev_mean"], "m", "terrain"), "Slope (°)": (S["slope_mean"], "degrees", "YlOrBr")}[which]
    st_folium(raster_overlay_map(layer[0], sel, which, layer[1], cmap=layer[2], opacity=opacity, source="see data notes"), height=460, use_container_width=True, returned_objects=[], key="ctxmap")
    st.subheader("Checks")
    cons = ex.conservation_check(meta)
    c1, c2 = st.columns(2)
    c1.metric("Population conserved (grid ÷ Earth Engine total)", f"{cons['pop_total_ratio']:.3f}")
    if abs(cons["pop_total_ratio"] - 1) > 0.02: c2.warning("Grid total differs from the independent total by more than 2%.")
    gv = ex.grid_vs_exact(S, masks, meta)
    if len(gv):
        st.dataframe(gv.style.format({"Population (grid)": "{:,.0f}", "Population (polygon exact)": "{:,.0f}", "Cropland km² (grid)": "{:,.0f}", "Cropland km² (polygon)": "{:,.0f}", "ratio pop": "{:.2f}", "ratio cropland": "{:.2f}"}), width="stretch")
        st.caption("A 5.5 km cell is assigned to the district containing its centre, so district totals on the grid differ from exact polygon sums, mostly near borders. "
                   "Use the polygon-exact numbers for official-style district totals and the grid numbers for exposure maps.")
    lcs = pd.DataFrame({ex.lc_name(c): [float(np.nanmean(S[f"lc{c}"].values[masks[d]]) * 100) for d in ("Chikwawa", "Nsanje")] for c in config.LC_CLASSES}, index=["Chikwawa", "Nsanje"]).T
    st.write("Land-cover composition (% of area)"); st.dataframe(lcs[lcs.max(axis=1) > 0.05].style.format("{:.1f}"), width="stretch")

with tabs[1]:
    hazards = [n for n in L.available(ctx) if n in L.INDEX_LAYERS or n in ("VHI", "NDVI anomaly (z)", "Soil moisture anomaly (z)", "SMAP root-zone anomaly (z)", "WaPOR ET anomaly (z)", "AET anomaly (z)")]
    name = st.selectbox("Hazard indicator", hazards, index=hazards.index("SPI-3") if "SPI-3" in hazards else 0)
    default_thr = 30.0 if name == "VHI" else -1.0
    thr = st.number_input("Drought threshold" + (" (VHI below)" if name == "VHI" else " (indicator at or below)"), value=default_thr)
    haz = get_layer(name, *C); flag = ex.drought_flag(haz, name, thr)
    valid = [t for t in pd.DatetimeIndex(flag.time.values) if np.isfinite(flag.sel(time=t).values[masks[area]]).any()]
    if not valid: st.error("No valid indicator values."); st.stop()
    d = st.select_slider("Month", options=valid, value=valid[-1], format_func=lambda t: f"{t:%Y-%m}")
    tbl = ex.district_exposure(flag.sel(time=d).values, S, masks)
    st.subheader(f"{name} ≤/< {thr:g} in {d:%B %Y}")
    st.dataframe(tbl.style.format({"Population exposed": "{:,.0f}", "Population total (grid)": "{:,.0f}", "% population exposed": "{:.1f}", "Cropland exposed (km²)": "{:,.0f}", "Cropland total (km²)": "{:,.0f}", "% cropland exposed": "{:.1f}", "Cells with data (%)": "{:.0f}"}), width="stretch")
    expo = S["pop"].where(flag.sel(time=d) == 1)
    st_folium(raster_overlay_map(expo, sel, f"Population in drought, {d:%Y-%m}", "persons", cmap="OrRd", vmin=0, opacity=opacity, source=f"{name} × WorldPop {meta['pop_year']}"), height=440, use_container_width=True, returned_objects=[], key="expmap")
    st.subheader("Exposure through time")
    wt = st.radio("Weight", ["Population", "Cropland"], horizontal=True)
    w = S["pop"].values if wt == "Population" else ex.cropland_km2(S)
    fig = go.Figure()
    out = {}
    for dn in ("Chikwawa", "Nsanje"):
        es = ex.exposed_series(flag, w, masks[dn]); out[dn] = es["pct_exposed"]
        fig.add_trace(go.Scatter(x=es.index, y=es["pct_exposed"], name=dn))
    fig.update_layout(height=340, yaxis_title=f"% of {wt.lower()} in drought", hovermode="x unified", margin=dict(l=10, r=10, t=20, b=10)); st.plotly_chart(fig, width="stretch")
    st.caption("Percentages use cells with data in each month; static exposure layers mean this tracks the hazard footprint over a fixed population/cropland pattern.")
    st.download_button("Download exposure series (CSV)", pd.DataFrame(out).to_csv().encode(), f"exposure_{name.replace(' ', '_')}_{wt}.csv")
    c1, c2 = st.columns(2)
    f0 = c1.selectbox("Frequency from", valid, index=max(len(valid) - 120, 0), format_func=lambda t: f"{t:%Y-%m}"); f1 = c2.selectbox("to", valid, index=len(valid) - 1, format_func=lambda t: f"{t:%Y-%m}")
    freq = ex.frequency_map(flag, f0, f1)
    st_folium(raster_overlay_map(freq, sel, f"Drought frequency {f0:%Y-%m} to {f1:%Y-%m}", "% of months", cmap="YlOrRd", vmin=0, opacity=opacity, source=name), height=440, use_container_width=True, returned_objects=[], key="freqmap")
    st.session_state["freq"] = (freq, name, f0, f1)
    st.download_button("Download frequency map (GeoTIFF)", mp.to_geotiff_bytes(freq, "% of months", name, f"{f0:%Y-%m} to {f1:%Y-%m}", "drought frequency"), f"drought_frequency_{name.replace(' ', '_')}.tif", "image/tiff")

with tabs[2]:
    fr = st.session_state.get("freq")
    if not fr:
        st.info("Open the Drought exposure tab first to choose an indicator and period."); st.stop()
    freq, name, f0, f1 = fr
    st.write(f"Drought frequency from **{name}**, {f0:%Y-%m} to {f1:%Y-%m}.")
    m = masks[area]
    st.subheader("By dominant land cover"); st.dataframe(ex.by_land_cover(freq, S, m).style.format({"Area (km²)": "{:,.0f}", "Mean drought frequency (%)": "{:.1f}", "Population": "{:,.0f}", "Cropland (km²)": "{:,.0f}"}, na_rep="–"), width="stretch")
    st.subheader("By elevation band"); st.dataframe(ex.by_elevation(S, m, freq).style.format({"Area (km²)": "{:,.0f}", "Mean drought frequency (%)": "{:.1f}", "Population": "{:,.0f}", "Cropland (km²)": "{:,.0f}"}, na_rep="–"), width="stretch")
    st.subheader("Hotspots: frequent drought and high exposure")
    c1, c2 = st.columns(2); wt = c1.radio("Exposure", ["Population", "Cropland"], horizontal=True, key="hw"); q = c2.slider("Quantile for 'high'", 0.5, 0.95, 0.75, 0.05)
    hs = ex.hotspots(freq, S, m, "pop" if wt == "Population" else "crop", q, 10)
    if len(hs): st.dataframe(hs.style.format({"lat": "{:.3f}", "lon": "{:.3f}", "drought_frequency_pct": "{:.1f}", "elevation_m": "{:.0f}", "score": "{:,.0f}"}), width="stretch"); st.download_button("Download hotspots (CSV)", hs.to_csv(index=False).encode(), "hotspots.csv")
    else: st.info("No cells meet both criteria.")
    st.caption("Cells are 0.05° (about 30 km²). Hotspots rank drought frequency × exposure within the chosen area; they flag where to look, not where losses occurred. Elevation bands describe broad terrain only (DEM vertical error is comparable to floodplain relief).")

provenance_panel(["CHIRPS v2.0 monthly", "Copernicus GLO-30 DEM", "ESA WorldCover 2021", "WorldPop population (100 m)"])
