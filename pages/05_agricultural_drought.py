import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
import config
from streamlit_folium import st_folium
from pages._common import require_data
from modules import vegetation_analysis as va, soil_moisture as sm, agri_drought as ag, drought_indices as di
from modules.evapotranspiration import regrid_to, water_balance
from modules.gee_connection import init_ee
from utils.geospatial import region_bounds
from utils.helpers import (get_districts, provenance_panel, get_modis, get_soil, get_era5, veg_cache_count,
                           soil_cache_count, era5_cache_count)
from utils.visualization import raster_overlay_map, line_chart

st.title("Agricultural Drought")
da, masks = require_data()
gdf = get_districts()

# ------------------------------------------------------------------ data
with st.expander("Data retrieval (Earth Engine)", expanded=veg_cache_count() == 0):
    ok, msg = init_ee(); (st.success if ok else st.warning)(msg)
    c1, c2 = st.columns(2)
    c1.write(f"MODIS years cached: **{veg_cache_count()}**"); c2.write(f"Soil-moisture years cached: **{soil_cache_count()}**")
    if c1.button("Retrieve / update MODIS NDVI, EVI, LST", disabled=not ok):
        bar = st.progress(0.0)
        r = va.fetch_modis(da, progress=lambda f, y: bar.progress(f, text=f"MODIS {y}"))
        st.success(f"{len(r['ok'])} years available"); [st.warning(f"{y}: {e}") for y, e in r["failed"][:3]]
        st.cache_resource.clear()
    if c2.button("Retrieve / update ERA5-Land soil moisture", disabled=not ok):
        bar = st.progress(0.0)
        r = sm.fetch_soil(region_bounds(gdf), progress=lambda f, y: bar.progress(f, text=f"Soil {y}"))
        st.success(f"{len(r['ok'])} years available"); [st.warning(f"{y}: {e}") for y, e in r["failed"][:3]]
        st.cache_resource.clear()
    st.caption("ERA5-Land PET/AET (used for SPEI and the AET anomaly) is retrieved on the Water Balance page.")

st.sidebar.header("Settings")
area = st.sidebar.selectbox("Area", ["Lower Shire", "Chikwawa", "Nsanje"])
w_vci = st.sidebar.slider("VHI weight on VCI (rest on TCI)", 0.0, 1.0, 0.5, 0.05)
layer = st.sidebar.selectbox("Soil layer", ["sm3", "sm2", "sm1"], format_func=lambda k: {"sm1": "0–7 cm", "sm2": "7–28 cm", "sm3": "28–100 cm (root zone)"}[k])
opacity = st.sidebar.slider("Raster opacity", 0.1, 1.0, 0.8)
sel = gdf if area == "Lower Shire" else gdf[gdf.district == area]
MB, B = config.MODIS_BASELINE, config.BASELINE

@st.cache_resource(show_spinner="Computing agricultural indicators…")
def indicators(nv, ns, ne, nc, w, layer, nsm=0):
    out, notes = {}, []
    if nv:
        ndvi, evi, lst = get_modis("ndvi", nv), get_modis("evi", nv), get_modis("lst", nv)
        out["NDVI z"] = va.stack_index(ndvi, lambda v, d: va.monthly_zscore(v, d, MB), "NDVI z", units="σ", baseline=MB)
        out["EVI z"] = va.stack_index(evi, lambda v, d: va.monthly_zscore(v, d, MB), "EVI z", units="σ", baseline=MB)
        out["VCI"] = va.stack_index(ndvi, lambda v, d: va.minmax_index(v, d, MB), "VCI", units="0-100")
        out["TCI"] = va.stack_index(lst, lambda v, d: va.minmax_index(v, d, MB, invert=True), "TCI", units="0-100")
        t = out["VCI"].time.to_index().intersection(out["TCI"].time.to_index())
        out["VHI"] = (w * out["VCI"].sel(time=t) + (1 - w) * out["TCI"].sel(time=t)).rename("VHI")
        out["LST z"] = va.stack_index(lst, lambda v, d: va.monthly_zscore(v, d, MB), "LST z", units="σ")
    else: notes.append("MODIS not retrieved")
    if ns:
        s = get_soil(layer, ns)
        out["Soil moisture z"] = va.stack_index(s, lambda v, d: va.monthly_zscore(v, d, B), "Soil moisture z", units="σ", baseline=B)
    else: notes.append("soil moisture not retrieved")
    if nsm:
        from utils.helpers import get_smap
        out["SMAP root-zone z"] = va.stack_index(get_smap("root", nsm), lambda v, d: va.monthly_zscore(v, d, config.SMAP_BASELINE, config.SMAP_MIN_BASELINE), "SMAP root-zone z", units="σ", baseline=config.SMAP_BASELINE)
    out["SPI-3"] = di.spi_maps(da, 3)
    if ne:
        aet = regrid_to(get_era5("aet", ne), da)
        out["AET z"] = va.stack_index(aet, lambda v, d: va.monthly_zscore(v, d, B), "AET z", units="σ")
        out["SPEI-3"] = di.spei_maps(water_balance(da, regrid_to(get_era5("pet", ne), da)), 3)
    else: notes.append("ERA5-Land PET/AET not retrieved (no SPEI/AET anomaly)")
    return out, notes

IND, notes = indicators(veg_cache_count(), soil_cache_count(), era5_cache_count(), len(list((config.CACHE_DIR / "chirps_monthly").glob("*.tif"))), w_vci, layer, len(list(config.SMAP_CACHE.glob("*.npz"))) if config.SMAP_CACHE.exists() else 0)
if notes:
    st.info("Missing: " + "; ".join(notes) + ". Indicators that need them are hidden, not simulated.")


def area_series(x):
    return pd.Series(np.nanmean(x.values[:, masks[area]], axis=1), index=pd.DatetimeIndex(x.time.values))


def show(name, title, units, diverging, vmin=None, vmax=None, cmap="YlGn", key=""):
    x = IND[name]
    valid = [t for t in pd.DatetimeIndex(x.time.values) if np.isfinite(x.sel(time=t).values[masks[area]]).any()]
    if not valid:
        st.warning(f"No valid {name} values for {area}."); return
    d = st.select_slider("Month", options=valid, value=valid[-1], format_func=lambda t: f"{t:%Y-%m}", key="s" + key)
    st_folium(raster_overlay_map(x.sel(time=d), sel, f"{title}, {d:%Y-%m}", units, cmap=cmap, diverging=diverging,
                                 vmin=vmin, vmax=vmax, opacity=opacity, source="see data notes"),
              height=480, use_container_width=True, returned_objects=[], key="m" + key)
    s = area_series(x).dropna()
    fig = go.Figure(go.Scatter(x=s.index, y=s.values, mode="lines")); fig.update_layout(height=300, title=f"{area} mean {name}", margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")
    st.download_button(f"Download {name} series (CSV)", s.to_csv().encode(), f"{name.replace(' ', '_')}_{area}.csv", key="d" + key)


tabs = st.tabs(["Vegetation", "VCI / TCI / VHI", "Soil moisture", "AET anomaly", "Compare indicators", "Combined assessment"])
with tabs[0]:
    if "NDVI z" in IND:
        which = st.radio("Index", ["NDVI z", "EVI z"], horizontal=True)
        show(which, f"{which[:-2]} standardised anomaly (vs {MB[0]}–{MB[1]})", "σ", True, vmax=3, key="veg")
        st.caption("Check cloud contamination: monthly counts of valid composites are stored (ndvi_n, lst_n) and months with none are blank.")
    else: st.info("Retrieve MODIS first.")
with tabs[1]:
    if "VHI" in IND:
        which = st.radio("Index", ["VHI", "VCI", "TCI"], horizontal=True)
        show(which, which, "0–100 (low = stressed)", False, 0, 100, cmap="RdYlGn", key="vhi")
        v = area_series(IND["VHI"]).dropna()
        if len(v): st.metric(f"Latest VHI ({v.index[-1]:%b %Y})", f"{v.iloc[-1]:.0f}", va.classify_vhi(v.iloc[-1]))
        st.caption(f"VHI = {w_vci:.2f}·VCI + {1 - w_vci:.2f}·TCI; VCI/TCI use per-calendar-month min/max over {MB[0]}–{MB[1]}. "
                   "Classes: <10 extreme, <20 severe, <30 moderate, <40 mild.")
    else: st.info("Retrieve MODIS first.")
with tabs[2]:
    prods = [p_ for p_, k_ in (("ERA5-Land (1991–)", "Soil moisture z"), ("SMAP L4 root zone (2015–, short baseline)", "SMAP root-zone z")) if k_ in IND]
    if prods:
        prod = st.radio("Product", prods, horizontal=True) if len(prods) > 1 else prods[0]
        kz = "Soil moisture z" if prod.startswith("ERA5") else "SMAP root-zone z"
        show(kz, "Soil-moisture anomaly", "σ", True, vmax=3, key="sm")
        z = IND[kz]; rec = st.slider("Persistence window (years)", 1, 10, 3)
        zz = z.sel(time=slice(str(int(z.time.dt.year.max()) - rec + 1), None))
        longest, share = sm.persistent_deficit(zz.values.reshape(zz.sizes["time"], -1), -1.0, 3)
        ny, nx = zz.shape[1:]
        import xarray as xr
        L = xr.DataArray(longest.reshape(ny, nx), dims=("y", "x"), coords=dict(y=z.y, x=z.x))
        st.subheader("Persistent deficit: longest run of months with anomaly ≤ −1σ")
        st_folium(raster_overlay_map(L, sel, "Longest run (months)", "months", cmap="OrRd", vmin=0, opacity=opacity, source=prod),
                  height=420, use_container_width=True, returned_objects=[], key="mpers")
        if kz.startswith("SMAP"): st.caption("SMAP L4 is a model assimilating satellite radiometer data (9 km, root zone 0–100 cm); its 2016–2023 baseline is short, so treat anomalies as indicative.")
    else: st.info("Retrieve soil moisture first (ERA5-Land above, or SMAP on the SMAP Soil Moisture page).")
with tabs[3]:
    if "AET z" in IND:
        show("AET z", "Actual ET standardised anomaly", "σ", True, vmax=3, key="aet")
        st.caption("AET anomaly reflects water actually evaporated (a response to supply and demand), unlike PET.")
    else: st.info("Retrieve ERA5-Land on the Water Balance page first.")
with tabs[4]:
    names = [n for n in IND if n in ag.RULES or n in ("VCI", "TCI", "EVI z", "LST z")]
    pick = st.multiselect("Indicators (standardised ones share an axis)", names, default=[n for n in ("SPI-3", "NDVI z", "Soil moisture z") if n in IND])
    if pick:
        fig = go.Figure()
        for n in pick:
            s = area_series(IND[n]).dropna(); fig.add_trace(go.Scatter(x=s.index, y=s.values, name=n))
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified"); st.plotly_chart(fig, width="stretch")
    if "SPI-3" in IND and "NDVI z" in IND:
        st.subheader("Does vegetation respond to rainfall deficit, and with what delay?")
        lc = ag.lagged_correlation(area_series(IND["SPI-3"]), area_series(IND["NDVI z"]))
        st.dataframe(lc.round(2), width="stretch")
        st.caption("r between SPI-3(t) and NDVI z(t+lag). In irrigated cane, vegetation may not track rainfall at all; a low r is a finding, not an error.")
with tabs[5]:
    usable = {k: v for k, v in IND.items() if k in ag.RULES}
    if len(usable) < 2:
        st.info("At least two independent indicators are needed (e.g. SPI-3 plus NDVI or soil moisture).")
    else:
        pick = st.multiselect("Indicators to include", list(usable), default=list(usable))
        times = ag.common_times({k: usable[k] for k in pick})
        if pick and len(times):
            flags = ag.drought_flags({k: usable[k] for k in pick}, times)
            n_dr, n_av = ag.combined_count(flags)
            st.table(pd.DataFrame({"Indicator": pick, "Drought rule": [ag.RULES[k][0] for k in pick]}).set_index("Indicator"))
            d = st.select_slider("Month", options=list(times), value=times[-1], format_func=lambda t: f"{t:%Y-%m}", key="comb")
            i = list(times).index(d)
            cnt = usable[pick[0]].sel(time=d).copy(data=np.where(n_av[i] > 0, n_dr[i], np.nan))
            st_folium(raster_overlay_map(cnt, sel, f"Indicators in drought (of {len(pick)}), {d:%Y-%m}", "count", cmap="YlOrRd", vmin=0, vmax=len(pick), opacity=opacity, source="computed"),
                      height=460, use_container_width=True, returned_objects=[], key="mcomb")
            df = pd.DataFrame({k: ag.pct_area(flags[k], masks[area]) for k in pick}, index=times)
            df["≥2 indicators"] = pd.Series(np.nanmean((n_dr >= 2)[:, masks[area]].astype(float), axis=1) * 100, index=times)
            st.plotly_chart(line_chart(df, f"% of {area} in drought by indicator", "%"), width="stretch")
            st.caption(f"{len(times)} months are common to all selected indicators ({times.min():%Y-%m}–{times.max():%Y-%m}). Indicators are counted, never averaged.")
            st.download_button("Download table (CSV)", df.to_csv().encode(), f"agri_drought_{area}.csv")
        else:
            st.warning("The selected indicators share no common months.")

provenance_panel(["CHIRPS v2.0 monthly"] + [k for k in ("MODIS NDVI/EVI (MOD13Q1 v061)", "MODIS LST (MOD11A2 v061)", "ERA5-Land soil moisture", "ERA5-Land monthly (PET, AET)")])
