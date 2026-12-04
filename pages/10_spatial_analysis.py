import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
import config
from streamlit_folium import st_folium
from pages._common import require_data
from modules import mapping as mp, drought_indices as di
from utils import layers as L
from utils.helpers import (get_districts, provenance_panel, layer_ctx, get_layer, counts, daily_cache_count, get_daily)
from utils.visualization import raster_overlay_map

st.title("Spatial Analysis")
da0, masks = require_data()
gdf = get_districts()
C = counts(); ctx = layer_ctx(*C)

st.sidebar.header("Layer")
names = L.available(ctx)
name = st.sidebar.selectbox("Layer", names, index=names.index("SPI-3") if "SPI-3" in names else 0)
area = st.sidebar.selectbox("Area", ["Lower Shire", "Chikwawa", "Nsanje"])
opacity = st.sidebar.slider("Raster opacity", 0.1, 1.0, 0.75)
da = get_layer(name, *C); meta = L.meta(name)
sel = gdf if area == "Lower Shire" else gdf[gdf.district == area]
valid = [t for t in pd.DatetimeIndex(da.time.values) if np.isfinite(da.sel(time=t).values[masks[area]]).any()]
if not valid:
    st.error(f"No valid {name} values for {area}."); st.stop()
st.caption(f"{name} · {meta['source']} · {valid[0]:%Y-%m} to {valid[-1]:%Y-%m} · units: {meta['units']}")


def picker(key, label="Time step", allow_daily=False):
    """Returns (raster, units, title_suffix, start, end). Monthly, season (custom months), annual and daily navigation."""
    modes = ["Monthly"] + (["Season", "Annual"] if L.can_aggregate(name) else []) + (["Daily"] if allow_daily and name == "Rainfall (mm/month)" and daily_cache_count() else [])
    mode = st.radio(label, modes, horizontal=True, key=f"mode{key}")
    if mode == "Monthly":
        t = st.select_slider("Month", options=valid, value=valid[-1], format_func=lambda x: f"{x:%Y-%m}", key=f"m{key}")
        r, u = L.aggregate(name, ctx, da, t); return r, u, f"{t:%B %Y}", f"{t:%Y-%m}", None
    if mode == "Daily":
        dd = get_daily(daily_cache_count()); days = list(pd.DatetimeIndex(dd.time.values))
        d = st.select_slider("Day", options=days, value=days[-1], format_func=lambda x: f"{x:%Y-%m-%d}", key=f"d{key}")
        return dd.sel(time=d), "mm/day", f"{d:%Y-%m-%d}", None, None
    years = sorted({t.year for t in valid})
    if mode == "Annual":
        y = st.selectbox("Year", years[::-1], key=f"y{key}"); a, b = f"{y}-01", f"{y}-12"
    else:
        c1, c2 = st.columns(2)
        sm = c1.number_input("Start month", 1, 12, config.RAINY_SEASON[0], key=f"sm{key}"); em = c2.number_input("End month", 1, 12, config.RAINY_SEASON[1], key=f"em{key}")
        y = st.selectbox("Season starting in", years[::-1], key=f"sy{key}")
        a, b = f"{y}-{sm:02d}", f"{y + 1 if sm > em else y}-{em:02d}"
    try:
        r, u = L.aggregate(name, ctx, da, a, b)
    except ValueError as e:
        st.warning(str(e)); st.stop()
    return r, u, f"{a} to {b}", a, b


tabs = st.tabs(["Map", "Compare years", "Animation", "Districts", "Export"])

with tabs[0]:
    r, units, label, a, b = picker("map", allow_daily=True)
    vm = dict(vmin=meta["vmin"], vmax=meta["vmax"])
    if units == "mm/day": vm = dict(vmin=0, vmax=None)
    out = st_folium(raster_overlay_map(r, sel, f"{name}, {label}", units, cmap=meta["cmap"], diverging=meta["diverging"], opacity=opacity, source=meta["source"], **vm),
                    height=520, use_container_width=True, returned_objects=["last_clicked"], key="smap")
    lc = (out or {}).get("last_clicked")
    c1, c2 = st.columns(2)
    lat = c1.number_input("Latitude", float(da.y.min()), float(da.y.max()), float(lc["lat"]) if lc else float((sel.total_bounds[1] + sel.total_bounds[3]) / 2), format="%.4f")
    lon = c2.number_input("Longitude", float(da.x.min()), float(da.x.max()), float(lc["lng"]) if lc else float((sel.total_bounds[0] + sel.total_bounds[2]) / 2), format="%.4f")
    py, px, pv = mp.nearest_pixel(r, lat, lon)
    st.write(f"Pixel centre ({py:.3f}, {px:.3f}): **{float(pv):.3g} {units}**" if np.isfinite(float(pv)) else f"Pixel ({py:.3f}, {px:.3f}): no data")
    ts = da.sel(y=lat, x=lon, method="nearest").to_series().dropna()
    st.plotly_chart(go.Figure(go.Scatter(x=ts.index, y=ts.values, mode="lines")).update_layout(height=260, title=f"{name} at this pixel", margin=dict(l=10, r=10, t=40, b=10)), width="stretch")
    st.caption("Click the map or type coordinates to inspect a pixel (nearest 0.05° cell).")

with tabs[1]:
    st.write("Compare two years (or the same season/month in two years).")
    years = sorted({t.year for t in valid})
    c1, c2 = st.columns(2); ya = c1.selectbox("Year A", years, index=max(len(years) - 11, 0)); yb = c2.selectbox("Year B", years, index=len(years) - 1)
    mode = st.radio("Period", ["Annual", "Season", "Calendar month"] if L.can_aggregate(name) else ["Calendar month"], horizontal=True, key="cmpmode")
    if mode == "Annual": spans = lambda y: (f"{y}-01", f"{y}-12")
    elif mode == "Season":
        c1, c2 = st.columns(2); sm = c1.number_input("Start month", 1, 12, config.RAINY_SEASON[0], key="csm"); em = c2.number_input("End month", 1, 12, config.RAINY_SEASON[1], key="cem")
        spans = lambda y: (f"{y}-{sm:02d}", f"{y + 1 if sm > em else y}-{em:02d}")
    else:
        mo = st.selectbox("Month", range(1, 13), index=0); spans = lambda y: (f"{y}-{mo:02d}", None)
    try:
        (ra_, ua), (rb_, _) = L.aggregate(name, ctx, da, *spans(ya)), L.aggregate(name, ctx, da, *spans(yb))
    except Exception as e:
        st.warning(f"Selected periods are not available: {e}"); st.stop()
    diff = rb_ - ra_
    lim = float(np.nanmax(np.abs(np.concatenate([ra_.values.ravel(), rb_.values.ravel()])))) if meta["diverging"] else None
    k1, k2 = st.columns(2)
    for col, r_, y in ((k1, ra_, ya), (k2, rb_, yb)):
        with col:
            st_folium(raster_overlay_map(r_, sel, f"{name}, {y}", ua, cmap=meta["cmap"], diverging=meta["diverging"], vmin=meta["vmin"] if not lim else -lim, vmax=meta["vmax"] if not lim else lim,
                                         opacity=opacity, source=meta["source"]), height=360, use_container_width=True, returned_objects=[], key=f"cmp{y}{col}")
    st_folium(raster_overlay_map(diff, sel, f"Difference {yb} − {ya}", ua, diverging=True, opacity=opacity, source=meta["source"]), height=380, use_container_width=True, returned_objects=[], key="cmpdiff")
    rows = {d: dict(A=float(np.nanmean(ra_.values[masks[d]])), B=float(np.nanmean(rb_.values[masks[d]]))) for d in ["Lower Shire", "Chikwawa", "Nsanje"]}
    t = pd.DataFrame(rows).T; t["B − A"] = t["B"] - t["A"]; t.columns = [f"{ya}", f"{yb}", "B − A"]
    st.dataframe(t.style.format("{:.2f}"), width="stretch"); st.download_button("Download comparison (CSV)", t.to_csv().encode(), f"compare_{name}_{ya}_{yb}.csv")

with tabs[2]:
    c1, c2 = st.columns(2)
    s0 = c1.selectbox("From", valid, index=max(len(valid) - 24, 0), format_func=lambda t: f"{t:%Y-%m}"); s1 = c2.selectbox("To", valid, index=len(valid) - 1, format_func=lambda t: f"{t:%Y-%m}")
    sub = [t for t in valid if s0 <= t <= s1][-60:]
    if len(sub) < 2: st.info("Choose a range with at least two months (max 60 shown).")
    else:
        stack = np.stack([da.sel(time=t).values for t in sub]); lim = float(np.nanmax(np.abs(stack))) if meta["diverging"] else None
        zmin, zmax = (-lim, lim) if lim else (meta["vmin"] if meta["vmin"] is not None else float(np.nanmin(stack)), meta["vmax"] if meta["vmax"] is not None else float(np.nanmax(stack)))
        ys, xs = da.y.values, da.x.values
        frames = [go.Frame(data=[go.Heatmap(z=da.sel(time=t).values, x=xs, y=ys, zmin=zmin, zmax=zmax, colorscale=meta["cmap"], colorbar=dict(title=meta["units"]))], name=f"{t:%Y-%m}") for t in sub]
        fig = go.Figure(data=frames[0].data, frames=frames)
        fig.update_layout(height=520, title=f"{name} — {meta['source']}", xaxis_title="Longitude", yaxis=dict(title="Latitude", scaleanchor="x"),
                          updatemenus=[dict(type="buttons", x=0.0, y=-0.05, buttons=[dict(label="▶ Play", method="animate", args=[None, dict(frame=dict(duration=500), fromcurrent=True)]),
                                                                                  dict(label="❚❚ Pause", method="animate", args=[[None], dict(frame=dict(duration=0), mode="immediate")])])],
                          sliders=[dict(steps=[dict(method="animate", args=[[f.name], dict(mode="immediate", frame=dict(duration=0))], label=f.name) for f in frames], currentvalue=dict(prefix="Date: "))])
        st.plotly_chart(fig, width="stretch")
        if st.button("Build animated GIF with title, legend and source"):
            gif = mp.make_gif([(da.sel(time=t), f"{t:%B %Y}") for t in sub], sel, name, meta["units"], meta["source"], meta["cmap"], zmin if not meta["diverging"] else None, zmax if not meta["diverging"] else None, meta["diverging"])
            st.image(gif); st.download_button("Download GIF", gif, f"{name.replace(' ', '_')}_{sub[0]:%Y%m}_{sub[-1]:%Y%m}.gif", "image/gif")

with tabs[3]:
    st.write("Chikwawa and Nsanje compared.")
    ser = pd.DataFrame({d: L.mask_series(da, masks[d]) for d in ("Chikwawa", "Nsanje")}).dropna(how="all")
    fig = go.Figure([go.Scatter(x=ser.index, y=ser[c], name=c) for c in ser]); fig.update_layout(height=340, yaxis_title=meta["units"], hovermode="x unified", margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, width="stretch")
    stats = pd.DataFrame({c: dict(mean=ser[c].mean(), min=ser[c].min(), max=ser[c].max(), latest=ser[c].dropna().iloc[-1]) for c in ser}).T
    st.dataframe(stats.style.format("{:.2f}"), width="stretch")
    if name in L.INDEX_LAYERS:
        thr = st.selectbox("Drought threshold", [-1.0, -1.5, -2.0], key="dthr")
        pa = pd.DataFrame({d: di.pct_area_in_drought(da, masks[d], thr) for d in ("Chikwawa", "Nsanje")})
        st.plotly_chart(go.Figure([go.Scatter(x=pa.index, y=pa[c], name=c) for c in pa]).update_layout(height=300, yaxis_title=f"% area ≤ {thr}", margin=dict(l=10, r=10, t=20, b=10)), width="stretch")
        st.dataframe(pd.DataFrame({c: dict(pct_months_in_drought=float((ser[c].dropna() <= thr).mean() * 100), mean_pct_area=float(pa[c].mean())) for c in pa}).T.style.format("{:.1f}"), width="stretch")
    st.download_button("Download district series (CSV)", ser.to_csv().encode(), f"districts_{name.replace(' ', '_')}.csv")

with tabs[4]:
    r, units, label, a, b = picker("exp", allow_daily=False)
    st.caption("Exports use the area and time step chosen here. GeoTIFF/GeoJSON/PNG carry title, units, date and source.")
    if st.button("Prepare downloads", type="primary"):
        fn = f"{name.replace(' ', '_').replace('/', '-')}_{label.replace(' ', '_')}"
        m_ = masks[area]
        st.session_state["exp"] = dict(
            tif=mp.to_geotiff_bytes(r, units, meta["source"], label, name), pix=mp.to_geojson_pixels(r, m_, units, label, name).encode(),
            zon=mp.zonal_geojson(r, gdf, masks, units, label, name).encode(),
            png=mp.render_png(r, sel, name, units, meta["source"], label, meta["cmap"], meta["vmin"], meta["vmax"], meta["diverging"]),
            csv=pd.DataFrame({"y": np.repeat(r.y.values, r.sizes["x"]), "x": np.tile(r.x.values, r.sizes["y"]), "value": r.values.ravel(), "in_area": m_.ravel()}).dropna(subset=["value"]).query("in_area").drop(columns="in_area").to_csv(index=False).encode(), fn=fn)
    e = st.session_state.get("exp")
    if e:
        c = st.columns(2)
        c[0].download_button("GeoTIFF (raster)", e["tif"], e["fn"] + ".tif", "image/tiff"); c[1].download_button("PNG map", e["png"], e["fn"] + ".png", "image/png")
        c[0].download_button("GeoJSON (pixels)", e["pix"], e["fn"] + "_pixels.geojson"); c[1].download_button("GeoJSON (district statistics)", e["zon"], e["fn"] + "_districts.geojson")
        c[0].download_button("CSV (pixel values)", e["csv"], e["fn"] + ".csv")
        st.caption("Prepared exports reflect the selection at the time you pressed the button.")

provenance_panel(list(dict.fromkeys(L.dataset_for(k, ctx) for k in L.SPEC[name][6])))
