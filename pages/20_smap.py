import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from shapely.geometry import mapping
from streamlit_folium import st_folium
import config
from pages._common import require_data
from modules import smap, soil_crosscheck as sc, mapping as mp, rainfall_analysis as ra
from modules.gee_connection import init_ee
from utils import layers as L
from utils.helpers import (get_districts, provenance_panel, smap_cache_count, get_smap, soil_cache_count, get_soil, cache_count)
from utils.visualization import raster_overlay_map

st.title("SMAP Soil Moisture")
st.info("NASA SMAP Level-4 root-zone and surface soil moisture (9 km). It is **model output that assimilates satellite radiometer data**, gap-free and updated within days, not a direct measurement. "
        "Irrigation is not modelled, so irrigated cane may be wetter in reality. The record starts in 2015, so anomalies use a short 2016–2023 baseline and are indicative.")
da, masks = require_data(); gdf = get_districts()

with st.expander("Retrieve SMAP (Earth Engine)", expanded=smap_cache_count() == 0):
    ok, msg = init_ee(); (st.success if ok else st.warning)(msg)
    st.write(f"Cached SMAP years: **{smap_cache_count()}**")
    if st.button("Retrieve / update SMAP monthly", disabled=not ok, type="primary"):
        bar = st.progress(0.0); r = smap.fetch_smap(da, progress=lambda f, y: bar.progress(f, text=f"SMAP {y}"))
        st.success(f"{len(r['ok'])} years available"); [st.warning(f"{y}: {e}") for y, e in r["failed"][:3]]; st.cache_resource.clear()

tabs = st.tabs(["Recent status (daily)", "Monthly maps and status", "Cross-check vs ERA5-Land", "Method and limits"])

with tabs[0]:
    st.write("Daily district-mean soil moisture for the last weeks (fetched on demand, not cached). Useful for irrigation monitoring between monthly updates.")
    ok2, _ = init_ee()
    n = st.slider("Days", 30, 180, 90, 10)
    if st.button("Fetch recent daily soil moisture", disabled=not ok2):
        import ee
        dg = {r["district"]: ee.Geometry(mapping(r.geometry)) for _, r in gdf.iterrows()}
        with st.spinner("Querying Earth Engine…"):
            try:
                end = pd.Timestamp(ee.ImageCollection(config.SMAP_L4).aggregate_max("system:time_start").getInfo(), unit="ms").normalize() - pd.Timedelta(days=1)
                st.session_state["smap_recent"] = smap.recent_daily(ee, dg, end, n)
            except Exception as e:
                st.error(f"Earth Engine error: {type(e).__name__}: {e}")
    R = st.session_state.get("smap_recent")
    if R is not None and len(R):
        v = st.radio("Layer", ["rootzone", "surface"], horizontal=True, format_func=lambda x: {"rootzone": "Root zone (0–100 cm)", "surface": "Surface (0–5 cm)"}[x])
        st.plotly_chart(go.Figure([go.Scatter(x=g["date"], y=g[v], name=a, mode="lines") for a, g in R.groupby("area")]).update_layout(height=320, yaxis_title="m³/m³", hovermode="x unified", margin=dict(l=10, r=10, t=20, b=10)), width="stretch")
        st.caption(f"{R['date'].min():%Y-%m-%d} to {R['date'].max():%Y-%m-%d}. Compare levels over time, not between this model and other products.")
        st.download_button("Download recent daily (CSV)", R.to_csv(index=False).encode(), "smap_recent_daily.csv")
    elif R is not None: st.warning("No values were returned.")

if smap_cache_count() == 0:
    for t_ in tabs[1:3]:
        with t_: st.info("Retrieve SMAP monthly first (above). Nothing is estimated in its place.")
else:
    root, surf = get_smap("root", smap_cache_count()), get_smap("surf", smap_cache_count())
    area = st.sidebar.selectbox("Area", ["Lower Shire", "Chikwawa", "Nsanje"]); opacity = st.sidebar.slider("Raster opacity", 0.1, 1.0, 0.8)
    sel = gdf if area == "Lower Shire" else gdf[gdf.district == area]
    zr = sc.zstack(root); zs = sc.zstack(surf)
    with tabs[1]:
        rows = {}
        for d in ("Lower Shire", "Chikwawa", "Nsanje"):
            s_ = pd.Series(np.nanmean(root.values[:, masks[d]], axis=1), index=pd.DatetimeIndex(root.time.values)).dropna()
            t = s_.index[-1]; same = s_[s_.index.month == t.month]; base = same[(same.index.year >= config.SMAP_BASELINE[0]) & (same.index.year <= config.SMAP_BASELINE[1])]
            z = (s_.iloc[-1] - base.mean()) / base.std(ddof=1) if len(base) >= config.SMAP_MIN_BASELINE and base.std(ddof=1) > 0 else np.nan
            rows[d] = {"Latest month": f"{t:%Y-%m}", "Root-zone (m³/m³)": float(s_.iloc[-1]), "z vs 2016–2023": z, "Percentile in same month (%)": float((same < s_.iloc[-1]).mean() * 100) if len(same) >= 5 else np.nan}
        st.dataframe(pd.DataFrame(rows).T.style.format({"Root-zone (m³/m³)": "{:.3f}", "z vs 2016–2023": "{:+.2f}", "Percentile in same month (%)": "{:.0f}"}, na_rep="–"), width="stretch")
        st.caption("Percentile = share of same-calendar-month values in the record that are lower (about 10 values, so coarse).")
        name = st.selectbox("Layer", [n for n in L.SPEC if n.startswith("SMAP")], index=2)
        da_l = {"SMAP root-zone soil moisture (m³/m³)": root, "SMAP surface soil moisture (m³/m³)": surf, "SMAP root-zone anomaly (z)": zr, "SMAP surface anomaly (z)": zs}[name]; meta = L.meta(name)
        valid = [t for t in pd.DatetimeIndex(da_l.time.values) if np.isfinite(da_l.sel(time=t).values[masks[area]]).any()]
        d_ = st.select_slider("Month", options=valid, value=valid[-1], format_func=lambda t: f"{t:%Y-%m}")
        st_folium(raster_overlay_map(da_l.sel(time=d_), sel, f"{name}, {d_:%Y-%m}", meta["units"], cmap=meta["cmap"], diverging=meta["diverging"], vmin=meta["vmin"], vmax=meta["vmax"], opacity=opacity, source=meta["source"]),
                  height=460, use_container_width=True, returned_objects=[], key="smapmap")
        ts = pd.Series(np.nanmean(da_l.values[:, masks[area]], axis=1), index=pd.DatetimeIndex(da_l.time.values)).dropna()
        st.plotly_chart(go.Figure(go.Scatter(x=ts.index, y=ts.values, mode="lines")).update_layout(height=260, title=f"{name}, {area} mean", margin=dict(l=10, r=10, t=40, b=10)), width="stretch")
        st.download_button("Map for this month (GeoTIFF)", mp.to_geotiff_bytes(da_l.sel(time=d_), meta["units"], meta["source"], f"{d_:%Y-%m}", name), f"smap_{d_:%Y%m}.tif", "image/tiff")
    with tabs[2]:
        if soil_cache_count() == 0: st.info("Needs ERA5-Land soil moisture (Agricultural Drought page).")
        else:
            ns = soil_cache_count(); e1, e2, e3 = get_soil("sm1", ns), get_soil("sm2", ns), get_soil("sm3", ns); era_root = sc.era5_rootzone(e1, e2, e3)
            fmt = {"Mean ERA5-Land (m³/m³)": "{:.3f}", "Mean SMAP (m³/m³)": "{:.3f}", "Bias (m³/m³)": "{:+.3f}", "r (monthly)": "{:.2f}", "r (anomalies)": "{:.2f}", "Anomaly SD ratio (ERA5/SMAP)": "{:.2f}", "Drought-month agreement (CSI)": "{:.2f}", "Months": "{:.0f}"}
            tr = sc.area_table(era_root, root, masks); ts_ = sc.area_table(e1, surf, masks)
            st.subheader("Root zone: ERA5-Land (0–100 cm, depth-weighted) vs SMAP"); st.dataframe(tr.style.format(fmt, na_rep="–"), width="stretch")
            st.subheader("Surface: ERA5-Land 0–7 cm vs SMAP 0–5 cm"); st.dataframe(ts_.style.format(fmt, na_rep="–"), width="stretch")
            st.caption(f"Common months only; anomalies use the {config.SMAP_BASELINE[0]}–{config.SMAP_BASELINE[1]} baseline for both products. Levels differ by model soil parameters, so r (anomalies) and drought-month agreement are the meaningful measures.")
            ca = sc.cell_agreement(era_root, root)
            w = st.radio("Map", ["Anomaly correlation", "Drought frequency difference (ERA5 − SMAP, % of months)"], horizontal=True)
            if w.startswith("Anom"): st_folium(raster_overlay_map(ca["maps"]["r_z"], sel, "Root-zone anomaly correlation, ERA5-Land vs SMAP", "r", cmap="RdYlGn", vmin=0, vmax=1, opacity=opacity, source="common months"), height=420, use_container_width=True, returned_objects=[], key="sca")
            else: st_folium(raster_overlay_map(ca["maps"]["freq_era5"] - ca["maps"]["freq_smap"], sel, w, "% of months", diverging=True, opacity=opacity, source="common months"), height=420, use_container_width=True, returned_objects=[], key="scf")
            st.subheader("Does soil moisture respond to rainfall? (lagged correlation with the CHIRPS anomaly)")
            P = pd.Series(np.nanmean(da.values[:, masks[area]], axis=1), index=pd.DatetimeIndex(da.time.values)); P = P - P.groupby(P.index.month).transform("mean")
            def zs_(x): return pd.Series(np.nanmean(sc.zstack(x).values[:, masks[area]], axis=1), index=pd.DatetimeIndex(x.time.values))
            rr = pd.DataFrame({"ERA5-Land": sc.rainfall_response(P, zs_(era_root))["r"], "SMAP L4": sc.rainfall_response(P, zs_(root))["r"]}); rr.index.name = "lag (months)"
            st.dataframe(rr.style.format("{:.2f}", na_rep="–"), width="stretch")
            st.caption("Correlation between the monthly rainfall anomaly and the soil-moisture anomaly 0–3 months later. A plausible product shows positive correlation at short lags; this checks consistency, not truth.")
            st.subheader("What this means (computed from the numbers above)")
            for t in sc.recommendations(tr.loc[area], ca["summary"]): st.markdown(f"- {t}")
            from modules.summaries import save_summary
            save_summary("smap_crosscheck", "Soil-moisture cross-check (ERA5-Land vs SMAP L4)", area, dict(baseline=f"{config.SMAP_BASELINE[0]}-{config.SMAP_BASELINE[1]}"), sc.recommendations(tr.loc[area], ca["summary"]),
                         [("Root zone: ERA5-Land (0-100 cm) vs SMAP", tr), ("Surface: ERA5-Land 0-7 cm vs SMAP 0-5 cm", ts_), ("Correlation of soil-moisture anomaly with CHIRPS rainfall anomaly by lag", rr)],
                         banner="SMAP L4 is a model assimilating satellite data with a short (2016-2023) baseline; anomalies are indicative and agreement is not accuracy.")
            d1, d2 = st.columns(2); d1.download_button("Root-zone agreement (CSV)", tr.to_csv().encode(), "smap_vs_era5_rootzone.csv"); d2.download_button("Anomaly-correlation map (GeoTIFF)", mp.to_geotiff_bytes(ca["maps"]["r_z"], "r", "ERA5-Land vs SMAP", "common months", "root-zone anomaly correlation"), "smap_era5_r.tif", "image/tiff")
with tabs[3]:
    st.markdown("""
**Product.** SPL4SMGP (Level-4): a land-surface model (NASA Catchment) driven by meteorological forcing that assimilates SMAP L-band brightness temperatures, giving gap-free surface (0–5 cm) and root-zone (0–100 cm) soil moisture at 9 km, 3-hourly.
Monthly means are kept only if at least 90% of the 3-hourly steps exist and are placed on the 0.05° grid by nearest cell.

**Anomalies.** Standardised against the 2016–2023 same-month baseline (at least 6 years per month), so z-scores are indicative; the ERA5-Land soil-moisture anomaly (1991 baseline) remains the main long-record indicator.

**Cross-check.** ERA5-Land layers 1–3 are depth-weighted to 0–100 cm to match SMAP's root zone. Values, anomalies and drought months (z ≤ −1 of the area-mean series) are compared on identical months; neither product is truth.

**Limitations.** 9 km resolution cannot resolve fields; irrigation is not represented; absolute levels depend on model soil parameters; dense vegetation and surface conditions affect the assimilated radiances.
""")
provenance_panel(["NASA SMAP L4 soil moisture"] + (["ERA5-Land soil moisture"] if soil_cache_count() else []) + ["CHIRPS v2.0 monthly"])
