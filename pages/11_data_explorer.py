import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
import config
from pages._common import require_data
from modules import validation as vd
from utils import layers as L
from utils.helpers import (get_districts, layer_ctx, get_layer, counts, get_modis)
from utils.helpers_prov import PROVENANCE
from utils.visualization import line_chart

st.title("Data Explorer")
da0, masks = require_data()
gdf = get_districts()
C = counts(); ctx = layer_ctx(*C)
tabs = st.tabs(["Catalogue", "Time series", "Quality control", "Pixel table", "Station validation"])

with tabs[0]:
    inv = vd.dataset_inventory()
    st.subheader("What is stored (provenance)")
    st.dataframe(inv, width="stretch")
    st.subheader("Dataset documentation")
    cat = pd.DataFrame(PROVENANCE).T[["source", "resolution", "units", "coverage", "limitations"]]
    st.dataframe(cat, width="stretch")
    st.download_button("Download catalogue (CSV)", cat.to_csv().encode(), "dataset_catalogue.csv")

with tabs[1]:
    names = L.available(ctx)
    pick = st.multiselect("Layers", names, default=[n for n in ("Rainfall (mm/month)", "SPI-3") if n in names][:2])
    area = st.selectbox("Area", ["Lower Shire", "Chikwawa", "Nsanje"], key="deArea")
    cols = {}
    for n in pick:
        cols[n] = L.mask_series(get_layer(n, *C), masks[area])
    if cols:
        d = pd.DataFrame(cols)
        lo, hi = d.index.min().to_pydatetime(), d.index.max().to_pydatetime()
        a, b = st.slider("Date range", lo, hi, (lo, hi), format="YYYY-MM")
        d = d.loc[a:b]
        for n in pick:
            st.plotly_chart(line_chart(d[[n]].dropna(), f"{n} — {area} mean ({L.SPEC[n][0]})", L.SPEC[n][0]), width="stretch")
        st.dataframe(d.describe().T.style.format("{:.2f}"), width="stretch")
        st.download_button("Download table (CSV)", d.to_csv().encode(), "explorer_series.csv")
    else:
        st.info("Choose at least one layer.")

with tabs[2]:
    st.subheader("Missing data, units and plausibility")
    keys = [k for k in ("P", "imerg", "era5p", "pet", "aet", "sm", "smap_root", "smap_surf", "wapor_et", "wapor_ret", "wapor_npp", "t2m", "ndvi", "evi", "lst") if ctx.get(k) is not None]
    st.dataframe(pd.DataFrame([vd.plausibility(k, ctx[k], masks["Lower Shire"]) for k in keys]).set_index("dataset").style.format({"min": "{:.2f}", "max": "{:.2f}", "nodata_pct": "{:.2f}"}, na_rep="–"), width="stretch")
    st.caption("Ranges are physical bounds for the stated units; 'CHECK UNITS' means values fall outside them (data are never edited).")
    st.subheader("Temporal consistency (CHIRPS)")
    chk = vd.check_stack(ctx["P"], masks["Lower Shire"]); st.json({k: v for k, v in chk.items() if k != "missing_dates"} | {"missing_dates": chk["missing_dates"][:12]})
    st.subheader("Boundary clipping validation")
    st.dataframe(vd.boundary_clipping_report(gdf, masks, ctx["P"]).style.format({"polygon_km2": "{:,.0f}", "pixel_area_km2": "{:,.0f}", "ratio": "{:.2f}"}), width="stretch")
    st.caption("Pixel-assigned area should be within ±30% of the polygon area at 0.05° resolution; larger gaps mean the district is too small for this grid.")
    st.subheader("Outliers (robust z > 3.5, flagged not removed)")
    area = st.selectbox("Area", ["Lower Shire", "Chikwawa", "Nsanje"], key="qcArea")
    s = L.mask_series(ctx["P"], masks[area]); sa = (s - s.groupby(s.index.month).transform("median")); flag = vd.zscore_outliers(sa)
    st.write(f"{int(flag.sum())} of {len(s)} monthly area-mean rainfall values flagged (deviation from calendar-month median).")
    if flag.any(): st.dataframe(s[flag].to_frame("rain_mm"), width="stretch")
    if "ndvi" in ctx:
        st.subheader("Cloud contamination (MODIS)")
        nn, nl = get_modis("ndvi_n", C[4]), get_modis("lst_n", C[4])
        m = masks[area]
        cc = pd.DataFrame({"NDVI: % months with no valid composite": [float((np.nanmean(nn.values[:, m], axis=1) == 0).mean() * 100)],
                           "NDVI: mean valid composites/month": [float(np.nanmean(nn.values[:, m]))],
                           "LST: % months with no valid composite": [float((np.nanmean(nl.values[:, m], axis=1) == 0).mean() * 100)],
                           "LST: mean valid composites/month": [float(np.nanmean(nl.values[:, m]))]}, index=[area])
        st.dataframe(cc.T.style.format("{:.1f}"), width="stretch")
        st.caption("MOD13Q1 has about 2 composites per month and MOD11A2 about 4; low counts in the wet season reflect cloud.")
    st.subheader("Resolution check")
    st.write(f"CHIRPS grid step: {abs(float(ctx['P'].x[1] - ctx['P'].x[0])):.3f}° × {abs(float(ctx['P'].y[1] - ctx['P'].y[0])):.3f}°. "
             + ("ERA5-Land (~0.1°) is resampled by nearest neighbour; MODIS is area-averaged onto the same grid." if len(ctx) > 1 else ""))

with tabs[3]:
    lat = st.number_input("Latitude", float(ctx["P"].y.min()), float(ctx["P"].y.max()), float((gdf.total_bounds[1] + gdf.total_bounds[3]) / 2), format="%.4f")
    lon = st.number_input("Longitude", float(ctx["P"].x.min()), float(ctx["P"].x.max()), float((gdf.total_bounds[0] + gdf.total_bounds[2]) / 2), format="%.4f")
    pick = st.multiselect("Layers", L.available(ctx), default=[n for n in ("Rainfall (mm/month)", "SPI-3") if n in L.available(ctx)], key="pixlayers")
    if pick:
        d = pd.DataFrame({n: get_layer(n, *C).sel(y=lat, x=lon, method="nearest").to_series() for n in pick}).dropna(how="all")
        st.dataframe(d.tail(24).style.format("{:.2f}"), width="stretch")
        st.download_button("Download pixel time series (CSV)", d.to_csv().encode(), "pixel_series.csv")

with tabs[4]:
    from modules import station_validation as sv
    st.write("Upload station rainfall (CSV) to check CHIRPS against ground observations. Required columns: "
             "`date, station, lat, lon, rain_mm` (monthly totals, or daily values with the box ticked).")
    daily = st.checkbox("Rows are daily values (aggregate to months; months with < 25 valid days are dropped)")
    up = st.file_uploader("Station CSV", type="csv")
    if up is not None:
        try:
            stn, notes = sv.parse_upload(pd.read_csv(up), daily)
            j, n2 = sv.match_to_grid(stn, ctx["P"])
            for n in notes + n2: st.warning(n)
            if len(j) < 3:
                st.error("Not enough overlapping station and satellite months to compute statistics.")
            else:
                m = sv.metrics(j)
                c = st.columns(4); c[0].metric("Months compared", m["n"]); c[1].metric("Relative bias", f"{m['rel_bias_pct']:+.1f}%"); c[2].metric("Correlation r", f"{m['r']:.2f}"); c[3].metric("KGE", f"{m['kge']:.2f}")
                st.write(f"RMSE {m['rmse']:.1f} mm, MAE {m['mae']:.1f} mm, mean observed {m['mean_obs']:.1f} mm, mean CHIRPS {m['mean_sat']:.1f} mm.")
                fig = go.Figure(go.Scatter(x=j["obs_mm"], y=j["sat_mm"], mode="markers", text=j["station"]))
                mx = float(max(j["obs_mm"].max(), j["sat_mm"].max())); fig.add_trace(go.Scatter(x=[0, mx], y=[0, mx], mode="lines", name="1:1", line=dict(dash="dash")))
                fig.update_layout(height=380, xaxis_title="Station (mm/month)", yaxis_title="CHIRPS pixel (mm/month)", margin=dict(l=10, r=10, t=20, b=10)); st.plotly_chart(fig, width="stretch")
                ps = sv.per_station(j); st.dataframe(ps.style.format("{:.2f}", na_rep="–"), width="stretch")
                from utils.helpers import imerg_cache_count, get_imerg_monthly
                if imerg_cache_count():
                    grids_ = {"CHIRPS": ctx["P"], "IMERG": get_imerg_monthly(imerg_cache_count())}
                    if ctx.get("era5p") is not None: grids_["ERA5-Land"] = ctx["era5p"]
                    cmp_, both = sv.compare_products(stn, grids_)
                    if len(cmp_):
                        st.subheader(f"{' vs '.join(grids_)} against the same {len(both)} station-months"); st.dataframe(cmp_.style.format("{:.2f}", na_rep="–"), width="stretch")
                st.download_button("Download matched data (CSV)", j.to_csv(index=False).encode(), "station_vs_chirps.csv")
                st.caption("A point station and a 5 km pixel are different samples of rainfall; moderate scatter is expected. Large relative bias or low r suggests CHIRPS should be bias-corrected or treated cautiously locally.")
        except Exception as e:
            st.error(str(e))
