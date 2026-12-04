import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
import config
from streamlit_folium import st_folium
from pages._common import require_data
from modules import rainfall_analysis as ra, drought_indices as di, climate_analysis as ca, rainfall_extremes as rx
from modules.evapotranspiration import regrid_to, water_balance
from modules.era5_land import fetch_bands
from modules.gee_connection import init_ee
from utils.geospatial import region_bounds
from utils.helpers import (get_districts, provenance_panel, get_era5, era5_cache_count, get_modis, veg_cache_count,
                           get_daily, daily_cache_count, get_t2m, t2m_cache_count)
from utils.visualization import raster_overlay_map, line_chart

st.title("Climate Variability and Change")
da, masks = require_data()
gdf = get_districts()
df = ra.district_series(da, masks)

st.sidebar.header("Settings")
area = st.sidebar.selectbox("Area", ["Lower Shire", "Chikwawa", "Nsanje"])
y_all = sorted({t.year for t in df.index})
y0, y1 = st.sidebar.slider("Analysis period (complete years)", min(y_all), max(y_all), (1991, max(y_all)))
alpha = st.sidebar.selectbox("Significance level", [0.01, 0.05, 0.10], index=1)
sm_, em_ = st.sidebar.number_input("Rainy season start month", 1, 12, config.RAINY_SEASON[0]), st.sidebar.number_input("Rainy season end month", 1, 12, config.RAINY_SEASON[1])
opacity = st.sidebar.slider("Raster opacity", 0.1, 1.0, 0.8)

with st.expander("Optional data retrieval (Earth Engine)"):
    ok, msg = init_ee(); (st.success if ok else st.warning)(msg)
    c1, c2 = st.columns(2)
    c1.write(f"Daily CHIRPS years cached: **{daily_cache_count()}**"); c2.write(f"2 m temperature years cached: **{t2m_cache_count()}**")
    if c1.button("Retrieve / update daily CHIRPS", disabled=not ok):
        bar = st.progress(0.0); r = rx.fetch_daily(da, progress=lambda f, y: bar.progress(f, text=f"Daily {y}"))
        st.success(f"{len(r['ok'])} years available"); [st.warning(f"{y}: {e}") for y, e in r["failed"][:3]]; st.cache_resource.clear()
    if c2.button("Retrieve / update ERA5-Land 2 m temperature", disabled=not ok):
        bar = st.progress(0.0)
        r = fetch_bands(region_bounds(gdf), {"t2m": "temperature_2m"}, config.T2M_CACHE, progress=lambda f, y: bar.progress(f, text=f"T2m {y}"))
        st.success(f"{len(r['ok'])} years available"); [st.warning(f"{y}: {e}") for y, e in r["failed"][:3]]; st.cache_resource.clear()


def area_monthly(x):
    return pd.Series(np.nanmean(x.values[:, masks[area]], axis=1), index=pd.DatetimeIndex(x.time.values))


# ------------------------------------------------------------ build annual series (only from retrieved data)
series, notes = {}, []
P = df[area]
series["Annual rainfall (mm)"] = ca.annual_from_monthly(P)
seas = ra.season_totals(df[[area]], sm_, em_)[area]; seas.index.name = "year"
series[f"Rainy-season rainfall {sm_:02d}–{em_:02d} (mm)"] = seas
series["Dry-season rainfall Jun–Sep (mm)"] = ra.season_totals(df[[area]], *config.DRY_SEASON)[area]
spi3 = di.spi_series(df[[area]], 3)[area]
series["% months in drought, SPI-3"] = (spi3.dropna() <= -1).groupby(spi3.dropna().index.year).mean() * 100
n_e = era5_cache_count()
if n_e:
    pet_m, aet_m = area_monthly(regrid_to(get_era5("pet", n_e), da)), area_monthly(regrid_to(get_era5("aet", n_e), da))
    series["Annual PET, ERA5-Land (mm)"] = ca.annual_from_monthly(pet_m)
    series["Annual AET, ERA5-Land (mm)"] = ca.annual_from_monthly(aet_m)
    d_m = (P - pet_m).dropna(); series["Annual P − PET (mm)"] = ca.annual_from_monthly(d_m)
    D = water_balance(da, regrid_to(get_era5("pet", n_e), da))
    dd = pd.DataFrame({area: np.nanmean(D.values[:, masks[area]], axis=1)}, index=pd.DatetimeIndex(D.time.values))
    sp3 = di.spei_series(dd, 3)[area].dropna(); series["% months in drought, SPEI-3"] = (sp3 <= -1).groupby(sp3.index.year).mean() * 100
else: notes.append("ERA5-Land PET/AET (water balance, SPEI)")
if t2m_cache_count():
    series["Mean annual 2 m temperature, ERA5-Land (°C)"] = ca.annual_from_monthly(area_monthly(get_t2m(t2m_cache_count())), "mean")
else: notes.append("2 m temperature")
if veg_cache_count():
    series["Mean annual daytime LST, MODIS (°C), 2001–"] = ca.annual_from_monthly(area_monthly(get_modis("lst", veg_cache_count())), "mean", 10)
else: notes.append("MODIS LST")
if notes: st.info("Not shown because not retrieved: " + "; ".join(notes) + ".")

tabs = st.tabs(["Trends", "Period comparison", "Variability", "Drought frequency", "Extreme rainfall", "Change maps"])

with tabs[0]:
    tt = ca.trend_table(series, y0, y1, alpha)
    show = tt[["first_year", "last_year", "n", "mean", "sen_slope", "sen_lo", "sen_hi", "mk_p", "ols_r2", "lag1_r", "cv_pct", "verdict"]].copy()
    show.columns = ["From", "To", "n", "Mean", "Sen slope /yr", "CI low", "CI high", "MK p", "OLS R²", "Lag-1 r", "CV %", "Verdict"]
    st.dataframe(show.style.format({c: "{:.2f}" for c in ["Mean", "Sen slope /yr", "CI low", "CI high", "MK p", "OLS R²", "Lag-1 r", "CV %"]}, na_rep="–"), width="stretch")
    st.caption("Observed variability is not the same as a climate trend. Records of ≤35 years are strongly affected by "
               "ENSO and decadal variability, so a significant slope here describes this window, not a long-term "
               "trend, and does not attribute change to anthropogenic climate change. Each variable is tested independently.")
    st.download_button("Download trend table (CSV)", tt.to_csv().encode(), f"climate_trends_{area}.csv")
    pick = st.selectbox("Plot", list(series))
    s = series[pick].dropna(); s = s[(s.index >= y0) & (s.index <= y1)]
    fig = go.Figure(go.Scatter(x=s.index, y=s.values, mode="lines+markers", name=pick))
    if len(s) >= 8:
        sl = tt.loc[pick, "sen_slope"]; med = np.median(s.values - sl * s.index.values)
        fig.add_trace(go.Scatter(x=s.index, y=sl * s.index.values + med, name="Sen's slope", line=dict(dash="dash")))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10)); st.plotly_chart(fig, width="stretch")

with tabs[1]:
    pick = st.selectbox("Variable", list(series), key="pc_var")
    pt = ca.period_table(series[pick].dropna())
    st.dataframe(pt.style.format("{:.2f}", na_rep="–"), width="stretch")
    st.caption("Periods follow the project definition (the last has only 5 years, so its comparisons are weak). "
               "Mann-Whitney U compares each period with the previous one; small samples have little power.")
    ann = ra.annual_raster(da)
    c1, c2 = st.columns(2)
    pa = c1.selectbox("Reference period", [f"{a}–{b}" for a, b in config.CHANGE_PERIODS], 0)
    pb = c2.selectbox("Comparison period", [f"{a}–{b}" for a, b in config.CHANGE_PERIODS], 2)
    prs = lambda t: tuple(int(v) for v in t.split("–"))
    pct = st.checkbox("Show as % change", value=False)
    diff = ca.period_difference_map(ann, prs(pa), prs(pb), pct)
    sel = gdf if area == "Lower Shire" else gdf[gdf.district == area]
    st_folium(raster_overlay_map(diff, sel, f"Annual rainfall change {pb} vs {pa}", "%" if pct else "mm/yr", diverging=True, opacity=opacity, source="CHIRPS v2.0 (computed)"),
              height=480, use_container_width=True, returned_objects=[], key="pdm")

with tabs[2]:
    pick = st.selectbox("Variable", list(series), key="var_var")
    s = series[pick].dropna(); win = st.slider("Rolling window (years)", 5, 15, 10)
    rv = ca.rolling_variability(s, win)
    fig = go.Figure([go.Scatter(x=rv.index, y=rv.rolling_cv_pct, name="Rolling CV (%)")])
    fig.update_layout(height=300, title=f"{win}-year rolling coefficient of variation", margin=dict(l=10, r=10, t=40, b=10)); st.plotly_chart(fig, width="stretch")
    z = (s - s.mean()) / s.std(ddof=1)
    st.plotly_chart(line_chart(z.to_frame("standardised anomaly"), "Standardised annual anomaly (whole record)", "σ", "bar"), width="stretch")
    pt = ca.period_table(s)[["n", "mean", "sd"]]; pt["CV %"] = pt["sd"] / pt["mean"] * 100
    st.dataframe(pt.style.format("{:.2f}", na_rep="–"), width="stretch")

with tabs[3]:
    thr = st.selectbox("Drought threshold", [-1.0, -1.5, -2.0], format_func=lambda t: f"index ≤ {t}")
    out = {"SPI-3": ca.drought_frequency_by_period(spi3, thr=thr), "SPI-6": ca.drought_frequency_by_period(di.spi_series(df[[area]], 6)[area], thr=thr)}
    if n_e:
        sp6 = di.spei_series(dd, 6)[area]
        out["SPEI-3"] = ca.drought_frequency_by_period(di.spei_series(dd, 3)[area], thr=thr); out["SPEI-6"] = ca.drought_frequency_by_period(sp6, thr=thr)
    for k, v in out.items():
        st.subheader(k); st.dataframe(v.style.format("{:.1f}", na_rep="–"), width="stretch")
    st.caption("Frequencies are shares of months, so the 2021–2025 row (≤ 60 months) is noisy. Overlapping accumulation windows make successive months dependent.")

with tabs[4]:
    if daily_cache_count() == 0:
        st.info("Retrieve daily CHIRPS above to compute RX1day, RX5day, CDD, CWD, R95p and SDII. Nothing is estimated from monthly data.")
    else:
        @st.cache_resource(show_spinner="Computing extreme indices…")
        def _ext(n, season):
            return rx.extreme_indices(get_daily(n), season)
        which = st.radio("Period", ["Calendar year", f"Rainy season {sm_:02d}–{em_:02d}"], horizontal=True)
        ds = _ext(daily_cache_count(), None if which == "Calendar year" else (sm_, em_))
        ex = {k: ca.area_year_series(ds[k], masks[area]) for k in ["RX1day", "RX5day", "CDD", "CWD", "R95p", "SDII", "PRCPTOT"]}
        tt = ca.trend_table({k: v for k, v in ex.items()}, y0, y1, alpha)
        st.dataframe(tt[["n", "mean", "sen_slope", "mk_p", "verdict"]].rename(columns={"sen_slope": "Sen slope /yr", "mk_p": "MK p"}).style.format({"mean": "{:.1f}", "Sen slope /yr": "{:.3f}", "MK p": "{:.3f}"}, na_rep="–"), width="stretch")
        idx = st.selectbox("Index", list(ex)); st.plotly_chart(line_chart(ex[idx].to_frame(idx), f"{idx} ({which})", "mm" if idx not in ("CDD", "CWD") else "days", "bar"), width="stretch")
        m = ds[idx].sel(year=slice(*config.BASELINE)).mean("year")
        st_folium(raster_overlay_map(m, gdf if area == "Lower Shire" else gdf[gdf.district == area], f"Mean {idx}, {config.BASELINE[0]}–{config.BASELINE[1]}", "days" if idx in ("CDD", "CWD") else "mm", cmap="YlGnBu", opacity=opacity, source="CHIRPS v2.0 daily (computed)"),
                  height=440, use_container_width=True, returned_objects=[], key="extmap")
        st.caption("Wet day ≥ 1 mm. R95p uses the per-pixel 95th percentile of baseline wet-day rainfall. Incomplete years/seasons are excluded. "
                   "CHIRPS daily underestimates convective peaks; interpret changes, not absolute magnitudes.")
        st.download_button("Download indices (CSV)", pd.DataFrame(ex).to_csv().encode(), f"rainfall_extremes_{area}.csv")

with tabs[5]:
    from utils.helpers import layer_ctx, counts, get_layer
    from modules import mapping as mp
    ctxm = layer_ctx(*counts())
    opts = {f"Rainfall, season {sm_:02d}–{em_:02d} (mm)": ("P", lambda: ca.season_raster(ctxm["P"], sm_, em_, "sum"), "mm"),
            "Rainfall, calendar year (mm)": ("P", lambda: ca.season_raster(ctxm["P"], 1, 12, "sum"), "mm"),
            "Rainfall, dry season Jun–Sep (mm)": ("P", lambda: ca.season_raster(ctxm["P"], 6, 9, "sum"), "mm")}
    if "pet" in ctxm:
        from modules.evapotranspiration import water_balance
        opts["PET, calendar year (mm)"] = ("pet", lambda: ca.season_raster(ctxm["pet"], 1, 12, "sum"), "mm")
        opts["AET, calendar year (mm)"] = ("aet", lambda: ca.season_raster(ctxm["aet"], 1, 12, "sum"), "mm")
        opts["P − PET, calendar year (mm)"] = ("pet", lambda: ca.season_raster(water_balance(ctxm["P"], ctxm["pet"]), 1, 12, "sum"), "mm")
        opts["Drought frequency, SPEI-3 (% of months per year)"] = ("pet", lambda: ca.drought_frequency_raster(get_layer("SPEI-3", *counts())), "%")
    opts["Drought frequency, SPI-3 (% of months per year)"] = ("P", lambda: ca.drought_frequency_raster(get_layer("SPI-3", *counts())), "%")
    if "t2m" in ctxm: opts["2 m temperature, annual mean (°C)"] = ("t2m", lambda: ca.season_raster(ctxm["t2m"], 1, 12, "mean"), "°C")
    if "lst" in ctxm: opts["MODIS daytime LST, annual mean (°C)"] = ("lst", lambda: ca.season_raster(ctxm["lst"], 1, 12, "mean"), "°C")
    if "sm" in ctxm: opts["Soil moisture 28–100 cm, annual mean (m³/m³)"] = ("sm", lambda: ca.season_raster(ctxm["sm"], 1, 12, "mean"), "m³/m³")
    vname = st.selectbox("Variable", list(opts), key="tm_var")
    mtype = st.radio("Map", ["Sen's slope per year", "% change per decade", "Only cells significant after FDR control"], horizontal=True)

    @st.cache_resource(show_spinner="Computing pixel-level Mann-Kendall / Sen's slope…")
    def _trend(var, a, b, alpha_, sm2, em2, cnts):
        return ca.trend_maps(opts[var][1](), a, b, alpha_)

    try:
        tm = _trend(vname, y0, y1, alpha, sm_, em_, counts())
    except ValueError as e:
        st.warning(str(e)); st.stop()
    unit = opts[vname][2]
    sel_ = gdf if area == "Lower Shire" else gdf[gdf.district == area]
    slope = tm["slope"]
    if mtype.startswith("% change"): layer_, lab, u_ = tm["pct_per_decade"], "% change per decade", "%/decade"
    elif mtype.startswith("Only"): layer_, lab, u_ = slope.where(tm["significant_fdr"]), "Sen's slope (FDR-significant cells only)", f"{unit}/yr"
    else: layer_, lab, u_ = slope, "Sen's slope", f"{unit}/yr"
    st_folium(raster_overlay_map(layer_, sel_, f"{vname}: {lab}, {y0}–{y1}", u_, diverging=True, opacity=opacity, source="computed from retrieved data"),
              height=480, use_container_width=True, returned_objects=[], key="tmmap")
    m_ = masks[area]; vs = tm["significant"].values[m_]; vf = tm["significant_fdr"].values[m_]
    ok_ = np.isfinite(tm["mk_p"].values[m_])
    c1, c2, c3 = st.columns(3)
    c1.metric("Area-mean slope", f"{np.nanmean(slope.values[m_]):+.2f} {unit}/yr"); c2.metric(f"Cells p < {alpha}", f"{vs[ok_].mean() * 100:.0f}%" if ok_.any() else "–"); c3.metric("Cells significant after FDR", f"{vf[ok_].mean() * 100:.0f}%" if ok_.any() else "–")
    st.caption(f"{int(tm['n_years'].max())} complete years per cell at most. Neighbouring cells are spatially correlated, so significant cells cluster by construction; the FDR share is the safer number. "
               "A significant slope describes variability in this window, not attribution to climate change. Seasons or years with any missing month are excluded.")
    rows = {d: dict(mean_slope=float(np.nanmean(slope.values[masks[d]])), pct_per_decade=float(np.nanmean(tm["pct_per_decade"].values[masks[d]])),
                    cells_fdr_significant_pct=float(tm["significant_fdr"].values[masks[d]][np.isfinite(tm["mk_p"].values[masks[d]])].mean() * 100)) for d in ("Chikwawa", "Nsanje")}
    st.dataframe(pd.DataFrame(rows).T.style.format("{:.2f}"), width="stretch")
    d1, d2 = st.columns(2)
    d1.download_button("Slope map (GeoTIFF)", mp.to_geotiff_bytes(slope, f"{unit}/yr", "computed", f"{y0}-{y1}", f"Sen slope {vname}"), "trend_slope.tif", "image/tiff")
    d2.download_button("Mann-Kendall p-value map (GeoTIFF)", mp.to_geotiff_bytes(tm["mk_p"], "p", "computed", f"{y0}-{y1}", f"MK p {vname}"), "trend_pvalue.tif", "image/tiff")

provenance_panel(["CHIRPS v2.0 monthly"] + (["ERA5-Land monthly (PET, AET)"] if n_e else []) + (["CHIRPS v2.0 daily"] if daily_cache_count() else [])
                 + (["ERA5-Land 2 m temperature"] if t2m_cache_count() else []) + (["MODIS LST (MOD11A2 v061)"] if veg_cache_count() else []))
