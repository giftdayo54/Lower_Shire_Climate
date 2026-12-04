import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from streamlit_folium import st_folium
import config
from pages._common import require_data
from modules import et_crosscheck as xc, mapping as mp
from modules.evapotranspiration import regrid_to
from modules.gee_connection import init_ee
from utils.helpers import (get_districts, provenance_panel, get_era5, era5_cache_count, get_mod16, mod16_cache_count, cache_count)
from utils.visualization import raster_overlay_map

st.title("PET and ET Cross-check (ERA5-Land vs MOD16)")
st.info("MOD16 is also a model estimate, so agreement shows consistency, not accuracy. Large disagreement flags where the PET chain behind SPEI is uncertain; "
        "station FAO-56 PET or flux-tower ET remain the real reference.")
da, masks = require_data(); gdf = get_districts()

with st.expander("Retrieve MOD16A2GF (Earth Engine)", expanded=mod16_cache_count() == 0):
    ok, msg = init_ee(); (st.success if ok else st.warning)(msg)
    st.write(f"Cached MOD16 years: **{mod16_cache_count()}**")
    if st.button("Retrieve / update MOD16 ET and PET", disabled=not ok, type="primary"):
        from modules.mod16 import fetch_mod16
        bar = st.progress(0.0); r = fetch_mod16(da, progress=lambda f, y: bar.progress(f, text=f"MOD16 {y}"))
        st.success(f"{len(r['ok'])} years available"); [st.warning(f"{y}: {e}") for y, e in r["failed"][:3]]; st.cache_resource.clear()
if mod16_cache_count() == 0 or era5_cache_count() == 0:
    st.info("Needs both MOD16 (above) and ERA5-Land PET/AET (Water Balance page). Nothing is estimated in their place."); st.stop()

n_e, n_m = era5_cache_count(), mod16_cache_count()
e_pet, e_aet = regrid_to(get_era5("pet", n_e), da), regrid_to(get_era5("aet", n_e), da)
m_pet, m_et = get_mod16("pet", n_m), get_mod16("et", n_m)
area = st.sidebar.selectbox("Area", ["Lower Shire", "Chikwawa", "Nsanje"]); opacity = st.sidebar.slider("Raster opacity", 0.1, 1.0, 0.8)
sel = gdf if area == "Lower Shire" else gdf[gdf.district == area]
tabs = st.tabs(["Agreement", "Seasonal cycle", "SPEI sensitivity to the PET source", "Downloads"])

with tabs[0]:
    pet_t, et_t = xc.area_table(e_pet, m_pet, masks), xc.area_table(e_aet, m_et, masks)
    fmt = {"Mean candidate (mm/mo)": "{:.0f}", "Mean MOD16 (mm/mo)": "{:.0f}", "Bias (mm/mo)": "{:+.0f}", "Relative bias (%)": "{:+.0f}", "RMSE (mm/mo)": "{:.0f}", "r (monthly)": "{:.2f}", "r (anomalies)": "{:.2f}", "KGE": "{:.2f}", "Months": "{:.0f}"}
    st.subheader("PET: ERA5-Land vs MOD16"); st.dataframe(pet_t.style.format(fmt, na_rep="–"), width="stretch")
    st.subheader("Actual ET: ERA5-Land total evaporation vs MOD16 ET"); st.dataframe(et_t.style.format(fmt, na_rep="–"), width="stretch")
    st.caption("r (monthly) includes the shared seasonal cycle and is always flattering; r (anomalies) removes calendar-month means and measures real month-to-month agreement. "
               "ERA5-Land total evaporation includes bare-soil, open-water and other surfaces, while MOD16 ET exists only over vegetated land, so some ET differences are definitional.")
    which = st.radio("Map", ["PET relative bias (%)", "PET anomaly correlation", "ET relative bias (%)", "ET anomaly correlation"], horizontal=True)
    cm = xc.cell_maps(e_pet, m_pet) if which.startswith("PET") else xc.cell_maps(e_aet, m_et)
    if "bias" in which: st_folium(raster_overlay_map(cm["rel_bias_pct"].clip(-60, 60), sel, which, "%", diverging=True, vmax=60, opacity=opacity, source="ERA5-Land vs MOD16"), height=440, use_container_width=True, returned_objects=[], key="xb")
    else: st_folium(raster_overlay_map(cm["r_anom"], sel, which, "r", cmap="RdYlGn", vmin=0, vmax=1, opacity=opacity, source="ERA5-Land vs MOD16"), height=440, use_container_width=True, returned_objects=[], key="xr")
    st.session_state["xc_cm"] = {k: cm[k] for k in ("rel_bias_pct", "r_anom")}

with tabs[1]:
    c1 = xc.seasonal_cycle(e_pet, m_pet, masks[area]); c2 = xc.seasonal_cycle(e_aet, m_et, masks[area])
    for title, c in (("PET (mm/month)", c1), ("Actual ET (mm/month)", c2)):
        fig = go.Figure([go.Scatter(x=c.index, y=c[k], name=k, mode="lines+markers") for k in c]); fig.update_layout(height=300, title=f"{title}, {area}, common months", xaxis_title="Month", margin=dict(l=10, r=10, t=40, b=10)); st.plotly_chart(fig, width="stretch")
    st.caption(f"Annual means over common months: PET ERA5-Land {c1['ERA5-Land'].sum():.0f} vs MOD16 {c1['MOD16'].sum():.0f} mm; ET ERA5-Land {c2['ERA5-Land'].sum():.0f} vs MOD16 {c2['MOD16'].sum():.0f} mm.")

with tabs[2]:
    st.write("SPEI is recomputed with each PET source on identical months and cells (baseline 2001–2020, the MOD16-compatible window). The comparison isolates the effect of the PET source.")
    c1, c2, c3 = st.columns(3)
    a_opt = c1.selectbox("Source A", xc.OPTIONS, 0); b_opt = c2.selectbox("Source B", xc.OPTIONS, 1); scale = c3.selectbox("SPEI accumulation", [1, 3, 6, 12], 1)

    @st.cache_resource(show_spinner="Computing SPEI under both PET sources…")
    def _sens(a_, b_, sc, n1, n2):
        return xc.spei_sensitivity(da, xc.pet_variant(a_, e_pet, m_pet), xc.pet_variant(b_, e_pet, m_pet), sc)
    if a_opt == b_opt: st.info("Choose two different sources.")
    else:
        S = _sens(a_opt, b_opt, scale, n_e, n_m); s = S["summary"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Median cell correlation", f"{s['median_cell_r']:.2f}"); k2.metric("Drought-month agreement (CSI)", f"{s['csi']:.2f}")
        k3.metric(f"Drought freq. A / B", f"{s['freq_a']:.1f}% / {s['freq_b']:.1f}%"); k4.metric("Mean |SPEI difference|", f"{s['mean_abs_diff']:.2f}")
        st.caption(f"Months with SPEI ≤ −1: both {s['hits']}, only A {s['only_a']}, only B {s['only_b']}. Empirical-fallback share: A {s['fallback_a']:.0%}, B {s['fallback_b']:.0%} "
                   "(dry-season water balance is near-symmetric, so a rank-based standardisation is often used; extremes are capped near ±2.2 there).")
        which = st.radio("Map", ["Correlation between the two SPEI series", "Drought frequency difference (A − B, % of months)"], horizontal=True)
        if which.startswith("Corr"): st_folium(raster_overlay_map(S["maps"]["r"], sel, which, "r", cmap="RdYlGn", vmin=0, vmax=1, opacity=opacity, source="SPEI recomputed"), height=420, use_container_width=True, returned_objects=[], key="sr")
        else: st_folium(raster_overlay_map(S["maps"]["freq_a"] - S["maps"]["freq_b"], sel, which, "% of months", diverging=True, opacity=opacity, source="SPEI recomputed"), height=420, use_container_width=True, returned_objects=[], key="sf")
        row = pet_t.loc[area] if "pet_t" in globals() else xc.area_table(e_pet, m_pet, masks).loc[area]
        st.subheader("What this means (computed from the numbers above)")
        for t in xc.recommendations(row, S): st.markdown(f"- {t}")
        st.session_state["xc_sens"] = dict(a=a_opt, b=b_opt, scale=scale, **s)

with tabs[3]:
    t1 = xc.area_table(e_pet, m_pet, masks); t2 = xc.area_table(e_aet, m_et, masks)
    d1, d2 = st.columns(2)
    d1.download_button("PET agreement table (CSV)", t1.to_csv().encode(), "pet_agreement.csv"); d2.download_button("ET agreement table (CSV)", t2.to_csv().encode(), "et_agreement.csv")
    f = xc.monthly_scale_factors(e_pet, m_pet)
    fac = pd.DataFrame({d: np.nanmean(f[:, masks[d].ravel()], axis=1) for d in ("Lower Shire", "Chikwawa", "Nsanje")}, index=range(1, 13)).rename_axis("month")
    st.write("Monthly factors that scale ERA5-Land PET to MOD16 PET (2001–2020; clipped to 0.3–3)"); st.dataframe(fac.style.format("{:.2f}"), width="stretch")
    d1.download_button("Scale factors (CSV)", fac.to_csv().encode(), "pet_scale_factors.csv")
    cm = xc.cell_maps(e_pet, m_pet)
    d2.download_button("PET relative bias map (GeoTIFF)", mp.to_geotiff_bytes(cm["rel_bias_pct"], "%", "ERA5-Land vs MOD16", "common months", "PET relative bias"), "pet_rel_bias.tif", "image/tiff")
    st.caption("The scaled-PET option is a sensitivity tool calibrated on 2001–2020; it adopts MOD16's level, which is itself uncertain. Prefer station-based calibration when available.")
from modules.summaries import save_summary
_sens = st.session_state.get("xc_sens"); _kp = xc.recommendations(pet_t.loc[area], dict(summary=_sens)) if _sens else []
save_summary("pet_crosscheck", "PET and ET cross-check (ERA5-Land vs MOD16)", area, dict(spei_sources=(f"{_sens['a']} vs {_sens['b']}, SPEI-{_sens['scale']}" if _sens else "not run")), _kp,
             [("PET: ERA5-Land vs MOD16", pet_t), ("Actual ET: ERA5-Land vs MOD16", et_t)],
             banner="MOD16 is also a model estimate: agreement indicates consistency, not accuracy.")
provenance_panel(["ERA5-Land monthly (PET, AET)", "MODIS MOD16A2GF ET/PET", "CHIRPS v2.0 monthly"])
