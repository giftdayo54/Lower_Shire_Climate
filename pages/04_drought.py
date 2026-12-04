import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
import config
from streamlit_folium import st_folium
from pages._common import require_data
from modules import drought_indices as di, rainfall_analysis as ra
from utils.helpers import get_districts, provenance_panel, get_era5, era5_cache_count, get_mod16, mod16_cache_count
from modules.evapotranspiration import regrid_to, water_balance
from utils.visualization import raster_overlay_map

st.title("Drought Monitoring")
da, masks = require_data()
gdf = get_districts()
df = ra.district_series(da, masks)

st.sidebar.header("Index settings")
index = st.sidebar.radio("Index", ["SPI", "SPEI"], horizontal=True)
scale = st.sidebar.selectbox("Accumulation (months)", [1, 3, 6, 12], index=1)
area = st.sidebar.selectbox("Area", ["Lower Shire", "Chikwawa", "Nsanje"])
thr = st.sidebar.selectbox("Drought threshold", [-1.0, -1.5, -2.0], format_func=lambda t: f"{index} ≤ {t}")
b0 = st.sidebar.number_input("Baseline start", 1981, 2010, config.BASELINE[0])
b1 = st.sidebar.number_input("Baseline end", 2005, 2025, config.BASELINE[1])
opacity = st.sidebar.slider("Raster opacity", 0.1, 1.0, 0.8)


base_stack = da
if index == "SPEI":
    if era5_cache_count() == 0:
        st.warning("SPEI needs ERA5-Land PET. Open **Evapotranspiration and Water Balance** and retrieve it first.")
        st.stop()
    from modules import et_crosscheck as xc
    era5_pet = regrid_to(get_era5("pet", era5_cache_count()), da)
    if mod16_cache_count():
        src = st.sidebar.selectbox("PET source for SPEI", xc.OPTIONS, help="MOD16 needs the 2001–2020 baseline; see the PET cross-check page.")
        pet = xc.pet_variant(src, era5_pet, get_mod16("pet", mod16_cache_count()))
        if src == "MOD16 PET" and b0 < 2001:
            st.sidebar.warning("MOD16 starts in 2000: baseline start set to 2001."); b0 = 2001
    else:
        src, pet = "ERA5-Land PET", era5_pet
    base_stack = water_balance(da, pet)                      # D = P - PET on common months


@st.cache_data(show_spinner="Computing index…")
def _series(index, n, scale, b0, b1, src=''):
    if index == "SPI":
        return di.spi_series(df, scale, (b0, b1))
    dd = pd.DataFrame({k: np.nanmean(base_stack.values[:, m], axis=1) for k, m in masks.items() if not k.startswith("__")},
                      index=pd.DatetimeIndex(base_stack.time.values))
    return di.spei_series(dd, scale, (b0, b1))


@st.cache_resource(show_spinner="Computing index maps…")
def _maps(index, n, scale, b0, b1, src=''):
    f = di.spi_maps if index == "SPI" else di.spei_maps
    return f(base_stack, scale, (b0, b1))


n = base_stack.sizes["time"]
spi = _series(index, n, scale, b0, b1, src if index == 'SPEI' else '')
maps = _maps(index, n, scale, b0, b1, src if index == 'SPEI' else '')
valid_dates = list(spi[area].dropna().index)
if not valid_dates:
    st.error(f"{index} could not be computed: the cached record is shorter than the baseline requires "
             f"(≥{di.MIN_BASELINE_YEARS} baseline years). Retrieve more years on the main page.")
    st.stop()

d = st.select_slider("Month", options=valid_dates, value=valid_dates[-1], format_func=lambda t: f"{t:%Y-%m}")
z = float(spi.loc[d, area])
c1, c2, c3 = st.columns(3)
c1.metric(f"{index}-{scale} {area}, {d:%b %Y}", f"{z:.2f}")
c2.metric("Category", di.classify(z))
pa = di.pct_area_in_drought(maps, masks["Lower Shire" if area == "Lower Shire" else area], thr)
c3.metric(f"Area with {index} ≤ {thr}", f"{pa.loc[d]:.0f}%")

sel = gdf if area == "Lower Shire" else gdf[gdf.district == area]
st_folium(raster_overlay_map(maps.sel(time=d), sel, f"{index}-{scale}, {d:%Y-%m}", f"{index} (σ)", diverging=True,
                             vmax=3.0, opacity=opacity, source="CHIRPS v2.0 (computed)"),
          height=520, use_container_width=True, returned_objects=[])

st.subheader(f"{index} time series")
s = spi[area].dropna()
fig = go.Figure(go.Bar(x=s.index, y=s.values, marker_color=[di.CAT_COLORS.get(di.classify(v)) for v in s.values],
                       hovertext=[di.classify(v) for v in s.values]))
fig.update_layout(height=360, yaxis_title=f"{index}-{scale}", margin=dict(l=10, r=10, t=30, b=10))
fig.add_hline(y=thr, line_dash="dash")
st.plotly_chart(fig, width="stretch")

st.subheader("Drought characteristics (area-mean index)")
rows = {a: di.drought_summary(spi[a], thr) for a in spi.columns}
st.dataframe(pd.DataFrame(rows).T.rename(columns=dict(
    months_assessed="Months assessed", pct_months_in_drought="% months in drought", n_events="Events",
    mean_duration="Mean duration (mo)", longest="Longest (mo)", recurrence_years="Recurrence (yr/event)")).round(1),
    width="stretch")
ev = di.drought_events(spi[area], thr)
if len(ev):
    st.dataframe(ev.round(2), width="stretch")
    st.download_button("Download events (CSV)", ev.to_csv(index=False).encode(), f"drought_events_{area}_{index}{scale}.csv")

st.subheader("Percentage of area in drought")
st.line_chart(di.pct_area_in_drought(maps, masks[area], thr))

if index == "SPEI":
    fs = maps.attrs.get("fallback_share", 0.0)
    (st.warning if fs > 0.05 else st.caption)(
        f"{fs:.0%} of SPEI values used the empirical fallback because the log-logistic fit was invalid "
        "(extremes are capped near ±2.2 there).")
with st.expander("Standardisation check (baseline index should have mean≈0, SD≈1)"):
    st.dataframe(di.verify_standardisation(spi, (b0, b1)).round(3))
st.info("VCI/VHI, soil-moisture and ET-anomaly layers arrive in Stages 5–6. SPI uses rainfall only; SPEI adds ERA5-Land PET (reanalysis, see data notes) and is the better indicator of heat/evaporative-demand drought. Neither is a direct measure of crop stress.")
st.download_button(f"Download {index} series (CSV)", spi.to_csv().encode(), f"{index.lower()}{scale}_series.csv")
provenance_panel(["CHIRPS v2.0 monthly"] + (["ERA5-Land monthly (PET, AET)"] if index == "SPEI" else []))
