import pandas as pd, streamlit as st
import config
from streamlit_folium import st_folium
from pages._common import require_data
from modules import rainfall_analysis as ra
from utils.helpers import get_districts, provenance_panel
from utils.visualization import raster_overlay_map, line_chart

st.title("Rainfall Monitoring")
da, masks = require_data()
gdf = get_districts()
df = ra.district_series(da, masks)
times = pd.DatetimeIndex(da.time.values)

st.sidebar.header("Map controls")
area = st.sidebar.selectbox("Area", ["Lower Shire", "Chikwawa", "Nsanje"])
mode = st.sidebar.radio("Aggregation", ["Monthly", "Season", "Annual", "Climatology (baseline mean)"])
layer = st.sidebar.radio("Layer", ["Rainfall total", "Anomaly (mm)", "Deviation (%)"])
opacity = st.sidebar.slider("Raster opacity", 0.1, 1.0, 0.75)

if mode == "Monthly":
    d = st.sidebar.select_slider("Month", options=list(times), value=times[-1], format_func=lambda t: f"{t:%Y-%m}")
    start = end = f"{d:%Y-%m}"
elif mode == "Season":
    sm = st.sidebar.number_input("Start month", 1, 12, config.RAINY_SEASON[0])
    em = st.sidebar.number_input("End month", 1, 12, config.RAINY_SEASON[1])
    yrs = list(ra.season_totals(df[["Lower Shire"]], sm, em).index)
    y = st.sidebar.selectbox("Season starting in year", yrs[::-1])
    start = f"{y}-{sm:02d}"
    ey = y + 1 if sm > em else y
    end = f"{ey}-{em:02d}"
elif mode == "Annual":
    y = st.sidebar.selectbox("Year", sorted({t.year for t in times if (times.year == t.year).sum() == 12}, reverse=True))
    start, end = f"{y}-01", f"{y}-12"
else:
    start, end = f"{config.BASELINE[0]}-01", f"{config.BASELINE[1]}-12"

if mode.startswith("Climatology"):
    n_years = config.BASELINE[1] - config.BASELINE[0] + 1
    raster = da.sel(time=slice(start, end)).sum("time", skipna=False) / n_years
    title, units = f"Mean annual rainfall {config.BASELINE[0]}–{config.BASELINE[1]}", "mm/year"
elif layer == "Rainfall total":
    raster = ra.raster_aggregate(da, start, end); title, units = f"Rainfall {start} to {end}", "mm"
else:
    pct = layer.startswith("Dev")
    raster = ra.raster_anomaly(da, start, end, pct=pct)
    title = f"Rainfall {'deviation' if pct else 'anomaly'} {start} to {end} vs {config.BASELINE[0]}–{config.BASELINE[1]}"
    units = "%" if pct else "mm"

sel = gdf if area == "Lower Shire" else gdf[gdf.district == area]
m = raster_overlay_map(raster, sel, title, units, diverging=(layer != "Rainfall total" and not mode.startswith("Clim")),
                       opacity=opacity)
st_folium(m, height=560, use_container_width=True, returned_objects=[])

st.subheader("Pixel inspection")
c1, c2 = st.columns(2)
lat = c1.number_input("Latitude", float(da.y.min()), float(da.y.max()), float((sel.total_bounds[1] + sel.total_bounds[3]) / 2), format="%.4f")
lon = c2.number_input("Longitude", float(da.x.min()), float(da.x.max()), float((sel.total_bounds[0] + sel.total_bounds[2]) / 2), format="%.4f")
pv = raster.sel(y=lat, x=lon, method="nearest")
st.write(f"Nearest CHIRPS pixel centre ({float(pv.y):.3f}, {float(pv.x):.3f}): **{float(pv):.1f} {units}**")

st.subheader("Time series")
res = st.radio("Resolution", ["Monthly", "Season (Nov–Apr)", "Annual"], horizontal=True)
if res == "Monthly":
    st.plotly_chart(line_chart(df[[area]] if area != "Lower Shire" else df, "Monthly rainfall", "mm", "bar"), width="stretch")
elif res.startswith("Season"):
    st.plotly_chart(line_chart(ra.season_totals(df, *config.RAINY_SEASON), "Nov–Apr rainfall (labelled by start year)", "mm", "bar"), width="stretch")
else:
    st.plotly_chart(line_chart(ra.annual_totals(df), "Annual rainfall", "mm", "bar"), width="stretch")
from utils.helpers import daily_cache_count, get_daily
if daily_cache_count():
    with st.expander("Daily rainfall map (CHIRPS daily)"):
        dd_ = get_daily(daily_cache_count()); days = list(pd.DatetimeIndex(dd_.time.values))
        day = st.select_slider("Day", options=days, value=days[-1], format_func=lambda t: f"{t:%Y-%m-%d}", key="dayslider")
        st_folium(raster_overlay_map(dd_.sel(time=day), sel, f"Daily rainfall {day:%Y-%m-%d}", "mm/day", vmin=0, opacity=opacity, source="CHIRPS v2.0 daily"),
                  height=420, use_container_width=True, returned_objects=[], key="daymap")
else:
    st.caption("Daily rainfall maps become available after retrieving daily CHIRPS on the Climate Variability and Change page.")
st.download_button("Download monthly series (CSV)", df.to_csv().encode(), "lower_shire_monthly_rainfall.csv")
if masks["__fallback__"]:
    st.warning(f"No pixel centres inside {masks['__fallback__']}; touched pixels used.")
provenance_panel(["CHIRPS v2.0 monthly", "geoBoundaries gbOpen MWI ADM2"])
