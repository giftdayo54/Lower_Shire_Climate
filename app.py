"""Lower Shire Climate Intelligence — entry page: data status, download and update."""
import streamlit as st
import config
from utils.geospatial import region_bounds
from utils.helpers import get_districts, cache_count, provenance_panel
from modules import data_acquisition as da_

st.set_page_config(page_title="Lower Shire Climate Intelligence", layout="wide", page_icon="🌧️")
st.title("Lower Shire Climate Intelligence")
st.caption("Rainfall and drought monitoring for Chikwawa and Nsanje districts, Malawi. "
           "All maps and statistics are computed from retrieved data; nothing here is simulated.")

try:
    gdf = get_districts()
except Exception as e:
    st.error(f"District boundaries could not be loaded: {e}")
    st.stop()

c1, c2 = st.columns(2)
for col, (_, r) in zip((c1, c2), gdf.iterrows()):
    col.metric(r["district"], f"{r['area_km2']:,.0f} km²")

st.subheader("Data status")
n = cache_count()
st.write(f"Cached CHIRPS monthly rasters: **{n}**")
end = da_.last_complete_month()
start_year = st.number_input("First year to retrieve", 1981, end[0], config.CHIRPS_START_YEAR)
st.caption(f"Retrieves {start_year}-01 to {end[0]}-{end[1]:02d}. Only the study-area window is read and "
           "cached; re-running fetches only missing months (this is also how you update with new observations).")

if st.button("Retrieve / update CHIRPS monthly", type="primary"):
    bar = st.progress(0.0)
    res = da_.fetch_monthly(region_bounds(gdf), int(start_year), end,
                            progress=lambda f, s: bar.progress(f, text=f"CHIRPS {s}"))
    st.success(f"Available: {len(res['ok'])} months.")
    if res["failed"]:
        st.warning(f"{len(res['failed'])} months failed (not filled or estimated). First error: {res['failed'][0]}")
        st.dataframe(res["failed"], width="stretch")
    st.cache_resource.clear()

provenance_panel(["CHIRPS v2.0 monthly", "geoBoundaries gbOpen MWI ADM2"])
