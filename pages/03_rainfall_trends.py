import pandas as pd, streamlit as st
import config
from streamlit_folium import st_folium
from pages._common import require_data
from modules import rainfall_analysis as ra
from utils import statistics as S
from utils.helpers import get_districts, provenance_panel
from utils.visualization import raster_overlay_map, line_chart

st.title("Rainfall Anomalies and Trends")
da, masks = require_data()
gdf = get_districts()
df = ra.district_series(da, masks)

st.sidebar.header("Settings")
b0 = st.sidebar.number_input("Baseline start", 1981, 2024, config.BASELINE[0])
b1 = st.sidebar.number_input("Baseline end", 1981, 2025, config.BASELINE[1])
sm = st.sidebar.number_input("Season start month", 1, 12, config.RAINY_SEASON[0])
em = st.sidebar.number_input("Season end month", 1, 12, config.RAINY_SEASON[1])
alpha = st.sidebar.selectbox("Significance level", [0.01, 0.05, 0.10], index=1)
area = st.sidebar.selectbox("Area", ["Lower Shire", "Chikwawa", "Nsanje"])

an = ra.monthly_anomalies(df, (b0, b1))[area]
st.subheader("Monthly anomalies")
st.plotly_chart(line_chart(an[["anomaly_mm"]], f"Monthly anomaly vs {b0}–{b1} (mm)", "mm", "bar"), width="stretch")
st.plotly_chart(line_chart(an[["z"]], "Standardised monthly anomaly (z)", "z", "bar"), width="stretch")

ann, seas = ra.annual_totals(df), ra.season_totals(df, sm, em)
rows = []
for label, tab, idx in (("Annual", ann, ann.index), (f"Season {sm:02d}–{em:02d}", seas, seas.index)):
    for a in tab.columns:
        y = tab[a].values
        mk, sen, lr = S.mann_kendall(y, alpha), S.sens_slope(y, idx.values), S.linear_regression(y, idx.values)
        rows.append({"Series": label, "Area": a, "n": mk["n"], "Mean (mm)": y.mean(), "CV (%)": S.coefficient_of_variation(y),
                     "MK Z": mk["Z"], "MK p": mk["p"], "Trend": mk["trend"], "Sen slope (mm/yr)": sen["slope"],
                     "Sen 95% CI": f"[{sen['lo']:.1f}, {sen['hi']:.1f}]", "OLS slope (mm/yr)": lr["slope"], "OLS R²": lr["r2"]})
res = pd.DataFrame(rows)
st.subheader("Trend statistics")
st.dataframe(res.style.format({c: "{:.3f}" for c in ["MK Z", "MK p", "OLS R²"]} | {c: "{:.1f}" for c in
             ["Mean (mm)", "CV (%)", "Sen slope (mm/yr)", "OLS slope (mm/yr)"]}), width="stretch")
st.caption(f"{ann.shape[0]} complete years available. A 30–35-year record can show whether rainfall changed "
           "over the record but cannot by itself attribute change to climate change; interpret with variability "
           "(e.g. ENSO) in mind. Seasons are labelled by start year; incomplete seasons are excluded.")
st.download_button("Download trend table (CSV)", res.to_csv(index=False).encode(), "rainfall_trends.csv")

c1, c2 = st.columns(2)
c1.plotly_chart(line_chart(ann[[area]], "Annual rainfall", "mm", "bar"), width="stretch")
c2.plotly_chart(line_chart(seas[[area]], "Seasonal rainfall", "mm", "bar"), width="stretch")

if st.checkbox("Compute pixel-level trend map (annual totals)"):
    with st.spinner("Running Mann-Kendall / Sen's slope per pixel…"):
        tr = ra.pixel_trends(ra.annual_raster(da), alpha)
    st_folium(raster_overlay_map(tr.sen_slope_mm_per_yr, gdf, "Sen's slope of annual rainfall", "mm/yr", diverging=True),
              height=520, use_container_width=True, returned_objects=[])
    st.write(f"Pixels with p<{alpha}: **{float(tr.significant.mean())*100:.1f}%**; after false-discovery-rate control "
             f"(Benjamini-Hochberg): **{float(tr.significant_fdr.mean())*100:.1f}%**. With ~35 samples per pixel and "
             "spatially correlated rainfall, uncorrected counts overstate field significance.")

st.subheader("Period comparison")
p1, p2 = st.columns(2)
y1 = p1.number_input("Year A", 1981, 2025, 2015); y2 = p2.number_input("Year B", 1981, 2025, 2024)
if y1 in ann.index and y2 in ann.index:
    st.dataframe(ann.loc[[y1, y2]].T.assign(difference=lambda d: d[y2] - d[y1]).round(1))
else:
    st.info("One of the selected years is not a complete year in the cache.")
provenance_panel(["CHIRPS v2.0 monthly"])
