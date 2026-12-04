import pandas as pd, streamlit as st
import config
from pages._common import require_data
from modules import rainfall_analysis as ra, validation
from utils.helpers import get_districts, provenance_panel
from utils.visualization import line_chart

st.title("Overview Dashboard")
da, masks = require_data()
gdf = get_districts()
df = ra.district_series(da, masks)
last = df.index.max()
an = ra.monthly_anomalies(df)

st.caption(f"Latest CHIRPS month: {last:%B %Y}. Drought category, SPEI, soil moisture and vegetation "
           "indicators arrive in Stages 4–6 and are intentionally not shown yet.")
cols = st.columns(3)
for col, area in zip(cols, ["Lower Shire", "Chikwawa", "Nsanje"]):
    a = an[area].loc[last]
    col.subheader(area)
    col.metric(f"Rainfall {last:%b %Y}", f"{a.rain_mm:.0f} mm", f"{a.anomaly_mm:+.0f} mm vs {config.BASELINE[0]}–{config.BASELINE[1]} normal")
    col.metric("Deviation from normal", "n/a (dry-season normal ≈ 0)" if pd.isna(a.pct_dev) else f"{a.pct_dev:+.0f}%")

s_start = last.year if last.month >= config.RAINY_SEASON[0] else last.year - 1
seas = df[(df.index >= f"{s_start}-{config.RAINY_SEASON[0]:02d}-01")]
st.subheader(f"Rainy-season-to-date (from Nov {s_start})")
cum = seas.cumsum()
st.plotly_chart(line_chart(cum, "Cumulative rainfall since 1 November", "mm"), width="stretch")
st.caption("Season-to-date total vs. the same months' normal:")
clim = ra.monthly_climatology(df)
normal = sum(clim[("Lower Shire", "mean")].loc[m] for m in seas.index.month)
st.write(f"Lower Shire: **{seas['Lower Shire'].sum():.0f} mm** observed vs **{normal:.0f} mm** normal "
         f"({(seas['Lower Shire'].sum()/normal-1)*100:+.0f}%).")

st.plotly_chart(line_chart(df.loc[f"{last.year-3}":], "Monthly rainfall, last 3+ years", "mm", "bar"),
                width="stretch")
from utils import layers as L
from utils.helpers import layer_ctx, get_layer, counts
from modules import drought_indices as di, vegetation_analysis as va
_C = counts(); _ctx = layer_ctx(*_C); _av = L.available(_ctx)
st.subheader("Drought and condition indicators")
st.caption("Each indicator is shown separately with the month it refers to; they measure different processes.")
_rows = []
for _area in ("Lower Shire", "Chikwawa", "Nsanje"):
    _r = {"Area": _area}
    for _n, _lab in (("SPI-3", "SPI-3"), ("SPEI-3", "SPEI-3"), ("Soil moisture anomaly (z)", "Soil moisture z"), ("VHI", "VHI")):
        if _n in _av:
            _s = L.mask_series(get_layer(_n, *_C), masks[_area]).dropna()
            if len(_s):
                _v = float(_s.iloc[-1]); _r[_lab] = f"{_v:.2f} ({_s.index[-1]:%b %Y})"
                if _n == "SPI-3":
                    _r["SPI-3 category"] = di.classify(_v)
                    _pa = di.pct_area_in_drought(get_layer("SPI-3", *_C), masks[_area]).dropna()
                    if len(_pa): _r["% area SPI-3 ≤ −1"] = f"{_pa.iloc[-1]:.0f}%"
                if _n == "VHI": _r["VHI class"] = va.classify_vhi(_v)
    _rows.append(_r)
st.dataframe(pd.DataFrame(_rows).set_index("Area"), width="stretch")
_miss = [lab for n, lab in (("SPEI-3", "SPEI (needs ERA5-Land PET)"), ("Soil moisture anomaly (z)", "soil moisture"), ("VHI", "vegetation condition (needs MODIS)")) if n not in _av]
if _miss: st.info("Not shown because the data are not retrieved yet: " + ", ".join(_miss) + ".")
with st.expander("Data quality"):
    st.json(validation.check_stack(da, masks["Lower Shire"]))
provenance_panel(["CHIRPS v2.0 monthly", "geoBoundaries gbOpen MWI ADM2"])
