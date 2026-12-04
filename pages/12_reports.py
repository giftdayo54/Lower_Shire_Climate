import io, zipfile
import pandas as pd, streamlit as st
from pages._common import require_data
from modules import report_generation as rg
from utils import layers as L, report_builder as rb
from utils.helpers import get_districts, layer_ctx, counts, get_layer

st.title("Reports and Downloads")
da0, masks = require_data()
gdf = get_districts(); C = counts(); ctx = dict(layer_ctx(*C))
from utils.helpers import static_available, get_static, static_stamp
if static_available():
    ctx["static"] = get_static(static_stamp())

area = st.selectbox("Area", ["Lower Shire", "Chikwawa", "Nsanje"])
avail = L.available(ctx)
maps = st.multiselect("Maps to include (latest valid month)", avail, default=[n for n in ("Rainfall anomaly (mm)", "SPI-3", "SPEI-3", "VHI") if n in avail])
from modules.summaries import load_summaries
_avail = load_summaries()
chosen = None
if _avail:
    st.write("Saved analyses from other pages (included only if you tick them; each shows when it was computed):")
    chosen = [sm["name"] for sm in _avail if st.checkbox(f"{sm['title']} — computed {sm.get('generated', '?')[:16].replace('T', ' ')} UTC" + (f" ({sm['area']})" if sm.get("area") else ""), True, key="sum_" + sm["name"])]
else:
    st.caption("No saved analyses yet: open the cross-check, forecast, flood or Sentinel-2 pages and run them to make them available here.")
st.caption("The report contains only results computed from the retrieved data. Sections without data say so; machine-learning results appear only if a validation was run for this area (Rainfall Forecasting / Drought Prediction pages).")

if st.button("Generate analytical report", type="primary"):
    with st.spinner("Computing statistics, drawing maps and building the PDF…"):
        sections, facts, tabs, df = rb.assemble(area, ctx, masks, gdf, maps, summaries=chosen if chosen is not None else [])
        pdf = rg.build_pdf(f"Lower Shire Climate Intelligence: {area}", f"Rainfall, drought and climate analysis through {df.index.max():%B %Y}", sections)
    st.session_state["report"] = dict(pdf=pdf, sections=sections, facts=facts, tabs=tabs, area=area)

r = st.session_state.get("report")
if r:
    st.subheader("Key findings (auto-generated from computed values)")
    for b in r["sections"][0]["bullets"]: st.markdown(f"- {b}")
    st.download_button("Download PDF report", r["pdf"], f"lower_shire_report_{r['area'].replace(' ', '_')}.pdf", "application/pdf")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for k, t in r["tabs"].items():
            if isinstance(t, pd.DataFrame) and len(t): z.writestr(f"{k}.csv", t.to_csv())
    st.download_button("Download all report tables (ZIP of CSV)", buf.getvalue(), f"report_tables_{r['area'].replace(' ', '_')}.zip", "application/zip")
    with st.expander("Report contents"):
        for s in r["sections"]: st.write(s["heading"])
