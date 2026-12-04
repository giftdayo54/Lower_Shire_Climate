import streamlit as st
from utils.docs_text import METHODOLOGY_MD
from utils.helpers import PROVENANCE

st.title("Methodology and Data Sources")
st.markdown(METHODOLOGY_MD)
st.header("Dataset documentation")
for k, p in PROVENANCE.items():
    st.markdown(f"**{k}**  \nSource: {p['source']}  \nResolution: {p['resolution']}  \nUnits: {p['units']}  \nCoverage: {p['coverage']}  \nLimitations: {p['limitations']}")
