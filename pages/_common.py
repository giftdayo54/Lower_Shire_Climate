import streamlit as st
from utils.helpers import get_chirps, cache_count


def require_data():
    if cache_count() == 0:
        st.warning("No CHIRPS data cached yet. Open the main page and run 'Retrieve / update CHIRPS monthly'.")
        st.stop()
    return get_chirps(cache_count())


def pending(title: str, stage: str, needs: str):
    st.title(title)
    st.info(f"Not implemented yet — scheduled for **{stage}**. Requires: {needs}. "
            "This page deliberately shows no placeholder data.")
