import streamlit as st
import pandas as pd
import config
from modules import system_check as sc

st.title("System Check")
st.caption("Run this first on a new installation. It tests that every data source is reachable and that the Earth Engine collections, bands and properties the app relies on exist, "
           "and tells you which setting in `config.py` to correct. Send the downloaded report when asking for help.")

c1, c2 = st.columns(2)
if c1.button("Run local and network checks", type="primary"):
    with st.spinner("Checking packages, folders, boundaries and network access…"):
        st.session_state["sys_checks_a"] = sc.run_checks(include_network=True, include_ee=False)
if c2.button("Run Earth Engine checks (about a minute)"):
    with st.spinner("Querying every configured Earth Engine asset…"):
        st.session_state["sys_checks_b"] = sc.check_earth_engine()

checks = st.session_state.get("sys_checks_a", []) + st.session_state.get("sys_checks_b", [])
if not checks:
    st.info("No checks run yet.")
else:
    s = sc.summary(checks)
    m = st.columns(4); m[0].metric("Passed", s[sc.PASS]); m[1].metric("Warnings", s[sc.WARN]); m[2].metric("Failed", s[sc.FAIL]); m[3].metric("Skipped", s[sc.SKIP])
    df = sc.to_frame(checks)
    color = {sc.PASS: "background-color:#d9f2d9", sc.FAIL: "background-color:#f8d0d0", sc.WARN: "background-color:#fff1c2", sc.SKIP: "background-color:#e6e6e6"}
    st.dataframe(df.style.map(lambda v: color.get(v, ""), subset=["status"]), width="stretch", hide_index=True)
    bad = [c for c in checks if c.status in (sc.FAIL, sc.WARN) and c.fix]
    if bad:
        st.subheader("What to fix")
        for c in bad:
            st.markdown(f"- **{c.name}** ({c.status}): {c.fix}")
    st.download_button("Download report (JSON)", sc.to_json(checks).encode(), "system_check_report.json", "application/json")
    st.caption(f"App version {config.VERSION}. A WARN means a non-essential source is unavailable (the related feature falls back or is disabled); FAIL means the feature that depends on it will not work until fixed.")
