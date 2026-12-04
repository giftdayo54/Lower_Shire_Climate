"""Shared AOI chooser (districts or an uploaded polygon file) for field-scale pages."""
from __future__ import annotations
import os
import tempfile
import geopandas as gpd
import streamlit as st

import config


def utm_area_km2(g) -> float:
    return float(gpd.GeoSeries([g], crs="EPSG:4326").to_crs("EPSG:32736").area.iloc[0] / 1e6)


def choose_aois(districts: gpd.GeoDataFrame, key: str = "aoi"):
    """Returns a GeoDataFrame with columns aoi, geometry (EPSG:4326), or None if nothing is chosen yet."""
    src = st.radio("Areas of interest", ["Districts (Chikwawa, Nsanje)", "Upload polygons (GeoJSON, zipped shapefile, GeoPackage)"], horizontal=True, key=key + "_src")
    if src.startswith("Districts"):
        return districts[["district", "geometry"]].rename(columns={"district": "aoi"})
    up = st.file_uploader("Polygon file", type=["geojson", "json", "zip", "gpkg"], key=key + "_up")
    if up is None:
        st.info("Upload a polygon file to continue."); return None
    try:
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, up.name); open(path, "wb").write(up.getvalue())
            g = gpd.read_file(f"zip://{path}" if up.name.endswith(".zip") else path)
        if g.crs is None:
            st.warning("No CRS in the file; assuming EPSG:4326."); g = g.set_crs("EPSG:4326")
        g = g.to_crs("EPSG:4326"); g = g[g.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
        if g.empty:
            st.error("No polygon features found."); return None
        namecol = next((c for c in ("name", "Name", "NAME", "field", "id", "ID") if c in g.columns), None)
        g["aoi"] = g[namecol].astype(str) if namecol else [f"AOI {i + 1}" for i in range(len(g))]
        if g["aoi"].duplicated().any():
            g["aoi"] = g["aoi"] + "_" + g.groupby("aoi").cumcount().astype(str)
        if len(g) > config.S2_MAX_AOIS:
            st.warning(f"Using the first {config.S2_MAX_AOIS} of {len(g)} polygons (Earth Engine response limits)."); g = g.head(config.S2_MAX_AOIS)
        return g[["aoi", "geometry"]].reset_index(drop=True)
    except Exception as e:
        st.error(f"Could not read the file: {e}"); return None
