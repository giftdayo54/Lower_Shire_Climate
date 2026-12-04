"""Boundary loading (geoBoundaries) and raster/vector helpers. Never fabricates geometry."""
from __future__ import annotations
import json
import geopandas as gpd
import numpy as np
import requests
from rasterio import features
from affine import Affine

import config

_UA = {"User-Agent": "lower-shire-climate/0.1 (research)"}


def _download_boundaries() -> gpd.GeoDataFrame:
    iso, lvl = config.STUDY_ISO3, config.BOUNDARY_LEVEL
    urls = []
    try:
        meta = requests.get(config.BOUNDARY_API.format(iso=iso, lvl=lvl), headers=_UA, timeout=30).json()
        meta = meta[0] if isinstance(meta, list) else meta
        urls.append(meta["gjDownloadURL"])
    except Exception:
        pass
    urls.append(config.BOUNDARY_FALLBACK.format(iso=iso, lvl=lvl))
    last = None
    for u in urls:
        try:
            r = requests.get(u, headers=_UA, timeout=120)
            r.raise_for_status()
            return gpd.GeoDataFrame.from_features(json.loads(r.text)["features"], crs="EPSG:4326")
        except Exception as e:  # try next source
            last = e
    raise RuntimeError(f"Could not download geoBoundaries {iso} {lvl}: {last}")


def load_districts(force: bool = False) -> gpd.GeoDataFrame:
    """Return Chikwawa and Nsanje polygons (EPSG:4326) from geoBoundaries, cached on disk."""
    path = config.BOUNDARY_DIR / f"geoBoundaries_{config.STUDY_ISO3}_{config.BOUNDARY_LEVEL}.geojson"
    if force or not path.exists():
        _download_boundaries().to_file(path, driver="GeoJSON")
    gdf = gpd.read_file(path)
    sel = gdf[gdf["shapeName"].str.strip().str.lower().isin([d.lower() for d in config.DISTRICTS])].copy()
    found = sorted(sel["shapeName"])
    if len(sel) != len(config.DISTRICTS):
        raise ValueError(f"Expected {config.DISTRICTS}, found {found}. "
                         f"Available names: {sorted(gdf['shapeName'])}")
    sel = sel.rename(columns={"shapeName": "district"})[["district", "geometry"]].reset_index(drop=True)
    sel["area_km2"] = sel.to_crs("EPSG:32736").area / 1e6  # UTM 36S, Lower Shire
    return sel


def region_bounds(gdf: gpd.GeoDataFrame, pad: float = config.BBOX_PAD_DEG):
    minx, miny, maxx, maxy = gdf.total_bounds
    return minx - pad, miny - pad, maxx + pad, maxy + pad


def district_masks(gdf: gpd.GeoDataFrame, transform: Affine, shape: tuple[int, int]) -> dict[str, np.ndarray]:
    """Boolean pixel masks per district (pixel centre inside polygon).

    If a district contains no pixel centres (very coarse grids), falls back to all_touched=True
    and records that in the returned dict key '__fallback__'.
    """
    masks, fallback = {}, []
    for _, row in gdf.iterrows():
        m = features.geometry_mask([row.geometry], out_shape=shape, transform=transform, invert=True)
        if not m.any():
            m = features.geometry_mask([row.geometry], out_shape=shape, transform=transform,
                                       invert=True, all_touched=True)
            fallback.append(row["district"])
        masks[row["district"]] = m
    masks["Lower Shire"] = np.any([m for k, m in masks.items()], axis=0)
    masks["__fallback__"] = fallback
    return masks
