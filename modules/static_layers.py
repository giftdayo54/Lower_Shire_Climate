"""Static context layers on the CHIRPS grid, retrieved once through Earth Engine:
Copernicus GLO-30 elevation/slope, ESA WorldCover land-cover fractions, WorldPop population counts.

Fine data (10-100 m) are aggregated in two exact-multiple steps (-> 0.001 deg -> 0.05 deg) because a single step would exceed
Earth Engine's per-cell pixel limit. Population is SUMMED (counts are conserved and checked against an independent total);
elevation/slope/land-cover fractions are averaged; min/max elevation use min/max."""
from __future__ import annotations
import json
import numpy as np
import xarray as xr

import config


def _two_step(ee, img, reducer, ct, fine):
    return (img.reduceResolution(reducer, maxPixels=4096).reproject("EPSG:4326", fine)
            .reduceResolution(reducer, maxPixels=4096).reproject("EPSG:4326", ct))


def fetch_static(target: xr.DataArray, gdf=None) -> dict:
    """Retrieve and cache all static layers. Returns the metadata dict (sources, years, conservation checks)."""
    from modules.gee_connection import init_ee, sample_rectangle
    from modules.vegetation_analysis import _grid
    ok, msg = init_ee()
    if not ok:
        raise RuntimeError(msg)
    import ee
    tr, bounds, (h, w) = _grid(target)
    ct = [tr.a, 0, tr.c, 0, tr.e, tr.f]
    fine = [0.001, 0, tr.c, 0, -0.001, tr.f]
    mean, summ = ee.Reducer.mean(), ee.Reducer.sum()

    dc = ee.ImageCollection(config.DEM_COLLECTION).select("DEM")
    dem = dc.mosaic().setDefaultProjection(dc.first().projection())
    slope = ee.Terrain.slope(dem).rename("slope_mean")
    bands = [_two_step(ee, dem.rename("elev_mean"), mean, ct, fine),
             _two_step(ee, dem.rename("elev_min"), ee.Reducer.min(), ct, fine),
             _two_step(ee, dem.rename("elev_max"), ee.Reducer.max(), ct, fine),
             _two_step(ee, slope, mean, ct, fine)]

    lcc = ee.ImageCollection(config.LANDCOVER_COLLECTION)
    lc = lcc.mosaic().select("Map").setDefaultProjection(lcc.first().projection())
    codes = list(config.LC_CLASSES)
    lc_stack = ee.Image.cat([lc.eq(c).rename(f"lc{c}") for c in codes])
    bands.append(_two_step(ee, lc_stack, mean, ct, fine))

    pc = ee.ImageCollection(config.WORLDPOP_COLLECTION).filter(ee.Filter.eq("country", "MWI"))
    year = int(pc.aggregate_max("year").getInfo())
    pop = pc.filter(ee.Filter.eq("year", year)).select("population").mosaic().setDefaultProjection(pc.first().projection()).rename("pop")
    bands.append(_two_step(ee, pop, summ, ct, fine))

    props = sample_rectangle(ee.Image.cat(bands), bounds)
    out = {}
    for k in ["elev_mean", "elev_min", "elev_max", "slope_mean", "pop"] + [f"lc{c}" for c in codes]:
        a = np.array(props[k], dtype="float64")
        if a.shape != (h, w):
            raise RuntimeError(f"grid mismatch for {k}: {a.shape} vs {(h, w)}")
        a[a == -9999] = np.nan
        out[k] = a

    rect = ee.Geometry.Rectangle(list(bounds), "EPSG:4326", False)
    ee_total = pop.reduceRegion(summ, rect, scale=100, maxPixels=int(1e10)).get("pop").getInfo()
    meta = dict(dem=config.DEM_COLLECTION, landcover=config.LANDCOVER_COLLECTION, landcover_year=2021, worldpop=config.WORLDPOP_COLLECTION,
                pop_year=year, pop_total_ee=ee_total, pop_total_grid=float(np.nansum(out["pop"])), district_exact={})
    if gdf is not None:
        from shapely.geometry import mapping
        for _, r in gdf.iterrows():
            g = ee.Geometry(mapping(r.geometry))
            p = pop.reduceRegion(summ, g, scale=100, maxPixels=int(1e10)).get("pop").getInfo()
            crop = lc.eq(40).multiply(ee.Image.pixelArea()).reduceRegion(summ, g, scale=30, bestEffort=True, maxPixels=int(1e10)).get("Map").getInfo()
            meta["district_exact"][r["district"]] = dict(pop=p, cropland_km2=(crop or 0) / 1e6)
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(config.STATIC_CACHE, meta=json.dumps(meta), **out)
    return meta


def load_static(target: xr.DataArray) -> xr.Dataset:
    if not config.STATIC_CACHE.exists():
        raise FileNotFoundError("Static layers not retrieved yet.")
    d = np.load(config.STATIC_CACHE, allow_pickle=False)
    ny, nx = target.sizes["y"], target.sizes["x"]
    ds = xr.Dataset(coords=dict(y=target.y, x=target.x))
    for k in d.files:
        if k == "meta":
            continue
        if d[k].shape != (ny, nx):
            raise ValueError(f"Cached static layer {k} does not match the current grid; delete {config.STATIC_CACHE.name} and retrieve again.")
        ds[k] = (("y", "x"), d[k])
    ds.attrs["meta"] = json.loads(str(d["meta"]))
    return ds
