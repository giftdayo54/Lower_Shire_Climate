"""SMAP Level-4 soil moisture: monthly means on the CHIRPS grid (cached), plus a lightweight recent-daily view for district monitoring.

SPL4SMGP is gap-free model output that assimilates SMAP radiometer data, so it is reported as 'SMAP L4 (model)', not as a pure observation.
A month is kept only if at least 90% of its 3-hourly steps exist."""
from __future__ import annotations
import numpy as np
import pandas as pd
import xarray as xr

import config


def _file(y):
    config.SMAP_CACHE.mkdir(parents=True, exist_ok=True)
    return config.SMAP_CACHE / f"{y}.npz"


def _month_image(ee, y, m, tr):
    start = ee.Date.fromYMD(y, m, 1); end = start.advance(1, "month"); ndays = end.difference(start, "day")
    c = ee.ImageCollection(config.SMAP_L4).filterDate(start, end).select(["sm_surface", "sm_rootzone"])
    ok = c.select("sm_rootzone").count().gte(ndays.multiply(8).multiply(config.SMAP_MIN_COVERAGE))
    tag = f"m{m:02d}"
    img = c.mean().updateMask(ok).rename([f"{tag}_surf", f"{tag}_root"]).addBands(ok.rename(f"{tag}_ok"))
    return img.reproject("EPSG:4326", [tr.a, 0, tr.c, 0, tr.e, tr.f])


def fetch_smap(target: xr.DataArray, start_year=config.SMAP_START_YEAR, progress=None) -> dict:
    from modules.gee_connection import init_ee, sample_rectangle
    from modules.vegetation_analysis import _grid
    ok, msg = init_ee()
    if not ok:
        raise RuntimeError(msg)
    import ee
    tr, bounds, (h, w) = _grid(target)
    last = pd.Timestamp(int(ee.ImageCollection(config.SMAP_L4).aggregate_max("system:time_start").getInfo()), unit="ms")
    ok_y, failed = [], []
    years = list(range(start_year, last.year + 1))
    for i, y in enumerate(years):
        try:
            f = _file(y)
            months = [m for m in range(1, 13) if (y, m) >= (2015, 4) and (pd.Timestamp(y, m, 1) + pd.offsets.MonthBegin(1)) <= last + pd.Timedelta(hours=3)]
            have = len(np.load(f)["months"]) if f.exists() else 0
            if months and have < len(months):
                props = sample_rectangle(ee.Image.cat([_month_image(ee, y, m, tr) for m in months]), bounds)
                out = {k: [] for k in ("surf", "root")}
                for m in months:
                    for k in out:
                        a = np.array(props[f"m{m:02d}_{k}"], dtype="float64")
                        if a.shape != (h, w):
                            raise RuntimeError(f"grid mismatch {a.shape} vs {(h, w)}; clear smap_monthly and retry")
                        a[a == -9999] = np.nan
                        out[k].append(a)
                np.savez_compressed(f, months=np.array([f"{y}-{m:02d}" for m in months]), **{k: np.stack(v) for k, v in out.items()})
            if f.exists():
                ok_y.append(y)
        except Exception as e:
            failed.append((y, f"{type(e).__name__}: {e}"))
        if progress:
            progress((i + 1) / len(years), str(y))
    return dict(ok=ok_y, failed=failed)


def load_smap(var: str, target: xr.DataArray) -> xr.DataArray:
    """var in {'surf', 'root'}: (time, y, x) volumetric soil moisture m3/m3."""
    files = sorted(config.SMAP_CACHE.glob("*.npz"))
    if not files:
        raise FileNotFoundError("No cached SMAP data.")
    arrs, times = [], []
    for f in files:
        d = np.load(f); arrs.append(d[var]); times += [pd.Timestamp(m + "-01") for m in d["months"]]
    return xr.DataArray(np.concatenate(arrs), dims=("time", "y", "x"), coords=dict(time=times, y=target.y, x=target.x), name=f"smap_{var}",
                        attrs=dict(units="m3/m3", source="NASA SMAP L4 (SPL4SMGP, model assimilating SMAP) via Earth Engine", resolution="9 km -> 0.05 deg (nearest)"))


def recent_daily(ee, geoms: dict, end: pd.Timestamp, days: int = 90, fetch=lambda o, k=None: o.getInfo()) -> pd.DataFrame:
    """Daily mean surface and root-zone soil moisture (m3/m3) for each area over the last `days` days, computed server-side in a single request."""
    col = ee.ImageCollection(config.SMAP_L4).select(["sm_surface", "sm_rootzone"])
    fc = ee.FeatureCollection([ee.Feature(g, {"area": n}) for n, g in geoms.items()])
    start = ee.Date((end - pd.Timedelta(days=days - 1)).strftime("%Y-%m-%d"))

    def one_day(n):
        a = start.advance(ee.Number(n), "day")
        res = col.filterDate(a, a.advance(1, "day")).mean().reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=9000, tileScale=2)
        return res.map(lambda f: f.set("date", a.format("YYYY-MM-dd")))
    out = ee.FeatureCollection(ee.List.sequence(0, days - 1).map(one_day)).flatten().select(["area", "date", "sm_surface", "sm_rootzone"], None, False)
    rows = [dict(date=pd.Timestamp(f["properties"]["date"]), area=f["properties"]["area"], surface=f["properties"].get("sm_surface"), rootzone=f["properties"].get("sm_rootzone"))
            for f in (fetch(out, ("recent", days)) or {}).get("features", [])]
    return pd.DataFrame(rows, columns=["date", "area", "surface", "rootzone"]).sort_values(["area", "date"]).reset_index(drop=True)
