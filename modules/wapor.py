"""FAO WaPOR Level 1 (v3 and v2) dekadal ET / reference ET / NPP: monthly totals on the CHIRPS grid (cached per version) and field-AOI dekadal series.

Dekad values are MEAN DAILY rates; a month's total is the sum over its three dekads of rate x days in the dekad (dekads start on days 1, 11 and 21;
the last is 8-11 days long). A month is kept only if all three dekads exist. v2 and v3 are never mixed."""
from __future__ import annotations
import calendar
import numpy as np
import pandas as pd
import xarray as xr

import config


# ----------------------------------------------------------------- dekad arithmetic (mirrors the Earth Engine expressions)
def dekad_length(d) -> int:
    d = pd.Timestamp(d)
    if d.day not in (1, 11, 21):
        raise ValueError(f"{d.date()} is not a dekad start (1, 11 or 21)")
    return 10 if d.day in (1, 11) else calendar.monthrange(d.year, d.month)[1] - 20


def monthly_from_dekads(df: pd.DataFrame, col: str, date_col: str = "date", by=None) -> pd.DataFrame:
    """Monthly totals from dekadal mean-daily rates; months without all three dekads are dropped, never completed."""
    d = df.copy()
    d["_len"] = [dekad_length(x) for x in d[date_col]]
    d["_tot"] = d[col] * d["_len"]
    d["month"] = pd.to_datetime(d[date_col]).dt.to_period("M").dt.to_timestamp()
    keys = ([by] if by else []) + ["month"]
    g = d.dropna(subset=[col]).groupby(keys)
    out = g.agg(total=("_tot", "sum"), n_dekads=("_tot", "size")).reset_index()
    out = out[out["n_dekads"] == 3].drop(columns="n_dekads").rename(columns={"total": col})
    return out


def carbon_water_productivity(npp_g_m2: float | np.ndarray, et_mm: float | np.ndarray):
    """NPP (g C/m2) per unit ET (mm) = kg C per m3 of evapotranspired water (1 mm over 1 m2 = 1 L). NaN where ET is too small to be meaningful."""
    et = np.asarray(et_mm, dtype=float)
    with np.errstate(all="ignore"):
        return np.where(et > 20.0, np.asarray(npp_g_m2, dtype=float) / et, np.nan)


# ----------------------------------------------------------------- retrieval
def _file(ver, y):
    config.WAPOR_CACHE[ver].mkdir(parents=True, exist_ok=True)
    return config.WAPOR_CACHE[ver] / f"{y}.npz"


def check_dekad_starts(ee, coll_id: str, fetch=lambda o: o.getInfo()) -> None:
    times = fetch(ee.ImageCollection(coll_id).limit(9, "system:time_start").aggregate_array("system:time_start"))
    bad = [pd.Timestamp(t, unit="ms") for t in times if pd.Timestamp(t, unit="ms").day not in (1, 11, 21)]
    if bad:
        raise RuntimeError(f"Unexpected dekad start dates in {coll_id} (e.g. {bad[0].date()}); month totals would be mis-weighted, so retrieval stops.")


def _month_image(ee, ver, y, m, tr):
    c = config.WAPOR[ver]
    start = ee.Date.fromYMD(y, m, 1); end = start.advance(1, "month"); ndays = end.difference(start, "day")
    bands = []
    for key, tag in (("aeti", "et"), ("ret", "ret"), ("npp", "npp")):
        cid = c[key]
        if not cid:
            continue
        col = ee.ImageCollection(cid).filterDate(start, end)

        def scaled(img, band=c[key + "_band"], sc=c[key + "_scale"]):
            d = ee.Date(img.get("system:time_start")).get("day")
            length = ee.Number(ee.Algorithms.If(ee.Number(d).lt(21), 10, ndays.subtract(20)))
            return img.select(band).multiply(sc).multiply(length).rename(tag)
        tot, cnt = col.map(scaled).sum(), col.select(c[key + "_band"]).count()
        bands.append(tot.updateMask(cnt.eq(3)).rename(f"m{m:02d}_{tag}"))
    proj = ee.ImageCollection(c["aeti"]).first().projection()
    img = ee.Image.cat(bands).setDefaultProjection(proj)
    return img.reduceResolution(ee.Reducer.mean(), maxPixels=1024).reproject("EPSG:4326", [tr.a, 0, tr.c, 0, tr.e, tr.f])


def fetch_wapor(target: xr.DataArray, ver: str, progress=None) -> dict:
    from modules.gee_connection import init_ee, sample_rectangle
    from modules.vegetation_analysis import _grid
    ok, msg = init_ee()
    if not ok:
        raise RuntimeError(msg)
    import ee
    c = config.WAPOR[ver]
    check_dekad_starts(ee, c["aeti"])
    tr, bounds, (h, w) = _grid(target)
    last = pd.Timestamp(int(ee.ImageCollection(c["aeti"]).aggregate_max("system:time_start").getInfo()), unit="ms")
    ok_y, failed = [], []
    years = list(range(config.WAPOR_START_YEAR[ver], last.year + 1))
    tags = [t for t, k in (("et", "aeti"), ("ret", "ret"), ("npp", "npp")) if c[k]]
    for i, y in enumerate(years):
        try:
            f = _file(ver, y)
            months = [m for m in range(1, 13) if (pd.Timestamp(y, m, 1) + pd.Timedelta(days=20)) <= last]       # month complete when its third dekad has started
            have = len(np.load(f)["months"]) if f.exists() else 0
            if months and have < len(months):
                props = sample_rectangle(ee.Image.cat([_month_image(ee, ver, y, m, tr) for m in months]), bounds)
                out = {t: [] for t in tags}
                for m in months:
                    for t in tags:
                        a = np.array(props[f"m{m:02d}_{t}"], dtype="float64")
                        if a.shape != (h, w):
                            raise RuntimeError(f"grid mismatch {a.shape} vs {(h, w)}; clear {config.WAPOR_CACHE[ver].name} and retry")
                        a[a == -9999] = np.nan
                        out[t].append(a)
                np.savez_compressed(f, months=np.array([f"{y}-{m:02d}" for m in months]), **{t: np.stack(v) for t, v in out.items()})
            if f.exists():
                ok_y.append(y)
        except Exception as e:
            failed.append((y, f"{type(e).__name__}: {e}"))
        if progress:
            progress((i + 1) / len(years), str(y))
    return dict(ok=ok_y, failed=failed)


def load_wapor(var: str, ver: str, target: xr.DataArray) -> xr.DataArray | None:
    """var in {'et','ret','npp'}: (time, y, x) monthly totals (mm or g/m2 per month); None if that variable is not available for the version."""
    files = sorted(config.WAPOR_CACHE[ver].glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No cached WaPOR {ver} data.")
    arrs, times = [], []
    for f in files:
        d = np.load(f)
        if var not in d.files:
            return None
        arrs.append(d[var]); times += [pd.Timestamp(m + "-01") for m in d["months"]]
    units = "g/m2/month" if var == "npp" else "mm/month"
    return xr.DataArray(np.concatenate(arrs), dims=("time", "y", "x"), coords=dict(time=times, y=target.y, x=target.x), name=f"wapor_{var}",
                        attrs=dict(units=units, version=ver, source=f"FAO WaPOR {ver} Level 1 via Earth Engine", resolution="250 m -> 0.05 deg"))


# ----------------------------------------------------------------- field AOIs (dekadal)
def aoi_dekads(ee, aois: dict, ver: str, start: str, end: str, scale: int = 250, fetch=lambda o, k=None: o.getInfo(), progress=None) -> pd.DataFrame:
    """Per-dekad mean daily ET / reference ET / NPP for each polygon (columns in native units: mm/day, mm/day, g/m2/day), one request per variable and year."""
    c = config.WAPOR[ver]
    fc = ee.FeatureCollection([ee.Feature(g, {"aoi": n}) for n, g in aois.items()])
    tags = [(t, k) for t, k in (("et", "aeti"), ("ret", "ret"), ("npp", "npp")) if c[k]]
    years = list(range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1))
    frames, total, done = [], len(years) * len(tags), 0
    for y in years:
        a, b = max(pd.Timestamp(start), pd.Timestamp(y, 1, 1)), min(pd.Timestamp(end), pd.Timestamp(y, 12, 31))
        for tag, key in tags:
            col = ee.ImageCollection(c[key]).filterDate(a.strftime("%Y-%m-%d"), (b + pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
            sc, band = c[key + "_scale"], c[key + "_band"]

            def per_image(img, band=band, sc=sc, tag=tag):
                v = img.select(band).multiply(sc).rename(tag)
                ts = img.get("system:time_start")
                return v.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=scale, tileScale=2).map(lambda f: f.set("ts", ts))
            res = fetch(ee.FeatureCollection(col.map(per_image)).flatten().select(["aoi", "ts", tag], None, False), (tag, y))
            rows = [dict(aoi=f["properties"].get("aoi"), date=pd.Timestamp(f["properties"]["ts"], unit="ms").normalize(), **{tag: f["properties"].get(tag)}) for f in (res or {}).get("features", [])]
            frames.append(pd.DataFrame(rows, columns=["aoi", "date", tag]))
            done += 1
            if progress:
                progress(done / total, f"{tag} {y}")
    out = None
    for tag, _ in tags:
        parts = [f for f in frames if tag in f.columns]
        t = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["aoi", "date", tag])
        out = t if out is None else out.merge(t, on=["aoi", "date"], how="outer")
    return out.sort_values(["aoi", "date"]).reset_index(drop=True) if out is not None else pd.DataFrame(columns=["aoi", "date"])
