"""Sentinel-2 L2A vegetation/moisture indices (NDVI, EVI, NDMI) with SCL cloud masking.

Two outputs: (1) per-acquisition statistics for user-defined polygons (AOIs) -> time series with cloud-contamination reporting and monthly anomalies;
(2) lazily evaluated 10 m map layers and single-month district statistics (100 m) for inspection. A full-district 10 m monthly grid is intentionally
not built (hours of Earth Engine compute); MODIS provides the district-scale record."""
from __future__ import annotations
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import config

INDICES = ["ndvi", "evi", "ndmi"]


@dataclass
class S2Params:
    start: str = config.S2_DEFAULT_START
    end: str = ""
    scale_m: int = 20
    max_scene_cloud_pct: int = 80          # metadata pre-filter (CLOUDY_PIXEL_PERCENTAGE); the SCL mask does the real work
    min_valid_frac: float = 0.5            # drop acquisitions with fewer valid (cloud-free) pixels inside the AOI
    min_coverage: float = 0.8              # drop acquisitions covering less of the AOI footprint

    def validate(self) -> list[str]:
        errs = []
        try:
            a, b = (datetime.strptime(x, "%Y-%m-%d") for x in (self.start, self.end))
        except ValueError:
            return ["Dates must be YYYY-MM-DD."]
        if a >= b:
            errs.append("Start must be before end.")
        if a < datetime(2017, 3, 28):
            errs.append("Sentinel-2 L2A in Earth Engine begins in 2017; use a later start.")
        if not 10 <= self.scale_m <= 100:
            errs.append("Scale must be 10-100 m.")
        if not 0 <= self.min_valid_frac <= 1 or not 0 <= self.min_coverage <= 1:
            errs.append("Valid-fraction and coverage thresholds must be between 0 and 1.")
        return errs


# ----------------------------------------------------------------- Earth Engine builders
def masked_indices(ee, img):
    """NDVI, EVI, NDMI masked by the Scene Classification Layer; adds an unmasked 'valid' band (1 = cloud-free land/water)."""
    scl = img.select("SCL")
    valid = ee.Image(0)
    for c in config.S2_KEEP_SCL:
        valid = valid.Or(scl.eq(c))
    sr = img.select(["B2", "B3", "B4", "B8", "B11"]).divide(10000)
    b2, b4, b8, b11 = (sr.select(n) for n in ("B2", "B4", "B8", "B11"))
    ndvi = b8.subtract(b4).divide(b8.add(b4)).rename("ndvi")
    evi = b8.subtract(b4).multiply(2.5).divide(b8.add(b4.multiply(6)).subtract(b2.multiply(7.5)).add(1)).rename("evi")
    evi = evi.updateMask(evi.gte(-1).And(evi.lte(1)))
    ndmi = b8.subtract(b11).divide(b8.add(b11)).rename("ndmi")
    out = ee.Image.cat([ndvi, evi, ndmi]).updateMask(valid)
    return out.addBands(valid.rename("valid")).copyProperties(img, ["system:time_start", "MGRS_TILE", "system:index"])


def collection(ee, region, start, end, max_cloud):
    end_excl = (datetime.strptime(end, "%Y-%m-%d") + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return (ee.ImageCollection(config.S2_COLLECTION).filterBounds(region).filterDate(start, end_excl)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud)))


def _fetch(obj, key=None):
    return obj.getInfo()


def aoi_timeseries(ee, aois: dict, p: S2Params, fetch=_fetch, progress=None) -> pd.DataFrame:
    """Per-acquisition mean NDVI/EVI/NDMI, valid fraction and footprint coverage for each AOI, fetched quarter by quarter."""
    feats = [ee.Feature(g, {"aoi": name}) for name, g in aois.items()]
    fc = ee.FeatureCollection(feats)
    region = fc.geometry()
    quarters = pd.period_range(p.start, p.end, freq="Q")
    rows = []
    for i, q in enumerate(quarters):
        a, b = max(q.start_time, pd.Timestamp(p.start)), min(q.end_time.normalize(), pd.Timestamp(p.end))
        col = collection(ee, region, a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d"), p.max_scene_cloud_pct)

        def per_image(img, fc=fc):
            m = masked_indices(ee, img)
            out = m.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=p.scale_m, tileScale=4)
            ts = img.get("system:time_start"); tile = img.get("MGRS_TILE"); foot = img.geometry()

            def tag(f):
                g = f.geometry()
                cov = g.intersection(foot, 1).area(1).divide(g.area(1))
                return f.set({"ts": ts, "tile": tile, "cov": cov})
            return out.map(tag)
        res = fetch(ee.FeatureCollection(col.map(per_image)).flatten().select(["aoi", "ndvi", "evi", "ndmi", "valid", "ts", "tile", "cov"], None, False), ("quarter", str(q)))
        for f in (res or {}).get("features", []):
            pr = f["properties"]
            rows.append(dict(aoi=pr.get("aoi"), date=pd.Timestamp(pr["ts"], unit="ms").normalize() if pr.get("ts") else pd.NaT, tile=pr.get("tile"),
                             ndvi=pr.get("ndvi"), evi=pr.get("evi"), ndmi=pr.get("ndmi"), valid_frac=pr.get("valid"), coverage=pr.get("cov")))
        if progress:
            progress((i + 1) / len(quarters), str(q))
    cols = ["aoi", "date", "tile", "ndvi", "evi", "ndmi", "valid_frac", "coverage"]
    return pd.DataFrame(rows, columns=cols).dropna(subset=["date"]).sort_values(["aoi", "date"]).reset_index(drop=True)


def month_composite(ee, region, year: int, month: int, max_cloud: int = 80):
    start = f"{year}-{month:02d}-01"
    end = (pd.Timestamp(start) + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d")
    return collection(ee, region, start, end, max_cloud).map(lambda im: masked_indices(ee, im).select(INDICES)).median()


def anomaly_image(ee, region, year: int, month: int, baseline_years: list[int], index: str, max_cloud: int = 80):
    """index composite of (year, month) minus the mean of the same month's composites in the baseline years."""
    cur = month_composite(ee, region, year, month, max_cloud).select(index)
    base = ee.ImageCollection([month_composite(ee, region, y, month, max_cloud).select(index) for y in baseline_years]).mean()
    return cur.subtract(base).rename(index + "_anomaly")


def true_color(ee, region, year: int, month: int, max_cloud: int = 80):
    start = f"{year}-{month:02d}-01"; end = (pd.Timestamp(start) + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d")
    def clean(im):
        scl = im.select("SCL"); v = ee.Image(0)
        for c in config.S2_KEEP_SCL:
            v = v.Or(scl.eq(c))
        return im.select(["B4", "B3", "B2"]).updateMask(v)
    return collection(ee, region, start, end, max_cloud).map(clean).median()


def district_month_stats(ee, geoms: dict, year: int, month: int, scale: int = 100, max_cloud: int = 80, fetch=_fetch) -> pd.DataFrame:
    rows = {}
    for name, g in geoms.items():
        img = month_composite(ee, g, year, month, max_cloud)
        r = fetch(img.reduceRegion(reducer=ee.Reducer.mean(), geometry=g, scale=scale, maxPixels=int(1e9), tileScale=4, bestEffort=True), ("district", name)) or {}
        rows[name] = {k: r.get(k) for k in INDICES}
    return pd.DataFrame(rows).T.astype(float)


# ----------------------------------------------------------------- Python-side processing (fully testable)
def clean(df: pd.DataFrame, p: S2Params) -> pd.DataFrame:
    """Keep acquisitions that cover the AOI and have enough cloud-free pixels; the rest are reported, never filled."""
    d = df.copy()
    ok = (d["valid_frac"] >= p.min_valid_frac) & (d["coverage"] >= p.min_coverage) & d[INDICES].notna().all(axis=1)
    d["accepted"] = ok
    return d


def cloud_report(d: pd.DataFrame) -> pd.DataFrame:
    """Per calendar month: acquisitions found, share accepted, mean cloud-free fraction (cloud contamination check)."""
    g = d.groupby(d["date"].dt.month)
    out = pd.DataFrame({"acquisitions": g.size(), "accepted_pct": g["accepted"].mean() * 100, "mean_valid_frac": g["valid_frac"].mean()})
    out.index.name = "month"
    return out


def monthly(d: pd.DataFrame) -> pd.DataFrame:
    """Monthly median of accepted acquisitions per AOI (median resists residual cloud/haze), with the number of acquisitions used."""
    a = d[d["accepted"]].copy()
    a["month"] = a["date"].dt.to_period("M").dt.to_timestamp()
    g = a.groupby(["aoi", "month"])
    out = g[INDICES].median()
    out["n_acq"] = g.size()
    return out.reset_index()


def anomalies(m: pd.DataFrame, baseline_years: tuple[int, int], min_years: int = 3) -> pd.DataFrame:
    """Standardised anomaly per AOI and calendar month against the baseline years; NaN where fewer than min_years baseline months exist."""
    out = m.copy()
    for ix in INDICES:
        out[ix + "_z"] = np.nan
    for (aoi, mon), grp in out.groupby(["aoi", out["month"].dt.month]):
        base = grp[(grp["month"].dt.year >= baseline_years[0]) & (grp["month"].dt.year <= baseline_years[1])]
        for ix in INDICES:
            v = base[ix].dropna()
            if len(v) >= min_years and v.std(ddof=1) > 0:
                out.loc[grp.index, ix + "_z"] = (grp[ix] - v.mean()) / v.std(ddof=1)
    return out


def compare_with_modis(s2_monthly: pd.DataFrame, modis_series: pd.Series, aoi: str, index: str = "ndvi", min_months: int = 12) -> dict:
    """Cross-sensor consistency for one AOI: correlation, bias and slope of monthly Sentinel-2 vs MODIS values on common months."""
    s = s2_monthly[s2_monthly["aoi"] == aoi].set_index("month")[index]
    j = pd.concat([s.rename("s2"), modis_series.rename("modis")], axis=1, sort=True).dropna()
    if len(j) < min_months:
        return dict(n=len(j))
    sl = np.polyfit(j["modis"], j["s2"], 1)[0]
    anom = lambda x: x - x.groupby(x.index.month).transform("mean")
    return dict(n=len(j), r=float(j.corr().iloc[0, 1]), r_anomaly=float(pd.concat([anom(j["s2"]), anom(j["modis"])], axis=1, sort=True).corr().iloc[0, 1]),
                bias=float((j["s2"] - j["modis"]).mean()), slope=float(sl))


def run_record(p: S2Params, aoi_names: list[str], extra: dict | None = None) -> str:
    rec = dict(product="Sentinel-2 L2A NDVI/EVI/NDMI per-AOI time series", app_version=config.VERSION, generated=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               parameters=asdict(p), keep_scl_classes=config.S2_KEEP_SCL, collection=config.S2_COLLECTION, aois=aoi_names)
    if extra:
        rec.update(extra)
    return json.dumps(rec, indent=2, default=str)
