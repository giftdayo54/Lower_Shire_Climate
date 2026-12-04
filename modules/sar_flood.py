"""Sentinel-1 flood extent by change detection (Earth Engine).

Output is REMOTELY SENSED, threshold-derived open-water flood extent. It is not a modelled (e.g. hydraulic) or forecast flood map and
is never mixed with them. Every run records its parameters and the exact images used (provenance).

Method (per pixel): speckle-filtered VV (or VH) backscatter in dB; flood = after < water_db AND (after - before) < diff_db AND NOT water_before
AND NOT permanent water (JRC occurrence >= threshold) AND NOT steep (slope > max) AND connected component >= min_pixels.
before = median of the reference window (a dry, non-flooded period), after = median of the event window, both from ONE orbit pass direction."""
from __future__ import annotations
import itertools
import json
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

import config


@dataclass
class FloodParams:
    event_start: str
    event_end: str
    ref_start: str
    ref_end: str
    orbit_pass: str = "DESCENDING"
    polarization: str = "VV"
    diff_db: float = -3.0
    water_db: float = -15.0
    speckle_m: int = 50
    max_slope_deg: float = 5.0
    gsw_occurrence: int = 90
    min_pixels: int = 8
    scale_m: int = 30

    def validate(self) -> list[str]:
        errs = []
        try:
            es, ee_, rs, re_ = (datetime.strptime(x, "%Y-%m-%d").date() for x in (self.event_start, self.event_end, self.ref_start, self.ref_end))
        except ValueError:
            return ["Dates must be YYYY-MM-DD."]
        if es > ee_ or rs > re_:
            errs.append("A window start is after its end.")
        if re_ >= es:
            errs.append("The reference window must end before the event window starts.")
        if (ee_ - es).days > 31:
            errs.append("The event window is longer than 31 days; use a shorter window so it represents one situation.")
        if (re_ - rs).days < 20:
            errs.append("Use a reference window of at least ~3 weeks so the median is stable.")
        if self.orbit_pass not in ("ASCENDING", "DESCENDING"):
            errs.append("Orbit pass must be ASCENDING or DESCENDING.")
        if self.polarization not in ("VV", "VH"):
            errs.append("Polarization must be VV or VH.")
        if not -10 <= self.diff_db <= -0.5:
            errs.append("Change threshold must be between -10 and -0.5 dB.")
        if not -30 <= self.water_db <= -8:
            errs.append("Water threshold must be between -30 and -8 dB.")
        if not 0 <= self.speckle_m <= 200:
            errs.append("Speckle radius must be 0–200 m.")
        if not 10 <= self.scale_m <= 100:
            errs.append("Analysis scale must be 10–100 m.")
        return errs


def default_reference_window(event_end: date) -> tuple[str, str]:
    """A dry-season window (Jun 1 - Sep 30) preceding the event; the user should confirm it was not flooded."""
    y = event_end.year if event_end.month >= 10 else event_end.year - 1
    return f"{y}-06-01", f"{y}-09-30"


def make_windows(start: date, end: date, step_days: int = 12, width_days: int = 12, max_windows: int = 25) -> list[tuple[str, str]]:
    out, t = [], start
    while t <= end and len(out) < max_windows:
        out.append((t.isoformat(), min(t + timedelta(days=width_days - 1), end).isoformat()))
        t += timedelta(days=step_days)
    return out


def sensitivity_grid(p: FloodParams, diffs=(-2.5, -3.0, -4.0), waters=(-14.0, -15.0, -17.0)) -> list[FloodParams]:
    return [FloodParams(**{**asdict(p), "diff_db": d, "water_db": w}) for d, w in itertools.product(diffs, waters)]


def _fetch(obj, key=None):
    return obj.getInfo()


# ----------------------------------------------------------------- Earth Engine builders
def s1_collection(ee, region, start, end, orbit_pass, pol):
    end_excl = (datetime.strptime(end, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
    return (ee.ImageCollection(config.S1_COLLECTION).filterBounds(region).filterDate(start, end_excl)
            .filter(ee.Filter.eq("instrumentMode", "IW")).filter(ee.Filter.listContains("transmitterReceiverPolarisation", pol))
            .filter(ee.Filter.eq("orbitProperties_pass", orbit_pass)))


def acquisitions(ee, region, start, end, pol="VV", fetch=_fetch) -> pd.DataFrame:
    """Every Sentinel-1 IW acquisition over the region in the window, per pass direction (what exists, before any choice)."""
    rows = []
    for pas in ("ASCENDING", "DESCENDING"):
        c = s1_collection(ee, region, start, end, pas, pol)
        times = fetch(c.aggregate_array("system:time_start"), ("times", pas)) or []
        orbs = fetch(c.aggregate_array("relativeOrbitNumber_start"), ("orbits", pas)) or []
        ids = fetch(c.aggregate_array("system:index"), ("ids", pas)) or []
        for t, o, i in zip(times, orbs, ids):
            rows.append(dict(date=pd.Timestamp(t, unit="ms"), pass_=pas, relative_orbit=o, image=i))
    return pd.DataFrame(rows, columns=["date", "pass_", "relative_orbit", "image"]).sort_values("date").reset_index(drop=True) if rows else \
        pd.DataFrame(columns=["date", "pass_", "relative_orbit", "image"])


def choose_pass(ref: pd.DataFrame, evt: pd.DataFrame) -> str | None:
    """The pass direction with images in BOTH windows (most images in the thinner window); None if neither qualifies."""
    best, score = None, 0
    for pas in ("ASCENDING", "DESCENDING"):
        n = min((ref["pass_"] == pas).sum(), (evt["pass_"] == pas).sum())
        if n > score:
            best, score = pas, n
    return best


def build_flood(ee, region, p: FloodParams) -> dict:
    """Returns the Earth Engine images for the flood analysis (nothing is computed until requested)."""
    cb = s1_collection(ee, region, p.ref_start, p.ref_end, p.orbit_pass, p.polarization).select(p.polarization)
    ca = s1_collection(ee, region, p.event_start, p.event_end, p.orbit_pass, p.polarization).select(p.polarization)
    proj = cb.first().projection()
    before, after = cb.median().setDefaultProjection(proj), ca.median().setDefaultProjection(proj)
    if p.speckle_m > 0:
        before, after = (x.focal_median(p.speckle_m, "circle", "meters") for x in (before, after))
    diff = after.subtract(before).rename("diff_db")
    valid = after.mask().And(before.mask()).rename("valid")
    water_after, water_before = after.lt(p.water_db), before.lt(p.water_db)
    occ = ee.Image(config.GSW_IMAGE).select("occurrence").unmask(0)
    permanent = occ.gte(p.gsw_occurrence)
    dc = ee.ImageCollection(config.DEM_COLLECTION).select("DEM")
    dem = dc.mosaic().setDefaultProjection(dc.first().projection())
    steep = ee.Terrain.slope(dem).gt(p.max_slope_deg)
    raw = water_after.And(diff.lt(p.diff_db)).And(water_before.Not()).And(permanent.Not()).And(steep.Not()).And(valid)
    conn = raw.selfMask().connectedPixelCount(p.min_pixels + 1, True)
    flood = raw.And(conn.gte(p.min_pixels)).rename("flood")
    return dict(before=before, after=after, diff=diff, valid=valid, flood=flood, preexisting=water_before.And(valid).rename("water_before"),
                permanent=permanent.rename("permanent"), proj=proj, n_before=cb.size(), n_after=ca.size())


def _sum_km2(ee, img, geom, scale, fetch, key):
    r = img.multiply(ee.Image.pixelArea()).reduceRegion(reducer=ee.Reducer.sum(), geometry=geom, scale=scale, maxPixels=int(1e10), tileScale=4)
    v = fetch(r, key)
    return float(next(iter(v.values())) or 0) / 1e6 if v else 0.0


def compute_stats(ee, imgs: dict, geoms: dict, p: FloodParams, fetch=_fetch) -> pd.DataFrame:
    """Per-area flooded area, observation coverage, flooded cropland/built-up (ESA WorldCover) and flooded population (WorldPop)."""
    lcc = ee.ImageCollection(config.LANDCOVER_COLLECTION)
    lc = lcc.mosaic().select("Map")
    pc = ee.ImageCollection(config.WORLDPOP_COLLECTION).filter(ee.Filter.eq("country", "MWI"))
    year = int(fetch(pc.aggregate_max("year"), ("pop_year",)))
    pop_img = pc.filter(ee.Filter.eq("year", year)).select("population").mosaic().setDefaultProjection(pc.first().projection())
    flood = imgs["flood"].unmask(0).setDefaultProjection(imgs["proj"])
    flood100 = flood.reduceResolution(ee.Reducer.mean(), maxPixels=1024).reproject(pop_img.projection())
    rows = {}
    for name, g in geoms.items():
        area = _sum_km2(ee, ee.Image.constant(1), g, p.scale_m, fetch, ("area", name))
        fl = _sum_km2(ee, flood, g, p.scale_m, fetch, ("flood", name))
        cov = _sum_km2(ee, imgs["valid"].unmask(0), g, p.scale_m, fetch, ("cov", name))
        crop = _sum_km2(ee, flood.And(lc.eq(40)), g, p.scale_m, fetch, ("crop", name))
        built = _sum_km2(ee, flood.And(lc.eq(50)), g, p.scale_m, fetch, ("built", name))
        popf = fetch(pop_img.multiply(flood100).reduceRegion(reducer=ee.Reducer.sum(), geometry=g, scale=100, maxPixels=int(1e10), tileScale=4), ("pop", name))
        popf = float(next(iter(popf.values())) or 0) if popf else 0.0
        rows[name] = {"Area (km²)": area, "Observed by S1 (% of area)": cov / area * 100 if area else float("nan"), "Flooded area (km²)": fl,
                      "Flooded (% of observed area)": fl / cov * 100 if cov else float("nan"), "Flooded cropland (km²)": crop,
                      "Flooded built-up (km²)": built, f"Population in flooded cells (WorldPop {year})": popf}
    return pd.DataFrame(rows).T


def run_record(p: FloodParams, ref_acq: pd.DataFrame, evt_acq: pd.DataFrame, extra: dict | None = None) -> str:
    """JSON provenance: parameters, images used, software version. Saved with every export."""
    rec = dict(product="Sentinel-1 remotely sensed open-water flood extent (change detection)", app_version=config.VERSION,
               generated=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), parameters=asdict(p),
               reference_images=ref_acq[ref_acq.pass_ == p.orbit_pass]["image"].tolist(), event_images=evt_acq[evt_acq.pass_ == p.orbit_pass]["image"].tolist(),
               note="Not a modelled or forecast flood map. Thresholds are generic; see limitations.")
    if extra:
        rec.update(extra)
    return json.dumps(rec, indent=2, default=str)


def quick_area(ee, imgs: dict, geoms: dict, scale: int, fetch=_fetch) -> pd.DataFrame:
    """Lightweight result for sensitivity runs and time series: flooded km2 and S1 coverage (% of area) per area."""
    rows = {}
    for name, g in geoms.items():
        area = _sum_km2(ee, ee.Image.constant(1), g, scale, fetch, ("area", name))
        fl = _sum_km2(ee, imgs["flood"].unmask(0), g, scale, fetch, ("flood", name))
        cov = _sum_km2(ee, imgs["valid"].unmask(0), g, scale, fetch, ("cov", name))
        rows[name] = {"Flooded area (km²)": fl, "Observed by S1 (% of area)": cov / area * 100 if area else float("nan")}
    return pd.DataFrame(rows).T


def key_points(stats: pd.DataFrame, p: FloodParams) -> list[str]:
    """Rule-based statements from the computed flood statistics only."""
    out = []
    pop_col = next((c for c in stats.columns if c.startswith("Population in flooded cells")), None)
    for name, r in stats.iterrows():
        s = (f"{name}: {r['Flooded area (km²)']:,.0f} km² of newly inundated open water between {p.event_start} and {p.event_end} "
             f"({r['Flooded (% of observed area)']:.1f}% of the area Sentinel-1 observed; {r['Observed by S1 (% of area)']:.0f}% of the area was observed)")
        if pop_col is not None and np.isfinite(r[pop_col]):
            s += f"; about {r[pop_col]:,.0f} people live in flooded cells (population weighted by flooded fraction), and {r['Flooded cropland (km²)']:,.1f} km² of cropland is flooded (a minimum: flooded vegetation is under-detected)"
        out.append(s + ".")
    low = stats[stats["Observed by S1 (% of area)"] < 90]
    if len(low):
        out.append("Observation coverage was below 90% for " + ", ".join(low.index) + ", so flooded areas there are minimums.")
    return out
