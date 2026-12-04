"""Assemble a PDF report from computed results (no Streamlit). Every number is produced here from the cached datasets."""
from __future__ import annotations
import json
import re
import numpy as np
import pandas as pd

import config
from modules import (rainfall_analysis as ra, drought_indices as di, climate_analysis as ca, vegetation_analysis as va,
                     report_generation as rg, mapping as mp, validation as vd)
from utils import layers as L
from utils.docs_text import METHODOLOGY_MD

LIMITS = [
    "CHIRPS blends satellite estimates with sparse gauge data; local convective extremes may be under- or over-estimated and area means are more reliable than single pixels.",
    "ERA5-Land PET/AET/soil moisture/temperature are reanalysis products, not observations; PET runs high in dry climates and irrigation is not represented.",
    "MODIS indices are clear-sky, 0.05-degree area means that mix land covers; MODIS baselines (2001-2020) are shorter than the 1991-2020 rainfall baseline.",
    "Records of about 35 years cannot separate climate change from natural variability (e.g. ENSO); trends describe the analysed window only.",
    "SPI/SPEI describe rainfall and water-balance anomalies, not crop stress; indicators are reported separately and counted, never blended.",
    "Machine-learning forecasts are model output validated out of sample; they are endorsed only where they beat climatology and carry the stated uncertainty.",
]


def _plain(md: str) -> list[str]:
    t = re.sub(r"\*\*(.+?)\*\*", r"\1", md); t = t.replace("`", "")
    return [p.strip().replace("\n", " ") for p in t.split("\n\n") if p.strip()]


def load_ml_summaries(area: str) -> list[dict]:
    out = []
    for f in sorted(config.PROCESSED_DIR.glob(f"ml_*_{area.replace(' ', '_')}_h*.json")):
        try:
            out.append(json.loads(f.read_text()))
        except Exception:
            pass
    return out


def build_facts_and_tables(area, ctx, masks, gdf):
    P = ctx["P"]; df = ra.district_series(P, masks)
    last = df.index.max(); an = ra.monthly_anomalies(df)[area]; r = an.loc[last]
    facts = dict(area=area, latest_month=f"{last:%B %Y}", rain_mm=float(r.rain_mm), normal_mm=float(r.normal_mm))
    s_start = last.year if last.month >= config.RAINY_SEASON[0] else last.year - 1
    seas = df[df.index >= pd.Timestamp(s_start, config.RAINY_SEASON[0], 1)][area]
    clim = ra.monthly_climatology(df)
    if len(seas):
        facts.update(season_label=f"from November {s_start}", season_mm=float(seas.sum()),
                     season_normal_mm=float(sum(clim[(area, "mean")].loc[m] for m in seas.index.month)))
    tabs = {}
    spi3 = di.spi_series(df[[area]], 3)[area]
    if spi3.notna().any():
        v = float(spi3.dropna().iloc[-1]); facts["spi3"] = (v, di.classify(v))
        maps = di.spi_maps(P, 3); pa = di.pct_area_in_drought(maps, masks[area]).dropna()
        if len(pa): facts["pct_area_drought"] = float(pa.iloc[-1])
        t = pd.DataFrame({"SPI-3": spi3.dropna().tail(12)}); t["Category"] = t["SPI-3"].map(di.classify); tabs["spi_last12"] = t
        if "static" in ctx:
            from modules import exposure as ex
            fl = ex.drought_flag(maps, "SPI-3")
            ok_t = [x for x in pd.DatetimeIndex(fl.time.values) if np.isfinite(fl.sel(time=x).values[masks[area]]).any()]
            if ok_t:
                tt_ = ok_t[-1]; et = ex.district_exposure(fl.sel(time=tt_).values, ctx["static"], masks)
                r_ = et.loc[area]; yr = ctx["static"].attrs.get("meta", {}).get("pop_year", "n/a")
                facts["exposure"] = dict(month=f"{tt_:%B %Y}", pop=float(r_["Population exposed"]), pct_pop=float(r_["% population exposed"]),
                                         crop=float(r_["Cropland exposed (km²)"]), pct_crop=float(r_["% cropland exposed"]), pop_year=yr)
                tabs["exposure"] = et.round(1)
        tabs["events"] = di.drought_events(spi3, -1.0)
    if "pet" in ctx:
        from modules.evapotranspiration import water_balance
        D = water_balance(P, ctx["pet"]); dd = pd.DataFrame({area: np.nanmean(D.values[:, masks[area]], axis=1)}, index=pd.DatetimeIndex(D.time.values))
        sp = di.spei_series(dd, 3)[area].dropna()
        if len(sp): facts["spei3"] = (float(sp.iloc[-1]), di.classify(float(sp.iloc[-1])))
    if "sm" in ctx:
        z = L.compute("Soil moisture anomaly (z)", ctx); s = L.mask_series(z, masks[area]).dropna()
        if len(s): facts["sm_z"], facts["sm_month"] = float(s.iloc[-1]), f"{s.index[-1]:%B %Y}"
    if "ndvi" in ctx and "lst" in ctx:
        v = L.mask_series(L.compute("VHI", ctx), masks[area]).dropna()
        if len(v): facts["vhi"], facts["vhi_month"] = (float(v.iloc[-1]), va.classify_vhi(float(v.iloc[-1]))), f"{v.index[-1]:%B %Y}"
    # annual series for trends (only from available data)
    ser = {"Annual rainfall (mm)": ca.annual_from_monthly(df[area])}
    ser["Rainy-season rainfall Nov–Apr (mm)"] = ra.season_totals(df[[area]], *config.RAINY_SEASON)[area]
    if "pet" in ctx:
        pm = pd.Series(np.nanmean(ctx["pet"].values[:, masks[area]], axis=1), index=pd.DatetimeIndex(ctx["pet"].time.values))
        ser["Annual PET, ERA5-Land (mm)"] = ca.annual_from_monthly(pm)
    if "t2m" in ctx:
        ser["Mean annual 2 m temperature (°C)"] = ca.annual_from_monthly(L.mask_series(ctx["t2m"], masks[area]), "mean")
    y0, y1 = int(df.index.year.min()), int(df.index.year.max())
    tt = ca.trend_table(ser, y0, y1)
    tabs["trend"] = tt[["first_year", "last_year", "n", "mean", "sen_slope", "mk_p", "verdict"]].copy()
    facts["trends"] = [(k, r_["verdict"], float(r_["sen_slope"]) if r_["sen_slope"] == r_["sen_slope"] else 0.0,
                        "mm" if "(mm)" in k else "°C") for k, r_ in tt.iterrows()]
    tabs["periods"] = ca.period_table(ser["Annual rainfall (mm)"].dropna())
    tabs["climatology"] = pd.DataFrame({"Mean (mm)": clim[(area, "mean")], "SD (mm)": clim[(area, "std")]}).rename_axis("Month")
    facts["qc_issues"] = vd.check_stack(P, masks[area])["issues"]
    return facts, tabs, df


def assemble(area, ctx, masks, gdf, map_layers, include_ml=True, summaries=None):
    facts, tabs, df = build_facts_and_tables(area, ctx, masks, gdf)
    ml_items = load_ml_summaries(area) if include_ml else []
    facts["ml"] = [dict(task=m["task_label"], model=m["best"], lead=m["lead"], skill=m["skill"]) for m in ml_items]
    sections = [dict(heading="1. Key findings", bullets=rg.auto_summary(facts),
                     paragraphs=["These statements are generated from the computed values in this report; they describe observed variability and do not attribute causes."])]
    gi = gdf.copy(); gi["area_km2"] = gi["area_km2"].round(0)
    sections.append(dict(heading="2. Study area", paragraphs=[
        f"Chikwawa and Nsanje districts in the Lower Shire Valley, southern Malawi. Boundaries: geoBoundaries gbOpen ADM2. Analysis area for this report: {area}. "
        f"Grid: {abs(float(ctx['P'].x[1]-ctx['P'].x[0])):.2f} degrees; record {df.index.min():%Y-%m} to {df.index.max():%Y-%m}."],
        tables=[("District areas", gi[["district", "area_km2"]].set_index("district"))]))
    from utils.helpers_prov import PROVENANCE
    keys = ["CHIRPS v2.0 monthly", "geoBoundaries gbOpen MWI ADM2"]
    have = {"pet": "ERA5-Land monthly (PET, AET)", "sm": "ERA5-Land soil moisture", "t2m": "ERA5-Land 2 m temperature",
            "ndvi": "MODIS NDVI/EVI (MOD13Q1 v061)", "lst": "MODIS LST (MOD11A2 v061)"}
    keys += [v for k, v in have.items() if k in ctx]
    if "static" in ctx:
        keys += ["Copernicus GLO-30 DEM", "ESA WorldCover 2021", "WorldPop population (100 m)"]
    prov = pd.DataFrame({k: {"Source": PROVENANCE[k]["source"], "Resolution": PROVENANCE[k]["resolution"], "Units": PROVENANCE[k]["units"],
                             "Coverage": PROVENANCE[k]["coverage"]} for k in keys}).T
    sections.append(dict(heading="3. Data sources", tables=[("Datasets used (limitations are in section 10)", prov)]))
    sections.append(dict(heading="4. Methodology", paragraphs=_plain(METHODOLOGY_MD)))
    imgs = []
    for name in map_layers:
        if name not in L.available(ctx):
            continue
        da = L.compute(name, ctx); t = da.time.values[-1]
        valid = [x for x in pd.DatetimeIndex(da.time.values) if np.isfinite(da.sel(time=x).values[masks["Lower Shire"]]).any()]
        if not valid:
            continue
        t = valid[-1]; m = L.meta(name)
        imgs.append((f"{name}, {t:%B %Y}. Source: {m['source']}.", mp.render_png(da.sel(time=t), gdf, name, m["units"], m["source"], f"{t:%B %Y}",
                                                                              m["cmap"], m["vmin"], m["vmax"], m["diverging"])))
    sections.append(dict(heading="5. Maps", images=imgs, paragraphs=[] if imgs else ["No maps were selected or the selected layers are unavailable."]))
    sections.append(dict(heading="6. Statistical summaries", tables=[(f"Monthly rainfall climatology, {config.BASELINE[0]}-{config.BASELINE[1]}", tabs["climatology"]),
                                                                    ("Annual rainfall by period", tabs["periods"])]))
    sections.append(dict(heading="7. Trend analysis", paragraphs=["Mann-Kendall with Sen's slope; the verdict is downgraded when serial correlation inflates significance. "
                                                                  "A significant slope describes this record only and is not climate-change attribution."],
                         tables=[("Trend tests", tabs["trend"])]))
    dr = []
    if "spi_last12" in tabs: dr.append(("SPI-3, last 12 months", tabs["spi_last12"]))
    if "exposure" in tabs: dr.append((f"Population and cropland where SPI-3 <= -1, {facts['exposure']['month']} (static exposure layers)", tabs["exposure"]))
    if len(tabs.get("events", [])): dr.append(("SPI-3 drought events (start SPI <= -1, end when SPI > 0)", tabs["events"].round(2)))
    sections.append(dict(heading="8. Drought classification", paragraphs=["Classes: >= 2.0 extremely wet; 1.5-1.99 very wet; 1.0-1.49 moderately wet; -0.99-0.99 near normal; "
                         "-1.0 to -1.49 moderate drought; -1.5 to -1.99 severe drought; <= -2.0 extreme drought."], tables=dr))
    if ml_items:
        mt = [(f"{m['task_label']} — {m['area']}, lead {m['lead']} months, best model {m['best']} (skill {m['skill']:.2f})", pd.DataFrame(m["metrics"]).T.round(3)) for m in ml_items]
        sections.append(dict(heading="9. Model evaluation", paragraphs=["Walk-forward validation; skill is relative to climatology; baselines shown for comparison."], tables=mt))
    else:
        sections.append(dict(heading="9. Model evaluation", paragraphs=["No machine-learning validation has been run for this area, so no model results are reported."]))
    from modules.summaries import load_summaries, table_to_df
    sums = load_summaries(summaries) if summaries is None or len(summaries) else []
    n = 10
    for sm in sums:
        paras = ([sm["banner"]] if sm.get("banner") else []) + [f"Computed {sm.get('generated', 'n/a')} (app version {sm.get('app_version', 'n/a')})"
                + (f" for {sm['area']}" if sm.get("area") else "") + ". Parameters: " + (", ".join(f"{k}={v}" for k, v in sm.get("params", {}).items()) or "defaults") + ". "
                "This is the saved result of the analysis page; re-run the page after updating data to refresh it."] + list(sm.get("notes", []))
        tbls = [(t["caption"] + (" (truncated)" if t.get("truncated") else ""), table_to_df(t)) for t in sm.get("tables", [])]
        sections.append(dict(heading=f"{n}. {sm['title']}", paragraphs=paras, bullets=sm.get("key_points", []), tables=tbls)); n += 1
        for kp in sm.get("key_points", []):
            sections[0]["bullets"].append(f"{sm['title']}: {kp}")
    keys_extra = {"pet_crosscheck": ["MODIS MOD16A2GF ET/PET"], "imerg_crosscheck": ["GPM IMERG V07 (Final Run)"], "smap_crosscheck": ["NASA SMAP L4 soil moisture"],
                  "sar_flood": ["Sentinel-1 GRD (SAR)", "JRC Global Surface Water"], "sentinel2": ["Sentinel-2 L2A (surface reflectance)"], "rainfall_products": ["ERA5-Land precipitation", "GPM IMERG V07 (Final Run)"]}
    for sm in sums:
        if sm["name"] == "wapor":
            keys_extra["wapor"] = ["FAO WaPOR v3 (AETI, RET)" if sm.get("params", {}).get("version") == "v3" else "FAO WaPOR v2 (AETI, NPP)"]
        for k in keys_extra.get(sm["name"], []):
            if k not in keys: keys.append(k)
    lim = list(LIMITS) + [f"{k}: {PROVENANCE[k]['limitations']}" for k in keys]
    sections.append(dict(heading=f"{n}. Limitations", bullets=lim))
    return sections, facts, tabs, df
