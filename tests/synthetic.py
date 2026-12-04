"""SYNTHETIC cache builder for smoke tests ONLY. The values are random numbers; they exist so that the UI code paths can run
without network access. Never use this data for analysis."""
import json
import numpy as np, pandas as pd, rasterio
from rasterio.transform import from_origin


def build(config):
    rng = np.random.default_rng(0)
    for d in (config.BOUNDARY_DIR, config.CACHE_DIR, config.PROCESSED_DIR, config.ERA5_CACHE, config.SOIL_CACHE, config.VEG_CACHE, config.DAILY_CACHE, config.T2M_CACHE, config.MOD16_CACHE, config.IMERG_MONTHLY_CACHE, config.IMERG_DAILY_CACHE, config.SMAP_CACHE, config.WAPOR_CACHE["v3"], config.WAPOR_CACHE["v2"], config.ERA5_PRECIP_CACHE):
        d.mkdir(parents=True, exist_ok=True)
    feat = lambda n, b: {"type": "Feature", "properties": {"shapeName": n}, "geometry": {"type": "Polygon", "coordinates": [[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]], [b[0], b[1]]]]}}
    fc = {"type": "FeatureCollection", "features": [feat("Chikwawa", (34.5, -16.5, 35.0, -15.9)), feat("Nsanje", (34.6, -17.2, 35.4, -16.5)), feat("Other", (35.5, -15.0, 36.0, -14.5))]}
    (config.BOUNDARY_DIR / f"geoBoundaries_{config.STUDY_ISO3}_{config.BOUNDARY_LEVEL}.geojson").write_text(json.dumps(fc))
    w, s, e, n = 34.4, -17.3, 35.5, -15.8; dx = 0.05; W, H = int(round((e - w) / dx)), int(round((n - s) / dx)); tr = from_origin(w, n, dx, dx)
    d = config.CACHE_DIR / "chirps_monthly"; d.mkdir(parents=True, exist_ok=True)
    for p in pd.period_range("1991-01", "2026-08", freq="M"):
        a = rng.gamma(4, (170 if p.month in (12, 1, 2, 3) else 10) / 4, (H, W)).astype("float32")
        with rasterio.open(d / f"{p.year}-{p.month:02d}.tif", "w", driver="GTiff", height=H, width=W, count=1, dtype="float32", crs="EPSG:4326", transform=tr, nodata=np.nan) as f:
            f.write(a, 1)
    lon = np.arange(w - 0.05, e + 0.1, 0.1); lat = np.arange(n + 0.05, s - 0.1, -0.1); LON, LAT = np.meshgrid(lon, lat)
    for y in range(1981, 2027):
        ms = [m for m in range(1, 13) if (y, m) <= (2026, 8)]; mm = np.array([f"{y}-{m:02d}" for m in ms]); sh = (len(ms),) + LON.shape
        pr = np.stack([rng.gamma(4, (0.17 if m in (12, 1, 2, 3) else 0.012) / 4, LON.shape) for m in ms]); pr[0, 0, 0] = -1e-6
        np.savez_compressed(config.ERA5_PRECIP_CACHE / f"{y}.npz", months=mm, lon=LON, lat=LAT, pr=pr)
        if y >= 1991:
            np.savez_compressed(config.ERA5_CACHE / f"{y}.npz", months=mm, lon=LON, lat=LAT, pet=rng.normal(140, 15, sh).clip(50), aet=rng.normal(70, 20, sh).clip(5))
            np.savez_compressed(config.T2M_CACHE / f"{y}.npz", months=mm, lon=LON, lat=LAT, t2m=rng.normal(299, 2, sh))
        np.savez_compressed(config.SOIL_CACHE / f"{y}.npz", months=mm, lon=LON, lat=LAT, **{k: rng.normal(0.25, 0.04, sh) for k in ("sm1", "sm2", "sm3")})
    for y in range(2000, 2027):
        ms = [m for m in range(1, 13) if (y, m) <= (2026, 8) and not (y == 2000 and m < 3)]; sh = (len(ms), H, W)
        np.savez_compressed(config.VEG_CACHE / f"{y}.npz", months=np.array([f"{y}-{m:02d}" for m in ms]), ndvi=rng.normal(0.5, 0.08, sh), evi=rng.normal(0.3, 0.05, sh),
                            ndvi_n=np.full(sh, 2.0), lst=rng.normal(32, 3, sh), lst_n=np.full(sh, 3.0))
    build_static(config, H, W)
    for y in range(2015, 2027):
        ms = [m for m in range(1, 13) if (2015, 4) <= (y, m) <= (2026, 8)]; sh = (len(ms), H, W)
        np.savez_compressed(config.SMAP_CACHE / f"{y}.npz", months=np.array([f"{y}-{m:02d}" for m in ms]), surf=rng.normal(0.2, 0.04, sh), root=rng.normal(0.28, 0.04, sh))
    for ver, y0, y1, extra in (("v3", 2018, 2026, "ret"), ("v2", 2009, 2022, "npp")):
        for y in range(y0, y1 + 1):
            ms = [m for m in range(1, 13) if (y, m) <= (2026, 7)]; sh = (len(ms), H, W)
            seas = np.array([80 + 40 * np.sin(2 * np.pi * (m - 3) / 12) for m in ms])[:, None, None]
            arr = dict(et=seas + rng.normal(0, 8, sh).clip(-30, None))
            arr[extra] = (seas * 1.6 + 30 + rng.normal(0, 8, sh)) if extra == "ret" else (seas * 0.9 + rng.normal(0, 8, sh)).clip(0)
            np.savez_compressed(config.WAPOR_CACHE[ver] / f"{y}.npz", months=np.array([f"{y}-{m:02d}" for m in ms]), **arr)
    import calendar
    for y in range(2000, 2027):
        ms = [m for m in range(1, 13) if (y, m) <= (2026, 8) and (y, m) >= (2000, 6)]; sh = (len(ms),) + LON.shape
        rate = np.stack([rng.gamma(4, (170 if m in (12, 1, 2, 3) else 12) / 4, LON.shape) / (24 * calendar.monthrange(y, m)[1]) for m in ms])
        np.savez_compressed(config.IMERG_MONTHLY_CACHE / f"{y}.npz", months=np.array([f"{y}-{m:02d}" for m in ms]), lon=LON, lat=LAT, rate=rate)
    for y in (2023, 2024, 2025):
        days = pd.date_range(f"{y}-01-01", f"{y}-12-31"); wet = np.isin(days.month, [11, 12, 1, 2, 3, 4])[:, None, None]
        p = np.where(rng.random((len(days),) + LON.shape) < np.where(wet, 0.45, 0.05), rng.gamma(0.6, 12, (len(days),) + LON.shape), 0.0)
        np.savez_compressed(config.IMERG_DAILY_CACHE / f"{y}.npz", days=np.array([d.strftime("%Y%m%d") for d in days]), precip=p, lon=LON, lat=LAT)
    for y in range(2000, 2027):
        ms = [m for m in range(1, 13) if (y, m) <= (2026, 8)]; sh = (len(ms), H, W)
        np.savez_compressed(config.MOD16_CACHE / f"{y}.npz", months=np.array([f"{y}-{m:02d}" for m in ms]), et=rng.normal(60, 15, sh).clip(0), pet=rng.normal(125, 15, sh).clip(40), etv=np.ones(sh), petv=np.ones(sh))
    for y in range(1991, 2027):
        days = pd.date_range(f"{y}-01-01", f"{y}-08-31" if y == 2026 else f"{y}-12-31", freq="D"); wet = np.isin(days.month, [11, 12, 1, 2, 3, 4])[:, None, None]
        p = np.where(rng.random((len(days), H, W)) < np.where(wet, 0.45, 0.05), rng.gamma(0.6, 12, (len(days), H, W)), 0.0).astype("float32")
        np.savez_compressed(config.DAILY_CACHE / f"{y}.npz", days=np.array([x.strftime("%Y%m%d") for x in days]), precip=p)


def build_static(config, H=30, W=22):
    """Synthetic static layers (random) for the smoke test only."""
    import json
    rng = np.random.default_rng(5)
    codes = list(config.LC_CLASSES); fr = rng.dirichlet(np.ones(len(codes)), (H, W))
    out = {f"lc{c}": fr[..., i] for i, c in enumerate(codes)}
    out.update(elev_mean=rng.uniform(50, 600, (H, W)), elev_min=rng.uniform(30, 50, (H, W)), elev_max=rng.uniform(600, 900, (H, W)),
               slope_mean=rng.uniform(0, 6, (H, W)), pop=rng.integers(0, 8000, (H, W)).astype(float))
    meta = dict(dem=config.DEM_COLLECTION, landcover=config.LANDCOVER_COLLECTION, landcover_year=2021, worldpop=config.WORLDPOP_COLLECTION,
                pop_year=2020, pop_total_ee=float(out["pop"].sum()), pop_total_grid=float(out["pop"].sum()),
                district_exact={"Chikwawa": dict(pop=1.0, cropland_km2=1.0), "Nsanje": dict(pop=1.0, cropland_km2=1.0)})
    np.savez_compressed(config.STATIC_CACHE, meta=json.dumps(meta), **out)
