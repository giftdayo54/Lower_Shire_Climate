"""CHIRPS retrieval. Reads only the study-area window from cloud-optimised GeoTIFFs and caches
each clipped month/day on disk, so updating = downloading only the missing dates."""
from __future__ import annotations
from datetime import date
from pathlib import Path
from typing import Callable
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds
import xarray as xr

import config

_ENV = dict(GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2",
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".cog,.tif")


def _cache_path(kind: str, stamp: str) -> Path:
    d = config.CACHE_DIR / f"chirps_{kind}"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{stamp}.tif"


def _fetch_clip(url: str, bounds, out: Path) -> None:
    with rasterio.Env(**_ENV), rasterio.open(url) as src:
        win = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
        data = src.read(1, window=win).astype("float32")
        nodata = src.nodata if src.nodata is not None else config.CHIRPS_NODATA
        data[data == nodata] = np.nan
        profile = src.profile | dict(driver="GTiff", height=data.shape[0], width=data.shape[1],
                                     transform=src.window_transform(win), dtype="float32",
                                     nodata=np.nan, compress="deflate")
        for k in ("blockxsize", "blockysize", "tiled"):
            profile.pop(k, None)
        with rasterio.open(out, "w", **profile) as dst:
            dst.write(data, 1)
            dst.update_tags(source=url, units="mm", product="CHIRPS v2.0")


def last_complete_month() -> tuple[int, int]:
    """CHIRPS final monthly lags ~1 month; request through the month before last."""
    t = pd.Timestamp(date.today()) - pd.DateOffset(months=2)
    return t.year, t.month


def fetch_monthly(bounds, start_year=config.CHIRPS_START_YEAR, end: tuple[int, int] | None = None,
                  progress: Callable[[float, str], None] | None = None) -> dict:
    """Ensure clipped monthly CHIRPS exists in cache. Returns {'ok': [...], 'failed': [(stamp, err)]}."""
    end = end or last_complete_month()
    months = pd.period_range(f"{start_year}-01", f"{end[0]}-{end[1]:02d}", freq="M")
    ok, failed = [], []
    for i, p in enumerate(months):
        stamp = f"{p.year}-{p.month:02d}"
        out = _cache_path("monthly", stamp)
        if not out.exists():
            try:
                _fetch_clip(config.CHIRPS_MONTHLY_COG.format(year=p.year, month=p.month), bounds, out)
            except Exception as e:
                failed.append((stamp, f"{type(e).__name__}: {e}"))
                out.unlink(missing_ok=True)
                continue
        ok.append(stamp)
        if progress:
            progress((i + 1) / len(months), stamp)
    return dict(ok=ok, failed=failed)


def fetch_daily(bounds, start: date, end: date, progress=None) -> dict:
    days = pd.date_range(start, end, freq="D")
    ok, failed = [], []
    for i, d in enumerate(days):
        stamp = d.strftime("%Y-%m-%d")
        out = _cache_path("daily", stamp)
        if not out.exists():
            try:
                _fetch_clip(config.CHIRPS_DAILY_COG.format(year=d.year, month=d.month, day=d.day), bounds, out)
            except Exception as e:
                failed.append((stamp, f"{type(e).__name__}: {e}"))
                out.unlink(missing_ok=True)
                continue
        ok.append(stamp)
        if progress:
            progress((i + 1) / len(days), stamp)
    return dict(ok=ok, failed=failed)


def load_stack(kind: str = "monthly") -> xr.DataArray:
    """Open cached clipped rasters as a (time, y, x) DataArray in mm (NaN = no data)."""
    files = sorted((config.CACHE_DIR / f"chirps_{kind}").glob("*.tif"))
    if not files:
        raise FileNotFoundError(f"No cached CHIRPS {kind} data. Run the download first.")
    arrays, times, ref = [], [], None
    for f in files:
        with rasterio.open(f) as src:
            if ref is None:
                ref = (src.transform, src.shape, src.crs)
            elif src.shape != ref[1]:
                raise ValueError(f"Grid mismatch in {f.name}; clear the cache and re-download.")
            arrays.append(src.read(1))
        times.append(pd.Timestamp(f.stem + ("-01" if kind == "monthly" else "")))
    tr, (h, w), crs = ref
    xs = tr.c + tr.a * (np.arange(w) + 0.5)
    ys = tr.f + tr.e * (np.arange(h) + 0.5)
    da = xr.DataArray(np.stack(arrays), dims=("time", "y", "x"),
                      coords=dict(time=times, y=ys, x=xs), name="precip",
                      attrs=dict(units="mm/month" if kind == "monthly" else "mm/day",
                                 source="CHIRPS v2.0 (CHC/UCSB)", resolution="0.05 deg", crs=str(crs)))
    da.attrs["transform"] = tuple(tr)[:6]
    return da
