"""ERA5-Land total precipitation: monthly sums via Earth Engine (cached at the native ~0.1 deg grid), converted to mm on load."""
from __future__ import annotations
import numpy as np
import pandas as pd
import xarray as xr

import config
from modules import era5_land


def fetch_precip(bounds, start_year=config.ERA5_PRECIP_START_YEAR, progress=None) -> dict:
    return era5_land.fetch_bands(bounds, config.ERA5_PRECIP_BANDS, config.ERA5_PRECIP_CACHE, start_year, progress)


def load_precip(target: xr.DataArray) -> xr.DataArray:
    """(time, y, x) mm/month on the CHIRPS grid (nearest cell). Small negative accumulations are set to 0; their count and size are recorded in attrs."""
    files = sorted(config.ERA5_PRECIP_CACHE.glob("*.npz"))
    if not files:
        raise FileNotFoundError("No cached ERA5-Land precipitation.")
    arrs, times, lon, lat = [], [], None, None
    for f in files:
        d = np.load(f); arrs.append(d["pr"]); times += [pd.Timestamp(m + "-01") for m in d["months"]]
        lon, lat = d["lon"][0, :], d["lat"][:, 0]
    mm = np.concatenate(arrs) * 1000.0
    neg = mm < 0
    n_neg, worst = int(np.nansum(neg)), float(np.nanmin(mm)) if np.isfinite(mm).any() else 0.0
    mm = np.where(neg, 0.0, mm)
    da = xr.DataArray(mm, dims=("time", "y", "x"), coords=dict(time=times, y=lat, x=lon), name="era5p",
                      attrs=dict(units="mm/month", source="ECMWF ERA5-Land total_precipitation_sum (via Earth Engine)", resolution="0.1 deg -> 0.05 deg (nearest)",
                                 negative_values_clipped=n_neg, most_negative_mm=worst))
    out = da.sel(y=target.y, x=target.x, method="nearest").assign_coords(y=target.y, x=target.x)
    out.attrs.update(da.attrs)
    return out
