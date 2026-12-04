"""ERA5-Land vs SMAP L4 soil moisture: agreement of values and of standardised anomalies on a COMMON period, plus rainfall response.
SMAP L4 is itself a model (assimilating SMAP), so agreement shows consistency, not accuracy; compare anomalies, not raw levels."""
from __future__ import annotations
import numpy as np
import pandas as pd
import xarray as xr

import config
from modules import vegetation_analysis as va, et_crosscheck as xc, agri_drought as ag

ERA5_LAYER_DEPTH_CM = {"sm1": 7.0, "sm2": 21.0, "sm3": 72.0}       # 0-7, 7-28, 28-100 cm


def era5_rootzone(sm1: xr.DataArray, sm2: xr.DataArray, sm3: xr.DataArray) -> xr.DataArray:
    """Depth-weighted 0-100 cm volumetric soil moisture from ERA5-Land layers 1-3 (comparable to SMAP's 0-100 cm root zone)."""
    w1, w2, w3 = (ERA5_LAYER_DEPTH_CM[k] / 100.0 for k in ("sm1", "sm2", "sm3"))
    out = sm1 * w1 + sm2 * w2 + sm3 * w3
    out.attrs.update(units="m3/m3", source="ERA5-Land layers 1-3, depth-weighted to 0-100 cm")
    return out


def zstack(da: xr.DataArray, baseline=config.SMAP_BASELINE, min_n: int = config.SMAP_MIN_BASELINE) -> xr.DataArray:
    return va.stack_index(da, lambda v, d: va.monthly_zscore(v, d, baseline, min_n), "z")


def area_table(era5: xr.DataArray, smap: xr.DataArray, masks: dict, names=("Lower Shire", "Chikwawa", "Nsanje"), baseline=config.SMAP_BASELINE) -> pd.DataFrame:
    """Values and anomalies on identical months/cells: bias, correlations, variability ratio, anomaly drought-flag agreement."""
    a, b = xc.joint(era5, smap)
    dates = pd.DatetimeIndex(a.time.values); rows = {}
    for nme in names:
        m = masks[nme]
        sa, sb = np.nanmean(a.values[:, m], axis=1)[:, None], np.nanmean(b.values[:, m], axis=1)[:, None]
        r = xc.agreement(sa, sb, dates, min_n=24)
        sd_a, sd_b = np.nanstd(_anom_series(sa[:, 0], dates)), np.nanstd(_anom_series(sb[:, 0], dates))
        za_s = va.monthly_zscore(sa, dates, baseline, config.SMAP_MIN_BASELINE)[:, 0]          # z-scores of the AREA-MEAN series, so
        zb_s = va.monthly_zscore(sb, dates, baseline, config.SMAP_MIN_BASELINE)[:, 0]          # drought months are defined at the area scale
        ok = np.isfinite(za_s) & np.isfinite(zb_s)
        fa, fb = (za_s <= -1) & ok, (zb_s <= -1) & ok
        csi = (fa & fb).sum() / max((fa | fb).sum(), 1) if (fa | fb).any() else np.nan
        rows[nme] = {"Mean ERA5-Land (m³/m³)": r["mean_cand"][0], "Mean SMAP (m³/m³)": r["mean_ref"][0], "Bias (m³/m³)": r["bias"][0], "r (monthly)": r["r"][0], "r (anomalies)": r["r_anom"][0],
                     "Anomaly SD ratio (ERA5/SMAP)": sd_a / sd_b if sd_b else np.nan, "Drought-month agreement (CSI)": csi, "Months": int(r["n"][0])}
    return pd.DataFrame(rows).T


def _anom_series(x: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
    s = pd.Series(x, index=dates)
    return (s - s.groupby(s.index.month).transform("mean")).values


def cell_agreement(era5: xr.DataArray, smap: xr.DataArray, baseline=config.SMAP_BASELINE) -> dict:
    """Per-cell anomaly correlation and drought-flag agreement between the two products on identical months."""
    a, b = xc.joint(era5, smap)
    res = xc.index_agreement(zstack(a, baseline), zstack(b, baseline), -1.0)
    raw = xc.cell_maps(a, b)
    return dict(maps=dict(r_z=res["maps"]["r"], r_anom=raw["r_anom"], bias=raw["bias"], freq_era5=res["maps"]["freq_a"], freq_smap=res["maps"]["freq_b"]), summary=res["summary"])


def rainfall_response(rain_anom: pd.Series, soil_z: pd.Series, max_lag: int = 3) -> pd.DataFrame:
    """Correlation of the soil-moisture anomaly with the rainfall anomaly 0..max_lag months earlier (does soil moisture respond plausibly to rain?)."""
    return ag.lagged_correlation(rain_anom, soil_z, max_lag)


def recommendations(row: pd.Series, summary: dict) -> list[str]:
    out = []
    r = row["r (anomalies)"]
    out.append(("ERA5-Land and SMAP agree well on month-to-month root-zone anomalies" if r >= 0.7 else "ERA5-Land and SMAP agree only moderately on month-to-month anomalies" if r >= 0.4 else
                "ERA5-Land and SMAP disagree on month-to-month anomalies") + f" (anomaly correlation {r:.2f}).")
    b = row["Bias (m³/m³)"]
    out.append(f"Mean levels differ by {b:+.3f} m³/m³ (ERA5-Land minus SMAP); this reflects different soil parameters and is why anomalies, not raw values, should be compared.")
    sd = row["Anomaly SD ratio (ERA5/SMAP)"]
    if np.isfinite(sd):
        out.append(f"ERA5-Land anomalies vary {sd:.1f}x as much as SMAP's" + (" (similar variability)." if 0.7 <= sd <= 1.4 else ": the products differ in how strongly soil moisture swings, so z-score thresholds are not interchangeable."))
    csi = row["Drought-month agreement (CSI)"]
    out.append(f"Months flagged as soil-moisture drought (z ≤ −1) agree with CSI {csi:.2f}" + ("; drought conclusions are consistent." if csi >= 0.6 else "; report both products for key drought statements."))
    return out
