"""Niño 3.4 anomaly (NOAA PSL) as an optional predictor. Only past values are used by the models (lagged >= 1 month)."""
from __future__ import annotations
import pandas as pd
import requests

import config


def parse_psl(text: str) -> pd.Series:
    """PSL 'year v1..v12' rows; -99.99 = missing; header/footer lines ignored."""
    rows = {}
    for line in text.splitlines():
        t = line.split()
        if len(t) == 13:
            try:
                y = int(t[0]); vals = [float(v) for v in t[1:]]
            except ValueError:
                continue
            if 1800 < y < 2200:
                for m, v in enumerate(vals, 1):
                    rows[pd.Timestamp(y, m, 1)] = None if v <= -99 else v
    s = pd.Series(rows, dtype="float64").sort_index()
    s.name = "nino34"
    return s


def get_enso(refresh: bool = False) -> tuple[pd.Series | None, str]:
    try:
        if refresh or not config.ENSO_CACHE.exists():
            r = requests.get(config.ENSO_URL, timeout=30, headers={"User-Agent": "lower-shire-climate/0.1"})
            r.raise_for_status()
            s = parse_psl(r.text)
            if s.dropna().empty:
                raise ValueError("no values parsed")
            s.to_csv(config.ENSO_CACHE, header=True)
        s = pd.read_csv(config.ENSO_CACHE, index_col=0, parse_dates=True)["nino34"]
        return s, f"Niño 3.4 anomaly to {s.dropna().index.max():%Y-%m}"
    except Exception as e:
        return None, f"ENSO predictor unavailable ({type(e).__name__}: {e}); models run without it."
