"""Small JSON summaries that analysis pages save when they compute something, so PDF reports can include them.

A summary records the title, area, parameters, computed tables, rule-generated key points, an optional banner (e.g. the flood 'remotely sensed' label)
and when/with which version it was produced. Reports include only summaries that exist; nothing is synthesised."""
from __future__ import annotations
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import config


def _clean(v):
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (pd.Timestamp, datetime)):
        return str(v)
    return v


def _table(caption: str, df: pd.DataFrame, max_rows: int = 60) -> dict:
    d = df.head(max_rows)
    return dict(caption=caption, index=[str(i) for i in d.index], columns=[str(c) for c in d.columns], data=[[_clean(v) for v in row] for row in d.itertuples(index=False)],
                truncated=len(df) > max_rows)


def table_to_df(t: dict) -> pd.DataFrame:
    return pd.DataFrame(t["data"], index=t["index"], columns=t["columns"])


def save_summary(name: str, title: str, area: str | None = None, params: dict | None = None, key_points: list[str] | None = None,
                 tables: list[tuple[str, pd.DataFrame]] | None = None, banner: str | None = None, notes: list[str] | None = None) -> bool:
    """Write data/processed/summary_<name>.json; returns True if the content changed (avoids rewriting identical summaries on every rerun)."""
    payload = dict(name=name, title=title, area=area, params={k: _clean(v) for k, v in (params or {}).items()}, key_points=list(key_points or []),
                   tables=[_table(c, df) for c, df in (tables or [])], banner=banner, notes=list(notes or []))
    path = config.PROCESSED_DIR / f"summary_{name}.json"
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            old = json.loads(path.read_text()); old.pop("generated", None); old.pop("app_version", None)
            if old == json.loads(json.dumps(payload)):
                return False
        except Exception:
            pass
    payload.update(generated=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), app_version=config.VERSION)
    path.write_text(json.dumps(payload, indent=1))
    return True


def load_summaries(names: list[str] | None = None) -> list[dict]:
    out = []
    for f in sorted(config.PROCESSED_DIR.glob("summary_*.json")):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        if names is None or d.get("name") in names:
            out.append(d)
    return out
