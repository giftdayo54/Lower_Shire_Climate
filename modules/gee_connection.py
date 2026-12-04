"""Earth Engine connection. No credentials in code.

Resolution order:
  1. EE_SERVICE_ACCOUNT_JSON (full key JSON text, e.g. a Streamlit secret) -> service account
  2. credentials saved by `earthengine authenticate` (~/.config/earthengine/credentials)
Project id comes from EE_PROJECT (environment variable or Streamlit secret). A Cloud project registered for
Earth Engine is required (noncommercial registration is free)."""
from __future__ import annotations
import json
import os

_state = {"ok": False, "msg": "not initialised"}


def init_ee(project: str | None = None) -> tuple[bool, str]:
    if _state["ok"]:
        return True, _state["msg"]
    try:
        import ee
    except ImportError:
        return False, "earthengine-api is not installed: pip install earthengine-api"
    project = project or os.environ.get("EE_PROJECT")
    if not project:
        return False, "EE_PROJECT is not set (your Earth Engine Cloud project id)."
    try:
        key = os.environ.get("EE_SERVICE_ACCOUNT_JSON")
        if key:
            info = json.loads(key)
            creds = ee.ServiceAccountCredentials(info["client_email"], key_data=key)
            ee.Initialize(creds, project=project)
        else:
            ee.Initialize(project=project)
        _state.update(ok=True, msg=f"Connected to Earth Engine (project {project})")
    except Exception as e:
        return False, (f"Earth Engine initialisation failed: {e}. Run `earthengine authenticate` once, "
                       "check EE_PROJECT, and confirm the project is registered for Earth Engine.")
    return _state["ok"], _state["msg"]


def sample_rectangle(img, bounds):
    """Return band->2D list dict for `img` over a lon/lat rectangle (west, south, east, north)."""
    import ee
    rect = ee.Geometry.Rectangle(list(bounds), "EPSG:4326", False)
    return img.sampleRectangle(region=rect, defaultValue=-9999).getInfo()["properties"]
