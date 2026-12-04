#!/usr/bin/env python
"""Update the local data caches without the UI (suitable for cron / CI). Only missing months/years are fetched.

  python scripts/update_data.py --all
  python scripts/update_data.py --rainfall --era5 --dry-run
Earth Engine steps need EE_PROJECT and a prior `earthengine authenticate` (or EE_SERVICE_ACCOUNT_JSON)."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

STEPS = ["boundaries", "rainfall", "era5", "soil", "t2m", "modis", "daily", "static", "mod16", "imerg", "imerg_daily", "smap", "wapor", "era5precip"]
NEEDS_EE = {"era5", "soil", "t2m", "modis", "daily"}


def plan(args) -> list[str]:
    chosen = STEPS if args.all else [s for s in STEPS if getattr(args, s)]
    if args.all or chosen:
        chosen = ["boundaries"] + [s for s in chosen if s != "boundaries"] if "boundaries" not in chosen else chosen
    return chosen


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="every dataset")
    for s in STEPS:
        ap.add_argument(f"--{s}", action="store_true")
    ap.add_argument("--wapor-version", choices=["v3", "v2", "both"], default="v3")
    ap.add_argument("--start-year", type=int, default=config.CHIRPS_START_YEAR)
    ap.add_argument("--daily-from", type=int, default=__import__("datetime").date.today().year - 1, help="first year for --imerg-daily")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    args = ap.parse_args(argv)
    steps = plan(args)
    if not steps:
        ap.print_help(); return 2
    print("Plan:", " -> ".join(steps))
    if args.dry_run:
        return 0
    from utils.geospatial import load_districts, region_bounds
    from modules import data_acquisition as dq
    failed = 0
    gdf = load_districts(); bounds = region_bounds(gdf); print(f"boundaries: {', '.join(gdf.district)}")
    target = None

    def grid():
        nonlocal target
        if target is None:
            target = dq.load_stack("monthly")
        return target

    for s in steps:
        if s == "boundaries":
            continue
        print(f"[{s}] ...", flush=True)
        try:
            if s == "rainfall":
                r = dq.fetch_monthly(bounds, args.start_year); ok, bad = len(r["ok"]), r["failed"]
            elif s == "era5":
                from modules.evapotranspiration import fetch_era5
                r = fetch_era5(bounds, args.start_year); ok, bad = len(r["ok"]), r["failed"]
            elif s == "soil":
                from modules.soil_moisture import fetch_soil
                r = fetch_soil(bounds); ok, bad = len(r["ok"]), r["failed"]
            elif s == "t2m":
                from modules.era5_land import fetch_bands
                r = fetch_bands(bounds, {"t2m": "temperature_2m"}, config.T2M_CACHE, args.start_year); ok, bad = len(r["ok"]), r["failed"]
            elif s == "modis":
                from modules.vegetation_analysis import fetch_modis
                r = fetch_modis(grid()); ok, bad = len(r["ok"]), r["failed"]
            elif s == "era5precip":
                from modules.era5_precip import fetch_precip
                r = fetch_precip(bounds, args.start_year); ok, bad = len(r["ok"]), r["failed"]
            elif s == "wapor":
                from modules.wapor import fetch_wapor
                oks, bad = 0, []
                for v in (["v3", "v2"] if args.wapor_version == "both" else [args.wapor_version]):
                    r = fetch_wapor(grid(), v); oks += len(r["ok"]); bad += r["failed"]
                ok = oks
            elif s == "smap":
                from modules.smap import fetch_smap
                r = fetch_smap(grid()); ok, bad = len(r["ok"]), r["failed"]
            elif s == "imerg":
                from modules.imerg import fetch_monthly as im
                r = im(bounds); ok, bad = len(r["ok"]), r["failed"]
            elif s == "imerg_daily":
                from modules.imerg import fetch_daily as idl
                r = idl(bounds, list(range(args.daily_from, __import__("datetime").date.today().year + 1))); ok, bad = len(r["ok"]), r["failed"]
            elif s == "mod16":
                from modules.mod16 import fetch_mod16
                r = fetch_mod16(grid()); ok, bad = len(r["ok"]), r["failed"]
            elif s == "static":
                from modules.static_layers import fetch_static
                fetch_static(grid(), gdf); ok, bad = 1, []
            elif s == "daily":
                from modules.rainfall_extremes import fetch_daily
                r = fetch_daily(grid(), args.start_year); ok, bad = len(r["ok"]), r["failed"]
            print(f"[{s}] available: {ok}; failed: {len(bad)}")
            for b in bad[:5]:
                print("   ", b)
            failed += len(bad)
        except Exception as e:
            print(f"[{s}] ERROR {type(e).__name__}: {e}"); failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
