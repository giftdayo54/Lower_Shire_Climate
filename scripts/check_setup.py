#!/usr/bin/env python
"""Check that this installation can reach every data source and that the configured Earth Engine assets exist.

  python scripts/check_setup.py                 # everything
  python scripts/check_setup.py --no-ee         # local + network only
  python scripts/check_setup.py --json report.json
Exit code 1 if any check FAILS. Send the JSON file when asking for help: it lists exactly which setting to correct."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-network", action="store_true"); ap.add_argument("--no-ee", action="store_true"); ap.add_argument("--json")
    a = ap.parse_args(argv)
    from modules import system_check as sc
    checks = sc.run_checks(include_network=not a.no_network, include_ee=not a.no_ee)
    for c in checks:
        print(f"[{c.status:4}] {c.group:13} {c.name}: {c.detail}" + (f"\n         fix: {c.fix}" if c.fix and c.status in (sc.FAIL, sc.WARN) else ""))
    s = sc.summary(checks); print("\n" + ", ".join(f"{k} {v}" for k, v in s.items()))
    if a.json:
        Path(a.json).write_text(sc.to_json(checks)); print(f"wrote {a.json}")
    return 1 if s[sc.FAIL] else 0


if __name__ == "__main__":
    raise SystemExit(main())
