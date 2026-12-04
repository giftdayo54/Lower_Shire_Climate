#!/usr/bin/env python
"""Regenerate docs/DATASETS.md and docs/METHODOLOGY.md from the single source of truth in the code."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.helpers_prov import PROVENANCE  # noqa: E402
from utils.docs_text import METHODOLOGY_MD  # noqa: E402


def build(out: Path = ROOT / "docs") -> None:
    out.mkdir(exist_ok=True)
    lines = ["# Dataset documentation", "", "Generated from `utils/helpers_prov.py`; edit there, then run `python scripts/generate_docs.py`.", ""]
    for k, p in PROVENANCE.items():
        lines += [f"## {k}", "", f"- **Source:** {p['source']}", f"- **Resolution:** {p['resolution']}", f"- **Units:** {p['units']}",
                  f"- **Coverage:** {p['coverage']}", f"- **Limitations:** {p['limitations']}", ""]
    (out / "DATASETS.md").write_text("\n".join(lines))
    (out / "METHODOLOGY.md").write_text("# Scientific methodology\n\nGenerated from `utils/docs_text.py`.\n\n" + METHODOLOGY_MD)


if __name__ == "__main__":
    build(); print("docs regenerated")
