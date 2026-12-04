"""PDF analytical reports built only from computed results.

auto_summary() writes a sentence only when the numbers it needs were computed; it never invents findings."""
from __future__ import annotations
import io
from datetime import datetime
from xml.sax.saxutils import escape as _esc

import numpy as np
import pandas as pd


def escape(x):
    return _esc(_clean(x))


def _f(v, nd=0):
    return f"{v:,.{nd}f}"


def auto_summary(f: dict) -> list[str]:
    out = []
    a = f.get("area", "the study area")
    if all(k in f for k in ("latest_month", "rain_mm", "normal_mm")):
        dev = f"{(f['rain_mm'] / f['normal_mm'] - 1) * 100:+.0f}%" if f["normal_mm"] and f["normal_mm"] > 0.5 else "n/a (normal is near zero)"
        out.append(f"{a}: rainfall in {f['latest_month']} was {_f(f['rain_mm'])} mm against a baseline normal of {_f(f['normal_mm'])} mm ({dev}).")
    if all(k in f for k in ("season_label", "season_mm", "season_normal_mm")) and f["season_normal_mm"]:
        out.append(f"Season-to-date rainfall ({f['season_label']}) is {_f(f['season_mm'])} mm versus {_f(f['season_normal_mm'])} mm normal for the same months "
                   f"({(f['season_mm'] / f['season_normal_mm'] - 1) * 100:+.0f}%).")
    for key, label in (("spi3", "SPI-3"), ("spei3", "SPEI-3")):
        if key in f:
            v, cat = f[key]
            out.append(f"{label} for {a} in {f.get('latest_month', 'the latest month')} is {v:.2f} ({cat.lower()}).")
    if "pct_area_drought" in f:
        out.append(f"{f['pct_area_drought']:.0f}% of {a} has SPI-3 at or below -1 in {f.get('latest_month', 'the latest month')}.")
    if "exposure" in f:
        e = f["exposure"]
        out.append(f"In {e['month']}, about {e['pop']:,.0f} people ({e['pct_pop']:.0f}% of the gridded population of {a}) and {e['crop']:,.0f} km2 of cropland "
                   f"({e['pct_crop']:.0f}%) lie in cells where SPI-3 is at or below -1 (static WorldPop {e['pop_year']} and WorldCover 2021 layers).")
    if "sm_z" in f:
        out.append(f"Root-zone soil-moisture anomaly (ERA5-Land, 28-100 cm){' in ' + f['sm_month'] if 'sm_month' in f else ''} is {f['sm_z']:+.2f} standard deviations.")
    if "vhi" in f:
        out.append(f"Vegetation Health Index{' in ' + f['vhi_month'] if 'vhi_month' in f else ''} is {f['vhi'][0]:.0f} ({f['vhi'][1].lower()}).")
    for name, verdict, slope, unit in f.get("trends", []):
        if "significant" in verdict and "no statistically" not in verdict:
            out.append(f"{name}: {verdict}; Sen's slope {slope:+.2f} {unit} per year over the analysed record (observed variability, not attribution).")
    sig_n = sum(1 for _, v, _, _ in f.get("trends", []) if "no statistically" in v)
    if f.get("trends") and sig_n:
        out.append(f"{sig_n} of {len(f['trends'])} tested series show no statistically significant trend over the analysed period.")
    for m in f.get("ml", []):
        if m["skill"] > 0:
            out.append(f"Validated {m['task']} model ({m['model']}, {m['lead']}-month lead) has out-of-sample skill {m['skill']:.2f} against climatology.")
        else:
            out.append(f"No validated {m['task']} model beat climatology at {m['lead']}-month lead (best skill {m['skill']:.2f}); no forecast is endorsed.")
    for q in f.get("qc_issues", []):
        out.append(f"Data-quality note: {q}")
    if not out:
        out.append("No computed results were available to summarise.")
    return out


def _tbl(df: pd.DataFrame, max_rows=40):
    d = df.copy()
    if d.index.name or not isinstance(d.index, pd.RangeIndex):
        d = d.reset_index()
    d = d.head(max_rows)
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            if np.isnan(v):
                return "–"
            return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.3g}"
        return str(v)
    return [list(map(str, d.columns))] + [[fmt(v) for v in row] for row in d.itertuples(index=False)], len(df) > max_rows


_GLYPHS = {"³": "3", "²": "2", "σ": "SD", "−": "-", "≥": ">=", "≤": "<=", "→": "->", "·": "-", "Φ": "Phi", "β": "beta", "μ": "mean"}


def _clean(x) -> str:
    x = str(x)
    for k, v in _GLYPHS.items():
        x = x.replace(k, v)
    return x


def build_pdf(title: str, subtitle: str, sections: list[dict], watermark: str | None = None, compress: bool = True) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether
    from PIL import Image as PILImage

    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13)
    small = ParagraphStyle("s", parent=ss["BodyText"], fontSize=7.5, leading=9.5, textColor=colors.HexColor("#555555"))
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.8 * cm, bottomMargin=1.6 * cm,
                            title=title, author="Lower Shire Climate Intelligence", pageCompression=1 if compress else 0)

    def deco(c, d):
        c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(colors.HexColor("#666666"))
        c.drawString(1.8 * cm, 0.9 * cm, f"{title} | generated {datetime.now():%Y-%m-%d %H:%M} | all figures computed from retrieved data")
        c.drawRightString(A4[0] - 1.8 * cm, 0.9 * cm, f"Page {d.page}")
        if watermark:
            c.setFont("Helvetica-Bold", 9); c.setFillColor(colors.HexColor("#b00020")); c.drawCentredString(A4[0] / 2, A4[1] - 1.1 * cm, watermark)
        c.restoreState()

    story = [Paragraph(escape(title), ss["Title"]), Paragraph(escape(subtitle), body), Spacer(1, 0.4 * cm)]
    for sec in sections:
        story.append(Paragraph(escape(sec["heading"]), ss["Heading2"]))
        for p in sec.get("paragraphs", []):
            story.append(Paragraph(escape(p), body)); story.append(Spacer(1, 0.12 * cm))
        for b in sec.get("bullets", []):
            story.append(Paragraph("• " + escape(b), body))
        for cap, df in sec.get("tables", []):
            data, cut = _tbl(df)
            cs = ParagraphStyle("c", parent=small, fontSize=7, leading=8.6, textColor=colors.black)
            hs = ParagraphStyle("h", parent=cs, fontName="Helvetica-Bold")
            wts = [max(min(max(len(str(r[j])) for r in data), 45), 6) for j in range(len(data[0]))]
            total = 17.4 * cm; widths = [max(total * w / sum(wts), 1.3 * cm) for w in wts]
            widths = [w * total / sum(widths) for w in widths]
            cells = [[Paragraph(escape(str(v)), hs if i == 0 else cs) for v in row] for i, row in enumerate(data)]
            t = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
            t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef4")),
                                   ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#bbbbbb")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                   ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
            story += [Spacer(1, 0.2 * cm), Paragraph("<b>" + escape(cap) + "</b>", small), t]
            if cut: story.append(Paragraph("Table truncated; download the CSV for the full data.", small))
        for cap, png in sec.get("images", []):
            w, h = PILImage.open(io.BytesIO(png)).size; width = 12.5 * cm
            story.append(KeepTogether([Spacer(1, 0.2 * cm), Image(io.BytesIO(png), width=width, height=width * h / w), Paragraph(escape(cap), small)]))
        story.append(Spacer(1, 0.3 * cm))
    doc.build(story, onFirstPage=deco, onLaterPages=deco)
    return buf.getvalue()
