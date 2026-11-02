"""
build_results_pdf.py
====================
Build Results_Mouse_MLP_RNN_aligned.pdf in the layout of the original
Results_Mouse_MLP_RNN.pdf (Times 12 pt; one "X vs Y" table per pair, metrics as
rows and data-point schemes as columns, significant cells bold with a star;
then one full page per correlation grid).

Extends the original with the reach-quality and M1-alignment dimensions:
    tables   all reaches / good reaches, M1 aligned to the model window
    delta    M1<->model, true-reach window vs model window
    figures  the two headline panels + all 10 correlation grids

Reads report_summary_qc.json (M1 on the true reach) and
report_summary_aligned.json (M1 on the model window).

Run with the base env (needs reportlab, not myosuite):
    cd scripts/mouse_data && python build_results_pdf.py
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageTemplate, NextPageTemplate, PageBreak,
    Paragraph, Spacer, Table, TableStyle, Image,
)

HERE = Path(__file__).parent
FIG = HERE / "figures_mouse_ephys"
PDF = HERE / "Results_Mouse_MLP_RNN_aligned.pdf"

SCHEMES = [("all8", "All 8 mice"), ("no_outlier", "Outlier dropped"),
           ("extremes", "Extreme mice"), ("chunks10", "Per-chunk (K=10)"),
           ("chunks5", "Per-chunk (K=5)")]
METRICS = ["Complex-eig", "Antisymmetry", "R2_skew", "Tangling", "Circulation"]
PAIRS = [("MLP-M1", "MLP vs M1"), ("RNN-M1", "RNN vs M1"), ("RNN-MLP", "RNN vs MLP")]

BODY = ParagraphStyle("body", fontName="Times-Roman", fontSize=12, leading=15)
BOLD = ParagraphStyle("bold", parent=BODY, fontName="Times-Bold")
H1 = ParagraphStyle("h1", parent=BODY, fontSize=15, leading=19, spaceAfter=10,
                    fontName="Times-Bold")
H2 = ParagraphStyle("h2", parent=BODY, fontSize=12.5, leading=16, spaceBefore=8,
                    spaceAfter=5, fontName="Times-Bold")
NOTE = ParagraphStyle("note", parent=BODY, fontSize=10, leading=13,
                      textColor=colors.HexColor("#444444"))
CAP = ParagraphStyle("cap", parent=BODY, fontSize=12, leading=15, spaceAfter=4)


def load(name):
    d = json.load(open(HERE / name))["summary"]
    return {(s["variant"], s["scheme"], s["metric"], s["pair"]): s for s in d}


ALIGNED = load("report_summary_aligned.json")   # M1 on the model window
TRUE = load("report_summary_qc.json")           # M1 on the true reach


def cell(entry):
    if entry is None:
        return "", False
    sig = entry["p"] < 0.05
    return f"{entry['r']:+.2f}{'*' if sig else ''}p={entry['p']:.3f}", sig


def pair_table(idx, variant, pair_key, colw=None):
    """One 'X vs Y' table: metrics down, schemes across."""
    head = [""] + [lab for _, lab in SCHEMES]
    data, bold_cells = [head], []
    for i, m in enumerate(METRICS, start=1):
        row = [m]
        for j, (sk, _) in enumerate(SCHEMES, start=1):
            txt, sig = cell(idx.get((variant, sk, m, pair_key)))
            row.append(txt)
            if sig:
                bold_cells.append((j, i))
        data.append(row)
    t = Table(data, colWidths=colw or ([1.15 * inch] + [1.06 * inch] * len(SCHEMES)))
    style = [
        ("FONTNAME", (0, 0), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.6),
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (0, -1), "Times-Bold"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#999999")),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]
    for c, r in bold_cells:
        style += [("FONTNAME", (c, r), (c, r), "Times-Bold"),
                  ("BACKGROUND", (c, r), (c, r), colors.HexColor("#fdf0d5"))]
    t.setStyle(TableStyle(style))
    return t


def delta_table(variant):
    """M1<->model only: true-reach window vs model window, side by side."""
    head = ["", ""] + [lab for _, lab in SCHEMES]
    data, bolds = [head], []
    r = 0
    for pair_key, pair_lab in PAIRS[:2]:
        for m in METRICS:
            for tag, idx in (("true reach", TRUE), ("model win.", ALIGNED)):
                r += 1
                row = [f"{pair_lab.replace(' vs ', '↔')}  {m}" if tag == "true reach" else "", tag]
                for j, (sk, _) in enumerate(SCHEMES, start=2):
                    txt, sig = cell(idx.get((variant, sk, m, pair_key)))
                    row.append(txt)
                    if sig:
                        bolds.append((j, r))
                data.append(row)
    t = Table(data, colWidths=[1.5 * inch, 0.72 * inch] + [0.93 * inch] * len(SCHEMES),
              repeatRows=1)
    style = [
        ("FONTNAME", (0, 0), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.4),
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (0, -1), "Times-Bold"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#aaaaaa")),
        ("ALIGN", (2, 1), (-1, -1), "CENTER"),
        ("ALIGN", (1, 1), (1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
    ]
    # shade every "model window" row and rule off each metric block
    for i in range(1, len(data)):
        if i % 2 == 0:
            style.append(("BACKGROUND", (1, i), (-1, i), colors.HexColor("#d6e6f7")))
            style.append(("LINEBELOW", (0, i), (-1, i), 0.9, colors.HexColor("#666666")))
    for c, rr in bolds:
        style += [("FONTNAME", (c, rr), (c, rr), "Times-Bold"),
                  ("TEXTCOLOR", (c, rr), (c, rr), colors.HexColor("#b03030"))]
    t.setStyle(TableStyle(style))
    return t


def fig(name, max_w, max_h):
    p = FIG / name
    if not p.exists():
        return Paragraph(f"[missing figure: {name}]", NOTE)
    w, h = PILImage.open(p).size
    s = min(max_w / w, max_h / h)
    return Image(str(p), width=w * s, height=h * s)


def build():
    doc = BaseDocTemplate(str(PDF), pagesize=letter,
                          title="Results — Mouse MLP/RNN vs M1, alignment-corrected",
                          author="Elyas Larfi",
                          leftMargin=0.7 * inch, rightMargin=0.7 * inch,
                          topMargin=0.7 * inch, bottomMargin=0.6 * inch)
    pw, ph = letter
    lw, lh = landscape(letter)
    fp = Frame(0.7 * inch, 0.6 * inch, pw - 1.4 * inch, ph - 1.3 * inch, id="p")
    fl = Frame(0.5 * inch, 0.45 * inch, lw - 1.0 * inch, lh - 0.95 * inch, id="l")
    doc.addPageTemplates([
        PageTemplate(id="portrait", frames=[fp], pagesize=letter),
        PageTemplate(id="landscape", frames=[fl], pagesize=landscape(letter)),
    ])

    S = []
    A = S.append

    # ---- page 1: aligned, all reaches -------------------------------------
    A(Paragraph("Rotation-metric correlations — MLP / RNN / M1", H1))
    A(Paragraph(
        "M1 windowed to the interval the model input actually covers "
        "[reach onset, onset + 1/3 s]. Cells are Pearson r with p; "
        "<b>bold and starred</b> = p &lt; 0.05. Metrics down, data-point schemes across.", NOTE))
    A(Spacer(1, 12))
    A(Paragraph("Table 1 — All reaches (409 reaches, 8 mice)", H2))
    for pk, plab in PAIRS:
        A(Paragraph(plab, BOLD))
        A(Spacer(1, 3))
        A(pair_table(ALIGNED, "all", pk))
        A(Spacer(1, 11))

    # ---- page 2: aligned, good reaches -------------------------------------
    A(PageBreak())
    A(Paragraph("Table 2 — Good reaches only (185 reaches, useData == 1)", H2))
    A(Paragraph(
        "Same analysis restricted to the manually screened reaches in "
        "reachQuality.xlsx.", NOTE))
    A(Spacer(1, 10))
    for pk, plab in PAIRS:
        A(Paragraph(plab, BOLD))
        A(Spacer(1, 3))
        A(pair_table(ALIGNED, "keep", pk))
        A(Spacer(1, 11))

    # ---- page 3: effect of the alignment fix -------------------------------
    A(PageBreak())
    A(Paragraph("Table 3 — Effect of the M1 alignment fix", H2))
    A(Paragraph(
        "M1↔model only. Each metric is shown twice: M1 windowed to the true reach "
        "[reachInit, reachEnd] (white) and to the model window [onset, onset+1/3 s] "
        "(blue). Red = p &lt; 0.05. The model side is unchanged throughout, so every "
        "difference is the M1 window alone — except the <i>Extreme mice</i> column, "
        "which selects its 4 mice by M1 value and therefore also changes membership.", NOTE))
    A(Spacer(1, 9))
    A(Paragraph("All reaches", BOLD))
    A(Spacer(1, 3))
    A(delta_table("all"))
    A(PageBreak())
    A(Paragraph("Table 3 (cont.) — Good reaches (useData == 1)", H2))
    A(Spacer(1, 6))
    A(delta_table("keep"))
    A(Spacer(1, 12))
    A(Paragraph(
        "<b>Significant tests.</b> M1↔model: 8/50 → 4/50 (all reaches), "
        "0/50 → 4/50 (good reaches). RNN↔MLP: 11/25 and 13/25, unchanged. "
        "34 of 150 tests change sign, 28 of them negative→positive.", BODY))

    # ---- landscape summary figures -----------------------------------------
    A(NextPageTemplate("landscape")); A(PageBreak())
    A(Paragraph("Summary — effect of the alignment fix (good reaches)", CAP))
    A(fig("report_alignment_summary.png", lw - 1.1 * inch, lh - 1.35 * inch))
    A(PageBreak())
    A(Paragraph("M1's own rotation metrics: true-reach window vs model window", CAP))
    A(fig("report_alignment_m1_shift.png", lw - 1.1 * inch, lh - 1.35 * inch))
    A(PageBreak())
    A(Paragraph("Every correlation, before vs after the alignment fix", CAP))
    A(fig("report_aligned_delta.png", lw - 1.1 * inch, lh - 1.35 * inch))

    # ---- portrait figure pages, matching the original document -------------
    A(NextPageTemplate("portrait")); A(PageBreak())
    captions = {"all8": "All 8 mice (one point per mouse)",
                "no_outlier": "With dropped outlier:",
                "extremes": "2 extremes:",
                "chunks10": "Per chunk (K = 10):",
                "chunks5": "Per chunk (K = 5):"}
    for variant, vlab in (("all", "All reaches"), ("keep", "Good reaches (useData == 1)")):
        for i, (sk, _) in enumerate(SCHEMES):
            A(Paragraph(f"{vlab} — {captions[sk]}", CAP))
            A(fig(f"report_aligned_{sk}_{variant}.png",
                  pw - 1.5 * inch, ph - 1.6 * inch))
            if not (variant == "keep" and i == len(SCHEMES) - 1):
                A(PageBreak())

    doc.build(S)
    print(f"Wrote {PDF}")


if __name__ == "__main__":
    build()
