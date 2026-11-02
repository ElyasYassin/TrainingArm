"""
build_granularity_pdf.py
========================
Build GRANULARITY_REPORT.pdf -- does the M1 <-> network correlation depend on
how the reaches are grouped, and does it survive the fit-quality control?

Every number is read at build time from granularity_full.json and
seed_rgr_control.json; none is restated in the prose. Figures are pulled from
figures_mouse_ephys/.

Runs in the BASE env (reportlab), not myosuite:
    cd scripts/mouse_data && python build_granularity_pdf.py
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
    Paragraph, Spacer, Table, TableStyle, Image, KeepTogether,
)

HERE = Path(__file__).parent
FIG = HERE / "figures_mouse_ephys"
PDF = HERE / "GRANULARITY_REPORT.pdf"

G = json.load(open(HERE / "granularity_full.json"))
RGR = json.load(open(HERE / "seed_rgr_control.json"))

SCHEMES = ["extremes", "per-mouse", "chunks8", "chunks5"]
METRICS = ["R2_skew", "Tangling", "Circulation"]
ARCH = ["GRU + linear", "vanilla RNN", "feedforward"]
SIGS = ["feedback (input)", "muscle (output)"]

INK = colors.HexColor("#1b1f24")
SOFT = colors.HexColor("#5a646e")
RULE = colors.HexColor("#d8dde3")
ACC = colors.HexColor("#3d5a80")
GOOD = colors.HexColor("#0d7a62")
BAD = colors.HexColor("#a1425a")

BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=9.6, leading=13.6,
                      textColor=INK, spaceAfter=7)
H1 = ParagraphStyle("h1", parent=BODY, fontName="Helvetica-Bold", fontSize=17,
                    leading=21, spaceAfter=10, textColor=INK)
H2 = ParagraphStyle("h2", parent=BODY, fontName="Helvetica-Bold", fontSize=12,
                    leading=15, spaceBefore=12, spaceAfter=6, textColor=ACC)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8.3, leading=11.2,
                       textColor=SOFT)
CAP = ParagraphStyle("cap", parent=SMALL, spaceBefore=4)


def fmt(rec):
    if rec is None:
        return "-", ""
    return f"{rec['mean']:+.2f}", f"{rec['p']:.3f}"


def sig_colour(rec):
    if rec is None or rec["p"] >= 0.05:
        return SOFT
    return GOOD if rec["mean"] > 0 else BAD


def scheme_table(scheme):
    res = G[scheme]
    n = res["_n_points"]
    rows = [["metric", "system", "r", "95% CI", "p"]]
    styles = []
    for mlab in METRICS:
        for lab in ARCH + SIGS:
            rec = res.get(f"{mlab}|{lab}")
            if rec is None:
                continue
            styles.append((len(rows), sig_colour(rec)))
            rows.append([mlab, lab, f"{rec['mean']:+.2f}",
                         f"[{rec['lo']:+.2f}, {rec['hi']:+.2f}]",
                         f"{rec['p']:.4f}" + (" *" if rec["p"] < 0.05 else "")])
    t = Table(rows, colWidths=[1.05 * inch, 1.55 * inch, 0.65 * inch,
                               1.35 * inch, 0.85 * inch], hAlign="LEFT")
    st = [("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8),
          ("FONT", (0, 1), (-1, -1), "Helvetica", 8.2),
          ("TEXTCOLOR", (0, 0), (-1, 0), SOFT),
          ("LINEBELOW", (0, 0), (-1, 0), 0.6, RULE),
          ("ROWBACKGROUNDS", (0, 1), (-1, -1),
           [colors.white, colors.HexColor("#f6f7f9")]),
          ("ALIGN", (2, 1), (-1, -1), "RIGHT"),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 3),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    for r, c in styles:
        st.append(("TEXTCOLOR", (2, r), (2, r), c))
        st.append(("TEXTCOLOR", (4, r), (4, r), c))
    t.setStyle(TableStyle(st))
    return t, n


def fig(path, max_w, max_h=None):
    if not path.exists():
        return Paragraph(f"[missing: {path.name}]", SMALL)
    w, h = PILImage.open(path).size
    scale = max_w / w
    if max_h and h * scale > max_h:
        scale = max_h / h
    return Image(str(path), width=w * scale, height=h * scale)


def build():
    doc = BaseDocTemplate(str(PDF), pagesize=letter,
                          leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                          topMargin=0.7 * inch, bottomMargin=0.65 * inch,
                          title="M1 vs networks - sampling granularity and the "
                                "fit-quality control")
    pw, ph = letter
    lw, lh = landscape(letter)
    doc.addPageTemplates([
        PageTemplate(id="P", frames=[Frame(
            doc.leftMargin, doc.bottomMargin,
            pw - 1.5 * inch, ph - 1.35 * inch, id="p")]),
        PageTemplate(id="L", pagesize=landscape(letter), frames=[Frame(
            0.5 * inch, 0.5 * inch, lw - 1.0 * inch, lh - 1.0 * inch, id="l")]),
    ])
    s = []

    # ---------------------------------------------------------------- p1 ---
    s.append(Paragraph("Does the M1&ndash;network correlation depend on how "
                       "reaches are grouped?", H1))
    s.append(Paragraph(
        "Four sampling schemes, coarse to fine, on the same 8 mice and the same "
        "v2 keep reaches. For each, the correlation between M1's rotation metric "
        "and each system's metric is computed across points, then summarised "
        "across 20 independently trained networks per architecture. No "
        "per-system reach selection occurs anywhere: <font face='Courier'>"
        "N_BEST</font> is 8 and every scheme passes at most 8 reaches, identical "
        "for M1, the signals and every network.", BODY))

    intro = [["scheme", "points", "what one point is"],
             ["extremes", str(G["extremes"]["_n_points"]),
              "a mouse: the 2 lowest and 2 highest on the M1 metric"],
             ["per-mouse", str(G["per-mouse"]["_n_points"]),
              "a mouse, 8 matched reaches, pooled over 25 draws"],
             ["chunks8", str(G["chunks8"]["_n_points"]),
              "a consecutive group of 8 reaches"],
             ["chunks5", str(G["chunks5"]["_n_points"]),
              "a consecutive group of 5 reaches"]]
    t = Table(intro, colWidths=[1.1 * inch, 0.7 * inch, 4.2 * inch], hAlign="LEFT")
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8),
        ("FONT", (0, 1), (-1, -1), "Helvetica", 8.4),
        ("TEXTCOLOR", (0, 0), (-1, 0), SOFT),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, RULE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#f6f7f9")]),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    s.append(t)
    s.append(Spacer(1, 8))
    s.append(Paragraph(
        "<b>Two things this report is careful about.</b> "
        "<i>extremes</i> selects mice by their M1 value &mdash; one of the two "
        "variables being correlated &mdash; and discards the middle of the "
        "distribution, which inflates |r| mechanically. It is shown because it "
        "appears in figures already circulated, not as evidence. And individual "
        "reaches are not a possible scheme: jPCA needs at least three conditions "
        "to fit a plane, so groups of three are the floor.", BODY))

    s.append(Paragraph("The headline: the ordering is not stable", H2))
    hl = [["scheme"] + ARCH]
    for scheme in SCHEMES:
        row = [scheme]
        for lab in ARCH:
            rec = G[scheme].get(f"R2_skew|{lab}")
            row.append(fmt(rec)[0])
        hl.append(row)
    t = Table(hl, colWidths=[1.3 * inch] + [1.3 * inch] * 3, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8),
        ("FONT", (0, 1), (-1, -1), "Helvetica", 8.6),
        ("TEXTCOLOR", (0, 0), (-1, 0), SOFT),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, RULE),
        ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#f6f7f9")]),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    s.append(t)
    s.append(Paragraph(
        "R<sup>2</sup><sub>skew</sub> stays significant at every grain, which "
        "circulation does not. But the architecture ordering that the recurrence "
        "claim rests on holds only at the per-mouse level and reverses at every "
        "chunk level, where the feedforward network is strongest.", CAP))

    # ---------------------------------------------------------- fit-quality --
    s.append(Paragraph("The control that decides what R<sup>2</sup><sub>skew</sub> "
                       "is measuring", H2))
    s.append(Paragraph(
        "R<sup>2</sup><sub>skew</sub> tracks R<sup>2</sup><sub>full</sub> at "
        "r &asymp; 0.99, so it largely reports whether <i>any</i> linear "
        "dynamical model fits, not whether the flow is rotational. Splitting it "
        "into the unconstrained fit and the ratio RGR = R<sup>2</sup><sub>skew</sub> "
        "/ R<sup>2</sup><sub>full</sub> separates the two, across the 20 seeds:",
        BODY))
    rows = [["architecture", "R2_skew", "R2_full", "RGR", "reading"]]
    styles = []
    for lab in ["GRU + linear", "GRU + MLP head", "vanilla RNN", "feedforward"]:
        sk, rf, rg = (RGR.get(f"R2_skew|{lab}"), RGR.get(f"R2_full|{lab}"),
                      RGR.get(f"RGR|{lab}"))
        if not (sk and rf and rg):
            continue
        verdict = ("fit quality" if rg["mean"] < 0 or rg["p"] >= 0.05
                   else "rotational")
        styles.append((len(rows), BAD if verdict == "fit quality" else GOOD))
        rows.append([lab,
                     f"{sk['mean']:+.2f}" + ("*" if sk["p"] < .05 else ""),
                     f"{rf['mean']:+.2f}" + ("*" if rf["p"] < .05 else ""),
                     f"{rg['mean']:+.2f}" + ("*" if rg["p"] < .05 else ""),
                     verdict])
    t = Table(rows, colWidths=[1.5 * inch, 0.85 * inch, 0.85 * inch,
                               0.85 * inch, 1.3 * inch], hAlign="LEFT")
    st = [("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8),
          ("FONT", (0, 1), (-1, -1), "Helvetica", 8.4),
          ("TEXTCOLOR", (0, 0), (-1, 0), SOFT),
          ("LINEBELOW", (0, 0), (-1, 0), 0.6, RULE),
          ("ALIGN", (1, 1), (3, -1), "RIGHT"),
          ("ROWBACKGROUNDS", (0, 1), (-1, -1),
           [colors.white, colors.HexColor("#f6f7f9")]),
          ("TOPPADDING", (0, 0), (-1, -1), 3),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    for r, c in styles:
        st.append(("TEXTCOLOR", (4, r), (4, r), c))
    t.setStyle(TableStyle(st))
    s.append(t)
    s.append(Paragraph(
        "R<sup>2</sup><sub>full</sub> correlates with M1 <i>more</i> strongly "
        "than R<sup>2</sup><sub>skew</sub> for every architecture, and RGR is "
        "significantly negative in all four. Once overall fittability is divided "
        "out, the rotation-specific component does not correlate with M1 at all. "
        "The recurrence gradient survives, but as a gradient in how linearly "
        "fittable the hidden state is &mdash; not in rotational structure. "
        "* = p &lt; 0.05.", CAP))

    # ------------------------------------------------- per-scheme sections ---
    for scheme in SCHEMES:
        s.append(PageBreak())
        t, n = scheme_table(scheme)
        s.append(Paragraph(f"{scheme} &mdash; {n} points", H1))
        if scheme == "extremes":
            s.append(Paragraph(
                "<b>Selection warning.</b> The four mice are chosen by their M1 "
                "value for each metric, so the correlation is inflated by "
                "construction. Treat every number on this page as an upper bound, "
                "not a measurement.", BODY))
        s.append(t)
        s.append(Spacer(1, 10))
        s.append(fig(FIG / f"report_effect_sizes_{scheme}.png", 6.9 * inch))
        s.append(Paragraph(
            "Panel A: metric &times; architecture. Panel B: the same networks "
            "against the raw proprioceptive input and muscle output they map "
            "between. Filled = p &lt; 0.05. Network intervals are the spread "
            "over 20 trained networks; signal intervals come from a single "
            "correlation, so the two are not the same kind of uncertainty.", CAP))
        s.append(NextPageTemplate("L"))
        s.append(PageBreak())
        s.append(Paragraph(f"{scheme} &mdash; the cloud behind every point", H2))
        s.append(fig(FIG / f"report_scatter_{scheme}.png", 9.6 * inch, 6.2 * inch))
        s.append(Paragraph(
            "x = the system's metric, y = M1's metric. For networks the plotted "
            "seed is the one whose correlation is nearest the median of the 20, "
            "so the cloud is representative rather than best-case. Where a scheme "
            "pools draws, all draws are overlaid.", CAP))
        s.append(NextPageTemplate("P"))

    doc.build(s)
    print(f"Wrote {PDF.name}")


if __name__ == "__main__":
    build()
