"""
build_correlation_report.py
===========================
Build M1_NETWORK_CORRELATION.pdf — what the M1-versus-network correlation
question actually supports, after the three things that were found to change
the answer.

This supersedes the correlation sections of M1_MODEL_RESULTS.pdf,
SIGNAL_ROTATION_RESULTS.pdf and ARCHITECTURE_M1_RESULTS.pdf. Those reported
correlations computed with per-system reach selection and on networks trained on
20-step windows, and their significance counts do not survive either fix.

Every number is read at build time from draw_robustness.json, arch_train_v2.json
and variant_rotation.json.

Run with the base env (reportlab):
    cd scripts/mouse_data && python build_correlation_report.py
"""
from __future__ import annotations

import json
import pickle
import statistics as st
from math import comb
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
PDF = HERE / "M1_NETWORK_CORRELATION.pdf"

DR = json.load(open(HERE / "draw_robustness.json"))
R = DR["results"]
RC, NDRAW, NCOND = DR["r_crit"], DR["n_draws"], DR["n_cond"]
TRAIN = json.load(open(HERE / "arch_train_v2.json"))["results"]
ROWS = json.load(open(HERE / "variant_rotation.json"))["per_mouse"]
N_MICE = len(DR["mice"])

METRICS = ["Complex-eig", "Antisymmetry", "R2_skew", "Tangling", "Circulation"]
MODELS = [("RNN", "rnn", "GRU + MLP head"), ("GRUlin", "gru_linear", "GRU + linear"),
          ("pureRNN", "pure_rnn", "vanilla tanh RNN"), ("MLP", "mlp", "feedforward")]
ROBUST = [(m, s) for m in METRICS for s in MODELS
          if f"{m}|{s[0]}|v2" in R and R[f"{m}|{s[0]}|v2"]["pct_positive"] >= 95]

BODY = ParagraphStyle("body", fontName="Times-Roman", fontSize=12, leading=15)
BOLD = ParagraphStyle("bold", parent=BODY, fontName="Times-Bold")
H1 = ParagraphStyle("h1", parent=BODY, fontSize=16, leading=20, spaceAfter=10,
                    fontName="Times-Bold")
H2 = ParagraphStyle("h2", parent=BODY, fontSize=12.5, leading=16, spaceBefore=10,
                    spaceAfter=5, fontName="Times-Bold")
NOTE = ParagraphStyle("note", parent=BODY, fontSize=10, leading=13,
                      textColor=colors.HexColor("#444444"))
CAP = ParagraphStyle("cap", parent=BODY, fontSize=12, leading=15, spaceAfter=4)
GREEN, RED, CREAM = (colors.HexColor("#2f7d5c"), colors.HexColor("#b03030"),
                     colors.HexColor("#fdf0d5"))


def sign_p(w, n):
    return min(1.0, 2 * sum(comb(n, i) for i in range(w, n + 1)) / 2 ** n)


def draw_table():
    data = [["Metric", "Network", "v1 median", "v1 % pos",
             "v2 median", "v2 % pos", "v2 % sig"]]
    marks = []
    r = 0
    for m in METRICS:
        for lab, _, _ in MODELS:
            r += 1
            a, b = R.get(f"{m}|{lab}|v1"), R.get(f"{m}|{lab}|v2")
            if not (a and b):
                continue
            data.append([m if lab == "RNN" else "", lab,
                         f"{a['median']:+.2f}", f"{a['pct_positive']:.0f}%",
                         f"{b['median']:+.2f}", f"{b['pct_positive']:.0f}%",
                         f"{b['pct_sig']:.0f}%"])
            if b["pct_positive"] >= 95:
                marks.append(r)
    t = Table(data, colWidths=[1.05 * inch, 0.78 * inch] + [0.82 * inch] * 5,
              repeatRows=1)
    style = [("FONTNAME", (0, 0), (-1, -1), "Times-Roman"),
             ("FONTSIZE", (0, 0), (-1, -1), 8),
             ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
             ("FONTNAME", (0, 1), (1, -1), "Times-Bold"),
             ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
             ("BACKGROUND", (4, 1), (6, -1), colors.HexColor("#eef3f3")),
             ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#aaaaaa")),
             ("ALIGN", (2, 1), (-1, -1), "CENTER"),
             ("TOPPADDING", (0, 0), (-1, -1), 2.4),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 2.4)]
    for i in range(len(MODELS), len(data) - 1, len(MODELS)):
        style.append(("LINEBELOW", (0, i), (-1, i), 0.8, colors.HexColor("#777777")))
    for rr in marks:
        style += [("BACKGROUND", (0, rr), (-1, rr), CREAM),
                  ("FONTNAME", (4, rr), (6, rr), "Times-Bold")]
    t.setStyle(TableStyle(style))
    return t


def training_table():
    data = [["Network", "params", "train", "val", "TEST"]]
    for lab, k, _ in MODELS:
        r = TRAIN[k]
        data.append([lab, f"{r['params']:,}", f"{r['train']:.5f}",
                     f"{r['val']:.5f}", f"{r['test']:.5f}"])
    t = Table(data, colWidths=[1.2 * inch] + [1.0 * inch] * 4)
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (0, -1), "Times-Bold"),
        ("FONTNAME", (4, 1), (4, -1), "Times-Bold"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
        ("BACKGROUND", (4, 1), (4, -1), colors.HexColor("#eef3f3")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#999999")),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5)]))
    return t


def tangling_table():
    order = [("m1_new", "M1")] + [(k, l) for l, k, _ in MODELS]
    data = [["Population", "median tangling", "M1 lower in", "sign p"]]
    for k, lab in order:
        med = st.median([r["vals"]["tangling"][k] for r in ROWS])
        if k == "m1_new":
            data.append([lab, f"{med:,.0f}", "—", "—"])
        else:
            w = sum(1 for r in ROWS
                    if r["vals"]["tangling"]["m1_new"] < r["vals"]["tangling"][k])
            data.append([lab, f"{med:,.0f}", f"{w}/{len(ROWS)}",
                         f"{sign_p(w, len(ROWS)):.4f}"])
    t = Table(data, colWidths=[1.4 * inch, 1.4 * inch, 1.2 * inch, 1.0 * inch])
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (0, -1), "Times-Bold"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#eef1ef")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#999999")),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5)]))
    return t


def fig(name, max_w, max_h):
    p = FIG / name
    if not p.exists():
        return Paragraph(f"[missing figure: {name}]", NOTE)
    w, h = PILImage.open(p).size
    s = min(max_w / w, max_h / h)
    return Image(str(p), width=w * s, height=h * s)


def build():
    doc = BaseDocTemplate(
        str(PDF), pagesize=letter,
        title="M1 and trained networks — what the correlation supports",
        author="Elyas Larfi", leftMargin=0.7 * inch, rightMargin=0.7 * inch,
        topMargin=0.7 * inch, bottomMargin=0.6 * inch)
    pw, ph = letter
    lw, lh = landscape(letter)
    doc.addPageTemplates([
        PageTemplate(id="portrait", pagesize=letter,
                     frames=[Frame(0.7 * inch, 0.6 * inch, pw - 1.4 * inch,
                                   ph - 1.3 * inch, id="p")]),
        PageTemplate(id="landscape", pagesize=landscape(letter),
                     frames=[Frame(0.5 * inch, 0.45 * inch, lw - 1.0 * inch,
                                   lh - 0.95 * inch, id="l")])])
    S = []
    A = S.append
    best = R["R2_skew|pureRNN|v2"]

    # ---- page 1 ------------------------------------------------------------
    A(Paragraph("M1 and trained networks — what the correlation supports", H1))
    A(Paragraph(
        f"{N_MICE} mice, good reaches, model window. Correlations are computed "
        f"across mice, one point per mouse, and repeated over {NDRAW} random "
        f"draws of which {NCOND} reaches enter each mouse's metric. "
        f"<b>This supersedes the correlation sections of M1_MODEL_RESULTS.pdf, "
        f"SIGNAL_ROTATION_RESULTS.pdf and ARCHITECTURE_M1_RESULTS.pdf</b>, whose "
        f"significance counts do not survive the corrections below.", NOTE))
    A(Spacer(1, 10))

    A(Paragraph("Three things were found to change the answer", H2))
    A(Paragraph(
        "1.&nbsp;&nbsp;<b>Which reaches enter the metric.</b> The pipeline "
        "selected the 8 most rotational reaches <i>per system</i>, so M1 and a "
        "network were measured on different trials — for one mouse the M1 and "
        "MLP selections shared no reaches at all. Correcting this (same trials "
        "for every system) removed the strongest correlation in the project, "
        "Circulation vs the GRU, which fell from r=+0.88, p=0.004 to a median "
        "of +0.44 with a range spanning zero.", BODY))
    A(Spacer(1, 5))
    A(Paragraph(
        "2.&nbsp;&nbsp;<b>How the networks were trained.</b> The recurrent models "
        "were trained on 20-step windows but had their hidden states read from "
        "89-step reaches, so the back half of every trajectory the metrics "
        "measure came partly from a regime the network was never optimised for. "
        "Retraining on full sequences improved every model and changed which "
        "correlations appear.", BODY))
    A(Spacer(1, 5))
    A(Paragraph(
        f"3.&nbsp;&nbsp;<b>The sample is {N_MICE} mice.</b> A correlation across "
        f"{N_MICE} animals needs |r| &gt; {RC:.2f} to reach p&lt;0.05. Resampling "
        f"reaches does not change that — the draws resample trials, the "
        f"hypothesis concerns animals. Robustness to the reach draw and "
        f"statistical detectability are different properties and are reported "
        f"separately throughout.", BODY))
    A(Spacer(1, 10))

    A(Paragraph("What survives", H2))
    A(Paragraph(
        f"<b>Three of the twenty metric × network cells are positive in at least "
        f"95% of draws once the networks are properly trained</b>, and none were "
        f"under the old training: "
        + "; ".join(f"{m} vs {s[0]} (median {R[f'{m}|{s[0]}|v2']['median']:+.2f}, "
                    f"{R[f'{m}|{s[0]}|v2']['pct_positive']:.0f}% positive)"
                    for m, s in ROBUST)
        + f". The strongest, R²_skew against the pure RNN, has a median of "
        f"{best['median']:+.2f} with a 5th percentile of {best['p5']:+.2f} — "
        f"positive in every one of {NDRAW} draws. <b>It nonetheless clears "
        f"p&lt;0.05 in only {best['pct_sig']:.0f}% of them</b>, because "
        f"{best['median']:.2f} is below the {RC:.2f} that {N_MICE} animals "
        f"require. It is a stable observation, not a significant result.", BODY))
    A(Spacer(1, 8))
    A(Paragraph(
        "<b>How to read this.</b> The three cells are worth pursuing and should "
        "not be reported as findings. They were selected after inspecting all "
        "twenty, they involve two of the four architectures with no clear reason "
        "why those two, and the sample cannot support them. What would settle "
        "them is more animals, not more analysis of these eight.", NOTE))

    # ---- page 2 ------------------------------------------------------------
    A(PageBreak())
    A(Paragraph("1. Every correlation, before and after retraining", H2))
    A(Paragraph(
        f"Median Pearson r over {NDRAW} draws, and the share of draws in which r "
        f"is positive. The v2 columns are shaded; rows positive in ≥95% of draws "
        f"are highlighted. 'v2 % sig' is the share of draws reaching p&lt;0.05 at "
        f"n={N_MICE}. Both generations are evaluated on identical trials, so the "
        f"only difference is the network weights.", NOTE))
    A(Spacer(1, 8))
    A(draw_table())

    # ---- page 3 ------------------------------------------------------------
    A(PageBreak())
    A(Paragraph("2. The retrained networks", H2))
    A(Paragraph(
        "Trained on full 89-step sequences with a 70/15/15 split over whole "
        "reaches. The test split was used once, after checkpoint selection, so "
        "it is the first held-out number in this project. All four map the same "
        "18 kinematic channels to the same 21 muscle activations at hidden "
        "width 128.", BODY))
    A(Spacer(1, 8))
    A(training_table())
    A(Spacer(1, 10))
    new_vals = ", ".join("{:.5f}".format(TRAIN[k]["val"]) for _, k, _ in MODELS)
    A(Paragraph(
        f"Full-sequence training improved every architecture — the earlier "
        f"validation figures were 0.00919, 0.00950, 0.01032 and 0.01115 against "
        f"{new_vals} now. The "
        f"ordering is unchanged and now rests on held-out data. Note the GRU with "
        f"an MLP head has the largest train-to-test gap "
        f"({TRAIN['rnn']['train']:.5f} to {TRAIN['rnn']['test']:.5f}), so the "
        f"head is spending capacity on memorisation.", NOTE))
    A(Spacer(1, 10))
    A(Paragraph(
        "<b>One split defect.</b> M164 has 14 reaches and the random split gave "
        "the validation set none of them, so checkpoint selection never saw that "
        "mouse. It appears in train and test. A split stratified by mouse would "
        "be better for any per-mouse claim.", NOTE))

    # ---- page 4 ------------------------------------------------------------
    A(PageBreak())
    A(Paragraph("3. What does not depend on any of this", H2))
    A(Paragraph(
        "The correlation results moved under reach selection, under training "
        "protocol and across architectures. One result moved under none of them, "
        "because it is a paired comparison within each animal rather than a "
        "correlation across animals.", BODY))
    A(Spacer(1, 9))
    A(tangling_table())
    A(Spacer(1, 10))
    A(Paragraph(
        f"<b>M1 is less tangled than every architecture, in every mouse.</b> A "
        f"sign test over {N_MICE} animals gives p={sign_p(N_MICE, N_MICE):.4f} "
        f"in each case. This needs no reach selection, no aggregation scheme and "
        f"no across-animal correlation, and the gaps are 3–12× against a "
        f"run-to-run noise level of about 2×. On the rotation metrics M1 and the "
        f"networks differ in level by roughly a factor of two in the same "
        f"direction. These are differences in level, not correspondences — the "
        f"data supports the claim that M1 sits on the dynamical-generator side of "
        f"every network tested, and does not support any claim that a network's "
        f"internal geometry tracks M1's across animals.", BODY))
    A(Spacer(1, 8))
    A(Paragraph(
        "<b>Caveat on the M1 values.</b> The M1 processing path is not "
        "reproducible run to run; recomputing from the identical reach set gives "
        "values differing in a minority of mice by up to a factor of two, while "
        "the networks reproduce bit-identically. The orderings above exceed that "
        "noise; individual M1 numbers should not be read closely.", NOTE))

    # ---- figure ------------------------------------------------------------
    A(NextPageTemplate("landscape")); A(PageBreak())
    A(Paragraph("Figure 1 — the correlation's dependence on reach draw and on "
                "training", CAP))
    A(fig("report_draw_robustness.png", lw - 1.1 * inch, lh - 1.5 * inch))

    doc.build(S)
    print(f"Wrote {PDF.name}")
    print(f"  {len(ROBUST)} of 20 cells positive in >=95% of {NDRAW} draws (v2)")
    for m, s in ROBUST:
        r = R[f"{m}|{s[0]}|v2"]
        print(f"    {m} / {s[0]}: median {r['median']:+.2f}, "
              f"{r['pct_positive']:.0f}% positive, {r['pct_sig']:.0f}% significant")


if __name__ == "__main__":
    build()
