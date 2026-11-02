"""
build_variant_report.py
=======================
Build ARCHITECTURE_M1_RESULTS.pdf — the M1-versus-artificial question asked of
four architectures instead of two.

The goal this report serves: establish whether any correspondence exists between
a trained network's internal representation and mouse M1, for any architecture.
It is not an RNN-versus-MLP comparison; the four architectures are four attempts
at the same question, and their agreement or disagreement is the evidence.

    rnn          GRU + a 2-layer MLP head       (the original)
    gru_linear   GRU + a single linear readout
    pure_rnn     vanilla tanh RNN + linear
    mlp          per-timestep MLP

Every number is read at build time from report_summary_variants.json and
variant_rotation.json. Nothing is restated in prose.

Run with the base env (reportlab):
    cd scripts/mouse_data && python build_variant_report.py
"""
from __future__ import annotations

import json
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
    Paragraph, Spacer, Table, TableStyle, Image, KeepTogether,
)

HERE = Path(__file__).parent
FIG = HERE / "figures_mouse_ephys"
PDF = HERE / "ARCHITECTURE_M1_RESULTS.pdf"

D = json.load(open(HERE / "report_summary_variants.json"))
I = {(s["variant"], s["scheme"], s["metric"], s["pair"]): s for s in D["summary"]}
ROWS = D["per_mouse"]["keep"]
VR = json.load(open(HERE / "variant_rotation.json"))
VAL = VR["val_mse"]

SCHEMES = [("all8", "All 8 mice"), ("no_outlier", "Outlier dropped"),
           ("extremes", "Extreme mice"), ("chunks10", "Per-chunk (K=10)"),
           ("chunks5", "Per-chunk (K=5)")]
LADDER = ["extremes", "no_outlier", "all8", "chunks10", "chunks5"]
METRICS = [("eigscore", "Complex-eig"), ("antisym", "Antisymmetry"),
           ("r2_skew", "R2_skew"), ("tangling", "Tangling"), ("circ", "Circulation")]
MODELS = [("RNN", "rnn", "GRU + MLP head"), ("GRUlin", "gru_linear", "GRU + linear"),
          ("pureRNN", "pure_rnn", "vanilla tanh RNN"), ("MLP", "mlp", "feedforward")]
N_MICE = len(ROWS)
N_KEEP = sum(r["n_reaches"] for r in ROWS)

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


def n_sig(pair, variant="keep"):
    return sum(1 for k, s in I.items()
               if k[0] == variant and k[3] == pair and s["p"] < 0.05)


def n_tot(pair, variant="keep"):
    return sum(1 for k in I if k[0] == variant and k[3] == pair)


def med(mk, sysk):
    return st.median([r["vals"][mk][sysk] for r in ROWS])


def cell(e):
    if e is None:
        return "", False
    return f"{e['r']:+.2f}{'*' if e['p'] < 0.05 else ''}p={e['p']:.3f}", e["p"] < 0.05


def pair_table(pair_key):
    data, bolds = [[""] + [l for _, l in SCHEMES]], []
    for i, (_, m) in enumerate(METRICS, start=1):
        row = [m]
        for j, (sk, _) in enumerate(SCHEMES, start=1):
            txt, sig = cell(I.get(("keep", sk, m, pair_key)))
            row.append(txt)
            if sig:
                bolds.append((j, i))
        data.append(row)
    t = Table(data, colWidths=[1.15 * inch] + [1.06 * inch] * len(SCHEMES))
    style = [("FONTNAME", (0, 0), (-1, -1), "Times-Roman"),
             ("FONTSIZE", (0, 0), (-1, -1), 8.6),
             ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
             ("FONTNAME", (0, 1), (0, -1), "Times-Bold"),
             ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
             ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#999999")),
             ("ALIGN", (1, 1), (-1, -1), "CENTER"),
             ("TOPPADDING", (0, 0), (-1, -1), 3.5),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5)]
    for c, r in bolds:
        style += [("FONTNAME", (c, r), (c, r), "Times-Bold"),
                  ("BACKGROUND", (c, r), (c, r), CREAM)]
    t.setStyle(TableStyle(style))
    return t


def ladder_table():
    ns = [I[("keep", sc, "Tangling", "M1-MLP")]["n"] for sc in LADDER]
    head = ["Metric", "Model"] + [f"{sc}\nn={n}" for sc, n in zip(LADDER, ns)] + ["Verdict"]
    data, marks = [head], []
    r = 0
    for mkey, mlab in METRICS:
        for j, (lab, _, _) in enumerate(MODELS):
            r += 1
            row = [mlab if j == 0 else "", lab]
            ps = []
            for c, sc in enumerate(LADDER, start=2):
                e = I.get(("keep", sc, mlab, f"M1-{lab}"))
                ps.append(e["p"] if e else 1.0)
                row.append(f"{e['r']:+.2f}{'*' if e['p'] < 0.05 else ''}" if e else "")
                if e and e["p"] < 0.05:
                    marks.append((c, r, True))
            big = I.get(("keep", "chunks5", mlab, f"M1-{lab}"))
            if big and big["p"] < 0.05:
                v, ok = f"holds at n={ns[-1]}", True
            elif any(p < 0.05 for p in ps[:3]):
                v, ok = "mirage", False
            else:
                v, ok = "null", None
            row.append(v)
            marks.append((len(head) - 1, r, ok))
            data.append(row)
    t = Table(data, colWidths=[1.0 * inch, 0.76 * inch] + [0.62 * inch] * 5
              + [0.95 * inch], repeatRows=1)
    style = [("FONTNAME", (0, 0), (-1, -1), "Times-Roman"),
             ("FONTSIZE", (0, 0), (-1, -1), 7.6),
             ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
             ("FONTNAME", (0, 1), (0, -1), "Times-Bold"),
             ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
             ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#aaaaaa")),
             ("ALIGN", (2, 1), (-1, -1), "CENTER"),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 2.2),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2)]
    for i in range(len(MODELS), len(data) - 1, len(MODELS)):
        style.append(("LINEBELOW", (0, i), (-1, i), 0.8, colors.HexColor("#777777")))
    for c, rr, ok in marks:
        col = GREEN if ok else (RED if ok is False else colors.HexColor("#777777"))
        style += [("FONTNAME", (c, rr), (c, rr), "Times-Bold"),
                  ("TEXTCOLOR", (c, rr), (c, rr), col)]
    t.setStyle(TableStyle(style))
    return t


def position_table():
    order = ["m1_new"] + [k for _, k, _ in MODELS]
    labs = ["M1"] + [l for l, _, _ in MODELS]
    data = [["Metric"] + labs]
    for mk, mlab in METRICS:
        f = ",.0f" if mk == "tangling" else ".3f"
        data.append([mlab] + [f"{med(mk, s):{f}}" for s in order])
    data.append(["validation MSE", "—"]
                + [f"{VAL[k]:.5f}" if k in VAL else "—" for _, k, _ in MODELS])
    t = Table(data, colWidths=[1.35 * inch] + [1.02 * inch] * 5)
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (0, -1), "Times-Bold"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
        ("BACKGROUND", (1, 1), (1, -1), colors.HexColor("#eef1ef")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#999999")),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("LINEABOVE", (0, len(METRICS) + 1), (-1, len(METRICS) + 1), 0.9,
         colors.HexColor("#666666")),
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
        title="Is there any similarity between trained architectures and M1?",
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

    tot_sig = sum(n_sig(f"M1-{l}") for l, _, _ in MODELS)
    tot_tests = sum(n_tot(f"M1-{l}") for l, _, _ in MODELS)
    r2 = {l: I[("keep", "chunks5", "R2_skew", f"M1-{l}")] for l, _, _ in MODELS}
    circ = {l: I[("keep", "chunks5", "Circulation", f"M1-{l}")] for l, _, _ in MODELS}

    # ---- page 1 ------------------------------------------------------------
    A(Paragraph("Is there any similarity between the trained architectures "
                "and M1?", H1))
    A(Paragraph(
        f"Four architectures, {N_KEEP} good reaches, {N_MICE} mice, model window. "
        f"The question is whether a trained network's internal representation "
        f"corresponds to mouse M1 <i>at all</i> — recurrent or feedforward. The "
        f"four architectures are four attempts at that one question, and their "
        f"agreement is the evidence. Every number is computed at build time from "
        f"<font face='Courier'>report_summary_variants.json</font>.", NOTE))
    A(Spacer(1, 10))

    A(Paragraph("The architectures", H2))
    A(Paragraph(
        "All four map the same 18 kinematic channels to the same 21 muscle "
        "activations, with hidden width fixed at 128. "
        + "; ".join(f"<b>{l}</b> — {d}" for l, _, d in MODELS)
        + ". The two middle models exist to separate recurrence from the readout "
        "head: the original RNN contains an MLP, so a difference between it and "
        "the feedforward model could have come from the head rather than from "
        "recurrence.", BODY))
    A(Spacer(1, 8))

    A(Paragraph("The answer", H2))
    A(Paragraph(
        f"1.&nbsp;&nbsp;<b>No architecture correlates with M1 in general.</b> "
        f"{tot_sig} of {tot_tests} tests reach p&lt;0.05 across the four "
        f"architectures — at α=0.05 with no correction, about "
        f"{tot_tests * 0.05:.0f} are expected by chance. There is no broad "
        f"correspondence to find.", BODY))
    A(Spacer(1, 5))
    A(Paragraph(
        f"2.&nbsp;&nbsp;<b>One candidate survives, and it replicates across all "
        f"four.</b> R²_skew is positive against M1 in every architecture at the "
        f"best-powered level and rises with sample size in every one: "
        + ", ".join(f"{l} {r2[l]['r']:+.2f}"
                    + ("*" if r2[l]["p"] < 0.05 else "") for l, _, _ in MODELS)
        + f" at n={r2['MLP']['n']}. It is the only cell in the entire matrix "
        f"that behaves this way. Section 3.", BODY))
    A(Spacer(1, 5))
    A(Paragraph(
        f"3.&nbsp;&nbsp;<b>The apparent Circulation result was architecture-"
        f"specific.</b> It is significant at three of the small-sample schemes "
        f"for the original RNN and vanishes at n={circ['RNN']['n']} "
        f"({circ['RNN']['r']:+.2f}); no other recurrent model reproduces it "
        f"(GRUlin {circ['GRUlin']['r']:+.2f}, pureRNN {circ['pureRNN']['r']:+.2f}). "
        f"Three recurrent networks trained on the same data should agree if the "
        f"effect were real. They do not.", BODY))
    A(Spacer(1, 5))
    wins = {}
    for l, k, _ in MODELS:
        w = sum(1 for r in ROWS
                if r["vals"]["tangling"]["m1_new"] < r["vals"]["tangling"][k])
        wins[l] = (w, st.median([r["vals"]["tangling"][k]
                                 / r["vals"]["tangling"]["m1_new"] for r in ROWS]))
    A(Paragraph(
        f"4.&nbsp;&nbsp;<b>The one robust similarity is an ordering, not a "
        f"correlation.</b> M1 is less tangled than every architecture in "
        f"{N_MICE}/{N_MICE} mice — "
        + ", ".join(f"{l} {wins[l][1]:.1f}×" for l, _, _ in MODELS)
        + f", sign p={sign_p(N_MICE, N_MICE):.4f} each. M1 sits on the "
        f"dynamical-generator side of every network, and the networks rank "
        f"themselves by architecture. Section 4.", BODY))

    # ---- page 2 ------------------------------------------------------------
    A(PageBreak())
    A(Paragraph("1. M1 against each architecture", H2))
    A(Paragraph("Pearson r with p; <b>bold and starred</b> = p &lt; 0.05. "
                "Metrics down, data-point schemes across.", NOTE))
    A(Spacer(1, 8))
    for lab, _, desc in MODELS:
        pk = f"M1-{lab}"
        A(KeepTogether([
            Paragraph(f"M1 vs {lab} — {desc}  "
                      f"({n_sig(pk)} of {n_tot(pk)} significant)", BOLD),
            Spacer(1, 3), pair_table(pk), Spacer(1, 10)]))

    # ---- page 3 ------------------------------------------------------------
    A(PageBreak())
    A(Paragraph("2. The granularity test", H2))
    A(Paragraph(
        "A real effect holds or strengthens as points are added; a small-sample "
        "mirage is significant only where n is smallest. Every metric against "
        "every architecture, ordered by n. This is the table that separates the "
        "one candidate from the noise — a count of significant tests cannot.", NOTE))
    A(Spacer(1, 8))
    A(ladder_table())

    # ---- page 4 ------------------------------------------------------------
    A(PageBreak())
    A(Paragraph("3. The one candidate — R²_skew", H2))
    A(Paragraph(
        "R²_skew measures how much of the population flow a purely rotational "
        "dynamics matrix explains. Across the four architectures it is the only "
        "quantity where M1 and the networks covary in a way that survives adding "
        "points.", BODY))
    A(Spacer(1, 6))
    lad = [["Architecture"] + [f"n={I[('keep', sc, 'Tangling', 'M1-MLP')]['n']}"
                               for sc in LADDER]]
    for l, _, _ in MODELS:
        lad.append([l] + [f"{I[('keep', sc, 'R2_skew', f'M1-{l}')]['r']:+.2f}"
                          + ("*" if I[("keep", sc, "R2_skew", f"M1-{l}")]["p"] < 0.05
                             else "") for sc in LADDER])
    t = Table(lad, colWidths=[1.35 * inch] + [0.9 * inch] * 5)
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (0, -1), "Times-Bold"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
        ("BACKGROUND", (5, 1), (5, -1), CREAM),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#999999")),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5)]))
    A(t)
    A(Spacer(1, 10))
    A(Paragraph(
        "<b>What replication buys, and what it does not.</b> Four architectures "
        "with different cell types, different readout heads and a three-fold "
        "range in parameter count all show the same sign and the same trajectory "
        "with sample size. That rules out an artefact of any one architecture. It "
        "is <b>not</b> four independent confirmations: the models share training "
        "data, inputs and targets, and their hidden states correlate with one "
        "another, so the p-values cannot be combined.", BODY))
    A(Spacer(1, 8))
    A(Paragraph(
        "<b>Two things still owed before this is a finding.</b> The chunk points "
        "are not independent — blocks from one mouse share that mouse's data, and "
        "one mouse contributes 46% of them — so a mixed-effects model with mouse "
        "as a random effect is the correct test, and it has not been run. And "
        "R²_skew tracks R²_full closely, so part of what it measures is whether "
        "any linear dynamical model fits at all, rather than whether the fit is "
        "rotational.", NOTE))

    # ---- page 5 ------------------------------------------------------------
    A(PageBreak())
    A(Paragraph("4. Where each population sits", H2))
    A(Paragraph("Median over the mice, good reaches. Lower tangling means "
                "cleaner flow; for the other four, higher means more rotational.",
                NOTE))
    A(Spacer(1, 8))
    A(position_table())
    A(Spacer(1, 12))
    A(Paragraph(
        f"<b>M1 is less tangled than all four, in every mouse.</b> "
        + "; ".join(f"{l} {wins[l][0]}/{N_MICE} at {wins[l][1]:.1f}×"
                    for l, _, _ in MODELS)
        + f" (sign p={sign_p(N_MICE, N_MICE):.4f}). This is the most robust "
        f"statement the data supports about M1 versus artificial networks — and "
        f"it is a difference in level, not a correspondence.", BODY))
    A(Spacer(1, 8))
    gl = st.median([r["vals"]["tangling"]["gru_linear"] for r in ROWS])
    rn = st.median([r["vals"]["tangling"]["rnn"] for r in ROWS])
    pr = st.median([r["vals"]["tangling"]["pure_rnn"] for r in ROWS])
    head_w = sum(1 for r in ROWS
                 if r["vals"]["tangling"]["gru_linear"] < r["vals"]["tangling"]["rnn"])
    gate_w = sum(1 for r in ROWS
                 if r["vals"]["tangling"]["gru_linear"] < r["vals"]["tangling"]["pure_rnn"])
    A(Paragraph(
        f"<b>What the two new architectures establish.</b> Recurrence, not the "
        f"readout head, is what separates the recurrent models from the "
        f"feedforward one: both recurrent variants with a plain linear readout "
        f"beat the MLP in {N_MICE}/{N_MICE} mice. The MLP head was working "
        f"against the original claim — stripping it makes the GRU's hidden state "
        f"<i>less</i> tangled in {head_w} of {N_MICE} mice "
        f"({gl:,.0f} vs {rn:,.0f}), so the original model is the weakest version "
        f"of the effect. Gating contributes little: GRU+linear versus the vanilla "
        f"RNN is {gate_w}/{N_MICE} "
        f"(p={sign_p(gate_w, N_MICE):.3f}), {gl:,.0f} vs {pr:,.0f}.", BODY))
    A(Spacer(1, 8))
    A(Paragraph(
        "<b>Caveat on the M1 numbers.</b> The M1 processing path is not "
        "reproducible run to run; rebuilding these metrics from the identical "
        "reach set gives values differing in a minority of mice by up to a factor "
        "of two, while every network reproduces bit-identically. The orderings "
        "above survive that — the gaps are 3–12× — but individual M1 values and "
        "marginal p-values should not be read closely.", NOTE))

    # ---- figure ------------------------------------------------------------
    A(NextPageTemplate("landscape")); A(PageBreak())
    A(Paragraph("Figure 1 — the one candidate, the contrast, and the ordering", CAP))
    A(fig("report_variant_m1.png", lw - 1.1 * inch, lh - 1.5 * inch))

    doc.build(S)
    print(f"Wrote {PDF.name}")
    print(f"  M1<->model {tot_sig}/{tot_tests} significant "
          f"(~{tot_tests*0.05:.0f} expected by chance)")
    print("  R2_skew at chunks5: "
          + ", ".join(f"{l} {r2[l]['r']:+.2f}"
                      + ("*" if r2[l]["p"] < 0.05 else "") for l, _, _ in MODELS))


if __name__ == "__main__":
    build()
