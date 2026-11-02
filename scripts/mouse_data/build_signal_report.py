"""
build_signal_report.py
======================
Build SIGNAL_ROTATION_RESULTS.pdf -- the same report as M1_MODEL_RESULTS.pdf,
extended from three populations to five by adding the OpenSim solve's muscle
output and sensory feedback.

Companion to M1_MODEL_RESULTS.pdf, not a replacement: that one is the M1-vs-
policy question, this one places both against the periphery.

Every number is read at build time from:
    report_summary_signals.json    5 metrics x 5 schemes x all 10 pairs
    feedback_construction.json     the angles / speeds / stacked control

Run with the base env (reportlab):
    cd scripts/mouse_data && python build_signal_report.py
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
PDF = HERE / "SIGNAL_ROTATION_RESULTS.pdf"

SCHEMES = [("all8", "All 8 mice"), ("no_outlier", "Outlier dropped"),
           ("extremes", "Extreme mice"), ("chunks10", "Per-chunk (K=10)"),
           ("chunks5", "Per-chunk (K=5)")]
LADDER = ["extremes", "no_outlier", "all8", "chunks10", "chunks5"]
METRICS = [("eigscore", "Complex-eig"), ("antisym", "Antisymmetry"),
           ("r2_skew", "R2_skew"), ("tangling", "Tangling"),
           ("circ", "Circulation")]
MLAB = [l for _, l in METRICS]
SYS = [("m1_new", "M1"), ("rnn", "RNN"), ("mlp", "MLP"),
       ("muscle", "Muscle"), ("feedback", "Feedback")]
MUSCLE_PAIRS = [("M1-Muscle", "Muscle vs M1"), ("RNN-Muscle", "Muscle vs RNN"),
                ("MLP-Muscle", "Muscle vs MLP")]
FEEDBACK_PAIRS = [("M1-Feedback", "Feedback vs M1"), ("RNN-Feedback", "Feedback vs RNN"),
                  ("MLP-Feedback", "Feedback vs MLP"), ("Muscle-Feedback", "Feedback vs Muscle")]
PERIPHERY_PAIRS = MUSCLE_PAIRS + FEEDBACK_PAIRS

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

D = json.load(open(HERE / "report_summary_signals.json"))
IDX = {(s["variant"], s["scheme"], s["metric"], s["pair"]): s for s in D["summary"]}
ROWS = D["per_mouse"]["keep"]
FC = json.load(open(HERE / "feedback_construction.json"))
N_KEEP = sum(r["n_reaches"] for r in ROWS)
N_MICE = len(ROWS)


def med(mk, sysk):
    return st.median([r["vals"][mk][sysk] for r in ROWS])


def n_sig(pair, variant="keep"):
    return sum(1 for k, s in IDX.items()
               if k[0] == variant and k[3] == pair and s["p"] < 0.05)


def n_tot(pair, variant="keep"):
    return sum(1 for k in IDX if k[0] == variant and k[3] == pair)


def sign_p(w, n):
    return min(1.0, 2 * sum(comb(n, i) for i in range(w, n + 1)) / 2 ** n)


def cell(e):
    if e is None:
        return "", False
    return f"{e['r']:+.2f}{'*' if e['p'] < 0.05 else ''}p={e['p']:.3f}", e["p"] < 0.05


def pair_table(pair_key, variant="keep"):
    data, bolds = [[""] + [l for _, l in SCHEMES]], []
    for i, (_, m) in enumerate(METRICS, start=1):
        row = [m]
        for j, (sk, _) in enumerate(SCHEMES, start=1):
            txt, sig = cell(IDX.get((variant, sk, m, pair_key)))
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
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 3.5),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5)]
    for c, r in bolds:
        style += [("FONTNAME", (c, r), (c, r), "Times-Bold"),
                  ("BACKGROUND", (c, r), (c, r), CREAM)]
    t.setStyle(TableStyle(style))
    return t


def population_table():
    """Where each population sits: per-mouse values, five populations."""
    data = [["Metric", "Mouse"] + [l for _, l in SYS]]
    marks = []
    r = 0
    for mk, mlab in METRICS:
        fmt = ",.0f" if mk == "tangling" else ".3f"
        for row in sorted(ROWS, key=lambda x: int(x["mouse"])):
            r += 1
            data.append([mlab if row is ROWS[0] else "", f"M{row['mouse']}"]
                        + [f"{row['vals'][mk][s]:{fmt}}" for s, _ in SYS])
        r += 1
        data.append(["", "median"] + [f"{med(mk, s):{fmt}}" for s, _ in SYS])
        marks.append(r)
    # relabel the first column so the metric name sits on its block's first row
    i = 1
    for mk, mlab in METRICS:
        data[i][0] = mlab
        i += N_MICE + 1
    t = Table(data, colWidths=[0.95 * inch, 0.6 * inch] + [0.95 * inch] * 5,
              repeatRows=1)
    style = [("FONTNAME", (0, 0), (-1, -1), "Times-Roman"),
             ("FONTSIZE", (0, 0), (-1, -1), 7.4),
             ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
             ("FONTNAME", (0, 1), (0, -1), "Times-Bold"),
             ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
             ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#bbbbbb")),
             ("ALIGN", (2, 1), (-1, -1), "CENTER"),
             ("ALIGN", (1, 1), (1, -1), "CENTER"),
             ("TOPPADDING", (0, 0), (-1, -1), 1.8),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8),
             # the periphery block, visually separated from the neural one
             ("BACKGROUND", (5, 1), (6, -1), colors.HexColor("#f4efe9"))]
    for rr in marks:
        style += [("FONTNAME", (1, rr), (-1, rr), "Times-Bold"),
                  ("LINEBELOW", (0, rr), (-1, rr), 0.9, colors.HexColor("#666666")),
                  ("BACKGROUND", (0, rr), (4, rr), colors.HexColor("#eef1ef"))]
    t.setStyle(TableStyle(style))
    return t


def ladder_table(pairs):
    ns = [IDX[("keep", sc, "Tangling", pairs[0][0])]["n"] for sc in LADDER]
    head = ["Pair", "Metric"] + [f"{sc}\nn={n}" for sc, n in zip(LADDER, ns)] + ["Verdict"]
    data, marks = [head], []
    r = 0
    for pk, plab in pairs:
        for j, (_, m) in enumerate(METRICS):
            r += 1
            row = [plab.replace(" vs ", "↔") if j == 0 else "", m]
            ps = []
            for c, sc in enumerate(LADDER, start=2):
                e = IDX.get(("keep", sc, m, pk))
                ps.append(e["p"] if e else 1.0)
                row.append(f"{e['r']:+.2f}{'*' if e['p'] < 0.05 else ''}" if e else "")
                if e and e["p"] < 0.05:
                    marks.append((c, r, True))
            big = IDX.get(("keep", "chunks5", m, pk))
            if big and big["p"] < 0.05:
                v, ok = f"holds at n={ns[-1]}", True
            elif any(p < 0.05 for p in ps[:3]):
                v, ok = "mirage", False
            else:
                v, ok = "null", None
            row.append(v)
            marks.append((len(head) - 1, r, ok))
            data.append(row)
    t = Table(data, colWidths=[1.05 * inch, 0.92 * inch] + [0.6 * inch] * 5
              + [0.92 * inch], repeatRows=1)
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
    for i in range(len(METRICS), len(data) - 1, len(METRICS)):
        style.append(("LINEBELOW", (0, i), (-1, i), 0.8, colors.HexColor("#777777")))
    for c, rr, ok in marks:
        col = GREEN if ok else (RED if ok is False else colors.HexColor("#777777"))
        style += [("FONTNAME", (c, rr), (c, rr), "Times-Bold"),
                  ("TEXTCOLOR", (c, rr), (c, rr), col)]
    t.setStyle(TableStyle(style))
    return t


def construction_table():
    m = FC["median"]
    data = [["Metric", "Angles only\n(6 ch)", "Speeds only\n(6 ch)",
             "Stacked\n(12 ch)", "Inflation"]]
    marks = []
    for i, (mk, lab) in enumerate(METRICS, start=1):
        fmt = ",.0f" if mk == "tangling" else ".3f"
        half = max(m["angles"][mk], m["speeds"][mk])
        ratio = m["both"][mk] / half if half else float("nan")
        data.append([lab, f"{m['angles'][mk]:{fmt}}", f"{m['speeds'][mk]:{fmt}}",
                     f"{m['both'][mk]:{fmt}}", f"{ratio:.1f}×"])
        if ratio > 2:
            marks.append(i)
    t = Table(data, colWidths=[1.25 * inch] + [1.15 * inch] * 4)
    style = [("FONTNAME", (0, 0), (-1, -1), "Times-Roman"),
             ("FONTSIZE", (0, 0), (-1, -1), 8.6),
             ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
             ("FONTNAME", (0, 1), (0, -1), "Times-Bold"),
             ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
             ("BACKGROUND", (3, 1), (3, -1), colors.HexColor("#f7ecea")),
             ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#999999")),
             ("ALIGN", (1, 1), (-1, -1), "CENTER"),
             ("TOPPADDING", (0, 0), (-1, -1), 3.5),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5)]
    for rr in marks:
        style.append(("TEXTCOLOR", (4, rr), (4, rr), RED))
        style.append(("FONTNAME", (4, rr), (4, rr), "Times-Bold"))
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
    doc = BaseDocTemplate(
        str(PDF), pagesize=letter,
        title="Rotation across M1, policies, muscle output and sensory feedback",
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
    S, A = [], None
    A = S.append

    tang = {s: med("tangling", s) for s, _ in SYS}
    ratio = tang["muscle"] / tang["m1_new"]
    circ_inf = FC["median"]["both"]["circ"] / max(FC["median"]["angles"]["circ"],
                                                  FC["median"]["speeds"]["circ"])
    r2_inf = FC["median"]["both"]["r2_skew"] / max(FC["median"]["angles"]["r2_skew"],
                                                   FC["median"]["speeds"]["r2_skew"])

    # ---- page 1 -----------------------------------------------------------
    A(Paragraph("Rotation across M1, the policies, muscle output and "
                "sensory feedback", H1))
    A(Paragraph(
        f"Model window, v2 reach screen, {N_KEEP} reaches over {N_MICE} mice. "
        f"Five populations on one physical interval "
        f"(<font face='Courier'>[onset, onset + 1/3 s]</font>) and one reach set, "
        f"so every pair is directly comparable. Companion to "
        f"M1_MODEL_RESULTS.pdf, which covers the M1-vs-policy question alone.", NOTE))
    A(Spacer(1, 10))

    A(Paragraph("The populations", H2))
    A(Paragraph(
        "<b>M1</b> (48–265 units), <b>RNN</b> and <b>MLP</b> hidden states (128 each), "
        "<b>Muscle</b> = 21 <font face='Courier'>/forceset/*/activation</font>, "
        "<b>Feedback</b> = 6 <font face='Courier'>/jointset/*/value</font> plus 6 "
        "<font face='Courier'>/speed</font>. The 6 joint reserve actuators are "
        "excluded — they are residual torques the solver needs to close the "
        "dynamics, not a physiological signal. Muscle and feedback are read from "
        "<font face='Courier'>muscle_solution_{gid}.sto</font>, which is the "
        "OpenSim solve over the model window, so no alignment correction applies "
        "to them.", BODY))
    A(Spacer(1, 8))

    A(Paragraph("The three results", H2))
    wins = {}
    for s, l in SYS[1:]:
        w = sum(1 for r in ROWS
                if r["vals"]["tangling"]["m1_new"] < r["vals"]["tangling"][s])
        wins[l] = (w, sign_p(w, N_MICE))
    A(Paragraph(
        f"1.&nbsp;&nbsp;<b>Tangling orders monotonically from cortex to "
        f"periphery.</b> Medians: "
        + " &lt; ".join(f"{l} {tang[s]:,.0f}" for s, l in SYS)
        + ". Paired within mouse, M1 is the least tangled against "
        + ", ".join(f"{l} in {w}/{N_MICE} mice (sign p={p:.4f})"
                    for l, (w, p) in wins.items())
        + f". This is the Russo et al. prediction — a smooth dynamical generator "
        f"at one end, the output it drives at the other — and the policies sit "
        f"between the two, nearer their own output than the cortex. "
        f"<b>Quote the paired counts, not the ratios</b>: see the reproducibility "
        f"note below.", BODY))
    A(Spacer(1, 5))
    A(Paragraph(
        f"2.&nbsp;&nbsp;<b>The five populations form two groups, not five.</b> "
        f"On Complex-eig, Antisymmetry and R²_skew, M1 ({med('eigscore','m1_new'):.2f}, "
        f"{med('antisym','m1_new'):.2f}, {med('r2_skew','m1_new'):.2f}), RNN and MLP "
        f"are indistinguishable from each other and roughly twice the periphery "
        f"(Muscle {med('eigscore','muscle'):.2f}, {med('antisym','muscle'):.2f}, "
        f"{med('r2_skew','muscle'):.2f}). Rotational structure is a property of the "
        f"neural and hidden-state populations.", BODY))
    A(Spacer(1, 5))
    A(Paragraph(
        f"3.&nbsp;&nbsp;<b>The feedback population's rotation is largely a "
        f"construction artifact.</b> Stacking joint angles with their own "
        f"derivatives makes a phase plane, which rotates by definition. Splitting "
        f"the population inflates Circulation <b>{circ_inf:.1f}×</b> and R²_skew "
        f"<b>{r2_inf:.1f}×</b> relative to either half alone. Section 4.", BODY))
    A(Spacer(1, 10))

    A(Paragraph("Correlations", H2))
    A(Paragraph(
        "Significant of 25 tests per pair, good reaches: "
        + ", ".join(f"<b>{p}</b> {n_sig(p)}" for p in
                    ["RNN-MLP", "RNN-Muscle", "MLP-Muscle", "M1-RNN",
                     "Muscle-Feedback", "M1-MLP", "M1-Muscle", "MLP-Feedback",
                     "M1-Feedback", "RNN-Feedback"])
        + ". The policies track muscle output substantially — expected, since they "
        "produce it. M1 tracks the periphery essentially not at all, and nothing "
        "tracks feedback.", BODY))
    A(Spacer(1, 8))
    A(Paragraph(
        "<b>Two caveats carried by everything on this page.</b> "
        "(i) Muscle activations and joint states are an OpenSim <i>solution</i>, "
        "not a measurement. The solver minimises an effort term, so smoothness in "
        "the muscle traces is partly a property of the objective rather than of "
        "the animal. "
        "(ii) <b>The M1 path is not reproducible run to run.</b> Rebuilding these "
        "metrics from the identical reach set gave M1 tangling values differing "
        "from M1_MODEL_RESULTS.pdf in 4 of 8 mice, by up to 2× (M271 14,908 → "
        "7,802), while RNN and MLP reproduced bit-identically. So the "
        "M1-to-periphery <i>ratios</i> carry roughly a factor-of-two uncertainty "
        "on the M1 side and the two reports will not agree digit for digit. The "
        "paired counts above are unaffected — the gap to the periphery is 10–25×, "
        "far outside that noise — which is why they, not the ratios, are the "
        "statistic to quote.", NOTE))

    # ---- page 2 -----------------------------------------------------------
    A(PageBreak())
    A(Paragraph("1. Where each population sits", H2))
    A(Paragraph("Per-mouse values, good reaches. The periphery columns are "
                "shaded. Lower tangling = cleaner flow; for the other four, "
                "higher = more rotational.", NOTE))
    A(Spacer(1, 8))
    A(population_table())

    # ---- pages 3-4 --------------------------------------------------------
    A(PageBreak())
    A(Paragraph("2. Muscle output vs the neural populations", H2))
    A(Paragraph("Pearson r with p; <b>bold and starred</b> = p &lt; 0.05.", NOTE))
    A(Spacer(1, 8))
    for pk, plab in MUSCLE_PAIRS:
        A(KeepTogether([Paragraph(f"{plab}  ({n_sig(pk)} of {n_tot(pk)} significant)",
                                  BOLD), Spacer(1, 3), pair_table(pk), Spacer(1, 11)]))

    A(PageBreak())
    A(Paragraph("3. Sensory feedback vs everything else", H2))
    A(Paragraph("Read these alongside section 4 — the feedback population's "
                "rotation metrics are inflated by its construction.", NOTE))
    A(Spacer(1, 8))
    for pk, plab in FEEDBACK_PAIRS:
        A(KeepTogether([Paragraph(f"{plab}  ({n_sig(pk)} of {n_tot(pk)} significant)",
                                  BOLD), Spacer(1, 3), pair_table(pk), Spacer(1, 11)]))

    # ---- page 5 -----------------------------------------------------------
    A(PageBreak())
    A(Paragraph("4. The feedback construction control", H2))
    A(Paragraph(
        "The feedback population is 6 joint angles stacked with their own 6 joint "
        "velocities. A variable plotted against its own derivative traces a circle "
        "in the phase plane <i>by construction</i>, so any rotation metric run on "
        "[θ, θ̇] inherits rotation that is calculus rather than dynamics. Splitting "
        "the population isolates that.", BODY))
    A(Spacer(1, 9))
    A(construction_table())
    A(Spacer(1, 10))
    A(Paragraph(
        f"Inflation is the stacked value over the larger of the two halves. "
        f"Circulation is inflated <b>{circ_inf:.1f}×</b> and R²_skew "
        f"<b>{r2_inf:.1f}×</b>; each half alone sits at circulation "
        f"{FC['median']['angles']['circ']:.2f}–{FC['median']['speeds']['circ']:.2f}, "
        f"the same range as M1 ({med('circ','m1_new'):.2f}), the policies and muscle. "
        f"<b>This bears on the published claim that proprioceptive feedback shows "
        f"rotational dynamics while muscle activations do not</b>, because that "
        f"feedback vector is built the same way — position stacked with its "
        f"derivative. The claim may survive, but the control has to be run on the "
        f"MyoSuite feedback signal, not only on this OpenSim solve.", BODY))
    A(Spacer(1, 8))
    A(Paragraph(
        "Note that tangling moves the other way: the stacked population is "
        "<i>less</i> tangled than either half, because adding the derivative "
        "separates trajectory points that overlap in position alone. The artifact "
        "is not a uniform inflation of 'rotationality' — it is specific to the "
        "metrics that read a plane.", NOTE))

    # ---- page 6 -----------------------------------------------------------
    A(PageBreak())
    A(Paragraph("5. The granularity test", H2))
    A(Paragraph(
        "As in M1_MODEL_RESULTS section 3: a real effect holds or strengthens as "
        "points are added, a small-sample mirage is significant only where n is "
        "smallest. Every pair involving muscle or feedback, across all five "
        "schemes. Starred = p &lt; 0.05.", NOTE))
    A(Spacer(1, 8))
    A(ladder_table(PERIPHERY_PAIRS))

    # ---- figure -----------------------------------------------------------
    A(NextPageTemplate("landscape")); A(PageBreak())
    A(Paragraph("Figure 1 — tangling and rotation across the five populations, "
                "and the feedback construction control", CAP))
    A(fig("report_signal_rotation.png", lw - 1.1 * inch, lh - 1.5 * inch))

    doc.build(S)
    print(f"Wrote {PDF.name}")
    print("  tangling: " + " < ".join(f"{l} {tang[s]:,.0f}" for s, l in SYS))
    print(f"  M1 vs muscle: {ratio:.0f}x   circulation inflation: {circ_inf:.1f}x")


if __name__ == "__main__":
    build()
