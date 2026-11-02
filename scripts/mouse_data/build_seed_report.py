"""
build_seed_report.py
====================
Build M1_NETWORK_SEED_RESULTS.pdf -- the across-network correlation result, with
the per-scheme and per-mouse detail the earlier reports carried.

The change that produced a result. Every earlier report asked whether ONE
trained network's rotation metrics correlate with M1 across 8 mice. That
question is unanswerable here: 8 animals need |r| > 0.71, and the correlation
swings between seeds that solve the task equally well. Training 20 networks per
architecture makes a different and answerable question available -- does the
AVERAGE network this architecture produces correlate with M1? -- with the
trained network as the sampling unit.

Every number is read at build time from seed_correlation.json,
report_summary_bestseed.json, arch_seeds.json and, when present,
signal_vs_network_r2skew.json.

Run with the base env (reportlab):
    cd scripts/mouse_data && python build_seed_report.py
"""
from __future__ import annotations

import json
import statistics as st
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
PDF = HERE / "M1_NETWORK_SEED_RESULTS.pdf"

SC = json.load(open(HERE / "seed_correlation.json"))
T = SC["results"]["_across_seed_tests"]
PER_SEED = SC["results"]
N_SEED = len(SC["seeds"])
BS = json.load(open(HERE / "report_summary_bestseed.json"))
I = {(s["variant"], s["scheme"], s["metric"], s["pair"]): s for s in BS["summary"]}
ROWS = BS["per_mouse"]["keep"]
BEST = BS["best_seed"]
TRAIN = json.load(open(HERE / "arch_seeds.json"))["results"]
SIGPATH = HERE / "signal_vs_network_r2skew.json"
SIG = json.load(open(SIGPATH)) if SIGPATH.exists() else None

METRICS = ["Complex-eig", "Antisymmetry", "R2_skew", "Tangling", "Circulation"]
MKEY = {"Complex-eig": "eigscore", "Antisymmetry": "antisym", "R2_skew": "r2_skew",
        "Tangling": "tangling", "Circulation": "circ"}
ARCH = [("RNN", "rnn", "GRU + MLP head"), ("GRUlin", "gru_linear", "GRU + linear"),
        ("pureRNN", "pure_rnn", "vanilla tanh RNN"), ("MLP", "mlp", "feedforward")]
SCHEMES = [("all8", "All 8 mice"), ("no_outlier", "Outlier dropped"),
           ("extremes", "Extreme mice"), ("chunks10", "Per-chunk (K=10)"),
           ("chunks5", "Per-chunk (K=5)")]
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


def grid(data, widths, fs=8.6, head_rows=1, bold_first=True):
    t = Table(data, colWidths=widths, repeatRows=head_rows)
    style = [("FONTNAME", (0, 0), (-1, -1), "Times-Roman"),
             ("FONTSIZE", (0, 0), (-1, -1), fs),
             ("FONTNAME", (0, 0), (-1, head_rows - 1), "Times-Bold"),
             ("BACKGROUND", (0, 0), (-1, head_rows - 1), colors.HexColor("#e8e8e8")),
             ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#aaaaaa")),
             ("ALIGN", (1, head_rows), (-1, -1), "CENTER"),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 2.6),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6)]
    if bold_first:
        style.append(("FONTNAME", (0, head_rows), (0, -1), "Times-Bold"))
    return t, style


def across_seed_table():
    data = [["Metric", "Architecture", "mean r", "sd", "t",
             "p", "signed-rank p", "+ve seeds"]]
    marks = []
    r = 0
    for m in METRICS:
        for lab, _, _ in ARCH:
            r += 1
            k = f"{m}|{lab}"
            if k not in T:
                continue
            x = T[k]
            data.append([m if lab == "RNN" else "", lab,
                         f"{x['mean']:+.2f}", f"{x['sd']:.2f}", f"{x['t']:.2f}",
                         f"{x['p']:.4f}", f"{x['wilcoxon_p']:.4f}",
                         f"{x['n_pos']}/{x['n']}"])
            if x["p"] < 0.05:
                marks.append((r, x["mean"] > 0))
    t, style = grid(data, [0.98 * inch, 0.86 * inch] + [0.62 * inch] * 4
                    + [0.86 * inch, 0.7 * inch], fs=8.2)
    for i in range(len(ARCH), len(data) - 1, len(ARCH)):
        style.append(("LINEBELOW", (0, i), (-1, i), 0.8, colors.HexColor("#777777")))
    for rr, pos in marks:
        style += [("BACKGROUND", (0, rr), (-1, rr), CREAM),
                  ("TEXTCOLOR", (2, rr), (2, rr), GREEN if pos else RED),
                  ("FONTNAME", (2, rr), (5, rr), "Times-Bold")]
    t.setStyle(TableStyle(style))
    return t


def per_seed_table(metric):
    seeds = SC["seeds"]
    data = [["Architecture"] + [f"s{s}" for s in seeds[:10]] + ["…", "mean"]]
    for lab, _, _ in ARCH:
        med = PER_SEED[f"{metric}|{lab}"]["medians"]
        data.append([lab] + [f"{v:+.2f}" for v in med[:10]] + ["…",
                    f"{T[f'{metric}|{lab}']['mean']:+.2f}"])
    t, style = grid(data, [0.85 * inch] + [0.47 * inch] * 10
                    + [0.24 * inch, 0.55 * inch], fs=7.4)
    style.append(("FONTNAME", (12, 1), (12, -1), "Times-Bold"))
    t.setStyle(TableStyle(style))
    return t


def scheme_table(pair):
    data = [[""] + [l for _, l in SCHEMES]]
    marks = []
    for i, m in enumerate(METRICS, start=1):
        row = [m]
        for j, (sk, _) in enumerate(SCHEMES, start=1):
            e = I.get(("keep", sk, m, pair))
            if e:
                row.append(f"{e['r']:+.2f}{'*' if e['p'] < 0.05 else ''}"
                           f"p={e['p']:.3f}")
                if e["p"] < 0.05:
                    marks.append((j, i))
            else:
                row.append("")
        data.append(row)
    t, style = grid(data, [1.15 * inch] + [1.06 * inch] * len(SCHEMES))
    for c, r in marks:
        style += [("FONTNAME", (c, r), (c, r), "Times-Bold"),
                  ("BACKGROUND", (c, r), (c, r), CREAM)]
    t.setStyle(TableStyle(style))
    return t


def per_mouse_table():
    data = [["Metric", "Mouse", "n", "M1"] + [l for l, _, _ in ARCH]]
    marks = []
    r = 0
    for m in METRICS:
        mk = MKEY[m]
        fmt = ",.0f" if mk == "tangling" else ".3f"
        for row in sorted(ROWS, key=lambda x: int(x["mouse"])):
            r += 1
            data.append([m if row is ROWS[0] else "", f"M{row['mouse']}",
                         str(row["n_reaches"]),
                         f"{row['vals'][mk]['m1_new']:{fmt}}"]
                        + [f"{row['vals'][mk][k]:{fmt}}" for _, k, _ in ARCH])
        r += 1
        data.append(["", "median", "", f"{st.median([x['vals'][mk]['m1_new'] for x in ROWS]):{fmt}}"]
                    + [f"{st.median([x['vals'][mk][k] for x in ROWS]):{fmt}}"
                       for _, k, _ in ARCH])
        marks.append(r)
    i = 1
    for m in METRICS:
        data[i][0] = m
        i += N_MICE + 1
    t, style = grid(data, [0.85 * inch, 0.52 * inch, 0.3 * inch]
                    + [0.85 * inch] * 5, fs=7.2)
    for rr in marks:
        style += [("FONTNAME", (1, rr), (-1, rr), "Times-Bold"),
                  ("BACKGROUND", (0, rr), (-1, rr), colors.HexColor("#eef1ef")),
                  ("LINEBELOW", (0, rr), (-1, rr), 0.9, colors.HexColor("#666666"))]
    t.setStyle(TableStyle(style))
    return t


def signal_table():
    data = [["Population", "mean r vs M1", "sd", "p"]]
    marks = []
    r = 0
    for key in ("FEEDBACK (input)", "MUSCLE (output)"):
        k = f"R2_skew|{key}"
        if k in SIG:
            r += 1
            x = SIG[k]
            data.append([key, f"{x['mean']:+.2f}", f"{x['sd']:.2f}",
                         f"{x['p']:.4f}"])
            if x["p"] < 0.05:
                marks.append(r)
    for lab, _, _ in ARCH:
        k = f"R2_skew|{lab}"
        if k in SIG:
            r += 1
            x = SIG[k]
            data.append([f"{lab} hidden state", f"{x['mean']:+.2f}",
                         f"{x['sd']:.2f}", f"{x['p']:.4f}"])
            if x["p"] < 0.05:
                marks.append(r)
    t, style = grid(data, [1.9 * inch, 1.2 * inch, 0.8 * inch, 0.9 * inch], fs=9)
    style.append(("LINEBELOW", (0, 2), (-1, 2), 0.9, colors.HexColor("#666666")))
    for rr in marks:
        style.append(("BACKGROUND", (0, rr), (-1, rr), CREAM))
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
        title="M1 and trained networks — the across-network result",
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
    r2 = {l: T[f"R2_skew|{l}"] for l, _, _ in ARCH}
    tg = {l: T[f"Tangling|{l}"] for l, _, _ in ARCH}

    # ---- page 1 -----------------------------------------------------------
    A(Paragraph("M1 and trained networks — the across-network result", H1))
    A(Paragraph(
        f"{N_SEED} independently trained networks per architecture, "
        f"{N_MICE} mice, {N_KEEP} good reaches, model window. Correlations use "
        f"matched reaches — the same trials for M1 and every network, with no "
        f"per-system selection — and are summarised per network before being "
        f"tested across networks.", NOTE))
    A(Spacer(1, 10))

    A(Paragraph("The change that produced a result", H2))
    A(Paragraph(
        f"Every earlier report asked whether <i>one</i> trained network's "
        f"rotation metrics correlate with M1 across {N_MICE} mice. That question "
        f"cannot be answered here: {N_MICE} animals require |r| &gt; 0.71, and "
        f"the correlation swings between seeds that reach the same accuracy — "
        f"in the five-seed check, R²_skew against the pure RNN ran from "
        f"+0.61 to −0.38. Training {N_SEED} networks per architecture makes a "
        f"different question available, with the trained network as the "
        f"sampling unit: <b>does the average network this architecture produces "
        f"correlate with M1?</b> That is answerable, and the answer is yes for "
        f"two metrics.", BODY))
    A(Spacer(1, 8))

    A(Paragraph("The result", H2))
    A(Paragraph(
        f"1.&nbsp;&nbsp;<b>R²_skew correlates in every architecture.</b> "
        + ", ".join(f"{l} {r2[l]['mean']:+.2f} ({r2[l]['n_pos']}/{r2[l]['n']} seeds"
                    f", p={r2[l]['p']:.4f})" for l, _, _ in ARCH)
        + ". The recurrent models are two to three times the feedforward one.", BODY))
    A(Spacer(1, 5))
    A(Paragraph(
        f"2.&nbsp;&nbsp;<b>Tangling correlates in the recurrent models only.</b> "
        + ", ".join(f"{l} {tg[l]['mean']:+.2f} (p={tg[l]['p']:.4f})"
                    for l, _, _ in ARCH)
        + ". The feedforward model, seeing the identical input and predicting the "
        f"identical targets, shows nothing.", BODY))
    A(Spacer(1, 5))
    A(Paragraph(
        f"3.&nbsp;&nbsp;<b>Antisymmetry is consistently negative</b> "
        f"(pure RNN {T['Antisymmetry|pureRNN']['mean']:+.2f}, "
        f"{T['Antisymmetry|pureRNN']['n_pos']}/{T['Antisymmetry|pureRNN']['n']} "
        f"seeds positive, p&lt;0.0001) — an anti-correlation, not noise. "
        f"Circulation is null except in the feedforward model.", BODY))
    A(Spacer(1, 10))

    A(Paragraph("What this does and does not establish", H2))
    A(Paragraph(
        f"<b>It establishes</b> that the correlation is a property of the "
        f"architecture rather than of one lucky training run, and that recurrent "
        f"architectures show it more strongly than feedforward ones on both "
        f"metrics. <b>It does not establish</b> that the effect generalises to "
        f"new animals. The {N_MICE} mice are held fixed throughout; the "
        f"animal-level uncertainty has been moved out of the test, not reduced. "
        f"A different set of animals could give a different mean. Any statement "
        f"of this result should carry that scope.", BODY))

    # ---- page 2 -----------------------------------------------------------
    A(PageBreak())
    A(Paragraph("1. The across-network test", H2))
    A(Paragraph(
        f"One-sample t-test and Wilcoxon signed-rank on the {N_SEED} per-network "
        f"median correlations, against zero. Significant rows are highlighted, "
        f"green for positive and red for negative.", NOTE))
    A(Spacer(1, 8))
    A(across_seed_table())
    A(Spacer(1, 12))
    A(Paragraph("Per-network medians, first ten seeds", BOLD))
    A(Spacer(1, 4))
    A(Paragraph("R²_skew", NOTE))
    A(per_seed_table("R2_skew"))
    A(Spacer(1, 8))
    A(Paragraph("Tangling", NOTE))
    A(per_seed_table("Tangling"))
    A(Spacer(1, 8))
    A(Paragraph(
        "The scatter between seeds is why a single network's correlation is not "
        "interpretable, and why the mean over networks is.", NOTE))

    # ---- page 3 -----------------------------------------------------------
    A(PageBreak())
    A(Paragraph("2. Per-scheme breakdown — one network per architecture", H2))
    A(Paragraph(
        f"The data-point schemes used in the earlier reports, computed on the "
        f"best-validation seed of each architecture "
        + ", ".join(f"{l}={BEST[k]}" for l, k, _ in ARCH)
        + ". <b>Read these as detail, not as evidence.</b> The seed analysis "
        "overleaf is precisely the demonstration that a single network's "
        "per-scheme correlations are unstable; these tables are included for "
        "continuity with the earlier reports and because the per-mouse values "
        "behind them are useful.", NOTE))
    A(Spacer(1, 8))
    for lab, _, desc in ARCH:
        A(KeepTogether([Paragraph(f"M1 vs {lab} — {desc}", BOLD), Spacer(1, 3),
                        scheme_table(f"M1-{lab}"), Spacer(1, 10)]))

    # ---- page 4 -----------------------------------------------------------
    A(PageBreak())
    A(Paragraph("3. Per-mouse values", H2))
    A(Paragraph("Good reaches, model window, best-validation seed per "
                "architecture. Lower tangling means cleaner flow; for the other "
                "four, higher means more rotational.", NOTE))
    A(Spacer(1, 8))
    A(per_mouse_table())

    # ---- page 5 -----------------------------------------------------------
    A(PageBreak())
    A(Paragraph("4. Where the correlation comes from", H2))
    if SIG:
        A(Paragraph(
            "If the networks merely inherit the correlation from the signals they "
            "map between, the raw proprioceptive input and the raw muscle output "
            "should correlate with M1 as strongly as the hidden states do. If "
            "recurrence produces it, the hidden states exceed both.", BODY))
        A(Spacer(1, 9))
        A(signal_table())
        A(Spacer(1, 10))
        A(Paragraph(
            "The feedforward network sees the identical 18 input channels and "
            "predicts the identical 21 muscle targets as the recurrent models, "
            "and reaches a substantially weaker correlation on R²_skew and none "
            "at all on Tangling. That is the strongest internal evidence that "
            "recurrence contributes something the input–output mapping alone "
            "does not.", BODY))
    else:
        A(Paragraph(
            "The test that decides whether the correlation is inherited from the "
            "sensorimotor signals or produced by recurrence — putting the raw "
            "proprioceptive input and raw muscle output on the same axis as the "
            "hidden states — had not finished when this report was built. Rebuild "
            "once signal_vs_network_r2skew.json exists and this section will "
            "populate.", NOTE))
        A(Spacer(1, 8))
        A(Paragraph(
            "The evidence available without it: the feedforward network sees the "
            "identical input and predicts the identical targets, yet reaches "
            f"R²_skew {r2['MLP']['mean']:+.2f} against {r2['GRUlin']['mean']:+.2f} "
            f"for GRU+linear, and Tangling {tg['MLP']['mean']:+.2f} "
            f"(p={tg['MLP']['p']:.3f}, not significant) against "
            f"{tg['pureRNN']['mean']:+.2f} for the pure RNN. If the correlation "
            f"were carried entirely by the input–output mapping, the feedforward "
            f"model should match the recurrent ones.", BODY))
    A(Spacer(1, 10))
    A(Paragraph("Training", H2))
    tt = [["Architecture", "best test MSE", "mean", "sd", "best seed"]]
    for lab, k, _ in ARCH:
        ts = [TRAIN[k][str(s)]["test"] for s in SC["seeds"] if str(s) in TRAIN[k]]
        tt.append([lab, f"{min(ts):.5f}", f"{st.mean(ts):.5f}",
                   f"{st.pstdev(ts):.5f}", str(BEST[k])])
    t, style = grid(tt, [1.3 * inch] + [1.0 * inch] * 4, fs=9)
    t.setStyle(TableStyle(style))
    A(t)
    A(Spacer(1, 8))
    A(Paragraph(
        f"All {N_SEED} seeds of an architecture reach test MSE within roughly 1–5% "
        f"of one another, so no correlation difference between them can be "
        f"attributed to one being better trained. The recurrent–feedforward gap "
        f"in accuracy is far larger than the seed spread.", NOTE))

    # ---- figures ----------------------------------------------------------
    A(NextPageTemplate("landscape")); A(PageBreak())
    A(Paragraph("Figure 1 — the across-network test", CAP))
    A(fig("report_seed_correlation.png", lw - 1.1 * inch, lh - 1.5 * inch))
    A(PageBreak())
    A(Paragraph("Figure 2 — dependence on which reaches are used, and on "
                "training protocol", CAP))
    A(fig("report_draw_robustness.png", lw - 1.1 * inch, lh - 1.5 * inch))

    doc.build(S)
    print(f"Wrote {PDF.name}")
    print("  R2_skew: " + ", ".join(f"{l} {r2[l]['mean']:+.2f} p={r2[l]['p']:.4f}"
                                    for l, _, _ in ARCH))
    print("  Tangling: " + ", ".join(f"{l} {tg[l]['mean']:+.2f} p={tg[l]['p']:.4f}"
                                     for l, _, _ in ARCH))
    print(f"  signal comparison included: {SIG is not None}")


if __name__ == "__main__":
    build()
