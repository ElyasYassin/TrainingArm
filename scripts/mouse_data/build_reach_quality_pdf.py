"""
build_reach_quality_pdf.py
==========================
Build REACH_QUALITY_REPORT.pdf in the layout of Results_Mouse_MLP_RNN_aligned.pdf
(Times 12 pt; one "X vs Y" table per pair, metrics as rows and data-point schemes
as columns, significant cells bold with a star; then one full page per
correlation grid).

Where that document's second dimension is the M1 alignment window, this one's is
the reach-quality filter:
    tables   all reaches / good reaches, M1 on the true reach
    delta    M1<->model and RNN<->MLP, all reaches vs good reaches
    robust   the same, on the 6 mice that keep a full best-8 pool either way
    figures  the two headline panels + all 10 labelled correlation grids

Every number is read from report_summary_qc.json / report_summary_qc_robustness.json
and the metric caches -- nothing is restated by hand, so the tables cannot drift
from the analysis the way REACH_QUALITY_REPORT.md's prose can.

Run with the base env (needs reportlab, not myosuite):
    cd scripts/mouse_data && python build_reach_quality_pdf.py
"""
from __future__ import annotations

import json
import pickle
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
PDF = HERE / "REACH_QUALITY_REPORT.pdf"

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


def load_summary(name):
    d = json.load(open(HERE / name))
    rows = d["summary"] if isinstance(d, dict) else d
    return rows


QC = json.load(open(HERE / "report_summary_qc.json"))
IDX = {(s["variant"], s["scheme"], s["metric"], s["pair"]): s for s in QC["summary"]}
ROB = load_summary("report_summary_qc_robustness.json")
RIDX = {(s["subset"], s["metric"], s["pair"]): s for s in ROB}

_pm = pickle.load(open(HERE / "qc_permouse.pkl", "rb"))
N_REACH = {v: sum(r["n_reaches"] for r in _pm[v]) for v in ("all", "keep")}
N_MICE = {v: len(_pm[v]) for v in ("all", "keep")}

VARIANTS = [("all", f"All reaches ({N_REACH['all']} reaches, {N_MICE['all']} mice)"),
            ("keep", f"Good reaches only ({N_REACH['keep']} reaches, useData == 1)")]


def n_sig(variant, m1_only=True):
    """Significant tests in one variant, counted off the JSON."""
    return sum(1 for k, s in IDX.items()
               if k[0] == variant and (k[3] != "RNN-MLP") == m1_only
               and s["p"] < 0.05)


def n_tests(variant, m1_only=True):
    return sum(1 for k in IDX
               if k[0] == variant and (k[3] != "RNN-MLP") == m1_only)


def cell(entry):
    if entry is None:
        return "", False
    sig = entry["p"] < 0.05
    return f"{entry['r']:+.2f}{'*' if sig else ''}p={entry['p']:.3f}", sig


def pair_table(variant, pair_key, colw=None):
    """One 'X vs Y' table: metrics down, schemes across."""
    head = [""] + [lab for _, lab in SCHEMES]
    data, bold_cells = [head], []
    for i, m in enumerate(METRICS, start=1):
        row = [m]
        for j, (sk, _) in enumerate(SCHEMES, start=1):
            txt, sig = cell(IDX.get((variant, sk, m, pair_key)))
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


def _delta_table(rows, getter, tags):
    """Generic two-line-per-metric table; `tags` labels the two sub-rows."""
    head = ["", ""] + [lab for _, lab in SCHEMES]
    data, bolds = [head], []
    r = 0
    for pair_key, pair_lab in rows:
        for m in METRICS:
            for tag in tags:
                r += 1
                first = tag == tags[0]
                row = [f"{pair_lab.replace(' vs ', '↔')}  {m}" if first else "", tag]
                for j, (sk, _) in enumerate(SCHEMES, start=2):
                    txt, sig = cell(getter(tag, sk, m, pair_key))
                    row.append(txt)
                    if sig:
                        bolds.append((j, r))
                data.append(row)
    t = Table(data, colWidths=[1.5 * inch, 0.78 * inch] + [0.91 * inch] * len(SCHEMES),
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
    # shade every "good reaches" row and rule off each metric block
    for i in range(1, len(data)):
        if i % 2 == 0:
            style.append(("BACKGROUND", (1, i), (-1, i), colors.HexColor("#d6e6f7")))
            style.append(("LINEBELOW", (0, i), (-1, i), 0.9, colors.HexColor("#666666")))
    for c, rr in bolds:
        style += [("FONTNAME", (c, rr), (c, rr), "Times-Bold"),
                  ("TEXTCOLOR", (c, rr), (c, rr), colors.HexColor("#b03030"))]
    t.setStyle(TableStyle(style))
    return t


FILTER_TAGS = ("all reach.", "good reach.")


def delta_table(pairs):
    """all reaches vs good reaches, side by side, over the 5 schemes."""
    var = {FILTER_TAGS[0]: "all", FILTER_TAGS[1]: "keep"}
    return _delta_table(pairs, lambda tag, sk, m, pk: IDX.get((var[tag], sk, m, pk)),
                        FILTER_TAGS)


def robust_table():
    """Section 5: the 6 mice with a full best-8 pool in both variants.

    Only the per-mouse schemes exist here, so the scheme columns are collapsed
    to one and the table is laid out metrics-down instead.
    """
    head = ["", "all reaches (n=6)", "good reaches (n=6)"]
    data, bolds = [head], []
    r = 0
    for pair_key, pair_lab in PAIRS:
        for m in METRICS:
            r += 1
            row = [f"{pair_lab.replace(' vs ', '↔')}  {m}"]
            for c, subset in enumerate(("all_matched6", "keep_full8"), start=1):
                txt, sig = cell(RIDX.get((subset, m, pair_key)))
                row.append(txt)
                if sig:
                    bolds.append((c, r))
            data.append(row)
    t = Table(data, colWidths=[2.0 * inch, 1.75 * inch, 1.75 * inch], repeatRows=1)
    style = [
        ("FONTNAME", (0, 0), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.4),
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (0, -1), "Times-Bold"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
        ("BACKGROUND", (2, 1), (2, -1), colors.HexColor("#d6e6f7")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#aaaaaa")),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
    ]
    for i in range(5, len(data) - 1, 5):
        style.append(("LINEBELOW", (0, i), (-1, i), 0.9, colors.HexColor("#666666")))
    for c, rr in bolds:
        style += [("FONTNAME", (c, rr), (c, rr), "Times-Bold"),
                  ("TEXTCOLOR", (c, rr), (c, rr), colors.HexColor("#b03030"))]
    t.setStyle(TableStyle(style))
    return t


def pair_stats(pair_key, variant="keep"):
    """Whole-pair summary: how many tests fire, how strong, which way."""
    rs = [s for s in IDX.values() if s["pair"] == pair_key and s["variant"] == variant]
    best = max(rs, key=lambda s: abs(s["r"]))
    return {
        "n": len(rs),
        "sig": sum(1 for s in rs if s["p"] < 0.05),
        "pos": sum(1 for s in rs if s["r"] > 0),
        "mean_abs_r": sum(abs(s["r"]) for s in rs) / len(rs),
        "best": best,
        "min_p": min(rs, key=lambda s: s["p"]),
    }


def summary_table(pair_keys, variant="keep"):
    """Front-matter table: one column per pair, summary statistics down."""
    st = {pk: pair_stats(pk, variant) for pk, _ in pair_keys}
    labels = {pk: lab.replace(" vs ", "↔") for pk, lab in pair_keys}
    rows = [
        ("Significant (p < 0.05)",
         lambda s: f"{s['sig']} / {s['n']}"),
        ("mean |r|",
         lambda s: f"{s['mean_abs_r']:.3f}"),
        ("Positive r",
         lambda s: f"{s['pos']} / {s['n']}"),
        ("Strongest correlation",
         lambda s: f"{s['best']['scheme']} {s['best']['metric']}\n"
                   f"r={s['best']['r']:+.2f}, p={s['best']['p']:.3f}"),
        ("Smallest p",
         lambda s: f"{s['min_p']['scheme']} {s['min_p']['metric']}\n"
                   f"r={s['min_p']['r']:+.2f}, p={s['min_p']['p']:.3f}"),
    ]
    data = [[""] + [labels[pk] for pk, _ in pair_keys]]
    for lab, fn in rows:
        data.append([lab] + [fn(st[pk]) for pk, _ in pair_keys])
    t = Table(data, colWidths=[1.75 * inch] + [1.6 * inch] * len(pair_keys))
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (0, -1), "Times-Bold"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#999999")),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    return t


def permouse_table(metric_key, metric_lab, variant="keep", fmt="{:.3f}"):
    """Per-mouse M1 / RNN / MLP values, to show where the variance is."""
    rows = _pm[variant]
    hi = max(rows, key=lambda r: r["vals"][metric_key]["m1_new"])
    lo = min(rows, key=lambda r: r["vals"][metric_key]["m1_new"])
    data = [["Mouse", "Reaches", "M1", "RNN", "MLP"]]
    marks = []
    for i, r in enumerate(rows, start=1):
        v = r["vals"][metric_key]
        data.append([f"M{r['mouse']}", str(r["n_reaches"])]
                    + [fmt.format(v[k]) for k in ("m1_new", "rnn", "mlp")])
        if r is lo or r is hi:
            marks.append(i)
    t = Table(data, colWidths=[0.8 * inch, 0.8 * inch] + [1.15 * inch] * 3)
    style = [
        ("FONTNAME", (0, 0), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (0, -1), "Times-Bold"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#999999")),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
    ]
    # flag the two mice that bracket M1's range -- the correlation's leverage
    for i in marks:
        style += [("FONTNAME", (2, i), (2, i), "Times-Bold"),
                  ("BACKGROUND", (2, i), (2, i), colors.HexColor("#fdf0d5"))]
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
                          title="Reach-quality re-analysis — MLP / RNN / M1",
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

    # ---- page 1: summary, good reaches only --------------------------------
    mlp, rnn = pair_stats("MLP-M1"), pair_stats("RNN-M1")
    ctrl = pair_stats("RNN-MLP")
    A(Paragraph("Reach-quality re-analysis — MLP / RNN / M1", H1))
    A(Paragraph(
        f"Rotation-metric correlations on the {N_REACH['keep']} of "
        f"{N_REACH['all']} reaches that pass the manual quality screen "
        f"(<font face='Courier'>reachQuality_v2.csv</font>, "
        f"<font face='Courier'>useData == 1</font>). M1 is windowed to the true "
        f"reach. Every figure on this page is good reaches only; the "
        f"all-reaches comparison follows in Tables 1–4.", NOTE))
    A(Spacer(1, 12))

    A(Paragraph("Summary — M1 vs MLP and M1 vs RNN, good reaches only", H2))
    A(Spacer(1, 4))
    A(summary_table(PAIRS[:2]))
    A(Spacer(1, 10))
    A(Paragraph(
        f"<b>Neither model's rotation correlates with M1</b> — "
        f"{mlp['sig']} of {mlp['n']} tests significant for MLP and "
        f"{rnn['sig']} of {rnn['n']} for RNN, across 5 schemes × 5 metrics. "
        f"But the two fail differently. MLP↔M1 keeps a consistent positive lean "
        f"({mlp['pos']} of {mlp['n']} positive) and its per-mouse schemes hold "
        f"mid-sized values that only just miss — an underpowered weak effect at "
        f"n=8. RNN↔M1 has no direction at all ({rnn['pos']} of {rnn['n']} "
        f"positive, i.e. scattered around zero) and its two best-powered schemes "
        f"are uniformly negative.", BODY))
    A(Spacer(1, 10))

    A(Paragraph("Where the variance is", H2))
    A(Paragraph(
        "M1's rotation spans nearly its whole range across the eight mice while "
        "the models sit in a narrow band, leaving little matched variance for a "
        "correlation to find. M1's extremes are highlighted; the low one also "
        f"supplies {max(_pm['keep'], key=lambda r: r['n_reaches'])['n_reaches']} "
        f"of the {N_REACH['keep']} kept reaches.", NOTE))
    A(Spacer(1, 5))
    A(Paragraph("Complex-eig, good reaches", BOLD))
    A(Spacer(1, 3))
    A(permouse_table("eigscore", "Complex-eig"))
    A(Spacer(1, 10))

    A(Paragraph(
        f"<b>Positive control.</b> RNN↔MLP on the same reaches: "
        f"<b>{ctrl['sig']} of {ctrl['n']}</b> significant, mean |r| = "
        f"{ctrl['mean_abs_r']:.3f}, up to r={ctrl['best']['r']:+.2f} "
        f"({ctrl['best']['scheme']} {ctrl['best']['metric']}, "
        f"p={ctrl['best']['p']:.3f}) — the pipeline detects correlation when it "
        f"is there. Both M1 pairs also stay null on the 6 mice with a full "
        f"best-8 pool, where condition count is held fixed (Table 4).", BODY))
    A(Spacer(1, 8))
    A(Paragraph(
        "<b>Caveats.</b> n = 8 mice; the chunk schemes are better powered and "
        "flat for both pairs. M1 is windowed to the true reach, the model to a "
        "fixed [onset, onset + 1/3 s]; matching the windows changes the Tangling "
        "results — see Table 4.", NOTE))

    # ---- page 2: all reaches ----------------------------------------------
    A(PageBreak())
    A(Paragraph(
        "The same correlations are now shown twice — all reaches, then good "
        "reaches — so the effect of the screen is visible. Cells are Pearson r "
        "with p; <b>bold and starred</b> = p &lt; 0.05. Metrics down, data-point "
        "schemes across.", NOTE))
    A(Spacer(1, 10))
    A(Paragraph(f"Table 1 — {VARIANTS[0][1]}", H2))
    for pk, plab in PAIRS:
        A(Paragraph(plab, BOLD))
        A(Spacer(1, 3))
        A(pair_table("all", pk))
        A(Spacer(1, 11))

    # ---- page 2: good reaches ---------------------------------------------
    A(PageBreak())
    A(Paragraph(f"Table 2 — {VARIANTS[1][1]}", H2))
    A(Paragraph(
        "Same analysis, same code path, restricted to the screened reaches. The "
        "old→new delta is therefore attributable to the filter alone.", NOTE))
    A(Spacer(1, 10))
    for pk, plab in PAIRS:
        A(Paragraph(plab, BOLD))
        A(Spacer(1, 3))
        A(pair_table("keep", pk))
        A(Spacer(1, 11))

    # ---- page 3: effect of the filter, M1<->model --------------------------
    A(PageBreak())
    A(Paragraph("Table 3 — Effect of the reach-quality filter", H2))
    A(Paragraph(
        "M1↔model only. Each metric is shown twice: all reaches (white) and good "
        "reaches (blue). Red = p &lt; 0.05. Everything else is held fixed, so each "
        "pair of rows isolates the filter — except the <i>Extreme mice</i> column, "
        "which selects its 4 mice by value and therefore also changes membership.", NOTE))
    A(Spacer(1, 9))
    A(delta_table(PAIRS[:2]))
    A(Spacer(1, 12))
    A(Paragraph(
        f"<b>Significant tests.</b> M1↔model: {n_sig('all')}/{n_tests('all')} → "
        f"<b>{n_sig('keep')}/{n_tests('keep')}</b>. RNN↔MLP, the positive control: "
        f"{n_sig('all', False)}/{n_tests('all', False)} → "
        f"<b>{n_sig('keep', False)}/{n_tests('keep', False)}</b> — it survives and "
        f"strengthens even though the sample more than halves, so the filter is "
        f"removing noise rather than power.", BODY))

    # ---- page 4: the positive control in full ------------------------------
    A(PageBreak())
    A(Paragraph("Table 3 (cont.) — RNN↔MLP, the positive control", H2))
    A(Paragraph(
        "Both models read the same kinematics, so cleaning the input should make "
        "them agree more. Same layout as Table 3.", NOTE))
    A(Spacer(1, 9))
    A(delta_table(PAIRS[2:]))

    # ---- page 5: robustness -----------------------------------------------
    A(PageBreak())
    A(Paragraph("Table 4 — Robustness: the condition-count confound", H2))
    A(Paragraph(
        "M159 (3 reaches kept) and M164 (7) are analysed with fewer jPCA conditions "
        "than the other six after filtering, and tangling scales with point-cloud "
        "size — so they could have driven the collapse on their own. This table "
        "re-runs on the <b>6 mice that keep a full best-8 pool</b>: condition count "
        "is identical (8) in both columns and the only difference is <i>which</i> "
        "reaches. Red = p &lt; 0.05.", NOTE))
    A(Spacer(1, 9))
    A(robust_table())
    A(Spacer(1, 12))
    n_rob_all = sum(1 for s in ROB if s["subset"] == "all_matched6"
                    and s["pair"] != "RNN-MLP" and s["p"] < 0.05)
    n_rob_keep = sum(1 for s in ROB if s["subset"] == "keep_full8"
                     and s["pair"] != "RNN-MLP" and s["p"] < 0.05)
    A(Paragraph(
        f"Significant M1↔model correlations on those 6 matched mice: "
        f"{n_rob_all} → <b>{n_rob_keep}</b>. The collapse is not a condition-count "
        f"artifact and is not driven by the two depleted mice.", BODY))
    A(Spacer(1, 10))
    # the counts as published in the write-up, for an explicit drift comparison
    MD_ALL, MD_ALL_CTRL = 8, 11
    A(Paragraph(
        f"<b>Two caveats these tables cannot show.</b> (i) <b>The M1 code path is "
        f"non-deterministic.</b> On the filter-independent <i>all</i> variant, 15 of "
        f"40 per-mouse M1 values differed between two runs while RNN and MLP were 0 "
        f"of 40. So the all-reaches counts above drift: REACH_QUALITY_REPORT.md "
        f"reports {MD_ALL}/{n_tests('all')} M1↔model and {MD_ALL_CTRL}/"
        f"{n_tests('all', False)} RNN↔MLP where these tables, rebuilt from the "
        f"current caches, give {n_sig('all')} and {n_sig('all', False)}. The control "
        f"moves too because the <i>Extreme mice</i> scheme picks its 4 mice by M1 "
        f"value, so M1 drift changes its membership. Read the "
        f"{n_sig('keep')}-of-{n_tests('keep')} contrast, not individual p ≈ 0.05 "
        f"flips. (ii) <b>M1 here is windowed to the true reach "
        f"[reachInit, reachEnd], which does not match the model.</b> The RNN/MLP "
        f"hidden states span a fixed [onset, onset + 1/3 s], so the two "
        f"populations are compared across physical spans differing by ~0.3× to "
        f"~2× per reach. M1_ALIGNMENT_REPORT.md (2026-08-02) re-runs everything "
        f"with the windows matched: M1 mean tangling drops 10× and the tangling "
        f"correlations that dominate Tables 1 and 3 collapse (all8 MLP↔M1 +0.94, "
        f"p=0.001 → +0.17, p=0.680), because tangling was substantially measuring "
        f"reach duration. <b>Treat the Tangling rows here as superseded.</b> The "
        f"M1↔model null survives the fix, on better grounds (4/50 ≈ chance), with "
        f"R²_skew MLP↔M1 the one cell that strengthens as points are added.", NOTE))

    # ---- summary figures ---------------------------------------------------
    # the delta panel is square, so it stays portrait; only the per-mouse shift
    # strip (>4:1) is wide enough to earn a landscape page
    A(PageBreak())
    A(Paragraph("Every correlation, all reaches vs good reaches", CAP))
    A(fig("report_qclab_delta.png", pw - 1.5 * inch, ph - 1.6 * inch))
    A(NextPageTemplate("landscape")); A(PageBreak())
    A(Paragraph("Per-mouse metric shift under the filter", CAP))
    A(fig("report_qclab_shift.png", lw - 1.1 * inch, lh - 1.65 * inch))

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
            A(fig(f"report_qclab_{sk}_{variant}.png",
                  pw - 1.5 * inch, ph - 1.6 * inch))
            if not (variant == "keep" and i == len(SCHEMES) - 1):
                A(PageBreak())

    doc.build(S)
    print(f"Wrote {PDF}")


if __name__ == "__main__":
    build()
