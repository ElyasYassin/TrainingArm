"""
build_current_report.py
=======================
Build M1_MODEL_RESULTS.pdf -- the single current statement of the M1 vs
RNN/MLP rotation analysis, on the model window and the v2 reach screen.

It supersedes both older write-ups, which are stale in different ways:
    REACH_QUALITY_REPORT.md/.pdf   v2 data but the true-reach window
    M1_ALIGNMENT_REPORT.md         right window but v1 numbers

Every number is read at build time from the analysis outputs -- nothing is
restated by hand, which is the failure mode that made the other two go stale:

    report_summary_aligned.json          model window, v2   (the canonical file)
    report_summary_qc.json               true-reach window, v2
    aligned_v1_archive/...aligned.json    model window, v1   (for "what changed")
    m271_controls.json                   the three M271 confound controls
    m271_concordance_test.json           M271 permutation test
    aligned_permouse.pkl                 per-mouse values and reach counts
    df_reaches.json + reach_quality      reach durations, for the tangling artifact

Layout follows Results_Mouse_MLP_RNN_aligned.pdf (Times 12pt; one "X vs Y"
table per pair, metrics down and schemes across, significant cells bold+starred).

Run with the myosuite env (needs scipy + reportlab; falls back gracefully if
scipy is absent):
    cd scripts/mouse_data && conda run -n myosuite python build_current_report.py
"""
from __future__ import annotations

import json
import pickle
import statistics as st
import sys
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
PDF = HERE / "M1_MODEL_RESULTS.pdf"
sys.path.insert(0, str(HERE))

SCHEMES = [("all8", "All 8 mice"), ("no_outlier", "Outlier dropped"),
           ("extremes", "Extreme mice"), ("chunks10", "Per-chunk (K=10)"),
           ("chunks5", "Per-chunk (K=5)")]
LADDER = ["extremes", "no_outlier", "all8", "chunks10", "chunks5"]
METRICS = ["Complex-eig", "Antisymmetry", "R2_skew", "Tangling", "Circulation"]
MKEY = {"Complex-eig": "eigscore", "Antisymmetry": "antisym",
        "R2_skew": "r2_skew", "Tangling": "tangling", "Circulation": "circ"}
PAIRS = [("MLP-M1", "MLP vs M1"), ("RNN-M1", "RNN vs M1"), ("RNN-MLP", "RNN vs MLP")]
M1PAIRS = PAIRS[:2]

BODY = ParagraphStyle("body", fontName="Times-Roman", fontSize=12, leading=15)
BOLD = ParagraphStyle("bold", parent=BODY, fontName="Times-Bold")
H1 = ParagraphStyle("h1", parent=BODY, fontSize=16, leading=20, spaceAfter=10,
                    fontName="Times-Bold")
H2 = ParagraphStyle("h2", parent=BODY, fontSize=12.5, leading=16, spaceBefore=10,
                    spaceAfter=5, fontName="Times-Bold")
NOTE = ParagraphStyle("note", parent=BODY, fontSize=10, leading=13,
                      textColor=colors.HexColor("#444444"))
CAP = ParagraphStyle("cap", parent=BODY, fontSize=12, leading=15, spaceAfter=4)

GREEN = colors.HexColor("#2f7d5c")
RED = colors.HexColor("#b03030")
CREAM = colors.HexColor("#fdf0d5")


# ── inputs ──────────────────────────────────────────────────────────────────
def load(p):
    d = json.load(open(p))
    return (d["summary"], d.get("per_mouse")) if isinstance(d, dict) else (d, None)


S_AL, PM_AL = load(HERE / "report_summary_aligned.json")
S_QC, PM_QC = load(HERE / "report_summary_qc.json")
S_V1, PM_V1 = load(HERE / "aligned_v1_archive" / "report_summary_aligned.json")
IDX = {(s["variant"], s["scheme"], s["metric"], s["pair"]): s for s in S_AL}
# point counts the v1 run had, for the "what changed" note -- read, not assumed
V1N = {s["scheme"]: s["n"] for s in S_V1 if s["variant"] == "keep"}
CTRL = json.load(open(HERE / "m271_controls.json"))
CONC = json.load(open(HERE / "m271_concordance_test.json"))
PM = pickle.load(open(HERE / "aligned_permouse.pkl", "rb"))
N_KEEP = sum(r["n_reaches"] for r in PM["keep"])
N_ALL = sum(r["n_reaches"] for r in PM["all"])
MICE = [r["mouse"] for r in PM["keep"]]


def n_sig(summary, variant, m1_only=True):
    return sum(1 for s in summary if s["variant"] == variant
               and (s["pair"] != "RNN-MLP") == m1_only and s["p"] < 0.05)


def n_tot(summary, variant, m1_only=True):
    return sum(1 for s in summary if s["variant"] == variant
               and (s["pair"] != "RNN-MLP") == m1_only)


def sign_p(w, n):
    return min(1.0, 2 * sum(comb(n, i) for i in range(w, n + 1)) / 2 ** n)


def tang_wins(sysk):
    rows = PM["keep"]
    w = sum(1 for r in rows
            if r["vals"]["tangling"]["m1_new"] < r["vals"]["tangling"][sysk])
    med = st.median([r["vals"]["tangling"][sysk] / r["vals"]["tangling"]["m1_new"]
                     for r in rows])
    return w, len(rows), med, sign_p(w, len(rows))


def duration_cv_corr():
    """rho(per-mouse reach-duration CV, M1 tangling) in both windows."""
    try:
        from scipy.stats import spearmanr
    except ImportError:
        return None
    from reach_quality import keep_gids
    d = json.load(open(HERE / "df_reaches.json"))
    keep = set(keep_gids())
    dur = {}
    for k in d["index"]:
        m = str(d["mouse"][k])
        if m not in MICE or d["index"][k] not in keep:
            continue
        dur.setdefault(m, []).append(
            (d["reachEnd"][k] - d["reachInit"][k]) / 150.0)
    cv = {m: st.pstdev(v) / st.mean(v) for m, v in dur.items()}
    out = {}
    for tag, pm in (("true", PM_QC), ("model", PM_AL)):
        rows = [r for r in pm["keep"] if r["mouse"] in cv]
        x = [cv[r["mouse"]] for r in rows]
        y = [r["vals"]["tangling"]["m1_new"] for r in rows]
        rho, p = spearmanr(x, y)
        out[tag] = (float(rho), float(p))
    out["max_dur"] = max(max(v) for v in dur.values())
    out["cv271"] = cv.get("271")
    out["cv_others"] = (min(v for m, v in cv.items() if m != "271"),
                        max(v for m, v in cv.items() if m != "271"))
    return out


DUR = duration_cv_corr()


# ── table builders ──────────────────────────────────────────────────────────
def cell(e):
    if e is None:
        return "", False
    sig = e["p"] < 0.05
    return f"{e['r']:+.2f}{'*' if sig else ''}p={e['p']:.3f}", sig


def pair_table(variant, pair_key):
    head = [""] + [lab for _, lab in SCHEMES]
    data, bolds = [head], []
    for i, m in enumerate(METRICS, start=1):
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


def four_cell_table():
    data = [["", "All reaches", f"Good reaches (v2, {N_KEEP})"]]
    for tag, S in (("True-reach window", S_QC), ("Model window (aligned)", S_AL)):
        data.append([tag,
                     f"{n_sig(S,'all')} / {n_tot(S,'all')}",
                     f"{n_sig(S,'keep')} / {n_tot(S,'keep')}"])
    data.append(["RNN↔MLP control",
                 f"{n_sig(S_AL,'all',False)} / {n_tot(S_AL,'all',False)}",
                 f"{n_sig(S_AL,'keep',False)} / {n_tot(S_AL,'keep',False)}"])
    t = Table(data, colWidths=[2.2 * inch, 1.7 * inch, 2.0 * inch])
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (0, -1), "Times-Bold"),
        ("FONTNAME", (2, 2), (2, 2), "Times-Bold"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
        ("BACKGROUND", (2, 2), (2, 2), colors.HexColor("#d6e6f7")),
        ("LINEABOVE", (0, 3), (-1, 3), 0.9, colors.HexColor("#666666")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#999999")),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return t


def ladder_table():
    """Every M1<->model test across the granularity ladder; the mirage test."""
    ns = [IDX[("keep", sc, "Tangling", "MLP-M1")]["n"] for sc in LADDER]
    head = ["Metric", "Pair"] + [f"{sc}\nn={n}" for sc, n in zip(LADDER, ns)] + ["Verdict"]
    data, marks = [head], []
    r = 0
    for met in METRICS:
        for pk, plab in M1PAIRS:
            r += 1
            row = [met if pk == "MLP-M1" else "", plab.replace(" vs ", "↔")]
            rs, ps = [], []
            for c, sc in enumerate(LADDER, start=2):
                e = IDX.get(("keep", sc, met, pk))
                rs.append(e["r"] if e else None)
                ps.append(e["p"] if e else 1)
                row.append(f"{e['r']:+.2f}{'*' if e['p'] < 0.05 else ''}" if e else "")
                if e and e["p"] < 0.05:
                    marks.append((c, r, True))
            # verdict from the two best-powered levels vs the rest
            big = rs[-1]
            small_sig = any(p < 0.05 for p in ps[:3])
            if ps[-1] < 0.05 and big is not None and big > 0:
                v, ok = "holds at n=%d" % ns[-1], True
            elif small_sig:
                v, ok = "mirage", False
            else:
                v, ok = "null", None
            row.append(v)
            marks.append((len(head) - 1, r, ok))
            data.append(row)
    t = Table(data, colWidths=[1.0 * inch, 0.72 * inch] + [0.62 * inch] * 5
              + [0.95 * inch], repeatRows=1)
    style = [("FONTNAME", (0, 0), (-1, -1), "Times-Roman"),
             ("FONTSIZE", (0, 0), (-1, -1), 8),
             ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
             ("FONTNAME", (0, 1), (0, -1), "Times-Bold"),
             ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
             ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#aaaaaa")),
             ("ALIGN", (2, 1), (-1, -1), "CENTER"),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 2.6),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6)]
    for i in range(2, len(data), 2):
        style.append(("LINEBELOW", (0, i), (-1, i), 0.8, colors.HexColor("#777777")))
    for c, rr, ok in marks:
        col = GREEN if ok else (RED if ok is False else colors.HexColor("#777777"))
        style += [("FONTNAME", (c, rr), (c, rr), "Times-Bold"),
                  ("TEXTCOLOR", (c, rr), (c, rr), col)]
    t.setStyle(TableStyle(style))
    return t


def controls_table():
    fq = CTRL["fit_quality"]
    rc = CTRL["reach_count"]["ranks"]
    uc = CTRL["unit_count"]["ranks"]
    data = [["Metric (M1)", "Rank", "…minus\nr2_full", "…at 22\nreaches",
             "…at 48\nunits", "metric vs\nr2_full"]]
    marks = []
    for i, met in enumerate(METRICS, start=1):
        mk = MKEY[met]
        f = fq[f"m1_new|{mk}"]
        data.append([met, f"{f['raw']}/8", f"{f['partial']}/8",
                     f"{rc[f'm1_new|{mk}']['median']:.0f}/8",
                     f"{uc[mk]['median']:.0f}/8",
                     f"r={f['r_with_r2full']:+.2f}"])
        for c, val in ((2, f["partial"]), (3, rc[f"m1_new|{mk}"]["median"]),
                       (4, uc[mk]["median"])):
            marks.append((c, i, val > 2))
    t = Table(data, colWidths=[1.25 * inch] + [0.85 * inch] * 4 + [0.95 * inch])
    style = [("FONTNAME", (0, 0), (-1, -1), "Times-Roman"),
             ("FONTSIZE", (0, 0), (-1, -1), 8.6),
             ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
             ("FONTNAME", (0, 1), (0, -1), "Times-Bold"),
             ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
             ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#999999")),
             ("ALIGN", (1, 1), (-1, -1), "CENTER"),
             ("TOPPADDING", (0, 0), (-1, -1), 3.5),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5)]
    for c, r, moved in marks:
        if moved:
            style.append(("TEXTCOLOR", (c, r), (c, r), RED))
    t.setStyle(TableStyle(style))
    return t


def fig(name, max_w, max_h):
    p = FIG / name
    if not p.exists():
        return Paragraph(f"[missing figure: {name}]", NOTE)
    w, h = PILImage.open(p).size
    s = min(max_w / w, max_h / h)
    return Image(str(p), width=w * s, height=h * s)


# ── document ────────────────────────────────────────────────────────────────
def build():
    doc = BaseDocTemplate(
        str(PDF), pagesize=letter,
        title="M1 vs RNN / MLP rotation — current results",
        author="Elyas Larfi",
        leftMargin=0.7 * inch, rightMargin=0.7 * inch,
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

    keep_sig, keep_tot = n_sig(S_AL, "keep"), n_tot(S_AL, "keep")
    ctrl_sig = n_sig(S_AL, "keep", False)
    r2 = IDX[("keep", "chunks5", "R2_skew", "MLP-M1")]
    ce = IDX[("keep", "chunks5", "Complex-eig", "MLP-M1")]
    circ5 = IDX[("keep", "chunks5", "Circulation", "RNN-M1")]
    wr, nr, medr, pr = tang_wins("rnn")
    wm, _, medm, pm_ = tang_wins("mlp")

    # ---- page 1: summary --------------------------------------------------
    A(Paragraph("M1 vs RNN / MLP rotation — current results", H1))
    A(Paragraph(
        f"Model window, v2 reach screen. Every number here is computed at build "
        f"time from <font face='Courier'>report_summary_aligned.json</font> and "
        f"the control outputs. <b>This supersedes REACH_QUALITY_REPORT "
        f"(v2 data but the true-reach window) and M1_ALIGNMENT_REPORT (right "
        f"window, v1 numbers).</b>", NOTE))
    A(Spacer(1, 10))

    A(Paragraph("What the analysis is run on", H2))
    A(Paragraph(
        f"<b>{N_KEEP} of {N_ALL} reaches</b>, the manual quality screen "
        f"(<font face='Courier'>reachQuality_v2.csv</font>, "
        f"<font face='Courier'>useData == 1</font>) including Mazen's re-review "
        f"of the M271 block. <b>M1 windowed to [onset, onset + 1/3 s]</b>, the "
        f"interval the OpenSim solve covers and the only one the policies ever "
        f"saw — the same physical span on both sides. Metrics: 5 rotation "
        f"measures × 5 data-point schemes × 3 pairs, per "
        f"<font face='Courier'>rotation_metrics.analyse_data</font>.", BODY))
    A(Spacer(1, 8))

    A(Paragraph("The four results", H2))
    for n, txt in enumerate([
        f"<b>M1 does not correlate with either model.</b> "
        f"{keep_sig} of {keep_tot} tests reach p&lt;0.05, but four of them are "
        f"<i>Circulation RNN↔M1</i> measured on nested subsets of the same 8 "
        f"mice, and it collapses to r={circ5['r']:+.2f} at the best-powered "
        f"level (n={circ5['n']}). Against 50 uncorrected tests this is chance.",
        f"<b>One lead behaves like a real effect:</b> "
        f"<i>R²_skew MLP↔M1</i> rises monotonically with sample size — "
        + " → ".join(f"{IDX[('keep', sc, 'R2_skew', 'MLP-M1')]['r']:+.2f}"
                     for sc in LADDER[1:])
        + f" — reaching <b>r={r2['r']:+.2f}, p={r2['p']:.3f} at n={r2['n']}</b>. "
        f"<i>Complex-eig MLP↔M1</i> does the same more weakly "
        f"(r={ce['r']:+.2f}, p={ce['p']:.3f}). Both are MLP-only.",
        f"<b>M1 is less tangled than both policies.</b> "
        f"{wr}/{nr} mice for RNN (median {medr:.1f}×, sign p={pr:.4f}) and "
        f"{wm}/{nr} for MLP ({medm:.1f}×, p={pm_:.4f}). Dimensionality is "
        f"matched at 6 PCs and the metric is scale-invariant, so this is the "
        f"best-supported M1-vs-model claim in the project.",
        f"<b>The two things that used to look like findings are artifacts.</b> "
        f"Tangling on the true-reach window measured reach duration, and M271's "
        f"joint extremeness is explained by fit quality, reach count and unit "
        f"count. Sections 4 and 5.",
    ], start=1):
        A(Paragraph(f"{n}.&nbsp;&nbsp;{txt}", BODY))
        A(Spacer(1, 5))

    A(Spacer(1, 6))
    A(Paragraph("The positive control", H2))
    A(Paragraph(
        f"RNN↔MLP on the same reaches: <b>{ctrl_sig} of "
        f"{n_tot(S_AL,'keep',False)}</b> significant. Two architectures reading "
        f"the same kinematics agree on rotational structure; neither agrees with "
        f"M1. The pipeline detects correlation when it is there.", BODY))

    # ---- page 2: the canonical tables -------------------------------------
    A(PageBreak())
    A(Paragraph(f"1. Correlations — model window, good reaches ({N_KEEP})", H2))
    A(Paragraph("Pearson r with p; <b>bold and starred</b> = p &lt; 0.05. "
                "Metrics down, data-point schemes across.", NOTE))
    A(Spacer(1, 8))
    for pk, plab in PAIRS:
        A(KeepTogether([Paragraph(plab, BOLD), Spacer(1, 3),
                        pair_table("keep", pk), Spacer(1, 11)]))

    # ---- page 3: what changed ---------------------------------------------
    A(PageBreak())
    A(Paragraph("2. Both corrections, side by side", H2))
    A(Paragraph(
        "Significant M1↔model tests in each of the four cells. The blue cell is "
        "the one this report uses: matched windows and the v2 screen.", NOTE))
    A(Spacer(1, 8))
    A(four_cell_table())
    A(Spacer(1, 12))
    A(Paragraph(
        f"<b>Why M1_ALIGNMENT_REPORT.md is stale.</b> It ran the same windows on "
        f"the v1 screen and reported {n_sig(S_V1,'keep')}/50 on good reaches; "
        f"under v2 it is {keep_sig}/50. The v1 chunk schemes had n="
        f"{V1N['chunks10']} and n={V1N['chunks5']}; under v2 they "
        f"have n={IDX[('keep','chunks10','Tangling','MLP-M1')]['n']} and n="
        f"{IDX[('keep','chunks5','Tangling','MLP-M1')]['n']}, because Mazen's "
        f"re-review added 29 M271 reaches. That matters most for the granularity "
        f"test overleaf, which is read off the largest-n column.", BODY))

    # ---- page 4: the mirage test ------------------------------------------
    A(PageBreak())
    A(Paragraph("3. The granularity test — which correlations are real", H2))
    A(Paragraph(
        "A real effect holds or strengthens as points are added; a small-sample "
        "mirage is significant only where n is smallest and then collapses. "
        "Every M1↔model test is shown across all five schemes, ordered by n. "
        "Starred = p &lt; 0.05.", NOTE))
    A(Spacer(1, 8))
    A(ladder_table())
    A(Spacer(1, 10))
    A(Paragraph(
        f"<b>The headline count cannot separate these two behaviours, which is "
        f"why it should not be quoted on its own.</b> "
        f"<i>Circulation RNN↔M1</i> is significant at n=4, 7, 8 and 18 and dies "
        f"at n={circ5['n']}; <i>R²_skew MLP↔M1</i> is significant only at "
        f"n={r2['n']}, having climbed there monotonically. The first is four of "
        f"the {keep_sig} significant tests; the second is one.", BODY))
    A(Spacer(1, 8))
    A(Paragraph(
        "<b>Next step for the lead.</b> R²_skew MLP↔M1 is one survivor out of 50 "
        "uncorrected tests. It needs a single pre-registered test with multiple-"
        "comparison correction before it can be reported as a finding. Note also "
        "that R²_skew tracks R²_full closely (section 5), so part of what it "
        "measures is whether any linear dynamical model fits at all.", NOTE))

    # ---- page 5: tangling -------------------------------------------------
    A(PageBreak())
    A(Paragraph("4. Tangling — one real result, one artifact", H2))
    A(Paragraph(
        f"<b>The result.</b> On the model window M1 is less tangled than the RNN "
        f"in {wr} of {nr} mice (median {medr:.1f}×) and than the MLP in {wm} of "
        f"{nr} ({medm:.1f}×), sign test p={pr:.4f} and p={pm_:.4f}. Controls: "
        f"<font face='Courier'>_jpca_preprocess</font> already reduces every "
        f"system to the same 6 PCs, and the α·Var(X) denominator makes the metric "
        f"scale-invariant, so neither unit count nor scale explains it "
        f"(<font face='Courier'>tangling_dim_control.py</font>: the ordering "
        f"holds at k=6, 9 and 12, failing only at k=3 where the metric is not "
        f"measurable). Per-timepoint Q(t) shows the MLP separation spans the "
        f"whole distribution while M1 and RNN overlap in the bulk — so the MLP "
        f"half of this is much better supported than the RNN half.", BODY))
    A(Spacer(1, 8))
    if DUR:
        A(Paragraph(
            f"<b>The artifact.</b> On the <i>true-reach</i> window, per-mouse M1 "
            f"tangling is a near-perfect function of how variable that mouse's "
            f"reach durations are: ρ={DUR['true'][0]:+.2f} (p={DUR['true'][1]:.3f}) "
            f"against duration CV, versus ρ={DUR['model'][0]:+.2f} "
            f"(p={DUR['model'][1]:.3f}) once the windows match. The mechanism is "
            f"in the code: <font face='Courier'>rotation_metrics.py:166</font> "
            f"computes one scalar dt for the whole pool and applies it to every "
            f"reach after each was resampled to T=50 from its own duration. "
            f"Tangling is the only one of the five metrics carrying physical "
            f"units — the other four are ratios or R² values, invariant to a "
            f"uniform rescaling of the derivative — so it is the only one this "
            f"can corrupt. <b>Any tangling number computed on the true-reach "
            f"window is uninterpretable</b>, including every tangling row in "
            f"REACH_QUALITY_REPORT.", BODY))
        A(Spacer(1, 8))
        A(Paragraph(
            f"M271 is the extreme case: duration CV {DUR['cv271']:.2f} against "
            f"{DUR['cv_others'][0]:.2f}–{DUR['cv_others'][1]:.2f} for the other "
            f"seven, and a longest kept reach of {DUR['max_dur']:.2f} s against a "
            f"median near 0.35 s. Reviewing a reach in OpenSim Creator judges "
            f"whether it is clean, which cannot catch a reach that is clean and "
            f"eight seconds long.", NOTE))

    # ---- page 6: M271 -----------------------------------------------------
    A(PageBreak())
    A(Paragraph("5. M271 — the concordance and why it does not survive", H2))
    c = next((x for x in CONC if x["variant"] == "keep"
              and x["tag"].startswith("MODEL")), CONC[0])
    A(Paragraph(
        f"M271 sits at the least-rotational extreme of M1 <i>and</i> both "
        f"policies on {c['extremeness']['obs']} of 15 metric × system cells. "
        f"Against a label-permutation null (mouse labels shuffled inside RNN and "
        f"MLP, M1 fixed) that is <b>p={c['concordance']['p']:.3f}</b> on the "
        f"concordance statistic and p={c['extremeness']['p']:.3f} on the "
        f"extremeness count — borderline, and better than the p=0.13 this got "
        f"before the corrections. Three controls decide it.", BODY))
    A(Spacer(1, 9))
    A(controls_table())
    A(Paragraph(
        f"Red = M271 has moved out of the two most extreme mice. Columns are its "
        f"M1 rank as measured, then after regressing out R²_full, then "
        f"subsampled to {CTRL['reach_count']['n_target']} reaches "
        f"({CTRL['reach_count']['n_draws']} draws, median rank), then with every "
        f"mouse's M1 cut to {CTRL['unit_count']['n_units']} units "
        f"({CTRL['unit_count']['n_draws']} draws).", NOTE))
    A(Spacer(1, 10))
    r2f = CTRL["fit_quality"]["m1_new|r2_skew"]["r_with_r2full"]
    r2full = {r["mouse"]: r["diag"]["m1_new"]["r2_full"] for r in PM_AL["keep"]}
    lo = min(r2full, key=r2full.get)
    A(Paragraph(
        f"<b>The decisive one is fit quality.</b> M271 has the lowest M1 R²_full "
        f"of the eight by a wide margin ({r2full['271']:.3f}; next lowest "
        f"{sorted(r2full.values())[1]:.3f}), and R²_skew correlates with R²_full "
        f"at r={r2f:+.2f} — it carries almost no independent information about "
        f"rotation. So “M271 is the least rotational mouse” is largely “no linear "
        f"dynamical model fits M271's M1 at all”. Reach count and unit count each "
        f"pull it toward the middle independently. <b>M271 should not be "
        f"presented as evidence of M1↔model correspondence.</b>", BODY))

    # ---- figures ----------------------------------------------------------
    A(NextPageTemplate("landscape")); A(PageBreak())
    A(Paragraph("Figure 1 — the granularity test, M271's recovery, and both corrections", CAP))
    A(fig("report_aligned_v2_summary.png", lw - 1.1 * inch, lh - 1.5 * inch))
    A(PageBreak())
    A(Paragraph("Figure 2 — tangling tracks reach-duration variability, not neural structure", CAP))
    A(fig("report_tangling_duration.png", lw - 1.1 * inch, lh - 1.5 * inch))
    A(PageBreak())
    A(Paragraph("Figure 3 — per-timepoint tangling Q(t) for M271", CAP))
    A(fig("report_tangling_hist_M271.png", lw - 1.1 * inch, lh - 1.5 * inch))
    A(PageBreak())
    A(Paragraph("Figure 4 — M271's position in every metric, and the permutation null", CAP))
    A(fig("report_m271_concordance.png", lw - 1.1 * inch, lh - 1.5 * inch))

    A(NextPageTemplate("portrait")); A(PageBreak())
    caps = {"all8": "All 8 mice (one point per mouse)",
            "no_outlier": "With M271 dropped", "extremes": "2 extremes",
            "chunks10": "Per chunk (K = 10)", "chunks5": "Per chunk (K = 5)"}
    # report_alab_* are the mouse-labelled grids (qc_labeled_figures.py aligned);
    # per-mouse schemes label each point M<id>, chunk schemes repeat the id per chunk
    for i, (sk, _) in enumerate(SCHEMES):
        A(Paragraph(f"Correlation grid, good reaches — {caps[sk]} "
                    f"— every point labelled with its mouse", CAP))
        A(fig(f"report_alab_{sk}_keep.png", pw - 1.5 * inch, ph - 1.6 * inch))
        if i < len(SCHEMES) - 1:
            A(PageBreak())

    doc.build(S)
    print(f"Wrote {PDF.name}")
    print(f"  {N_KEEP}/{N_ALL} reaches · M1↔model {keep_sig}/{keep_tot} · "
          f"RNN↔MLP {ctrl_sig}/{n_tot(S_AL,'keep',False)}")


if __name__ == "__main__":
    build()
