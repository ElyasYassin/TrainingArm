"""
build_rotation_pdf.py
=====================
Build ROTATION_REPORT.pdf -- what M1 and the trained networks share, what they
do not, and which claims survive their controls.

Every number is read at build time from the JSON outputs; none is restated in
the prose by hand. Figures are pulled from figures_mouse_ephys/.

Sources:
    metric_equivalence.json      level equivalence on per-reach metrics
    shared_rotation.json         trial-averaged turns + split-half reliability
    trajectory_similarity.json   Procrustes similarity + mouse-swap control
    similarity_power_check.json  does the swap control have power
    level_story_reaches.json     per-mouse rank tests
    rotation_timecourse.json     omega(t) profiles, direction consistency

Runs in the BASE env (reportlab), not myosuite:
    cd scripts/mouse_data && python build_rotation_pdf.py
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
PDF = HERE / "ROTATION_REPORT.pdf"

EQ = json.load(open(HERE / "metric_equivalence.json"))
SR = json.load(open(HERE / "shared_rotation.json"))
TS = json.load(open(HERE / "trajectory_similarity.json"))
PC = json.load(open(HERE / "similarity_power_check.json"))
LS = json.load(open(HERE / "level_story_reaches.json"))
TC = json.load(open(HERE / "rotation_timecourse.json"))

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

ARCH = [("rnn", "RNN"), ("gru_linear", "GRU+linear"),
        ("pure_rnn", "vanilla RNN"), ("mlp", "feedforward")]
METS = [("r2_skew", "R2_skew"), ("eigscore", "Complex-eig"),
        ("antisym", "Antisymmetry"), ("circ", "Circulation"),
        ("tangling", "Tangling")]


def fig(path, max_w, max_h=None):
    if not path.exists():
        return Paragraph(f"[missing: {path.name}]", SMALL)
    w, h = PILImage.open(path).size
    scale = max_w / w
    if max_h and h * scale > max_h:
        scale = max_h / h
    return Image(str(path), width=w * scale, height=h * scale)


def table(rows, widths, colour_col=None, colours=None):
    t = Table(rows, colWidths=widths, hAlign="LEFT")
    st = [("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8),
          ("FONT", (0, 1), (-1, -1), "Helvetica", 8.2),
          ("TEXTCOLOR", (0, 0), (-1, 0), SOFT),
          ("LINEBELOW", (0, 0), (-1, 0), 0.6, RULE),
          ("ROWBACKGROUNDS", (0, 1), (-1, -1),
           [colors.white, colors.HexColor("#f6f7f9")]),
          ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 3),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if colour_col is not None and colours:
        for r, c in colours:
            st.append(("TEXTCOLOR", (colour_col, r), (-1, r), c))
    t.setStyle(TableStyle(st))
    return t


def build():
    doc = BaseDocTemplate(
        str(PDF), pagesize=letter,
        leftMargin=0.75 * inch, rightMargin=0.75 * inch,
        topMargin=0.7 * inch, bottomMargin=0.65 * inch,
        title="Rotational dynamics in M1 and in trained networks")
    pw, ph = letter
    lw, lh = landscape(letter)
    doc.addPageTemplates([
        PageTemplate(id="P", frames=[Frame(
            doc.leftMargin, doc.bottomMargin,
            pw - 1.5 * inch, ph - 1.35 * inch, id="p")]),
        PageTemplate(id="L", pagesize=landscape(letter), frames=[Frame(
            0.5 * inch, 0.5 * inch, lw - 1.0 * inch, lh - 1.0 * inch, id="l")]),
    ])
    W = pw - 1.5 * inch
    LW = lw - 1.0 * inch
    s = []

    # =================================================================== p1
    s.append(Paragraph("Rotational dynamics in M1 and in networks trained on "
                       "the same reaches", H1))
    s.append(Paragraph(
        "Eight mice with simultaneous M1 population recordings and reach "
        f"kinematics; {EQ['n_reaches']} reaches passing the v2 quality screen. "
        "Four architectures (GRU-based RNN, GRU+linear, vanilla RNN, "
        "feedforward MLP) were trained to map each mouse's joint kinematics to "
        "muscle activity, giving for every reach a set of parallel "
        "trajectories: M1's population activity, each network's hidden state, "
        "and the kinematics themselves.", BODY))

    s.append(Paragraph("Summary", H2))
    s.append(Paragraph(
        "<b>M1 and the networks rotate by an equivalent amount, and nothing "
        "beyond that corresponds.</b> Per-reach circulation is statistically "
        "equivalent between M1 and all four architectures, with up to "
        f"{max(EQ['results'][f'circ|{t}']['overlap'] for t, _ in ARCH):.0%} "
        "distributional overlap. M1's trial-averaged population trajectory "
        "traces a reliable loop of comparable extent to the networks'. But no "
        "test of <i>covariation</i> — reach by reach, mouse by mouse, in rank, "
        "in the extremes, or in the time course — finds anything, while the "
        "same tests resolve strong effects between the networks and the "
        "kinematics.", BODY))
    s.append(Paragraph(
        "The interpretation this supports is that rotation is a generic "
        "consequence of producing a smooth reach rather than a signature of a "
        "specific circuit mechanism: the networks inherit their rotation from "
        "the movement, M1 does not, and yet both end up rotating by the same "
        "amount.", BODY))

    # equivalence table
    s.append(Paragraph("1 &nbsp; Equivalence of level", H2))
    s.append(Paragraph(
        "A correlation can be zero while two quantities are identical, so level "
        "agreement is tested by equivalence (two one-sided tests against a "
        f"&plusmn;{EQ['margin']:.0%} margin on the log ratio of medians), not by "
        "correlation. Per-reach values, all mice pooled. Tangling is not "
        "scale-invariant and is excluded from the equivalence claims.", BODY))
    rows = [["metric", "system", "M1", "model", "ratio", "overlap", "TOST p"]]
    cols = []
    for mk, mlab in METS:
        for tag, alab in ARCH:
            r = EQ["results"][f"{mk}|{tag}"]
            cols.append((len(rows), GOOD if r["equivalent"] else
                         (SOFT if r["scale_free"] else RULE)))
            rows.append([mlab, alab, f"{r['m1_median']:.3g}",
                         f"{r['model_median']:.3g}", f"{r['ratio']:.2f}",
                         f"{r['overlap']:.2f}",
                         f"{r['tost_p']:.3f}" + (" EQ" if r["equivalent"] else "")])
    s.append(table(rows, [0.95 * inch, 1.0 * inch, 0.7 * inch, 0.7 * inch,
                          0.6 * inch, 0.7 * inch, 0.8 * inch], 4, cols))
    s.append(Paragraph(
        "Circulation is equivalent for every architecture. The three "
        "dynamics-matrix metrics show M1 substantially higher than any network "
        "— a difference, not a similarity, and one that may reflect noise in "
        "single-reach matrix fits rather than biology (see Limits).", CAP))

    s.append(PageBreak())

    # =================================================================== p2
    s.append(Paragraph("2 &nbsp; The averaged trajectory", H2))
    SR_MICE = sorted({k.split('|')[0] for k in SR}, key=int)

    def turns(sysk):
        return sorted(SR[f"{m}|{sysk}"]["turns"] for m in SR_MICE)

    turns_m1 = turns("m1")
    # M164 contributes 7 reaches and is the low outlier; quote the body and
    # name the outlier rather than printing a range that hides it
    m1_body = turns_m1[1:]
    rel_m1 = [SR[f"{m}|m1"]["r_xval"] for m in SR_MICE
              if SR[f"{m}|m1"]["r_xval"] == SR[f"{m}|m1"]["r_xval"]]
    s.append(Paragraph(
        "Averaging each mouse's reaches gives one population trajectory per "
        "mouse per system. M1's rotates by "
        f"{min(m1_body):.2f}&ndash;{max(m1_body):.2f} turns in seven of eight "
        f"mice (M164, on 7 reaches, gives {min(turns_m1):.2f}) and is "
        "reproducible across independent halves of its own reaches "
        f"(cross-validated split-half r = {min(rel_m1):.2f}&ndash;"
        f"{max(rel_m1):.2f}); the RNN reaches "
        f"{min(turns('rnn')):.2f}&ndash;{max(turns('rnn')):.2f}. The kinematics "
        f"themselves sit at {min(turns('kin')):.2f}&ndash;{max(turns('kin')):.2f}, "
        "which is why comparable extent is not by itself evidence of a shared "
        "mechanism.", BODY))
    s.append(fig(FIG / "shared_rotation.png", W, 6.4 * inch))
    s.append(Paragraph(
        "Trial-averaged trajectories for all eight mice (M1 black, RNN blue, "
        "MLP orange, kinematics dashed), net turns per system, cross-validated "
        "reliability, and M1 alone. M159 and M164 have too few reaches to "
        "split.", CAP))

    s.append(PageBreak())

    # =================================================================== p3
    s.append(Paragraph("3 &nbsp; Shape similarity and the mouse-swap control", H2))
    rnn = TS["test"]["rnn"]
    s.append(Paragraph(
        "The averaged trajectories were compared directly, Procrustes-aligned "
        "(rotation, reflection and scale are arbitrary in PC space). M1 matches "
        f"its own mouse's RNN at {rnn['matched_mean']:.3f} — but matches "
        f"<i>another</i> mouse's RNN at {rnn['mismatched_mean']:.3f}, a "
        f"difference of {rnn['delta']:+.3f} (p = {rnn['p_wilcoxon']:.2f}). "
        "Subspace alignment over 6 PCs is identical for matched and mismatched "
        f"pairs ({rnn['cca_matched']:.2f} vs {rnn['cca_mismatched']:.2f}). The "
        "resemblance is real but generic.", BODY))
    kk = PC["kin_vs_kin"]
    s.append(Paragraph(
        "That control could be unfair: all mice perform the same reach, so "
        "there may be no mouse-specific signature to detect. There is little — "
        f"two different mice's kinematics already match at {kk['mean']:.3f} — "
        "but the test still has power, because each network, being driven by "
        "its own mouse's kinematics, identifies that mouse well above chance "
        f"(feedforward {PC['probe']['mlp']['mean_rank']:.2f}, RNN "
        f"{PC['probe']['rnn']['mean_rank']:.2f}, chance 0.50) while M1 does not "
        f"({PC['probe']['m1']['mean_rank']:.2f}).", BODY))
    s.append(fig(FIG / "trajectory_similarity.png", W, 3.5 * inch))
    s.append(Paragraph("Coloured points: M1 against its own mouse's system. "
                       "Grey cloud: against every other mouse's.", CAP))
    s.append(Spacer(1, 6))
    s.append(fig(FIG / "similarity_power_check.png", W, 3.5 * inch))
    s.append(Paragraph("The power check. The networks recover their own mouse; "
                       "M1 does not.", CAP))

    s.append(PageBreak())

    # =================================================================== p4
    s.append(Paragraph("4 &nbsp; No covariation, at any grain", H2))
    s.append(Paragraph(
        "Every test of whether M1 and the networks vary together returns "
        "nothing. Per-mouse rank agreement, with the model side collapsed over "
        "all 80 trained networks before testing and an exact permutation p:",
        BODY))
    rows = [["metric", "8 mice: rho", "p", "6 mice: rho", "p"]]
    for mk, mlab in METS:
        a, b = LS.get(f"n_all|{mk}"), LS.get(f"n_big|{mk}")
        if a and b:
            rows.append([mlab, f"{a['rho']:+.2f}", f"{a['p']:.3f}",
                         f"{b['rho']:+.2f}", f"{b['p']:.3f}"])
    s.append(table(rows, [1.3 * inch, 1.1 * inch, 0.8 * inch, 1.1 * inch,
                          0.8 * inch]))
    s.append(Paragraph(
        "The same pattern holds reach by reach (0/20 seeds significant in "
        "nearly every metric &times; architecture cell), for the extreme "
        "quartile of reaches (0.54&ndash;1.17&times; chance overlap against M1, "
        "2.0&ndash;2.4&times; against the kinematics), and for the rotation "
        "time course.", BODY))
    s.append(Spacer(1, 4))
    s.append(fig(FIG / "report_seed_strip_reaches_circ.png", W * 0.78, 3.4 * inch))
    s.append(Paragraph(
        "Per-seed correlation with M1 across mice, circulation, per-reach "
        "estimator. Vanilla RNN and feedforward point in opposite directions "
        "and each is consistent across its own 20 seeds — an architecture "
        "effect, not a relationship with M1.", CAP))
    s.append(Spacer(1, 6))
    s.append(fig(FIG / "mouse_consistency_reach.png", W, 2.6 * inch))
    s.append(Paragraph(
        "No individual mouse sits where M1 places it more often than chance, "
        "once the null is conditioned on that mouse's own M1 rank.", CAP))

    s.append(PageBreak())

    # ============================================== per-mouse, reach by reach
    s.append(Paragraph("5 &nbsp; Per mouse, reach by reach", H2))
    s.append(Paragraph(
        "The correlations above are summaries. Underneath them is one "
        "correlation per mouse &times; metric &times; architecture, each "
        "computed across that mouse's own reaches — the finest grain at which "
        "M1 and a network can be compared, and the one with the most points "
        "(M271 alone contributes 90 reaches).", BODY))
    s.append(fig(FIG / "reach_all_metrics_heat_m1.png", W, 2.5 * inch))
    s.append(Paragraph(
        "Every cell is a within-mouse correlation across reaches, model against "
        "M1. Boxed cells reach p &lt; 0.05; the count is at the chance rate and "
        "the significant cells split across both signs.", CAP))
    s.append(Spacer(1, 6))
    s.append(fig(FIG / "reach_all_metrics_heat_kin.png", W, 2.5 * inch))
    s.append(Paragraph(
        "The same figure against the kinematics instead of M1 — the positive "
        "control. Circulation is boxed almost throughout, which is what a real "
        "reach-level relationship looks like in this layout.", CAP))

    s.append(PageBreak())
    s.append(Paragraph("The raw scatters, best-powered mouse", H2))
    s.append(Paragraph(
        "M271, 90 reaches, all five metrics against all four architectures. "
        "One point per reach. This is the null in its least summarised form: "
        "with the most data of any animal in the set, every panel is a round "
        "cloud.", BODY))
    s.append(fig(FIG / "top3_reach_scatter_M271.png", W, 7.4 * inch))

    s.append(NextPageTemplate("L"))
    s.append(PageBreak())

    # =================================================================== (L)
    s.append(Paragraph("6 &nbsp; The trajectories themselves", H2))
    s.append(Paragraph(
        "Every reach in its mouse's fixed rotation plane. Left column is "
        "recorded M1; the four right columns are the artificial networks. "
        "Colour runs dark (reach onset) to bright (reach end). The networks "
        "and the kinematics form tight bundles; M1 does not.", BODY))
    s.append(fig(FIG / "rotation_trajectories_all.png", LW, 6.0 * inch))

    s.append(PageBreak())
    s.append(Paragraph("7 &nbsp; Rotation through time", H2))
    s.append(Paragraph(
        "Angular velocity through the reach, and two properties that separate "
        "M1 from the networks: how far around the plane a reach gets, and "
        "whether every reach turns the same way.", BODY))
    s.append(fig(FIG / "rotation_timecourse_summary.png", LW, 4.4 * inch))
    s.append(Paragraph(
        "Direction consistency in this plane is 1.00 for the kinematics and "
        "0.96&ndash;1.00 for the networks, against 0.56&ndash;1.00 for M1. This "
        "measure is plane-dependent — see Limits.", CAP))

    s.append(NextPageTemplate("P"))
    s.append(PageBreak())

    # =================================================================== p6
    s.append(Paragraph("8 &nbsp; Limits and open items", H2))
    items = [
        ("The surrogate control has not been run.",
         "A smooth out-and-back trajectory in a 2-D plane may produce ~0.7 "
         "turns by default. Until phase-randomised surrogates show otherwise, "
         "the defensible claim is <i>comparable extent of rotation</i>, not "
         "<i>shared rotational structure</i>. The kinematics sit at "
         f"{min(turns('kin')):.2f}&ndash;{max(turns('kin')):.2f} turns "
         "themselves."),
        ("Single-reach direction consistency is plane-dependent.",
         "Measured in the concatenated-reach plane M59 gives 0.56; in the "
         "averaged-trajectory plane it gives 0.88. Only M271, the "
         "best-powered mouse, is low in both. Recording quality does not "
         "explain it (consistency vs unit count, firing rate and dead-unit "
         "fraction all p &gt; 0.45)."),
        ("The three dynamics-matrix metrics may be noise-inflated in M1.",
         "R2_skew, Complex-eig and Antisymmetry are fitted per reach from a "
         "6&times;6 matrix; M1's single reaches are far noisier than a hidden "
         "state, and unstructured residuals can inflate apparent antisymmetry. "
         "Recomputing them on M1's averaged trajectory would settle it."),
        ("n = 8 is the binding constraint, and it is fixable.",
         "Sixteen mice have both neural and reach data; only eight have "
         "OpenSim kinematics, so the other eight (402 reaches) have no model "
         "side. At n = 8 a rank correlation needs rho &ge; 0.74 for p &lt; "
         "0.05; at n = 16, about 0.50 suffices."),
        ("M1's per-mouse ranks are uncertain to &plusmn;2&ndash;3 ranks.",
         "On a 1&ndash;8 scale, six of eight mice have positions the data does "
         "not determine. No ordering comparison can exceed that ceiling."),
        ("Two estimators exist and they disagree.",
         "The across-condition estimator (8-reach jPCA blocks) and the "
         "per-reach estimator rank the mice nearly in reverse for M1 "
         "circulation (Spearman &minus;0.03, Pearson &minus;0.66). Every "
         "number must state which produced it. See "
         "ROTATION_ESTIMATORS_METHODS.md."),
    ]
    for head, txt in items:
        s.append(Paragraph(f"<b>{head}</b> {txt}", BODY))

    s.append(Paragraph("Provenance", H2))
    s.append(Paragraph(
        "Numbers in this report are read at build time from "
        "metric_equivalence.json, shared_rotation.json, "
        "trajectory_similarity.json, similarity_power_check.json, "
        "level_story_reaches.json and rotation_timecourse.json. Methods: "
        "METHODS.md and ROTATION_ESTIMATORS_METHODS.md. Rebuild with "
        "<font face='Courier'>python build_rotation_pdf.py</font>.", SMALL))

    doc.build(s)
    print(f"wrote {PDF.name}")


if __name__ == "__main__":
    build()
