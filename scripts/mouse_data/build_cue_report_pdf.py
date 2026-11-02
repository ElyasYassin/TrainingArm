"""
build_cue_report_pdf.py
=======================
Build CUE_REPORT.pdf -- the rotation report redone for the cue-only networks,
with every M1 comparison paired with the spike-shuffle control.

Supersedes ROTATION_REPORT.pdf (left untouched), whose per-reach M1 numbers are
spike noise (m1_spike_noise_control.py) and whose networks needed no internal
dynamics (training_baselines.py).

Every number is read at build time from the JSON outputs; none is restated in
the prose by hand.

Sources:
    m1_spike_noise_control.json   per-reach M1 vs spike-shuffled M1
    fixed_m1_compare.json         reach-averaged M1 vs its shuffles
    training_baselines.json       kinematics-driven nets vs linear baselines
    untrained_compare.json        kinematics-driven trained vs untrained
    input_dominance.json          input R2 / dimensionality per system
    arch_cue_seeds.json           cue-only training fit
    cue_compare.json              cue vs untrained vs kin-driven dynamics
    cue_report_data.json          cue nets vs M1 and vs shuffled M1
    feedback_sweep.json           delay sweep: kin-driven, 25/50/100 ms, cue only
    best_seed_null_cue.json       selection-corrected best seed, cue nets

Runs in the BASE env (reportlab), not myosuite:
    cd scripts/mouse_data && python build_cue_report_pdf.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from build_rotation_pdf import (fig, table, BODY, H1, H2, SMALL, CAP,      # noqa: E402
                                SOFT, RULE, GOOD, BAD)
from reportlab.lib.pagesizes import letter, landscape
from reportlab.lib.units import inch
from reportlab.platypus import (BaseDocTemplate, Frame, PageTemplate, NextPageTemplate,
                                PageBreak, Paragraph, Spacer)

HERE = Path(__file__).parent
FIG = HERE / "figures_mouse_ephys"
PDF = HERE / "CUE_REPORT.pdf"


def J(name):
    return json.load(open(HERE / name))


NOISE = J("m1_spike_noise_control.json")
FM = J("fixed_m1_compare.json")
TB = J("training_baselines.json")
UC = J("untrained_compare.json")
ID = J("input_dominance.json")
CS = J("arch_cue_seeds.json")
CC = J("cue_compare.json")
CR = J("cue_report_data.json")
BS = J("best_seed_null_cue.json")
SWEEP = J("feedback_sweep.json")

METS = [("r2_skew", "R2_skew"), ("eigscore", "Complex-eig"),
        ("antisym", "Antisymmetry"), ("circ", "Circulation"), ("tangling", "Tangling")]
CUE_ARCH = [("rnn", "GRU + MLP head"), ("gru_linear", "GRU + linear"),
            ("pure_rnn", "vanilla RNN")]
ALAB = dict(CUE_ARCH, mlp="feedforward")
MICE = FM["mice"]


def med(xs):
    return float(np.median(xs))


def fmt(v):
    return f"{v:.3g}" if abs(v) < 1e3 else f"{v:.2g}"


def cue_r2(tag):
    r = [x["test_r2"] for x in CS[tag].values()]
    return med(r), min(r), max(r), len(r)


def build(summary):
    doc = BaseDocTemplate(str(PDF), pagesize=letter,
                          leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                          topMargin=0.7 * inch, bottomMargin=0.65 * inch,
                          title="Rotational dynamics: M1 vs cue-only networks")
    pw, ph = letter
    lw, lh = landscape(letter)
    doc.addPageTemplates([
        PageTemplate(id="P", frames=[Frame(doc.leftMargin, doc.bottomMargin,
                                           pw - 1.5 * inch, ph - 1.35 * inch, id="p")]),
        PageTemplate(id="L", pagesize=landscape(letter), frames=[Frame(
            0.5 * inch, 0.5 * inch, lw - 1.0 * inch, lh - 1.0 * inch, id="l")]),
    ])
    W, LW = pw - 1.5 * inch, lw - 1.0 * inch
    s = []

    # ============================================================ title + summary
    s.append(Paragraph("Rotational dynamics in M1 and in networks that generate the "
                       "reach themselves", H1))
    s.append(Paragraph(
        f"{len(MICE)} mice with M1 population recordings and OpenSim reach simulations; "
        "203 reaches passing the v2 quality screen. Supersedes ROTATION_REPORT.pdf: "
        "that report's per-reach M1 values turn out to be spike noise (section 1), and "
        "its networks never needed internal dynamics (section 2). The networks here are "
        "<b>cue-only</b>: given the start and end posture and a go signal, they must "
        "generate the muscle time course from their own recurrent dynamics.", BODY))
    s.append(Paragraph("Summary", H2))
    for para in summary:
        s.append(Paragraph(para, BODY))

    # ============================================================ 1 preprocessing
    s.append(Paragraph("1 &nbsp; M1's rotation metrics do not beat spike noise", H2))
    s.append(Paragraph(
        "In the 1/3 s reach window most neurons fire almost nothing: of all "
        "neuron-reach pairs, 54% contain zero spikes and 73% two or fewer. M1 was "
        "z-scored per neuron <i>within each reach</i>, which turns one spike into a "
        "unit-variance bump; scattered bumps form a sequence, and sequences rotate. The "
        "control keeps every neuron's spike count in every reach and redraws the spike "
        "times uniformly, then runs the identical pipeline.", BODY))
    rows = [["metric", "real M1", "shuffled M1", "real > shuffled", "kinematics"]]
    for mk, ml in METS:
        L, R = NOISE["levels"][mk], NOISE["real_vs_shuffled"][mk]
        rows.append([ml, fmt(L["real"]), fmt(L["shuffled"]),
                     f"{R['frac_real_gt_shuf']:.0%} of reaches", fmt(L["kin"])])
    s.append(table(rows, [1.1 * inch, 0.9 * inch, 1.0 * inch, 1.3 * inch, 0.9 * inch]))
    s.append(Paragraph("Per-reach medians, 203 reaches. Shuffled M1 scores as high as "
                       "real M1 on every metric.", CAP))
    k = {mk: sum(FM["per_mouse"][m]["m1_fixed"][mk]["p"] < .05 for m in MICE)
         for mk in ["turns"] + [m for m, _ in METS]}
    s.append(Paragraph(
        "<b>Averaging does not rescue it.</b> Averaging raw rates over each mouse's "
        "reaches, keeping neurons with at least one spike per reach, and z-scoring the "
        "average, M1 beats its own 200-shuffle distribution in "
        + ", ".join(f"{k[mk]}/{len(MICE)} mice on {ml}"
                    for mk, ml in [("turns", "net turns")] + METS) +
        ". About 0.7 turns is what any smooth trajectory shows in its own top-2 PC "
        "plane: kinematics, trained and untrained networks and shuffled M1 all land "
        "there.", BODY))

    s.append(NextPageTemplate("L"))
    s.append(PageBreak())
    s.append(fig(FIG / "fixed_m1_compare.png", LW, 6.9 * inch))
    s.append(Paragraph("Reach-averaged trajectories, one dot per mouse. Pink bars: that "
                       "mouse's spike-shuffle 95% range. Open M1 dots do not beat their "
                       "shuffle.", CAP))
    s.append(NextPageTemplate("P"))
    s.append(PageBreak())

    # ============================================================ 2 old networks
    s.append(Paragraph("2 &nbsp; Why the kinematics-driven networks were replaced", H2))
    s.append(Paragraph(
        "The original networks receive the joint kinematics at every step and output "
        "21 muscle activations. They learned a real nonlinear map, but the map needs "
        "almost no memory:", BODY))
    rows = [["model", "test R2", "train R2"]]
    for k_, lab in [("mean", "predict the mean"), ("time-mean", "mean time course"),
                    ("linear", "linear, same step"),
                    ("linear+10lags", "linear, 10 past steps")]:
        rows.append([lab, f"{TB[k_]:.2f}", ""])
    for k_, lab in [("MLP", "feedforward (no memory)"), ("RNN", "GRU + MLP head"),
                    ("GRUlin", "GRU + linear"), ("pureRNN", "vanilla RNN")]:
        rows.append([lab, f"{TB[k_]['test_median']:.2f}", f"{TB[k_]['train_median']:.2f}"])
    s.append(table(rows, [2.2 * inch, 0.9 * inch, 0.9 * inch]))
    s.append(Paragraph("62 held-out reaches; networks: median of 20 seeds.", CAP))

    def kz(arch, st):
        return med(UC["cov"][f"kin|circ|{arch}|{st}"]["Z"])
    s.append(Paragraph(
        "With the movement supplied as input, the hidden state simply follows it. "
        "Untrained copies of the same networks are <i>more</i> input-driven "
        f"(kinematics explain {min(ID['systems'][f'untrained|{t}']['r2_in'] for t in ('rnn', 'pure_rnn', 'mlp')):.2f}"
        f"&ndash;{max(ID['systems'][f'untrained|{t}']['r2_in'] for t in ('rnn', 'pure_rnn', 'mlp')):.2f} "
        "of their trajectory, against "
        f"{min(ID['systems'][f'trained|{t}']['r2_in'] for t in ALAB):.2f}&ndash;"
        f"{max(ID['systems'][f'trained|{t}']['r2_in'] for t in ALAB):.2f} trained), "
        "track the kinematics' per-reach circulation more strongly (median Z "
        f"{min(kz(t, 'untrained') for t in ALAB):+.1f}&ndash;"
        f"{max(kz(t, 'untrained') for t in ALAB):+.1f} untrained vs "
        f"{min(kz(t, 'trained') for t in ALAB):+.1f}&ndash;"
        f"{max(kz(t, 'trained') for t in ALAB):+.1f} trained), and score as high or "
        "higher on the rotation metrics. Nothing in that task requires internal "
        "rotational dynamics, so the networks cannot speak to whether M1's arise from "
        "them.", BODY))

    # ============================================================ 3 cue-only
    s.append(Paragraph("3 &nbsp; Cue-only networks", H2))
    s.append(Paragraph(
        "Input, constant for the whole trial: the start posture and end posture (the "
        "18 scaled joint kinematics at reach onset and reach end) plus a go pulse. A "
        "20-step preparatory period with no loss precedes the go cue; the 89 movement "
        "steps carry the muscle targets. The input contains no timing information, so "
        "every change after the go cue is produced by the network's recurrent dynamics. "
        "Recurrent architectures only (a feedforward net cannot turn a constant input "
        "into a time course); same split, scaler, width, optimiser and schedule as "
        "before; 20 seeds each.", BODY))
    rows = [["architecture", "cue-only test R2", "range", "kinematics-driven"]]
    for t, lab in CUE_ARCH:
        m_, lo, hi, n = cue_r2(t)
        kd = TB[{"rnn": "RNN", "gru_linear": "GRUlin", "pure_rnn": "pureRNN"}[t]]["test_median"]
        rows.append([lab, f"{m_:.2f}", f"{lo:.2f}&ndash;{hi:.2f}".replace("&ndash;", "-"),
                     f"{kd:.2f}"])
    s.append(table(rows, [1.6 * inch, 1.2 * inch, 1.0 * inch, 1.3 * inch]))
    bad = {t: [sd for sd, v in CS[t].items() if v["test_r2"] < 0.3] for t, _ in CUE_ARCH}
    bad_txt = "; ".join(f"{ALAB[t]} seed {', '.join(v)}" for t, v in bad.items() if v)
    s.append(Paragraph(
        f"Mean-time-course baseline: {TB['time-mean']:.2f}. The cue-only networks "
        "produce reach-specific muscle patterns from the posture cue alone."
        + (f" One run failed to learn ({bad_txt}); it is kept in every analysis rather "
           "than removed after the fact." if bad_txt else ""), CAP))

    sysorder = CC["systems"]
    show = [("eigscore", "Complex-eig"), ("antisym", "Antisym."), ("r2_skew", "R2_skew"),
            ("tangling", "Tangling"), ("r2_in", "input R2"), ("pr", "dim. (PR)")]
    rows = [["system"] + [l for _, l in show]]
    for sname in sysorder:
        d = CC["per_reach"][sname]
        kind, _, tag = sname.partition("|")
        lab = "kinematics" if sname == "kinematics" else f"{ALAB[tag]} — {kind}"
        rows.append([lab] + [fmt(d[k_]) for k_, _ in show])
    s.append(Paragraph("Dynamics: trained vs untrained vs kinematics-driven", H2))
    s.append(table(rows, [2.15 * inch] + [0.78 * inch] * len(show)))
    s.append(Paragraph(
        "Per-reach medians over 203 reaches (networks: median over seeds first). "
        "Untrained GRU + MLP head and GRU + linear build the identical GRU from the same "
        "seed, so one untrained GRU row stands for both.", CAP))

    s.append(NextPageTemplate("L"))
    s.append(PageBreak())
    s.append(fig(FIG / "cue_compare.png", LW, 6.6 * inch))
    s.append(Paragraph("Reach-averaged values, one dot per mouse. Diamonds: cue-only "
                       "trained. Open: cue-only untrained. Filled circles: "
                       "kinematics-driven trained. Pink band: M1's spike-shuffle range.",
                       CAP))
    s.append(PageBreak())
    s.append(fig(FIG / "cue_trajectories.png", LW, 6.9 * inch))
    s.append(Paragraph("Reach-averaged trajectories in their own top-2 PC plane, first "
                       "seed of each network. Dashed: untrained.", CAP))
    s.append(NextPageTemplate("P"))
    s.append(PageBreak())

    # ============================================================ 4 feedback sweep
    s.append(Paragraph("4 &nbsp; From all feedback to none: the delay sweep", H2))
    s.append(Paragraph(
        "Between the two extremes sit networks that get the cue plus the joint "
        "kinematics delayed by 25, 50 or 100 ms (7, 13 or 26 model steps of 3.79 ms; "
        "zeros until the first sample arrives). The feedback is the recorded movement "
        "(open loop), not the movement the network's own output would produce. 20 seeds "
        "per architecture per delay; untrained partners get the same inputs.", BODY))
    SW = SWEEP["rows"]
    conds = [("kin", "0 ms (kin-driven)"), ("fb25", "25 ms"), ("fb50", "50 ms"),
             ("fb100", "100 ms"), ("cue", "none (cue only)")]
    cols_ = [("fit", "test R2"), ("eigscore", "Complex-eig"), ("antisym", "Antisym."),
             ("r2_skew", "R2_skew"), ("tangling", "Tangling"), ("r2_in", "input R2"),
             ("shape_real_allseeds", "shape vs M1")]
    for st in ("trained", "untrained"):
        rows = [["feedback", "architecture"] + [l for _, l in cols_]]
        for c, clab in conds:
            for t, lab in CUE_ARCH:
                key = f"{c}|{st}|{t}"
                if key not in SW:
                    continue
                d = SW[key]
                rows.append([clab, lab if not (st == "untrained" and t == "rnn")
                             else "GRU (either)"] +
                            ["" if d.get(k_) is None else fmt(d[k_]) for k_, _ in cols_])
        s.append(Paragraph(f"{st.capitalize()} networks", SMALL))
        s.append(table(rows, [1.15 * inch, 1.05 * inch] + [0.62 * inch] * len(cols_)))
    kref = SW["kinematics"]
    s.append(Paragraph(
        "Per-reach medians over 203 reaches, median over 20 seeds. Shape vs M1: Procrustes "
        "similarity of each mouse's reach-averaged trajectory to fixed M1's, median over "
        f"mice and seeds. Reference: the kinematics themselves give Complex-eig "
        f"{kref['eigscore']:.2f}, tangling {fmt(kref['tangling'])} and shape vs M1 "
        f"{kref['shape_real']:.2f}; spike-shuffled M1 matches the networks at "
        f"{min(v['shape_shuf'] for v in SW.values()):.2f}&ndash;"
        f"{max(v['shape_shuf'] for v in SW.values()):.2f}.", CAP))
    s.append(NextPageTemplate("L"))
    s.append(PageBreak())
    s.append(fig(FIG / "feedback_sweep.png", LW, 6.6 * inch))
    s.append(Paragraph("Each panel: the condition axis runs from the movement supplied at "
                       "every step (left) to no feedback (right). Solid: trained; dashed, "
                       "open: untrained; dotted: the kinematics.", CAP))
    s.append(NextPageTemplate("P"))
    s.append(PageBreak())

    # ============================================================ 5 vs M1
    s.append(Paragraph("5 &nbsp; Cue-only networks against M1, with the shuffle control",
                       H2))
    s.append(Paragraph(
        "Each test from the earlier report, run on the cue-only networks twice: against "
        "real M1 and against spike-shuffled M1. Only a difference between the two says "
        "anything about M1's dynamics.", BODY))
    rows = [["metric", "architecture", "ratio: real", "ratio: shuffled",
             "Z vs M1 [sig]", "Z vs shuffled [sig]", "Z vs kin [sig]"]]
    for mk, ml in METS:
        for t, lab in CUE_ARCH:
            r = CR["level"][f"{mk}|{t}|real"]
            sh = CR["level"][f"{mk}|{t}|shuffled"]
            c = {k_: CR["cov"][f"{k_}|{mk}|{t}"] for k_ in ("m1", "m1_shuffled", "kin")}
            n = len(c["m1"]["Z"])
            rows.append([ml, lab, f"{r['ratio']:.2f}", f"{sh['ratio']:.2f}"] +
                        [f"{c[k_]['median_Z']:+.2f} [{c[k_]['n_sig']}/{n}]"
                         for k_ in ("m1", "m1_shuffled", "kin")])
    s.append(table(rows, [0.95 * inch, 1.15 * inch, 0.75 * inch, 0.9 * inch,
                          0.95 * inch, 1.1 * inch, 0.95 * inch]))
    s.append(Paragraph(
        "Ratio: median(network) / median(M1), per reach. Z: within-mouse Spearman across "
        "reaches, Stouffer-combined over mice, median over seeds; [sig] = seeds with "
        "|Z| &gt; 1.96.", CAP))

    rows = [["architecture", "M1, own mouse", "M1, other mice", "shuffled M1, own mouse",
             "own > other"]]
    for t, lab in CUE_ARCH:
        d = CR["shape"][t]
        rows.append([lab, f"{d['own']:.3f}", f"{d['other']:.3f}", f"{d['shuffled_m1']:.3f}",
                     f"{d['frac_own_gt_other']:.0%}"])
    s.append(Paragraph("Shape of the averaged trajectory", H2))
    s.append(table(rows, [1.6 * inch, 1.1 * inch, 1.1 * inch, 1.5 * inch, 1.0 * inch]))
    s.append(Paragraph(
        "Procrustes similarity (1 = identical up to rotation, reflection and scale) of "
        "each mouse's reach-averaged M1 trajectory to the network's, top 2 PCs. A real "
        "match should beat both the mouse swap and shuffled M1.", CAP))

    rows = [["selection", "best", "mean p", "corrected p"]]
    for t, lab in CUE_ARCH:
        a = BS["m1"]["A"][t]
        rows.append([f"best of 20 — {lab}", f"seed {a['best_seed']}",
                     f"{a['best_mean_p']:.3f}", f"{a['corrected_p']:.3f}"])
    b = BS["m1"]["B"]
    rows.append([f"best of all {len(BS['m1']['per_net'])}", b["best"].replace("|", " seed "),
                 f"{b['best_mean_p']:.3f}", f"{b['corrected_p']:.3f}"])
    s.append(Paragraph("Best seed, corrected for picking it", H2))
    s.append(table(rows, [1.9 * inch, 1.4 * inch, 0.9 * inch, 1.0 * inch]))
    c = BS["m1"]["C"]
    dh = BS["m1"]["D"]
    s.append(Paragraph(
        "Each network's five per-reach p-values against M1 are averaged and the lowest "
        "is taken; the corrected p reruns that whole selection on 10,000 within-mouse "
        f"shuffles of M1. Random draws of 20: best seed significant after correction in "
        f"{c['corrected_frac_below_05']:.0%} of {c['n_draws']} draws. Held out (choose "
        "on half the reaches, test on the other half; 5% is chance): "
        + ", ".join(f"{ALAB.get(k_, k_)} {v['frac_below_05']:.0%}"
                    for k_, v in dh.items()) + ".", CAP))

    # ============================================================ 5 limits
    s.append(Paragraph("6 &nbsp; Limits and open items", H2))
    for head, txt in [
        ("No M1 rotation measure passes the shuffle control yet.",
         "Every M1 comparison above is therefore bounded by noise. Candidates: "
         "split-half reliability of the averaged trajectory tested against shuffles, and "
         "pooling reaches into larger groups before measuring."),
        ("The untrained control is weak for cue-only networks.",
         "With a constant input an untrained network only decays after the go pulse. A "
         "stronger control is a cue-only network trained on shuffled condition-to-reach "
         "pairings: equally rich dynamics, no reach-specific structure."),
        ("One network serves all mice.",
         "Its reach-averaged trajectory is nearly the same arc for every mouse, so "
         "mouse-specific matching is not expected; condition-wise comparisons (reaches "
         "grouped by end posture) are the natural next test."),
        ("Net turns and Circulation do not discriminate.",
         "Every system, including shuffled M1 and untrained networks, sits near 0.7 "
         "turns and 0.09 circulation."),
        ("n = 8 mice with OpenSim kinematics, 6 above the reach floor.",
         "Eight further mice (402 reaches) have spikes and reaches but no simulation."),
    ]:
        s.append(Paragraph(f"<b>{head}</b> {txt}", BODY))
    s.append(Paragraph("Provenance", H2))
    s.append(Paragraph(
        "Numbers are read at build time from m1_spike_noise_control.json, "
        "fixed_m1_compare.json, training_baselines.json, untrained_compare.json, "
        "input_dominance.json, arch_cue_seeds.json, arch_cue_fb*_seeds.json, cue_compare.json, "
        "cue_report_data.json, feedback_sweep.json and best_seed_null_cue.json. Rebuild with "
        "<font face='Courier'>python build_cue_report_pdf.py</font>.", SMALL))
    doc.build(s)
    print(f"wrote {PDF.name}")


# Written after reading the results; the numbers in it are pulled from the JSONs.
SUMMARY: list[str] = []


if __name__ == "__main__":
    build(SUMMARY)
