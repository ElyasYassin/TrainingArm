"""
m1_alignment_fix.py
===================
Fix the residual M1<->model temporal misalignment, then re-run the reach-quality
correlation report on top of the fix.

The defect (measured, not assumed -- see check_alignment() below):
    The RNN/MLP see the OpenSim muscle_solution_*.sto / muscle_kinematics_*.csv
    pipeline, whose 89-sample "0.527 s" grid is a synthetic re-gridding of a
    FIXED 50-frame window starting at reach onset:
        start_time_kinematics_{gid} = 0.226667 s  (constant, all 524 reaches)
        end_time_kinematics_{gid}   = 0.560000 s  (constant)  -> 0.3333 s = 50 frames
    and the clip itself always begins exactly 0.226667 s before reach onset
    (clip_dur - reach_dur = 0.660000 s for all 524 reaches), so start_time IS
    the reach onset and end_time is onset + 1/3 s -- NOT reachEnd.

    Meanwhile rotation_m1_rebuilt.m1_reach() windows M1 to the TRUE reach,
    [reachInit, reachEnd], whose duration varies (p10-p90 0.107-0.657 s,
    median 0.253 s; 39% of reaches run longer than 1/3 s).

    Both are then resampled to T=50 and compared as jPCA conditions -> the two
    populations span DIFFERENT physical time spans, by a per-reach factor of
    ~0.3x to ~2x. That is the residual half of [[m1-raster-alignment-artifact]]:
    the +/-1 s reachMax-centred .mat problem was already fixed when
    traj_by_mouse.pkl was built, this one was not.

The fix:
    Window M1 to [reach onset, reach onset + 1/3 s] in ephys seconds via the
    exact 150 fps key -- the identical physical interval the model input covers.
    Nothing else changes: same spikes, same 10 ms bins, same Gaussian smoothing,
    same z-scoring, same resample to T=50, same rotation_metrics.analyse_data,
    same reach sets, same schemes. The RNN/MLP hidden states are reused verbatim
    from traj_by_mouse.pkl, so the old->new delta is attributable to the M1
    window alone.

Outputs:
    traj_by_mouse_aligned.pkl      M1 rebuilt on the model's window
    aligned_permouse.pkl / aligned_chunks_K{10,5}.pkl    metric caches
    report_summary_aligned.json    every r / p / rho / n, 4 variants
    figures_mouse_ephys/report_aligned_<scheme>.png/.svg
    figures_mouse_ephys/report_aligned_delta.png/.svg

Run in the myosuite env:
    cd scripts/mouse_data && python m1_alignment_fix.py
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from arch_rotation_corr import TIMES, MIN_REACHES, resample
from reach_quality import load_quality
from rotation_m1_rebuilt import (
    spikes_by_mouse, _zscore, BIN, SIG_BINS, FPS, raw as REACHES_RAW,
)
from scipy.ndimage import gaussian_filter1d

# report machinery, reused verbatim so the code path is identical
from metric_correlation_report_qc import (
    METRICS, PAIRS, SYSTEMS, SCHEMES, _analyse, corr, panel, scheme_points,
    C_MLP, C_RNN, C_GREEN,
)

HERE = Path(__file__).parent
OUT = HERE / "figures_mouse_ephys"; OUT.mkdir(exist_ok=True)

# The window the OpenSim pipeline actually solved: 50 frames from reach onset.
MODEL_WIN = 50.0 / FPS          # 0.333333 s
CLIP_START_OFFSET = 0.226667    # start_time_kinematics, constant over all reaches
VARIANTS = ("all", "keep")


# ── reach onset in ephys seconds (exact 150 fps key) ─────────────────────────
def _onset_ephys():
    out = {}
    for k in REACHES_RAW["index"]:
        gid = int(REACHES_RAW["index"][k])
        em = float(REACHES_RAW["reachMax_ephys"][k])
        rmax = float(REACHES_RAW["reachMax"][k])
        out[gid] = em + (float(REACHES_RAW["reachInit"][k]) - rmax) / FPS
    return out


ONSET = _onset_ephys()


def m1_model_window(mouse, gid):
    """M1 rates over [onset, onset + 1/3 s] -- the model's physical interval."""
    t0 = ONSET.get(gid)
    if t0 is None:
        return None
    edges = np.arange(t0, t0 + MODEL_WIN + BIN, BIN)
    if len(edges) < 6:
        return None
    units = spikes_by_mouse[str(mouse)]
    if not units:
        return None
    M = np.empty((len(edges) - 1, len(units)))
    for j, sp in enumerate(units):
        c, _ = np.histogram(sp, bins=edges)
        M[:, j] = c / BIN
    return gaussian_filter1d(M, SIG_BINS, axis=0) if SIG_BINS > 0 else M


# ── evidence for the diagnosis (printed, cheap, no extra deps) ───────────────
def check_alignment():
    """Verify the constants this fix rests on, straight from the data files."""
    sim = HERE / "SimulationResults"
    sts, ens, gaps, rdur = [], [], [], []
    meta = {}
    for k in REACHES_RAW["index"]:
        gid = int(REACHES_RAW["index"][k])
        meta[gid] = ((float(REACHES_RAW["reachEnd"][k])
                      - float(REACHES_RAW["reachInit"][k])) / FPS)
    for kin_p in sim.glob("*/kinematics_*.csv"):
        tag = kin_p.stem.split("_")[-1]
        if not tag.isdigit():
            continue
        gid = int(tag)
        st_p = kin_p.parent / f"start_time_kinematics_{gid}.csv"
        en_p = kin_p.parent / f"end_time_kinematics_{gid}.csv"
        if gid not in meta or not (st_p.exists() and en_p.exists()):
            continue
        try:
            t = np.loadtxt(kin_p, delimiter=",", skiprows=1, usecols=0)
            s = float(st_p.read_text().split(",")[0])
            e = float(en_p.read_text().split(",")[0])
        except Exception:
            continue
        sts.append(s); ens.append(e)
        gaps.append((t[-1] - t[0]) - meta[gid]); rdur.append(meta[gid])
    sts, ens, gaps, rdur = map(np.asarray, (sts, ens, gaps, rdur))
    print(f"alignment check over {len(sts)} reaches")
    print(f"  start_time_kinematics : {sts.min():.6f} .. {sts.max():.6f} "
          f"({len(np.unique(sts.round(6)))} unique)")
    print(f"  end_time_kinematics   : {ens.min():.6f} .. {ens.max():.6f} "
          f"({len(np.unique(ens.round(6)))} unique)")
    print(f"  model window          : {np.median(ens - sts):.6f} s "
          f"(= {np.median(ens - sts) * FPS:.1f} frames)")
    print(f"  clip_dur - reach_dur  : {gaps.min():.6f} .. {gaps.max():.6f} "
          f"-> start_time is the reach onset")
    print(f"  true reach duration   : p10={np.percentile(rdur, 10):.3f} "
          f"med={np.median(rdur):.3f} p90={np.percentile(rdur, 90):.3f} s; "
          f"{np.mean(rdur > MODEL_WIN) * 100:.0f}% exceed the model window")
    return float(np.median(ens - sts))


# ── aligned trajectory cache ─────────────────────────────────────────────────
def build_aligned_traj():
    cache = HERE / "traj_by_mouse_aligned.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    src = HERE / "traj_by_mouse.pkl"
    if not src.exists():
        raise SystemExit("traj_by_mouse.pkl missing - run metric_correlation_report.py first")
    old = pickle.load(open(src, "rb"))
    traj, dropped = {}, 0
    for m in sorted(old, key=int):
        d = {}
        for gid, rec in old[m].items():
            M = m1_model_window(m, gid)
            if M is None:
                dropped += 1
                continue
            d[gid] = {"rnn": rec["rnn"], "mlp": rec["mlp"],
                      "m1_new": _zscore(resample(M))}
        if len(d) >= MIN_REACHES:
            traj[m] = d
        print(f"  aligned traj M{m}: {len(d)}/{len(old[m])} reaches")
    if dropped:
        print(f"  ({dropped} reaches dropped - no usable spike window)")
    pickle.dump(traj, cache.open("wb"))
    return traj


def gid_sets(traj):
    qc = load_quality()
    sets = {}
    for variant in VARIANTS:
        d = {}
        for m, reaches in traj.items():
            gids = sorted(reaches)
            if variant == "keep":
                gids = [g for g in gids if qc.get(g) == 1]
            if len(gids) >= MIN_REACHES:
                d[m] = gids
            else:
                print(f"  [{variant}] M{m}: only {len(gids)} reaches -> dropped")
        sets[variant] = d
    return sets


def per_mouse_rows(traj, sets):
    cache = HERE / "aligned_permouse.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    out = {}
    for variant in VARIANTS:
        rows = []
        print(f"\nper-mouse metrics [aligned, {variant}]:")
        for m in sorted(sets[variant], key=int):
            gids = sets[variant][m]
            vals, diag = _analyse(traj, m, gids)
            if vals is None:
                print(f"  M{m}: analyse_data returned None -> skipped"); continue
            rows.append({"mouse": m, "n_reaches": len(gids), "vals": vals, "diag": diag})
            print(f"  M{m}: n={len(gids):>3}  m1_eig={vals['eigscore']['m1_new']:.3f} "
                  f"rnn_eig={vals['eigscore']['rnn']:.3f} mlp_eig={vals['eigscore']['mlp']:.3f}")
        out[variant] = rows
    pickle.dump(out, cache.open("wb"))
    return out


def chunk_rows(traj, sets, K):
    cache = HERE / f"aligned_chunks_K{K}.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    out = {}
    for variant in VARIANTS:
        pts = []
        print(f"\nchunk metrics [aligned, {variant}, K={K}]:")
        for m in sorted(sets[variant], key=int):
            gids = sets[variant][m]
            n_ch = len(gids) // K
            for c in range(n_ch):
                vals, _ = _analyse(traj, m, gids[c * K:(c + 1) * K])
                if vals is not None:
                    pts.append({"mouse": m, "vals": vals})
            print(f"  M{m}: {n_ch} chunk(s) of {K}  (from {len(gids)} reaches)")
        out[variant] = pts
    pickle.dump(out, cache.open("wb"))
    return out


# ── figures ──────────────────────────────────────────────────────────────────
def make_figure(scheme, variant, rows, chunks, summary):
    fig, axes = plt.subplots(len(METRICS), 3, figsize=(12, 3.0 * len(METRICS)))
    n_mice = len({r["mouse"] for r in rows})
    for i, (mkey, mlab) in enumerate(METRICS):
        pts = scheme_points(scheme, rows, chunks, mkey)
        for j, (xk, yk, xlab, ylab, color) in enumerate(PAIRS):
            res = panel(axes[i, j], pts, mkey, xk, yk, xlab, ylab, color,
                        colour_by_mouse=scheme.startswith("chunks"))
            if res:
                summary.append(dict(align="fixed", variant=variant, scheme=scheme,
                                    metric=mlab, pair=f"{xlab}-{ylab}", **res))
        axes[i, 0].set_ylabel(f"{mlab}\n(y = M1)", fontsize=9)
    desc = {"all8": f"one point per mouse (n={n_mice})",
            "no_outlier": "per mouse, M271 dropped",
            "extremes": "per mouse, 2 lowest + 2 highest M1",
            "chunks10": "groups of 10 reaches, coloured by mouse",
            "chunks5": "groups of 5 reaches, coloured by mouse"}[scheme]
    tag = "GOOD reaches only (useData==1)" if variant == "keep" else "all reaches"
    fig.suptitle(f"Rotation-metric correlations — {scheme}: {desc}\n"
                 f"{tag} — M1 aligned to the model window [onset, onset+1/3 s]",
                 fontsize=13, y=1.0)
    plt.tight_layout()
    for ext in ("png", "svg"):
        plt.savefig(OUT / f"report_aligned_{scheme}_{variant}.{ext}", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved report_aligned_{scheme}_{variant}.png/.svg")


def delta_figure(summary, old_summary):
    """Effect of the alignment fix, holding the reach set fixed."""
    new = {(s["variant"], s["scheme"], s["metric"], s["pair"]): s for s in summary}
    old = {(s["variant"], s["scheme"], s["metric"], s["pair"]): s for s in old_summary}
    keys = sorted(set(new) & set(old))
    if not keys:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.4))
    for ax, variant, title in zip(axes, VARIANTS,
                                  ("all reaches", "good reaches (useData==1)")):
        ks = [k for k in keys if k[0] == variant]
        lim = 1.05
        ax.plot([-lim, lim], [-lim, lim], color="0.75", lw=1, ls="--", zorder=1)
        ax.axhline(0, color="0.85", lw=0.8); ax.axvline(0, color="0.85", lw=0.8)
        n_sig_o = n_sig_n = n_flip = 0
        for k in ks:
            o, nn = old[k], new[k]
            col = {"MLP-M1": C_MLP, "RNN-M1": C_RNN, "RNN-MLP": C_GREEN}[k[3]]
            sig = (o["p"] < 0.05) or (nn["p"] < 0.05)
            ax.scatter(o["r"], nn["r"], s=46, color=col, alpha=0.85,
                       edgecolor="black" if sig else "white", linewidth=0.8, zorder=3)
            n_sig_o += o["p"] < 0.05; n_sig_n += nn["p"] < 0.05
            n_flip += np.sign(o["r"]) != np.sign(nn["r"])
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        ax.set_xlabel("Pearson r — M1 on the true reach window", fontsize=10)
        ax.set_ylabel("Pearson r — M1 on the model window (aligned)", fontsize=10)
        ax.set_title(f"{title}\n{len(ks)} tests — {n_flip} change sign; "
                     f"{n_sig_o} sig. before, {n_sig_n} sig. after", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=0.2, ls="--")
    for lab, col in (("MLP-M1", C_MLP), ("RNN-M1", C_RNN), ("RNN-MLP", C_GREEN)):
        axes[0].scatter([], [], s=46, color=col, label=lab)
    axes[0].scatter([], [], s=46, facecolor="none", edgecolor="black", label="p<0.05 in either")
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("Effect of the M1 alignment fix on every rotation-metric correlation", fontsize=13)
    plt.tight_layout()
    for ext in ("png", "svg"):
        plt.savefig(OUT / f"report_aligned_delta.{ext}", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("Saved report_aligned_delta.png/.svg")


# ── main ─────────────────────────────────────────────────────────────────────
def main():
    win = check_alignment()
    if abs(win - MODEL_WIN) > 1e-4:
        print(f"WARNING: measured model window {win:.6f} != assumed {MODEL_WIN:.6f}")

    print("\nbuilding M1 on the model window ...")
    traj = build_aligned_traj()
    sets = gid_sets(traj)
    for v in VARIANTS:
        print(f"  variant '{v}': {len(sets[v])} mice, "
              f"{sum(len(g) for g in sets[v].values())} reaches")

    rows = per_mouse_rows(traj, sets)
    chunks = {K: chunk_rows(traj, sets, K) for K in (10, 5)}

    summary = []
    for variant in VARIANTS:
        ch = {K: chunks[K][variant] for K in (10, 5)}
        for scheme in SCHEMES:
            make_figure(scheme, variant, rows[variant], ch, summary)

    old_summary = json.load(open(HERE / "report_summary_qc.json"))["summary"]
    delta_figure(summary, old_summary)

    json.dump({"summary": summary, "per_mouse": {v: rows[v] for v in VARIANTS}},
              open(HERE / "report_summary_aligned.json", "w"), indent=1)
    print(f"\nWrote report_summary_aligned.json ({len(summary)} correlation rows)")

    # ── how much did M1's own metrics move? ──────────────────────────────────
    old_pm = json.load(open(HERE / "report_summary_qc.json"))["per_mouse"]
    print("\n--- M1's own metrics: true-reach window -> model window ---")
    for variant in VARIANTS:
        o = {r["mouse"]: r for r in old_pm[variant]}
        n = {r["mouse"]: r for r in rows[variant]}
        common = sorted(set(o) & set(n), key=int)
        print(f"  [{variant}]  n={len(common)} mice")
        for mk, mlab in METRICS:
            a = np.array([o[m]["vals"][mk]["m1_new"] for m in common], float)
            b = np.array([n[m]["vals"][mk]["m1_new"] for m in common], float)
            ok = np.isfinite(a) & np.isfinite(b)
            rr = pearsonr(a[ok], b[ok])[0] if ok.sum() >= 3 else np.nan
            print(f"    {mlab:<14} old={np.nanmean(a):9.3f}  new={np.nanmean(b):9.3f}  "
                  f"(old↔new r={rr:+.2f})")

    # ── the comparison table ─────────────────────────────────────────────────
    new_i = {(s["variant"], s["scheme"], s["metric"], s["pair"]): s for s in summary}
    old_i = {(s["variant"], s["scheme"], s["metric"], s["pair"]): s for s in old_summary}
    for variant in VARIANTS:
        print(f"\n===== {variant.upper()} reaches: M1 true-reach window vs model window =====")
        print(f"{'scheme':<10}{'metric':<13}{'pair':<9}"
              f"{'r_old':>7}{'p_old':>7}  |{'r_new':>7}{'p_new':>7}{'n':>5}  {'note':>6}")
        for scheme in SCHEMES:
            for _, mlab in METRICS:
                for pair in ("MLP-M1", "RNN-M1", "RNN-MLP"):
                    k = (variant, scheme, mlab, pair)
                    a, b = old_i.get(k), new_i.get(k)
                    if not (a and b):
                        continue
                    note = "SIGN" if np.sign(a["r"]) != np.sign(b["r"]) else ""
                    if (a["p"] < 0.05) != (b["p"] < 0.05):
                        note += "*"
                    print(f"{scheme:<10}{mlab:<13}{pair:<9}"
                          f"{a['r']:>+7.2f}{a['p']:>7.3f}  |"
                          f"{b['r']:>+7.2f}{b['p']:>7.3f}{b['n']:>5}  {note:>6}")

    # ── headline counts ──────────────────────────────────────────────────────
    print("\n===== significant (p<0.05) tests =====")
    print(f"{'':<28}{'M1<->model':>12}{'RNN<->MLP':>12}")
    for label, idx in (("true-reach window", old_i), ("model window (aligned)", new_i)):
        for variant in VARIANTS:
            m1 = sum(1 for k, s in idx.items()
                     if k[0] == variant and k[3] in ("MLP-M1", "RNN-M1") and s["p"] < 0.05)
            m1n = sum(1 for k in idx if k[0] == variant and k[3] in ("MLP-M1", "RNN-M1"))
            rm = sum(1 for k, s in idx.items()
                     if k[0] == variant and k[3] == "RNN-MLP" and s["p"] < 0.05)
            rmn = sum(1 for k in idx if k[0] == variant and k[3] == "RNN-MLP")
            print(f"{label + ', ' + variant:<28}{f'{m1}/{m1n}':>12}{f'{rm}/{rmn}':>12}")


if __name__ == "__main__":
    main()
