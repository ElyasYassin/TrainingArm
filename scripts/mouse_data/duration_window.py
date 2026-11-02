"""
duration_window.py
==================
Redo the success-vs-failure tangling test with DURATION-AWARE windows.

Every earlier analysis used a fixed window, onset + 1/3 s. Failed reaches are
shorter (onset->end median ~40 frames vs ~60-100 for successes), so that window
covers the whole failed reach and only the first part of a successful one, and
tangling tracks duration (training_adequacy.py: short > long, Z +2.5). Here each
reach is TIME-NORMALISED between behavioural landmarks, so every reach
contributes the same phase:

  outreach   onset -> reachMax (peak extension), 50 points. Peak always falls
             inside the simulated 1/3 s (6-48 of 50 frames) and has the same
             timing for both outcomes (median 18-21 frames), so this window
             exists for EVERY system: M1, kinematics, muscles, networks.
  full       onset -> reachEnd, 50 points. M1 only: the OpenSim kinematics
             (and hence muscles / networks) stop at onset + 1/3 s.

M1: 10 ms bins over [start - 0.1 s, stop + 0.1 s], Gaussian smoothing (sigma
SIG_BINS, as everywhere), sampled at 50 time-normalised points; same units as
the fixed-window cache (mean >= 1 spike per reach). Kinematics / muscles /
hidden states: interpolated at the same normalised points along the 89-step
simulated window (frame f = step f / 50 x 88). Networks: delay 50 (fb50only),
5 architectures x 5 seeds, trained and untrained (same init).

Tests (success_vs_fail.py machinery; failure minus success, log tangling,
equal-n group averages, label-shuffle null, Stouffer over mice):
  A  success vs failure, per window, M1 raw (+ soft-normalised), kin, muscles, nets
  B  short vs long reaches regardless of outcome (median split by onset->end
     duration), per window: has time-normalisation removed the duration effect?
  C  tangling level per system in the outreach window (does the M1 < nets <
     muscles ordering survive the new window?)

Default tangling: K 6, eps 0.1, median Q (tangling-median-only).

Output: duration_window.json, figures_mouse_ephys/duration_window.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python duration_window.py
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from scipy.stats import norm as zdist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_common import DEVICE, load_reaches_by_mouse, neural_mice     # noqa: E402
from arch_cue_train import delayed_only_inputs, PREP                   # noqa: E402
from m1_alignment_fix import REACHES_RAW, FPS, ONSET                   # noqa: E402
from rotation_m1_rebuilt import spikes_by_mouse, BIN, SIG_BINS         # noqa: E402
from fixed_m1_compare import m1_counts                                 # noqa: E402
from tangling_compare import CLS, rangenorm                            # noqa: E402
from tangling_robust import tangling                                   # noqa: E402
from metrics_vs_untrained import UNTR                                  # noqa: E402

T, PAD, SIM_FRAMES, SIM_STEPS = 50, 0.1, 50, 89
SEEDS = [42, 1, 7, 123, 2024]
ARCHS = [("rnn", "GRU+MLP"), ("gru_linear", "GRU+lin"), ("lstm", "LSTM"),
         ("pure_rnn", "vanilla RNN"), ("mlp", "MLP")]
WINDOWS = ("fixed", "outreach", "full")
V = (6, 0.1, "median")
N_DRAW, N_PERM, N_PERM_SYS = 200, 500, 200
OUT = HERE / "duration_window.json"
FIG = HERE / "figures_mouse_ephys"
rng = np.random.default_rng(31)
G2K = {int(REACHES_RAW["index"][k]): k for k in REACHES_RAW["index"]}


def frames(g, col):
    k = G2K[g]
    return float(REACHES_RAW[col][k] - REACHES_RAW["reachInit"][k])


def is_success(g):
    return str(REACHES_RAW["behaviors"][G2K[g]]) == "success"


# ------------------------------------------------------------------ windowing
def m1_window(units, t0, t1):
    """smoothed rates (Hz) at T time-normalised points in [t0, t1]."""
    edges = np.arange(t0 - PAD, t1 + PAD + BIN, BIN)
    C = np.stack([np.histogram(sp, bins=edges)[0] for sp in units], 1) / BIN
    R = gaussian_filter1d(C.astype(float), SIG_BINS, axis=0)
    centres = (edges[:-1] + edges[1:]) / 2
    return interp1d(centres, R, axis=0)(np.linspace(t0, t1, T))


def sim_window(X, f_end):
    """(89, d) array over the simulated 1/3 s -> T points between frame 0 and f_end."""
    s_end = min(f_end, SIM_FRAMES) / SIM_FRAMES * (SIM_STEPS - 1)
    return interp1d(np.arange(len(X)), X, axis=0)(np.linspace(0, s_end, T))


def build():
    D = pickle.load(open(HERE / "within_mouse_split_cache.pkl", "rb"))
    mice, gids = D["mice"], D["gids"]
    bm = load_reaches_by_mouse(keep_mice=neural_mice())
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    S = {w: {} for w in WINDOWS}
    for nm in ("M1", "kinematics", "muscles"):
        S["fixed"][nm] = D["sys"][nm]
    S["outreach"]["M1"], S["full"]["M1"] = {}, {}
    for m in mice:
        units = [np.asarray(u, float) for u in spikes_by_mouse[str(m)]]
        Cs = m1_counts(m, gids[m])
        ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= 1.0)[0]
        units = [units[j] for j in ku]
        for w, col in (("outreach", "reachMax"), ("full", "reachEnd")):
            S[w]["M1"][m] = np.stack([m1_window(units, ONSET[g], ONSET[g] + frames(g, col) / FPS)
                                      for g in gids[m]]).astype(np.float32)
    for nm, i in (("kinematics", 2), ("muscles", 1)):
        S["outreach"][nm] = {m: np.stack([sim_window(bm[m][g][i], frames(g, "reachMax")) for g in gids[m]])
                             for m in mice}
    Xm = {m: np.stack([scaler.transform(bm[m][g][0]).astype(np.float32) for g in gids[m]]) for m in mice}
    peak = {m: [frames(g, "reachMax") for g in gids[m]] for m in mice}
    for tag, _ in ARCHS:
        for trained in (True, False):
            t = tag if trained else UNTR.get(tag, tag)
            key = f"{tag}|{'trained' if trained else 'untrained'}"
            for s in SEEDS:
                torch.manual_seed(s)
                np.random.seed(s)
                n = CLS[t](18, 21).to(DEVICE)
                if trained:
                    n.load_state_dict(torch.load(HERE / f"arch_fb50only_{t}_seed{s}.pt",
                                                 map_location=DEVICE, weights_only=True))
                n.eval()
                for m in mice:
                    Ut = torch.from_numpy(delayed_only_inputs(Xm[m], 50)).to(DEVICE)
                    with torch.no_grad():
                        H = (n._hidden(Ut) if t == "mlp" else n.rnn(Ut)[0]).cpu().numpy()[:, PREP:]
                    S["outreach"].setdefault(f"{key}|{s}", {})[m] = np.stack(
                        [sim_window(h, p) for h, p in zip(H, peak[m])]).astype(np.float32)
                    S["fixed"].setdefault(f"{key}|{s}", {})[m] = D["sys"][f"{key}|{s}"][m] \
                        if f"{key}|{s}" in D["sys"] else None
        print(f"   {tag} done", flush=True)
    for k in [k for k, v in S["fixed"].items() if any(x is None for x in v.values())]:
        del S["fixed"][k]
    return mice, gids, S


# ------------------------------------------------------------------ tests
def logT(R, idx, name, soft=False):
    A = R[idx].mean(0)
    if name == "M1":
        A = rangenorm(A, 5.0) if soft else A
    else:
        A = rangenorm(A)
    return np.log(tangling(A, *V))


def group_test(R, a, b, name, n_perm, soft=False, draws=N_DRAW):
    """equal-n mean of logT(b) - logT(a); null = labels shuffled."""
    n = min(len(a), len(b))

    def diff(a_, b_, d):
        return float(np.mean([logT(R, rng.choice(b_, n, replace=False), name, soft)
                              - logT(R, rng.choice(a_, n, replace=False), name, soft) for _ in range(d)]))
    obs = diff(a, b, draws)
    pool = np.concatenate([a, b])
    null = np.array([diff(*np.split(rng.permutation(pool), [len(a)]), 10) for _ in range(n_perm)])
    return dict(diff=obs, p=float((np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1)),
                null_sd=float(null.std()), n=int(n))


def stouffer(rows):
    z = [np.sign(r["diff"]) * zdist.isf(r["p"] / 2) for r in rows]
    Z = float(np.sum(z) / np.sqrt(len(z)))
    return dict(Z=Z, p=float(2 * zdist.sf(abs(Z))), k=len(z), n_pos=int(sum(r["diff"] > 0 for r in rows)))


def systems(S, w):
    """M1, kinematics, muscles, and net groups as lists of per-seed arrays."""
    out = {nm: [S[w][nm]] for nm in ("M1", "kinematics", "muscles") if nm in S[w]}
    for tag, _ in ARCHS:
        for tr in ("trained", "untrained"):
            arr = [S[w][f"{tag}|{tr}|{s}"] for s in SEEDS if f"{tag}|{tr}|{s}" in S[w]]
            if arr:
                out[f"{tag}|{tr}"] = arr
    return out


def main():
    t0 = time.time()
    mice, gids, S = build()
    print(f"built ({time.time() - t0:.0f}s)", flush=True)
    succ = {m: np.array([is_success(g) for g in gids[m]]) for m in mice}
    dur = {m: np.array([frames(g, "reachEnd") for g in gids[m]]) for m in mice}
    sv = [m for m in mice if succ[m].sum() >= 3 and (~succ[m]).sum() >= 3]
    res = {"mice": mice, "sv_mice": sv, "A": {}, "B": {}, "C": {}}

    for w in WINDOWS:
        sysd = systems(S, w)
        A, B = {}, {}
        for nm, arrs in sysd.items():
            is_m1 = nm == "M1"
            A[nm] = {}
            for soft in ((False, True) if is_m1 else (False,)):
                key = nm + ("|soft" if soft else "")
                rows = {}
                for m in sv:
                    a, b = np.where(succ[m])[0], np.where(~succ[m])[0]
                    if is_m1 or nm in ("kinematics", "muscles"):
                        rows[m] = group_test(arrs[0][m], a, b, nm, N_PERM if is_m1 else N_PERM_SYS, soft)
                    else:          # nets: per seed, then mean diff and Stouffer of seed-mean
                        per = [group_test(R[m], a, b, nm, 40, draws=40) for R in arrs]
                        rows[m] = dict(diff=float(np.mean([r["diff"] for r in per])),
                                       p=float(np.median([r["p"] for r in per])),
                                       seeds=[r["diff"] for r in per])
                A[key] = dict(per_mouse=rows, stouffer=stouffer(list(rows.values())))
            if nm in ("M1", "kinematics", "muscles"):
                rows = {}
                for m in mice:
                    o = np.argsort(dur[m])
                    h = len(o) // 2
                    rows[m] = group_test(arrs[0][m], o[-h:], o[:h], nm, N_PERM_SYS)   # short - long
                B[nm] = dict(per_mouse=rows, stouffer=stouffer(list(rows.values())))
        res["A"][w], res["B"][w] = A, B
        res["C"][w] = {nm: {m: float(np.exp(np.median([logT(R[m], np.arange(len(R[m])), nm) for R in arrs])))
                            for m in mice} for nm, arrs in sysd.items()}
        print(f"{w} done ({time.time() - t0:.0f}s)", flush=True)
    json.dump(res, OUT.open("w"), indent=1)
    report(res)
    figure(res)


def report(res):
    lab = dict(ARCHS)
    for w in WINDOWS:
        print(f"\n================ window: {w}")
        A, B, C = res["A"][w], res["B"][w], res["C"][w]
        print(" A  failure - success, log tangling (Stouffer over mice)")
        for k, r in A.items():
            pm = "  ".join(f"M{m} {v['diff']:+.2f}" for m, v in r["per_mouse"].items())
            st = r["stouffer"]
            name = k if "|" not in k or k.endswith("soft") else f"{lab[k.split('|')[0]]} {k.split('|')[1]}"
            print(f"   {name:22s} Z {st['Z']:+.2f} p {st['p']:.3f} ({st['n_pos']}/{st['k']} +)   {pm}")
        print(" B  short - long reaches (any outcome)")
        for k, r in B.items():
            st = r["stouffer"]
            print(f"   {k:22s} Z {st['Z']:+.2f} p {st['p']:.3f} ({st['n_pos']}/{st['k']} +)   "
                  + "  ".join(f"M{m} {v['diff']:+.2f}" for m, v in r["per_mouse"].items()))
        print(" C  tangling level, median over mice (nets: median over seeds)")
        for k, v in C.items():
            print(f"   {k:22s} {np.median(list(v.values())):.3f}")


def figure(res):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    ax = axes[0]
    for j, w in enumerate(WINDOWS):
        r = res["A"][w]["M1"]["per_mouse"]
        ms = list(r)
        x = np.arange(len(ms)) + (j - 1) * .25
        ax.errorbar(x, [r[m]["diff"] for m in ms], yerr=[1.96 * r[m]["null_sd"] for m in ms], fmt="o",
                    capsize=3, color=["k", "#2b8cbe", "#d1660d"][j],
                    label=f"{w} (Z {res['A'][w]['M1']['stouffer']['Z']:+.2f})")
    ax.axhline(0, color="#888", lw=1)
    ax.set_xticks(range(len(res["sv_mice"])))
    ax.set_xticklabels([f"M{m}" for m in res["sv_mice"]])
    ax.set_ylabel("M1 log tangling, failure − success")
    ax.set_title("M1 failure − success by window (bars = 95% null)", loc="left", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax = axes[1]
    for j, w in enumerate(WINDOWS):
        B = res["B"][w]
        ks = list(B)
        ax.bar(np.arange(len(ks)) + (j - 1) * .27, [B[k]["stouffer"]["Z"] for k in ks], .25,
               color=["k", "#2b8cbe", "#d1660d"][j], label=w)
    ax.axhspan(-1.96, 1.96, color="#eee", zorder=0)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["M1", "kinematics", "muscles"])
    ax.set_ylabel("short − long, Stouffer Z")
    ax.set_title("Duration effect after time-normalising", loc="left", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax = axes[2]
    for j, w in enumerate(("fixed", "outreach")):
        A = res["A"][w]
        ks = [k for k in A if k not in ("M1|soft",)]
        ax.bar(np.arange(len(ks)) + (j - .5) * .38, [A[k]["stouffer"]["Z"] for k in ks], .36,
               color=["k", "#2b8cbe"][j], label=w)
    ax.axhspan(-1.96, 1.96, color="#eee", zorder=0)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([k.replace("|trained", "").replace("|untrained", " un").replace("gru_linear", "GRU+lin")
                        for k in ks], rotation=60, fontsize=7, ha="right")
    ax.set_ylabel("failure − success, Stouffer Z")
    ax.set_title("All systems: fixed vs outreach window", loc="left", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=.2)
    fig.suptitle("Delay 50, v2 reaches: success vs failure with duration-aware windows", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"duration_window.{ext}", dpi=140, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
