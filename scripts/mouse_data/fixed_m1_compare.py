"""
fixed_m1_compare.py
===================
M1 vs trained networks vs untrained networks, with M1 built so it beats the
spike-shuffle control.

m1_spike_noise_control.py showed that per-reach M1 rotation metrics are spike
noise: 73% of unit-reaches hold <= 2 spikes, per-reach z-scoring inflates them,
and spike-time-shuffled M1 scores the same as real M1 on every metric. A single
reach cannot be fixed; the remedy is to pool reaches before measuring.

FIXED M1 (per mouse):
    raw rates per reach (same 10 ms bins, 20 ms Gaussian, onset + 1/3 s window,
    resample to T=50) -> AVERAGE over the mouse's reaches -> keep units with
    >= MIN_SPK_PER_REACH spikes per reach on average -> z-score each unit over
    time on the average -> metrics.
OLD AVERAGE (what shared_rotation_figure.py / ROTATION_REPORT used):
    z-score per unit WITHIN each reach, then average -> metrics.

Both are tested against N_SHUF spike-time shuffles (each unit keeps its count
in each reach, times redrawn uniformly in the window, then the IDENTICAL
pipeline). A mouse's M1 value counts only if it falls outside its own shuffle
distribution.

The networks get the same pooling: hidden states for the same reaches, averaged,
z-scored per unit over time. Trained = the 80 seed checkpoints; untrained =
same classes built with the same seeds and never trained (build_untrained.py).
Untrained RNN and GRU+linear construct the identical GRU from the same seed, so
only RNN (GRU), pure RNN and MLP are shown untrained. Kinematics = the averaged
18-dim input.

Metrics on each averaged trajectory: net turns in its top-2 PC plane (as in
shared_rotation_figure.py), and reach_metrics' five on 6 PCs.

Outputs:
    fixed_m1_compare.json
    figures_mouse_ephys/fixed_m1_compare.{png,svg}          metrics
    figures_mouse_ephys/fixed_m1_trajectories.{png,svg}     averaged trajectories

Run:  cd scripts/mouse_data && conda run -n myosuite python fixed_m1_compare.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import reach_all_metrics as RAM                                        # noqa: E402
from reach_all_metrics import METRICS, reach_metrics                   # noqa: E402
from reach_quality import keep_gids                                    # noqa: E402
from arch_rotation_corr import resample, T_FIXED                       # noqa: E402
from arch_common import (                                              # noqa: E402
    MuscleRNN, MuscleMLP, MuscleGRULinear, MusclePureRNN, DEVICE,
    load_reaches_by_mouse, neural_mice,
)
from rotation_m1_rebuilt import spikes_by_mouse, BIN, SIG_BINS        # noqa: E402
from m1_alignment_fix import ONSET, MODEL_WIN                          # noqa: E402
from m1_link_common import OUT as FIGDIR                               # noqa: E402

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
ARCHS = [("rnn", MuscleRNN, "RNN", "#2b8cbe"),
         ("gru_linear", MuscleGRULinear, "GRUlin", "#4fa3d1"),
         ("pure_rnn", MusclePureRNN, "pureRNN", "#8c6bb1"),
         ("mlp", MuscleMLP, "MLP", "#d1660d")]
UNTRAINED = ["rnn", "pure_rnn", "mlp"]          # gru_linear untrained == rnn untrained
N_SHUF, MIN_SPK_PER_REACH = 200, 1.0
ALL_METRICS = [("turns", "Net turns")] + METRICS
OUT = HERE / "fixed_m1_compare.json"
rng = np.random.default_rng(11)


# ----------------------------------------------------------------- helpers
def zs(A):
    A = np.asarray(A, float)
    z = (A - A.mean(0)) / (A.std(0) + 1e-10)
    return z - z.mean(0)


def turns_of(A):
    Z = zs(A)
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    P = Z @ Vt[:2].T
    ang = np.unwrap(np.arctan2(P[:, 1], P[:, 0]))
    return abs(float((ang[-1] - ang[0]) / (2 * np.pi))), P


def all_metrics(A):
    """A is already the averaged (T, D) trajectory; z-scored here, then the
    five reach_metrics (whose own z-score is then a no-op) plus turns."""
    Z = zs(A)
    out = reach_metrics(Z)
    out["turns"] = turns_of(Z)[0]
    return out


def edges_of(t0):
    return np.arange(t0, t0 + MODEL_WIN + BIN, BIN)


def fast_resample(arr, T=T_FIXED):
    """arch_rotation_corr.resample in one vectorised call (identical values)."""
    arr = np.asarray(arr, float)
    if len(arr) == T:
        return arr
    return interp1d(np.linspace(0, 1, len(arr)), arr, axis=0)(np.linspace(0, 1, T))


def counts_to_rates(C):
    """(nb, U) spike counts -> smoothed, resampled rates (T_FIXED, U)."""
    M = C / BIN
    M = gaussian_filter1d(M, SIG_BINS, axis=0) if SIG_BINS > 0 else M
    return fast_resample(M)


# ----------------------------------------------------------------- M1
def m1_counts(m, gids):
    """Per reach: (nb, U) binned counts, and (U,) spike counts in the window."""
    units = [np.asarray(u, float) for u in spikes_by_mouse[str(m)]]
    out = []
    for g in gids:
        e = edges_of(ONSET[g])
        C = np.stack([np.histogram(sp, bins=e)[0] for sp in units], 1).astype(float)
        out.append(C)
    return out


def shuffle_counts(C):
    """Same per-unit count, uniformly random bins (spike times uniform)."""
    nb, U = C.shape
    n = C.sum(0).astype(int)
    unit = np.repeat(np.arange(U), n)
    b = rng.integers(0, nb, unit.size)
    out = np.zeros((nb, U))
    np.add.at(out, (b, unit), 1)
    return out


def m1_fixed(Cs, keep_units):
    R = np.mean([counts_to_rates(C) for C in Cs], 0)
    return R[:, keep_units]


def m1_old(Cs):
    return np.mean([zs(counts_to_rates(C)) for C in Cs], 0)


# ----------------------------------------------------------------- networks
def net_hidden(by_mouse, mice, gids):
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    any_r = next(iter(next(iter(by_mouse.values())).values()))
    in_sz, out_sz = any_r[0].shape[1], any_r[1].shape[1]
    nets = {}
    for tag, cls, _, _ in ARCHS:
        for s in SEEDS:
            torch.manual_seed(s)
            np.random.seed(s)
            u = cls(in_sz, out_sz).to(DEVICE).eval()
            if tag in UNTRAINED:
                nets[("untrained", tag, s)] = u
            t = cls(in_sz, out_sz).to(DEVICE)
            t.load_state_dict(torch.load(HERE / f"arch_{tag}_seed{s}.pt",
                                         map_location=DEVICE, weights_only=True))
            nets[("trained", tag, s)] = t.eval()
    avg = {}
    for m in mice:
        acc = {k: 0.0 for k in nets}
        for g in gids[m]:
            xt = torch.from_numpy(scaler.transform(by_mouse[m][g][0])
                                  .astype(np.float32)).unsqueeze(0).to(DEVICE)
            for k, n in nets.items():
                acc[k] = acc[k] + resample(n.hidden_states(xt).cpu().numpy())
        for k in nets:
            avg[(m,) + k] = acc[k] / len(gids[m])
        print(f"   networks M{m}: {len(gids[m])} reaches averaged")
    return avg


# ----------------------------------------------------------------- main
def main():
    ref = json.load(open(HERE / "reach_all_metrics.json"))["points"]
    mice = sorted(ref, key=int)
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    by_mouse = load_reaches_by_mouse(keep_mice=neural_mice())
    gids = {m: sorted(g for g in by_mouse[m] if g in keep and g in al.get(m, {})
                      and g in wk.get(m, {})) for m in mice}
    for m in mice:
        assert len(gids[m]) == len(ref[m]["m1"]["circ"]), f"gid mismatch M{m}"

    res = {"mice": mice, "n_shuf": N_SHUF, "min_spk_per_reach": MIN_SPK_PER_REACH,
           "per_mouse": {}}
    trajs = {}
    print("M1 + shuffle nulls")
    for m in mice:
        Cs = m1_counts(m, gids[m])
        spr = np.mean([C.sum(0) for C in Cs], 0)               # spikes/reach per unit
        ku = np.where(spr >= MIN_SPK_PER_REACH)[0]
        real_fixed, real_old = m1_fixed(Cs, ku), m1_old(Cs)
        null_fixed, null_old = [], []
        for _ in range(N_SHUF):
            Sh = [shuffle_counts(C) for C in Cs]
            null_fixed.append(all_metrics(m1_fixed(Sh, ku)))
            null_old.append(all_metrics(m1_old(Sh)))
        d = {"n_reach": len(gids[m]), "n_units": len(spr), "n_units_kept": int(ku.size)}
        for name, real, null in [("m1_fixed", real_fixed, null_fixed),
                                 ("m1_old", real_old, null_old)]:
            rv = all_metrics(real)
            d[name] = {}
            for mk, _ in ALL_METRICS:
                nv = np.array([x[mk] for x in null], float)
                nv = nv[np.isfinite(nv)]
                # two-sided: how extreme is real within its own shuffle distribution
                p = (1 + min(np.sum(nv >= rv[mk]), np.sum(nv <= rv[mk])) * 2) / (1 + nv.size)
                d[name][mk] = {"real": rv[mk], "null_lo": float(np.percentile(nv, 2.5)),
                               "null_hi": float(np.percentile(nv, 97.5)),
                               "null_med": float(np.median(nv)), "p": float(min(p, 1.0))}
        trajs[(m, "m1_fixed")] = real_fixed
        d["kin"] = all_metrics(np.mean([np.asarray(wk[m][g]["kin"], float)
                                        for g in gids[m]], 0))
        trajs[(m, "kin")] = np.mean([np.asarray(wk[m][g]["kin"], float) for g in gids[m]], 0)
        res["per_mouse"][m] = d
        print(f"   M{m}: {len(gids[m])} reaches, {ku.size}/{len(spr)} units kept")

    print("networks (trained 80 + untrained 60)")
    H = net_hidden(by_mouse, mice, gids)
    for (m, st, tag, s), A in H.items():
        res["per_mouse"][m].setdefault(f"{st}|{tag}", {})[str(s)] = all_metrics(A)
        if s == SEEDS[0]:
            trajs[(m, f"{st}|{tag}")] = A

    summarise(res, mice)
    json.dump(res, OUT.open("w"), indent=1, default=float)
    print(f"\nwrote {OUT.name}")
    figure_metrics(res, mice)
    figure_traj(trajs, res, mice)


def systems():
    yield "m1_fixed", "M1 (fixed)", "#111111"
    yield "kin", "kinematics", "#9a9a9a"
    for tag, _, lab, col in ARCHS:
        yield f"trained|{tag}", lab, col
    for tag, _, lab, col in ARCHS:
        if tag in UNTRAINED:
            yield f"untrained|{tag}", f"{lab}\nuntrained", col


def value(d, key, mk):
    if key in ("m1_fixed", "m1_old"):
        return d[key][mk]["real"]
    if key == "kin":
        return d["kin"][mk]
    return float(np.nanmedian([v[mk] for v in d[key].values()]))


def summarise(res, mice):
    P = res["per_mouse"]
    print(f"\n{'=' * 96}\nAVERAGED TRAJECTORIES, {len(mice)} mice -- median over mice "
          f"(networks: median over 20 seeds per mouse first)\n{'=' * 96}")
    print("Does M1 beat its spike-shuffle null? (mice with p < .05 out of "
          f"{len(mice)};  real median vs shuffle median)")
    for name, lab in [("m1_fixed", "FIXED (avg raw rates)"), ("m1_old", "OLD (z per reach)")]:
        cells = []
        for mk, mlab in ALL_METRICS:
            k = sum(P[m][name][mk]["p"] < .05 for m in mice)
            r = np.median([P[m][name][mk]["real"] for m in mice])
            n = np.median([P[m][name][mk]["null_med"] for m in mice])
            cells.append(f"{mlab} {k}/{len(mice)} ({r:.3g} vs {n:.3g})")
        print(f"  {lab:22s} " + " · ".join(cells))
    print(f"\n  {'system':22s}" + "".join(f"{l:>14s}" for _, l in ALL_METRICS))
    for key, lab, _ in systems():
        vals = [np.median([value(P[m], key, mk) for m in mice]) for mk, _ in ALL_METRICS]
        print(f"  {lab.replace(chr(10), ' '):22s}" + "".join(f"{v:>14.3g}" for v in vals))


def figure_metrics(res, mice):
    P = res["per_mouse"]
    sys_ = list(systems())
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, (mk, mlab) in zip(axes.flat, ALL_METRICS):
        for j, (key, lab, col) in enumerate(sys_):
            ys = np.array([value(P[m], key, mk) for m in mice])
            x = j + np.linspace(-.18, .18, len(mice))
            face = "white" if key.startswith("untrained") else col
            if key == "m1_fixed":
                for xi, m in zip(x, mice):
                    c = P[m]["m1_fixed"][mk]
                    ax.plot([xi, xi], [c["null_lo"], c["null_hi"]], color="#e0a3b8",
                            lw=5, alpha=.8, zorder=1, solid_capstyle="butt")
                sig = np.array([P[m]["m1_fixed"][mk]["p"] < .05 for m in mice])
                ax.scatter(x[sig], ys[sig], s=34, color=col, zorder=3)
                ax.scatter(x[~sig], ys[~sig], s=34, color="white", edgecolor=col,
                           lw=1.4, zorder=3)
            else:
                ax.scatter(x, ys, s=26, color=face, edgecolor=col, lw=1.3, zorder=3)
            ax.plot([j - .28, j + .28], [np.median(ys)] * 2, color="#222222", lw=2, zorder=4)
        ax.set_xticks(range(len(sys_)))
        ax.set_xticklabels([l for _, l, _ in sys_], fontsize=7.5, rotation=0)
        if mk == "tangling":
            ax.set_yscale("log")
        k = sum(P[m]["m1_fixed"][mk]["p"] < .05 for m in mice)
        ax.set_title(f"{mlab}   ·   M1 beats shuffle in {k}/{len(mice)} mice", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.2, ls="--", axis="y")
        ax.axvline(1.5, color="#cccccc", lw=.8)
        ax.axvline(5.5, color="#cccccc", lw=.8)
    fig.suptitle("Trial-averaged trajectories: M1 (fixed preprocessing) vs trained vs untrained "
                 "networks\none dot per mouse · networks = median of 20 seeds · pink bar = "
                 "that mouse's spike-shuffle 95% range · filled M1 dot = beats its shuffle "
                 "(p < .05), open = does not · open network dots = untrained",
                 fontsize=11.5)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"fixed_m1_compare.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved fixed_m1_compare.png/.svg")


def figure_traj(trajs, res, mice):
    cols = [("m1_fixed", "M1 (fixed)", "#111111"), ("kin", "kinematics", "#9a9a9a"),
            ("trained|rnn", "RNN trained", "#2b8cbe"),
            ("untrained|rnn", "RNN untrained", "#2b8cbe"),
            ("trained|mlp", "MLP trained", "#d1660d"),
            ("untrained|mlp", "MLP untrained", "#d1660d")]
    fig, axes = plt.subplots(len(mice), len(cols), figsize=(2.6 * len(cols), 2.5 * len(mice)))
    for i, m in enumerate(mice):
        for j, (key, lab, col) in enumerate(cols):
            ax = axes[i, j]
            t, Pp = turns_of(trajs[(m, key)])
            ax.plot(Pp[:, 0], Pp[:, 1], color=col, lw=1.8,
                    ls="--" if key.startswith("untrained") else "-")
            ax.scatter(*Pp[0], s=22, color=col, zorder=3)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_aspect("equal", "datalim")
            ax.text(.03, .03, f"{t:.2f} turns", transform=ax.transAxes, fontsize=7.5,
                    color="#444444")
            if i == 0:
                ax.set_title(lab, fontsize=9.5)
            if j == 0:
                d = res["per_mouse"][m]
                ax.set_ylabel(f"M{m}\n{d['n_reach']} reaches · {d['n_units_kept']} units",
                              fontsize=8.5)
    fig.suptitle(f"Trial-averaged trajectories in their own top-2 PC plane · dot = reach "
                 f"onset · networks shown at seed {SEEDS[0]} · dashed = untrained",
                 fontsize=11)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"fixed_m1_trajectories.{ext}", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("Saved fixed_m1_trajectories.png/.svg")


if __name__ == "__main__":
    main()
