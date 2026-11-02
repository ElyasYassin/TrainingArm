"""
metric_battery.py
=================
Does any population property besides tangling link M1 to the networks?

Tangling is the one metric where reach-averaged M1 beats its spike shuffle and
the networks reproduce an ordering (M1 < gated < vanilla < MLP, trained <
untrained). Every other metric we used sat inside M1's shuffle band, i.e. it was
compared against noise. This script screens a battery of NEW dynamical
properties the same way, then asks the tangling questions of the survivors.

Metrics (per mouse, reach-averaged trajectories, onset + 1/3 s, 50 points):
  single trajectory  (all reaches averaged)
    tangling     Russo Q, K 6, eps .1, median           (reference, known to pass)
    lds_r2       R^2 of dx = M x + b, least squares, top 6 PCs: how well ONE
                 linear dynamical system explains the trajectory
    pr           participation ratio of the averaged population (dimensionality)
    seq          sequentiality index (Orhan & Ma 2019): peak-time entropy x
                 log ridge-to-background ratio, units range-normalised
    curv         median curvature |x' x x''| / |x'|^3 in the top-3 PC space
  across reach groups  (reaches split into GROUPS terciles of hand amplitude; the
                 same reaches in every system)
    diverg       Russo 2020 trajectory divergence: for group trajectories that
                 are close now, how far apart are they DELTA steps later; median
    ci_frac      condition-independent variance fraction (Kaufman 2016): share of
                 variance in the group-mean, the rest is group-specific

Systems: M1 (raw Hz for tangling, soft range-normalised otherwise), kinematics,
muscles, delay 50 and delay 100 networks (5 architectures x 5 seeds, trained and
untrained with the same init), hidden units range-normalised.

Screen: M1 vs N_SHUF spike-time shuffles (each unit keeps its count per reach,
times redrawn uniformly, identical pipeline). A metric PASSES if M1 is outside
its own 95% shuffle band, on the same side, in >= 5 of 6 mice.

For passing metrics:
  ordering   median over mice per system; gated (GRU+MLP, GRU+lin, LSTM) vs
             vanilla vs MLP; trained vs untrained (paired by seed, Wilcoxon)
  distance   |log(net) - log(M1)| per mouse (or |net - M1| for bounded metrics):
             which system is closest to M1, and does training move nets closer?

Output: metric_battery.json, figures_mouse_ephys/metric_battery.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python metric_battery.py
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_common import DEVICE, load_reaches_by_mouse, neural_mice     # noqa: E402
from arch_cue_train import delayed_only_inputs, PREP                   # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from fixed_m1_compare import m1_counts, shuffle_counts, counts_to_rates  # noqa: E402
from tangling_compare import CLS, rangenorm                            # noqa: E402
from tangling_robust import tangling                                   # noqa: E402
from metrics_vs_untrained import UNTR                                  # noqa: E402

SEEDS = [42, 1, 7, 123, 2024]
ARCHS = [("rnn", "GRU+MLP", "gated"), ("gru_linear", "GRU+lin", "gated"), ("lstm", "LSTM", "gated"),
         ("pure_rnn", "vanilla RNN", "vanilla"), ("mlp", "MLP", "mlp")]
DELAYS = (50, 100)
GROUPS, DELTA, N_SHUF = 3, 5, 100
METRICS = ["tangling", "lds_r2", "pr", "seq", "curv", "diverg", "ci_frac"]
LOGM = {"tangling", "pr", "curv", "diverg"}           # compared on a log scale
CACHE = HERE / "metric_battery_cache.pkl"
OUT = HERE / "metric_battery.json"
FIG = HERE / "figures_mouse_ephys"
rng = np.random.default_rng(13)


# ------------------------------------------------------------------ metrics
def pcs(A, k):
    X = A - A.mean(0)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    return X @ Vt[:k].T


def lds_r2(A):
    X = pcs(A, 6)
    X = X / (X.std(0) + 1e-12)
    dX = np.gradient(X, axis=0)
    Z = np.column_stack([X, np.ones(len(X))])
    W, *_ = np.linalg.lstsq(Z, dX, rcond=None)
    return float(1 - np.sum((dX - Z @ W) ** 2) / np.sum((dX - dX.mean(0)) ** 2))


def part_ratio(A):
    ev = np.linalg.eigvalsh(np.cov((A - A.mean(0)).T))
    ev = np.clip(ev, 0, None)
    return float(ev.sum() ** 2 / (np.sum(ev ** 2) + 1e-12))


def sequentiality(A):
    """Orhan & Ma 2019: entropy of peak times + log mean ridge-to-background ratio."""
    R = rangenorm(A)
    R = R - R.min(0)
    act = R.max(0) > 1e-6
    R = R[:, act]
    T = len(R)
    pk = R.argmax(0)
    h = np.bincount(pk, minlength=T) / R.shape[1]
    ent = -np.sum(h[h > 0] * np.log(h[h > 0])) / np.log(T)
    win = 2
    rb = []
    for j in range(R.shape[1]):
        lo, hi = max(0, pk[j] - win), min(T, pk[j] + win + 1)
        ridge = R[lo:hi, j].mean()
        bg = np.delete(R[:, j], np.arange(lo, hi)).mean()
        rb.append(np.log((ridge + 1e-6) / (bg + 1e-6)))
    return float(ent + np.mean(rb))


def curvature(A):
    X = pcs(A, 3)
    d1, d2 = np.gradient(X, axis=0), np.gradient(np.gradient(X, axis=0), axis=0)
    num = np.linalg.norm(np.cross(d1, d2), axis=1)
    den = np.linalg.norm(d1, axis=1) ** 3 + 1e-12
    return float(np.median(num / den))


def divergence(G):
    """G: (groups, T, N). Russo 2020-style: max over (c', t') of future distance /
    present distance, for (c, t); median over (c, t). Top 6 PCs of the stack."""
    c, T, N = G.shape
    X = pcs(G.reshape(c * T, N), 6).reshape(c, T, -1)
    eps = 0.1 * float(np.sum(X.reshape(c * T, -1).var(0)))
    tt = T - DELTA
    now = X[:, :tt].reshape(c * tt, -1)
    fut = X[:, DELTA:].reshape(c * tt, -1)
    cid = np.repeat(np.arange(c), tt)
    dn = np.sum((now[:, None] - now[None]) ** 2, -1)
    df = np.sum((fut[:, None] - fut[None]) ** 2, -1)
    q = df / (dn + eps)
    q[cid[:, None] == cid[None]] = 0.0               # only ACROSS groups
    return float(np.median(q.max(1)))


def ci_frac(G):
    Gc = G - G.mean((0, 1), keepdims=True)
    tot = np.sum(Gc ** 2)
    mean_c = Gc.mean(0, keepdims=True)
    return float(np.sum(np.broadcast_to(mean_c, Gc.shape) ** 2) / (tot + 1e-12))


def all_metrics(R, groups, name):
    """R: (reaches, T, N) one system, one mouse."""
    A = R.mean(0)
    raw = A if name == "M1" else rangenorm(A)
    An = rangenorm(A, 5.0) if name == "M1" else rangenorm(A)
    G = np.stack([R[g].mean(0) for g in groups])
    Gn = G / (np.ptp(A, 0) + (5.0 if name == "M1" else 1e-9))     # one scale per unit for all groups
    return dict(tangling=tangling(raw, 6, 0.1, "median"), lds_r2=lds_r2(An), pr=part_ratio(An),
                seq=sequentiality(A), curv=curvature(An), diverg=divergence(Gn), ci_frac=ci_frac(Gn))


# ------------------------------------------------------------------ data
def build():
    if CACHE.exists():
        return pickle.load(open(CACHE, "rb"))
    D = pickle.load(open(HERE / "within_mouse_split_cache.pkl", "rb"))
    mice, gids = D["mice"], D["gids"]
    bm = load_reaches_by_mouse(keep_mice=neural_mice())
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    C = {"mice": mice, "gids": gids, "sys": {k: D["sys"][k] for k in ("M1", "kinematics", "muscles")},
         "groups": {}, "m1_shuf": {}}
    for m in mice:
        amp = np.array([np.max(np.linalg.norm(bm[m][g][2][:, 12:15] - bm[m][g][2][0, 12:15], axis=1))
                        for g in gids[m]])
        C["groups"][m] = [np.sort(x) for x in np.array_split(np.argsort(amp), GROUPS)]
        Cs = m1_counts(m, gids[m])
        ku = np.where(np.mean([c.sum(0) for c in Cs], 0) >= 1.0)[0]
        C["m1_shuf"][m] = [np.stack([counts_to_rates(shuffle_counts(c))[:, ku] for c in Cs]).astype(np.float32)
                           for _ in range(N_SHUF)]
        print(f"   M{m}: shuffles built", flush=True)
    Xm = {m: np.stack([scaler.transform(bm[m][g][0]).astype(np.float32) for g in gids[m]]) for m in mice}
    for d in DELAYS:
        for tag, _, _ in ARCHS:
            for trained in (True, False):
                t = tag if trained else UNTR.get(tag, tag)
                for s in SEEDS:
                    torch.manual_seed(s)
                    np.random.seed(s)
                    n = CLS[t](18, 21).to(DEVICE)
                    if trained:
                        n.load_state_dict(torch.load(HERE / f"arch_fb{d}only_{t}_seed{s}.pt",
                                                     map_location=DEVICE, weights_only=True))
                    n.eval()
                    key = f"d{d}|{tag}|{'trained' if trained else 'untrained'}|{s}"
                    C["sys"][key] = {}
                    for m in mice:
                        Ut = torch.from_numpy(delayed_only_inputs(Xm[m], d)).to(DEVICE)
                        with torch.no_grad():
                            H = (n._hidden(Ut) if t == "mlp" else n.rnn(Ut)[0]).cpu().numpy()[:, PREP:]
                        C["sys"][key][m] = np.stack([resample(h) for h in H]).astype(np.float32)
        print(f"   delay {d} nets done", flush=True)
    pickle.dump(C, open(CACHE, "wb"))
    return C


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    C = build()
    mice = C["mice"]
    print(f"built ({time.time() - t0:.0f}s)", flush=True)
    vals = {}
    for name, per in C["sys"].items():
        nm = "M1" if name == "M1" else "other"
        vals[name] = {m: all_metrics(per[m], C["groups"][m], nm) for m in mice}
    shuf = {m: [all_metrics(R, C["groups"][m], "M1") for R in C["m1_shuf"][m]] for m in mice}
    print(f"metrics ({time.time() - t0:.0f}s)", flush=True)

    res = {"mice": mice, "screen": {}, "levels": {}, "training": {}, "distance": {}}
    for k in METRICS:
        rows = {}
        for m in mice:
            s = np.array([x[k] for x in shuf[m]])
            v = vals["M1"][m][k]
            lo, hi = np.percentile(s, [2.5, 97.5])
            rows[m] = dict(M1=v, shuf_lo=float(lo), shuf_hi=float(hi), shuf_med=float(np.median(s)),
                           side=int(np.sign(v - np.median(s))), outside=bool(v < lo or v > hi))
        sides = [r["side"] for r in rows.values() if r["outside"]]
        best = max(sides.count(1), sides.count(-1)) if sides else 0
        res["screen"][k] = dict(per_mouse=rows, n_outside_same_side=best,
                                direction=("M1 > shuffle" if sides.count(1) >= sides.count(-1) else "M1 < shuffle"),
                                passes=best >= 5)

    def med_sys(prefix):
        ks = [x for x in vals if x.startswith(prefix)]
        return {k: float(np.median([np.median([vals[x][m][k] for x in ks]) for m in mice])) for k in METRICS}

    res["levels"]["M1"] = {k: float(np.median([vals["M1"][m][k] for m in mice])) for k in METRICS}
    res["levels"]["M1 shuffle"] = {k: float(np.median([np.median([x[k] for x in shuf[m]]) for m in mice]))
                                   for k in METRICS}
    for nm in ("kinematics", "muscles"):
        res["levels"][nm] = {k: float(np.median([vals[nm][m][k] for m in mice])) for k in METRICS}
    for d in DELAYS:
        for tag, lab, _ in ARCHS:
            for tr in ("trained", "untrained"):
                res["levels"][f"d{d} {lab} {tr}"] = med_sys(f"d{d}|{tag}|{tr}|")

    def dist(a, b, k):
        return abs(np.log(a) - np.log(b)) if k in LOGM else abs(a - b)

    for d in DELAYS:
        for tag, lab, _ in ARCHS:
            for k in METRICS:
                tr = [np.median([vals[f"d{d}|{tag}|trained|{s}"][m][k] for m in mice]) for s in SEEDS]
                un = [np.median([vals[f"d{d}|{tag}|untrained|{s}"][m][k] for m in mice]) for s in SEEDS]
                dtr = [np.median([dist(vals[f"d{d}|{tag}|trained|{s}"][m][k], vals["M1"][m][k], k) for m in mice])
                       for s in SEEDS]
                dun = [np.median([dist(vals[f"d{d}|{tag}|untrained|{s}"][m][k], vals["M1"][m][k], k) for m in mice])
                       for s in SEEDS]
                res["training"].setdefault(f"d{d} {lab}", {})[k] = dict(
                    trained=float(np.median(tr)), untrained=float(np.median(un)),
                    n_seeds_trained_lower=int(sum(a < b for a, b in zip(tr, un))))
                res["distance"].setdefault(f"d{d} {lab}", {})[k] = dict(
                    trained=float(np.median(dtr)), untrained=float(np.median(dun)),
                    n_seeds_closer=int(sum(a < b for a, b in zip(dtr, dun))))
        for k in METRICS:
            res["distance"].setdefault("kinematics", {})[k] = float(np.median(
                [dist(vals["kinematics"][m][k], vals["M1"][m][k], k) for m in mice]))
            res["distance"].setdefault("muscles", {})[k] = float(np.median(
                [dist(vals["muscles"][m][k], vals["M1"][m][k], k) for m in mice]))
    res["per_mouse"] = {name: v for name, v in vals.items() if "|" not in name}
    json.dump(res, OUT.open("w"), indent=1)
    report(res)
    figure(res)


def report(res):
    print("\nSCREEN: M1 vs its spike shuffle (pass = outside 95% band, same side, >= 5/6 mice)")
    for k, r in res["screen"].items():
        print(f"   {k:9s} {'PASS' if r['passes'] else 'fail':5s} {r['n_outside_same_side']}/6 {r['direction']:13s}"
              f"  M1 {res['levels']['M1'][k]:.3f}  shuffle {res['levels']['M1 shuffle'][k]:.3f}")
    print("\nLEVELS (median over mice; nets median over seeds)")
    hdr = "".join(f"{k:>10s}" for k in METRICS)
    print(f"   {'system':26s}{hdr}")
    for s, v in res["levels"].items():
        print(f"   {s:26s}" + "".join(f"{v[k]:10.3f}" for k in METRICS))
    print("\nDISTANCE TO M1 (median over mice), trained vs untrained, seeds closer after training /5")
    for s, v in res["distance"].items():
        if isinstance(next(iter(v.values())), dict):
            print(f"   {s:20s}" + "".join(f"  {k} {v[k]['trained']:.2f}/{v[k]['untrained']:.2f} ({v[k]['n_seeds_closer']})"
                                          for k in METRICS))
        else:
            print(f"   {s:20s}" + "".join(f"  {k} {v[k]:.2f}" for k in METRICS))


def figure(res):
    ks = METRICS
    fig, axes = plt.subplots(1, len(ks), figsize=(3.0 * len(ks), 4.6))
    systems = ["M1", "M1 shuffle", "kinematics", "muscles"] + \
        [f"d50 {lab} trained" for _, lab, _ in ARCHS] + [f"d50 {lab} untrained" for _, lab, _ in ARCHS]
    cols = ["k", "#999", "#666", "#bbb"] + ["#2b8cbe", "#4fa3d1", "#2ca25f", "#8c6bb1", "#d1660d"] * 2
    for ax, k in zip(axes, ks):
        v = [res["levels"][s][k] for s in systems]
        bars = ax.barh(range(len(systems)), v, color=cols)
        for b in bars[-5:]:
            b.set_alpha(.4)
        if k in LOGM:
            ax.set_xscale("log")
        ax.set_yticks(range(len(systems)))
        ax.set_yticklabels(systems if k == ks[0] else [], fontsize=7)
        ax.invert_yaxis()
        sc = res["screen"][k]
        ax.set_title(f"{k}\n{'PASS' if sc['passes'] else 'fail'} ({sc['n_outside_same_side']}/6)", fontsize=9,
                     color="#1b7837" if sc["passes"] else "#c51b7d")
        ax.grid(alpha=.2, axis="x")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Metric battery, delay 50 (faded = untrained); title = M1 vs spike-shuffle screen", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"metric_battery.{ext}", dpi=140, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
