"""
best_seed_null.py
=================
"Pick the best seed" -- done so the selection is paid for.

The procedure the user proposed:
    for every trained network, test it against M1 on all five metrics
    (within-mouse per-reach Spearman, Stouffer Z over mice -- the
    reach_seeds_link.py test), average the five p-values, and call the network
    with the LOWEST mean p "the best seed". Then repeatedly draw 20 random seeds
    and ask whether the best of them is significant.

Taking the minimum over 20 looks guarantees small p-values under the null (one
of 20 uniform p's falls below .05 64% of the time), so the best seed's own p is
not a test. This script calibrates it by running the WHOLE procedure --
selection included -- on surrogate data where M1's reaches are shuffled within
each mouse (which destroys reach-to-reach pairing and nothing else: same mice,
same values, same 80 networks, same dependence between seeds). The
selection-corrected p is the fraction of shuffles whose best seed is at least as
good as the real best seed.

Four analyses, each against M1 and against the kinematics (positive control):
  A  per architecture: best of its 20 seeds          -> corrected p
  B  pooled: best of all 80 networks                  -> corrected p
  C  random draws of 20 from the 80 (the user's loop) -> distribution of naive
     vs corrected p over draws
  D  held out: choose the best seed on a random half of each mouse's reaches,
     test that one seed on the other half (no selection on the test half, so
     its p needs no correction); repeated over random splits

--set cue runs it on the cue-only networks (arch_cue_train.py; 3 recurrent
architectures), from the cache cue_report_data.py writes.
--set untrained runs the identical procedure on the 80 UNTRAINED networks
(build_untrained.py, same architectures and initial weights, never trained), so
the trained result has a random-weight baseline. File names gain "_untrained".

Caches (delete to recompute):
    best_seed_points{,_untrained}.pkl   per-reach metrics for all 80 networks
Outputs:
    best_seed_null{,_untrained}.json
    figures_mouse_ephys/best_seed_null{,_untrained}.{png,svg}

Run:  cd scripts/mouse_data && conda run -n myosuite python best_seed_null.py [--set untrained]
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm, rankdata

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from reach_all_metrics import METRICS, reach_metrics       # noqa: E402
from reach_quality import keep_gids                        # noqa: E402
from m1_link_common import OUT as FIGDIR                   # noqa: E402

ARCHS = [("rnn", "RNN"), ("gru_linear", "GRUlin"),
         ("pure_rnn", "pureRNN"), ("mlp", "MLP")]
SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
NETS = [(t, s) for t, _ in ARCHS for s in SEEDS]           # 80, arch-major
REFS = [("m1", "M1"), ("kin", "kinematics")]
SETS = {"trained": ("traj_seeds.pkl", ""), "untrained": ("traj_untrained.pkl", "_untrained"),
        "cue": (None, "_cue")}                 # cue: cache written by cue_report_data.py
TRAJ, SUFFIX = SETS["trained"]                             # re-pointed in main()
CACHE = HERE / "best_seed_points.pkl"
OUT = HERE / "best_seed_null.json"
N_PERM, N_DRAW, N_SPLIT, DRAW_K = 10000, 2000, 500, 20
rng = np.random.default_rng(20261001)


# ----------------------------------------------------------------- data
def load_points():
    ref = json.load(open(HERE / "reach_all_metrics.json"))["points"]
    mice = sorted(ref, key=int)
    if CACHE.exists():
        net = pickle.load(open(CACHE, "rb"))
    else:
        print("computing per-reach metrics for 80 networks (cached afterwards) ...")
        sd = pickle.load(open(HERE / TRAJ, "rb"))
        al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
        wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
        keep = keep_gids("v2")
        net = {}
        for m in mice:
            gids = sorted(g for g in sd[m] if g in keep and g in al.get(m, {})
                          and g in wk.get(m, {}))
            assert len(gids) == len(ref[m]["m1"]["circ"]), f"gid mismatch M{m}"
            for t, s in NETS:
                vals = [reach_metrics(np.asarray(sd[m][g][f"{t}|{s}"], float))
                        for g in gids]
                net[(m, t, s)] = {mk: np.array([v[mk] for v in vals], float)
                                  for mk, _ in METRICS}
            print(f"   M{m}: {len(gids)} reaches")
        pickle.dump(net, open(CACHE, "wb"))
    return ref, mice, net


def zscore_ranks(a, axis=-1):
    r = rankdata(a, axis=axis)
    r = r - r.mean(axis=axis, keepdims=True)
    return r / np.sqrt((r ** 2).sum(axis=axis, keepdims=True))


def build(ref, mice, net, refkey):
    """Per mouse x metric: standardized ranks of the reference (n,) and of
    every network (80, n). Spearman = dot product of the two."""
    X, Y = {}, {}
    for m in mice:
        for mk, _ in METRICS:
            x = np.asarray(ref[m][refkey][mk], float)
            ys = np.stack([net[(m, t, s)][mk] for t, s in NETS])
            if not np.isfinite(ys).all():
                bad = ~np.isfinite(ys).all(0)
                raise RuntimeError(f"non-finite network values M{m} {mk}: "
                                   f"{bad.sum()} reaches")
            X[m, mk], Y[m, mk] = x, ys
    return X, Y


# ----------------------------------------------------------------- core stat
def mean_p(X, Y, mice, perms=None, idx=None):
    """Mean over the 5 metrics of the two-sided Stouffer p, for every network.

    perms: dict mouse -> (P, n) index arrays applied to the reference (P
    surrogates). idx: dict mouse -> reach subset. Returns (P, 80) or (80,).
    """
    P = 1 if perms is None else next(iter(perms.values())).shape[0]
    ps = np.zeros((P, len(NETS)))
    for mk, _ in METRICS:
        Zsum = np.zeros((P, len(NETS)))
        for m in mice:
            x, y = X[m, mk], Y[m, mk]
            if idx is not None:
                x, y = x[idx[m]], y[:, idx[m]]
            n = x.size
            yz = zscore_ranks(y)                                   # (80, n)
            xs = x[None, :] if perms is None else x[perms[m]]      # (P, n)
            xz = zscore_ranks(xs)
            rho = np.clip(xz @ yz.T, -.999, .999)                  # (P, 80)
            Zsum += np.arctanh(rho) * np.sqrt(n - 3)
        Z = Zsum / np.sqrt(len(mice))
        ps += 2 * norm.sf(np.abs(Z))
    ps /= len(METRICS)
    return ps[0] if perms is None else ps


def make_perms(mice, sizes, P):
    return {m: np.argsort(rng.random((P, sizes[m])), axis=1) for m in mice}


def corrected(obs_min, null_min):
    return float((1 + np.sum(null_min <= obs_min)) / (1 + null_min.size))


# ----------------------------------------------------------------- analyses
def run_ref(X, Y, mice, label):
    sizes = {m: X[m, METRICS[0][0]].size for m in mice}
    obs = mean_p(X, Y, mice)                                       # (80,)
    null = np.concatenate([mean_p(X, Y, mice, make_perms(mice, sizes, 500))
                           for _ in range(N_PERM // 500)])         # (N_PERM, 80)
    res = {"per_net": {f"{t}|{s}": float(obs[i]) for i, (t, s) in enumerate(NETS)}}

    # A: per architecture
    res["A"] = {}
    for j, (t, lab) in enumerate(ARCHS):
        cols = slice(j * len(SEEDS), (j + 1) * len(SEEDS))
        k = int(np.argmin(obs[cols]))
        res["A"][t] = dict(best_seed=SEEDS[k], best_mean_p=float(obs[cols][k]),
                           corrected_p=corrected(obs[cols][k], null[:, cols].min(1)),
                           null_min_median=float(np.median(null[:, cols].min(1))))

    # B: pooled 80
    k = int(np.argmin(obs))
    res["B"] = dict(best=f"{NETS[k][0]}|{NETS[k][1]}", best_mean_p=float(obs[k]),
                    corrected_p=corrected(obs[k], null.min(1)),
                    null_min_median=float(np.median(null.min(1))))

    # C: random draws of 20 from the 80
    naive, corr, picks = [], [], []
    for _ in range(N_DRAW):
        S = rng.choice(len(NETS), DRAW_K, replace=False)
        k = S[np.argmin(obs[S])]
        naive.append(obs[k])
        corr.append(corrected(obs[k], null[:, S].min(1)))
        picks.append(f"{NETS[k][0]}|{NETS[k][1]}")
    naive, corr = np.array(naive), np.array(corr)
    # how often the naive rule "fires" when there is nothing: best-of-20 in null
    null_fire = float(np.mean([null[i, rng.choice(len(NETS), DRAW_K, replace=False)]
                               .min() < .05 for i in range(2000)]))
    uniq, cnt = np.unique(picks, return_counts=True)
    res["C"] = dict(n_draws=N_DRAW, naive_frac_below_05=float(np.mean(naive < .05)),
                    naive_median=float(np.median(naive)),
                    corrected_frac_below_05=float(np.mean(corr < .05)),
                    corrected_median=float(np.median(corr)),
                    null_naive_frac_below_05=null_fire,
                    most_picked=sorted(zip(uniq.tolist(), cnt.tolist()),
                                       key=lambda r: -r[1])[:5],
                    naive=naive.tolist(), corrected=corr.tolist())

    # D: held-out halves -- select on A, test the one chosen seed on B
    held = {"pooled": [], **{t: [] for t, _ in ARCHS}}
    for _ in range(N_SPLIT):
        iA, iB = {}, {}
        for m in mice:
            o = rng.permutation(sizes[m])
            iA[m], iB[m] = np.sort(o[: sizes[m] // 2]), np.sort(o[sizes[m] // 2:])
        sel = mean_p(X, Y, mice, idx=iA)
        # test half: calibrate the single chosen seed's mean p by permutation
        szB = {m: iB[m].size for m in mice}
        test_obs = mean_p(X, Y, mice, idx=iB)
        test_null = mean_p(X, Y, mice, make_perms(mice, szB, 200), idx=iB)
        for key, cols in [("pooled", np.arange(len(NETS)))] + \
                [(t, np.arange(j * len(SEEDS), (j + 1) * len(SEEDS)))
                 for j, (t, _) in enumerate(ARCHS)]:
            k = cols[np.argmin(sel[cols])]
            held[key].append(corrected(test_obs[k], test_null[:, k]))
    res["D"] = {k: dict(frac_below_05=float(np.mean(np.array(v) < .05)),
                        median_p=float(np.median(v)), p=v) for k, v in held.items()}
    res["null_min_pooled"] = null.min(1).tolist()
    print_ref(res, label)
    return res


def print_ref(res, label):
    print(f"\n{'=' * 78}\nBEST SEED vs {label}\n{'=' * 78}")
    print("A  best of 20 seeds, per architecture")
    for t, lab in ARCHS:
        a = res["A"][t]
        print(f"   {lab:8s} seed {a['best_seed']:<5} mean p {a['best_mean_p']:.4f}"
              f"   corrected p {a['corrected_p']:.4f}"
              f"   (null best-of-20 median {a['null_min_median']:.4f})")
    b = res["B"]
    print(f"B  best of all {len(NETS)}: {b['best']}  mean p {b['best_mean_p']:.4f}"
          f"   corrected p {b['corrected_p']:.4f}")
    c = res["C"]
    print(f"C  {c['n_draws']} random draws of {DRAW_K}: best seed naive mean p < .05 in "
          f"{c['naive_frac_below_05']:.1%} of draws (null rate "
          f"{c['null_naive_frac_below_05']:.1%}); corrected p < .05 in "
          f"{c['corrected_frac_below_05']:.1%}  (median corrected p "
          f"{c['corrected_median']:.3f})")
    print(f"   most often picked: {c['most_picked']}")
    print("D  held out (select on half, test on other half; 5% = chance)")
    for k, v in res["D"].items():
        print(f"   {k:10s} p < .05 in {v['frac_below_05']:.1%} of splits, "
              f"median p {v['median_p']:.3f}")


# ----------------------------------------------------------------- figure
def figure(out):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
    for r, (ref, rlab) in enumerate(REFS):
        res = out[ref]
        col = "#2a7ab9" if ref == "m1" else "#888888"
        ax = axes[r, 0]
        nm = np.array(res["null_min_pooled"])
        ax.hist(nm, bins=60, color="#cfd5db")
        ax.axvline(res["B"]["best_mean_p"], color=col, lw=2.2)
        ax.axvline(.05, color="#b4436c", ls="--", lw=1)
        ax.set_title(f"vs {rlab}: best of {len(NETS)} (line) vs shuffled best of {len(NETS)}\n"
                     f"corrected p = {res['B']['corrected_p']:.4f}", fontsize=10)
        ax.set_xlabel("mean p of the best network")
        ax = axes[r, 1]
        ax.hist(res["C"]["naive"], bins=40, alpha=.55, color="#b4436c", label="naive")
        ax.hist(res["C"]["corrected"], bins=40, alpha=.55, color=col, label="corrected")
        ax.axvline(.05, color="#222222", ls="--", lw=1)
        ax.set_title(f"random draws of {DRAW_K}: best seed's p\n"
                     f"naive <.05: {res['C']['naive_frac_below_05']:.0%} · "
                     f"corrected <.05: {res['C']['corrected_frac_below_05']:.0%}",
                     fontsize=10)
        ax.legend(fontsize=8, frameon=False)
        ax = axes[r, 2]
        keys = ["pooled"] + [t for t, _ in ARCHS]
        fr = [res["D"][k]["frac_below_05"] for k in keys]
        ax.bar(range(len(keys)), fr, color=col)
        ax.axhline(.05, color="#b4436c", ls="--", lw=1)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels(["pooled"] + [l for _, l in ARCHS], fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title("held out: chosen seed significant on the other half\n"
                     "(dashed = 5% chance)", fontsize=10)
        for a in axes[r]:
            a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"[{SUFFIX.strip('_') or 'trained'} networks]  "
                 "Does the best seed survive paying for its selection?  "
                 "top: against M1 · bottom: against the kinematics (positive control)",
                 fontsize=12)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIGDIR / f"best_seed_null{SUFFIX}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved best_seed_null{SUFFIX}.png/.svg")


def main():
    global TRAJ, SUFFIX, CACHE, OUT, ARCHS, NETS
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=SETS, default="trained")
    which = ap.parse_args().set
    TRAJ, SUFFIX = SETS[which]
    if which == "cue":                         # cue-only nets are recurrent only
        ARCHS = [a for a in ARCHS if a[0] != "mlp"]
        NETS = [(t, s) for t, _ in ARCHS for s in SEEDS]
    CACHE = HERE / f"best_seed_points{SUFFIX}.pkl"
    OUT = HERE / f"best_seed_null{SUFFIX}.json"
    ref, mice, net = load_points()
    print(f"{len(mice)} mice, {sum(len(ref[m]['m1']['circ']) for m in mice)} reaches, "
          f"{len(NETS)} networks")
    out = {"mice": mice, "seeds": SEEDS, "n_perm": N_PERM, "n_draw": N_DRAW,
           "n_split": N_SPLIT}
    for refkey, label in REFS:
        X, Y = build(ref, mice, net, refkey)
        out[refkey] = run_ref(X, Y, mice, label)
    json.dump(out, OUT.open("w"), indent=1)
    print(f"wrote {OUT.name}")
    figure(out)


if __name__ == "__main__":
    main()
