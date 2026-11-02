"""
tangling_seed_report.py
=======================
The across-network analysis of build_seed_report.py (M1_NETWORK_SEED_RESULTS),
redone for TANGLING ONLY with the M1 measure that passes the spike-shuffle
control, all 20 seeds, and untrained networks as the reference.

Why only tangling: reach-averaged raw-smoothed M1 tangling is the one M1 measure
that beats its spike shuffle (m1_minimal_preproc.py, tangling_compare.py,
tangling_robust.py); the other four metrics fail it and sit at the untrained
level.

Tangling: Russo Q(t), top-K PCs, eps = ALPHA x total variance, summary = median
of Q(t) (tangling_robust.tangling). Default K=6, ALPHA=0.1; the 18 variants of
tangling_robust.py are re-run for the across-network test.
Trajectories (6 mice, 203 v2 reaches, onset + 1/3 s, 50 points), averaged over
each mouse's reaches:
    M1        raw smoothed rates, units >= 1 spike/reach (+ 100 spike shuffles),
              from tangling_robust_cache.pkl
    networks  hidden states, range-normalised; 4 input conditions (kin-driven,
              delay 25 / 50 ms, cue-only) x architectures x 20 seeds, trained
              and untrained (same seed, never trained; untrained gru_linear ==
              untrained rnn, so omitted)

Analyses, network = sampling unit (as in the seed report):
  A  level       per network, median over mice; trained vs untrained
                 (Mann-Whitney over seeds); networks below M1 in 6/6 mice.
  B  covariation per network, Pearson r over the 6 mice of log tangling vs M1
                 (Spearman alongside); across-network t-test and signed-rank of
                 r vs 0; trained vs untrained r (Mann-Whitney).
  C  shuffle null mean r over networks recomputed with spike-shuffled M1
                 (100 draws): does real M1 beat what its spike counts give?
  D  leave-one-mouse-out mean r, and B under all 18 tangling variants.

Output: tangling_seed_report.json, tangling_seed_cache.pkl
Run:    cd scripts/mouse_data && conda run -n myosuite python tangling_seed_report.py
"""
from __future__ import annotations

import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import mannwhitneyu, pearsonr, spearmanr, ttest_1samp, wilcoxon

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from reach_quality import keep_gids                                    # noqa: E402
from arch_common import DEVICE, load_reaches_by_mouse, neural_mice     # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from tangling_compare import CLS, CONDS, rangenorm, inputs_for         # noqa: E402
from tangling_robust import tangling, build_cache, KS, ALPHAS, SUMS    # noqa: E402

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
DEFAULT = (6, 0.1, "median")
CACHE = HERE / "tangling_seed_cache.pkl"
OUT = HERE / "tangling_seed_report.json"


def build_nets(mice):
    if CACHE.exists():
        return pickle.load(open(CACHE, "rb"))
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    bm = load_reaches_by_mouse(keep_mice=neural_mice())
    gids = {m: sorted(g for g in bm[m] if g in keep and g in al.get(m, {})
                      and g in wk.get(m, {})) for m in mice}
    del al, wk
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    Xm = {m: np.stack([scaler.transform(bm[m][g][0]).astype(np.float32) for g in gids[m]])
          for m in mice}
    Mo = bm[mice[0]][gids[mice[0]][0]][1].shape[-1]
    del bm
    nets = {}
    for cond, prefix, archs in CONDS:
        for trained in (True, False):
            for tag in archs:
                if not trained and tag == "gru_linear":
                    continue
                for s in SEEDS:
                    torch.manual_seed(s)
                    np.random.seed(s)
                    U0, _ = inputs_for(cond, Xm[mice[0]][:1])
                    n = CLS[tag](U0.shape[-1], Mo).to(DEVICE)
                    if trained:
                        n.load_state_dict(torch.load(HERE / f"{prefix}_{tag}_seed{s}.pt",
                                                     map_location=DEVICE, weights_only=True))
                    n.eval()
                    key = (cond, "trained" if trained else "untrained", tag, s)
                    nets[key] = {}
                    for m in mice:
                        U, off = inputs_for(cond, Xm[m])
                        with torch.no_grad():
                            Ut = torch.from_numpy(U).to(DEVICE)
                            H = (n._hidden(Ut) if tag == "mlp" else n.rnn(Ut)[0]).cpu().numpy()
                        nets[key][m] = rangenorm(np.mean([resample(h) for h in H[:, off:]], 0))
            print(f"   {cond} {'trained' if trained else 'untrained'} done", flush=True)
    pickle.dump(nets, open(CACHE, "wb"))
    return nets


def r_log(x, y):
    return float(pearsonr(np.log(x), np.log(y))[0])


def across(rs):
    rs = np.asarray(rs)
    return dict(mean=float(rs.mean()), sd=float(rs.std(ddof=1)),
                t=float(ttest_1samp(rs, 0).statistic), p=float(ttest_1samp(rs, 0).pvalue),
                wilcoxon_p=float(wilcoxon(rs).pvalue), n_pos=int(np.sum(rs > 0)), n=len(rs))


def main():
    c = build_cache()                       # M1 + shuffles (tangling_robust)
    mice = c["mice"]
    nets = build_nets(mice)
    groups = sorted({k[:3] for k in nets},
                    key=lambda g: ([x for x, _, _ in CONDS].index(g[0]), g[1], g[2]))

    def tvals(variant):
        T = lambda A: tangling(A, *variant)                       # noqa: E731
        m1 = np.array([T(c["sys"]["M1"][m]) for m in mice])
        shuf = np.array([[T(c["m1_shuf"][m][i]) for m in mice]
                         for i in range(len(c["m1_shuf"][mice[0]]))])
        net = {g: np.array([[T(nets[g + (s,)][m]) for m in mice] for s in SEEDS])
               for g in groups}
        return m1, shuf, net

    res = {"mice": mice, "seeds": SEEDS, "default": DEFAULT, "groups": {}}
    m1, shuf, net = tvals(DEFAULT)
    res["M1"] = m1.tolist()
    res["M1_shuffle_median"] = np.median(shuf, 0).tolist()
    for ref in ("muscles", "kinematics"):
        res[ref] = [tangling(c["sys"][ref][m], *DEFAULT) for m in mice]

    for g in groups:
        V = net[g]                                              # seeds x mice
        rs = [r_log(v, m1) for v in V]
        rho = [float(spearmanr(v, m1).correlation) for v in V]
        null_mean = np.array([np.mean([r_log(v, sh) for v in V]) for sh in shuf])
        loo = {m: float(np.mean([r_log(np.delete(v, i), np.delete(m1, i)) for v in V]))
               for i, m in enumerate(mice)}
        res["groups"]["|".join(g)] = dict(
            per_seed=V.tolist(),
            level=[float(np.median(v)) for v in V],
            n_below_m1_all=int(sum(np.all(v < m1) for v in V)),
            n_above_m1_all=int(sum(np.all(v > m1) for v in V)),
            r=rs, rho=rho, across_r=across(rs), across_rho=across(rho),
            shuffle_null_mean_r=null_mean.tolist(),
            p_vs_shuffle=float((1 + np.sum(null_mean >= np.mean(rs))) / (1 + len(null_mean))),
            loo_mean_r=loo)

    # trained vs untrained (same cond, same arch)
    for g in groups:
        if g[1] != "trained":
            continue
        u = (g[0], "untrained", g[2])
        if u not in groups:
            continue
        G, U = res["groups"]["|".join(g)], res["groups"]["|".join(u)]
        G["vs_untrained"] = dict(
            level_ratio=float(np.median(G["level"]) / np.median(U["level"])),
            level_p=float(mannwhitneyu(G["level"], U["level"]).pvalue),
            r_diff=float(np.mean(G["r"]) - np.mean(U["r"])),
            r_p=float(mannwhitneyu(G["r"], U["r"]).pvalue))

    # robustness over the 18 variants (across-network mean r and p)
    res["variants"] = {}
    for v in itertools.product(KS, ALPHAS, SUMS):
        m1v, _, netv = tvals(v)
        res["variants"][f"K{v[0]}|a{v[1]}|{v[2]}"] = {
            "|".join(g): dict(mean_r=float(np.mean(rr := [r_log(x, m1v) for x in netv[g]])),
                              p=float(ttest_1samp(rr, 0).pvalue),
                              level_ratio=float(np.median(netv[g]) / np.median(m1v)))
            for g in groups}
        print(f"   variant {v} done", flush=True)

    json.dump(res, OUT.open("w"), indent=1)
    report(res, groups)
    print(f"\nwrote {OUT.name}")


def report(res, groups):
    m1 = np.array(res["M1"])
    print(f"\nM1 tangling per mouse: " + "  ".join(f"M{m} {v:.3f}" for m, v in zip(res["mice"], m1)))
    print(f"\n{'network':34s}{'level':>7}{'xM1':>6}{'<M1 6/6':>8}{'mean r':>8}{'p':>8}"
          f"{'+ve':>6}{'p shuf':>8}{'LOO min..max':>15}{'vs untr r p':>13}{'lvl p':>9}")
    for g in groups:
        G = res["groups"]["|".join(g)]
        a, vu = G["across_r"], G.get("vs_untrained", {})
        loo = list(G["loo_mean_r"].values())
        print(f"{'|'.join(g):34s}{np.median(G['level']):7.3f}{np.median(G['level']) / np.median(m1):6.1f}"
              f"{G['n_below_m1_all']:>5}/20{a['mean']:+8.2f}{a['p']:8.4f}{a['n_pos']:>4}/20"
              f"{G['p_vs_shuffle']:8.3f}{min(loo):+8.2f}..{max(loo):+.2f}"
              + (f"{vu['r_p']:13.4f}{vu['level_p']:9.1e}" if vu else ""))
    print(f"\nAcross 18 variants: variants with mean r > 0 at p < .05")
    for g in groups:
        k = "|".join(g)
        vs = [v[k] for v in res["variants"].values()]
        print(f"  {k:34s} {sum(x['p'] < .05 and x['mean_r'] > 0 for x in vs):2d}/18   "
              f"mean r {min(x['mean_r'] for x in vs):+.2f}..{max(x['mean_r'] for x in vs):+.2f}")


if __name__ == "__main__":
    main()
