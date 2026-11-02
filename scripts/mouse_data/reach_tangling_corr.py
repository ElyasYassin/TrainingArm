"""
reach_tangling_corr.py
======================
Reach-level tangling covariation: are reaches with low M1 tangling also low in
the network (and high with high)?

Per reach (6 mice, 203 v2 reaches, onset + 1/3 s, 50 points):
    M1        raw smoothed rates, units >= 1 spike/reach on average in that
              mouse; Russo tangling (K=6, eps=0.1 x var, median of Q(t))
    network   hidden states for that reach, range-normalised, same tangling;
              every condition x architecture, 20 seeds, trained and untrained
    kinematics the reach's 18-dim input, range-normalised (reference)

Statistic: within each mouse, Spearman rho across its reaches between M1 and
network tangling; combined over mice by Stouffer Z (Fisher z x sqrt(n-3)).
One Z per network. Across the 20 seeds: mean Z, t-test vs 0, and trained vs
untrained (Wilcoxon paired by seed). |Z| > 1.96 is significant for one network.

Reliability ceiling: per-reach M1 tangling recomputed on two random halves of
the units (50 splits); the within-mouse Spearman between halves says how much
reach-to-reach variation in M1 tangling is reproducible at all. A network
cannot correlate with M1 beyond that ceiling.

Output: reach_tangling_corr.json
Run:    cd scripts/mouse_data && conda run -n myosuite python reach_tangling_corr.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr, ttest_1samp, wilcoxon

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from reach_quality import keep_gids                                    # noqa: E402
from arch_common import DEVICE, load_reaches_by_mouse, neural_mice     # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from fixed_m1_compare import m1_counts                                 # noqa: E402
from tangling_compare import CLS, CONDS, CLAB, rangenorm, inputs_for   # noqa: E402
from tangling_corr import m1_rates                                     # noqa: E402
from tangling_robust import tangling                                   # noqa: E402

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
N_SPLIT = 50
OUT = HERE / "reach_tangling_corr.json"
rng = np.random.default_rng(61)
T = lambda A: tangling(A, 6, 0.1, "median")                             # noqa: E731


def stouffer(x_by, y_by, mice):
    zs = []
    for m in mice:
        x, y = np.asarray(x_by[m], float), np.asarray(y_by[m], float)
        ok = np.isfinite(x) & np.isfinite(y)
        rho = spearmanr(x[ok], y[ok]).correlation
        if np.isfinite(rho):
            zs.append(np.arctanh(np.clip(rho, -.999, .999)) * np.sqrt(ok.sum() - 3))
    return float(np.sum(zs) / np.sqrt(len(zs)))


def main():
    ref = json.load(open(HERE / "reach_all_metrics.json"))["points"]
    mice = sorted(ref, key=int)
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
    kin = {m: [T(rangenorm(resample(bm[m][g][2]))) for g in gids[m]] for m in mice}
    Mo = bm[mice[0]][gids[mice[0]][0]][1].shape[-1]
    del bm

    print("M1 per reach + split-half reliability ...", flush=True)
    m1, rel = {}, []
    halves = {m: [] for m in mice}
    for m in mice:
        Cs = m1_counts(m, gids[m])
        ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= 1.0)[0]
        R = [m1_rates(C, ku) for C in Cs]
        m1[m] = [T(r) for r in R]
        for _ in range(N_SPLIT):
            p = rng.permutation(len(ku))
            a, b = p[: len(p) // 2], p[len(p) // 2:]
            halves[m].append(([T(r[:, a]) for r in R], [T(r[:, b]) for r in R]))
    for i in range(N_SPLIT):
        rel.append(stouffer({m: halves[m][i][0] for m in mice},
                            {m: halves[m][i][1] for m in mice}, mice))
    rho_half = {m: float(np.median([spearmanr(*halves[m][i]).correlation for i in range(N_SPLIT)]))
                for m in mice}
    res = {"mice": mice, "n_reaches": {m: len(gids[m]) for m in mice},
           "m1_split_half_Z": float(np.median(rel)), "m1_split_half_rho": rho_half,
           "kin_Z": stouffer(m1, kin, mice), "nets": {}}
    print(f"   split-half Z {res['m1_split_half_Z']:+.2f}; per mouse rho "
          + " ".join(f"M{m} {v:+.2f}" for m, v in rho_half.items()), flush=True)

    for cond, prefix, archs in CONDS:
        for trained in (True, False):
            for tag in archs:
                if not trained and tag == "gru_linear":
                    continue
                zs, zk = [], []
                for s in SEEDS:
                    torch.manual_seed(s)
                    np.random.seed(s)
                    U0, _ = inputs_for(cond, Xm[mice[0]][:1])
                    n = CLS[tag](U0.shape[-1], Mo).to(DEVICE)
                    if trained:
                        n.load_state_dict(torch.load(HERE / f"{prefix}_{tag}_seed{s}.pt",
                                                     map_location=DEVICE, weights_only=True))
                    n.eval()
                    net = {}
                    for m in mice:
                        U, off = inputs_for(cond, Xm[m])
                        with torch.no_grad():
                            Ut = torch.from_numpy(U).to(DEVICE)
                            H = (n._hidden(Ut) if tag == "mlp" else n.rnn(Ut)[0]).cpu().numpy()
                        net[m] = [T(rangenorm(resample(h))) for h in H[:, off:]]
                    zs.append(stouffer(m1, net, mice))
                    zk.append(stouffer(kin, net, mice))
                key = f"{cond}|{'trained' if trained else 'untrained'}|{tag}"
                res["nets"][key] = dict(Z=zs, Z_kin=zk)
            print(f"   {cond} done", flush=True)

    for key, d in res["nets"].items():
        z = np.array(d["Z"])
        d.update(mean_Z=float(z.mean()), p=float(ttest_1samp(z, 0).pvalue),
                 n_sig_pos=int(np.sum(z > 1.96)), n_sig_neg=int(np.sum(z < -1.96)),
                 mean_Z_kin=float(np.mean(d["Z_kin"])))
        cond, st, tag = key.split("|")
        if st == "trained":
            u = res["nets"].get(f"{cond}|untrained|{'rnn' if tag == 'gru_linear' else tag}")
            if u:
                d["p_vs_untrained"] = float(wilcoxon(z - np.array(u["Z"])).pvalue)
    json.dump(res, OUT.open("w"), indent=1)

    print(f"\nM1 per-reach tangling reliability (unit split-half): Z {res['m1_split_half_Z']:+.2f}")
    print(f"M1 vs kinematics per-reach tangling: Z {res['kin_Z']:+.2f}")
    print(f"\n{'network':32s}{'mean Z vs M1':>13}{'p':>8}{'sig+':>6}{'sig-':>6}{'p vs untr':>11}{'Z vs kin':>10}")
    for key, d in res["nets"].items():
        print(f"{key:32s}{d['mean_Z']:+13.2f}{d['p']:8.3f}{d['n_sig_pos']:>4}/20{d['n_sig_neg']:>4}/20"
              + (f"{d['p_vs_untrained']:11.3f}" if "p_vs_untrained" in d else " " * 11)
              + f"{d['mean_Z_kin']:+10.2f}")
    print(f"\nwrote {OUT.name}")


if __name__ == "__main__":
    main()
