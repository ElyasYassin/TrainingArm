"""
tangling_extremes.py
====================
Do the most (and least) tangled reaches in M1 coincide with the most (least)
tangled reaches in the network?

Per mouse: rank reaches by per-reach tangling (Russo, K=6, eps=0.1, median Q)
in M1 and in the network; take the top-k (most tangled) and bottom-k (least
tangled) of each; count reaches shared. k in {2, 3, 20% of the mouse's reaches}.
Score per network = total shared over 6 mice (top and bottom separately and
combined); chance = sum_m k^2 / n_m; p = permutation of the network's reach
labels within each mouse (N_PERM), one-sided.

M1 per reach at 2x smoothing (the setting where per-reach M1 tangling is
reliable; reach_tangling_variants.py) and at default smoothing.
Networks: delay 25, delay 50, cue-only, all architectures, 20 seeds, trained
and untrained. Ceiling: M1 units split in half (20 splits), same overlap
between the halves.

Output: tangling_extremes.json
Run:    cd scripts/mouse_data && conda run -n myosuite python tangling_extremes.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.stats import ttest_1samp, wilcoxon

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from reach_quality import keep_gids                                    # noqa: E402
from arch_common import DEVICE, load_reaches_by_mouse, neural_mice     # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from fixed_m1_compare import m1_counts, fast_resample                  # noqa: E402
from rotation_m1_rebuilt import BIN, SIG_BINS                          # noqa: E402
from tangling_compare import CLS, CONDS, rangenorm, inputs_for         # noqa: E402
from tangling_robust import tangling                                   # noqa: E402

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
COND_USE = ["fb25only", "fb50only", "cue"]
KS = ["2", "3", "20pct"]
N_PERM, N_SPLIT = 2000, 20
T = lambda A: tangling(A, 6, 0.1, "median")                             # noqa: E731
OUT = HERE / "tangling_extremes.json"
rng = np.random.default_rng(101)


def kval(k, n):
    return max(1, int(round(.2 * n))) if k == "20pct" else int(k)


def overlap(a, b, k):
    """shared reaches among top-k and among bottom-k of a and b"""
    oa, ob = np.argsort(a), np.argsort(b)
    top = len(set(oa[-k:]) & set(ob[-k:]))
    bot = len(set(oa[:k]) & set(ob[:k]))
    return top, bot


def score(m1, net, mice):
    """dict k -> (top, bottom) totals over mice"""
    out = {}
    for k in KS:
        t = b = 0
        for m in mice:
            tt, bb = overlap(m1[m], net[m], kval(k, len(m1[m])))
            t += tt
            b += bb
        out[k] = (t, b)
    return out


def perm_p(m1, net, mice, obs):
    null = {k: [] for k in KS}
    for _ in range(N_PERM):
        sh = {m: rng.permutation(net[m]) for m in mice}
        s = score(m1, sh, mice)
        for k in KS:
            null[k].append(s[k])
    out = {}
    for k in KS:
        nt = np.array([x[0] for x in null[k]]); nb = np.array([x[1] for x in null[k]])
        both = nt + nb
        out[k] = dict(p_top=float((1 + np.sum(nt >= obs[k][0])) / (1 + N_PERM)),
                      p_bot=float((1 + np.sum(nb >= obs[k][1])) / (1 + N_PERM)),
                      p_both=float((1 + np.sum(both >= sum(obs[k]))) / (1 + N_PERM)))
    return out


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
    Mo = bm[mice[0]][gids[mice[0]][0]][1].shape[-1]
    del bm
    n = {m: len(gids[m]) for m in mice}
    chance = {k: sum(kval(k, n[m]) ** 2 / n[m] for m in mice) for k in KS}

    m1, ceil = {}, {}
    for lab, sig in (("smooth2", 2 * SIG_BINS), ("default", SIG_BINS)):
        R = {}
        for m in mice:
            Cs = m1_counts(m, gids[m])
            ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= 1.0)[0]
            R[m] = [fast_resample(gaussian_filter1d(C / BIN, sig, axis=0))[:, ku] for C in Cs]
        m1[lab] = {m: np.array([T(r) for r in R[m]]) for m in mice}
        sc = {k: [] for k in KS}
        for _ in range(N_SPLIT):
            A, B = {}, {}
            for m in mice:
                p = rng.permutation(R[m][0].shape[1])
                h1, h2 = p[: len(p) // 2], p[len(p) // 2:]
                A[m] = np.array([T(r[:, h1]) for r in R[m]])
                B[m] = np.array([T(r[:, h2]) for r in R[m]])
            s = score(A, B, mice)
            for k in KS:
                sc[k].append(sum(s[k]))
        ceil[lab] = {k: float(np.mean(sc[k])) for k in KS}
    print("chance (top + bottom): " + "  ".join(f"k={k}: {2 * chance[k]:.2f}" for k in KS))
    print("M1 split-half ceiling: " + "  ".join(f"{lab} " + ", ".join(f"k={k} {v:.2f}" for k, v in c.items())
                                                for lab, c in ceil.items()), flush=True)

    res = {"mice": mice, "n": n, "chance_each_side": chance, "m1_ceiling_both": ceil, "nets": {}}
    for cond, prefix, archs in CONDS:
        if cond not in COND_USE:
            continue
        for trained in (True, False):
            for tag in archs:
                if not trained and tag == "gru_linear":
                    continue
                rows = []
                for s in SEEDS:
                    torch.manual_seed(s)
                    np.random.seed(s)
                    U0, _ = inputs_for(cond, Xm[mice[0]][:1])
                    net = CLS[tag](U0.shape[-1], Mo).to(DEVICE)
                    if trained:
                        net.load_state_dict(torch.load(HERE / f"{prefix}_{tag}_seed{s}.pt",
                                                       map_location=DEVICE, weights_only=True))
                    net.eval()
                    tv = {}
                    for m in mice:
                        U, off = inputs_for(cond, Xm[m])
                        with torch.no_grad():
                            Ut = torch.from_numpy(U).to(DEVICE)
                            H = (net._hidden(Ut) if tag == "mlp" else net.rnn(Ut)[0]).cpu().numpy()
                        tv[m] = np.array([T(rangenorm(resample(h))) for h in H[:, off:]])
                    row = {"seed": s}
                    for lab in m1:
                        obs = score(m1[lab], tv, mice)
                        row[lab] = {k: dict(top=obs[k][0], bottom=obs[k][1], **pp)
                                    for k, pp in perm_p(m1[lab], tv, mice, obs).items()}
                    rows.append(row)
                res["nets"][f"{cond}|{'trained' if trained else 'untrained'}|{tag}"] = rows
            print(f"   {cond} done", flush=True)
    json.dump(res, OUT.open("w"), indent=1)
    report(res)


def report(res):
    ch = res["chance_each_side"]
    for lab in ("smooth2", "default"):
        print(f"\n{'=' * 104}\nM1 {lab}: shared extreme reaches (top + bottom, summed over 6 mice), "
              f"mean over 20 seeds\nchance " + "  ".join(f"k={k} {2 * ch[k]:.2f}" for k in KS)
              + "   | M1 split-half ceiling " + "  ".join(f"k={k} {v:.2f}" for k, v in res["m1_ceiling_both"][lab].items())
              + f"\n{'=' * 104}")
        print(f"{'network':28s}" + "".join(f"{'k=' + k:>26s}" for k in KS))
        for key, rows in res["nets"].items():
            cells = []
            for k in KS:
                both = np.array([r[lab][k]["top"] + r[lab][k]["bottom"] for r in rows])
                nsig = sum(r[lab][k]["p_both"] < .05 for r in rows)
                p = ttest_1samp(both - 2 * ch[k], 0).pvalue
                cells.append(f"{both.mean():5.2f} (t-p {p:.3f}) sig {nsig:2d}/20")
            print(f"{key:28s}" + "".join(f"{c:>26s}" for c in cells))
        print("\n  trained vs untrained (Wilcoxon paired by seed), k=20pct:")
        for key, rows in res["nets"].items():
            if "|trained|" not in key:
                continue
            cond, _, tag = key.split("|")
            u = res["nets"][f"{cond}|untrained|{'rnn' if tag == 'gru_linear' else tag}"]
            a = np.array([r[lab]["20pct"]["top"] + r[lab]["20pct"]["bottom"] for r in rows])
            b = np.array([r[lab]["20pct"]["top"] + r[lab]["20pct"]["bottom"] for r in u])
            p = wilcoxon(a - b).pvalue if np.any(a != b) else 1.0
            print(f"    {key:28s} trained {a.mean():5.2f}  untrained {b.mean():5.2f}  p {p:.3f}")
    print("\nTop-3 seeds from seed_mean_p (M1 smooth2):")
    for key, s in (("cue|trained|rnn", 123), ("cue|trained|gru_linear", 89), ("cue|trained|rnn", 42)):
        r = next(x for x in res["nets"][key] if x["seed"] == s)
        print(f"  {key} s{s}: " + "  ".join(
            f"k={k} top {r['smooth2'][k]['top']} bottom {r['smooth2'][k]['bottom']} (p {r['smooth2'][k]['p_both']:.3f})"
            for k in KS))


if __name__ == "__main__":
    main()
