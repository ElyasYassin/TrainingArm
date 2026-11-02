"""
reach_tangling_variants.py
==========================
Reach-level M1-network tangling covariation (reach_tangling_corr.py) under
analysis variants meant to beat M1's single-reach noise. All variants fixed in
advance; every one is run on trained AND untrained networks, and reports M1's
own split-half reliability, so a variant only "works" if (a) it makes M1
tangling reproducible and (b) trained networks beat their untrained init.

Variants
  base           per reach (as reach_tangling_corr.py)
  smooth2/3      Gaussian smoothing 2x / 3x the default width (M1 only)
  hiunits        only units with >= 3 spikes/reach on average
  top50/top25    per mouse, only the reaches with the most M1 spikes
  no271          drop M271 (90 of 203 reaches, worst reach-quality mouse)
  ord3/ord5      chunks of 3 / 5 consecutive reaches in session order,
                 averaged before tangling (M1 rates and hidden states alike)
  vig3/vig5      chunks of 3 / 5 reaches sorted by movement vigour (kinematic
                 path length) -- chunks differ systematically in movement
  rnd3/rnd5      random chunks of 3 / 5, 10 repeats, median Z

Statistic: within-mouse Spearman across items (reaches or chunks), Stouffer Z
over mice (mice with < 4 items skipped). Per network one Z; across 20 seeds
mean Z; trained vs untrained Wilcoxon paired by seed; Holm over every
trained-network x variant test.
M1 reliability: units split in two random halves (20 splits), same statistic
between halves.

Output: reach_tangling_variants.json
Run:    cd scripts/mouse_data && conda run -n myosuite python reach_tangling_variants.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr, ttest_1samp, wilcoxon

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from reach_quality import keep_gids                                    # noqa: E402
from arch_common import DEVICE, load_reaches_by_mouse, neural_mice     # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from fixed_m1_compare import m1_counts, fast_resample                  # noqa: E402
from rotation_m1_rebuilt import BIN, SIG_BINS                          # noqa: E402
from tangling_compare import CLS, CONDS, rangenorm, inputs_for         # noqa: E402
from tangling_robust import tangling                                   # noqa: E402
from metrics_vs_untrained import holm                                  # noqa: E402

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
N_SPLIT, N_RND = 20, 10
OUT = HERE / "reach_tangling_variants.json"
rng = np.random.default_rng(81)
T = lambda A: tangling(A, 6, 0.1, "median")                             # noqa: E731
VARIANTS = ["base", "smooth2", "smooth3", "hiunits", "top50", "top25", "no271",
            "ord3", "ord5", "vig3", "vig5", "rnd3", "rnd5"]


def stouffer(x_by, y_by):
    zs = []
    for m in x_by:
        x, y = np.asarray(x_by[m], float), np.asarray(y_by[m], float)
        if len(x) < 4:
            continue
        rho = spearmanr(x, y).correlation
        if np.isfinite(rho):
            zs.append(np.arctanh(np.clip(rho, -.999, .999)) * np.sqrt(len(x) - 3))
    return float(np.sum(zs) / np.sqrt(len(zs))) if zs else np.nan


def chunks(idx, k):
    return [idx[i:i + k] for i in range(0, len(idx) - k + 1, k)]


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
    vigour = {m: np.array([np.sum(np.linalg.norm(np.diff(resample(bm[m][g][2]), axis=0), axis=1))
                           for g in gids[m]]) for m in mice}
    Mo = bm[mice[0]][gids[mice[0]][0]][1].shape[-1]
    del bm

    # ---------------- item definitions per variant: list of reach-index groups per mouse
    counts = {m: m1_counts(m, gids[m]) for m in mice}
    nspk = {m: np.array([C.sum() for C in counts[m]]) for m in mice}
    items = {}                      # variant -> list of {mouse: [idx arrays]} (one per repeat)
    one = lambda m: [np.array([i]) for i in range(len(gids[m]))]       # noqa: E731
    for v in ("base", "smooth2", "smooth3", "hiunits"):
        items[v] = [{m: one(m) for m in mice}]
    for v, q in (("top50", .5), ("top25", .75)):
        items[v] = [{m: [np.array([i]) for i in np.where(nspk[m] >= np.quantile(nspk[m], q))[0]]
                     for m in mice}]
    items["no271"] = [{m: one(m) for m in mice if m != "271"}]
    for k in (3, 5):
        items[f"ord{k}"] = [{m: chunks(np.arange(len(gids[m])), k) for m in mice}]
        items[f"vig{k}"] = [{m: chunks(np.argsort(vigour[m]), k) for m in mice}]
        items[f"rnd{k}"] = [{m: chunks(rng.permutation(len(gids[m])), k) for m in mice}
                            for _ in range(N_RND)]

    # ---------------- M1 per variant (+ split-half reliability)
    def rates(m, sig, min_spk, units=None):
        Cs = counts[m]
        ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= min_spk)[0] if units is None else units
        return [fast_resample(gaussian_filter1d(C / BIN, sig, axis=0))[:, ku] for C in Cs], ku

    def m1_setting(v):
        return {"smooth2": (2 * SIG_BINS, 1.0), "smooth3": (3 * SIG_BINS, 1.0),
                "hiunits": (SIG_BINS, 3.0)}.get(v, (SIG_BINS, 1.0))

    print("M1 variants + reliability ...", flush=True)
    m1_val, m1_rel = {}, {}
    rate_cache = {}
    for v in VARIANTS:
        sig, mn = m1_setting(v)
        key = (sig, mn)
        if key not in rate_cache:
            rate_cache[key] = {m: rates(m, sig, mn) for m in mice}
        R = rate_cache[key]
        m1_val[v] = [{m: [T(np.mean([R[m][0][i] for i in g], 0)) for g in rep[m]] for m in rep}
                     for rep in items[v]]
        zs = []
        for _ in range(N_SPLIT):
            a_by, b_by = {}, {}
            rep = items[v][0]
            for m in rep:
                p = rng.permutation(len(R[m][1]))
                h1, h2 = p[: len(p) // 2], p[len(p) // 2:]
                a_by[m] = [T(np.mean([R[m][0][i][:, h1] for i in g], 0)) for g in rep[m]]
                b_by[m] = [T(np.mean([R[m][0][i][:, h2] for i in g], 0)) for g in rep[m]]
            zs.append(stouffer(a_by, b_by))
        m1_rel[v] = float(np.median(zs))
        print(f"   {v:8s} items {sum(len(x) for x in items[v][0].values()):4d}"
              f"   M1 split-half Z {m1_rel[v]:+.2f}", flush=True)

    # ---------------- networks: hidden states once per network, all variants
    res = {"mice": mice, "variants": VARIANTS, "m1_reliability": m1_rel, "nets": {}}
    for cond, prefix, archs in CONDS:
        for trained in (True, False):
            for tag in archs:
                if not trained and tag == "gru_linear":
                    continue
                Z = {v: [] for v in VARIANTS}
                for s in SEEDS:
                    torch.manual_seed(s)
                    np.random.seed(s)
                    U0, _ = inputs_for(cond, Xm[mice[0]][:1])
                    n = CLS[tag](U0.shape[-1], Mo).to(DEVICE)
                    if trained:
                        n.load_state_dict(torch.load(HERE / f"{prefix}_{tag}_seed{s}.pt",
                                                     map_location=DEVICE, weights_only=True))
                    n.eval()
                    H = {}
                    for m in mice:
                        U, off = inputs_for(cond, Xm[m])
                        with torch.no_grad():
                            Ut = torch.from_numpy(U).to(DEVICE)
                            h = (n._hidden(Ut) if tag == "mlp" else n.rnn(Ut)[0]).cpu().numpy()
                        H[m] = np.stack([resample(x) for x in h[:, off:]])
                    single = {m: [T(rangenorm(H[m][i])) for i in range(len(H[m]))] for m in mice}
                    for v in VARIANTS:
                        zr = []
                        for r, rep in enumerate(items[v]):
                            if all(len(g) == 1 for m in rep for g in rep[m]):
                                net = {m: [single[m][g[0]] for g in rep[m]] for m in rep}
                            else:
                                net = {m: [T(rangenorm(H[m][g].mean(0))) for g in rep[m]] for m in rep}
                            zr.append(stouffer(m1_val[v][r], net))
                        Z[v].append(float(np.median(zr)))
                res["nets"][f"{cond}|{'trained' if trained else 'untrained'}|{tag}"] = Z
            print(f"   {cond} done", flush=True)

    # ---------------- statistics
    tests = []
    for key, Z in res["nets"].items():
        cond, st, tag = key.split("|")
        if st != "trained":
            continue
        U = res["nets"][f"{cond}|untrained|{'rnn' if tag == 'gru_linear' else tag}"]
        for v in VARIANTS:
            z, u = np.array(Z[v]), np.array(U[v])
            tests.append(dict(net=key, variant=v, mean_Z=float(z.mean()), mean_Z_untr=float(u.mean()),
                              p_zero=float(ttest_1samp(z, 0).pvalue),
                              p_untr=float(wilcoxon(z - u).pvalue) if np.any(z != u) else 1.0))
    for t, a, b in zip(tests, holm(np.array([t["p_zero"] for t in tests])),
                       holm(np.array([t["p_untr"] for t in tests]))):
        t["p_zero_holm"], t["p_untr_holm"] = float(a), float(b)
        t["positive_beyond_untrained"] = bool(t["mean_Z"] > 0 and a < .05 and b < .05
                                              and t["mean_Z"] > t["mean_Z_untr"])
    res["tests"] = tests
    json.dump(res, OUT.open("w"), indent=1)

    print(f"\nM1 split-half reliability (Z; > 1.96 = reproducible):")
    print("  " + "  ".join(f"{v} {m1_rel[v]:+.2f}" for v in VARIANTS))
    print(f"\nmean Z vs M1, trained (untrained) -- * = positive, significant, and beyond untrained (Holm)")
    nets = sorted({t["net"] for t in tests}, key=lambda k: ([c for c, _, _ in CONDS].index(k.split("|")[0]), k))
    print(f"{'network':28s}" + "".join(f"{v:>13s}" for v in VARIANTS))
    for k in nets:
        row = {t["variant"]: t for t in tests if t["net"] == k}
        print(f"{k:28s}" + "".join(
            f"{row[v]['mean_Z']:+6.2f}({row[v]['mean_Z_untr']:+5.1f}){'*' if row[v]['positive_beyond_untrained'] else ' '}"
            for v in VARIANTS))
    print(f"\n{sum(t['positive_beyond_untrained'] for t in tests)} of {len(tests)} tests positive & beyond untrained")
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
