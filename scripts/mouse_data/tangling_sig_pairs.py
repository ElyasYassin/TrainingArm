"""
tangling_sig_pairs.py
=====================
Mouse-level comparison restricted to the M1 differences that are real.

1  Which pairs of mice differ in M1 tangling beyond reach-sampling noise?
   Reach bootstrap (N_BOOT resamples of each mouse's reaches), default variant
   (K=6, eps=0.1, median); per pair, two-sided bootstrap p = 2 x min(share of
   resamples with A>B, share with A<B); Holm correction over the 15 pairs.
2  For each surviving pair, does each network (and muscles / kinematics) order
   the two mice the same way? Network values: median over seeds of the
   reach-averaged trajectory (tangling_robust_cache.pkl), checked under all 18
   tangling variants. Chance agreement = 50% per pair.

Output: tangling_sig_pairs.json
Run:    cd scripts/mouse_data && conda run -n myosuite python tangling_sig_pairs.py
"""
import itertools, json, pickle, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import binomtest
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from tangling_robust import tangling, KS, ALPHAS, SUMS, CONDS                       # noqa: E402
from reach_quality import keep_gids                                                # noqa: E402
from fixed_m1_compare import m1_counts, fast_resample                              # noqa: E402
from rotation_m1_rebuilt import BIN, SIG_BINS                                      # noqa: E402

N_BOOT, DEFAULT = 2000, (6, 0.1, "median")
rng = np.random.default_rng(71)
c = pickle.load(open(HERE / "tangling_robust_cache.pkl", "rb"))
mice = c["mice"]
variants = list(itertools.product(KS, ALPHAS, SUMS))

ref = json.load(open(HERE / "reach_all_metrics.json"))["points"]
al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
v2 = pickle.load(open(HERE / "traj_v2.pkl", "rb"))
keep = keep_gids("v2")
gids = {m: sorted(g for g in v2[m] if g in keep and g in al.get(m, {}) and g in wk.get(m, {})) for m in mice}
del al, wk, v2
R = {}
for m in mice:
    Cs = m1_counts(m, gids[m])
    ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= 1.0)[0]
    R[m] = np.array([fast_resample(gaussian_filter1d(C / BIN, SIG_BINS, axis=0))[:, ku] for C in Cs])
obs = {m: tangling(R[m].mean(0), *DEFAULT) for m in mice}
B = {m: np.array([tangling(R[m][rng.integers(0, len(R[m]), len(R[m]))].mean(0), *DEFAULT)
                  for _ in range(N_BOOT)]) for m in mice}

pairs = []
for a, b in itertools.combinations(mice, 2):
    d = B[a] - B[b]
    p = min(1.0, 2 * min(np.mean(d > 0), np.mean(d < 0)) + 1 / N_BOOT)
    pairs.append(dict(a=a, b=b, obs_a=obs[a], obs_b=obs[b], p=float(p)))
pairs.sort(key=lambda x: x["p"])
for i, pr in enumerate(pairs):                      # Holm step-down
    pr["p_holm"] = min(1.0, max(q["p"] * (len(pairs) - j) for j, q in enumerate(pairs[:i + 1])))
print("M1 pairwise tangling differences (reach bootstrap, K=6, eps=0.1, median):")
for pr in pairs:
    lo, hi = (pr["a"], pr["b"]) if pr["obs_a"] < pr["obs_b"] else (pr["b"], pr["a"])
    print(f"  M{lo:<4} < M{hi:<4}  {min(pr['obs_a'], pr['obs_b']):.3f} vs {max(pr['obs_a'], pr['obs_b']):.3f}"
          f"   p {pr['p']:.4f}   Holm {pr['p_holm']:.4f}" + ("   SIGNIFICANT" if pr["p_holm"] < .05 else ""))
sig = [(pr["a"], pr["b"]) if pr["obs_a"] < pr["obs_b"] else (pr["b"], pr["a"])
       for pr in pairs if pr["p_holm"] < .05]
print(f"\n{len(sig)} significant pairs (lower, higher): {sig}")

groups = sorted({k.rsplit('|', 1)[0] for k in c["sys"] if k.count('|') == 2},
                key=lambda g: ([x for x, _, _ in CONDS].index(g.split('|')[0]), g))
res = {"pairs": pairs, "significant": sig, "agreement": {}}
if sig:
    print(f"\nDo networks order these {len(sig)} pairs like M1? (agreements out of "
          f"{len(sig)} pairs x 18 variants = {len(sig) * 18}; chance 50%)")
    for g in groups + ["muscles", "kinematics"]:
        agree = tot = 0
        per_pair = []
        for lo, hi in sig:
            n_ok = 0
            for v in variants:
                if g in ("muscles", "kinematics"):
                    tl, th = tangling(c["sys"][g][lo], *v), tangling(c["sys"][g][hi], *v)
                else:
                    ks = [k for k in c["sys"] if k.rsplit('|', 1)[0] == g]
                    tl = float(np.median([tangling(c["sys"][k][lo], *v) for k in ks]))
                    th = float(np.median([tangling(c["sys"][k][hi], *v) for k in ks]))
                n_ok += int(tl < th)
            per_pair.append(n_ok)
            agree += n_ok
            tot += len(variants)
        # default-variant agreement, one vote per pair
        res["agreement"][g] = dict(agree=agree, total=tot, per_pair=per_pair)
        print(f"  {g:22s} {agree:3d}/{tot} ({agree / tot:.0%})   per pair: "
              + "  ".join(f"M{lo}<M{hi}:{n}/18" for (lo, hi), n in zip(sig, per_pair)))
json.dump(res, open(HERE / "tangling_sig_pairs.json", "w"), indent=1)
