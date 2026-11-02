"""
tangling_mouse_ranks.py
=======================
Mouse-level tangling: is M1's most / least tangled mouse also the most / least
tangled for the networks, and is M1's own ranking of mice even stable?

  stability   M1's mouse ranking across the 18 tangling variants
              (tangling_robust.py), and a reach bootstrap (N_BOOT resamples of
              each mouse's reaches, default variant K=6, eps=0.1, median) giving
              each mouse's rank distribution
  extremes    per variant: does each network's most / least tangled mouse equal
              M1's?  Chance = 1/6.

Uses tangling_robust_cache.pkl (M1 averages) and recomputes M1 bootstrap averages
from spikes. Output: tangling_mouse_ranks.json
Run:  cd scripts/mouse_data && conda run -n myosuite python tangling_mouse_ranks.py
"""
import itertools, json, pickle, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from tangling_robust import tangling, KS, ALPHAS, SUMS, CONDS                       # noqa: E402
from reach_quality import keep_gids                                                # noqa: E402
from fixed_m1_compare import m1_counts, fast_resample                              # noqa: E402
from rotation_m1_rebuilt import BIN, SIG_BINS                                      # noqa: E402

N_BOOT = 1000
rng = np.random.default_rng(61)
c = pickle.load(open(HERE / "tangling_robust_cache.pkl", "rb"))
mice = c["mice"]
variants = list(itertools.product(KS, ALPHAS, SUMS))

def ranks(vals):                     # 1 = least tangled
    order = sorted(mice, key=lambda m: vals[m])
    return {m: order.index(m) + 1 for m in mice}

# --- M1 ranking across variants
m1_by_v = {v: {m: tangling(c["sys"]["M1"][m], *v) for m in mice} for v in variants}
rk = {m: [ranks(m1_by_v[v])[m] for v in variants] for m in mice}
print("M1 rank of each mouse across 18 variants (1 = least tangled, 6 = most):")
for m in mice:
    print(f"  M{m:<5} ranks {sorted(set(rk[m]))}  most-tangled in {sum(r == 6 for r in rk[m])}/18,"
          f" least in {sum(r == 1 for r in rk[m])}/18")

# --- reach bootstrap of M1 (default variant)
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
boot = {m: [] for m in mice}
for _ in range(N_BOOT):
    vals = {m: tangling(R[m][rng.integers(0, len(R[m]), len(R[m]))].mean(0), 6, 0.1, "median") for m in mice}
    for m, r in ranks(vals).items():
        boot[m].append(r)
print("\nM1 reach bootstrap (K=6, eps=0.1, median), rank distribution per mouse:")
for m in mice:
    b = np.array(boot[m])
    print(f"  M{m:<5} {len(gids[m]):3d} reaches  median rank {np.median(b):.0f}, 90% CI "
          f"[{np.percentile(b, 5):.0f}, {np.percentile(b, 95):.0f}], most-tangled {np.mean(b == 6):.0%}, "
          f"least {np.mean(b == 1):.0%}")

# --- extremes agreement with networks
groups = sorted({k.rsplit("|", 1)[0] for k in c["sys"] if k.count("|") == 2},
                key=lambda g: ([x for x, _, _ in CONDS].index(g.split("|")[0]), g))
res = {"m1_variant_ranks": rk, "m1_boot_ranks": {m: list(map(int, boot[m])) for m in mice}, "extremes": {}}
print("\nDoes the network's most / least tangled mouse equal M1's? (count over 18 variants; chance = 3/18)")
for g in groups + ["muscles", "kinematics"]:
    top = bot = 0
    for v in variants:
        if g in ("muscles", "kinematics"):
            nv = {m: tangling(c["sys"][g][m], *v) for m in mice}
        else:
            seeds = [k for k in c["sys"] if k.rsplit("|", 1)[0] == g]
            nv = {m: float(np.median([tangling(c["sys"][k][m], *v) for k in seeds])) for m in mice}
        r_m1, r_n = ranks(m1_by_v[v]), ranks(nv)
        top += int([m for m in mice if r_n[m] == 6][0] == [m for m in mice if r_m1[m] == 6][0])
        bot += int([m for m in mice if r_n[m] == 1][0] == [m for m in mice if r_m1[m] == 1][0])
    res["extremes"][g] = {"top_match": top, "bottom_match": bot}
    print(f"  {g:22s} most-tangled matches M1 {top:2d}/18   least-tangled matches M1 {bot:2d}/18")
json.dump(res, open(HERE / "tangling_mouse_ranks.json", "w"), indent=1)
