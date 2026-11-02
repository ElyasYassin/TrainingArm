"""Can we run a t-test on 2 low- vs 2 high-tangling mice? Check with real values."""
import pickle
from pathlib import Path
import numpy as np
from scipy.stats import ttest_ind, mannwhitneyu
from itertools import combinations

HERE = Path(__file__).parent
rows = pickle.load(open(HERE / "resemblance_rows_full.pkl", "rb"))
mids = [r["mouse"] for r in rows]
tang = {k: np.array([r["vals"]["tangling"][k] for r in rows], float)
        for k in ("m1_new", "rnn", "mlp")}

order = np.argsort(tang["m1_new"])
low, high = order[:2], order[-2:]
print("Grouped by M1 (neural) tangling:")
print(f"  LOW  2 mice: {[ 'M'+mids[i] for i in low ]}  M1={tang['m1_new'][low].round(0)}")
print(f"  HIGH 2 mice: {[ 'M'+mids[i] for i in high]}  M1={tang['m1_new'][high].round(0)}\n")

for k, lab in (("m1_new", "M1 (neural)"), ("rnn", "RNN"), ("mlp", "MLP")):
    lo, hi = tang[k][low], tang[k][high]
    ts = ttest_ind(lo, hi, equal_var=True)
    tw = ttest_ind(lo, hi, equal_var=False)
    print(f"{lab:<12} low={lo.round(0)} (sd={lo.std(ddof=1):.0f})  high={hi.round(0)} (sd={hi.std(ddof=1):.0f})")
    print(f"             Student t p={ts.pvalue:.3f} (df=2)   Welch t p={tw.pvalue:.3f}")

# Nonparametric ceiling: with 2 vs 2, what is the SMALLEST achievable p?
u = mannwhitneyu([1, 2], [3, 4], alternative="two-sided")   # perfectly separated 2v2
print(f"\nMann-Whitney, best-case perfectly separated 2 vs 2:  min two-sided p = {u.pvalue:.3f}")
print("=> a rank/permutation test on 2-vs-2 can NEVER reach p<0.05 (only 6 orderings).")

# how many distinct group assignments of 8 into 2+2 extremes? and outlier dominance
print(f"\nHigh group M1 values differ by {tang['m1_new'][high].max()/tang['m1_new'][high].min():.0f}x "
      f"(within-group SD huge; driven by the M271 outlier).")
