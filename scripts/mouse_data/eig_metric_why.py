"""
eig_metric_why.py
=================
Why does MLP-M1 cross-mouse correlation show up strongly for Complex-eig but
weakly for the other A-matrix-derived metrics (RGR, R2_skew)? Test the SNR /
numerical-stability explanation directly from the cached rows.

For each metric report, across the 8 mice:
  * M1 spread (std, range, coeff. of variation) -- is M1's own value well-resolved
    or compressed near a floor / dominated by noise?
  * the RGR denominator R2_full for M1 (recovered as r2_skew/rgr) -- is it the
    small, unstable quantity the docs warn about?
  * MLP-M1 and RNN-M1 Pearson r, next to that spread.
"""
import pickle
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr

HERE = Path(__file__).parent
rows = pickle.load(open(HERE / "resemblance_rows_full.pkl", "rb"))
METRICS = [("rgr", "RGR"), ("r2_skew", "R2_skew"), ("antisym", "Antisymmetry"),
           ("eigscore", "Complex-eig"), ("circ", "Circulation")]


def col(k, s):
    return np.array([r["vals"][k][s] for r in rows], float)


# recover R2_full for M1 (RGR = R2_skew / R2_full)
r2skew_m1 = col("r2_skew", "m1_new")
rgr_m1 = col("rgr", "m1_new")
r2full_m1 = r2skew_m1 / rgr_m1
print(f"M1 R2_full (RGR denominator) across mice: "
      f"mean={np.nanmean(r2full_m1):.3f}  min={np.nanmin(r2full_m1):.3f}  "
      f"max={np.nanmax(r2full_m1):.3f}   (small+noisy -> RGR ratio unstable)\n")

print(f"{'metric':<13} {'M1 mean':>8} {'M1 std':>8} {'M1 CV':>7} {'M1 range':>10} "
      f"{'RNN-M1 r':>9} {'MLP-M1 r':>9}")
for k, lab in METRICS:
    m1 = col(k, "m1_new")
    cv = np.nanstd(m1) / (abs(np.nanmean(m1)) + 1e-9)
    rng = np.nanmax(m1) - np.nanmin(m1)
    rr = pearsonr(col(k, "rnn"), m1)[0]
    rm = pearsonr(col(k, "mlp"), m1)[0]
    print(f"{lab:<13} {np.nanmean(m1):>8.3f} {np.nanstd(m1):>8.3f} {cv:>7.2f} "
          f"{rng:>10.3f} {rr:>9.2f} {rm:>9.2f}")

# how redundant is complex-eig with the others (do they carry the same M1 info)?
print("\nCross-metric corr of M1 values (are these the 'same' measurement?):")
labs = [l for _, l in METRICS]
X = np.vstack([col(k, "m1_new") for k, _ in METRICS])
C = np.corrcoef(X)
print(f"{'':<13}" + "".join(f"{l[:9]:>10}" for l in labs))
for i, l in enumerate(labs):
    print(f"{l:<13}" + "".join(f"{C[i, j]:>10.2f}" for j in range(len(labs))))
