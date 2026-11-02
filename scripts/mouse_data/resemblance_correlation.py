"""
resemblance_correlation.py
==========================
The CORRELATION lens (magnitude-invariant): cross-mouse Pearson/Spearman of each
architecture's rotation metric against corrected M1's, from the cached rows.
This is the scale/offset-invariant question -- unaffected by "MLP rotates less".
"""
import pickle
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).parent
rows = pickle.load(open(HERE / "resemblance_rows_full.pkl", "rb"))
METRICS = [("rgr", "RGR"), ("r2_skew", "R2_skew"), ("antisym", "Antisymmetry"),
           ("eigscore", "Complex-eig"), ("tangling", "Tangling"), ("circ", "Circulation")]


def col(k, s):
    return np.array([r["vals"][k][s] for r in rows], float)


print(f"Cross-mouse correlation vs CORRECTED M1  (n={len(rows)} mice)")
print(f"{'metric':<13} {'RNN-M1 Pearson':>22} {'MLP-M1 Pearson':>22}")
for k, lab in METRICS:
    m1 = col(k, "m1_new"); out = []
    for a in ("rnn", "mlp"):
        x = col(k, a); ok = np.isfinite(x) & np.isfinite(m1)
        r, p = pearsonr(x[ok], m1[ok])
        out.append(f"r={r:+.2f} p={p:.3f}{'*' if p < 0.05 else ' '}")
    print(f"{lab:<13} {out[0]:>22} {out[1]:>22}")
