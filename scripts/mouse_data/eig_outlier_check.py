"""Is the MLP-M1 complex-eig correlation driven by one leverage point?
Leave-one-out (jackknife) + leverage, from the cached rows."""
import pickle
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr

HERE = Path(__file__).parent
rows = pickle.load(open(HERE / "resemblance_rows_full.pkl", "rb"))
mids = [r["mouse"] for r in rows]
m1 = np.array([r["vals"]["eigscore"]["m1_new"] for r in rows], float)
mlp = np.array([r["vals"]["eigscore"]["mlp"] for r in rows], float)
rnn = np.array([r["vals"]["eigscore"]["rnn"] for r in rows], float)

r_full, p_full = pearsonr(mlp, m1)
print(f"MLP-M1 full:  r={r_full:+.3f}  p={p_full:.3f}  (n={len(rows)})\n")

# leverage on the MLP axis (hat values), z-scores
zx = (mlp - mlp.mean()) / mlp.std()
zy = (m1 - m1.mean()) / m1.std()
h = 1/len(mlp) + zx**2 / np.sum(zx**2)          # hat value (leverage)

print(f"{'mouse':>6} {'MLP':>7} {'M1':>7} {'zMLP':>6} {'zM1':>6} {'leverage':>9} "
      f"{'r(drop)':>8} {'p(drop)':>8}")
for i, mid in enumerate(mids):
    keep = np.arange(len(mids)) != i
    rd, pd = pearsonr(mlp[keep], m1[keep])
    flag = "  <-- high lev." if h[i] > 2*np.mean(h) else ""
    print(f"{'M'+mid:>6} {mlp[i]:>7.3f} {m1[i]:>7.3f} {zx[i]:>6.2f} {zy[i]:>6.2f} "
          f"{h[i]:>9.3f} {rd:>8.3f} {pd:>8.3f}{flag}")

# range without the extreme-low mouse
lo = int(np.argmin(mlp))
keep = np.arange(len(mids)) != lo
rd, pd = pearsonr(mlp[keep], m1[keep])
print(f"\nLowest-MLP mouse = M{mids[lo]} (MLP={mlp[lo]:.3f}, M1={m1[lo]:.3f})")
print(f"Drop it -> MLP-M1 r={rd:+.3f} p={pd:.3f}   (was r={r_full:+.3f})")
# also Spearman (rank-based, robust to the leverage point)
from scipy.stats import spearmanr
rho, pr = spearmanr(mlp, m1)
print(f"\nSpearman (rank, leverage-robust): rho={rho:+.3f} p={pr:.3f}")
