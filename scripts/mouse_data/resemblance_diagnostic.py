"""
resemblance_diagnostic.py
=========================
Is MLP's across-the-board resemblance to (corrected) M1 six independent facts, or
one fact (rotation magnitude) replicated across correlated metrics?

Tests, all on the cached corrected-M1 rows (resemblance_rows_both.pkl):
  1. Ordering: on each dimensionless metric, per mouse, is M1 < MLP < RNN
     (MLP sandwiched between cortex and RNN)? If ~always, "MLP closer" is forced.
  2. closer==lower: is the arch closer to M1 always the LESS-rotational one?
  3. Inter-metric correlation of the model values (do the metrics move together
     -> one latent factor?).
  4. Decisive test: collapse the 4 dimensionless metrics to ONE per-system scalar
     ("rotation strength"). Does MLP win closeness on that single scalar as strongly
     as on the 6-metric tally? If yes, the extra metrics add no independent evidence.

Run:  cd scripts/mouse_data && conda run -n myosuite python resemblance_diagnostic.py
"""
from __future__ import annotations
import pickle
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).parent
DIMLESS = [("r2_skew", "R2_skew"), ("antisym", "Antisymmetry"),
           ("eigscore", "Complex-eig"), ("circ", "Circulation")]
M1 = "m1_new"

rows = pickle.load(open(HERE / "resemblance_rows_both.pkl", "rb"))
mids = [r["mouse"] for r in rows]
n = len(rows)


def col(metric, sys):
    return np.array([r["vals"][metric][sys] for r in rows], float)


print(f"n={n} mice, corrected M1\n")

# 1 + 2: ordering and closer==lower, per dimensionless metric
print("=" * 74)
print("1/2. Per metric: is MLP sandwiched M1<MLP<RNN, and is 'closer' = 'lower'?")
print("=" * 74)
print(f"{'metric':<14} {'MLP between':>12} {'closer=lower':>14} {'MLP closer':>11}")
between_tot = lower_tot = tot = 0
for key, label in DIMLESS:
    m1, rnn, mlp = col(key, M1), col(key, "rnn"), col(key, "mlp")
    between = np.sum((mlp > m1) & (mlp < rnn) | (mlp < m1) & (mlp > rnn))  # MLP between M1 and RNN
    dr, dm = np.abs(rnn - m1), np.abs(mlp - m1)
    closer_mlp = dm < dr
    lower = mlp < rnn                       # is MLP the less-rotational model?
    closer_is_lower = np.sum(closer_mlp == lower)
    print(f"{label:<14} {f'{between}/{n}':>12} {f'{closer_is_lower}/{n}':>14} {f'{int(closer_mlp.sum())}/{n}':>11}")
    between_tot += between; lower_tot += closer_is_lower; tot += n
print(f"{'ALL':<14} {f'{between_tot}/{tot}':>12} {f'{lower_tot}/{tot}':>14}")
print("  -> if 'MLP between' and 'closer=lower' are near-total, the win is magnitude-driven.")

# 3: inter-metric correlation of model values (pooled RNN+MLP, z within metric)
print("\n" + "=" * 74)
print("3. Do the 4 dimensionless metrics move together? (corr of model values)")
print("=" * 74)
# build matrix: rows = 2*n model-observations, cols = 4 metrics, z-scored per metric
X = []
for key, _ in DIMLESS:
    vals = np.concatenate([col(key, "rnn"), col(key, "mlp")])
    vals = (vals - np.nanmean(vals)) / (np.nanstd(vals) + 1e-12)
    X.append(vals)
X = np.vstack(X)                            # 4 x (2n)
C = np.corrcoef(X)
labels = [l for _, l in DIMLESS]
print(f"{'':<13}" + "".join(f"{l[:9]:>10}" for l in labels))
for i, l in enumerate(labels):
    print(f"{l:<13}" + "".join(f"{C[i, j]:>10.2f}" for j in range(len(labels))))
iu = np.triu_indices(len(labels), 1)
print(f"mean off-diagonal |r| = {np.mean(np.abs(C[iu])):.2f}  "
      f"(high -> metrics are largely one factor)")

# 4: decisive test -- collapse to ONE scalar rotation-strength per system
print("\n" + "=" * 74)
print("4. DECISIVE: does MLP win on a single 'rotation strength' scalar as well as")
print("   on the 6-metric tally? (scalar = mean of the 4 min-max'd dimensionless metrics)")
print("=" * 74)


def minmax(a):
    a = np.asarray(a, float); lo, hi = np.nanmin(a), np.nanmax(a)
    return (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)


strength = {s: np.zeros(n) for s in (M1, "rnn", "mlp")}
for key, _ in DIMLESS:
    for s in strength:
        strength[s] += minmax(col(key, s))
for s in strength:
    strength[s] /= len(DIMLESS)

dr = np.abs(strength["rnn"] - strength[M1]); dm = np.abs(strength["mlp"] - strength[M1])
rw, mw = int(np.sum(dr < dm)), int(np.sum(dm < dr))
p = wilcoxon(dr, dm).pvalue
print(f"  rotation-strength scalar:  M1={strength[M1].mean():.3f}  "
      f"RNN={strength['rnn'].mean():.3f}  MLP={strength['mlp'].mean():.3f}")
print(f"  closer to M1 on the SINGLE scalar:  RNN {rw} / MLP {mw}   Wilcoxon p={p:.3f}")
print(f"  (for comparison, the 6-metric tally was RNN 19 / MLP 28)")
print("\n  If MLP already wins the single scalar, the 6 metrics are ~1 independent fact:")
print("  'MLP's overall rotation magnitude is closer to M1's low level than RNN's is.'")
