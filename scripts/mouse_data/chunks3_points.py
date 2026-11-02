"""
chunks3_points.py
=================
Build the chunks3 point set, with r2_full carried alongside.

chunks3 is the only scheme in which every point is measured identically: at 3
conditions analyse_data uses nj = 2 for every block, whereas per-mouse fits
M159 with nj = 2 and the other seven mice with nj = 4. It is also the only
scheme that includes all 8 mice -- M159 contributes 0 blocks to chunks8 and
chunks5, and M164 contributes 0 to chunks8.

Costs to keep in mind: each point comes from 3 reaches, so estimates are noisy
and correlations are attenuated; and M271 still supplies 30 of 69 blocks (43%),
so the within-mouse control remains necessary.

Stores raw per-block values for M1, both raw signals, and all 60 seed networks,
for r2_skew / tangling / circ / r2_full.

Outputs: chunks3_points.pkl
Run: cd scripts/mouse_data && conda run -n myosuite python chunks3_points.py
"""
from __future__ import annotations
import json, pickle, sys
from pathlib import Path
import numpy as np
HERE = Path("."); sys.path.insert(0, ".")
from arch_rotation_corr import TIMES
from reach_quality import keep_gids
from rotation_metrics import analyse_data

SEEDS = json.load(open("arch_seeds.json"))["seeds"]
ARCH = ["gru_linear", "pure_rnn", "mlp"]
KEYS = ("r2_skew", "tangling", "circ", "r2_full")
K = 3
OUT = Path("chunks3_points.pkl")

al = pickle.load(open("traj_by_mouse_aligned.pkl", "rb"))
sd = pickle.load(open("traj_seeds.pkl", "rb"))
sig = pickle.load(open("traj_signals.pkl", "rb"))
keep = set(keep_gids())
pool = {m: [g for g in sorted(al[m])
            if g in keep and g in sd.get(m, {}) and g in sig.get(m, {})]
        for m in al}
pool = {m: g for m, g in pool.items() if len(g) >= K}
systems = ["m1", "feedback", "muscle"] + [f"{t}|{s}" for t in ARCH for s in SEEDS]
print(f"{len(pool)} mice, {len(systems)} systems, K={K}")
for m in sorted(pool, key=int):
    print(f"  M{m}: {len(pool[m])} reaches -> {len(pool[m])//K} blocks")

rows = []
for m in sorted(pool, key=int):
    g = pool[m]
    for i in range(len(g) // K):
        grp = g[i * K:(i + 1) * K]
        rec, ok = {}, True
        for s in systems:
            src = (al[m] if s == "m1" else
                   sig[m] if s in ("feedback", "muscle") else sd[m])
            sub = "m1_new" if s == "m1" else s
            r = analyse_data({j: src[x][sub] for j, x in enumerate(grp)}, TIMES)
            if r is None:
                ok = False; break
            rec[s] = {k: float(r[k]) for k in KEYS}
        if ok:
            rows.append({"mouse": m, "gids": grp, "vals": rec})
    print(f"  M{m} done ({len(rows)} blocks so far)")

pickle.dump(rows, OUT.open("wb"))
print(f"\nWrote {OUT.name}: {len(rows)} blocks from "
      f"{len({r['mouse'] for r in rows})} mice")
