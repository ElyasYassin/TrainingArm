"""
kin_tangling_link.py
====================
Does the recurrent-vs-MLP tangling sign flip come from the kinematics?

arch_link_reach_corr.py found that, reach by reach within a mouse, the three
recurrent nets agree on tangling (+0.38 to +0.69) while every recurrent-vs-MLP
pair is NEGATIVE (-0.14 to -0.25). The MLP is memoryless, so its hidden
trajectory is a fixed function of the 18-dim kinematic input at each timestep.
The obvious hypothesis is that MLP tangling is kinematic tangling in disguise.

Three things are computed, all within mouse and then Stouffer-combined:

  1  SYSTEM vs KIN     per-reach Spearman of each system's metric against the
                       metric of that reach's kinematics, read exactly the same
                       way (unit z-score, PCA, same 50-step window). If the
                       hypothesis holds, MLP is high and the recurrent nets are
                       not.

  2  PARTIAL           the architecture-pair correlations again, with the
                       kinematic metric partialled out of BOTH sides (rank
                       residuals, so it stays a Spearman). If the sign flip is
                       kinematics, it should collapse toward zero here. If it
                       survives, the flip is about state, not input.

  3  KIN vs M1         the same test against M1, for reference.

Circulation is carried alongside tangling because the circulation ladder
(RNN-GRUlin +0.71 down to pureRNN-MLP +0.22) makes the same prediction.

Outputs:
    kin_tangling_link.json

Run:  cd scripts/mouse_data && conda run -n myosuite python kin_tangling_link.py
"""
from __future__ import annotations

import json
import pickle
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, rankdata, norm

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_link_reach_corr import (ARCHS, METRICS, MIN_REACHES, MIN_PAIRS,
                                  reach_metrics, stouffer)          # noqa: E402
from reach_quality import keep_gids                                 # noqa: E402

OUT = HERE / "kin_tangling_link.json"
SYSTEMS = [t for t, _ in ARCHS] + ["m1"]
LABEL = dict(ARCHS); LABEL["m1"] = "M1"; LABEL["kin"] = "kin"


def load():
    """{mouse: {system: {metric: [per-reach]}}} including kin, on the v2 set."""
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    v2 = pickle.load(open(HERE / "traj_v2.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    data = {}
    for m in sorted(v2, key=int):
        gids = sorted(g for g in v2[m]
                      if g in keep and g in al.get(m, {}) and g in wk.get(m, {}))
        if len(gids) < MIN_REACHES:
            continue
        rec = {}
        for s in SYSTEMS + ["kin"]:
            src, key = ((al[m], "m1_new") if s == "m1" else
                        (wk[m], "kin") if s == "kin" else (v2[m], s))
            vals = [reach_metrics(np.asarray(src[g][key], float)) for g in gids]
            rec[s] = {mk: np.array([v[mk] for v in vals], float) for mk, _ in METRICS}
        data[m] = rec
        print(f"   M{m:<4} {len(gids):>3} reaches  (kin D={np.asarray(wk[m][gids[0]]['kin']).shape[1]})")
    return data


def rank_resid(v, c):
    """Rank v and c, then residualise ranked v on ranked c. Keeps it Spearman."""
    rv, rc = rankdata(v), rankdata(c)
    A = np.column_stack([rc, np.ones_like(rc)])
    beta, *_ = np.linalg.lstsq(A, rv, rcond=None)
    return rv - A @ beta


def combine(per_mouse):
    zs = [np.arctanh(np.clip(r["rho"], -.999, .999)) * np.sqrt(r["n"] - 3)
          for r in per_mouse]
    Z, p = stouffer(zs)
    return dict(per_mouse=per_mouse, n_mice=len(per_mouse),
                median_rho=float(np.median([r["rho"] for r in per_mouse])),
                n_pos=int(sum(r["rho"] > 0 for r in per_mouse)), Z=Z, p_combined=p)


def pairwise(data, mice, mk, a, b, control=None):
    rows = []
    for m in mice:
        x, y = data[m][a][mk], data[m][b][mk]
        ok = np.isfinite(x) & np.isfinite(y)
        if control is not None:
            c = data[m][control][mk]
            ok &= np.isfinite(c)
        if ok.sum() < MIN_PAIRS:
            continue
        if control is None:
            rho, p = spearmanr(x[ok], y[ok])
        else:
            c = data[m][control][mk][ok]
            rho, p = spearmanr(rank_resid(x[ok], c), rank_resid(y[ok], c))
        if np.isfinite(rho):
            rows.append(dict(mouse=m, n=int(ok.sum()), rho=float(rho), p=float(p)))
    return combine(rows) if rows else None


def table(title, entries):
    print(f"\n{'='*76}\n{title}\n{'='*76}")
    print(f"  {'metric':13s}{'pair':24s}{'med rho':>9}{'+/n':>8}{'Z':>9}{'p':>11}")
    for mlab, plab, r in entries:
        star = "*" if r["p_combined"] < 0.05 else " "
        print(f"  {mlab:13s}{plab:24s}{r['median_rho']:+9.2f}  "
              f"{str(r['n_pos'])+'/'+str(r['n_mice']):<6}{r['Z']:+9.2f}"
              f"{r['p_combined']:11.2e}{star}")


def main():
    print("loading v2 hidden states, aligned M1, and the 18-dim kinematic input")
    data = load()
    mice = sorted(data, key=int)
    print(f"{len(mice)} mice\n")
    out = {"vs_kin": {}, "pairs_raw": {}, "pairs_partial": {}}

    ent = []
    for mk, mlab in METRICS:
        for s in SYSTEMS:
            r = pairwise(data, mice, mk, s, "kin")
            if r:
                out["vs_kin"][f"{mk}|{s}"] = r
                ent.append((mlab, f"{LABEL[s]} vs kin", r))
    table("1. EACH SYSTEM vs THE KINEMATICS, within mouse", ent)

    pairs = [(a, b) for (a, _), (b, _) in combinations(ARCHS, 2)]
    ent_raw, ent_par = [], []
    for mk, mlab in METRICS:
        for a, b in pairs:
            r0 = pairwise(data, mice, mk, a, b)
            r1 = pairwise(data, mice, mk, a, b, control="kin")
            if r0 and r1:
                out["pairs_raw"][f"{mk}|{a}|{b}"] = r0
                out["pairs_partial"][f"{mk}|{a}|{b}"] = r1
                ent_raw.append((mlab, f"{LABEL[a]} vs {LABEL[b]}", r0))
                ent_par.append((mlab, f"{LABEL[a]} vs {LABEL[b]}", r1))
    table("2. ARCHITECTURE PAIRS, raw (reproduces arch_link_reach_corr.py)", ent_raw)
    table("3. ARCHITECTURE PAIRS, kinematics partialled out of both sides", ent_par)

    print(f"\n{'='*76}\n4. WHAT MOVED — raw -> partial\n{'='*76}")
    print(f"  {'metric':13s}{'pair':24s}{'raw':>8}{'partial':>10}{'shift':>9}")
    for mk, mlab in METRICS:
        for a, b in pairs:
            k = f"{mk}|{a}|{b}"
            if k in out["pairs_raw"]:
                r0 = out["pairs_raw"][k]["median_rho"]
                r1 = out["pairs_partial"][k]["median_rho"]
                print(f"  {mlab:13s}{LABEL[a]+' vs '+LABEL[b]:24s}"
                      f"{r0:+8.2f}{r1:+10.2f}{r1-r0:+9.2f}")

    json.dump(out, OUT.open("w"), indent=1)
    print(f"\nwrote {OUT.name}")


if __name__ == "__main__":
    main()
