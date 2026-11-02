"""
best_seed_schemes.py
====================
The full data-point-scheme breakdown (all8, no_outlier, extremes, chunks10,
chunks5) for the best seed of each architecture, so the seed-level result can be
reported alongside the per-scheme and per-mouse detail the earlier reports used.

Read with care. The 20-seed analysis showed that any single network's
correlations swing widely between seeds that solve the task equally well, so a
per-scheme table for ONE network is exactly the kind of number that motivated
the seed sweep in the first place. It is included for continuity with the
earlier reports and for the per-mouse values, not as the inferential result.

Uses the best-val seed per architecture (arch_{tag}_best.pt equivalent) and the
same schemes as metric_correlation_report_qc.py.

Caches (delete to recompute):
    bestseed_permouse.pkl, bestseed_chunks_K10.pkl, bestseed_chunks_K5.pkl
Output:
    report_summary_bestseed.json

Run:  cd scripts/mouse_data && conda run -n myosuite python best_seed_schemes.py
"""
from __future__ import annotations

import json
import pickle
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_rotation_corr import TIMES, MIN_REACHES     # noqa: E402
from reach_quality import keep_gids                   # noqa: E402
from rotation_metrics import analyse_data             # noqa: E402

SEEDINFO = json.load(open(HERE / "arch_seeds.json"))["results"]
ARCH = [("rnn", "RNN"), ("gru_linear", "GRUlin"),
        ("pure_rnn", "pureRNN"), ("mlp", "MLP")]
BEST = {t: SEEDINFO[t]["best_seed"] for t, _ in ARCH}
SYSTEMS = ["m1_new"] + [t for t, _ in ARCH]
LABEL = {"m1_new": "M1", **{t: l for t, l in ARCH}}
METRICS = [("eigscore", "Complex-eig"), ("antisym", "Antisymmetry"),
           ("r2_skew", "R2_skew"), ("tangling", "Tangling"), ("circ", "Circulation")]
SCHEMES = ("all8", "no_outlier", "extremes", "chunks10", "chunks5")
VARIANTS = ("all", "keep")
OUT = HERE / "report_summary_bestseed.json"


def src_for(sysk, al, sd, m):
    return al[m] if sysk == "m1_new" else sd[m]


def key_for(sysk):
    return "m1_new" if sysk == "m1_new" else f"{sysk}|{BEST[sysk]}"


def analyse(al, sd, m, gids):
    vals = {}
    for s in SYSTEMS:
        src, k = src_for(s, al, sd, m), key_for(s)
        r = analyse_data({i: src[g][k] for i, g in enumerate(gids)}, TIMES)
        if r is None:
            return None
        for mk, _ in METRICS:
            vals.setdefault(mk, {})[s] = float(r[mk])
    return vals


def main():
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    sd = pickle.load(open(HERE / "traj_seeds.pkl", "rb"))
    keep = set(keep_gids())
    print("best-val seed per architecture: "
          + ", ".join(f"{l}={BEST[t]}" for t, l in ARCH))

    sets = {}
    for v in VARIANTS:
        d = {m: [g for g in sorted(al[m])
                 if (v == "all" or g in keep) and g in sd.get(m, {})] for m in al}
        sets[v] = {m: g for m, g in d.items() if len(g) >= MIN_REACHES}
    print("reach sets: " + ", ".join(
        f"{v} {sum(len(g) for g in sets[v].values())}" for v in VARIANTS))

    def per_mouse():
        c = HERE / "bestseed_permouse.pkl"
        if c.exists():
            return pickle.load(open(c, "rb"))
        out = {}
        for v in VARIANTS:
            rows = []
            for m in sorted(sets[v], key=int):
                vals = analyse(al, sd, m, sets[v][m])
                if vals:
                    rows.append({"mouse": m, "n_reaches": len(sets[v][m]),
                                 "vals": vals})
            out[v] = rows
            print(f"  per-mouse [{v}]: {len(rows)} mice")
        pickle.dump(out, c.open("wb"))
        return out

    def chunks(K):
        c = HERE / f"bestseed_chunks_K{K}.pkl"
        if c.exists():
            return pickle.load(open(c, "rb"))
        out = {}
        for v in VARIANTS:
            pts = []
            for m in sorted(sets[v], key=int):
                g = sets[v][m]
                for i in range(len(g) // K):
                    vals = analyse(al, sd, m, g[i * K:(i + 1) * K])
                    if vals:
                        pts.append({"mouse": m, "n_reaches": K, "vals": vals})
            out[v] = pts
            print(f"  chunks [{v}, K={K}]: {len(pts)} points")
        pickle.dump(out, c.open("wb"))
        return out

    rows = per_mouse()
    ch = {K: chunks(K) for K in (10, 5)}

    def points(scheme, r, c, mkey):
        if scheme == "chunks10":
            return c[10]
        if scheme == "chunks5":
            return c[5]
        if scheme == "all8":
            return r
        if scheme == "no_outlier":
            return [x for x in r if x["mouse"] != "271"]
        v = [(x, x["vals"][mkey]["m1_new"]) for x in r
             if np.isfinite(x["vals"][mkey]["m1_new"])]
        v.sort(key=lambda t: t[1])
        return [t[0] for t in v[:2] + v[-2:]]

    summary = []
    for v in VARIANTS:
        c = {K: ch[K][v] for K in (10, 5)}
        for scheme in SCHEMES:
            for mkey, mlab in METRICS:
                pts = points(scheme, rows[v], c, mkey)
                for a, b in combinations(SYSTEMS, 2):
                    x = np.array([p["vals"][mkey][a] for p in pts], float)
                    y = np.array([p["vals"][mkey][b] for p in pts], float)
                    ok = np.isfinite(x) & np.isfinite(y)
                    if ok.sum() < 3:
                        continue
                    r_, p_ = pearsonr(x[ok], y[ok])
                    rho, ps = spearmanr(x[ok], y[ok])
                    summary.append(dict(variant=v, scheme=scheme, metric=mlab,
                                        pair=f"{LABEL[a]}-{LABEL[b]}",
                                        r=float(r_), p=float(p_),
                                        rho=float(rho), p_rho=float(ps),
                                        n=int(ok.sum())))
    json.dump({"summary": summary, "per_mouse": rows, "best_seed": BEST,
               "systems": SYSTEMS, "labels": LABEL}, open(OUT, "w"), indent=1)

    I = {(s["variant"], s["scheme"], s["metric"], s["pair"]): s for s in summary}
    print(f"\nM1 vs each architecture, good reaches — significant of 25")
    for t, l in ARCH:
        hits = [k for k, s in I.items()
                if k[0] == "keep" and k[3] == f"M1-{l}" and s["p"] < 0.05]
        print(f"  M1-{l:9s} {len(hits):2d}/25   "
              + ", ".join(f"{k[1]}/{k[2]}({I[k]['r']:+.2f})" for k in hits))
    print(f"\nWrote {OUT.name}: {len(summary)} correlations")


if __name__ == "__main__":
    main()
