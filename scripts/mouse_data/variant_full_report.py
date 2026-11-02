"""
variant_full_report.py
======================
The full rotation pipeline -- 5 metrics x 5 data-point schemes x every pair --
with the two new architectures alongside the originals, so the pure RNN gets the
same treatment M1_MODEL_RESULTS.pdf gives the GRU.

    m1_new       M1, model window
    rnn          GRU + a 2-layer MLP head       (the original "RNN")
    gru_linear   GRU + a single linear readout
    pure_rnn     vanilla tanh RNN + linear readout
    mlp          per-timestep MLP

Reads traj_by_mouse_aligned.pkl (M1/rnn/mlp) and traj_variants.pkl (the two new
hidden-state sets, written by variant_rotation.py). Neither is modified.

Caches (delete to recompute -- loaded unconditionally):
    variant_permouse.pkl, variant_chunks_K10.pkl, variant_chunks_K5.pkl
Output:
    report_summary_variants.json

Run:  cd scripts/mouse_data && conda run -n myosuite python variant_full_report.py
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

SYSTEMS = ["m1_new", "rnn", "gru_linear", "pure_rnn", "mlp"]
NEW = {"gru_linear", "pure_rnn"}
LABEL = {"m1_new": "M1", "rnn": "RNN", "gru_linear": "GRUlin",
         "pure_rnn": "pureRNN", "mlp": "MLP"}
METRICS = [("eigscore", "Complex-eig"), ("antisym", "Antisymmetry"),
           ("r2_skew", "R2_skew"), ("tangling", "Tangling"), ("circ", "Circulation")]
SCHEMES = ("all8", "no_outlier", "extremes", "chunks10", "chunks5")
LADDER = ["extremes", "no_outlier", "all8", "chunks10", "chunks5"]
VARIANTS = ("all", "keep")
OUT = HERE / "report_summary_variants.json"


def load():
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    nv = pickle.load(open(HERE / "traj_variants.pkl", "rb"))
    traj = {}
    for m in al:
        for g in al[m]:
            if m in nv and g in nv[m]:
                traj.setdefault(m, {})[g] = {**al[m][g], **nv[m][g]}
    return traj


def analyse(traj, m, gids):
    vals = {}
    for sysk in SYSTEMS:
        r = analyse_data({i: traj[m][g][sysk] for i, g in enumerate(gids)}, TIMES)
        if r is None:
            return None
        for mk, _ in METRICS:
            vals.setdefault(mk, {})[sysk] = float(r[mk])
    return vals


def per_mouse(traj, sets):
    cache = HERE / "variant_permouse.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    out = {}
    for v in VARIANTS:
        rows = []
        print(f"\nper-mouse [{v}]:")
        for m in sorted(sets[v], key=int):
            vals = analyse(traj, m, sets[v][m])
            if vals is None:
                continue
            rows.append({"mouse": m, "n_reaches": len(sets[v][m]), "vals": vals})
            print(f"  M{m}: n={len(sets[v][m]):>3}  "
                  + "  ".join(f"{LABEL[s]} {vals['tangling'][s]:>8,.0f}"
                              for s in SYSTEMS))
        out[v] = rows
    pickle.dump(out, cache.open("wb"))
    return out


def chunks(traj, sets, K):
    cache = HERE / f"variant_chunks_K{K}.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    out = {}
    for v in VARIANTS:
        pts = []
        for m in sorted(sets[v], key=int):
            g = sets[v][m]
            for c in range(len(g) // K):
                vals = analyse(traj, m, g[c * K:(c + 1) * K])
                if vals is not None:
                    pts.append({"mouse": m, "n_reaches": K, "vals": vals})
        print(f"chunks [{v}, K={K}]: {len(pts)} points")
        out[v] = pts
    pickle.dump(out, cache.open("wb"))
    return out


def scheme_points(scheme, rows, ch, mkey):
    if scheme == "chunks10":
        return ch[10]
    if scheme == "chunks5":
        return ch[5]
    if scheme == "all8":
        return rows
    if scheme == "no_outlier":
        return [r for r in rows if r["mouse"] != "271"]
    v = [(r, r["vals"][mkey]["m1_new"]) for r in rows
         if np.isfinite(r["vals"][mkey]["m1_new"])]
    v.sort(key=lambda t: t[1])
    return [t[0] for t in v[:2] + v[-2:]]


def corr(pts, mkey, a, b):
    x = np.array([p["vals"][mkey][a] for p in pts], float)
    y = np.array([p["vals"][mkey][b] for p in pts], float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return None
    r, p = pearsonr(x, y)
    rho, ps = spearmanr(x, y)
    return dict(r=float(r), p=float(p), rho=float(rho), p_rho=float(ps), n=int(len(x)))


def main():
    traj = load()
    keep = set(keep_gids())
    sets = {}
    for v in VARIANTS:
        d = {m: [g for g in sorted(traj[m]) if v == "all" or g in keep] for m in traj}
        sets[v] = {m: g for m, g in d.items() if len(g) >= MIN_REACHES}
    print(f"{len(traj)} mice · all {sum(len(g) for g in sets['all'].values())} · "
          f"keep {sum(len(g) for g in sets['keep'].values())}")

    rows = per_mouse(traj, sets)
    ch = {K: chunks(traj, sets, K) for K in (10, 5)}

    summary = []
    for v in VARIANTS:
        c = {K: ch[K][v] for K in (10, 5)}
        for scheme in SCHEMES:
            for mkey, mlab in METRICS:
                pts = scheme_points(scheme, rows[v], c, mkey)
                for a, b in combinations(SYSTEMS, 2):
                    res = corr(pts, mkey, a, b)
                    if res:
                        summary.append(dict(variant=v, scheme=scheme, metric=mlab,
                                            pair=f"{LABEL[a]}-{LABEL[b]}",
                                            x=a, y=b, **res))
    json.dump({"summary": summary, "per_mouse": rows,
               "systems": SYSTEMS, "labels": LABEL},
              open(OUT, "w"), indent=1)

    I = {(s["variant"], s["scheme"], s["metric"], s["pair"]): s for s in summary}

    # ---- M1 vs each model, significance counts -----------------------------
    print(f"\n{'='*78}\nM1 vs each model — significant of 25, good reaches\n{'='*78}")
    for s in SYSTEMS[1:]:
        pair = f"M1-{LABEL[s]}"
        hits = [k for k, x in I.items()
                if k[0] == "keep" and k[3] == pair and x["p"] < 0.05]
        print(f"  {pair:14s} {len(hits):2d}/25   "
              + ", ".join(f"{k[1]}/{k[2]}({I[k]['r']:+.2f})" for k in hits))

    # ---- the granularity ladder for M1 vs each model ------------------------
    print(f"\n{'='*78}\ngranularity ladder — M1 vs each model, good reaches\n{'='*78}")
    ns = [I[("keep", sc, "Tangling", f"M1-{LABEL['mlp']}")]["n"] for sc in LADDER]
    print(f"  {'metric':13s}{'model':9s}" + "".join(f"{sc[:8]+' n='+str(n):>15}"
                                                    for sc, n in zip(LADDER, ns)))
    for mkey, mlab in METRICS:
        for s in SYSTEMS[1:]:
            pair = f"M1-{LABEL[s]}"
            line = f"  {mlab:13s}{LABEL[s]:9s}"
            for sc in LADDER:
                e = I.get(("keep", sc, mlab, pair))
                line += (f"{e['r']:+.2f}{'*' if e['p'] < 0.05 else ' '}").rjust(15) if e else " " * 15
            print(line)
        print()

    print(f"Wrote {OUT.name}: {len(summary)} correlations")


if __name__ == "__main__":
    main()
