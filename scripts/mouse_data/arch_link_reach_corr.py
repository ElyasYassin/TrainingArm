"""
arch_link_reach_corr.py
=======================
Within-mouse, per-REACH correlation of rotation metrics BETWEEN ARCHITECTURES.

m1_link_dists.py asked "when a reach is more rotational in M1, is it more
rotational in the model?" and answered no. This asks the same question of the
networks against each other: when a reach is more rotational in the RNN, is it
more rotational in the GRUlin / pureRNN / MLP?

Why within mouse. A correlation pooled over reaches from all mice can be driven
entirely by mouse identity (different animals, different kinematics, different
difficulty). Spearman is therefore computed across the reaches of ONE mouse and
only then combined across mice (Stouffer), so between-animal structure cannot
contribute.

Metric coverage. Only circulation and tangling are defined on a single reach.
The jPCA metrics (r2_skew, eigscore, antisym) need >= 3 conditions and cannot be
computed at reach granularity -- for those the finest honest unit is a chunk of
reaches, which is what the granularity ladder (chunks8/5/3) already covers.

Each reach is z-scored per unit before PCA, so a metric reflects trajectory
shape and not firing-rate / activation scale. Every system is read on exactly
the same reach set, so pairs are matched.

Outputs:
    arch_link_reach_corr.json   per-reach values, per-mouse rho, Stouffer

Run:  cd scripts/mouse_data && conda run -n myosuite python arch_link_reach_corr.py
"""
from __future__ import annotations

import json
import pickle
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, norm

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from rotation_metrics import _circulation, _tangling      # noqa: E402
from reach_quality import keep_gids                       # noqa: E402

T_FIXED = 50
DT = 0.6 / (T_FIXED - 1)          # TIMES = linspace(-0.3, 0.3, 50)
MIN_REACHES = 8                   # same floor as m1_link_common.load_linked
MIN_PAIRS = 6                     # don't Spearman fewer than 6 reaches

ARCHS = [("rnn", "RNN"), ("gru_linear", "GRUlin"),
         ("pure_rnn", "pureRNN"), ("mlp", "MLP")]
METRICS = [("circ", "Circulation"), ("tangling", "Tangling")]
OUT = HERE / "arch_link_reach_corr.json"


def pca_traj(A, k):
    """(T,D) -> (T,k) top-k PCs of the unit-z-scored reach. Same as m1_link_dists."""
    Z = (A - A.mean(0)) / (A.std(0) + 1e-10)
    Z = Z - Z.mean(0)
    if Z.shape[1] < k:
        return None
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    return Z @ Vt[:k].T


def reach_metrics(A):
    p2, p6 = pca_traj(A, 2), pca_traj(A, 6)
    return {"circ": float(_circulation([p2])[0]) if p2 is not None else np.nan,
            "tangling": float(_tangling([p6], DT)) if p6 is not None else np.nan}


def load():
    """{mouse: {"gids": [...], sys: [per-reach metric dicts]}} on the v2 reach set."""
    v2 = pickle.load(open(HERE / "traj_v2.pkl", "rb"))
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    keep = keep_gids("v2")
    data, dropped = {}, []
    for m in sorted(v2, key=int):
        gids = sorted(g for g in v2[m] if g in keep and g in al.get(m, {}))
        if len(gids) < MIN_REACHES:
            dropped.append((m, len(gids)))
            continue
        d = {"gids": gids}
        for tag, _ in ARCHS:
            d[tag] = [reach_metrics(np.asarray(v2[m][g][tag], float)) for g in gids]
        d["m1_new"] = [reach_metrics(np.asarray(al[m][g]["m1_new"], float)) for g in gids]
        data[m] = d
        print(f"   M{m:<4} reaches={len(gids):>3}")
    for m, n in dropped:
        print(f"   dropped M{m}: {n} reaches < {MIN_REACHES}")
    return data


def stouffer(zs):
    Z = float(np.sum(zs) / np.sqrt(len(zs)))
    return Z, float(2 * norm.sf(abs(Z)))


def run_pair(data, mice, a, b, mk):
    rows, zs = [], []
    for m in mice:
        x = np.array([v[mk] for v in data[m][a]], float)
        y = np.array([v[mk] for v in data[m][b]], float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < MIN_PAIRS:
            continue
        rho, p = spearmanr(x[ok], y[ok])
        if not np.isfinite(rho):
            continue
        n = int(ok.sum())
        zs.append(np.arctanh(np.clip(rho, -.999, .999)) * np.sqrt(n - 3))
        rows.append(dict(mouse=m, n=n, rho=float(rho), p=float(p)))
    if not rows:
        return None
    Z, pc = stouffer(zs)
    return dict(metric=mk, a=a, b=b, per_mouse=rows,
                median_rho=float(np.median([r["rho"] for r in rows])),
                n_mice=len(rows), n_pos=int(sum(r["rho"] > 0 for r in rows)),
                n_sig=int(sum(r["p"] < 0.05 for r in rows)),
                Z=Z, p_combined=pc)


def main():
    print("loading v2 hidden states + aligned M1 on the v2 reach set")
    data = load()
    mice = sorted(data, key=int)
    tot = sum(len(data[m]["gids"]) for m in mice)
    print(f"{len(mice)} mice, {tot} reaches\n")

    label = dict(ARCHS); label["m1_new"] = "M1"
    pairs = [(a, b) for (a, _), (b, _) in combinations(ARCHS, 2)]
    refs = [(t, "m1_new") for t, _ in ARCHS]
    out = {"n_mice": len(mice), "n_reaches": tot, "dt": DT,
           "min_reaches": MIN_REACHES, "arch_pairs": [], "m1_reference": []}

    for key, plist, title in (("arch_pairs", pairs, "ARCHITECTURE vs ARCHITECTURE"),
                              ("m1_reference", refs, "each architecture vs M1 (reference)")):
        print(f"{'='*78}\n{title} -- within-mouse Spearman over reaches\n{'='*78}")
        print(f"  {'metric':13s}{'pair':22s}{'med rho':>9}{'+/n':>8}{'sig':>5}"
              f"{'Z':>8}{'p':>10}")
        for mk, mlab in METRICS:
            for a, b in plist:
                r = run_pair(data, mice, a, b, mk)
                if r is None:
                    continue
                out[key].append(r)
                star = "*" if r["p_combined"] < 0.05 else " "
                print(f"  {mlab:13s}{label[a]+' vs '+label[b]:22s}"
                      f"{r['median_rho']:+9.2f}  {str(r['n_pos'])+'/'+str(r['n_mice']):<6}"
                      f"{r['n_sig']:>4} {r['Z']:+8.2f}{r['p_combined']:10.2e}{star}")
        print()

    json.dump(out, OUT.open("w"), indent=1)
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
