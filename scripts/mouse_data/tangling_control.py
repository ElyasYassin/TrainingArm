"""
tangling_control.py
===================
Does the Tangling correlation survive a fit-quality control, as R2_skew did not?

R2_skew's M1 correlation turned out to be R2_full wearing a different name: the
partial r(M1_skew, NET_skew | M1_full, NET_full) is negative for every
architecture. Tangling is not algebraically tied to R2_full, so it may be clean
-- but that has never been tested.

Computes, per mouse, all of {tangling, r2_skew, r2_full} on the SAME draws
(so the columns are comparable, unlike the earlier separate caches), averages
over draws, then for each seed:

    raw      r(M1_tangling, NET_tangling)
    partial  r(M1_tangling, NET_tangling | M1_full, NET_full)

If the partial holds up where R2_skew's did not, Tangling is the defensible
result.

Run: cd scripts/mouse_data && conda run -n myosuite python tangling_control.py
"""
from __future__ import annotations
import json, pickle, sys
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr, ttest_1samp

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from arch_rotation_corr import TIMES
from reach_quality import keep_gids
from rotation_metrics import analyse_data

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
ARCH = [("gru_linear", "GRU + linear"), ("pure_rnn", "vanilla RNN"),
        ("mlp", "feedforward")]
KEYS = ("tangling", "r2_skew", "r2_full")
N_COND, N_DRAW, DRAW_SEED = 8, 25, 0
CACHE = HERE / "tangling_control_points.pkl"


def partial_corr(x, y, Z):
    x, y = np.asarray(x, float), np.asarray(y, float)
    Z = np.column_stack([np.ones(len(x))] + [np.asarray(z, float) for z in Z])
    if len(x) - Z.shape[1] < 2:
        return np.nan
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    sd = pickle.load(open(HERE / "traj_seeds.pkl", "rb"))
    keep = set(keep_gids())
    pool = {m: [g for g in sorted(al[m]) if g in keep and g in sd.get(m, {})]
            for m in al}
    pool = {m: g for m, g in pool.items() if len(g) >= 3}
    keys = [f"{t}|{s}" for t, _ in ARCH for s in SEEDS]
    systems = ["m1"] + keys
    mice = sorted(pool, key=int)

    if CACHE.exists():
        draws = pickle.load(open(CACHE, "rb"))
    else:
        rng = np.random.default_rng(DRAW_SEED)
        draws = []
        for d in range(N_DRAW):
            vv = {}
            for m in mice:
                g = pool[m]
                take = (list(rng.choice(g, size=N_COND, replace=False))
                        if len(g) > N_COND else list(g))
                rec, ok = {}, True
                for s in systems:
                    src = al[m] if s == "m1" else sd[m]
                    sub = "m1_new" if s == "m1" else s
                    r = analyse_data({i: src[x][sub] for i, x in enumerate(take)},
                                     TIMES)
                    if r is None:
                        ok = False; break
                    rec[s] = {k: float(r[k]) for k in KEYS}
                if ok:
                    vv[m] = rec
            if len(vv) >= 3:
                draws.append(vv)
            print(f"  draw {d+1}/{N_DRAW}")
        pickle.dump(draws, CACHE.open("wb"))

    ms = sorted({m for d in draws for m in d}, key=int)
    avg = {m: {s: {k: float(np.nanmean([d[m][s][k] for d in draws if m in d]))
                   for k in KEYS} for s in systems} for m in ms}

    print(f"\n{'='*86}\nTangling vs R2_skew: does either survive the R2_full control?")
    print(f"(averaged estimator, {len(ms)} mice, {len(SEEDS)} seeds)\n{'='*86}")
    print(f"  {'metric':10s}{'architecture':16s}{'raw':>9}{'partial':>10}"
          f"{'p(partial)':>12}{'+ve seeds':>11}")
    out = {}
    for metric in ("tangling", "r2_skew"):
        for tag, lab in ARCH:
            raws, pars = [], []
            y  = np.array([avg[m]["m1"][metric] for m in ms])
            yf = np.array([avg[m]["m1"]["r2_full"] for m in ms])
            for s in SEEDS:
                k = f"{tag}|{s}"
                x  = np.array([avg[m][k][metric] for m in ms])
                xf = np.array([avg[m][k]["r2_full"] for m in ms])
                g = np.isfinite(x) & np.isfinite(y)
                if g.sum() >= 4:
                    raws.append(pearsonr(x[g], y[g])[0])
                gg = g & np.isfinite(xf) & np.isfinite(yf)
                if gg.sum() >= 6:
                    pars.append(partial_corr(x[gg], y[gg], [xf[gg], yf[gg]]))
            raws = np.array(raws, float); pars = np.array(pars, float)
            pars = pars[np.isfinite(pars)]
            p = float(ttest_1samp(pars, 0.0)[1]) if pars.size >= 3 else np.nan
            out[f"{metric}|{lab}"] = {"raw": float(raws.mean()),
                                      "partial": float(pars.mean()),
                                      "p": p, "n_pos": int((pars > 0).sum()),
                                      "n": int(pars.size)}
            print(f"  {metric:10s}{lab:16s}{raws.mean():+9.3f}{pars.mean():+10.3f}"
                  f"{p:12.4f}{int((pars>0).sum()):6d}/{pars.size}"
                  + (" *" if p < 0.05 else ""))
        print()
    json.dump(out, open(HERE / "tangling_control.json", "w"), indent=2)
    print("Wrote tangling_control.json")


if __name__ == "__main__":
    main()
