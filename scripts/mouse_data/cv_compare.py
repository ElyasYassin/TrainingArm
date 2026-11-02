"""
cv_compare.py
=============
In-sample vs out-of-fold: does any network result change when every analysed
reach's hidden state comes from a network that never trained on it?

    in-sample      best_seed_points.pkl (kin-driven) / best_seed_points_cue.pkl
                   (cue-only): the original networks, trained on the fixed
                   split that contains 67% of the analysed reaches
    out-of-fold    cv_oof_points_{kin,cue}.pkl (cv_oof.py, 5-fold by mouse)
Same first N seeds on both sides.

Compared: per-reach medians (Complex-eig, Antisymmetry, R2_skew, Tangling),
within-mouse covariation with the kinematics and with M1 (median Z over seeds,
seeds significant), and test R^2.

Output: cv_compare.json
Run:    cd scripts/mouse_data && conda run -n myosuite python cv_compare.py
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).parent
FIT = json.load(open(HERE / "cv_oof_fit.json"))
SEEDS = sorted({int(k.split("|")[2]) for k in FIT},
               key=json.load(open(HERE / "arch_seeds.json"))["seeds"].index)
LEVEL = [("eigscore", "Complex-eig"), ("antisym", "Antisym"), ("r2_skew", "R2_skew"),
         ("tangling", "Tangling")]
COV = LEVEL[:3] + [("circ", "Circ"), ("tangling", "Tangling")]
SETS = [("kin", "best_seed_points.pkl", ["rnn", "gru_linear", "pure_rnn", "mlp"]),
        ("cue", "best_seed_points_cue.pkl", ["rnn", "gru_linear", "pure_rnn"])]
OUT = HERE / "cv_compare.json"


def within_Z(x_by, y_by, mice):
    zs = []
    for m in mice:
        x, y = x_by[m], y_by[m]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 6:
            continue
        rho = spearmanr(x[ok], y[ok]).correlation
        if np.isfinite(rho):
            zs.append(np.arctanh(np.clip(rho, -.999, .999)) * np.sqrt(ok.sum() - 3))
    return float(np.sum(zs) / np.sqrt(len(zs))) if zs else np.nan


def insample_r2(cond, tag, s):
    if cond == "kin":
        return None                                     # arch_seeds.json stores MSE only
    d = json.load(open(HERE / "arch_cue_seeds.json"))
    return d[tag][str(s)]["test_r2"]


def main():
    ref = json.load(open(HERE / "reach_all_metrics.json"))["points"]
    mice = sorted(ref, key=int)
    refs = {r: {m: {k: np.asarray(ref[m][r][k], float) for k, _ in COV} for m in mice}
            for r in ("kin", "m1")}
    res = {"seeds": SEEDS, "level": {}, "cov": {}, "fit": {}}
    for cond, pkl, archs in SETS:
        p_in = pickle.load(open(HERE / pkl, "rb"))
        oof_p = HERE / f"cv_oof_points_{cond}.pkl"
        if not oof_p.exists():
            print(f"{cond}: no out-of-fold results yet")
            continue
        p_oof = pickle.load(open(oof_p, "rb"))
        print(f"\n{'=' * 100}\n{cond.upper()} networks, seeds {SEEDS}\n{'=' * 100}")
        for t in archs:
            if not all((mice[0], t, s) in p_oof for s in SEEDS):
                continue
            r_oof = [FIT[f"{cond}|{t}|{s}"] for s in SEEDS]
            r_in = [insample_r2(cond, t, s) for s in SEEDS]
            res["fit"][f"{cond}|{t}"] = {"oof": float(np.median(r_oof)),
                                         "in": None if r_in[0] is None else float(np.median(r_in))}
            lv = []
            for mk, ml in LEVEL:
                a = [np.nanmedian(np.concatenate([P[(m, t, s)][mk] for m in mice for s in SEEDS]))
                     for P in (p_in, p_oof)]
                res["level"][f"{cond}|{t}|{mk}"] = {"in": float(a[0]), "oof": float(a[1])}
                lv.append(f"{ml} {a[0]:.3g}->{a[1]:.3g}")
            fit_txt = (f"R2 in {res['fit'][f'{cond}|{t}']['in']:.3f} -> " if r_in[0] is not None
                       else "R2 ") + f"oof {np.median(r_oof):.3f}"
            print(f"  {t:11s} {fit_txt}   LEVEL in->oof: " + "  ".join(lv))
            for rk in ("kin", "m1"):
                cells = []
                for mk, ml in COV:
                    zz = {}
                    for side, P in (("in", p_in), ("oof", p_oof)):
                        z = np.array([within_Z({m: refs[rk][m][mk] for m in mice},
                                               {m: P[(m, t, s)][mk] for m in mice}, mice)
                                      for s in SEEDS])
                        zz[side] = dict(median_Z=float(np.nanmedian(z)),
                                        n_sig=int(np.sum(np.abs(z) > 1.96)))
                    res["cov"][f"{rk}|{cond}|{t}|{mk}"] = zz
                    cells.append(f"{ml} {zz['in']['median_Z']:+.1f}[{zz['in']['n_sig']}]->"
                                 f"{zz['oof']['median_Z']:+.1f}[{zz['oof']['n_sig']}]")
                print(f"  {'':11s} vs {rk.upper():3s} Z[sig/{len(SEEDS)}] in->oof: " + "  ".join(cells))
    json.dump(res, OUT.open("w"), indent=1)
    print(f"\nwrote {OUT.name}")


if __name__ == "__main__":
    main()
