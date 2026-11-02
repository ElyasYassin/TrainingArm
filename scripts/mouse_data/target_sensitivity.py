"""
target_sensitivity.py
=====================
Do the network results survive dropping reaches whose OpenSim tracking target
looks unlike the raw tracked paw (target_check.json: speed-profile r < 0.5 at
the documented window, or speed scale outside 0.3-1.6)?

target_check_plot.py showed most flagged reaches are jittery raw tracking rather
than a wrong window, but they are the lower-quality reaches either way.

Reads the per-reach metric caches (no re-solving, no retraining -- the networks
were trained with these reaches included):
    best_seed_points.pkl            kinematics-driven trained, 4 archs x 20 seeds
    best_seed_points_untrained.pkl  same, untrained
    best_seed_points_cue.pkl        cue-only trained, 3 archs x 20 seeds
    reach_all_metrics.json          M1 and kinematics per reach

For ALL analysed reaches vs CLEAN reaches only:
    level        per-reach medians (Complex-eig, Antisymmetry, R2_skew, Tangling)
    vs kin       within-mouse Spearman, Stouffer Z over mice, per seed:
                 median Z and seeds significant
    vs M1        the same against M1

Output: target_sensitivity.json
Run:    cd scripts/mouse_data && conda run -n myosuite python target_sensitivity.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from reach_quality import keep_gids                                    # noqa: E402

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
METRICS = [("eigscore", "Complex-eig"), ("antisym", "Antisymmetry"),
           ("r2_skew", "R2_skew"), ("tangling", "Tangling")]
COV = [("eigscore", "Complex-eig"), ("antisym", "Antisymmetry"), ("r2_skew", "R2_skew"),
       ("circ", "Circulation"), ("tangling", "Tangling")]
SETS = [("kin-driven trained", "best_seed_points.pkl", ["rnn", "gru_linear", "pure_rnn", "mlp"]),
        ("kin-driven untrained", "best_seed_points_untrained.pkl", ["rnn", "pure_rnn", "mlp"]),
        ("cue-only trained", "best_seed_points_cue.pkl", ["rnn", "gru_linear", "pure_rnn"])]
OUT = HERE / "target_sensitivity.json"


def bad(o):
    return not (o["r_doc"] >= 0.5 and 0.3 <= o["ratio"] <= 1.6)


def within_Z(x_by, y_by, masks, mice):
    zs = []
    for m in mice:
        ok = masks[m] & np.isfinite(x_by[m]) & np.isfinite(y_by[m])
        if ok.sum() < 6:
            continue
        rho = spearmanr(x_by[m][ok], y_by[m][ok]).correlation
        if np.isfinite(rho):
            zs.append(np.arctanh(np.clip(rho, -.999, .999)) * np.sqrt(ok.sum() - 3))
    return float(np.sum(zs) / np.sqrt(len(zs))) if zs else np.nan


def main():
    ref = json.load(open(HERE / "reach_all_metrics.json"))["points"]
    mice = sorted(ref, key=int)
    v2 = pickle.load(open(HERE / "traj_v2.pkl", "rb"))
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    gids = {m: sorted(g for g in v2[m] if g in keep and g in al.get(m, {})
                      and g in wk.get(m, {})) for m in mice}
    del v2, al, wk
    chk = {o["gid"]: o for o in json.load(open(HERE / "target_check.json"))}
    clean = {m: np.array([g in chk and not bad(chk[g]) for g in gids[m]]) for m in mice}
    allm = {m: np.ones(len(gids[m]), bool) for m in mice}
    n_all = sum(len(gids[m]) for m in mice)
    n_clean = int(sum(clean[m].sum() for m in mice))
    print(f"{n_all} analysed reaches; {n_clean} clean, {n_all - n_clean} flagged; per mouse: "
          + ", ".join(f"M{m} {int(clean[m].sum())}/{len(gids[m])}" for m in mice) + "\n")

    res = {"n_all": n_all, "n_clean": n_clean, "level": {}, "cov": {}}
    kin = {m: {k: np.asarray(ref[m]["kin"][k], float) for k, _ in COV} for m in mice}
    m1 = {m: {k: np.asarray(ref[m]["m1"][k], float) for k, _ in COV} for m in mice}

    print("LEVEL (per-reach median, pooled over seeds)      all  ->  clean")
    for sname, pkl, archs in SETS:
        pts = pickle.load(open(HERE / pkl, "rb"))
        for t in archs:
            cells = []
            for mk, ml in METRICS:
                v = {sub: np.nanmedian(np.concatenate([pts[(m, t, s)][mk][msk[m]]
                                                       for m in mice for s in SEEDS]))
                     for sub, msk in (("all", allm), ("clean", clean))}
                res["level"][f"{sname}|{t}|{mk}"] = v
                cells.append(f"{ml} {v['all']:.3g}->{v['clean']:.3g}")
            print(f"  {sname:21s} {t:11s} " + "  ".join(cells))

        for refname, refd in (("kin", kin), ("m1", m1)):
            for t in archs:
                for mk, ml in COV:
                    for sub, msk in (("all", allm), ("clean", clean)):
                        z = np.array([within_Z({m: refd[m][mk] for m in mice},
                                               {m: pts[(m, t, s)][mk] for m in mice}, msk, mice)
                                      for s in SEEDS])
                        res["cov"][f"{refname}|{sname}|{t}|{mk}|{sub}"] = dict(
                            median_Z=float(np.nanmedian(z)), n_sig=int(np.sum(np.abs(z) > 1.96)))
        del pts

    for refname, rlab in (("kin", "KINEMATICS"), ("m1", "M1")):
        print(f"\nCOVARIATION vs {rlab}: median Z [sig seeds/20]      all  ->  clean")
        for sname, _, archs in SETS:
            for t in archs:
                cells = []
                for mk, ml in COV:
                    a = res["cov"][f"{refname}|{sname}|{t}|{mk}|all"]
                    c = res["cov"][f"{refname}|{sname}|{t}|{mk}|clean"]
                    cells.append(f"{ml[:8]} {a['median_Z']:+.1f}[{a['n_sig']}]->"
                                 f"{c['median_Z']:+.1f}[{c['n_sig']}]")
                print(f"  {sname:21s} {t:11s} " + "  ".join(cells))
    json.dump(res, OUT.open("w"), indent=1)
    print(f"\nwrote {OUT.name}")


if __name__ == "__main__":
    main()
