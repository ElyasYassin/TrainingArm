"""
new_sims_metrics.py
===================
Every rotation / dynamics metric on the 2026-11-06 OpenSim delivery
(cortical_data_jesse_11626), for M1 and the data-derived systems, with the same
pipeline as metrics_vs_untrained.py / tangling_robust.py.

Mice: the 15 delivered, minus M49 (broken new solutions, sim_paw_target_check.py)
and M159 (reach_quality.EXCLUDE_MICE) -> 13 mice.

Reach sets
  all   every simulated reach with a usable solution (the new reaches are unscreened)
  v2    v2-kept reaches only (exists for the 6 old mice); run on BOTH the old and
        the new solutions, which isolates the effect of the re-simulation

Systems (per mouse, averaged over its reaches, onset + 1/3 s / whole solve, 50 pts)
  M1            raw smoothed rates (10 ms bins, 20 ms Gaussian), units >= 1
                spike/reach, + N_SHUF spike-time shuffles (fixed_m1_compare)
  kinematics    18-dim network input (angles, speeds, hand, elbow)
  muscles       21 activations
  fiber         21 fiber lengths + 21 fiber velocities  (spindle-like)
  tendon        21 tendon forces                         (Golgi-like)
  proprio       fiber + tendon (63)
  *_old         kinematics / muscles from the old SimulationResults (v2 set only)

Metrics on each averaged trajectory
  turns, r2_skew, r2_full, rgr (= r2_skew / r2_full), eigscore (Complex-eig),
  antisym, circ      fixed_m1_compare.all_metrics (z-score per unit, 6 PCs)
  tangling           Russo Q(t), median, top 6 PCs, eps = 0.1 x variance
                     (tangling_robust.tangling); M1 in Hz, others range-normalised

Output: new_sims_metrics.json, new_sims_cache.pkl
Run:    cd scripts/mouse_data && conda run -n myosuite python new_sims_metrics.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import wilcoxon

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import arch_common                                                     # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from reach_quality import keep_gids                                    # noqa: E402
from fixed_m1_compare import (m1_counts, shuffle_counts, fast_resample,  # noqa: E402
                              all_metrics)
from rotation_m1_rebuilt import BIN, SIG_BINS                          # noqa: E402
from tangling_robust import tangling                                   # noqa: E402
from tangling_compare import rangenorm                                 # noqa: E402

NEW = HERE / "cortical_data_jesse_11626"
OLD = HERE / "SimulationResults"
DROP = {"49", "159"}
OLD_MICE = {"56", "58", "59", "97", "164", "271"}
N_SHUF = 100
CACHE = HERE / "new_sims_cache.pkl"
OUT = HERE / "new_sims_metrics.json"
METRIC_KEYS = ["tangling", "r2_skew", "r2_full", "rgr", "eigscore", "antisym", "circ", "turns"]
rng = np.random.default_rng(1106)


def read_sto(path):
    txt = Path(path).read_text().split("endheader", 1)[1].strip().splitlines()
    return np.array([[float(x) for x in l.split("\t")] for l in txt[1:]])   # row 0 = labels


def load_sims(sim_dir, mice):
    arch_common.SIM_DIR = sim_dir
    return arch_common.load_reaches_by_mouse(keep_mice=set(mice))


def proprio(mouse, gid):
    f = NEW / mouse
    FL = read_sto(f / f"FiberLength_{gid}.sto")[:, 1:]
    FV = read_sto(f / f"FiberVelocity_{gid}.sto")[:, 1:]
    TF = read_sto(f / f"TendonForce_{gid}.sto")[:, 1:]
    return np.hstack([FL, FV]), TF


def avg(arrs):
    return np.mean([resample(a) for a in arrs], 0)


def m1avg(Cs, ku):
    return np.mean([fast_resample(gaussian_filter1d(C / BIN, SIG_BINS, axis=0)) for C in Cs], 0)[:, ku]


def screened():
    """gid set of the reach screen: the reviewed csv if it exists, else the auto screen."""
    import pandas as pd
    f = HERE / "reachQuality_reviewed.csv"
    if f.exists():
        d = pd.read_csv(f)
        return set(d.gid[d.keep == 1].astype(int)), "reviewed"
    d = pd.read_csv(HERE / "reachQuality_auto.csv")
    return set(d.gid[d.keep_auto == 1].astype(int)), "auto"


def add_screened(c):
    """Add the 'auto' reach set (screened reaches, 13 mice) to an existing cache."""
    keep, src = screened()
    if c.get("screen_src") == src and any(k.startswith("auto|") for k in c["sets"]):
        return c
    bn = load_sims(NEW, c["mice"])
    for m in c["mice"]:
        gids = sorted(g for g in bn[m] if g in keep)
        key = f"auto|{m}"
        c["sets"][key] = gids
        S = {"kinematics": avg([bn[m][g][2] for g in gids]), "muscles": avg([bn[m][g][1] for g in gids])}
        P = [proprio(m, g) for g in gids]
        S["fiber"] = avg([p[0] for p in P])
        S["tendon"] = avg([p[1] for p in P])
        S["proprio"] = np.hstack([S["fiber"], S["tendon"]])
        Cs = m1_counts(m, gids)
        ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= 1.0)[0]
        S["M1"] = m1avg(Cs, ku)
        c["sys"][key] = S
        c["shuf"][key] = [m1avg([shuffle_counts(C) for C in Cs], ku) for _ in range(N_SHUF)]
        print(f"   {key}: {len(gids)} reaches, {len(ku)} M1 units", flush=True)
    c["screen_src"] = src
    pickle.dump(c, open(CACHE, "wb"))
    return c


def build():
    if CACHE.exists():
        return add_screened(pickle.load(open(CACHE, "rb")))
    mice = sorted({p.name for p in NEW.iterdir() if p.is_dir()} - DROP, key=int)
    print("mice", mice, flush=True)
    bn = load_sims(NEW, mice)
    bo = load_sims(OLD, OLD_MICE)
    v2 = keep_gids("v2")
    sets = {}
    for m in mice:
        sets[("all", m)] = sorted(bn[m])
        if m in OLD_MICE:
            sets[("v2", m)] = sorted(g for g in bn[m] if g in v2 and g in bo[m])
    c = {"mice": mice, "sets": {f"{k[0]}|{k[1]}": v for k, v in sets.items()}, "sys": {}, "shuf": {}}
    for (rs, m), gids in sets.items():
        key = f"{rs}|{m}"
        S = {}
        S["kinematics"] = avg([bn[m][g][2] for g in gids])
        S["muscles"] = avg([bn[m][g][1] for g in gids])
        P = [proprio(m, g) for g in gids]
        S["fiber"] = avg([p[0] for p in P])
        S["tendon"] = avg([p[1] for p in P])
        S["proprio"] = np.hstack([S["fiber"], S["tendon"]])
        if rs == "v2":
            S["kinematics_old"] = avg([bo[m][g][2] for g in gids])
            S["muscles_old"] = avg([bo[m][g][1] for g in gids])
        Cs = m1_counts(m, gids)
        ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= 1.0)[0]
        S["M1"] = m1avg(Cs, ku)
        c["sys"][key] = S
        c["shuf"][key] = [m1avg([shuffle_counts(C) for C in Cs], ku) for _ in range(N_SHUF)]
        print(f"   {key}: {len(gids)} reaches, {len(ku)} M1 units", flush=True)
    pickle.dump(c, open(CACHE, "wb"))
    return add_screened(c)


def metrics(A, is_m1):
    out = {k: float(v) for k, v in all_metrics(A).items()}
    out["rgr"] = out["r2_skew"] / out["r2_full"] if out.get("r2_full", 0) > 0 else np.nan
    out["tangling"] = tangling(A if is_m1 else rangenorm(A), 6, 0.1, "median")
    return out


def main():
    c = build()
    res = {"mice": c["mice"], "sets": {k: len(v) for k, v in c["sets"].items()}, "per_mouse": {}, "summary": {}}
    for key, S in c["sys"].items():
        pm = {name: metrics(A, name == "M1") for name, A in S.items()}
        sh = [metrics(A, True) for A in c["shuf"][key]]
        pm["M1_shuffle"] = {}
        for k in METRIC_KEYS:
            v = np.array([s[k] for s in sh], float)
            r = pm["M1"][k]
            pm["M1_shuffle"][k] = dict(median=float(np.nanmedian(v)),
                                       lo=float(np.nanpercentile(v, 2.5)),
                                       hi=float(np.nanpercentile(v, 97.5)),
                                       pct=float(np.mean(v < r)))
        res["per_mouse"][key] = pm
    res["screen_src"] = c.get("screen_src")
    for rs in ("all", "v2", "auto"):
        keys = [k for k in res["per_mouse"] if k.startswith(rs + "|")]
        mice = [k.split("|")[1] for k in keys]
        systems = sorted({s for k in keys for s in res["per_mouse"][k]} - {"M1_shuffle"})
        summ = {"mice": mice, "systems": {}}
        for s in systems:
            summ["systems"][s] = {}
            for mk in METRIC_KEYS:
                v = np.array([res["per_mouse"][k][s][mk] for k in keys if s in res["per_mouse"][k]])
                m1 = np.array([res["per_mouse"][k]["M1"][mk] for k in keys if s in res["per_mouse"][k]])
                d = dict(median=float(np.nanmedian(v)), values=[float(x) for x in v])
                if s != "M1" and len(v) >= 5:
                    d["n_above_M1"] = int(np.sum(v > m1))
                    d["p_vs_M1"] = float(wilcoxon(v, m1).pvalue)
                summ["systems"][s][mk] = d
        summ["M1_outside_shuffle"] = {
            mk: dict(n_below=int(sum(res["per_mouse"][k]["M1_shuffle"][mk]["pct"] < .025 for k in keys)),
                     n_above=int(sum(res["per_mouse"][k]["M1_shuffle"][mk]["pct"] > .975 for k in keys)),
                     n=len(keys))
            for mk in METRIC_KEYS}
        summ["M1_shuffle_median"] = {mk: float(np.median([res["per_mouse"][k]["M1_shuffle"][mk]["median"]
                                                          for k in keys])) for mk in METRIC_KEYS}
        res["summary"][rs] = summ
    json.dump(res, open(OUT, "w"), indent=1)
    report(res)


def report(res):
    for rs, title in (("all", "ALL reaches, new sims, 13 mice"),
                      ("v2", "v2 reaches, 6 old mice: old vs new sims"),
                      ("auto", f"SCREENED reaches ({res.get('screen_src')}), new sims, 13 mice")):
        s = res["summary"][rs]
        print(f"\n=== {title}  (n = {len(s['mice'])}: {' '.join(s['mice'])})")
        print(f"{'system':15s}" + "".join(f"{k:>10s}" for k in METRIC_KEYS))
        for name, d in s["systems"].items():
            print(f"{name:15s}" + "".join(f"{d[k]['median']:10.3f}" for k in METRIC_KEYS))
        print(f"{'M1 shuffle':15s}" + "".join(f"{s['M1_shuffle_median'][k]:10.3f}" for k in METRIC_KEYS))
        print(f"{'M1 out of shuf':15s}" + "".join(
            f"{str(s['M1_outside_shuffle'][k]['n_below']) + 'v/' + str(s['M1_outside_shuffle'][k]['n_above']) + '^':>10s}"
            for k in METRIC_KEYS))
        print("  vs M1 (n mice above M1, Wilcoxon p):")
        for name, d in s["systems"].items():
            if name == "M1":
                continue
            print(f"  {name:13s}" + "".join(f"{str(d[k].get('n_above_M1')) + ' p' + format(d[k].get('p_vs_M1', np.nan), '.3f'):>14s}"
                                          for k in METRIC_KEYS))


if __name__ == "__main__":
    main()
