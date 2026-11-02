"""
rotation_strength_partial.py
============================
Rotation strength done properly: partial correlation, not a ratio.

R2_full is how much of the population flow ANY linear dynamical model captures;
R2_skew is how much a purely rotational (skew-symmetric) one captures. Their
relationship is the natural definition of rotation strength, and RGR =
R2_skew / R2_full is the usual way to express it.

But a ratio is the fragile way to ask the question. RGR inherits the instability
of its denominator -- the reason the earlier metric audit dropped it on this
dataset, where M1's R2_full sits around 0.1-0.3 -- so a negative RGR correlation
could be the ratio misbehaving rather than an absence of rotational
correspondence.

The stable form of the same question is a PARTIAL correlation:

    r( M1_skew , NET_skew  |  M1_full , NET_full )

i.e. after removing, from both sides, whatever is explained by how well a linear
model fits at all, is there shared variance left in the rotational part? That is
what "the networks correlate with M1 in rotational dynamics" would have to mean.

Computed three ways so the ratio and the partial can be compared directly:

    raw       r(M1_skew, NET_skew)              -- what has been reported
    RGR       r(M1_rgr,  NET_rgr)               -- the ratio form
    partial   r(M1_skew, NET_skew | both full)  -- the stable form

at per-mouse (matched draws) and at chunk grain, with the within-mouse variant
for chunks since chunks are nested in animals.

Also prints the R2_full distributions, so it is visible whether the ratio was
ever trustworthy here.

Outputs:
    rotation_strength_partial.json

Run:  cd scripts/mouse_data && conda run -n myosuite python rotation_strength_partial.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, ttest_1samp, t as tdist

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_rotation_corr import TIMES          # noqa: E402
from reach_quality import keep_gids           # noqa: E402
from rotation_metrics import analyse_data     # noqa: E402

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
ARCH = [("gru_linear", "GRU + linear"), ("pure_rnn", "vanilla RNN"),
        ("mlp", "feedforward")]
N_COND, N_DRAW, DRAW_SEED = 8, 25, 0
PKL = HERE / "rotation_strength_points.pkl"
OUT = HERE / "rotation_strength_partial.json"


def partial_corr(x, y, Z):
    """r(x, y | Z) via residuals. Z is (n, k)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    Z = np.column_stack([np.ones(len(x))] + [np.asarray(z, float) for z in Z])
    if len(x) - Z.shape[1] < 3:
        return np.nan, np.nan
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return np.nan, np.nan
    r = float(np.corrcoef(rx, ry)[0, 1])
    df = len(x) - Z.shape[1] - 1
    if df < 1 or abs(r) >= 1:
        return r, np.nan
    tstat = abs(r) * np.sqrt(df / max(1 - r ** 2, 1e-12))
    return r, float(2 * (1 - tdist.cdf(tstat, df)))


def vals_of(r):
    sk, fu = float(r["r2_skew"]), float(r["r2_full"])
    rgr = sk / fu if np.isfinite(fu) and fu > 0.01 else np.nan
    return {"skew": sk, "full": fu, "rgr": rgr}


def collect(al, sd, pool, keys):
    if PKL.exists():
        return pickle.load(open(PKL, "rb"))
    systems = ["m1"] + keys
    mice = sorted(pool, key=int)

    def measure(m, gids):
        rec = {}
        for s in systems:
            src = al[m] if s == "m1" else sd[m]
            sub = "m1_new" if s == "m1" else s
            r = analyse_data({i: src[g][sub] for i, g in enumerate(gids)}, TIMES)
            if r is None:
                return None
            rec[s] = vals_of(r)
        return rec

    store = {}
    rng = np.random.default_rng(DRAW_SEED)
    draws = []
    for d in range(N_DRAW):
        vv = {}
        for m in mice:
            g = pool[m]
            take = (list(rng.choice(g, size=N_COND, replace=False))
                    if len(g) > N_COND else list(g))
            rec = measure(m, take)
            if rec:
                vv[m] = rec
        if len(vv) >= 3:
            draws.append(vv)
        print(f"  draw {d + 1}/{N_DRAW}")
    store["per-mouse"] = {"draws": draws}

    for scheme, k in (("chunks8", 8), ("chunks5", 5)):
        rows = []
        for m in mice:
            g = pool[m]
            for i in range(len(g) // k):
                rec = measure(m, g[i * k:(i + 1) * k])
                if rec:
                    rows.append({"mouse": m, "vals": rec})
        store[scheme] = {"rows": rows}
        print(f"  {scheme}: {len(rows)} chunks")
    pickle.dump(store, PKL.open("wb"))
    return store


def centre(v, groups):
    out = np.array(v, float).copy()
    for g in set(groups):
        idx = [i for i, gg in enumerate(groups) if gg == g]
        if len(idx) >= 2:
            out[idx] -= out[idx].mean()
        else:
            out[idx] = np.nan
    return out


def three_ways(m1, net, mouse=None, within=False):
    """raw / rgr / partial correlation for one system against M1."""
    sk1 = np.array([v["skew"] for v in m1], float)
    fu1 = np.array([v["full"] for v in m1], float)
    rg1 = np.array([v["rgr"] for v in m1], float)
    sk2 = np.array([v["skew"] for v in net], float)
    fu2 = np.array([v["full"] for v in net], float)
    rg2 = np.array([v["rgr"] for v in net], float)
    if within and mouse is not None:
        sk1, fu1, rg1 = (centre(sk1, mouse), centre(fu1, mouse), centre(rg1, mouse))
        sk2, fu2, rg2 = (centre(sk2, mouse), centre(fu2, mouse), centre(rg2, mouse))
    out = {}
    g = np.isfinite(sk1) & np.isfinite(sk2)
    out["raw"] = float(pearsonr(sk1[g], sk2[g])[0]) if g.sum() >= 4 else np.nan
    g = np.isfinite(rg1) & np.isfinite(rg2)
    out["rgr"] = float(pearsonr(rg1[g], rg2[g])[0]) if g.sum() >= 4 else np.nan
    g = np.isfinite(sk1) & np.isfinite(sk2) & np.isfinite(fu1) & np.isfinite(fu2)
    if g.sum() >= 6:
        out["partial"] = partial_corr(sk1[g], sk2[g], [fu1[g], fu2[g]])[0]
    else:
        out["partial"] = np.nan
    return out


def main():
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    sd = pickle.load(open(HERE / "traj_seeds.pkl", "rb"))
    keep = set(keep_gids())
    pool = {m: [g for g in sorted(al[m]) if g in keep and g in sd.get(m, {})]
            for m in al}
    pool = {m: g for m, g in pool.items() if len(g) >= 3}
    keys = [f"{t}|{s}" for t, _ in ARCH for s in SEEDS]
    print(f"{len(pool)} mice, {len(keys)} networks")
    store = collect(al, sd, pool, keys)

    # ---- is the ratio even trustworthy here? ------------------------------
    print(f"\n{'='*88}\nR2_full distributions (the RGR denominator)\n{'='*88}")
    rows = store["chunks5"]["rows"]
    m1f = np.array([r["vals"]["m1"]["full"] for r in rows])
    print(f"  M1        median {np.median(m1f):.3f}   "
          f"10-90% {np.percentile(m1f, 10):.3f}-{np.percentile(m1f, 90):.3f}"
          f"   frac<0.1 {np.mean(m1f < 0.1):.2f}")
    for tag, lab in ARCH:
        f = np.concatenate([[r["vals"][f"{tag}|{s}"]["full"] for r in rows]
                            for s in SEEDS])
        print(f"  {lab:14s}median {np.median(f):.3f}   "
              f"10-90% {np.percentile(f, 10):.3f}-{np.percentile(f, 90):.3f}"
              f"   frac<0.1 {np.mean(f < 0.1):.2f}")

    results = {}
    for scheme in ("per-mouse", "chunks8", "chunks5"):
        variants = [("", False)] if scheme == "per-mouse" else [("", False), (" within-mouse", True)]
        for suffix, within in variants:
            print(f"\n{'='*88}\n{scheme}{suffix}\n{'='*88}")
            print(f"  {'architecture':16s}{'raw':>10}{'RGR':>10}{'partial':>10}"
                  f"{'p(partial)':>12}{'+ve seeds':>11}")
            for tag, lab in ARCH:
                per_seed = []
                if scheme == "per-mouse":
                    for s in SEEDS:
                        vals = []
                        for vv in store["per-mouse"]["draws"]:
                            ms = sorted(vv)
                            vals.append(three_ways(
                                [vv[m]["m1"] for m in ms],
                                [vv[m][f"{tag}|{s}"] for m in ms]))
                        per_seed.append({k: float(np.nanmedian([v[k] for v in vals]))
                                         for k in ("raw", "rgr", "partial")})
                else:
                    rows = store[scheme]["rows"]
                    mouse = [r["mouse"] for r in rows]
                    for s in SEEDS:
                        per_seed.append(three_ways(
                            [r["vals"]["m1"] for r in rows],
                            [r["vals"][f"{tag}|{s}"] for r in rows],
                            mouse, within))
                agg = {}
                for k in ("raw", "rgr", "partial"):
                    v = np.array([d[k] for d in per_seed], float)
                    v = v[np.isfinite(v)]
                    agg[k] = float(v.mean()) if v.size else np.nan
                    if k == "partial" and v.size >= 3:
                        agg["p_partial"] = float(ttest_1samp(v, 0.0)[1])
                        agg["n_pos"] = int((v > 0).sum())
                        agg["n"] = int(v.size)
                results[f"{scheme}{suffix}|{lab}"] = agg
                star = " *" if agg.get("p_partial", 1) < 0.05 else ""
                print(f"  {lab:16s}{agg['raw']:+10.3f}{agg['rgr']:+10.3f}"
                      f"{agg['partial']:+10.3f}{agg.get('p_partial', np.nan):12.4f}"
                      f"{agg.get('n_pos', 0):6d}/{agg.get('n', 0)}{star}")

    json.dump(results, open(OUT, "w"), indent=1)
    print(f"\nWrote {OUT.name}")


if __name__ == "__main__":
    main()
