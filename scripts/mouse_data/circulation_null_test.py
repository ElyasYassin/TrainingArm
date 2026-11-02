"""
circulation_null_test.py
========================
Is the chunk-level M1 <-> network circulation correlation real, or is it
between-mouse structure counted 23 or 39 times?

Circulation is the only rotation-specific, model-free metric that shows a
seed-robust correlation with M1 (chunks8 and chunks5, all three architectures,
20 networks each). Before that can be claimed, it has to survive the confound
that makes chunk-level correlations easy to overstate: chunks are NESTED WITHIN
MICE. With 23 chunks drawn from 8 animals, a purely between-mouse relationship
is replicated across every chunk of that mouse and inflates n without adding
information -- pseudo-replication.

Note a plain permutation of the pairing is NOT the useful null here. Shuffling
all chunks against each other just reproduces the ordinary sampling
distribution of Pearson r, which the parametric p-value already gives. The
informative decomposition is:

    observed        r across all chunks, as reported
    between-mouse   r across the 8 mouse means (the coarse relationship)
    within-mouse    r after subtracting each mouse's mean from both sides
                    -- does chunk-to-chunk variation INSIDE a mouse co-vary?
    null            permute M1 chunk values WITHIN each mouse, preserving all
                    between-mouse structure, and rebuild r

If the effect is genuine chunk-level correspondence, the within-mouse r is
non-zero and the observed r clears the within-mouse-permuted null. If instead
the observed r collapses toward zero once mouse means are removed, the
correlation was 8 effective points wearing 23, and it should not be reported at
chunk resolution.

Runs on all three metrics; circulation is the one that matters.

Outputs:
    circulation_null_test.json
    figures_mouse_ephys/report_circulation_null.png / .svg

Run:  cd scripts/mouse_data && python circulation_null_test.py
      (base env is fine -- reads the cached pickle, no torch)
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

HERE = Path(__file__).parent
PKL = HERE / "granularity_full.pkl"
OUT = HERE / "circulation_null_test.json"

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
ARCH = [("gru_linear", "GRU + linear", "#4fa3d1"),
        ("pure_rnn", "vanilla RNN", "#8c6bb1"),
        ("mlp", "feedforward", "#d1660d")]
SIGNALS = [("feedback", "feedback (input)", "#6f7883"),
           ("muscle", "muscle (output)", "#aab1b9")]
METRICS = [("circ", "Circulation"), ("r2_skew", "R2_skew"),
           ("tangling", "Tangling")]
CHUNK_SCHEMES = ["chunks8", "chunks5"]
N_PERM = 2000
RNG = np.random.default_rng(0)


def centre_within(v, groups):
    """Subtract each group's mean."""
    out = np.array(v, float).copy()
    for g in set(groups):
        idx = [i for i, gg in enumerate(groups) if gg == g]
        if len(idx) >= 2:
            out[idx] -= out[idx].mean()
        else:
            out[idx] = np.nan          # a singleton carries no within info
    return out


def analyse(x, y, mouse):
    """observed / between / within r, plus the within-mouse permuted null."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    g = [mouse[i] for i in range(len(mouse)) if good[i]]
    if x.size < 5:
        return None
    obs = float(pearsonr(x, y)[0])

    mice = sorted(set(g))
    mx = np.array([np.mean([x[i] for i in range(len(g)) if g[i] == m]) for m in mice])
    my = np.array([np.mean([y[i] for i in range(len(g)) if g[i] == m]) for m in mice])
    between = float(pearsonr(mx, my)[0]) if len(mice) >= 3 else np.nan

    xc, yc = centre_within(x, g), centre_within(y, g)
    ok = np.isfinite(xc) & np.isfinite(yc)
    within = float(pearsonr(xc[ok], yc[ok])[0]) if ok.sum() >= 5 else np.nan

    # null: permute the M1 side within each mouse, keeping mouse means intact
    idx_by_mouse = {m: [i for i in range(len(g)) if g[i] == m] for m in mice}
    null = np.empty(N_PERM)
    for p in range(N_PERM):
        yp = y.copy()
        for m, idx in idx_by_mouse.items():
            if len(idx) >= 2:
                yp[idx] = y[RNG.permutation(idx)]
        null[p] = pearsonr(x, yp)[0]
    pval = float((np.abs(null) >= abs(obs)).mean())
    return {"obs": obs, "between": between, "within": within,
            "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)),
            "p_within_perm": pval, "n_points": int(x.size),
            "n_mice": len(mice)}


def main():
    if not PKL.exists():
        raise SystemExit("granularity_full.pkl not found - run granularity_full.py")
    store = pickle.load(open(PKL, "rb"))
    results = {}

    for scheme in CHUNK_SCHEMES:
        rows = store[scheme]["rows"]
        mouse = [r["mouse"] for r in rows]
        print(f"\n{'='*94}\n{scheme}: {len(rows)} chunks from "
              f"{len(set(mouse))} mice\n{'='*94}")
        print(f"  {'metric':13s}{'system':18s}{'observed':>10}{'between':>9}"
              f"{'within':>8}{'null sd':>9}{'perm p':>9}")
        for mk, mlab in METRICS:
            y = [r["vals"]["m1"][mk] for r in rows]
            # networks: summarise the decomposition across the 20 seeds
            for tag, lab, _ in ARCH:
                per_seed = []
                for s in SEEDS:
                    key = f"{tag}|{s}"
                    if key not in rows[0]["vals"]:
                        continue
                    x = [r["vals"][key][mk] for r in rows]
                    res = analyse(x, y, mouse)
                    if res:
                        per_seed.append(res)
                if not per_seed:
                    continue
                agg = {k: float(np.mean([d[k] for d in per_seed]))
                       for k in ("obs", "between", "within", "null_sd",
                                 "p_within_perm")}
                agg["n_seeds"] = len(per_seed)
                agg["n_points"] = per_seed[0]["n_points"]
                agg["frac_seeds_perm_sig"] = float(
                    np.mean([d["p_within_perm"] < 0.05 for d in per_seed]))
                results[f"{scheme}|{mlab}|{lab}"] = agg
                print(f"  {mlab:13s}{lab:18s}{agg['obs']:+10.3f}"
                      f"{agg['between']:+9.3f}{agg['within']:+8.3f}"
                      f"{agg['null_sd']:9.3f}{agg['p_within_perm']:9.3f}"
                      f"   {agg['frac_seeds_perm_sig']*100:.0f}% of seeds sig")
            # signals: single series, no seed dimension
            for skey, slab, _ in SIGNALS:
                if skey not in rows[0]["vals"]:
                    continue
                x = [r["vals"][skey][mk] for r in rows]
                res = analyse(x, y, mouse)
                if res:
                    results[f"{scheme}|{mlab}|{slab}"] = res
                    print(f"  {mlab:13s}{slab:18s}{res['obs']:+10.3f}"
                          f"{res['between']:+9.3f}{res['within']:+8.3f}"
                          f"{res['null_sd']:9.3f}{res['p_within_perm']:9.3f}")

    json.dump(results, open(OUT, "w"), indent=1)
    print(f"\nWrote {OUT.name}")

    print(f"\n{'='*94}\nVERDICT for Circulation\n{'='*94}")
    for scheme in CHUNK_SCHEMES:
        for _, lab, _ in ARCH:
            r = results.get(f"{scheme}|Circulation|{lab}")
            if not r:
                continue
            shrink = (1 - abs(r["within"]) / abs(r["obs"])) * 100 if r["obs"] else np.nan
            if r["p_within_perm"] < 0.05 and abs(r["within"]) > 0.1:
                v = "SURVIVES - within-mouse correspondence is real"
            elif abs(r["within"]) < 0.1:
                v = "PSEUDO-REPLICATION - effect is between-mouse only"
            else:
                v = "WEAK - within-mouse present but not clear of the null"
            print(f"  {scheme:9s} {lab:16s} obs {r['obs']:+.2f} -> within "
                  f"{r['within']:+.2f}  ({shrink:.0f}% of it lost)  -> {v}")


if __name__ == "__main__":
    main()
