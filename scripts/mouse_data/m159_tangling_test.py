"""
m159_tangling_test.py
=====================
The M159 subsampling test (m159_subsample_test.py), redone on the M1 measure
that passes the spike-shuffle control.

m159_subsample_test.py used traj_by_mouse_aligned "m1_new" -- M1 z-scored per
neuron within each reach -- which was later shown to be spike noise
(m1_spike_noise_control.py, m1_minimal_preproc.py). Here M1 is built as in
tangling_compare.py: raw smoothed rates (10 ms bins, 20 ms Gaussian, onset +
1/3 s, resampled to 50), units with >= 1 spike/reach on average in that mouse,
averaged over the reaches of the sample, no z-scoring.

Statistics of a reach set:
    tangling      median over t of Russo Q(t), top 6 PCs, eps = 0.1 x variance
                  (tangling_compare.tangling) -- passes the shuffle control
    circulation   reach_all_metrics circulation of the averaged trajectory with
                  normalisation off -- has NOT passed the shuffle control under
                  any preprocessing; reported because it was requested

Test (as requested): draw 3 reaches from another mouse, compute the statistic,
repeat; p = (1 + k) / (1 + N), k = samples at least as extreme as M159 in the
predicted direction (tangling >=, circulation <=).
    pooled     N_POOLED draws, each from a uniformly chosen other mouse
    per mouse  N_PER draws from each other mouse separately
Plus: does M159's own 3-reach value beat N_SHUF spike-time shuffles of its 3
reaches (i.e. is it signal at all)?

Output: m159_tangling_test.json
Run:    cd scripts/mouse_data && conda run -n myosuite python m159_tangling_test.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import reach_all_metrics as RAM                                        # noqa: E402
from reach_all_metrics import reach_metrics                            # noqa: E402
from reach_quality import keep_gids                                    # noqa: E402
from fixed_m1_compare import m1_counts, shuffle_counts, fast_resample  # noqa: E402
from rotation_m1_rebuilt import BIN, SIG_BINS                          # noqa: E402
from tangling_compare import tangling                                  # noqa: E402

TARGET, K = "159", 3
N_POOLED, N_PER, N_SHUF = 10000, 2000, 1000
OUT = HERE / "m159_tangling_test.json"
rng = np.random.default_rng(1590)


def rates(C, ku):
    return fast_resample(gaussian_filter1d(C / BIN, SIG_BINS, axis=0))[:, ku]


def stats(avg):
    RAM.NORMALIZE = False
    try:
        circ = reach_metrics(avg)["circ"]
    finally:
        RAM.NORMALIZE = True
    return {"tangling": tangling(avg)[0], "circulation": float(circ)}


def main():
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    pool = {m: sorted(g for g in al[m] if g in keep and g in wk.get(m, {})) for m in al}
    pool = {m: g for m, g in pool.items() if len(g) >= K}
    del al, wk
    others = sorted((m for m in pool if m != TARGET), key=int)
    print(f"M{TARGET}: {len(pool[TARGET])} reaches; others: "
          + ", ".join(f"M{m} ({len(pool[m])})" for m in others), flush=True)

    R, counts = {}, {}
    for m in pool:
        Cs = m1_counts(m, pool[m])
        ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= 1.0)[0]
        R[m] = [rates(C, ku) for C in Cs]
        counts[m] = (Cs, ku)
        print(f"   M{m}: {len(ku)} units kept", flush=True)

    obs = stats(np.mean(R[TARGET], 0))
    Cs, ku = counts[TARGET]
    shuf = [stats(np.mean([rates(shuffle_counts(C), ku) for C in Cs], 0)) for _ in range(N_SHUF)]

    def draw(m):
        idx = rng.choice(len(R[m]), K, replace=False)
        return stats(np.mean([R[m][i] for i in idx], 0))

    pooled = [draw(others[rng.integers(len(others))]) for _ in range(N_POOLED)]
    per = {m: [draw(m) for _ in range(N_PER)] for m in others}

    res = {"target": TARGET, "observed": obs, "tests": {}}
    print(f"\n{'=' * 90}\nM{TARGET} (3 reaches) vs random 3-reach samples of the other mice"
          f"\n{'=' * 90}")
    for st, direction in (("tangling", "greater"), ("circulation", "less")):
        o = obs[st]

        def pval(null):
            v = np.array([x[st] for x in null], float)
            v = v[np.isfinite(v)]
            k = int(np.sum(v >= o)) if direction == "greater" else int(np.sum(v <= o))
            return (1 + k) / (1 + v.size), k, int(v.size), v

        p, k, n, v = pval(pooled)
        pm = {m: pval(per[m])[0] for m in others}
        ps, _, _, vs = pval(shuf)
        p_sig = ((1 + np.sum(vs <= o)) / (1 + vs.size) if st == "tangling"
                 else (1 + np.sum(vs >= o)) / (1 + vs.size))
        res["tests"][st] = dict(observed=o, p=p, k=k, N=n, null_median=float(np.median(v)),
                                null_lo=float(np.percentile(v, 2.5)),
                                null_hi=float(np.percentile(v, 97.5)),
                                percentile=float(np.mean(v < o) * 100),
                                per_mouse_p=pm, beats=int(sum(x < .05 for x in pm.values())),
                                own_shuffle_median=float(np.median(vs)),
                                own_shuffle_p_signal=float(p_sig))
        word = "more" if direction == "greater" else "less"
        print(f"  {st:11s} M{TARGET} {o:.4g}  null median {np.median(v):.4g} "
              f"[95%: {np.percentile(v, 2.5):.4g}, {np.percentile(v, 97.5):.4g}]  "
              f"({np.mean(v < o) * 100:.1f}th pct)  p({word}) = {p:.4f} [k={k}, N={n}]  "
              f"beats {res['tests'][st]['beats']}/{len(others)} mice")
        print(f"              per mouse p: " + "  ".join(f"M{m} {pm[m]:.3f}" for m in others))
        print(f"              M{TARGET} vs its own spike shuffle: shuffle median "
              f"{np.median(vs):.4g}, p(real is signal) = {p_sig:.4f}")
    json.dump(res, OUT.open("w"), indent=1)
    print(f"\nwrote {OUT.name}")


if __name__ == "__main__":
    main()
