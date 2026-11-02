"""
m1_minimal_preproc.py
=====================
Does M1 beat the spike-shuffle control with (almost) no preprocessing?

The standard M1 pipeline (bin 10 ms -> Gaussian 20 ms -> resample to 50 ->
z-score per neuron WITHIN the reach -> PCA -> metrics, with reach_metrics
z-scoring again) gives rotation metrics indistinguishable from spike-time-
shuffled data (m1_spike_noise_control.py, fixed_m1_compare.py). Is that the
preprocessing?

Variants -- everything not listed is skipped, including both z-scorings
(reach_metrics is called with NORMALIZE off):
    raw_counts    spike counts in 10 ms bins (onset .. onset + 1/3 s), no
                  smoothing, no resampling, no normalisation
    raw_smoothed  the same counts as rates, Gaussian sigma = 2 bins, no
                  resampling, no normalisation
    standard      the current pipeline (reference)
Only PCA (inside the metrics) remains, since the metrics need a plane.

Scales:
    per reach   each reach alone; real vs its own spike-time shuffle (same count
                per neuron per reach, uniform times), N_SHUF_REACH shuffles,
                metric = median over shuffles
    averaged    each mouse's reaches averaged first; real vs N_SHUF_AVG
                shuffled averages; p = (1 + k) / (1 + N), two-sided

Output: m1_minimal_preproc.json
Run:    cd scripts/mouse_data && conda run -n myosuite python m1_minimal_preproc.py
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

import reach_all_metrics as RAM                                        # noqa: E402
from reach_all_metrics import reach_metrics                            # noqa: E402
from reach_quality import keep_gids                                    # noqa: E402
from fixed_m1_compare import m1_counts, shuffle_counts, fast_resample, zs  # noqa: E402
from rotation_m1_rebuilt import BIN, SIG_BINS                          # noqa: E402

METRICS = [("r2_skew", "R2_skew"), ("eigscore", "Complex-eig"), ("antisym", "Antisym"),
           ("circ", "Circulation"), ("tangling", "Tangling")]
N_SHUF_REACH, N_SHUF_AVG = 5, 200
OUT = HERE / "m1_minimal_preproc.json"
rng = np.random.default_rng(21)


def traj(C, variant, drop=True):
    """(nb, U) counts -> (T, U') trajectory for one variant. Drops silent units
    (a column of zeros carries nothing and breaks nothing, but is pure padding)."""
    if variant == "raw_counts":
        A = C.astype(float)
    elif variant == "raw_smoothed":
        A = gaussian_filter1d(C / BIN, SIG_BINS, axis=0)
    else:                                            # standard
        A = zs(fast_resample(gaussian_filter1d(C / BIN, SIG_BINS, axis=0)))
    return A[:, A.std(0) > 0] if drop else A


def metrics(A, variant):
    RAM.NORMALIZE = (variant == "standard")
    try:
        v = reach_metrics(A)
    finally:
        RAM.NORMALIZE = True
    return {k: v[k] for k, _ in METRICS}


def main():
    ref = json.load(open(HERE / "reach_all_metrics.json"))["points"]
    mice = sorted(ref, key=int)
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    v2 = pickle.load(open(HERE / "traj_v2.pkl", "rb"))
    keep = keep_gids("v2")
    gids = {m: sorted(g for g in v2[m] if g in keep and g in al.get(m, {})
                      and g in wk.get(m, {})) for m in mice}
    del al, wk, v2
    variants = ["raw_counts", "raw_smoothed", "standard"]
    res = {"per_reach": {}, "averaged": {}}

    per = {v: {"real": {k: [] for k, _ in METRICS}, "shuf": {k: [] for k, _ in METRICS}}
           for v in variants}
    avg = {v: {m: {} for m in mice} for v in variants}
    for m in mice:
        Cs = m1_counts(m, gids[m])
        for v in variants:
            for C in Cs:
                r = metrics(traj(C, v), v)
                sh = [metrics(traj(shuffle_counts(C), v), v) for _ in range(N_SHUF_REACH)]
                for k, _ in METRICS:
                    per[v]["real"][k].append(r[k])
                    per[v]["shuf"][k].append(float(np.nanmedian([x[k] for x in sh])))
            # averaged: same transform per reach, then average over reaches
            def avg_traj(cs):
                if v == "standard":
                    A = np.mean([traj(c, v, drop=False) for c in cs], 0)
                    return A[:, A.std(0) > 0]
                A = np.mean([c.astype(float) if v == "raw_counts"
                             else gaussian_filter1d(c / BIN, SIG_BINS, axis=0) for c in cs], 0)
                return A[:, A.std(0) > 0]
            real = metrics(avg_traj(Cs), v)
            null = [metrics(avg_traj([shuffle_counts(C) for C in Cs]), v)
                    for _ in range(N_SHUF_AVG)]
            for k, _ in METRICS:
                nv = np.array([x[k] for x in null], float)
                nv = nv[np.isfinite(nv)]
                kk = min(np.sum(nv >= real[k]), np.sum(nv <= real[k]))
                avg[v][m][k] = dict(real=real[k], null_med=float(np.median(nv)),
                                    p=float(min(1.0, (1 + 2 * kk) / (1 + nv.size))))
        print(f"   M{m}: {len(gids[m])} reaches", flush=True)

    print(f"\n{'=' * 96}\nPER REACH: real vs spike-shuffled (same counts, random times), "
          f"203 reaches\n{'=' * 96}")
    for v in variants:
        cells = []
        for k, kl in METRICS:
            a, b = np.array(per[v]["real"][k]), np.array(per[v]["shuf"][k])
            ok = np.isfinite(a) & np.isfinite(b)
            p = float(wilcoxon(a[ok] - b[ok]).pvalue) if ok.sum() > 10 else np.nan
            res["per_reach"][f"{v}|{k}"] = dict(real=float(np.median(a[ok])),
                                                shuf=float(np.median(b[ok])),
                                                frac_real_gt=float(np.mean(a[ok] > b[ok])), p=p)
            cells.append(f"{kl} {np.median(a[ok]):.3g} vs {np.median(b[ok]):.3g} "
                         f"({np.mean(a[ok] > b[ok]):.0%} real>shuf, p={p:.2g})")
        print(f"  {v:13s} " + " | ".join(cells))
    print(f"\n{'=' * 96}\nAVERAGED per mouse: mice where real beats its shuffle (p < .05) of "
          f"{len(mice)}\n{'=' * 96}")
    for v in variants:
        cells = []
        for k, kl in METRICS:
            n = sum(avg[v][m][k]["p"] < .05 for m in mice)
            cells.append(f"{kl} {n}/{len(mice)} "
                         f"(real {np.median([avg[v][m][k]['real'] for m in mice]):.3g} vs "
                         f"{np.median([avg[v][m][k]['null_med'] for m in mice]):.3g})")
        print(f"  {v:13s} " + " | ".join(cells))
    res["averaged"] = avg
    json.dump(res, OUT.open("w"), indent=1)
    print(f"\nwrote {OUT.name}")


if __name__ == "__main__":
    main()
