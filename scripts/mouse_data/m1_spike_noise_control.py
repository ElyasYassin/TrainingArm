"""
m1_spike_noise_control.py
=========================
Are M1's per-reach rotation metrics measuring spike noise?

Diagnosis that prompted this: in the model window (reach onset + 1/3 s), across
the 203 v2 reaches, 54% of unit-reaches contain ZERO spikes and 73% contain
<= 2; only 7% contain >= 10. M1 is z-scored per neuron WITHIN each reach
(m1_alignment_fix: _zscore(resample(M))), and reach_metrics z-scores again. A
unit with one spike therefore becomes one 20-ms Gaussian bump with unit
variance -- the same weight as a busy unit. A population of isolated bumps at
scattered times is a SEQUENCE, and sequences rotate in PC space.

Variants of the M1 per-reach trajectory, everything downstream identical
(reach_all_metrics.reach_metrics, 6 PCs, T=50):

  real       the current pipeline (must reproduce reach_all_metrics.json)
  shuffled   each unit keeps its spike COUNT in that reach; the spike TIMES are
             redrawn uniformly in the window (N_SHUF repeats, metric = median).
             Destroys all temporal structure. If this scores like `real`, the
             metric is reading spike noise.
  active     only units with >= MIN_SPK spikes in that reach (still per-reach
             z-scored); the reach is dropped if fewer than 6 units qualify
  softnorm   no per-reach z-scoring: rate / (unit's range over ALL of the
             mouse's reaches + 5 Hz), the standard jPCA soft-normalisation, and
             PCA on that (reach_metrics with NORMALIZE off), so quiet units stay
             quiet

For each variant: median metric value, the real-vs-shuffled comparison, and
the within-mouse per-reach Z against the kinematics and against all 80 trained
networks (best_seed_points.pkl), i.e. does better preprocessing reveal
covariation that the noise was hiding?

Outputs:
    m1_spike_noise_control.json

Run:  cd scripts/mouse_data && conda run -n myosuite python m1_spike_noise_control.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr, wilcoxon

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import reach_all_metrics as RAM                                        # noqa: E402
from reach_all_metrics import METRICS, reach_metrics                   # noqa: E402
from reach_quality import keep_gids                                    # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from rotation_m1_rebuilt import spikes_by_mouse, _zscore, BIN, SIG_BINS  # noqa: E402
from m1_alignment_fix import ONSET, MODEL_WIN                          # noqa: E402

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
ARCHS = ["rnn", "gru_linear", "pure_rnn", "mlp"]
N_SHUF, MIN_SPK, SOFT_HZ = 5, 5, 5.0
VARIANTS = ["real", "shuffled", "active", "softnorm"]
OUT = HERE / "m1_spike_noise_control.json"
rng = np.random.default_rng(7)


def edges_of(t0):
    """Exactly m1_alignment_fix.m1_model_window's bins (last edge may pass t0+W)."""
    return np.arange(t0, t0 + MODEL_WIN + BIN, BIN)


def rates(spike_lists, t0):
    edges = edges_of(t0)
    M = np.empty((len(edges) - 1, len(spike_lists)))
    for j, sp in enumerate(spike_lists):
        c, _ = np.histogram(sp, bins=edges)
        M[:, j] = c / BIN
    return gaussian_filter1d(M, SIG_BINS, axis=0) if SIG_BINS > 0 else M


def in_window(units, t0):
    e = edges_of(t0)
    return [sp[(sp >= e[0]) & (sp <= e[-1])] for sp in units]


def metrics_of(A, normalize=True):
    RAM.NORMALIZE = normalize
    try:
        return reach_metrics(A)
    finally:
        RAM.NORMALIZE = True


def build(mice, gids):
    out = {v: {m: {mk: [] for mk, _ in METRICS} for m in mice} for v in VARIANTS}
    for m in mice:
        units = [np.asarray(u, float) for u in spikes_by_mouse[str(m)]]
        wins = {g: in_window(units, ONSET[g]) for g in gids[m]}
        # softnorm range: each unit's max-min rate over all of this mouse's reaches
        R = [resample(rates(wins[g], ONSET[g])) for g in gids[m]]
        rng_unit = np.max([r.max(0) for r in R], 0) - np.min([r.min(0) for r in R], 0)
        for g, Rg in zip(gids[m], R):
            t0, w = ONSET[g], wins[g]
            vals = {"real": metrics_of(_zscore(Rg))}
            sh = [metrics_of(_zscore(resample(rates(
                [rng.uniform(edges_of(t0)[0], edges_of(t0)[-1], len(sp)) for sp in w], t0))))
                for _ in range(N_SHUF)]
            vals["shuffled"] = {mk: float(np.nanmedian([s[mk] for s in sh]))
                                for mk, _ in METRICS}
            act = [j for j, sp in enumerate(w) if len(sp) >= MIN_SPK]
            vals["active"] = (metrics_of(_zscore(Rg[:, act])) if len(act) >= 6
                              else {mk: np.nan for mk, _ in METRICS})
            vals["softnorm"] = metrics_of(Rg / (rng_unit + SOFT_HZ), normalize=False)
            for v in VARIANTS:
                for mk, _ in METRICS:
                    out[v][m][mk].append(vals[v][mk])
        print(f"   M{m}: {len(gids[m])} reaches")
    return {v: {m: {mk: np.array(x, float) for mk, x in d.items()} for m, d in vv.items()}
            for v, vv in out.items()}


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


def main():
    ref = json.load(open(HERE / "reach_all_metrics.json"))["points"]
    mice = sorted(ref, key=int)
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    v2 = pickle.load(open(HERE / "traj_v2.pkl", "rb"))
    keep = keep_gids("v2")
    gids = {m: sorted(g for g in v2[m] if g in keep and g in al.get(m, {})
                      and g in wk.get(m, {})) for m in mice}
    net = pickle.load(open(HERE / "best_seed_points.pkl", "rb"))
    V = build(mice, gids)

    # sanity: `real` must reproduce the cached M1 values
    dev = max(np.nanmax(np.abs(V["real"][m][mk] - np.asarray(ref[m]["m1"][mk])))
              for m in mice for mk, _ in METRICS if mk != "tangling")
    print(f"\nreal vs cached reach_all_metrics M1: max abs deviation {dev:.2e}")

    res = {"sanity_max_dev": dev, "levels": {}, "real_vs_shuffled": {}, "cov": {}}
    print(f"\n{'metric':13s}" + "".join(f"{v:>11s}" for v in VARIANTS)
          + f"{'kin':>9}{'net(med)':>10}   real>shuffled (Wilcoxon)")
    for mk, mlab in METRICS:
        meds = {v: float(np.nanmedian(np.concatenate([V[v][m][mk] for m in mice])))
                for v in VARIANTS}
        kin = float(np.median(np.concatenate([ref[m]["kin"][mk] for m in mice])))
        nets = float(np.median(np.concatenate([net[(m, t, s)][mk] for m in mice
                                               for t in ARCHS for s in SEEDS])))
        r = np.concatenate([V["real"][m][mk] for m in mice])
        s = np.concatenate([V["shuffled"][m][mk] for m in mice])
        ok = np.isfinite(r) & np.isfinite(s)
        wp = float(wilcoxon(r[ok] - s[ok]).pvalue)
        frac = float(np.mean(r[ok] > s[ok]))
        res["levels"][mk] = {**meds, "kin": kin, "nets": nets}
        res["real_vs_shuffled"][mk] = {"frac_real_gt_shuf": frac, "wilcoxon_p": wp}
        print(f"{mlab:13s}" + "".join(f"{meds[v]:>11.3g}" for v in VARIANTS)
              + f"{kin:>9.3g}{nets:>10.3g}   {frac:.0%} of reaches, p={wp:.2g}")

    print(f"\nCOVARIATION (within mouse, per reach): Z vs kinematics, and median Z "
          f"over 80 trained networks [n sig]")
    print(f"{'metric':13s}" + "".join(f"{v:>22s}" for v in VARIANTS))
    for mk, mlab in METRICS:
        row = []
        for v in VARIANTS:
            x = {m: V[v][m][mk] for m in mice}
            zk = within_Z(x, {m: np.asarray(ref[m]["kin"][mk]) for m in mice}, mice)
            zn = np.array([within_Z(x, {m: net[(m, t, s)][mk] for m in mice}, mice)
                           for t in ARCHS for s in SEEDS])
            res["cov"][f"{v}|{mk}"] = {"Z_kin": zk, "Z_nets": zn.tolist()}
            row.append(f"{zk:+6.2f} | {np.median(zn):+5.2f} [{int((np.abs(zn) > 1.96).sum()):2d}]")
        print(f"{mlab:13s}" + "".join(f"{c:>22s}" for c in row))
    json.dump(res, OUT.open("w"), indent=1)
    print(f"\nwrote {OUT.name}")


if __name__ == "__main__":
    main()
