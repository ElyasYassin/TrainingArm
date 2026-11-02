"""
rotation_m1_subsets.py
======================
Does taking best/worst mice "reduce noise" for the model<->M1 RGR / R²_skew /
R²_full correlation? Tests three selection schemes and a leave-one-out stability
check, to separate genuine noise reduction from circular extreme-picking.

Schemes (per metric):
  - all8                 : all 8 mice
  - quality best4/worst4 : ranked by data quality (n_reaches) -- LEGITIMATE
                           noise reduction (does not condition on the metric)
  - extreme best2/worst2 : ranked by the M1 metric itself, top2+bottom2 (n=4) --
                           CIRCULAR: conditions on the variable being correlated
  - LOO                  : drop each mouse in turn from all8; report the r range
                           (wide range => one-mouse-driven => not robust)

M1 = reach-windowed (150 fps), z-scored. Per-mouse metrics via analyse_data.

Run in the myosuite env:
    cd scripts/mouse_data && python rotation_m1_subsets.py
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

from arch_common import load_reaches_by_mouse, neural_mice, DEVICE
from arch_rotation_corr import load_models, resample, TIMES
from rotation_metrics import analyse_data
from rotation_m1_rebuilt import m1_reach, _zscore, spikes_by_mouse

HERE = Path(__file__).parent
EPS = 1e-6
QUANTS = [("r2_skew", "R²_skew"), ("r2_full", "R²_full"), ("rgr", "RGR")]


def with_rgr(met):
    if met is None:
        return None
    sk, fl = met.get("r2_skew", np.nan), met.get("r2_full", np.nan)
    met = dict(met); met["rgr"] = sk / fl if (np.isfinite(fl) and fl > EPS) else np.nan
    return met


def pear(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return np.nan, np.nan, int(ok.sum())
    r, p = pearsonr(x[ok], y[ok])
    return r, p, int(ok.sum())


def main():
    mice = neural_mice()
    by_mouse = load_reaches_by_mouse(keep_mice=mice)
    any_reach = next(iter(next(iter(by_mouse.values())).values()))
    in_sz, out_sz = any_reach[0].shape[1], any_reach[1].shape[1]
    with open(HERE / "arch_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    models = load_models(in_sz, out_sz)

    # per-mouse metrics (reach-windowed M1, RNN, MLP)
    mids, n_reach = [], {}
    M = {"m1": {}, "rnn": {}, "mlp": {}}
    for m in sorted(by_mouse, key=int):
        seq = []
        for gid in sorted(by_mouse[m]):
            Mm = m1_reach(m, gid)
            if Mm is None:
                continue
            X = by_mouse[m][gid][0]
            xt = torch.from_numpy(scaler.transform(X).astype(np.float32)).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                rnn_h = resample(models["rnn"].hidden_states(xt).cpu().numpy())
                mlp_h = resample(models["mlp"].hidden_states(xt).cpu().numpy())
            seq.append({"m1": _zscore(resample(Mm)), "rnn": rnn_h, "mlp": mlp_h})
        if len(seq) < 3:
            continue
        mids.append(m); n_reach[m] = len(seq)
        for sig in ("m1", "rnn", "mlp"):
            M[sig][m] = with_rgr(analyse_data({i: g[sig] for i, g in enumerate(seq)}, TIMES))
    print(f"Mice: {mids}")
    print(f"n_reaches: {n_reach}\n")

    def arr(sig, key, keep):
        return np.array([M[sig][m][key] for m in keep], float)

    quality = sorted(mids, key=lambda m: n_reach[m], reverse=True)
    qbest4, qworst4 = quality[:4], quality[-4:]
    print(f"data-quality rank (by n_reaches): {quality}")
    print(f"  best4={qbest4}  worst4={qworst4}\n")

    for arch in ("rnn", "mlp"):
        print(f"{'='*72}\n{arch.upper()} hidden  vs  reach-windowed M1\n{'='*72}")
        for key, label in QUANTS:
            print(f"\n  --- {label} ---")
            # all 8
            r, p, n = pear(arr(arch, key, mids), arr("m1", key, mids))
            print(f"    all{n:<2}                r={r:+.2f} p={p:.3f}")
            # quality subsets
            for name, keep in (("quality-best4", qbest4), ("quality-worst4", qworst4)):
                r, p, n = pear(arr(arch, key, keep), arr("m1", key, keep))
                print(f"    {name:<16} (n={n}) r={r:+.2f} p={p:.3f}   mice={sorted(keep,key=int)}")
            # extreme best2/worst2 by the M1 metric itself (circular)
            order = sorted(mids, key=lambda m: M["m1"][m][key]
                           if np.isfinite(M["m1"][m][key]) else -1e9)
            extreme = order[:2] + order[-2:]
            xr, mr = arr(arch, key, extreme), arr("m1", key, extreme)
            r, p, n = pear(xr, mr)
            print(f"    extreme b2/w2    (n={n}) r={r:+.2f} p={p:.3f}   "
                  f"mice={extreme}  [CIRCULAR: ranked on M1 {label}]")
            # which mouse drives the extreme set? LOO within the 4
            drives = []
            for d in range(len(extreme)):
                idx = [i for i in range(len(extreme)) if i != d]
                rr, _, _ = pear(xr[idx], mr[idx])
                drives.append(f"-{extreme[d]}:{rr:+.2f}")
            print(f"      LOO within extreme set: {'  '.join(drives)}")
            # LOO on all-8: how much does r swing dropping one mouse?
            rs = []
            for d in mids:
                keep = [m for m in mids if m != d]
                rr, _, _ = pear(arr(arch, key, keep), arr("m1", key, keep))
                rs.append((d, rr))
            rs_v = [v for _, v in rs if np.isfinite(v)]
            worst = max(rs, key=lambda t: abs(t[1] - np.mean(rs_v)) if np.isfinite(t[1]) else -1)
            print(f"    LOO all8: r in [{min(rs_v):+.2f}, {max(rs_v):+.2f}]  "
                  f"(drop {worst[0]} -> r={worst[1]:+.2f})")

    # ── sample-size confound check ───────────────────────────────────────────
    nr = np.array([n_reach[m] for m in mids], float)
    nn = np.array([len(spikes_by_mouse[m]) for m in mids], float)
    print(f"\n{'='*72}\nCONFOUND: does each metric track n_reaches / n_neurons?\n{'='*72}")
    print(f"n_neurons: {{ {', '.join(f'{m}:{int(len(spikes_by_mouse[m]))}' for m in mids)} }}")
    print(f"\n  {'signal':<5} {'quantity':<9} {'r vs n_reach':>13} {'r vs n_neuron':>14}")
    for sig in ("m1", "rnn", "mlp"):
        for key, label in QUANTS:
            v = arr(sig, key, mids)
            r_nr = pear(v, nr)[0]; r_nn = pear(v, nn)[0]
            print(f"  {sig:<5} {label:<9} {r_nr:>13.2f} {r_nn:>14.2f}")


if __name__ == "__main__":
    main()
