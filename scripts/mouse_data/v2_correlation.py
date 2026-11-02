"""
v2_correlation.py
=================
Redo the M1-vs-model correlation on the v2 networks (full-sequence training,
proper test split), because the hidden states are the measured quantity and
better-trained weights change every model-side number.

There is a specific reason to expect a change: under windowed training the GRU's
hidden state late in a reach came from a sequence length it had never seen, so
the back half of every trajectory the metrics read was partly untrained drift.
Fixing that should reduce model-side measurement noise.

Two tests, both run on v1 and v2 so the comparison is like-for-like:

  simple    one point per mouse, the 8 mice, per-system best-8 selection as in
            the original pipeline
  matched   the same reaches for every system, N_DRAW random draws, which is
            the version that showed the v1 correlations swing across almost the
            whole range of possible values

Outputs:
    traj_v2.pkl            hidden states from the v2 checkpoints
    v2_correlation.json

Run:  cd scripts/mouse_data && conda run -n myosuite python v2_correlation.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_common import (                                   # noqa: E402
    MuscleRNN, MuscleMLP, MuscleGRULinear, MusclePureRNN, DEVICE,
    load_reaches_by_mouse, neural_mice,
)
from arch_rotation_corr import resample, TIMES              # noqa: E402
from reach_quality import keep_gids                         # noqa: E402
from rotation_metrics import analyse_data                   # noqa: E402

MODELS = [("rnn", MuscleRNN, "RNN"), ("gru_linear", MuscleGRULinear, "GRUlin"),
          ("pure_rnn", MusclePureRNN, "pureRNN"), ("mlp", MuscleMLP, "MLP")]
METRICS = [("eigscore", "Complex-eig"), ("antisym", "Antisymmetry"),
           ("r2_skew", "R2_skew"), ("tangling", "Tangling"),
           ("circ", "Circulation")]
N_COND, N_DRAW, SEED = 8, 10, 0
OUT = HERE / "v2_correlation.json"


def build_v2():
    cache = HERE / "traj_v2.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    by_mouse = load_reaches_by_mouse(keep_mice=neural_mice())
    any_r = next(iter(next(iter(by_mouse.values())).values()))
    in_sz, out_sz = any_r[0].shape[1], any_r[1].shape[1]
    nets = {}
    for tag, cls, _ in MODELS:
        m = cls(in_sz, out_sz).to(DEVICE)
        m.load_state_dict(torch.load(HERE / f"arch_{tag}_v2.pt",
                                     map_location=DEVICE, weights_only=True))
        m.eval()
        nets[tag] = m
    traj = {}
    for mouse, d in by_mouse.items():
        for gid, v in d.items():
            xt = torch.from_numpy(
                scaler.transform(v[0]).astype(np.float32)).unsqueeze(0).to(DEVICE)
            traj.setdefault(mouse, {})[gid] = {
                tag: resample(nets[tag].hidden_states(xt).cpu().numpy())
                for tag, _, _ in MODELS}
    pickle.dump(traj, cache.open("wb"))
    print(f"wrote traj_v2.pkl ({sum(len(v) for v in traj.values())} reaches)")
    return traj


def metrics_for(src_by_sys, gids):
    out = {}
    for sysk, src in src_by_sys.items():
        r = analyse_data({i: src[g][sysk] for i, g in enumerate(gids)}, TIMES)
        if r is None:
            return None
        out[sysk] = {mk: float(r[mk]) for mk, _ in METRICS}
    return out


def main():
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))   # M1 + v1
    v1 = pickle.load(open(HERE / "traj_variants.pkl", "rb"))           # v1 extras
    v2 = build_v2()
    keep = set(keep_gids())
    pool = {}
    for m in al:
        g = [x for x in sorted(al[m]) if x in keep and x in v2.get(m, {})]
        if len(g) >= 3:
            pool[m] = g
    mice = sorted(pool, key=int)
    print(f"{len(mice)} mice: " + ", ".join(f"M{m}({len(pool[m])})" for m in mice))

    def src_map(gen):
        """system -> the dict holding that system's trajectories."""
        if gen == "v2":
            return {"m1_new": al, **{t: v2 for t, _, _ in MODELS}}
        return {"m1_new": al, "rnn": al, "mlp": al,
                "gru_linear": v1, "pure_rnn": v1}

    res = {}

    # ---- 1. simple: per-system selection, one point per mouse --------------
    print(f"\n{'='*74}\n1. simple correlation (per-system best-8, as originally run)"
          f"\n{'='*74}")
    print(f"  {'metric':14s}{'model':9s}{'v1 r':>9}{'p':>8}   {'v2 r':>9}{'p':>8}")
    for gen in ("v1", "v2"):
        sm = src_map(gen)
        vals = {}
        for m in mice:
            got = metrics_for({s: sm[s][m] for s in sm}, pool[m])
            if got:
                vals[m] = got
        res[f"simple|{gen}"] = vals
    for mk, mlab in METRICS:
        for tag, _, slab in MODELS:
            line = f"  {mlab:14s}{slab:9s}"
            for gen in ("v1", "v2"):
                vals = res[f"simple|{gen}"]
                ms = [m for m in mice if m in vals]
                x = np.array([vals[m][tag][mk] for m in ms])
                y = np.array([vals[m]["m1_new"][mk] for m in ms])
                r, p = pearsonr(x, y)
                line += f"{r:+9.2f}{p:8.3f}" + ("*" if p < 0.05 else " ") + "  "
            print(line)
        print()

    # ---- 2. matched reaches, N_DRAW draws ---------------------------------
    print(f"{'='*74}\n2. matched reaches — same trials for every system, "
          f"{N_DRAW} draws\n{'='*74}")
    print(f"  {'metric':14s}{'model':9s}"
          f"{'v1 median r':>13}{'v1 range':>17}{'v2 median r':>13}{'v2 range':>17}")
    draws = {}
    for gen in ("v1", "v2"):
        sm = src_map(gen)
        rng = np.random.default_rng(SEED)
        out = []
        for _ in range(N_DRAW):
            vals = {}
            for m in mice:
                g = pool[m]
                take = (list(rng.choice(g, size=N_COND, replace=False))
                        if len(g) > N_COND else list(g))
                got = metrics_for({s: sm[s][m] for s in sm}, take)
                if got:
                    vals[m] = got
            out.append(vals)
        draws[gen] = out

    summary = {}
    for mk, mlab in METRICS:
        for tag, _, slab in MODELS:
            line = f"  {mlab:14s}{slab:9s}"
            for gen in ("v1", "v2"):
                rs = []
                for vals in draws[gen]:
                    ms = [m for m in mice if m in vals]
                    x = np.array([vals[m][tag][mk] for m in ms])
                    y = np.array([vals[m]["m1_new"][mk] for m in ms])
                    rs.append(pearsonr(x, y)[0])
                line += f"{np.median(rs):+13.2f}  [{min(rs):+.2f},{max(rs):+.2f}]"
                summary[f"{mlab}|{slab}|{gen}"] = {
                    "median_r": float(np.median(rs)),
                    "min_r": float(min(rs)), "max_r": float(max(rs))}
            print(line)
        print()

    json.dump({"matched": summary}, open(OUT, "w"), indent=1)
    print(f"Wrote {OUT.name}")


if __name__ == "__main__":
    main()
