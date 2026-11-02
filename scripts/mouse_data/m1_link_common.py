"""
m1_link_common.py
=================
Shared loader for the M1<->model *link* analyses (m1_link_encoding.py,
m1_link_phase.py, m1_link_rsa.py, m1_link_dists.py).

These analyses ask a different question from the rotation-metric correlations.
Those reduce each population to one number per mouse and correlate 8 numbers.
These keep the reach (n=185), the unit (n=1007 M1 units) or the reach-pair
(n up to 1891 per mouse) as the unit of analysis, so they are powered by the
data that actually exists.

Data
----
M1        traj_by_mouse_aligned.pkl   -- M1 windowed to [onset, onset + 1/3 s],
                                         the SAME physical span the model input
                                         covers (M1_ALIGNMENT_REPORT.md). Do not
                                         use traj_by_mouse.pkl here: its M1 window
                                         is the true reach, which is 0.3x-2x the
                                         model span per reach, and that artifact
                                         drove both the old positive and the old
                                         null results.
kin       traj_with_kin.pkl['kin']    -- the 18-dim OpenSim input the models see
rnn/mlp   identical in every cache (verified), so either file serves

All arrays are (50, D) per reach; M1 is z-scored per neuron within reach.

Reach set: useData == 1 (reachQuality.xlsx) by default -- the QC filter is the
default reach set for M1 analysis.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from reach_quality import load_quality

HERE = Path(__file__).parent
OUT = HERE / "figures_mouse_ephys"; OUT.mkdir(exist_ok=True)

SYSTEMS = ("rnn", "mlp")
MICE_ORDER = ["49", "56", "58", "59", "97", "164", "271"]   # M159 excluded (3 reaches)
# tab10, the mouse colours used by qc_labeled_figures.py / the reach-quality report
MCOL = {"49": "#1f77b4", "56": "#ff7f0e", "58": "#2ca02c", "59": "#d62728",
        "97": "#9467bd", "159": "#8c564b", "164": "#e377c2", "271": "#7f7f7f"}
C_M1, C_RNN, C_MLP = "#444444", "#1f77b4", "#ff7f0e"
C_SYS = {"m1": C_M1, "rnn": C_RNN, "mlp": C_MLP}


def load_linked(variant="keep", min_reaches=8, verbose=True):
    """
    {mouse: {"gids": [...], "m1": (R,50,U), "rnn": (R,50,128),
             "mlp": (R,50,128), "kin": (R,50,18)}}

    variant: "keep" (useData==1) or "all".
    Mice with fewer than min_reaches surviving reaches are dropped, and said so.
    """
    aligned = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    withkin = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    qc = load_quality()

    out, dropped = {}, []
    for m in MICE_ORDER:
        if m not in aligned:
            continue
        gids = sorted(g for g in aligned[m] if g in withkin[m])
        if variant == "keep":
            gids = [g for g in gids if qc.get(g) == 1]
        if len(gids) < min_reaches:
            dropped.append((m, len(gids)))
            continue
        out[m] = {
            "gids": gids,
            "m1": np.stack([np.asarray(aligned[m][g]["m1_new"], float) for g in gids]),
            "rnn": np.stack([np.asarray(aligned[m][g]["rnn"], float) for g in gids]),
            "mlp": np.stack([np.asarray(aligned[m][g]["mlp"], float) for g in gids]),
            "kin": np.stack([np.asarray(withkin[m][g]["kin"], float) for g in gids]),
        }
    if verbose:
        tot = sum(len(d["gids"]) for d in out.values())
        units = sum(d["m1"].shape[2] for d in out.values())
        print(f"[{variant}] {len(out)} mice, {tot} reaches, {units} M1 units "
              f"(min_reaches={min_reaches})")
        for m, n in dropped:
            print(f"   dropped M{m}: {n} reaches < {min_reaches}")
        for m in out:
            d = out[m]
            print(f"   M{m:<4} reaches={len(d['gids']):>3}  M1 units={d['m1'].shape[2]:>3}")
    return out


def flat(a):
    """(R,T,D) -> (R*T, D), reaches concatenated in order."""
    return a.reshape(-1, a.shape[-1])


def zscore_cols(X, mu=None, sd=None):
    if mu is None:
        mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    return (X - mu) / sd, mu, sd


def reach_groups(R, T):
    """Group label per sample row, for CV that splits by reach."""
    return np.repeat(np.arange(R), T)


def drop_dead_units(Y, tol=1e-9):
    """Columns with no variance carry no signal and make R2 undefined."""
    keep = Y.std(0) > tol
    return Y[:, keep], keep
