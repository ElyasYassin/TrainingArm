"""
build_signal_traj.py
====================
Extract two more populations per reach from the OpenSim solve, so muscle output
and sensory feedback can be run through the same rotation pipeline as M1 and the
policy hidden states.

    muscle     21 /forceset/*/activation      what the muscles did
    feedback   6 /jointset/*/value + 6 /speed joint angles and velocities

The 6 joint *reserve* actuators are excluded -- they are residual torques the
solver needs to close the dynamics, not a physiological signal.

Why no alignment work is needed: muscle_solution_{gid}.sto IS the OpenSim solve
over [onset, onset + 1/3 s], the model window, re-gridded onto a synthetic
0.527 s / ~89-sample axis. Resampling it to T=50 puts it on exactly the same
physical interval as traj_by_mouse_aligned.pkl's M1 and the hidden states.

Each channel is z-scored over time, matching how M1 is treated in
rotation_m1_rebuilt._zscore. That matters most for `feedback`, where angles
(radians) and speeds (rad/s) would otherwise be on incommensurable scales and
the speeds would dominate the PCA. NOTE: the RNN/MLP hidden states in
traj_by_mouse.pkl are NOT z-scored -- that inconsistency predates this script.

Outputs:
    traj_signals.pkl   {mouse: {gid: {"muscle": (50,21), "feedback": (50,12)}}}

Run:  cd scripts/mouse_data && conda run -n myosuite python build_signal_traj.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SIM = HERE / "SimulationResults"
OUT = HERE / "traj_signals.pkl"
T = 50
MICE8 = ["49", "56", "58", "59", "97", "159", "164", "271"]


def zscore(M):
    return (M - M.mean(0, keepdims=True)) / (M.std(0, keepdims=True) + 1e-10)


def resample(M, t=T):
    """Uniform resample along time to t samples."""
    n = M.shape[0]
    if n == t:
        return M.astype(float)
    src = np.linspace(0.0, n - 1, t)
    base = np.arange(n)
    return np.stack([np.interp(src, base, M[:, j]) for j in range(M.shape[1])],
                    axis=1)


def read_sto(path):
    """Return (column names, data array) from an OpenSim .sto file."""
    with open(path) as fh:
        lines = fh.read().splitlines()
    for i, ln in enumerate(lines):
        if ln.strip().lower() == "endheader":
            hdr = i + 1
            break
    else:
        raise ValueError(f"no endheader in {path.name}")
    cols = lines[hdr].split("\t")
    rows = [ln.split("\t") for ln in lines[hdr + 1:] if ln.strip()]
    return cols, np.array(rows, dtype=float)


def split_columns(cols):
    """Indices for the muscle and feedback blocks; reserves are dropped."""
    muscle, ang, spd = [], [], []
    for i, c in enumerate(cols):
        if "/forceset/" in c and c.endswith("/activation"):
            muscle.append(i)
        elif "/jointset/" in c and c.endswith("/value"):
            ang.append(i)
        elif "/jointset/" in c and c.endswith("/speed"):
            spd.append(i)
    return muscle, ang + spd


def main():
    df = json.load(open(HERE / "df_reaches.json"))
    mouse_of = {int(df["index"][k]): str(df["mouse"][k]) for k in df["index"]}

    # gid -> path, resolved once
    paths = {}
    for p in SIM.glob("*/muscle_solution_*.sto"):
        tag = p.stem.split("_")[-1]
        if tag.isdigit():
            paths[int(tag)] = p
    print(f"found {len(paths)} muscle_solution files")

    traj, shapes, skipped = {}, set(), 0
    for gid in sorted(paths):
        m = mouse_of.get(gid)
        if m not in MICE8:
            continue
        try:
            cols, data = read_sto(paths[gid])
        except Exception as e:
            print(f"  gid {gid}: {e}")
            skipped += 1
            continue
        mi, fi = split_columns(cols)
        if not mi or not fi:
            skipped += 1
            continue
        shapes.add((len(mi), len(fi), data.shape[0]))
        traj.setdefault(m, {})[gid] = {
            "muscle": zscore(resample(data[:, mi])),
            "feedback": zscore(resample(data[:, fi])),
        }

    print(f"channel/row shapes seen (muscle, feedback, rows): {sorted(shapes)}")
    if skipped:
        print(f"skipped {skipped} files")
    for m in MICE8:
        print(f"  M{m}: {len(traj.get(m, {}))} reaches")
    pickle.dump(traj, OUT.open("wb"))
    print(f"\nWrote {OUT.name} "
          f"({sum(len(v) for v in traj.values())} reaches, {len(traj)} mice)")


if __name__ == "__main__":
    main()
