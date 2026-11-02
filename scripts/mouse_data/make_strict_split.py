"""
make_strict_split.py
====================
Restrict network training to the reach-quality CSV (reachQuality_v2.csv).

Until 2026-10-15 every network was trained on the arch_train_v2.json split,
which covers all 409 simulated reaches -- including the 196 the manual screen
rejects -- and was only *evaluated* on kept reaches. This rewrites the split
and the input scaler so training sees kept reaches only:

    split   the old seed-42 split filtered to reach_quality.keep_gids()
            (useData == 1, M159 excluded as everywhere else); every kept
            reach stays in the part (train/val/test) it was already in
    scaler  StandardScaler refit on the kept TRAIN reaches only, exactly as
            arch_train_v2.py fits it

The legacy split / scaler / per-architecture results are kept inside the
json ("split_legacy_all409", "results_legacy_all409") and the legacy files
are backed up in legacy_all409/ before this is run.

Run:  cd scripts/mouse_data && conda run -n myosuite python make_strict_split.py
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

from arch_common import load_reaches_by_mouse, neural_mice, load_idx_to_mouse
from reach_quality import keep_gids

HERE = Path(__file__).parent
SPLIT = HERE / "arch_train_v2.json"
SCALER = HERE / "arch_scaler_v2.pkl"


def main():
    meta = json.load(open(SPLIT))
    if meta.get("strict"):
        raise SystemExit("arch_train_v2.json is already the strict split")
    keep = keep_gids("v2")
    i2m = load_idx_to_mouse()
    legacy = meta["split"]
    split = {k: [g for g in v if g in keep] for k, v in legacy.items()}

    by_mouse = load_reaches_by_mouse(keep_mice=neural_mice())
    look = {g: v for d in by_mouse.values() for g, v in d.items()}
    missing = sorted(g for g in keep if g not in look)
    unsplit = sorted(g for g in keep if g in look and not any(g in v for v in split.values()))
    if unsplit:
        raise SystemExit(f"kept reaches absent from the legacy split: {unsplit}")

    scaler = StandardScaler().fit(np.concatenate([look[g][0] for g in split["train"]], axis=0))

    for k, v in split.items():
        per = {}
        for g in v:
            per[str(i2m[g])] = per.get(str(i2m[g]), 0) + 1
        print(f"{k:5s} {len(legacy[k]):3d} -> {len(v):3d}   per mouse {dict(sorted(per.items(), key=lambda x: int(x[0])))}")
    print(f"kept reaches without simulation output: {missing}")

    meta["split_legacy_all409"] = legacy
    meta["results_legacy_all409"] = meta.pop("results", {})
    meta["split"] = split
    meta["strict"] = {"source": "reachQuality_v2.csv via reach_quality.keep_gids('v2')",
                      "excluded_mice": ["159"], "date": "2026-10-15"}
    json.dump(meta, open(SPLIT, "w"), indent=1)
    pickle.dump(scaler, open(SCALER, "wb"))
    print(f"wrote {SPLIT.name} and {SCALER.name}")


if __name__ == "__main__":
    main()
