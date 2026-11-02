"""
session_mouse_map.py
====================
Derives the session-folder <-> mouse correspondence, which is nowhere stated in
the data itself. `IndividualData/` and `SimulationResults/` are keyed by session
DATE; `df_reaches.json` / `df_neural.json` / `reachQuality.xlsx` are keyed by
mouse ID and global reach id. This joins them.

The join is via the {gid} in `SimulationResults/kinematics_{date}/*_{gid}.sto`,
which is the `index` column of df_reaches.json (see DATA_README.md).

Note: `IndividualData/{date}/` uses LOCAL 0-based reach indices, not global ids.
Local i corresponds to the i-th global id in sorted order for that session.

Writes:
    session_mouse_map.csv        one row per session folder
    reach_qc_mouse_{M}.csv       per-reach QC table (with `--mouse M`)

Run:  cd scripts/mouse_data && python session_mouse_map.py [--mouse 271]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import Counter
from pathlib import Path

from reach_quality import load_quality

HERE = Path(__file__).parent


def session_gids() -> dict[str, list[int]]:
    """{session_date: sorted global reach ids} from SimulationResults filenames."""
    out = {}
    for d in sorted((HERE / "SimulationResults").glob("kinematics_*")):
        gids = set()
        for f in os.listdir(d):
            m = re.search(r"_(\d+)\.(csv|sto)$", f)
            if m:
                gids.add(int(m.group(1)))
        out[d.name.split("_")[-1]] = sorted(gids)
    return out


def reach_table() -> dict[int, dict]:
    """{global reach id: {mouse, behaviors, end_category}} from df_reaches.json."""
    df = json.load(open(HERE / "df_reaches.json"))
    return {
        int(df["index"][k]): {
            "mouse": str(df["mouse"][k]),
            "behaviors": df["behaviors"][k],
            "end_category": df["end_category"][k],
        }
        for k in df["index"]
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mouse", help="also dump the per-reach QC table for this mouse")
    args = ap.parse_args()

    sessions, reaches, qc = session_gids(), reach_table(), load_quality()

    rows = []
    for date, gids in sessions.items():
        mice = Counter(reaches[g]["mouse"] for g in gids if g in reaches)
        for mouse, n in sorted(mice.items(), key=lambda kv: -kv[1]):
            mg = [g for g in gids if reaches.get(g, {}).get("mouse") == mouse]
            rows.append({
                "session": date,
                "mouse": mouse,
                "n_reaches": n,
                "gid_min": min(mg),
                "gid_max": max(mg),
                "n_keep": sum(1 for g in mg if qc.get(g) == 1),
                "n_drop": sum(1 for g in mg if qc.get(g) == 0),
                "n_unscored": sum(1 for g in mg if g not in qc),
            })

    with open(HERE / "session_mouse_map.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print("  ".join(f"{k}={v}" for k, v in r.items()))

    # 20221010 and 20230913 hold byte-identical gid sets -- one is a copy.
    seen = {}
    for date, gids in sessions.items():
        seen.setdefault(tuple(gids), []).append(date)
    for dates in seen.values():
        if len(dates) > 1:
            print(f"\nWARNING: identical reach-id sets in {dates} -- duplicated session")

    if args.mouse:
        mg = sorted(g for g, r in reaches.items() if r["mouse"] == args.mouse
                    and any(g in gids for gids in sessions.values()))
        date = next(d for d, gids in sessions.items() if mg[0] in gids)
        local = {g: i for i, g in enumerate(sorted(mg))}
        out = HERE / f"reach_qc_mouse_{args.mouse}.csv"
        with open(out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["gid", "local_index", "session", "useData", "behaviors", "end_category"])
            for g in mg:
                w.writerow([g, local[g], date, qc.get(g, ""),
                            reaches[g]["behaviors"], reaches[g]["end_category"]])
        print(f"\nwrote {out.name}  ({len(mg)} reaches, session {date})")


if __name__ == "__main__":
    main()
