"""
build_reach_quality_v2.py
=========================
Builds `reachQuality_v2.csv` -- the current canonical per-reach quality screen --
from the raw two-reviewer export `reachQuality_v2_raw.csv`.

The raw export has three columns:
    index      global reach id
    useData    the original screen (identical to reachQuality.xlsx, verified)
    (third)    "MAZEN REVIEW" -- a second-pass re-review, present only on the
               M271 block (gids 2702-2818) and only on 60 of its 115 reaches

The header for the third column sits mid-sheet, on the row for gid 1218, as the
literal text "OPENSIM CREATOR MAZEN REVIEW" -- col2 is the OpenSim-Creator pass,
col3 is Mazen's review of it. Rows above 2702 have no third column at all.

Merge rule (chosen 2026-08-16): **Mazen overrides where labeled, blank keeps the
original.** Mazen re-reviewed 52 of the 53 rejected M271 reaches and only 8 of
the 62 accepted ones, so a blank means "not re-reviewed", not "agrees".

Effect: M271 goes 62 -> 90 keep of 115 (29 rescued, 2706 dropped); the other
seven mice are untouched. Overall 185 -> 213 keep of 409.

Run:  cd scripts/mouse_data && python build_reach_quality_v2.py
"""
from __future__ import annotations

import csv
from pathlib import Path

HERE = Path(__file__).parent
RAW = HERE / "reachQuality_v2_raw.csv"
OUT = HERE / "reachQuality_v2.csv"

M271_LO, M271_HI = 2702, 2818


def _flag(cell: str) -> int | None:
    """'TRUE'/'FALSE' -> 1/0; anything else (blank, header text) -> None."""
    s = cell.strip().upper()
    return 1 if s == "TRUE" else 0 if s == "FALSE" else None


def parse_raw(path: Path = RAW) -> dict[int, tuple[int, int | None]]:
    """{gid: (useData_v1, mazen_review_or_None)}, duplicates collapsed."""
    v1: dict[int, int] = {}
    mazen: dict[int, int] = {}
    with open(path, newline="") as fh:
        for row in csv.reader(fh):
            if not row or not row[0].strip().lstrip("-").isdigit():
                continue  # header rows, blank lines
            gid = int(row[0])

            a = _flag(row[1]) if len(row) > 1 else None
            if a is None:
                raise ValueError(f"reach {gid}: unreadable useData {row[1]!r}")
            if v1.setdefault(gid, a) != a:
                raise ValueError(f"conflicting useData for reach {gid}")

            b = _flag(row[2]) if len(row) > 2 else None
            if b is not None:
                if mazen.setdefault(gid, b) != b:
                    raise ValueError(f"conflicting MAZEN REVIEW for reach {gid}")

    return {g: (v1[g], mazen.get(g)) for g in sorted(v1)}


def merge(parsed: dict[int, tuple[int, int | None]]) -> dict[int, int]:
    """Mazen overrides where labeled; blank keeps the original screen."""
    return {g: (a if b is None else b) for g, (a, b) in parsed.items()}


def main() -> None:
    parsed = parse_raw()
    merged = merge(parsed)

    with open(OUT, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["index", "useData", "useData_v1", "mazen_review"])
        for gid in sorted(parsed):
            a, b = parsed[gid]
            w.writerow([gid, merged[gid], a, "" if b is None else b])

    blk = [g for g in parsed if M271_LO <= g <= M271_HI]
    rescued = sorted(g for g in blk if parsed[g][0] == 0 and parsed[g][1] == 1)
    dropped = sorted(g for g in blk if parsed[g][0] == 1 and parsed[g][1] == 0)

    print(f"wrote {OUT.name}: {len(merged)} reaches, "
          f"keep {sum(merged.values())} / drop {len(merged) - sum(merged.values())}")
    print(f"  was  keep {sum(a for a, _ in parsed.values())}")
    print(f"  M271 block ({len(blk)} reaches): "
          f"{sum(parsed[g][0] for g in blk)} -> {sum(merged[g] for g in blk)} keep")
    print(f"    rescued ({len(rescued)}): {rescued}")
    print(f"    dropped ({len(dropped)}): {dropped}")
    changed = [g for g in parsed if not (M271_LO <= g <= M271_HI) and merged[g] != parsed[g][0]]
    print(f"  non-M271 changes: {changed or 'none'}")


if __name__ == "__main__":
    main()
