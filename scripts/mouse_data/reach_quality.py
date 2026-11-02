"""
reach_quality.py
================
Loader for the manual per-reach quality screen.

Every source keys on the same two things:
    index    global reach id (same id as df_reaches.json["index"] and the
             {gid} in SimulationResults/*/muscle_solution_{gid}.sto)
    useData  1 = reach is good and should be analysed, 0 = drop it

There are two versions of the screen, both covering the same 409 reaches:

  **v2** (default, `reachQuality_v2.csv`) -- adds Mazen's second-pass review of
  the M271 block. Mazen re-reviewed 52 of M271's 53 rejected reaches and
  rescued 29 of them; his call overrides where labeled, blank keeps v1. M271
  goes 62 -> 90 keep, the other seven mice are untouched, total 185 -> 213 of
  409 (52%). Built by `build_reach_quality_v2.py`, which also keeps the
  provenance columns `useData_v1` and `mazen_review`.

  **v1** (`reachQuality.xlsx`) -- the original single-pass screen, 185 keep of
  409. Kept for reproducing the pre-2026-08-16 results.

Notes on the v1 sheet (verified 2026-07-29, still true of the v2 raw export):
  * 524 data rows but only 409 unique indices -- it was assembled from two
    overlapping passes. All 115 duplicated indices AGREE on useData, so
    de-duplication is lossless.
  * All 409 indices exist in df_reaches.json, and they are exactly the 409
    reaches of the 8 sim mice used by the rotation report.
  * useData is NOT a restatement of the `behaviors` outcome label -- keep-rate
    is roughly flat across success / grasp_fail / reach_fail / retrieval_fail.

The xlsx is parsed with the stdlib (zipfile + ElementTree) so the myosuite env
does not need openpyxl.
"""
from __future__ import annotations

import csv
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
XLSX = Path(__file__).parent / "reachQuality.xlsx"
CSV_V2 = Path(__file__).parent / "reachQuality_v2.csv"


def _cell_ref(ref: str) -> tuple[int, int]:
    """'B7' -> (row_idx, col_idx), both 0-based."""
    m = re.match(r"([A-Z]+)(\d+)", ref)
    col = 0
    for ch in m.group(1):
        col = col * 26 + (ord(ch) - 64)
    return int(m.group(2)) - 1, col - 1


def _read_grid(path: Path) -> dict[tuple[int, int], str]:
    z = zipfile.ZipFile(path)
    try:
        ss = ET.fromstring(z.read("xl/sharedStrings.xml"))
        shared = ["".join(t.text or "" for t in si.iter(NS + "t")) for si in ss.iter(NS + "si")]
    except KeyError:
        shared = []

    grid: dict[tuple[int, int], str] = {}
    for c in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(NS + "c"):
        ri, ci = _cell_ref(c.get("r"))
        t, v = c.get("t"), c.find(NS + "v")
        if t == "inlineStr":
            el = c.find(NS + "is")
            grid[(ri, ci)] = "".join(x.text or "" for x in el.iter(NS + "t")) if el is not None else ""
        elif v is None:
            continue
        elif t == "s":
            grid[(ri, ci)] = shared[int(v.text)]
        else:
            grid[(ri, ci)] = v.text
    return grid


def load_quality_v1(path: Path = XLSX) -> dict[int, int]:
    """Return {gid: useData} from the original xlsx, duplicates collapsed."""
    grid = _read_grid(path)
    header = {grid.get((0, c), "").strip().lower(): c for c in (0, 1)}
    if "index" not in header or "usedata" not in header:
        raise ValueError(f"unexpected header in {path.name}: {grid.get((0,0))!r}, {grid.get((0,1))!r}")
    ic, uc = header["index"], header["usedata"]

    out: dict[int, int] = {}
    nrows = max(r for r, _ in grid) + 1
    for r in range(1, nrows):
        raw_i, raw_u = grid.get((r, ic)), grid.get((r, uc))
        if raw_i is None or raw_u is None:
            continue
        gid, use = int(float(raw_i)), int(float(raw_u))
        if gid in out and out[gid] != use:
            raise ValueError(f"conflicting useData for reach {gid}: {out[gid]} vs {use}")
        out[gid] = use
    return out


def load_quality_v2(path: Path = CSV_V2) -> dict[int, int]:
    """Return {gid: useData} from the merged v2 csv (Mazen review applied)."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or "index" not in rows[0] or "useData" not in rows[0]:
        raise ValueError(f"unexpected header in {path.name}: {list(rows[0]) if rows else []}")
    return {int(r["index"]): int(r["useData"]) for r in rows}


def load_quality(version: str = "v2") -> dict[int, int]:
    """
    {gid: useData} for the requested screen.

    version: "v2" (default -- original screen with Mazen's M271 re-review
             applied, 213 keep) or "v1" (original xlsx only, 185 keep).
    """
    if version == "v2":
        return load_quality_v2()
    if version == "v1":
        return load_quality_v1()
    raise ValueError(f"unknown quality version {version!r}; expected 'v1' or 'v2'")


# Mice dropped from every analysis (2026-10-11): M159 keeps only 3 reaches,
# too few for a per-mouse estimate (see m159_subsample_test.py).
EXCLUDE_MICE = {"159"}


def keep_gids(version: str = "v2", exclude: bool = True) -> set[int]:
    """Global reach ids flagged useData == 1, minus reaches of EXCLUDE_MICE
    (exclude=False keeps them, e.g. to match networks trained on them)."""
    from arch_common import load_idx_to_mouse
    i2m = load_idx_to_mouse()
    return {g for g, u in load_quality(version).items()
            if u == 1 and not (exclude and str(i2m.get(g)) in EXCLUDE_MICE)}


def filter_by_mouse(by_mouse: dict, keep: set[int] | None = None) -> dict:
    """
    Filter a {mouse: {gid: ...}} mapping down to the good reaches.
    Mice left with zero reaches are dropped; callers still enforce MIN_REACHES.
    """
    keep = keep_gids() if keep is None else keep
    out = {}
    for m, d in by_mouse.items():
        sub = {g: v for g, v in d.items() if g in keep}
        if sub:
            out[m] = sub
    return out


if __name__ == "__main__":
    for v in ("v1", "v2"):
        q = load_quality(v)
        n_keep = sum(q.values())
        print(f"{v}: {len(q)} reaches   keep={n_keep}   drop={len(q)-n_keep}   "
              f"({100*n_keep/len(q):.1f}% keep)")
