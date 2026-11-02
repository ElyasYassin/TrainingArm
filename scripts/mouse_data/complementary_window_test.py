"""
complementary_window_test.py
============================
The control M1_ALIGNMENT_REPORT.md section 7 names and never ran.

That report fixed the window mismatch by moving M1 *out* to the model's fixed
[onset, onset + 1/3 s]. That interval is the OpenSim solve window, not the reach:
for 39% of reaches it ends before the reach does, and for the median reach it
includes ~80 ms of post-reach stillness. This script closes the question from the
other side -- trim the MODEL down to [onset, onset + reach_dur], so the true
reach is on both sides.

Feasible only for reaches shorter than the model window (61% of them), which is
why it is a complement rather than a replacement.

Key fact that makes it cheap: ONSET == reachInit (m1_alignment_fix._onset_ephys),
so M1 in traj_by_mouse.pkl -- binned over [reachInit, reachEnd] -- is ALREADY
[onset, onset + reach_dur]. Only the model side needs touching: its 50 samples
span 1/3 s, so keep the leading reach_dur/(1/3) fraction and resample back to 50.

Three conditions, identical reach sets, so each contrast isolates one thing:
    model-window   M1 on [onset, onset+1/3 s]   models untouched   (aligned)
    mismatched     M1 on [onset, onset+dur]     models untouched   (the old bug)
    matched        M1 on [onset, onset+dur]     models trimmed     (this test)

Run:  cd scripts/mouse_data && conda run -n myosuite python complementary_window_test.py
"""
from __future__ import annotations

import json
import pickle
import sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_rotation_corr import TIMES, MIN_REACHES                        # noqa: E402
from metric_correlation_report_qc import (                               # noqa: E402
    METRICS, SCHEMES, SYSTEMS, _analyse, corr, scheme_points,
)
from reach_quality import keep_gids                                      # noqa: E402
from rotation_m1_rebuilt import FPS, raw as REACHES_RAW                  # noqa: E402

MODEL_WIN = 50.0 / FPS            # 0.333333 s
T = len(TIMES)                    # 50
MIN_SRC_SAMPLES = 10              # don't stretch fewer than this back up to 50
MODELS = ("rnn", "mlp")
OUT = HERE / "complementary_window_test.json"


def reach_durations():
    out = {}
    for k in REACHES_RAW["index"]:
        gid = int(REACHES_RAW["index"][k])
        out[gid] = (float(REACHES_RAW["reachEnd"][k])
                    - float(REACHES_RAW["reachInit"][k])) / FPS
    return out


def trim(traj, dur):
    """Keep the leading dur/(1/3) of a 50-sample model trajectory, restretch to 50."""
    frac = dur / MODEL_WIN
    src = frac * (T - 1)
    grid = np.linspace(0.0, src, T)
    base = np.arange(T)
    return np.stack([np.interp(grid, base, traj[:, j])
                     for j in range(traj.shape[1])], axis=1)


def sign_p(w, n):
    return min(1.0, 2 * sum(comb(n, i) for i in range(w, n + 1)) / 2 ** n)


def main():
    DUR = reach_durations()
    keep = set(keep_gids())
    true_w = pickle.load(open(HERE / "traj_by_mouse.pkl", "rb"))
    algn_w = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))

    # ---- eligible reaches: short enough to trim the model to ---------------
    elig = {}
    n_all = n_ok = 0
    for m in true_w:
        for g in true_w[m]:
            n_all += 1
            d = DUR.get(g)
            if d is None or d > MODEL_WIN:
                continue
            if d / MODEL_WIN * (T - 1) < MIN_SRC_SAMPLES:
                continue
            elig.setdefault(m, []).append(g)
            n_ok += 1
    print(f"eligible reaches: {n_ok}/{n_all} "
          f"({100*n_ok/n_all:.0f}%) shorter than {MODEL_WIN:.3f}s "
          f"and >= {MIN_SRC_SAMPLES} source samples")
    for m in sorted(elig, key=int):
        gk = [g for g in elig[m] if g in keep]
        print(f"   M{m}: {len(elig[m]):3d} eligible, {len(gk):3d} also good-reach")

    # ---- build the three trajectory sets over the SAME reaches -------------
    matched, mismatched, modelwin = {}, {}, {}
    for m, gids in elig.items():
        for store, src, do_trim in ((mismatched, true_w, False),
                                    (matched, true_w, True),
                                    (modelwin, algn_w, False)):
            store.setdefault(m, {})
        for g in gids:
            mismatched[m][g] = true_w[m][g]
            modelwin[m][g] = algn_w[m][g]
            rec = {"m1_new": true_w[m][g]["m1_new"]}
            for s in MODELS:
                rec[s] = trim(np.asarray(true_w[m][g][s], float), DUR[g])
            matched[m][g] = rec

    CONDS = [("model-window", modelwin), ("mismatched", mismatched),
             ("matched", matched)]
    results = {}

    for variant, want_keep in (("all", False), ("keep", True)):
        for cname, traj in CONDS:
            rows = []
            for m in sorted(elig, key=int):
                gids = [g for g in elig[m] if not want_keep or g in keep]
                if len(gids) < MIN_REACHES:
                    continue
                vals, _ = _analyse(traj, m, gids)
                if vals is None:
                    continue
                rows.append({"mouse": m, "n_reaches": len(gids), "vals": vals})
            results[f"{variant}|{cname}"] = rows
            print(f"\n[{variant} / {cname}] {len(rows)} mice")

    # ---- 1. tangling ordering ---------------------------------------------
    print(f"\n{'='*76}\n1. Is M1 less tangled than the policies?\n{'='*76}")
    for variant, _ in (("all", 0), ("keep", 0)):
        for cname, _ in CONDS:
            rows = results[f"{variant}|{cname}"]
            n = len(rows)
            if not n:
                continue
            line = f"  {variant:5s} {cname:13s} (n={n})"
            for s in MODELS:
                w = sum(1 for r in rows
                        if r["vals"]["tangling"]["m1_new"] < r["vals"]["tangling"][s])
                med = float(np.median([r["vals"]["tangling"][s]
                                       / r["vals"]["tangling"]["m1_new"] for r in rows]))
                line += f"   M1<{s.upper()} {w}/{n} ({med:5.1f}x, p={sign_p(w, n):.4f})"
            print(line)

    # ---- 2. M271's tangling rank ------------------------------------------
    print(f"\n{'='*76}\n2. M271 tangling rank (1 = most tangled)\n{'='*76}")
    for variant in ("all", "keep"):
        for cname, _ in CONDS:
            rows = results[f"{variant}|{cname}"]
            if not any(r["mouse"] == "271" for r in rows):
                continue
            rk = {}
            for s in ("m1_new",) + MODELS:
                order = sorted(rows, key=lambda r: -r["vals"]["tangling"][s])
                rk[s] = [r["mouse"] for r in order].index("271") + 1
            print(f"  {variant:5s} {cname:13s}  M1 {rk['m1_new']}/{len(rows)}   "
                  f"RNN {rk['rnn']}/{len(rows)}   MLP {rk['mlp']}/{len(rows)}")

    # ---- 3. M1<->model correlations ---------------------------------------
    print(f"\n{'='*76}\n3. M1<->model correlations (per-mouse schemes only)\n{'='*76}")
    summary = []
    for variant in ("all", "keep"):
        for cname, _ in CONDS:
            rows = results[f"{variant}|{cname}"]
            if len(rows) < 3:
                continue
            sig = tot = 0
            hits = []
            for scheme in [s for s in SCHEMES if not s.startswith("chunks")]:
                for mkey, mlab in METRICS:
                    pts = scheme_points(scheme, rows, {}, mkey)
                    if len(pts) < 3:
                        continue
                    for s in MODELS:
                        res, *_ = corr(pts, mkey, s, "m1_new")
                        if res is None:
                            continue
                        tot += 1
                        if res["p"] < 0.05:
                            sig += 1
                            hits.append(f"{scheme}/{mlab}/{s.upper()} "
                                        f"r={res['r']:+.2f} p={res['p']:.3f}")
            print(f"  {variant:5s} {cname:13s}: {sig}/{tot} significant"
                  + ("   " + "; ".join(hits) if hits else ""))
            summary.append({"variant": variant, "condition": cname,
                            "sig": sig, "total": tot, "hits": hits})

    json.dump({"rows": {k: v for k, v in results.items()}, "summary": summary},
              open(OUT, "w"), indent=1)
    print(f"\nWrote {OUT.name}")


if __name__ == "__main__":
    main()
