"""
success_vs_fail.py
==================
Is tangling different on successful vs failed reaches? Delay 50, v2-filtered
reaches, within each mouse (M97 has no successes, so it only enters the
pooled description).

For each mouse, tangling of the success-average and the failure-average is
compared at EQUAL reach counts (n = min of the two groups, 300 random draws of
n reaches from each group) so that noise in the average can't make the smaller
group look more tangled. Null: shuffle success/failure labels within the mouse
(500 permutations), same equal-n procedure. Same test on kinematics, muscles
and trained/untrained networks (5 seeds) to see whether any M1 difference is
just a movement difference.

Also: reach-fail vs grasp-fail (M56, M271 have enough of both), reach timing
per group, three tangling variants.

Output: success_vs_fail.json, figures_mouse_ephys/success_vs_fail.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python success_vs_fail.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from m1_alignment_fix import REACHES_RAW, FPS                          # noqa: E402
from tangling_robust import tangling                                   # noqa: E402
from tangling_compare import rangenorm                                 # noqa: E402
from within_mouse_split import SEEDS                                   # noqa: E402
from delay50_corr_scatter import ARCH                                  # noqa: E402

N_DRAW, N_PERM = 300, 500
VARIANTS = [(6, 0.1, "median", "raw"), (6, 0.1, "p90", "raw"), (6, 0.1, "median", "soft")]
OUT = HERE / "success_vs_fail.json"
FIG = HERE / "figures_mouse_ephys"
rng = np.random.default_rng(11)
G2K = {int(REACHES_RAW["index"][k]): k for k in REACHES_RAW["index"]}


def meta(g, col):
    return REACHES_RAW[col][G2K[g]]


def norm(name, v):
    if name == "M1":
        return (lambda A: A) if v[3] == "raw" else (lambda A: rangenorm(A, 5.0))
    return rangenorm


def logT(R, idx, name, v):
    return np.log(tangling(norm(name, v)(R[idx].mean(0)), v[0], v[1], v[2]))


def matched_diff(R, a, b, name, v, n, draws):
    """mean over draws of logT(n from b) - logT(n from a)."""
    return float(np.mean([logT(R, rng.choice(b, n, replace=False), name, v)
                          - logT(R, rng.choice(a, n, replace=False), name, v) for _ in range(draws)]))


def test(R, lab, name, v, n_perm=N_PERM):
    """lab: bool array, True = failure. Returns observed diff (fail - success), perm p."""
    a, b = np.where(~lab)[0], np.where(lab)[0]
    n = min(len(a), len(b))
    obs = matched_diff(R, a, b, name, v, n, N_DRAW)
    null = []
    for _ in range(n_perm):
        p = rng.permutation(lab)
        null.append(matched_diff(R, np.where(~p)[0], np.where(p)[0], name, v, n, 20))
    null = np.array(null)
    return dict(diff=obs, p=float((np.sum(np.abs(null) >= abs(obs)) + 1) / (len(null) + 1)),
                null_sd=float(null.std()), n=int(n))


def main():
    D = pickle.load(open(HERE / "within_mouse_split_cache.pkl", "rb"))
    mice, gids, S = D["mice"], D["gids"], D["sys"]
    beh = {m: np.array([str(meta(g, "behaviors")) for g in gids[m]]) for m in mice}
    res = {"variants": [list(v) for v in VARIANTS], "mice": {}}
    nets = [f"{tag}|{tr}" for tag, _, _ in ARCH for tr in ("trained", "untrained")]
    for m in mice:
        b = beh[m]
        fail = b != "success"
        r = {"counts": {k: int(np.sum(b == k)) for k in np.unique(b)},
             "onset_to_end_ms": {k: float(np.median([(meta(g, "reachEnd") - meta(g, "reachInit")) / FPS * 1000
                                                     for g, x in zip(gids[m], b) if x == k])) for k in np.unique(b)},
             "onset_to_max_ms": {k: float(np.median([(meta(g, "reachMax") - meta(g, "reachInit")) / FPS * 1000
                                                     for g, x in zip(gids[m], b) if x == k])) for k in np.unique(b)}}
        # descriptive full-group tangling (unequal n)
        v0 = VARIANTS[0]
        r["T_success_all"] = float(np.exp(logT(S["M1"][m], np.where(~fail)[0], "M1", v0))) if (~fail).sum() >= 2 else None
        r["T_fail_all"] = float(np.exp(logT(S["M1"][m], np.where(fail)[0], "M1", v0)))
        r["T_all"] = float(np.exp(logT(S["M1"][m], np.arange(len(b)), "M1", v0)))
        if (~fail).sum() >= 3 and fail.sum() >= 3:
            r["succ_vs_fail"] = {}
            for v in VARIANTS:
                key = "|".join(map(str, v))
                t = {"M1": test(S["M1"][m], fail, "M1", v),
                     "kinematics": test(S["kinematics"][m], fail, "kinematics", v, 200),
                     "muscles": test(S["muscles"][m], fail, "muscles", v, 200)}
                if v == VARIANTS[0]:
                    for nm in nets:
                        n = int(min(fail.sum(), (~fail).sum()))
                        t[nm] = [matched_diff(S[f"{nm}|{s}"][m], np.where(~fail)[0], np.where(fail)[0], nm, v, n, 60)
                                 for s in SEEDS]
                r["succ_vs_fail"][key] = t
        rf, gf = b == "reach_fail", b == "grasp_fail"
        if rf.sum() >= 6 and gf.sum() >= 6:
            sel = np.where(rf | gf)[0]
            r["reach_vs_grasp_fail"] = {"M1": test(S["M1"][m][sel], rf[sel], "M1", v0),
                                        "kinematics": test(S["kinematics"][m][sel], rf[sel], "kinematics", v0, 200)}
        res["mice"][m] = r
        print(f"M{m} done", flush=True)
    json.dump(res, OUT.open("w"), indent=1)
    report(res)
    figure(res)


def report(res):
    v0 = "|".join(map(str, VARIANTS[0]))
    print("\nlog-tangling difference, FAILURE minus SUCCESS, equal-n (positive = failures more tangled)")
    for key in ["|".join(map(str, v)) for v in VARIANTS]:
        print(f"\n variant {key}")
        print(f"   {'mouse':6s}{'n/grp':>6}{'M1':>8}{'p':>7}{'kin':>8}{'p':>7}{'musc':>8}{'p':>7}")
        for m, r in res["mice"].items():
            if "succ_vs_fail" not in r:
                continue
            t = r["succ_vs_fail"][key]
            print(f"   M{m:5s}{t['M1']['n']:6d}" + "".join(f"{t[k]['diff']:+8.2f}{t[k]['p']:7.3f}"
                                                         for k in ("M1", "kinematics", "muscles")))
    print("\n networks (default variant), mean over 5 seeds of fail - success")
    for m, r in res["mice"].items():
        if "succ_vs_fail" in r:
            t = r["succ_vs_fail"][v0]
            print(f"   M{m:5s}" + "".join(f"  {k.replace('|trained', '').replace('|untrained', ' un')}"
                                       f" {np.mean(t[k]):+.2f}" for k in t if isinstance(t[k], list)))
    print("\n timing / full-group tangling")
    for m, r in res["mice"].items():
        print(f"   M{m:5s}{r['counts']}  end {r['onset_to_end_ms']}  T succ {r['T_success_all']} fail {r['T_fail_all']:.3f}")
        if "reach_vs_grasp_fail" in r:
            q = r["reach_vs_grasp_fail"]
            print(f"        reach_fail - grasp_fail: M1 {q['M1']['diff']:+.2f} p {q['M1']['p']:.3f}  "
                  f"kin {q['kinematics']['diff']:+.2f} p {q['kinematics']['p']:.3f}")


def figure(res):
    v0 = "|".join(map(str, VARIANTS[0]))
    ms = [m for m, r in res["mice"].items() if "succ_vs_fail" in r]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw=dict(width_ratios=[1.1, 1.3, 1]))
    # panel 1: M1 diff per mouse per variant with null band
    ax = axes[0]
    cols = ["k", "#d1660d", "#2b8cbe"]
    for j, (v, c) in enumerate(zip(VARIANTS, cols)):
        key = "|".join(map(str, v))
        for i, m in enumerate(ms):
            t = res["mice"][m]["succ_vs_fail"][key]["M1"]
            x = i + (j - 1) * .22
            ax.errorbar(x, t["diff"], yerr=1.96 * t["null_sd"], fmt="o", color=c, ms=6, capsize=3,
                        label=f"{v[2]}, M1 {v[3]}" if i == 0 else None)
            if t["p"] < .05:
                ax.text(x, t["diff"] + 1.96 * t["null_sd"] + .03, "*", ha="center", fontsize=13)
    ax.axhline(0, color="#888", lw=1)
    ax.set_xticks(range(len(ms)))
    ax.set_xticklabels([f"M{m}\nn={res['mice'][m]['succ_vs_fail'][v0]['M1']['n']}/grp" for m in ms])
    ax.set_ylabel("log tangling: failure − success")
    ax.set_title("M1 (bars = 95% label-shuffle null)", loc="left", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False)
    # panel 2: M1 vs kinematics / muscles / nets at default
    ax = axes[1]
    keys = [("M1", "M1", "k"), ("kinematics", "kin", "#777"), ("muscles", "musc", "#bbb")] + \
           [(f"{tag}|trained", lab, col) for tag, lab, col in ARCH]
    w = .8 / len(keys)
    for i, m in enumerate(ms):
        t = res["mice"][m]["succ_vs_fail"][v0]
        for j, (k, lab, col) in enumerate(keys):
            x = i - .4 + w * (j + .5)
            vals = t[k] if isinstance(t[k], list) else [t[k]["diff"]]
            ax.bar(x, np.mean(vals), w, color=col, label=lab if i == 0 else None)
            if len(vals) > 1:
                ax.scatter([x] * len(vals), vals, color="k", s=5, zorder=5)
            un = f"{k.split('|')[0]}|untrained"
            if isinstance(t[k], list):
                ax.plot([x - w / 2, x + w / 2], [np.mean(t[un])] * 2, color="r", lw=1.5,
                        label="untrained twin" if (i == 0 and j == 3) else None)
    ax.axhline(0, color="#888", lw=1)
    ax.set_xticks(range(len(ms)))
    ax.set_xticklabels([f"M{m}" for m in ms])
    ax.set_ylabel("log tangling: failure − success")
    ax.set_title("Same split in movement and networks (trained bars, red = untrained)", loc="left", fontsize=10)
    ax.legend(fontsize=7, frameon=False, ncol=3)
    # panel 3: full-group tangling per mouse (unequal n)
    ax = axes[2]
    allm = list(res["mice"])
    for i, m in enumerate(allm):
        r = res["mice"][m]
        if r["T_success_all"]:
            ax.plot(i - .12, r["T_success_all"], "o", color="#1b7837", label="success" if i == 0 else None)
        ax.plot(i + .12, r["T_fail_all"], "s", color="#c51b7d", label="failure" if i == 0 else None)
        ax.plot(i, r["T_all"], "_", color="k", ms=14, label="all kept" if i == 0 else None)
        ns = r["counts"].get("success", 0)
        ax.text(i, ax.get_ylim()[0] if False else 0, f"{ns}/{sum(r['counts'].values()) - ns}", ha="center",
                va="bottom", fontsize=7.5, color="#555")
    ax.set_xticks(range(len(allm)))
    ax.set_xticklabels([f"M{m}" for m in allm])
    ax.set_ylim(bottom=0)
    ax.set_ylabel("M1 tangling (median Q)")
    ax.set_title("Group averages, unequal n (text = n success/fail)", loc="left", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=.2)
    fig.suptitle("Delay 50, v2 reaches: is tangling different on failed vs successful reaches?", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"success_vs_fail.{ext}", dpi=140, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
