"""
m1_fit_summary.py
=================
Statistics for m1_fit_models.py. Contrasts are fixed here BEFORE the full run
was looked at; every one is reported, Holm-corrected within each mode.

Per mouse, a cell's score = mean over folds of the seed-averaged held-out d_bps
(bits/spike above the smoothed average-reach baseline). A contrast A - B is
computed per mouse on those scores.

Contrasts (D = each feedback delay 25 / 50 / 100 ms; d0 is an upper bound only)
    static        mlp|none|pre       - baseline        pre-onset state, held static
    autonomous    gru|none|pre       - mlp|none|pre     dynamics from the start state
    fb_memless_D  mlp|dD|pre         - mlp|none|pre     feedback, no memory, beyond state
    fb_dyn_D      gru|dD|pre         - gru|none|pre     feedback beyond autonomous dynamics
    recur_D       gru|dD|pre         - mlp|dD|pre       recurrence given the feedback
    fb_alone_D    mlp|dD|shared      - baseline         feedback with no pre-onset state
    specific_fb   gru|d50|pre        - gru|d50shuf|pre  THIS reach's feedback vs another's
    specific_mlp  mlp|d50|pre        - mlp|d50shuf|pre

Tests, per contrast
    across mice   one-sample Wilcoxon signed-rank on the per-mouse values
                  (n = 6-7; with n = 7 the smallest two-sided p is 0.016), plus
                  the count of mice > 0
    within mouse  across the 5 folds (seed-averaged): one-sample t, reported
                  descriptively (folds share training data, so not independent)
Spike-shuffle floor: the same contrasts on the spike-time-shuffled data
(m1_fit_models_permouse_spkshuf.json); a real DYNAMICS effect must exceed it.

Run:    python m1_fit_summary.py
Output: m1_fit_summary.json, figures_mouse_ephys/m1_fit_summary.{png,svg}
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon, ttest_1samp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
FIG = HERE / "figures_mouse_ephys"; FIG.mkdir(exist_ok=True)
MODES = ["permouse", "pooled", "permouse_spkshuf"]


def contrasts():
    c = {"static": ("mlp|none|pre", "baseline"),
         "autonomous": ("gru|none|pre", "mlp|none|pre")}
    for d in ("d25", "d50", "d100"):
        c[f"fb_memless_{d}"] = (f"mlp|{d}|pre", "mlp|none|pre")
        c[f"fb_dyn_{d}"] = (f"gru|{d}|pre", "gru|none|pre")
        c[f"recur_{d}"] = (f"gru|{d}|pre", f"mlp|{d}|pre")
        c[f"fb_alone_{d}"] = (f"mlp|{d}|shared", "baseline")
    c["specific_fb"] = ("gru|d50|pre", "gru|d50shuf|pre")
    c["specific_mlp"] = ("mlp|d50|pre", "mlp|d50shuf|pre")
    return c


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    idx = np.argsort(p[ok])
    q = p[ok][idx] * (ok.sum() - np.arange(ok.sum()))
    q = np.minimum(1, np.maximum.accumulate(q))
    tmp = np.empty_like(q); tmp[idx] = q
    out[ok] = tmp
    return out


def scores(rows):
    """{mouse: {cell: (mean over folds of seed-mean, [per-fold values])}}"""
    acc = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        acc[r["mouse"]][r["cell"]][r["fold"]].append(r["d_bps"])
    out = {}
    for m, cs in acc.items():
        out[m] = {}
        for c, fl in cs.items():
            per_fold = [float(np.mean(v)) for _, v in sorted(fl.items())]
            out[m][c] = (float(np.mean(per_fold)), per_fold)
    return out


def summarise(rows):
    S = scores(rows)
    res = {}
    for name, (a, b) in contrasts().items():
        mice = [m for m in S if a in S[m] and b in S[m]]
        if not mice:
            continue
        per = {m: S[m][a][0] - S[m][b][0] for m in mice}
        within = {}
        for m in mice:
            fa, fb = S[m][a][1], S[m][b][1]
            dif = np.array(fa) - np.array(fb)
            within[m] = float(ttest_1samp(dif, 0).pvalue) if len(dif) > 2 else None
        v = np.array(list(per.values()))
        p = float(wilcoxon(v).pvalue) if len(v) >= 5 and np.any(v != 0) else np.nan
        res[name] = dict(a=a, b=b, per_mouse=per, within_p=within, median=float(np.median(v)),
                         n_pos=int((v > 0).sum()), n=len(v), p=p)
    names = list(res)
    for n, q in zip(names, holm([res[n]["p"] for n in names])):
        res[n]["p_holm"] = float(q)
    return res, S


def figure(allres):
    modes = [m for m in MODES if m in allres]
    names = [n for n in contrasts() if any(n in allres[m] for m in modes)]
    fig, axes = plt.subplots(1, len(modes), figsize=(5.5 * len(modes), 0.38 * len(names) + 1.5),
                             sharey=True, squeeze=False)
    for ax, mode in zip(axes[0], modes):
        res = allres[mode]
        for i, n in enumerate(names):
            if n not in res:
                continue
            v = np.array(list(res[n]["per_mouse"].values()))
            ax.scatter(v, np.full(len(v), i) + np.random.default_rng(i).uniform(-.15, .15, len(v)),
                       s=14, color="#888", zorder=2)
            sig = res[n]["p_holm"] < .05
            ax.plot(np.median(v), i, "D", color="#c0392b" if sig else "#222", ms=7, zorder=3)
        ax.axvline(0, color="k", lw=.8)
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(mode); ax.set_xlabel("Δ bits/spike (per mouse; ◆ median, red = Holm p<.05)")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"m1_fit_summary.{ext}", dpi=150)


def main():
    allres = {}
    for mode in MODES:
        f = HERE / f"m1_fit_models_{mode}.json"
        if not f.exists():
            print(f"(missing {f.name})")
            continue
        res, S = summarise(json.load(open(f))["rows"])
        allres[mode] = res
        print(f"\n=== {mode}  ({len(S)} mice)")
        print(f"{'contrast':<16}{'median':>9}{'>0':>6}{'p':>8}{'p_holm':>8}   per mouse")
        for n, r in res.items():
            pm = " ".join(f"{m}:{v:+.3f}" for m, v in r["per_mouse"].items())
            print(f"{n:<16}{r['median']:+9.4f}{r['n_pos']:>3}/{r['n']:<2}"
                  f"{r['p']:8.3f}{r['p_holm']:8.3f}   {pm}")
    if allres:
        json.dump(allres, open(HERE / "m1_fit_summary.json", "w"), indent=1)
        figure(allres)
        print("\nwrote m1_fit_summary.json, figures_mouse_ephys/m1_fit_summary.{png,svg}")


if __name__ == "__main__":
    main()
