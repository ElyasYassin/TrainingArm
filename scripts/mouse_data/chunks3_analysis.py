"""
chunks3_analysis.py
===================
The full analysis on chunks3 -- the only scheme where every point is measured
the same way and all 8 mice are present.

Why chunks3. analyse_data sets nj = (min(4, D, len-1)//2)*2, so a 3-reach block
always gets nj = 2. In per-mouse, M159 (3 reaches) got nj = 2 while the other
seven mice got nj = 4, so they were not comparable. And M159 contributes 0
blocks to chunks8 and chunks5, M164 contributes 0 to chunks8 -- both schemes
silently dropped mice.

Costs: 3 reaches per block means noisy estimates and attenuated correlations,
and M271 still supplies 30 of 69 blocks (43%), so the within-mouse control is
still required.

Per metric and system:
    raw       r across all 69 blocks
    within    r after removing each mouse's mean from both sides
    perm p    null from permuting M1 values WITHIN mouse (mouse structure kept)
    partial   r(M1, NET | M1_full, NET_full), i.e. beyond linear fittability

Outputs:
    chunks3_analysis.json
    figures_mouse_ephys/report_chunks3_scatter.png / .svg

Run:  cd scripts/mouse_data && python chunks3_analysis.py
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, ttest_1samp, t as tdist

OUTD = Path("figures_mouse_ephys"); OUTD.mkdir(exist_ok=True)
SEEDS = json.load(open("arch_seeds.json"))["seeds"]
ARCH = [("gru_linear", "GRU + linear", "#4fa3d1"),
        ("pure_rnn", "vanilla RNN", "#8c6bb1"),
        ("mlp", "feedforward", "#d1660d")]
SIG = [("feedback", "sensory input", "#6f7883"),
       ("muscle", "muscle activity", "#aab1b9")]
METRICS = [("r2_skew", "R2_skew"), ("tangling", "Tangling"),
           ("circ", "Circulation")]
GREY = "#9aa2ab"
NPERM = 2000

rows = pickle.load(open("chunks3_points.pkl", "rb"))
mouse = [r["mouse"] for r in rows]
rng = np.random.default_rng(0)
print(f"{len(rows)} blocks, {len(set(mouse))} mice")


def centre(v):
    v = np.asarray(v, float).copy()
    for g in set(mouse):
        idx = [i for i, m in enumerate(mouse) if m == g]
        if len(idx) >= 2:
            v[idx] -= v[idx].mean()
        else:
            v[idx] = np.nan
    return v


def partial(x, y, covars):
    Z = np.column_stack([np.ones(len(x))] + list(covars))
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def analyse(x, y, xf=None, yf=None):
    x, y = np.asarray(x, float), np.asarray(y, float)
    g = np.isfinite(x) & np.isfinite(y)
    out = {"raw": float(pearsonr(x[g], y[g])[0])}
    xc, yc = centre(x), centre(y)
    ok = np.isfinite(xc) & np.isfinite(yc)
    out["within"] = float(pearsonr(xc[ok], yc[ok])[0])
    idx_by = {m: [i for i, q in enumerate(mouse) if q == m] for m in set(mouse)}
    null = np.empty(NPERM)
    for p in range(NPERM):
        yp = y.copy()
        for m, idx in idx_by.items():
            if len(idx) >= 2:
                yp[idx] = y[rng.permutation(idx)]
        null[p] = pearsonr(x, yp)[0]
    out["perm_p"] = float((np.abs(null) >= abs(out["raw"])).mean())
    if xf is not None:
        out["partial"] = partial(x, y, [np.asarray(xf, float),
                                        np.asarray(yf, float)])
    return out


res = {}
for mk, ml in METRICS:
    y = np.array([r["vals"]["m1"][mk] for r in rows])
    yf = np.array([r["vals"]["m1"]["r2_full"] for r in rows])
    for tag, lab, _ in ARCH:
        per = []
        for s in SEEDS:
            k = f"{tag}|{s}"
            per.append(analyse([r["vals"][k][mk] for r in rows], y,
                               [r["vals"][k]["r2_full"] for r in rows], yf))
        agg = {f: float(np.nanmean([d[f] for d in per]))
               for f in ("raw", "within", "perm_p", "partial")}
        for f in ("raw", "within", "partial"):
            v = np.array([d[f] for d in per], float)
            v = v[np.isfinite(v)]
            agg["p_" + f] = float(ttest_1samp(v, 0.0)[1])
            agg["pos_" + f] = int((v > 0).sum())
            agg["n_" + f] = int(v.size)
        agg["frac_perm_sig"] = float(np.mean([d["perm_p"] < 0.05 for d in per]))
        res[ml + "|" + lab] = agg
    for key, lab, _ in SIG:
        a = analyse([r["vals"][key][mk] for r in rows], y,
                    [r["vals"][key]["r2_full"] for r in rows], yf)
        n = len(rows)
        z, se = np.arctanh(np.clip(a["raw"], -0.999, 0.999)), 1 / np.sqrt(n - 3)
        a["lo"], a["hi"] = float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))
        df = n - 2
        tt = abs(a["raw"]) * np.sqrt(df) / np.sqrt(max(1 - a["raw"] ** 2, 1e-12))
        a["p_raw"] = float(2 * (1 - tdist.cdf(tt, df)))
        res[ml + "|" + lab] = a

print("\n" + "=" * 104)
print("chunks3: 69 blocks of 3 reaches, all 8 mice, uniform nj=2")
print("=" * 104)
hdr = ("  {:13s}{:17s}{:>8}{:>8}{:>9}{:>8}{:>9}{:>9}{:>8}"
       .format("metric", "system", "raw", "p", "within", "p", "perm p",
               "partial", "p"))
print(hdr)
for mk, ml in METRICS:
    for _, lab, _ in ARCH:
        a = res[ml + "|" + lab]
        print("  {:13s}{:17s}{:+8.3f}{:8.4f}{:+9.3f}{:8.4f}{:9.3f}{:+9.3f}{:8.4f}"
              .format(ml, lab, a["raw"], a["p_raw"], a["within"], a["p_within"],
                      a["perm_p"], a["partial"], a["p_partial"]))
    for _, lab, _ in SIG:
        a = res[ml + "|" + lab]
        print("  {:13s}{:17s}{:+8.3f}{:8.4f}{:+9.3f}{:8s}{:9.3f}{:+9.3f}"
              .format(ml, lab, a["raw"], a["p_raw"], a["within"], "",
                      a["perm_p"], a["partial"]))
    print()

json.dump(res, open("chunks3_analysis.json", "w"), indent=1)
print("Wrote chunks3_analysis.json")

# ---------------------------------------------------------------- figure ---
COLS = [(k, l, c) for k, l, c in SIG] + [(t, l, c) for t, l, c in ARCH]
NET = {t for t, _, _ in ARCH}
mice_sorted = sorted(set(mouse), key=int)
cmap = {m: plt.cm.tab10(i % 10) for i, m in enumerate(mice_sorted)}

fig, axs = plt.subplots(len(METRICS), len(COLS),
                        figsize=(3.35 * len(COLS), 3.15 * len(METRICS)),
                        squeeze=False)
for i, (mk, ml) in enumerate(METRICS):
    y = np.array([r["vals"]["m1"][mk] for r in rows])
    for j, (key, lab, col) in enumerate(COLS):
        ax = axs[i][j]
        if key in NET:
            rr = {s: pearsonr(np.array([r["vals"][key + "|" + str(s)][mk]
                                        for r in rows]), y)[0] for s in SEEDS}
            pick = min(rr, key=lambda s: abs(rr[s] - np.median(list(rr.values()))))
            x = np.array([r["vals"][key + "|" + str(pick)][mk] for r in rows])
            sub = "seed {} (median of 20)".format(pick)
        else:
            x = np.array([r["vals"][key][mk] for r in rows])
            sub = "single series"
        for m in mice_sorted:
            idx = [q for q, mm in enumerate(mouse) if mm == m]
            ax.scatter(x[idx], y[idx], s=26, color=cmap[m], alpha=.85,
                       edgecolor="white", linewidth=.4, zorder=3,
                       label=("M" + m) if (i == 0 and j == 0) else None)
        r_, p_ = pearsonr(x, y)
        b1, b0 = np.polyfit(x, y, 1)
        xr = np.linspace(x.min(), x.max(), 40)
        ax.plot(xr, b1 * xr + b0, "-",
                color="#3a4149" if p_ < 0.05 else GREY, lw=1.8, zorder=4)
        ax.set_title("r = {:+.2f}   p = {:.3g}".format(r_, p_), fontsize=9,
                     loc="left", color="#1b1f24" if p_ < 0.05 else "#6b737d")
        ax.grid(alpha=.2); ax.set_axisbelow(True); ax.tick_params(labelsize=7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if j == 0:
            ax.set_ylabel("M1 " + ml, fontsize=10)
        if i == 0:
            ax.annotate(lab, (0.5, 1.22), xycoords="axes fraction",
                        ha="center", fontsize=10, fontweight="bold")
        if i == len(METRICS) - 1:
            ax.set_xlabel(sub, fontsize=7.5, color="#6b737d")
fig.legend(loc="lower center", bbox_to_anchor=(0.5, -0.045), ncol=8,
           frameon=False, fontsize=9, title="colour = mouse")
fig.suptitle("chunks3: raw signals and hidden states against M1\n"
             "69 blocks of 3 reaches, all 8 mice, uniform nj=2; "
             "M271 supplies 30 of the 69 blocks", fontsize=12.5, y=1.03)
fig.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(OUTD / ("report_chunks3_scatter." + ext),
                dpi=155 if ext == "png" else None, bbox_inches="tight")
    print("Saved report_chunks3_scatter." + ext)
