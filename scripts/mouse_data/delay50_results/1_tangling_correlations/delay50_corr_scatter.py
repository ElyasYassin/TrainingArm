"""
delay50_corr_scatter.py
=======================
The report's per-seed correlation figures (report_figures_reaches.py layout),
for the delay-50 networks: GRU+MLP, GRU+lin, LSTM, vanilla RNN, MLP.

Values: the reach-averaged estimator of metrics_vs_untrained.py (one averaged
trajectory per mouse, metrics on it; tangling = Russo Q, 6 PCs) -- not the
per-reach estimator of the old figures, whose M1 values are spike noise
(m1-per-reach-metrics-are-spike-noise). 6 mice (>= 8 v2 reaches; M159 and
M164 excluded). Other architectures from metrics_vs_untrained_vals.pkl; LSTM
computed here the same way (lstm_compare.run_net averages).

  grid    one figure per metric x architecture: 20 panels, one per seed,
          x = network's value, y = M1's value, one dot per mouse, Pearson r
  strip   one figure per metric: every seed's r by architecture, trained
          (filled) and untrained (open), mean and 95% CI

Output: delay50_corr_scatter.json,
        figures_mouse_ephys/delay50_seeds_{metric}_{arch}.png, delay50_seed_strip_{metric}.png
Run:    cd scripts/mouse_data && conda run -n myosuite python delay50_corr_scatter.py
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
from scipy.stats import pearsonr, wilcoxon, t as tdist

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from metrics_vs_untrained import metrics_of, SEEDS, UNTR                # noqa: E402

COND = "fb50only"
ARCH = [("rnn", "GRU+MLP", "#2b8cbe"), ("gru_linear", "GRU+lin", "#4fa3d1"),
        ("lstm", "LSTM", "#2ca25f"), ("pure_rnn", "vanilla RNN", "#8c6bb1"),
        ("mlp", "MLP", "#d1660d")]
METRICS = [("tangling", "Tangling"), ("r2_skew", "R2_skew"), ("eigscore", "Complex-eig"),
           ("antisym", "Antisymmetry"), ("circ", "Circulation")]
GREY = "#9aa2ab"
NCOL = 5
OUTD = HERE / "figures_mouse_ephys"
OUT = HERE / "delay50_corr_scatter.json"
LSTM_CACHE = HERE / "delay50_lstm_metrics.pkl"


def lstm_values(mice):
    if LSTM_CACHE.exists():
        return pickle.load(open(LSTM_CACHE, "rb"))
    from lstm_compare import load_data, run_net
    mice_, _, Xm, Mo = load_data()
    assert mice_ == mice
    out = {}
    for s in SEEDS:
        for trained in (True, False):
            avg, _ = run_net(COND, "lstm", s, trained, mice, Xm, Mo)
            out[(COND, "trained" if trained else "untrained", "lstm", s)] = \
                {m: metrics_of(avg[m]) for m in mice}
    pickle.dump(out, open(LSTM_CACHE, "wb"))
    return out


def main():
    V = pickle.load(open(HERE / "metrics_vs_untrained_vals.pkl", "rb"))
    mice = V["mice"]
    V["net"].update(lstm_values(mice))
    y_of = lambda mk: np.array([V["M1"][m][mk] for m in mice])                  # noqa: E731
    x_of = lambda tr, tag, s, mk: np.array([V["net"][(COND, tr, tag, s)][m][mk] for m in mice])  # noqa: E731
    res = {"mice": mice, "seeds": SEEDS, "r": {}}
    for mk, mlab in METRICS:
        y = y_of(mk)
        for tag, _, _ in ARCH:
            for tr in ("trained", "untrained"):
                t = tag if tr == "trained" else UNTR.get(tag, tag)
                rp = [pearsonr(x_of(tr, t, s, mk), y) for s in SEEDS]
                res["r"][f"{mk}|{tag}|{tr}"] = dict(r=[float(a) for a, _ in rp], p=[float(b) for _, b in rp])
        strip_figure(res, mk, mlab, len(mice))
        for tag, lab, col in ARCH:
            grid_figure(mice, y, lambda s: x_of("trained", tag, s, mk), mk, mlab, tag, lab, col)
    json.dump(res, OUT.open("w"), indent=1)
    report(res)


def grid_figure(mice, y, xf, mk, mlab, tag, lab, col):
    nrow = int(np.ceil(len(SEEDS) / NCOL))
    fig, axes = plt.subplots(nrow, NCOL, figsize=(3.6 * NCOL, 2.9 * nrow), squeeze=False)
    for i, s in enumerate(SEEDS):
        ax = axes[i // NCOL][i % NCOL]
        x = xf(s)
        r, p = pearsonr(x, y)
        sig = p < 0.05
        c = col if sig else GREY
        ax.scatter(x, y, s=34, color=c, alpha=.85, lw=0, zorder=3)
        for xi, yi, m in zip(x, y, mice):
            ax.annotate(f"M{m}", (xi, yi), fontsize=6.5, xytext=(0, 6),
                        textcoords="offset points", ha="center", color="#555")
        b, a = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 2)
        ax.plot(xs, a + b * xs, color=c, lw=1.6, zorder=4)
        ax.set_title(f"seed {s}   r={r:+.2f}  p={p:.3f}", fontsize=9,
                     color=c if sig else "#555", fontweight="bold" if sig else "normal")
        ax.tick_params(labelsize=6.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.18, ls="--")
    for r_ in range(nrow):
        axes[r_][0].set_ylabel(f"M1 {mlab}", fontsize=8)
    for c_ in range(NCOL):
        axes[nrow - 1][c_].set_xlabel(f"network {mlab}", fontsize=8)
    fig.suptitle(f"{mlab} — delay 50 {lab}: all 20 trained networks\n"
                 f"x = network's {mlab}, y = M1's {mlab}; each dot is one mouse "
                 f"(reach-averaged trajectory) · {len(mice)} mice", fontsize=12.5)
    plt.tight_layout()
    stem = f"delay50_seeds_{mk}_{tag}"
    for ext in ("png", "svg"):
        fig.savefig(OUTD / f"{stem}.{ext}", dpi=130, bbox_inches="tight")
    plt.close(fig)


def strip_figure(res, mk, mlab, nm):
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for i, (tag, lab, col) in enumerate(ARCH):
        for off, tr, filled in ((-.2, "untrained", False), (.2, "trained", True)):
            d = res["r"][f"{mk}|{tag}|{tr}"]
            rs, ps = np.array(d["r"]), np.array(d["p"])
            jit = np.linspace(-.1, .1, len(rs))
            ax.scatter(i + off + jit, rs, s=30, color=col if filled else "white", edgecolor=col,
                       lw=.9, alpha=.85, zorder=3)
            m, sd = rs.mean(), rs.std(ddof=1)
            h = tdist.ppf(0.975, rs.size - 1) * sd / np.sqrt(rs.size)
            ax.plot([i + off - .13, i + off + .13], [m, m], "-", color=col, lw=3, zorder=5)
            ax.plot([i + off] * 2, [m - h, m + h], "-", color=col, lw=1.6, zorder=4)
            if filled:
                ax.annotate(f"{m:+.2f}\n{int((rs > 0).sum())}/{rs.size} > 0\n{int((ps < .05).sum())}/{rs.size} sig",
                            (i + off, max(rs.max(), m + h)), textcoords="offset points", xytext=(0, 8),
                            ha="center", fontsize=8, color=col, fontweight="bold")
    ax.axhline(0, color="#3a4149", lw=1.2)
    ax.set_xticks(range(len(ARCH)))
    ax.set_xticklabels([l for _, l, _ in ARCH], fontsize=10)
    ax.set_ylim(-1.15, 1.45)
    ax.set_ylabel(f"r vs M1 across {nm} mice", fontsize=10)
    ax.set_title(f"{mlab} — delay 50: every network's correlation with M1 across mice\n"
                 "each dot is one seed (open = untrained, filled = trained); bar = mean, whisker = 95% CI", fontsize=11.5, loc="left")
    ax.grid(alpha=.22, axis="y")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUTD / f"delay50_seed_strip_{mk}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def report(res):
    print(f"Delay 50: Pearson r across {len(res['mice'])} mice, network vs M1, 20 seeds "
          "(mean r, seeds > 0, seeds p<.05; trained vs untrained r: Wilcoxon paired by seed)")
    for mk, mlab in METRICS:
        print(f"\n {mlab}")
        for tag, lab, _ in ARCH:
            a, b = res["r"][f"{mk}|{tag}|trained"], res["r"][f"{mk}|{tag}|untrained"]
            ra, rb = np.array(a["r"]), np.array(b["r"])
            print(f"   {lab:12s} trained r {ra.mean():+.2f} ({np.sum(ra > 0):2d}/20 >0, "
                  f"{np.sum(np.array(a['p']) < .05):2d} sig)   untrained {rb.mean():+.2f} "
                  f"({np.sum(np.array(b['p']) < .05):2d} sig)   tr vs untr p {wilcoxon(ra - rb).pvalue:.2f}")


if __name__ == "__main__":
    main()
