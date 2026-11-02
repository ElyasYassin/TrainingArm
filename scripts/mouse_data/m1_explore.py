"""
m1_explore.py
=============
What does the M1 data we compare against actually look like? Descriptive
characterisation of the 6 analysed mice (203 v2 reaches), no networks.

  inventory    units recorded / kept (>= 1 spike per reach in the model window),
               firing rates, spikes per unit per reach in the window
  behaviour    onset -> reachMax -> reachEnd timing, outcome (end_category),
               stim trials, session time of the kept reaches
  modulation   per unit, rate in the model window [onset, onset + 1/3 s] vs a
               pre-reach baseline [-0.6, -0.3] s (Wilcoxon over reaches)
  time course  trial-averaged rates -0.6 .. +0.9 s around onset: population
               rate, peak-time-sorted heatmap; where is the activity relative
               to the model window?
  reliability  per unit split-half r of the window PSTH; population trajectory
               split-half r vs number of reaches (Spearman-Brown), reaches
               needed for r = 0.9
  tangling     bootstrap (reaches resampled) CI per mouse vs between-mouse spread
  dimension    PCA variance of the averaged window trajectory, real vs spike shuffle
  drift        population rate vs reach order in the session

Output: m1_explore.json, figures_mouse_ephys/m1_explore_{timecourse,summary}.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python m1_explore.py
"""
from __future__ import annotations

import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import wilcoxon, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from m1_alignment_fix import ONSET, MODEL_WIN, REACHES_RAW, FPS        # noqa: E402
from rotation_m1_rebuilt import spikes_by_mouse, BIN                   # noqa: E402
from fixed_m1_compare import fast_resample                             # noqa: E402
from tangling_robust import tangling                                   # noqa: E402

PRE, POST = 0.6, 0.9
BASE = (-0.6, -0.3)
SIG = 2
N_BOOT, N_SPLIT = 200, 100
OUT = HERE / "m1_explore.json"
FIG = HERE / "figures_mouse_ephys"
rng = np.random.default_rng(5)
G2K = {int(REACHES_RAW["index"][k]): k for k in REACHES_RAW["index"]}


def meta(g, col):
    return REACHES_RAW[col][G2K[g]]


def binned(m, gids):
    """(n_reach, n_bins, n_units) counts on onset - PRE .. onset + POST."""
    units = spikes_by_mouse[str(m)]
    out = []
    for g in gids:
        e = np.arange(ONSET[g] - PRE, ONSET[g] + POST + BIN / 2, BIN)
        out.append(np.stack([np.histogram(sp, bins=e)[0] for sp in units], 1))
    return np.array(out, float)


def window_traj(C, units):
    """model-window rates (pad-smoothed), resampled to 50 points: (n, 50, U)."""
    a, b = int(round(PRE / BIN)), int(round((PRE + MODEL_WIN) / BIN))
    R = gaussian_filter1d(C[..., units] / BIN, SIG, axis=1)[:, a:b + 1]
    return np.stack([fast_resample(r) for r in R])


def pop_reliability(W, n):
    """split-half r of the averaged (time x unit) matrix, n reaches per half."""
    rs = []
    for _ in range(N_SPLIT):
        p = rng.permutation(len(W))
        A, B = W[p[:n]].mean(0), W[p[n:2 * n]].mean(0)
        A, B = A - A.mean(0), B - B.mean(0)
        rs.append(np.corrcoef(A.ravel(), B.ravel())[0, 1])
    return float(np.mean(rs))


def shuffle_win(C):
    out = np.zeros_like(C)
    for i in range(C.shape[0]):
        for u in range(C.shape[2]):
            n = int(C[i, :, u].sum())
            np.add.at(out[i, :, u], rng.integers(0, C.shape[1], n), 1)
    return out


def main():
    D = pickle.load(open(HERE / "within_mouse_split_cache.pkl", "rb"))
    mice, gids = D["mice"], D["gids"]
    res = {}
    TC = {}
    for m in mice:
        g = gids[m]
        C = binned(m, g)
        nb = C.shape[1]
        t = -PRE + BIN * (np.arange(nb) + .5)
        win = (t >= 0) & (t < MODEL_WIN)
        base = (t >= BASE[0]) & (t < BASE[1])
        spr = C[:, win].sum(1)                                   # spikes per reach per unit in window
        kept = np.where(spr.mean(0) >= 1.0)[0]
        r = {"n_reach": len(g), "n_units": C.shape[2], "n_kept": int(len(kept))}
        rate_win = spr / MODEL_WIN
        rate_base = C[:, base].sum(1) / (BASE[1] - BASE[0])
        r["rate_kept_median_hz"] = float(np.median(rate_win[:, kept].mean(0)))
        r["spikes_per_unit_reach_median"] = float(np.median(spr[:, kept].mean(0)))
        # behaviour
        r["onset_to_max_ms"] = [float((meta(x, "reachMax") - meta(x, "reachInit")) / FPS * 1000) for x in g]
        r["onset_to_end_ms"] = [float((meta(x, "reachEnd") - meta(x, "reachInit")) / FPS * 1000) for x in g]
        r["outcome"] = dict(Counter(str(meta(x, "end_category")) for x in g))
        r["behaviors"] = dict(Counter(str(meta(x, "behaviors")) for x in g))
        r["stim"] = dict(Counter(int(meta(x, "stim")) for x in g))
        r["session_time_s"] = [float(ONSET[x]) for x in g]
        # modulation (kept units)
        ps, up = [], []
        for u in kept:
            d = rate_win[:, u] - rate_base[:, u]
            ps.append(wilcoxon(d).pvalue if np.any(d != 0) else 1.0)
            up.append(np.mean(d) > 0)
        ps, up = np.array(ps), np.array(up)
        r["frac_modulated"] = float(np.mean(ps < .05))
        r["frac_up_of_modulated"] = float(np.mean(up[ps < .05])) if np.any(ps < .05) else float("nan")
        # time course (kept units)
        Rs = gaussian_filter1d(C[..., kept] / BIN, SIG, axis=1)
        avg = Rs.mean(0)
        pop = Rs.mean(2)                                         # (n, nb)
        z = (avg - avg[base].mean(0)) / (avg.std(0) + 1e-9)
        TC[m] = dict(t=t, pop_mean=pop.mean(0), pop_sem=pop.std(0) / np.sqrt(len(pop)), z=z,
                     tmax=np.median(r["onset_to_max_ms"]) / 1000, tend=np.median(r["onset_to_end_ms"]) / 1000)
        peak_t = t[np.argmax(np.abs(z), 0)]
        r["unit_peak_time_frac_in_window"] = float(np.mean((peak_t >= 0) & (peak_t < MODEL_WIN)))
        r["unit_peak_time_frac_before_onset"] = float(np.mean(peak_t < 0))
        r["pop_rate_change_window_vs_base_pct"] = float(100 * (pop.mean(0)[win].mean() / pop.mean(0)[base].mean() - 1))
        # per-unit split-half reliability (window PSTH)
        W = window_traj(C, kept)
        rel_u = []
        for u in range(W.shape[2]):
            rr = []
            for _ in range(20):
                p = rng.permutation(len(W))
                h = len(W) // 2
                a_, b_ = W[p[:h], :, u].mean(0), W[p[h:2 * h], :, u].mean(0)
                if a_.std() > 0 and b_.std() > 0:
                    rr.append(np.corrcoef(a_, b_)[0, 1])
            rel_u.append(np.mean(rr) if rr else np.nan)
        rel_u = np.array(rel_u)
        r["unit_split_half_r_median"] = float(np.nanmedian(rel_u))
        r["frac_units_rel_gt_0.5"] = float(np.nanmean(rel_u > 0.5))
        # population reliability vs n
        ns = sorted({n for n in (2, 3, 4, 6, 8, 12, 16, 24, 32, 45) if 2 * n <= len(W)})
        curve = {n: pop_reliability(W, n) for n in ns}
        r["pop_rel_curve"] = curve
        nh = max(ns)
        rh = curve[nh]
        r["pop_rel_full_spearman_brown"] = float(2 * rh / (1 + rh))
        # reaches needed for r = 0.9 (Spearman-Brown from the half estimate)
        k = (0.9 * (1 - rh)) / (rh * (1 - 0.9)) if rh > 0 else np.inf
        r["reaches_for_r0.9"] = float(k * nh)
        # tangling bootstrap
        T = lambda X: tangling(X.mean(0), 6, 0.1, "median")      # noqa: E731
        r["tangling"] = float(T(W))
        bs = [T(W[rng.integers(0, len(W), len(W))]) for _ in range(N_BOOT)]
        r["tangling_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        # dimensionality, real vs shuffle
        def ve(A):
            X = A - A.mean(0)
            s = np.linalg.svd(X, compute_uv=False) ** 2
            return s / s.sum()
        v = ve(W.mean(0))
        a, b = int(round(PRE / BIN)), int(round((PRE + MODEL_WIN) / BIN))
        Cs = C[:, a:b + 1][..., kept]
        vs = []
        for _ in range(20):
            S = gaussian_filter1d(shuffle_win(Cs) / BIN, SIG, axis=1)
            vs.append(ve(np.stack([fast_resample(x) for x in S]).mean(0)))
        r["var_top3"] = float(v[:3].sum())
        r["var_top3_shuffle"] = float(np.mean([x[:3].sum() for x in vs]))
        r["participation_ratio"] = float(1 / np.sum(v ** 2))
        r["participation_ratio_shuffle"] = float(np.mean([1 / np.sum(x ** 2) for x in vs]))
        # drift
        order = np.argsort(r["session_time_s"])
        rr_ = spearmanr(np.arange(len(order)), pop[order][:, win].mean(1))
        r["drift_rho"], r["drift_p"] = float(rr_.correlation), float(rr_.pvalue)
        r["session_span_min"] = float((max(r["session_time_s"]) - min(r["session_time_s"])) / 60)
        res[m] = r
        print(f"M{m} done", flush=True)
    json.dump(res, OUT.open("w"), indent=1)
    report(res)
    fig_timecourse(mice, TC)
    fig_summary(mice, res)


def report(res):
    print(f"\n{'':6s}{'reach':>6}{'units':>6}{'kept':>5}{'Hz':>6}{'spk/u/r':>8}{'mod%':>6}{'up%':>5}"
          f"{'pk<0%':>6}{'pk win%':>8}{'pop%':>6}{'u rel':>6}{'pop rel':>8}{'n r.9':>7}"
          f"{'tangling [95% CI]':>22}{'top3':>6}{'shuf':>6}{'drift':>7}")
    for m, r in res.items():
        print(f"M{m:5s}{r['n_reach']:6d}{r['n_units']:6d}{r['n_kept']:5d}{r['rate_kept_median_hz']:6.1f}"
              f"{r['spikes_per_unit_reach_median']:8.1f}{100 * r['frac_modulated']:6.0f}{100 * r['frac_up_of_modulated']:5.0f}"
              f"{100 * r['unit_peak_time_frac_before_onset']:6.0f}{100 * r['unit_peak_time_frac_in_window']:8.0f}"
              f"{r['pop_rate_change_window_vs_base_pct']:+6.0f}{r['unit_split_half_r_median']:6.2f}"
              f"{r['pop_rel_full_spearman_brown']:8.2f}{r['reaches_for_r0.9']:7.0f}"
              f"{r['tangling']:9.3f} [{r['tangling_ci'][0]:.3f}, {r['tangling_ci'][1]:.3f}]"
              f"{r['var_top3']:6.2f}{r['var_top3_shuffle']:6.2f}{r['drift_rho']:+7.2f}")
    print("\nbehaviour")
    for m, r in res.items():
        a, e = np.array(r["onset_to_max_ms"]), np.array(r["onset_to_end_ms"])
        print(f"  M{m:4s} onset->max {np.median(a):4.0f} ms [{a.min():.0f}-{a.max():.0f}]  onset->end {np.median(e):4.0f} ms "
              f"[{e.min():.0f}-{e.max():.0f}]  span {r['session_span_min']:.0f} min  stim {r['stim']}\n"
              f"        outcome {r['outcome']}\n        behaviors {r['behaviors']}")


def fig_timecourse(mice, TC):
    fig, axes = plt.subplots(2, len(mice), figsize=(3.3 * len(mice), 7.5), gridspec_kw=dict(height_ratios=[1, 2]))
    for j, m in enumerate(mice):
        d = TC[m]
        ax = axes[0][j]
        ax.fill_between(d["t"], d["pop_mean"] - d["pop_sem"], d["pop_mean"] + d["pop_sem"], color="#888", alpha=.4)
        ax.plot(d["t"], d["pop_mean"], color="k", lw=1.3)
        ax.axvspan(0, MODEL_WIN, color="#2b8cbe", alpha=.12)
        ax.axvline(d["tmax"], color="#c51b7d", lw=1, ls="--")
        ax.axvline(d["tend"], color="#1b7837", lw=1, ls=":")
        ax.set_title(f"M{m}", fontsize=11)
        if j == 0:
            ax.set_ylabel("mean rate, kept units (Hz)")
        ax = axes[1][j]
        z = d["z"]
        order = np.argsort(np.argmax(z, 0))
        ax.imshow(z[:, order].T, aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5,
                  extent=[d["t"][0], d["t"][-1], z.shape[1], 0])
        for x, c, ls in ((0, "k", "-"), (MODEL_WIN, "k", "-"), (d["tmax"], "#c51b7d", "--"), (d["tend"], "#1b7837", ":")):
            ax.axvline(x, color=c, lw=1, ls=ls)
        ax.set_xlabel("time from onset (s)")
        if j == 0:
            ax.set_ylabel("unit (sorted by peak time)")
    fig.suptitle("M1 around reach onset: blue band / black lines = model window (onset + 1/3 s); "
                 "pink dashed = median reachMax, green dotted = median reachEnd; heatmap = z vs pre-reach baseline",
                 fontsize=10.5)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"m1_explore_timecourse.{ext}", dpi=140, bbox_inches="tight")
    plt.close(fig)


def fig_summary(mice, res):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    cols = plt.cm.tab10(np.arange(len(mice)))
    ax = axes[0][0]
    for c, m in zip(cols, mice):
        cv = res[m]["pop_rel_curve"]
        ns = sorted(map(int, cv))
        ax.plot(ns, [cv[n] for n in ns], "-o", color=c, ms=4, label=f"M{m} ({res[m]['n_reach']} r, {res[m]['n_kept']} u)")
    ax.axhline(0.9, color="#888", ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("reaches per half")
    ax.set_ylabel("split-half r of averaged trajectory")
    ax.set_title("How many reaches for a stable average?", loc="left", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    ax = axes[0][1]
    x = np.arange(len(mice))
    ax.bar(x - .2, [res[m]["frac_modulated"] for m in mice], .4, color="#555", label="units modulated (p<.05)")
    ax.bar(x + .2, [res[m]["unit_split_half_r_median"] for m in mice], .4, color="#2b8cbe", label="median unit split-half r")
    ax.set_xticks(x)
    ax.set_xticklabels([f"M{m}" for m in mice])
    ax.set_title("Single units: modulated? reproducible?", loc="left", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax = axes[0][2]
    for i, m in enumerate(mice):
        lo, hi = res[m]["tangling_ci"]
        ax.plot([i, i], [lo, hi], color=cols[i], lw=3)
        ax.plot(i, res[m]["tangling"], "o", color="k")
    ax.set_xticks(x)
    ax.set_xticklabels([f"M{m}" for m in mice])
    ax.set_ylabel("tangling (bootstrap 95% CI over reaches)")
    ax.set_title("Tangling: estimate uncertainty vs mouse differences", loc="left", fontsize=10)
    ax = axes[1][0]
    ax.boxplot([res[m]["onset_to_max_ms"] for m in mice], labels=[f"M{m}" for m in mice])
    ax.axhline(MODEL_WIN * 1000, color="#2b8cbe", ls="--", lw=1)
    ax.set_ylabel("onset -> reachMax (ms)")
    ax.set_title("Reach timing (dashed = end of model window)", loc="left", fontsize=10)
    ax = axes[1][1]
    ax.bar(x - .2, [res[m]["var_top3"] for m in mice], .4, color="k", label="real")
    ax.bar(x + .2, [res[m]["var_top3_shuffle"] for m in mice], .4, color="#bbb", label="spike shuffle")
    ax.set_xticks(x)
    ax.set_xticklabels([f"M{m}" for m in mice])
    ax.set_ylabel("variance in top 3 PCs (averaged trajectory)")
    ax.set_title("Low-dimensional structure vs shuffle", loc="left", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax = axes[1][2]
    ax.bar(x, [res[m]["pop_rate_change_window_vs_base_pct"] for m in mice], color="#d1660d")
    ax.axhline(0, color="#333", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"M{m}" for m in mice])
    ax.set_ylabel("population rate, window vs baseline (%)")
    ax.set_title("Does M1 respond in the model window?", loc="left", fontsize=10)
    for a in axes.ravel():
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=.2)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"m1_explore_summary.{ext}", dpi=140, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
