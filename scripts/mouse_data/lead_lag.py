"""
lead_lag.py
===========
Lead-lag signature: at what time offset does each system best predict the
muscles (and the hand)? M1 classically LEADS muscle activity by tens of ms. The
delay-50 / delay-100 networks sense the movement 50 / 100 ms late and must
output the muscles now, so their hidden state has to carry information about
the FUTURE relative to what they sense. Does any architecture or delay share
M1's profile -- in particular the asymmetry (future vs past information)?

For lag L (positive = the system LEADS the target):
    predictor  system(t - L)        target  muscles(t)  or  hand xyz(t)
on a common 10 ms grid over the simulated window [0, 1/3 s]; only target times
with t - L inside the network's available range are used, the SAME set for every
system at a given L, so R^2 is comparable across systems.

M1: 10 ms bins, 20 ms Gaussian, from onset - 0.3 s to onset + 1/3 s + 0.3 s
(units >= 1 spike/reach as elsewhere). Networks: hidden states over the prep
period (20 steps, zero input) + 89 movement steps (3.79 ms), interpolated to the
grid; available range [-PREP steps, 1/3 s]. Kinematics (18 joint dims) and an
untrained twin are carried as references.

Decoder: per mouse, PCA (top 10, fit on training folds) + ridge (alpha by inner
CV), 5-fold cross-validation over REACHES, R^2 pooled over held-out samples and
target dims (variance-weighted).

Summaries per curve: peak lag, peak R^2, and asymmetry
    A = mean R^2 over L in (0, 100] ms  -  mean R^2 over L in [-100, 0) ms
(positive = more information about the future target than the past one).
M1 null: same with reach labels shuffled between M1 and muscles within mouse.

Output: lead_lag.json, figures_mouse_ephys/lead_lag.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python lead_lag.py
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from arch_common import DEVICE, load_reaches_by_mouse, neural_mice     # noqa: E402
from arch_cue_train import delayed_only_inputs, PREP, STEP_MS          # noqa: E402
from m1_alignment_fix import ONSET, MODEL_WIN                          # noqa: E402
from rotation_m1_rebuilt import spikes_by_mouse, BIN, SIG_BINS         # noqa: E402
from fixed_m1_compare import m1_counts                                 # noqa: E402
from tangling_compare import CLS                                       # noqa: E402
from metrics_vs_untrained import UNTR                                  # noqa: E402

SEEDS = [42, 1, 7]
ARCHS = [("rnn", "GRU+MLP"), ("gru_linear", "GRU+lin"), ("lstm", "LSTM"), ("pure_rnn", "vanilla RNN"),
         ("mlp", "MLP")]
DELAYS = (50, 100)
GRID = np.arange(0.0, MODEL_WIN + 1e-9, 0.010)                 # 34 points, 0 .. 0.33 s
LAGS = np.arange(-150, 151, 10) / 1000.0
PAD = 0.3
NET_T0 = -PREP * STEP_MS / 1000.0                              # earliest hidden-state time
N_PC, N_FOLD, N_NULL = 10, 5, 20
OUT = HERE / "lead_lag.json"
FIG = HERE / "figures_mouse_ephys"
rng = np.random.default_rng(17)


def interp_at(times, X, t):
    return interp1d(times, X, axis=0, bounds_error=False, fill_value=np.nan)(t)


def build():
    D = pickle.load(open(HERE / "within_mouse_split_cache.pkl", "rb"))
    mice, gids = D["mice"], D["gids"]
    bm = load_reaches_by_mouse(keep_mice=neural_mice())
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    sim_t = np.linspace(0, MODEL_WIN, 89)
    S = {"muscles": {}, "hand": {}, "kinematics": {}, "M1": {}}
    for m in mice:
        S["muscles"][m] = [(sim_t, bm[m][g][1]) for g in gids[m]]
        S["hand"][m] = [(sim_t, bm[m][g][2][:, 12:15]) for g in gids[m]]
        S["kinematics"][m] = [(sim_t, bm[m][g][2]) for g in gids[m]]
        units = [np.asarray(u, float) for u in spikes_by_mouse[str(m)]]
        Cs = m1_counts(m, gids[m])
        ku = np.where(np.mean([c.sum(0) for c in Cs], 0) >= 1.0)[0]
        out = []
        for g in gids[m]:
            e = np.arange(ONSET[g] - PAD, ONSET[g] + MODEL_WIN + PAD + BIN, BIN)
            C = np.stack([np.histogram(units[j], bins=e)[0] for j in ku], 1) / BIN
            out.append(((e[:-1] + e[1:]) / 2 - ONSET[g], gaussian_filter1d(C.astype(float), SIG_BINS, axis=0)))
        S["M1"][m] = out
    Xm = {m: np.stack([scaler.transform(bm[m][g][0]).astype(np.float32) for g in gids[m]]) for m in mice}
    net_t = NET_T0 + np.arange(PREP + 89) * STEP_MS / 1000.0
    for d in DELAYS:
        for tag, _ in ARCHS:
            for trained in (True, False):
                t = tag if trained else UNTR.get(tag, tag)
                for s in SEEDS:
                    torch.manual_seed(s)
                    np.random.seed(s)
                    n = CLS[t](18, 21).to(DEVICE)
                    if trained:
                        n.load_state_dict(torch.load(HERE / f"arch_fb{d}only_{t}_seed{s}.pt",
                                                     map_location=DEVICE, weights_only=True))
                    n.eval()
                    key = f"d{d}|{tag}|{'trained' if trained else 'untrained'}|{s}"
                    S[key] = {}
                    for m in mice:
                        Ut = torch.from_numpy(delayed_only_inputs(Xm[m], d)).to(DEVICE)
                        with torch.no_grad():
                            H = (n._hidden(Ut) if t == "mlp" else n.rnn(Ut)[0]).cpu().numpy()
                        S[key][m] = [(net_t, h) for h in H]
    return mice, gids, S


def design(sys_m, tgt_m, L, idx):
    """stack (X, Y, reach id) over reaches idx at lag L on the common target set."""
    t_ok = GRID[(GRID - L >= NET_T0 - 1e-9) & (GRID - L <= MODEL_WIN + 1e-9)]
    X, Y, r = [], [], []
    for i in idx:
        ts, xs = sys_m[i]
        tt, ys = tgt_m[i]
        X.append(interp_at(ts, xs, t_ok - L))
        Y.append(interp_at(tt, ys, t_ok))
        r.append(np.full(len(t_ok), i))
    return np.concatenate(X), np.concatenate(Y), np.concatenate(r)


def cv_r2(X, Y, r):
    ok = ~(np.isnan(X).any(1) | np.isnan(Y).any(1))
    X, Y, r = X[ok], Y[ok], r[ok]
    reaches = np.unique(r)
    pred = np.zeros_like(Y)
    for tr, te in KFold(N_FOLD, shuffle=True, random_state=0).split(reaches):
        a, b = np.isin(r, reaches[tr]), np.isin(r, reaches[te])
        mu, sd = X[a].mean(0), X[a].std(0) + 1e-9
        p = PCA(min(N_PC, X.shape[1]), random_state=0).fit((X[a] - mu) / sd)
        Za, Zb = p.transform((X[a] - mu) / sd), p.transform((X[b] - mu) / sd)
        pred[b] = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(Za, Y[a]).predict(Zb)
    return float(1 - np.sum((Y - pred) ** 2) / np.sum((Y - Y.mean(0)) ** 2))


def curve(sys_m, tgt_m, n, perm=None):
    idx = np.arange(n)
    out = []
    for L in LAGS:
        X, Y, r = design(sys_m, tgt_m, L, idx)
        if perm is not None:                       # break the reach pairing
            Xs, _, rs = design([sys_m[j] for j in perm], tgt_m, L, idx)
            X = Xs
        out.append(cv_r2(X, Y, r))
    return np.array(out)


def summary(c):
    fut = c[(LAGS > 0) & (LAGS <= .1)].mean()
    past = c[(LAGS < 0) & (LAGS >= -.1)].mean()
    return dict(peak_lag_ms=float(LAGS[np.argmax(c)] * 1000), peak_r2=float(c.max()), asym=float(fut - past))


def main():
    t0 = time.time()
    mice, gids, S = build()
    print(f"built ({time.time() - t0:.0f}s)", flush=True)
    res = {"lags_ms": (LAGS * 1000).tolist(), "mice": mice, "curves": {}, "summary": {}, "null": {}}
    for target in ("muscles", "hand"):
        res["curves"][target], res["summary"][target] = {}, {}
        for name in [k for k in S if k not in ("muscles", "hand")]:
            cs = {m: curve(S[name][m], S[target][m], len(gids[m])) for m in mice}
            res["curves"][target][name] = {m: c.tolist() for m, c in cs.items()}
            res["summary"][target][name] = {m: summary(c) for m, c in cs.items()}
        nul = {}
        for m in mice:
            n = len(gids[m])
            nul[m] = [summary(curve(S["M1"][m], S[target][m], n, rng.permutation(n))) for _ in range(N_NULL)]
        res["null"][target] = nul
        print(f"{target} done ({time.time() - t0:.0f}s)", flush=True)
    json.dump(res, OUT.open("w"), indent=1)
    report(res)
    figure(res)


def group(res, target):
    """median over mice (and seeds) of each summary, by system label."""
    out = {}
    for name, per in res["summary"][target].items():
        lab = "|".join(name.split("|")[:3]) if "|" in name else name
        out.setdefault(lab, []).append(per)
    agg = {}
    for lab, lst in out.items():
        agg[lab] = {k: float(np.median([np.median([p[m][k] for m in p]) for p in lst]))
                    for k in ("peak_lag_ms", "peak_r2", "asym")}
        agg[lab]["asym_per_mouse"] = {m: float(np.median([p[m]["asym"] for p in lst])) for m in lst[0]}
    return agg


def report(res):
    for target in ("muscles", "hand"):
        print(f"\n===== target: {target}   (lag > 0 = system leads)")
        agg = group(res, target)
        nul = res["null"][target]
        print(f"   M1 shuffled-reach null: peak R2 {np.median([np.median([x['peak_r2'] for x in v]) for v in nul.values()]):.3f}"
              f"  asym {np.median([np.median([x['asym'] for x in v]) for v in nul.values()]):+.3f}")
        print(f"   {'system':28s}{'peak lag':>9}{'peak R2':>9}{'asym':>8}   asym per mouse")
        for lab, v in agg.items():
            print(f"   {lab:28s}{v['peak_lag_ms']:9.0f}{v['peak_r2']:9.3f}{v['asym']:+8.3f}   "
                  + " ".join(f"{x:+.2f}" for x in v["asym_per_mouse"].values()))


def figure(res):
    L = np.array(res["lags_ms"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, target in zip(axes, ("muscles", "hand")):
        C = res["curves"][target]

        def mean_curve(prefix):
            ks = [k for k in C if k == prefix or k.startswith(prefix + "|")]
            return np.median([np.median([C[k][m] for m in C[k]], 0) for k in ks], 0)
        for lab, prefix, col, ls in [("M1", "M1", "k", "-"), ("kinematics", "kinematics", "#777", "--")] + \
                [(f"d{d} {a}", f"d{d}|{t}|trained", c, "-" if d == 50 else ":")
                 for d in DELAYS for (t, a), c in zip(ARCHS, ["#2b8cbe", "#4fa3d1", "#2ca25f", "#8c6bb1", "#d1660d"])]:
            y = mean_curve(prefix)
            ax.plot(L, y / max(y.max(), 1e-9), ls, color=col, lw=2 if lab == "M1" else 1.2, label=lab)
        ax.axvline(0, color="#888", lw=1)
        ax.set_xlabel("lag (ms), positive = system leads target")
        ax.set_ylabel("CV R² / peak")
        ax.set_title(f"decoding {target}", loc="left", fontsize=10)
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(fontsize=6.5, frameon=False, ncol=2)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"lead_lag.{ext}", dpi=140, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
