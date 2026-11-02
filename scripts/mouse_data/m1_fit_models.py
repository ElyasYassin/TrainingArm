"""
m1_fit_models.py
================
Fit M1 DIRECTLY: what does it take to predict a held-out reach's M1 spikes --
the sensory input, internal recurrence, or both?

Every earlier link analysis trained networks on the task and then compared them
to M1; all came back null beyond the kinematics. This instead fits models to M1
itself and scores them on held-out reaches, so the paper's question (intrinsic
dynamics vs sensory feedback) is asked of M1 rather than of the nets.

Data (v2 reach screen, M159 excluded -- reach_quality.keep_gids("v2"))
    spikes   raw spike times (rotation_m1_rebuilt.spikes_by_mouse), 10 ms bins,
             window [onset - PRE, onset + MODEL_WIN); onset is the exact
             frame->ephys onset (m1_alignment_fix.ONSET). Native bins, no resample.
             Units kept if they fire >= 1 spike per reach on average in the window.
    input    the 18-dim OpenSim kinematics the networks see (traj_with_kin.pkl),
             50 frames spanning the window, interpolated onto the 10 ms bins.
             Before onset the limb is at rest: padded with the first frame.

Model (all cells share it)
    rate_u(t) = exp( logPSTH_u(t) + C_u . z(t) + b_u )        Poisson, t in window
    logPSTH is the training-fold average reach, smoothed (PSTH_SIGMA), so z = 0
    IS the average-reach baseline and every model is scored on what it adds.

Factorial cells: input x memory x init
    input   none | kin delayed 0 (efference-copy upper bound) / 25 / 50 / 100 ms
            | kin 50 ms shuffled across reaches (control: the specific feedback)
    memory  mlp  z(t) = MLP([u(t), e])               memoryless
            gru  h(t) = GRU(u(t), h(t-1)); z(t) = W h(t)
    init    pre     e / h0 from the pre-onset M1 counts (per reach), plus a static
                    per-reach offset, so every "pre" model nests the static one
            shared  no per-reach info (gru: learned h0; mlp: e = 0)
    (mlp, none, shared) is exactly the baseline and is not fitted.

Modes
    permouse   one model per mouse (primary)
    pooled     dynamics (GRU / MLP / static) shared across mice; per-mouse
               pre-onset read-in, readout C and PSTH (multi-session LFADS-style).
               Rescues M164 (7 reaches) and M49 (14). Folds are within mouse and
               fold i of every mouse is held out together.
    --spike-shuffle   floor: every unit's spikes redistributed uniformly over the
               bins of the same reach, separately for the pre-onset and window
               parts. Per-reach counts (gain) survive, timing does not, so any
               DYNAMICS contrast must vanish here. Runs SHUF_CELLS only.

Score: held-out bits/spike vs each unit's constant rate (bps), and
d_bps = bps(model) - bps(average-reach baseline). Stats in m1_fit_summary.py.

Decision rule (fixed before the full run):
    gru+fb >> mlp+fb and autonomous ~ gru+fb  -> intrinsic dynamics dominate
    mlp+fb ~ gru+fb >> autonomous             -> feedback-driven
    both add                                   -> interplay
    nothing beats the baseline                 -> no per-reach signal

Run:
    cd scripts/mouse_data
    python m1_fit_models.py --smoke --mice 56,271            # 1 fold, 1 seed
    python m1_fit_models.py                                   # permouse, 5x5
    python m1_fit_models.py --mode pooled
    python m1_fit_models.py --spike-shuffle
Output: m1_fit_models_<mode>[_spkshuf][_smoke].json
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from sklearn.model_selection import KFold

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from m1_alignment_fix import ONSET, MODEL_WIN                 # noqa: E402
from rotation_m1_rebuilt import spikes_by_mouse               # noqa: E402
from reach_quality import keep_gids                           # noqa: E402

BIN = 0.010
PRE = 0.200
NPRE = int(round(PRE / BIN))                 # 20 pre-onset bins
NWIN = int(MODEL_WIN / BIN)                  # 33 window bins (330 ms)
MICE = ["49", "56", "58", "59", "97", "164", "271"]
INPUTS = ["none", "d0", "d25", "d50", "d100", "d50shuf"]
DELAY = {"d0": 0, "d25": .025, "d50": .05, "d100": .1, "d50shuf": .05}
MEMORY = ["mlp", "gru"]
INITS = ["pre", "shared"]
SHUF_CELLS = {"mlp|none|pre", "gru|none|pre", "mlp|d50|pre", "gru|d50|pre",
              "gru|d50shuf|pre", "mlp|d50|shared"}
K, H = 8, 16                                  # latent dim, GRU / MLP hidden
WD, LR, MAX_EP, PATIENCE = 1e-3, 3e-3, 1500, 150
PSTH_SIGMA = 3.0                              # bins (30 ms): raw 10 ms PSTH from
                                              # 7-90 reaches loses to a constant rate;
                                              # held-out gain plateaus by 30-40 ms
torch.set_num_threads(3)


# ------------------------------------------------------------------ data
def load_mouse(m, spike_shuffle=False):
    withkin = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))[m]
    keep = keep_gids("v2")
    gids = sorted(g for g in withkin if g in keep and g in ONSET)
    units = spikes_by_mouse[m]
    C = []
    for g in gids:
        t0 = ONSET[g]
        e = t0 - PRE + BIN * np.arange(NPRE + NWIN + 1)
        C.append(np.stack([np.histogram(sp, bins=e)[0] for sp in units], 1))
    C = np.stack(C).astype(np.float32)                       # (R, NPRE+NWIN, U)
    ok = C[:, NPRE:].sum(1).mean(0) >= 1.0
    C = C[:, :, ok]
    if spike_shuffle:
        C = shuffle_spikes(C, np.random.default_rng(int(m)))
    kin = np.stack([np.asarray(withkin[g]["kin"], np.float32) for g in gids])
    return {"gids": gids, "counts": C, "kin": kin}


def shuffle_spikes(C, rng):
    """Keep each unit's count per reach (pre and window separately), drop timing."""
    out = np.zeros_like(C)
    for lo, hi in ((0, NPRE), (NPRE, NPRE + NWIN)):
        n = C[:, lo:hi].sum(1).astype(int)                   # (R, U)
        for r, u in zip(*np.nonzero(n)):
            np.add.at(out[r, :, u], rng.integers(lo, hi, n[r, u]), 1)
    return out


def kin_on_bins(kin, delay_s):
    """(R,50,D) frames over the window -> (R,NWIN,D) at bin centres minus delay."""
    tf = np.linspace(0, MODEL_WIN, kin.shape[1])
    tb = np.clip((np.arange(NWIN) + 0.5) * BIN - delay_s, 0, MODEL_WIN)  # rest before onset
    return interp1d(tf, kin, axis=1)(tb).astype(np.float32)


def pre_features(C):
    """Per-reach pre-onset summary: mean count in [-200,0) and [-50,0) ms."""
    return np.concatenate([C[:, :NPRE].mean(1), C[:, NPRE - 5:NPRE].mean(1)], 1)


def zs(tr, te):
    mu = tr.reshape(-1, tr.shape[-1]).mean(0)
    sd = tr.reshape(-1, tr.shape[-1]).std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return (tr - mu) / sd, (te - mu) / sd


# ------------------------------------------------------------------ models
class Fit(nn.Module):
    """Shared dynamics; per-mouse pre-onset read-in and unit readout."""

    def __init__(self, memory, n_in, n_pre, n_units, use_pre):
        super().__init__()
        self.memory, self.use_pre = memory, use_pre
        if use_pre:
            self.enc = nn.ModuleDict({m: nn.Sequential(nn.Linear(p, H), nn.Tanh())
                                      for m, p in n_pre.items()})
            # static per-reach offset: dynamics are tested on top of it (smoke
            # test: without it a GRU could not reproduce the static gain and
            # lost to the MLP for the wrong reason)
            self.static = nn.Linear(H, K)
        if memory == "gru":
            self.h0 = nn.Parameter(torch.zeros(H))
            self.gru = nn.GRU(max(n_in, 1), H, batch_first=True)
            self.to_z = nn.Linear(H, K)
        else:
            self.mlp = nn.Sequential(nn.Linear(n_in + (H if use_pre else 0), H), nn.Tanh(),
                                     nn.Linear(H, K))
        self.C = nn.ModuleDict({m: nn.Linear(K, u) for m, u in n_units.items()})

    def forward(self, m, u, pre):
        R = pre.shape[0]
        e = self.enc[m](pre) if self.use_pre else None
        if self.memory == "gru":
            h0 = e if e is not None else self.h0.expand(R, H)
            x = u if u is not None else torch.zeros(R, NWIN, 1)
            z = self.to_z(self.gru(x, h0.unsqueeze(0).contiguous())[0])
        else:
            parts = [] if u is None else [u]
            if e is not None:
                parts.append(e.unsqueeze(1).expand(R, NWIN, H))
            z = self.mlp(torch.cat(parts, -1))
        if e is not None:
            z = z + self.static(e).unsqueeze(1)
        return self.C[m](z)                                # (R, NWIN, U) log-rate offset


def poisson_ll(logr, y):
    return (y * logr - torch.exp(logr) - torch.lgamma(y + 1)).sum()


def fit_one(memory, use_pre, tr, te, seed):
    """tr/te: {mouse: dict(u, pre, y, lp)}. Returns {mouse: held-out LL}, epochs."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    split = {}
    for m, d in tr.items():                                   # inner val, per mouse
        R = d["y"].shape[0]
        iv = rng.permutation(R)[: max(1, R // 5)]
        split[m] = (np.setdiff1d(np.arange(R), iv), iv)
    any_d = next(iter(tr.values()))
    n_in = 0 if any_d["u"] is None else any_d["u"].shape[-1]
    net = Fit(memory, n_in, {m: d["pre"].shape[1] for m, d in tr.items()},
              {m: d["y"].shape[2] for m, d in tr.items()}, use_pre)
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
    sel = lambda a, i: None if a is None else a[i]
    n_el = sum(d["y"][split[m][0]].numel() for m, d in tr.items())

    def ll(d, idx, m):
        return poisson_ll(d["lp"] + net(m, sel(d["u"], idx), d["pre"][idx]), d["y"][idx])

    best, best_state, bad = -np.inf, None, 0
    for ep in range(MAX_EP):
        net.train(); opt.zero_grad()
        loss = -sum(ll(d, split[m][0], m) for m, d in tr.items()) / n_el
        loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = sum(ll(d, split[m][1], m).item() for m, d in tr.items())
        if v > best + 1e-4:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad > PATIENCE:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        return {m: ll(d, np.arange(d["y"].shape[0]), m).item() for m, d in te.items()}, ep + 1


# ------------------------------------------------------------------ run
def fold_data(D, tr, te, inp, fi):
    """Tensors for one mouse, one fold, one input condition."""
    C, Y = D["counts"], D["counts"][:, NPRE:]
    psth = gaussian_filter1d(Y[tr].mean(0), PSTH_SIGMA, axis=0, mode="nearest") + 1e-3
    lp = torch.tensor(np.log(psth))
    p_tr, p_te = zs(pre_features(C[tr]), pre_features(C[te]))
    u_tr = u_te = None
    if inp != "none":
        U = kin_on_bins(D["kin"], DELAY[inp])
        a, b = zs(U[tr], U[te])
        if inp.endswith("shuf"):
            r = np.random.default_rng(fi)
            a, b = a[r.permutation(len(a))], b[r.permutation(len(b))]
        u_tr, u_te = torch.tensor(a), torch.tensor(b)
    mk = lambda u, p, y: dict(u=u, pre=torch.tensor(p), y=torch.tensor(y), lp=lp)
    return mk(u_tr, p_tr, Y[tr]), mk(u_te, p_te, Y[te])


def baseline_scores(D, tr, te):
    Y = D["counts"][:, NPRE:]
    y_te = torch.tensor(Y[te])
    psth = gaussian_filter1d(Y[tr].mean(0), PSTH_SIGMA, axis=0, mode="nearest") + 1e-3
    const = np.broadcast_to(Y[tr].mean((0, 1)) + 1e-3, psth.shape).copy()
    ll_const = poisson_ll(torch.tensor(np.log(const)), y_te).item()
    ll_base = poisson_ll(torch.tensor(np.log(psth)), y_te).item()
    nspk = float(y_te.sum())
    return ll_const, ll_base, nspk


def cells(spike_shuffle):
    for inp in INPUTS:
        for mem in MEMORY:
            for init in INITS:
                c = f"{mem}|{inp}|{init}"
                if mem == "mlp" and inp == "none" and init == "shared":
                    continue
                if spike_shuffle and c not in SHUF_CELLS:
                    continue
                yield c, inp, mem, init


def run(groups, data, folds, seeds, n_run, spike_shuffle, tag):
    """groups: list of mouse lists fitted jointly ([[m] ...] permouse, [all] pooled)."""
    rows = []
    splits = {m: list(KFold(min(folds, len(D["gids"])), shuffle=True, random_state=0)
                      .split(np.arange(len(D["gids"])))) for m, D in data.items()}
    for grp in groups:
        for fi in range(n_run):
            fs = {m: splits[m][fi] for m in grp if fi < len(splits[m])}
            base = {m: baseline_scores(data[m], *fs[m]) for m in fs}
            for m, (llc, llb, n) in base.items():
                rows.append(dict(mode=tag, mouse=m, fold=fi, cell="baseline",
                                 bps=(llb - llc) / (n * np.log(2)), d_bps=0.0))
            for c, inp, mem, init in cells(spike_shuffle):
                fd = {m: fold_data(data[m], *fs[m], inp, fi) for m in fs}
                for s in range(seeds):
                    t = time.time()
                    lls, ep = fit_one(mem, init == "pre", {m: v[0] for m, v in fd.items()},
                                      {m: v[1] for m, v in fd.items()}, seed=s)
                    for m, l in lls.items():
                        llc, llb, n = base[m]
                        b, b0 = (l - llc) / (n * np.log(2)), (llb - llc) / (n * np.log(2))
                        rows.append(dict(mode=tag, mouse=m, fold=fi, seed=s, cell=c,
                                         bps=b, d_bps=b - b0, epochs=ep))
                    dd = "  ".join(f"M{m} {r['d_bps']:+.4f}" for m, r in
                                   zip(lls, rows[-len(lls):]))
                    print(f"   f{fi} s{s} {c:<20} {dd}  ({ep} ep, {time.time() - t:.0f}s)",
                          flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["permouse", "pooled"], default="permouse")
    ap.add_argument("--mice", default=",".join(MICE))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--spike-shuffle", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="1 fold, 1 seed")
    a = ap.parse_args()
    mice = a.mice.split(",")
    seeds, n_run = (1, 1) if a.smoke else (a.seeds, a.folds)
    tag = a.mode + ("_spkshuf" if a.spike_shuffle else "")
    out = HERE / f"m1_fit_models_{tag}{'_smoke' if a.smoke else ''}.json"

    data = {}
    for m in mice:
        data[m] = load_mouse(m, a.spike_shuffle)
        C = data[m]["counts"]
        print(f"M{m}: {C.shape[0]} reaches (v2 keep), {C.shape[2]} units, "
              f"{C[:, NPRE:].sum():.0f} window spikes", flush=True)
    groups = [[m] for m in mice] if a.mode == "permouse" else [mice]
    cfg = dict(BIN=BIN, PRE=PRE, K=K, H=H, WD=WD, LR=LR, PSTH_SIGMA=PSTH_SIGMA,
               folds=a.folds, seeds=seeds, smoke=a.smoke, mode=a.mode,
               spike_shuffle=a.spike_shuffle, mice=mice)
    rows = []
    for grp in groups:                       # write after each group: partial results survive
        rows += run([grp], data, a.folds, seeds, n_run, a.spike_shuffle, tag)
        json.dump({"config": cfg, "rows": rows}, open(out, "w"), indent=1)
    print(f"wrote {out.name}")


if __name__ == "__main__":
    main()
