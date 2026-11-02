"""
m1_regularised.py
=================
Does the muscle task help a network explain M1 -- or M1 help the task?

Delay-50 GRU+lin networks (fb50only inputs, the strict v2 split) trained with
    loss = W_TASK x MSE(muscles) + LAMBDA x MSE(M1 readout)
where the M1 readout is a per-mouse linear map from the GRU state to that
mouse's z-scored per-reach M1 rates (onset + 1/3 s, 89 model steps).

    conditions  task only (LAMBDA 0)  ->  LAMBDA 0.1, 0.3, 1, 3  ->  M1 only (W_TASK 0)
    + untrained GRU and a kinematics regressor as baselines

Evaluation on HELD-OUT reaches (val + test of the split), identical for every
model: a ridge map from the frozen hidden state (movement window) to M1 is fit
on the training reaches of each mouse and applied to its held-out reaches.
    m1_r2_avg   R^2 on the held-out reach AVERAGE per mouse (noise-reduced)
    m1_r2       R^2 per held-out reach (noise-limited)
    musc_r2     the network's own muscle test R^2 (task cost)
Kinematics baseline = the same ridge from [current kinematics, the delayed
input] -- the "nets never beyond kinematics" bar from the CCA work.
Noise ceiling for m1_r2_avg: split-half reliability of the held-out average.

Output: m1_regularised.json, figures_mouse_ephys/m1_regularised.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python m1_regularised.py
"""
from __future__ import annotations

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
from sklearn.linear_model import RidgeCV
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import arch_common                                                     # noqa: E402
from arch_common import DEVICE, load_reaches_by_mouse, neural_mice, load_idx_to_mouse  # noqa: E402
from arch_cue_train import delayed_only_inputs, PREP, LR, BATCH, EPOCHS, PATIENCE_LR, PATIENCE_STOP  # noqa: E402
from m1_alignment_fix import ONSET, MODEL_WIN                          # noqa: E402
from rotation_m1_rebuilt import spikes_by_mouse, BIN, SIG_BINS         # noqa: E402
from fixed_m1_compare import m1_counts                                 # noqa: E402
from reach_quality import keep_gids                                    # noqa: E402

SEEDS = [42, 1, 7]
CONDS = [("task only", 1.0, 0.0), ("λ 0.1", 1.0, 0.1), ("λ 0.3", 1.0, 0.3), ("λ 1", 1.0, 1.0),
         ("λ 3", 1.0, 3.0), ("M1 only", 0.0, 1.0)]
CKDIR = HERE / "m1reg_ckpt"
OUT = HERE / "m1_regularised.json"
FIG = HERE / "figures_mouse_ephys"
N_STEPS = 89


class GRUWithM1(nn.Module):
    def __init__(self, in_sz, out_sz, m1_sizes):
        super().__init__()
        H = arch_common.HIDDEN_SIZE
        self.rnn = nn.GRU(in_sz, H, 1, batch_first=True)
        self.out = nn.Linear(H, out_sz)
        self.m1 = nn.ModuleDict({m: nn.Linear(H, u) for m, u in m1_sizes.items()})

    def forward(self, x):
        h, _ = self.rnn(x)
        return h, torch.sigmoid(self.out(h))


# ------------------------------------------------------------------ data
def m1_rates(units, t0):
    edges = np.arange(t0 - 0.1, t0 + MODEL_WIN + 0.1 + BIN, BIN)
    C = np.stack([np.histogram(u, bins=edges)[0] for u in units], 1) / BIN
    R = gaussian_filter1d(C.astype(float), SIG_BINS, axis=0)
    return interp1d((edges[:-1] + edges[1:]) / 2, R, axis=0)(np.linspace(t0, t0 + MODEL_WIN, N_STEPS))


def load():
    meta = json.load(open(HERE / "arch_train_v2.json"))
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    bm = load_reaches_by_mouse(keep_mice=neural_mice())
    look = {g: v for d in bm.values() for g, v in d.items()}
    i2m = load_idx_to_mouse()
    D = pickle.load(open(HERE / "within_mouse_split_cache.pkl", "rb"))
    m1_gids = {g for m in D["mice"] for g in D["gids"][m]}
    mice = D["mice"]
    units, ku = {}, {}
    for m in mice:
        u = [np.asarray(x, float) for x in spikes_by_mouse[str(m)]]
        Cs = m1_counts(m, D["gids"][m])
        k = np.where(np.mean([c.sum(0) for c in Cs], 0) >= 1.0)[0]
        units[m] = [u[j] for j in k]
    data = {}
    for part in ("train", "val", "test"):
        rows = []
        for g in meta["split"][part]:
            if g not in look:
                continue
            m = str(i2m[g])
            X = scaler.transform(look[g][0]).astype(np.float32)
            rows.append(dict(gid=g, mouse=m, X=X, U=delayed_only_inputs(X[None], 50)[0],
                             Y=look[g][1].astype(np.float32), kin=look[g][2].astype(np.float32),
                             M1=m1_rates(units[m], ONSET[g]).astype(np.float32) if g in m1_gids else None))
        data[part] = rows
    # z-score M1 per mouse with training statistics
    stats = {}
    for m in mice:
        A = np.concatenate([r["M1"] for r in data["train"] if r["mouse"] == m and r["M1"] is not None])
        stats[m] = (A.mean(0), A.std(0) + 1e-3)
    for rows in data.values():
        for r in rows:
            if r["M1"] is not None:
                r["M1z"] = ((r["M1"] - stats[r["mouse"]][0]) / stats[r["mouse"]][1]).astype(np.float32)
    return data, mice, {m: len(units[m]) for m in mice}


# ------------------------------------------------------------------ training
def batches(rows, rng):
    idx = rng.permutation(len(rows))
    for i in range(0, len(idx), BATCH):
        yield [rows[j] for j in idx[i:i + BATCH]]


def loss_of(model, rows, w_task, lam):
    U = torch.from_numpy(np.stack([r["U"] for r in rows])).to(DEVICE)
    Y = torch.from_numpy(np.stack([r["Y"] for r in rows])).to(DEVICE)
    H, P = model(U)
    lt = ((P[:, PREP:] - Y) ** 2).mean()
    lm, n = torch.zeros((), device=DEVICE), 0
    for i, r in enumerate(rows):
        if r["M1"] is None:
            continue
        pred = model.m1[r["mouse"]](H[i, PREP:])
        lm = lm + ((pred - torch.from_numpy(r["M1z"]).to(DEVICE)) ** 2).mean()
        n += 1
    lm = lm / max(n, 1)
    return w_task * lt + lam * lm, lt.item(), lm.item()


def train(data, m1_sizes, w_task, lam, seed, ckpt):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = GRUWithM1(18, 21, m1_sizes).to(DEVICE)
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        return model
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=PATIENCE_LR, factor=0.5)
    best, since = float("inf"), 0
    for ep in range(EPOCHS):
        model.train()
        for b in batches(data["train"], rng):
            opt.zero_grad()
            loss, _, _ = loss_of(model, b, w_task, lam)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            v = loss_of(model, data["val"], w_task, lam)[0].item()
        sched.step(v)
        if v < best:
            best, since = v, 0
            torch.save(model.state_dict(), ckpt)
        else:
            since += 1
            if since >= PATIENCE_STOP:
                break
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    return model


# ------------------------------------------------------------------ evaluation
def features(model, rows):
    U = torch.from_numpy(np.stack([r["U"] for r in rows])).to(DEVICE)
    with torch.no_grad():
        H, P = model(U)
    return H[:, PREP:].cpu().numpy(), P[:, PREP:].cpu().numpy()


def r2(Y, P):
    return float(1 - np.sum((Y - P) ** 2) / np.sum((Y - Y.mean(0)) ** 2))


def m1_eval(F_tr, F_te, tr_rows, te_rows, mice):
    """per-mouse ridge features -> z-scored M1, fit on train reaches, scored on held-out."""
    out = {}
    for m in mice:
        a = [i for i, r in enumerate(tr_rows) if r["mouse"] == m and r["M1"] is not None]
        b = [i for i, r in enumerate(te_rows) if r["mouse"] == m and r["M1"] is not None]
        if len(b) < 2:
            continue
        Xa = F_tr[a].reshape(-1, F_tr.shape[-1])
        Ya = np.concatenate([tr_rows[i]["M1z"] for i in a])
        mu, sd = Xa.mean(0), Xa.std(0) + 1e-9
        reg = RidgeCV(alphas=np.logspace(-1, 5, 13)).fit((Xa - mu) / sd, Ya)
        Pb = np.stack([reg.predict((F_te[i] - mu) / sd) for i in b])
        Yb = np.stack([te_rows[i]["M1z"] for i in b])
        ya, pa = Yb.mean(0), Pb.mean(0)
        yc, pc = ya - ya.mean(0), pa - pa.mean(0)                  # per-unit offset removed
        out[m] = dict(r2=r2(Yb.reshape(-1, Yb.shape[-1]), Pb.reshape(-1, Pb.shape[-1])),
                      r2_avg=r2(ya, pa), r2_avg_oc=r2(yc, pc),
                      corr_avg=float(np.corrcoef(yc.ravel(), pc.ravel())[0, 1]), n=len(b))
    return out


def ceiling(te_rows, mice, rng, n_split=200):
    """split-half reliability (Spearman-Brown) of the held-out average, per mouse."""
    out = {}
    for m in mice:
        Y = np.stack([r["M1z"] for r in te_rows if r["mouse"] == m and r["M1"] is not None])
        if len(Y) < 4:
            continue
        rs = []
        for _ in range(n_split):
            p = rng.permutation(len(Y))
            h = len(Y) // 2
            a, b = Y[p[:h]].mean(0), Y[p[h:2 * h]].mean(0)
            a, b = (a - a.mean(0)).ravel(), (b - b.mean(0)).ravel()
            rs.append(np.corrcoef(a, b)[0, 1])
        r = np.median(rs)
        out[m] = float(2 * r / (1 + r))       # ceiling for corr_avg (offset-removed, like corr_avg)
    return out


def main():
    t0 = time.time()
    data, mice, m1_sizes = load()
    m1_sizes = {m: u for m, u in m1_sizes.items()}
    tr, te = data["train"], data["val"] + data["test"]
    print(f"loaded: train {len(tr)} ({sum(r['M1'] is not None for r in tr)} with M1), held-out {len(te)} "
          f"({sum(r['M1'] is not None for r in te)} with M1)  ({time.time() - t0:.0f}s)", flush=True)
    CKDIR.mkdir(exist_ok=True)
    Yte = np.stack([r["Y"] for r in te])
    res = {"mice": mice, "conds": {}, "baselines": {}}
    for name, w, lam in CONDS:
        rows = []
        for s in SEEDS:
            model = train(data, m1_sizes, w, lam, s, CKDIR / f"gru_w{w}_l{lam}_seed{s}.pt")
            model.eval()
            Ftr, _ = features(model, tr)
            Fte, Pte = features(model, te)
            rows.append(dict(seed=s, musc_r2=r2(Yte.reshape(-1, 21), Pte.reshape(-1, 21)),
                             m1=m1_eval(Ftr, Fte, tr, te, mice)))
        res["conds"][name] = rows
        print(f"   {name}: musc R2 {np.median([r['musc_r2'] for r in rows]):.3f}  "
              f"M1 avg R2 {np.median([np.median([v['r2_avg'] for v in r['m1'].values()]) for r in rows]):.3f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
    # baselines: untrained GRU, kinematics
    rows = []
    for s in SEEDS:
        torch.manual_seed(s)
        np.random.seed(s)
        model = GRUWithM1(18, 21, m1_sizes).to(DEVICE).eval()
        Ftr, _ = features(model, tr)
        Fte, _ = features(model, te)
        rows.append(dict(seed=s, m1=m1_eval(Ftr, Fte, tr, te, mice)))
    res["baselines"]["untrained GRU"] = rows

    def kinfeat(rs):
        return np.stack([np.concatenate([r["X"], r["U"][PREP:]], 1) for r in rs])
    res["baselines"]["kinematics"] = [dict(seed=0, m1=m1_eval(kinfeat(tr), kinfeat(te), tr, te, mice))]
    res["ceiling"] = ceiling(te, mice, np.random.default_rng(3))
    json.dump(res, OUT.open("w"), indent=1)
    report(res)
    figure(res)


def summarise(rows, key):
    return float(np.median([np.median([v[key] for v in r["m1"].values()]) for r in rows]))


def report(res):
    print("\nheld-out M1 prediction (ridge from frozen features), median over mice and seeds")
    print(f"   noise ceiling (held-out average, split-half): "
          f"{np.median(list(res['ceiling'].values())):.3f}  per mouse {res['ceiling']}")
    print(f"   {'model':16s}{'musc R2':>9}{'corr avg':>10}{'R2 avg oc':>11}{'R2 avg':>9}{'R2 reach':>10}"
          "   corr per mouse")
    for name, rows in list(res["conds"].items()) + list(res["baselines"].items()):
        mr = np.median([r["musc_r2"] for r in rows]) if "musc_r2" in rows[0] else float("nan")
        pm = {m: np.median([r["m1"][m]["corr_avg"] for r in rows if m in r["m1"]]) for m in rows[0]["m1"]}
        print(f"   {name:16s}{mr:9.3f}{summarise(rows, 'corr_avg'):10.3f}{summarise(rows, 'r2_avg_oc'):11.3f}"
              f"{summarise(rows, 'r2_avg'):9.3f}{summarise(rows, 'r2'):10.3f}   "
              + " ".join(f"M{m} {v:+.2f}" for m, v in pm.items()))


def figure(res):
    names = list(res["conds"]) + list(res["baselines"])
    rowsets = [res["conds"][n] for n in res["conds"]] + [res["baselines"][n] for n in res["baselines"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    for i, rows in enumerate(rowsets):
        v = [np.median([x["corr_avg"] for x in r["m1"].values()]) for r in rows]
        ax.scatter([i] * len(v), v, color="#2b8cbe" if i < len(res["conds"]) else "#999")
        ax.plot([i - .3, i + .3], [np.median(v)] * 2, color="k")
    ax.axhline(np.median(list(res["ceiling"].values())), color="r", ls="--", lw=1, label="noise ceiling")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("held-out M1 corr (reach average, offsets removed)")
    ax.legend(fontsize=8, frameon=False)
    ax = axes[1]
    for n in res["conds"]:
        rows = res["conds"][n]
        ax.scatter([np.median([r["musc_r2"] for r in rows])],
                   [np.median([np.median([x["corr_avg"] for x in r["m1"].values()]) for r in rows])], s=40)
        ax.annotate(n, (np.median([r["musc_r2"] for r in rows]),
                        np.median([np.median([x["corr_avg"] for x in r["m1"].values()]) for r in rows])), fontsize=8)
    ax.set_xlabel("muscle test R² (task)")
    ax.set_ylabel("held-out M1 corr (reach average)")
    ax.set_title("task vs M1 trade-off", loc="left", fontsize=10)
    for a in axes:
        a.grid(alpha=.2)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"m1_regularised.{ext}", dpi=140, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
