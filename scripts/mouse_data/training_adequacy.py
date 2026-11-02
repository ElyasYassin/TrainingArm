"""
training_adequacy.py
====================
Were the delay-50 networks trained badly, and is that why they don't reproduce
M1's "failed reaches are more tangled" effect (success_vs_fail.py)?

  A  fit        train / val / test R^2 of the 20 strict delay-50 checkpoints per
                architecture (train >> test = overfitting, train ~ test and low =
                underfitting), and R^2 split by reach outcome on the held-out
                (val+test) and training reaches: do the nets fit failures worse?
  B  duration   M1 failures are shorter reaches, and tangling tracks duration.
                B1 success vs failure on duration-MATCHED pairs (caliper 60 /
                100 ms, null = swap labels within pairs);
                B2 short vs long reaches regardless of outcome (median split,
                null = 1000 random half-splits), all reaches / failures only /
                successes only. Same tests on kinematics, muscles and nets.
  C  capacity   retrain delay-50 GRU+lin, LSTM, MLP at widths 32 / 512 and at 128
                for a fixed 600 epochs with NO early stopping (5 seeds each);
                their fit and success-vs-failure tangling difference against
                the standard width-128 early-stopped nets.

Tangling: as success_vs_fail.py default (K 6, eps 0.1, median, M1 raw Hz, others
range-normalised); equal-n group averages, log tangling, failure minus success.

Output: training_adequacy.json, figures_mouse_ephys/training_adequacy.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python training_adequacy.py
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
from scipy.stats import norm as zdist
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import arch_common                                                     # noqa: E402
from arch_common import (MuscleRNN, MuscleGRULinear, MusclePureRNN,     # noqa: E402
                         MuscleMLP, MuscleLSTM, DEVICE, load_reaches_by_mouse, neural_mice)
from arch_cue_train import (delayed_only_inputs, masked_loss, evaluate,  # noqa: E402
                            PREP, LR, BATCH, EPOCHS, PATIENCE_LR, PATIENCE_STOP)
from arch_rotation_corr import resample                                # noqa: E402
from m1_alignment_fix import REACHES_RAW, FPS                          # noqa: E402
from tangling_robust import tangling                                   # noqa: E402
from tangling_compare import rangenorm                                 # noqa: E402

SEEDS20 = json.load(open(HERE / "arch_seeds.json"))["seeds"]
SEEDS = SEEDS20[:5]
CLS = {"rnn": MuscleRNN, "gru_linear": MuscleGRULinear, "lstm": MuscleLSTM,
       "pure_rnn": MusclePureRNN, "mlp": MuscleMLP}
LAB = {"rnn": "GRU+MLP", "gru_linear": "GRU+lin", "lstm": "LSTM", "pure_rnn": "vanilla RNN", "mlp": "MLP"}
CAP_ARCHS = ["gru_linear", "lstm", "mlp"]
CAP_VARIANTS = [("w32", 32, True), ("w512", 512, True), ("w128_600ep", 128, False)]
CKDIR = HERE / "adequacy_ckpt"
OUT = HERE / "training_adequacy.json"
FIG = HERE / "figures_mouse_ephys"
V = (6, 0.1, "median")
N_DRAW, N_PERM, N_PERM_NET = 200, 500, 100
rng = np.random.default_rng(23)
G2K = {int(REACHES_RAW["index"][k]): k for k in REACHES_RAW["index"]}


def outcome(g):
    return str(REACHES_RAW["behaviors"][G2K[g]])


def duration_ms(g):
    k = G2K[g]
    return (REACHES_RAW["reachEnd"][k] - REACHES_RAW["reachInit"][k]) / FPS * 1000


# ------------------------------------------------------------------ tangling helpers
def logT(R, idx, name):
    A = R[idx].mean(0)
    return np.log(tangling(A if name == "M1" else rangenorm(A), *V))


def stouffer(rows):
    z = [np.sign(r["diff"]) * zdist.isf(r["p"] / 2) for r in rows]
    Z = float(np.sum(z) / np.sqrt(len(z)))
    return dict(Z=Z, p=float(2 * zdist.sf(abs(Z))), k=len(z))


def group_test(R, a, b, name, n_perm, draws=N_DRAW):
    """equal-n difference logT(b) - logT(a); null = shuffled labels."""
    n = min(len(a), len(b))

    def diff(a_, b_, d):
        return float(np.mean([logT(R, rng.choice(b_, n, replace=False), name)
                              - logT(R, rng.choice(a_, n, replace=False), name) for _ in range(d)]))
    obs = diff(a, b, draws)
    pool = np.concatenate([a, b])
    null = []
    for _ in range(n_perm):
        p = rng.permutation(pool)
        null.append(diff(p[:len(a)], p[len(a):], 10))
    null = np.array(null)
    return dict(diff=obs, p=float((np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1)),
                null_sd=float(null.std()), n=int(n))


def match_pairs(dur, fail, caliper):
    """greedy nearest-duration matching, longest failures first (they overlap successes)."""
    s_idx = list(np.where(~fail)[0])
    pairs = []
    for f in sorted(np.where(fail)[0], key=lambda i: -dur[i]):
        if not s_idx:
            break
        j = min(s_idx, key=lambda i: abs(dur[i] - dur[f]))
        if abs(dur[j] - dur[f]) <= caliper:
            pairs.append((j, f))
            s_idx.remove(j)
    return np.array(pairs, int).reshape(-1, 2)


def paired_test(R, pairs, name, n_perm):
    """logT(failures) - logT(matched successes); null = swap labels within pairs."""
    obs = logT(R, pairs[:, 1], name) - logT(R, pairs[:, 0], name)
    null = []
    for _ in range(n_perm):
        sw = rng.random(len(pairs)) < .5
        P = np.where(sw[:, None], pairs[:, ::-1], pairs)
        null.append(logT(R, P[:, 1], name) - logT(R, P[:, 0], name))
    null = np.array(null)
    return dict(diff=float(obs), p=float((np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1)),
                null_sd=float(null.std()), n=int(len(pairs)))


def split_test(R, idx, dur, name, n_rand):
    """short half minus long half (median split by duration) vs random half-splits."""
    o = idx[np.argsort(dur[idx])]
    h = len(o) // 2
    obs = logT(R, o[:h], name) - logT(R, o[-h:], name)
    null = []
    for _ in range(n_rand):
        p = rng.permutation(o)
        null.append(logT(R, p[:h], name) - logT(R, p[h:2 * h], name))
    null = np.array(null)
    return dict(diff=float(obs), p=float((np.sum(np.abs(null) >= abs(obs)) + 1) / (n_rand + 1)),
                null_sd=float(null.std()), n=int(h))


# ------------------------------------------------------------------ data / nets
def load_data():
    D = pickle.load(open(HERE / "within_mouse_split_cache.pkl", "rb"))
    mice, gids = D["mice"], D["gids"]
    bm = load_reaches_by_mouse(keep_mice=neural_mice())
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    Xm = {m: np.stack([scaler.transform(bm[m][g][0]).astype(np.float32) for g in gids[m]]) for m in mice}
    look = {g: v for d in bm.values() for g, v in d.items()}
    meta = json.load(open(HERE / "arch_train_v2.json"))
    split = {}
    for part in ("train", "val", "test"):
        gl = [g for g in meta["split"][part] if g in look]
        X = np.stack([scaler.transform(look[g][0]).astype(np.float32) for g in gl])
        Y = np.stack([look[g][1] for g in gl]).astype(np.float32)
        split[part] = (gl, delayed_only_inputs(X, 50), Y)
    sysd = {k: D["sys"][k] for k in ("M1", "kinematics", "muscles")}
    return mice, gids, Xm, split, sysd


def make_net(tag, width, in_sz, out_sz):
    prev = arch_common.HIDDEN_SIZE
    arch_common.HIDDEN_SIZE = width
    try:
        return CLS[tag](in_sz, out_sz).to(DEVICE)
    finally:
        arch_common.HIDDEN_SIZE = prev


def train_net(tag, width, seed, early, split, ckpt):
    U, Y = (torch.from_numpy(v) for v in split["train"][1:])
    Uva, Yva = (torch.from_numpy(v).to(DEVICE) for v in split["val"][1:])
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_net(tag, width, U.shape[-1], Y.shape[-1])
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        return model, None
    g = torch.Generator().manual_seed(seed)
    tr = DataLoader(TensorDataset(U, Y), batch_size=BATCH, shuffle=True, generator=g)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=PATIENCE_LR, factor=0.5)
    crit = nn.MSELoss()
    best, since, curve = float("inf"), 0, []
    for ep in range(1, EPOCHS + 1):
        model.train()
        for ub, yb in tr:
            ub, yb = ub.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = masked_loss(model, ub, yb, crit)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        v = evaluate(model, Uva, Yva, crit)
        sched.step(v)
        curve.append(v)
        if v < best:
            best, since = v, 0
            if early:
                torch.save(model.state_dict(), ckpt)
        else:
            since += 1
        if early and since >= PATIENCE_STOP:
            break
    if not early:
        torch.save(model.state_dict(), ckpt)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    return model, dict(epochs=len(curve), best_ep=int(np.argmin(curve)) + 1)


def r2_parts(model, split):
    """R^2 (1 - MSE / variance about the training mean) per part and per outcome."""
    crit = nn.MSELoss(reduction="none")
    Ytr = torch.from_numpy(split["train"][2]).to(DEVICE)
    mu = Ytr.reshape(-1, Ytr.shape[-1]).mean(0)
    model.eval()
    out, per = {}, {}
    for part, (gl, U, Y) in split.items():
        U, Y = torch.from_numpy(U).to(DEVICE), torch.from_numpy(Y).to(DEVICE)
        with torch.no_grad():
            se = crit(model(U)[:, PREP:], Y).mean((1, 2)).cpu().numpy()
        var = ((Y - mu) ** 2).mean((1, 2)).cpu().numpy()
        out[part] = float(1 - se.mean() / var.mean())
        grp = "train" if part == "train" else "heldout"
        for g, a, b in zip(gl, se, var):
            o = "success" if outcome(g) == "success" else "failure"
            per.setdefault(grp, {}).setdefault(o, [[], []])
            per[grp][o][0].append(a)
            per[grp][o][1].append(b)
    for grp in per:
        for o, (a, b) in per[grp].items():
            out[f"{grp}_{o}"] = float(1 - np.mean(a) / np.mean(b))
            out[f"{grp}_{o}_n"] = len(a)
    return out


def hidden(model, tag, Xm, mice):
    model.eval()
    H = {}
    for m in mice:
        Ut = torch.from_numpy(delayed_only_inputs(Xm[m], 50)).to(DEVICE)
        with torch.no_grad():
            h = (model._hidden(Ut) if tag == "mlp" else model.rnn(Ut)[0]).cpu().numpy()[:, PREP:]
        H[m] = np.stack([resample(x) for x in h]).astype(np.float32)
    return H


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    mice, gids, Xm, split, S = load_data()
    fail = {m: np.array([outcome(g) != "success" for g in gids[m]]) for m in mice}
    dur = {m: np.array([duration_ms(g) for g in gids[m]]) for m in mice}
    sv = [m for m in mice if fail[m].sum() >= 3 and (~fail[m]).sum() >= 3]
    res = {"mice": mice, "sv_mice": sv,
           "durations": {m: dict(success=sorted(map(float, dur[m][~fail[m]])),
                                 failure=sorted(map(float, dur[m][fail[m]]))) for m in mice}}

    # ---- A: fit of the 20 strict checkpoints
    print("A  fit", flush=True)
    A = {}
    for tag in CLS:
        rows = []
        for s in SEEDS20:
            n = make_net(tag, 128, split["train"][1].shape[-1], split["train"][2].shape[-1])
            n.load_state_dict(torch.load(HERE / f"arch_fb50only_{tag}_seed{s}.pt",
                                         map_location=DEVICE, weights_only=True))
            rows.append(r2_parts(n, split))
        A[tag] = {k: [r[k] for r in rows] for k in rows[0]}
    res["A_fit"] = A

    # ---- B: duration control
    print("B  duration", flush=True)
    nets_std = {}
    for tag in CLS:
        for s in SEEDS:
            n = make_net(tag, 128, 18, 21)
            n.load_state_dict(torch.load(HERE / f"arch_fb50only_{tag}_seed{s}.pt",
                                         map_location=DEVICE, weights_only=True))
            nets_std[f"{tag}|{s}"] = hidden(n, tag, Xm, mice)
    B = {"unmatched": {}, "matched": {}, "split": {}}
    for m in sv:
        a, b = np.where(~fail[m])[0], np.where(fail[m])[0]
        B["unmatched"][m] = {nm: group_test(S[nm][m], a, b, nm, N_PERM if nm == "M1" else 200)
                             for nm in S}
    for cal in (60, 100):
        B["matched"][cal] = {}
        for m in sv:
            P = match_pairs(dur[m], fail[m], cal)
            if len(P) < 3:
                B["matched"][cal][m] = {"n": int(len(P))}
                continue
            r = {nm: paired_test(S[nm][m], P, nm, N_PERM) for nm in S}
            r["nets"] = {k: paired_test(H[m], P, k, 200)["diff"] for k, H in nets_std.items()}
            r["dur_fail"] = float(np.median(dur[m][P[:, 1]]))
            r["dur_succ"] = float(np.median(dur[m][P[:, 0]]))
            B["matched"][cal][m] = r
    for which in ("all", "failures", "successes"):
        B["split"][which] = {}
        for m in mice:
            idx = {"all": np.arange(len(dur[m])), "failures": np.where(fail[m])[0],
                   "successes": np.where(~fail[m])[0]}[which]
            if len(idx) < 8:
                continue
            B["split"][which][m] = {nm: split_test(S[nm][m], idx, dur[m], nm, 1000 if nm == "M1" else 300)
                                    for nm in S}
    res["B_duration"] = B
    print(f"   {time.time() - t0:.0f}s", flush=True)

    # ---- C: capacity / training length
    print("C  capacity", flush=True)
    CKDIR.mkdir(exist_ok=True)
    C = {}
    for tag in CAP_ARCHS:
        for vname, width, early in [("w128", 128, True)] + CAP_VARIANTS:
            rows = []
            for s in SEEDS:
                if vname == "w128":
                    n = make_net(tag, 128, 18, 21)
                    n.load_state_dict(torch.load(HERE / f"arch_fb50only_{tag}_seed{s}.pt",
                                                 map_location=DEVICE, weights_only=True))
                    info = None
                else:
                    n, info = train_net(tag, width, s, early, split, CKDIR / f"fb50only_{tag}_{vname}_seed{s}.pt")
                H = hidden(n, tag, Xm, mice)
                sf = {m: group_test(H[m], np.where(~fail[m])[0], np.where(fail[m])[0], "net", N_PERM_NET, 60)
                      for m in sv}
                rows.append(dict(seed=s, fit=r2_parts(n, split), train_info=info, sf=sf,
                                 stouffer=stouffer(list(sf.values()))))
            C[f"{tag}|{vname}"] = rows
            print(f"   {tag} {vname}: test R2 {np.median([r['fit']['test'] for r in rows]):.3f}  "
                  f"sf Z {np.median([r['stouffer']['Z'] for r in rows]):+.2f}  ({time.time() - t0:.0f}s)",
                  flush=True)
    res["C_capacity"] = C
    res["M1_unmatched_stouffer"] = stouffer([B["unmatched"][m]["M1"] for m in sv])
    json.dump(res, OUT.open("w"), indent=1, default=float)
    report(res)
    figure(res)


def report(res):
    A, B, C = res["A_fit"], res["B_duration"], res["C_capacity"]
    md = lambda x: float(np.median(x))  # noqa: E731
    print("\nA  fit of the 20 strict delay-50 nets (median over seeds)")
    print(f"   {'arch':10s}{'train':>7}{'val':>7}{'test':>7}   held-out succ / fail      train succ / fail")
    for t, r in A.items():
        print(f"   {LAB[t]:10s}{md(r['train']):7.3f}{md(r['val']):7.3f}{md(r['test']):7.3f}"
              f"   {md(r['heldout_success']):.3f} / {md(r['heldout_failure']):.3f} "
              f"(n {r['heldout_success_n'][0]}/{r['heldout_failure_n'][0]})"
              f"   {md(r['train_success']):.3f} / {md(r['train_failure']):.3f}")
    print("\nB  log tangling, failure - success")
    print(f"   unmatched M1 Stouffer: Z {res['M1_unmatched_stouffer']['Z']:+.2f} p {res['M1_unmatched_stouffer']['p']:.3f}")
    for cal, rows in B["matched"].items():
        ok = [m for m, r in rows.items() if "M1" in r]
        print(f"   duration-matched, caliper {cal} ms:")
        for m in rows:
            r = rows[m]
            if "M1" not in r:
                print(f"     M{m}: only {r['n']} pairs")
                continue
            nets = np.mean(list(r["nets"].values()))
            print(f"     M{m}: {r['M1']['n']} pairs, dur fail {r['dur_fail']:.0f} / succ {r['dur_succ']:.0f} ms  "
                  f"M1 {r['M1']['diff']:+.2f} p {r['M1']['p']:.3f}   kin {r['kinematics']['diff']:+.2f}  "
                  f"musc {r['muscles']['diff']:+.2f}  nets(mean) {nets:+.2f}")
        if ok:
            st = stouffer([rows[m]["M1"] for m in ok])
            print(f"     M1 Stouffer Z {st['Z']:+.2f} p {st['p']:.3f} over {st['k']} mice")
    print("   duration split, short - long (positive = short reaches more tangled):")
    for which, rows in B["split"].items():
        if not rows:
            continue
        st = stouffer([r["M1"] for r in rows.values()])
        print(f"     {which:10s} M1 " + "  ".join(f"M{m} {r['M1']['diff']:+.2f}" for m, r in rows.items())
              + f"   Stouffer Z {st['Z']:+.2f} p {st['p']:.3f}   kin Z "
              f"{stouffer([r['kinematics'] for r in rows.values()])['Z']:+.2f}")
    print("\nC  capacity / training length (median over 5 seeds)")
    for k, rows in C.items():
        fit = [r["fit"] for r in rows]
        ep = [r["train_info"]["best_ep"] for r in rows if r["train_info"]]
        print(f"   {k:22s} train {md([f['train'] for f in fit]):.3f} test {md([f['test'] for f in fit]):.3f}  "
              f"fail-succ Stouffer Z {md([r['stouffer']['Z'] for r in rows]):+.2f} "
              f"(sig seeds {sum(r['stouffer']['p'] < .05 and r['stouffer']['Z'] > 0 for r in rows)}/5)"
              + (f"  best ep {md(ep):.0f}" if ep else ""))


def figure(res):
    A, B, C = res["A_fit"], res["B_duration"], res["C_capacity"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    ax = axes[0]
    for i, (t, r) in enumerate(A.items()):
        for j, (k, c) in enumerate([("train", "#555"), ("test", "#2b8cbe"),
                                    ("heldout_success", "#1b7837"), ("heldout_failure", "#c51b7d")]):
            x = i + (j - 1.5) * .18
            ax.bar(x, np.median(r[k]), .17, color=c, label=k.replace("heldout_", "held-out ") if i == 0 else None)
            ax.scatter([x] * len(r[k]), r[k], s=3, color="k", zorder=5)
    ax.set_xticks(range(len(A)))
    ax.set_xticklabels([LAB[t] for t in A])
    ax.set_ylabel("R²")
    ax.set_title("A  fit: train vs test, and held-out by outcome", loc="left", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False)
    ax = axes[1]
    rows_u = B["unmatched"]
    cals = list(B["matched"])
    for i, m in enumerate(res["sv_mice"]):
        ax.plot(i - .2, rows_u[m]["M1"]["diff"], "o", color="k", label="unmatched" if i == 0 else None)
        for j, cal in enumerate(cals):
            r = B["matched"][cal].get(m, {})
            if "M1" in r:
                ax.plot(i + .2 * j, r["M1"]["diff"], "s", color=["#d1660d", "#2b8cbe"][j],
                        label=f"duration-matched ±{cal} ms" if i == 0 else None)
                ax.text(i + .2 * j, r["M1"]["diff"], f" {r['M1']['n']}", fontsize=6.5, va="center")
        if m in B["split"]["all"]:
            ax.plot(i + .45, B["split"]["all"][m]["M1"]["diff"], "^", color="#777",
                    label="short − long (any outcome)" if i == 0 else None)
    ax.axhline(0, color="#888", lw=1)
    ax.set_xticks(range(len(res["sv_mice"])))
    ax.set_xticklabels([f"M{m}" for m in res["sv_mice"]])
    ax.set_ylabel("M1 log tangling difference")
    ax.set_title("B  M1 failure − success, with duration controlled", loc="left", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    ax = axes[2]
    keys = list(C)
    for i, k in enumerate(keys):
        z = [r["stouffer"]["Z"] for r in C[k]]
        te = np.median([r["fit"]["test"] for r in C[k]])
        ax.scatter([i] * len(z), z, color="#2b8cbe" if "mlp" not in k else "#d1660d", s=14)
        ax.text(i, max(z) + .25, f"R² {te:.2f}", ha="center", fontsize=6.5, rotation=90, va="bottom")
    ax.axhline(res["M1_unmatched_stouffer"]["Z"], color="k", ls="--", lw=1, label="M1 (unmatched)")
    ax.axhline(0, color="#888", lw=1)
    ax.axhspan(-1.96, 1.96, color="#eee", zorder=0)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([k.replace("|", "\n").replace("gru_linear", "GRU+lin") for k in keys], fontsize=7)
    ax.set_ylabel("failure − success, Stouffer Z (per seed)")
    ax.set_title("C  bigger / longer-trained nets", loc="left", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=.2)
    fig.suptitle("Delay 50: is the success/failure miss a training problem?", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"training_adequacy.{ext}", dpi=140, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
