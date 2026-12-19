"""
new_sims_nets.py
================
Inference-only check: the EXISTING delay-50 / delay-100 networks (trained on the old
SimulationResults, v2 reaches, 6 mice) run on the NEW OpenSim delivery for 13 mice.
Do the network-level claims survive the data change before anything is retrained?

  - gated nets come closest to M1 tangling (M1 < gated < vanilla < MLP)
  - training lowers tangling vs the same-seed untrained net
  - every net stays above M1

Inputs: each new reach's 18-dim kinematics, resampled from 71 to the 89-step grid the
nets were trained on (3.79 ms/step, so delay_steps is unchanged), scaled with the
old arch_scaler_v2.pkl. Muscle targets resampled the same way, for the fit check.
For comparison the same nets are run on the OLD sims (6 mice, v2 reaches) and on
the NEW sims restricted to those same reaches.

Hidden states: movement period (t >= PREP), resampled to 50, averaged per mouse,
range-normalised; tangling = tangling_robust.tangling (K 6, alpha .1, median); the
other metrics = new_sims_metrics.metrics. M1 per mouse from new_sims_metrics.json.

--retrained: use the networks retrained on the new sims (newsims_train.py,
newsims_ckpt/), their scaler, the native 71-step grid and the 4.762 ms step; the
old-sims data set is dropped.

Output: new_sims_nets.json  (--retrained: new_sims_nets_retrained.json)
Run:    cd scripts/mouse_data && conda run -n myosuite python new_sims_nets.py [--retrained]
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import arch_common                                                     # noqa: E402
from arch_common import DEVICE                                         # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from reach_quality import keep_gids                                    # noqa: E402
from tangling_compare import CLS, rangenorm, inputs_for                # noqa: E402
from new_sims_metrics import metrics, NEW, OLD, DROP, OLD_MICE         # noqa: E402

CONDS = {"fb50only": "arch_fb50only", "fb100only": "arch_fb100only"}
ARCHS = ["rnn", "gru_linear", "lstm", "pure_rnn", "mlp"]
LAB = {"rnn": "GRU+MLP", "gru_linear": "GRU+lin", "lstm": "LSTM", "pure_rnn": "vanilla", "mlp": "MLP"}
GATED = {"rnn", "gru_linear", "lstm"}
SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"][:20]
T_NET = 89
FEEDBACK = sys.argv[sys.argv.index("--feedback") + 1] if "--feedback" in sys.argv else "kin"
NEWONLY = "--newonly" in sys.argv            # nets retrained on reviewed reaches of the 7 new mice
REVIEWED = "--reviewed" in sys.argv or NEWONLY or FEEDBACK != "kin"  # nets retrained on reviewed reaches
RETRAINED = "--retrained" in sys.argv or REVIEWED
CKDIR = (HERE / ("newsims_ckpt_newonly" if NEWONLY else f"newsims_ckpt_fb_{FEEDBACK}" if FEEDBACK != "kin"
                 else "newsims_ckpt_reviewed" if REVIEWED else "newsims_ckpt")
         if RETRAINED else HERE)
SFX = ("_newonly" if NEWONLY else f"_fb_{FEEDBACK}" if FEEDBACK != "kin" else "_reviewed" if REVIEWED
       else "_retrained" if RETRAINED else "")
if RETRAINED:
    import arch_cue_train as ACT
    from newsims_train import STEP_MS_NEW
    ACT.STEP_MS = STEP_MS_NEW          # delay_steps for inputs_for
    T_NET = None                        # native grid
KEYS = ["tangling", "r2_skew", "rgr", "eigscore", "antisym", "circ"]


def load(sim_dir, mice):
    arch_common.SIM_DIR = sim_dir
    bm = arch_common.load_reaches_by_mouse(keep_mice=set(mice))
    if FEEDBACK != "kin" and sim_dir.name == "cortical_data_jesse_11626":
        from newsims_train import apply_feedback
        bm = apply_feedback(bm, FEEDBACK)
    return bm


def prep(bm, sets, scaler):
    X, Y = {}, {}
    for m, gids in sets.items():
        rs = (lambda a: a) if T_NET is None else (lambda a: resample(a, T_NET))
        X[m] = np.stack([scaler.transform(rs(bm[m][g][0])).astype(np.float32) for g in gids])
        Y[m] = np.stack([rs(bm[m][g][1]).astype(np.float32) for g in gids])
    return X, Y


def run_net(net, tag, cond, X):
    U, off = inputs_for(cond, X)
    with torch.no_grad():
        Ut = torch.from_numpy(U).to(DEVICE)
        H = (net._hidden(Ut) if tag == "mlp" else net.rnn(Ut)[0]).cpu().numpy()
        P = net(Ut).cpu().numpy()
    return H[:, off:], P[:, off:]


def r2(P, Y):
    P, Y = P.reshape(-1, Y.shape[-1]), Y.reshape(-1, Y.shape[-1])
    return float(1 - np.sum((P - Y) ** 2) / np.sum((Y - Y.mean(0)) ** 2))


def evaluate(datasets):
    """datasets: {name: (X, Y)} -> {name: {cond|tag|trained/untrained|seed: {mouse: metrics}}}"""
    part = HERE / f"new_sims_nets{SFX}_partial.pkl"
    out = pickle.load(open(part, "rb")) if part.exists() else {}
    for name in datasets:
        out.setdefault(name, {})
    Mo = 21
    for cond, prefix in CONDS.items():
        for tag in ARCHS:
            todo = {n: v for n, v in datasets.items()
                    if not all(f"{cond}|{tag}|trained|{s}" in out[n] for s in SEEDS)}
            if not todo:
                print(f"   {cond} {tag} cached", flush=True)
                continue
            for s in SEEDS:
                for state in ("trained", "untrained"):
                    if state == "untrained" and tag == "gru_linear":
                        continue                       # identical GRU to untrained rnn
                    torch.manual_seed(s)
                    any_X = next(iter(datasets.values()))[0]
                    U0, _ = inputs_for(cond, next(iter(any_X.values()))[:1])
                    net = CLS[tag](U0.shape[-1], Mo).to(DEVICE)
                    if state == "trained":
                        net.load_state_dict(torch.load(CKDIR / f"{prefix}_{tag}_seed{s}.pt",
                                                       map_location=DEVICE, weights_only=True))
                    net.eval()
                    for name, (X, Y) in todo.items():
                        per = {}
                        for m in X:
                            H, P = run_net(net, tag, cond, X[m])
                            A = rangenorm(np.mean([resample(h) for h in H], 0))
                            d = metrics(A, False)
                            if state == "trained":
                                d["fit_r2"] = r2(P, Y[m])
                            per[m] = d
                        out[name][f"{cond}|{tag}|{state}|{s}"] = per
            pickle.dump(out, open(part, "wb"))
            print(f"   {cond} {tag} done", flush=True)
    return out


def summarise(nets, m1, mice):
    """Per group: per-seed value = median over mice; then median over seeds."""
    S = {}
    for cond in CONDS:
        for tag in ARCHS:
            for state in ("trained", "untrained"):
                ut = "rnn" if (state == "untrained" and tag == "gru_linear") else tag
                rows = [nets[f"{cond}|{ut}|{state}|{s}"] for s in SEEDS]
                g = {}
                for k in KEYS + (["fit_r2"] if state == "trained" else []):
                    per_seed = np.array([np.median([r[m][k] for m in mice]) for r in rows])
                    g[k] = dict(median=float(np.median(per_seed)), per_seed=per_seed.tolist())
                tang = np.array([[r[m]["tangling"] for m in mice] for r in rows])     # seeds x mice
                g["n_mice_above_M1"] = int(np.sum(np.median(tang, 0) > np.array([m1[m] for m in mice])))
                g["fold_M1"] = float(g["tangling"]["median"] / np.median([m1[m] for m in mice]))
                S[f"{cond}|{tag}|{state}"] = g
            tr = np.array(S[f"{cond}|{tag}|trained"]["tangling"]["per_seed"])
            un = np.array(S[f"{cond}|{tag}|untrained"]["tangling"]["per_seed"])
            S[f"{cond}|{tag}|trained"]["vs_untrained"] = dict(
                ratio=float(np.median(tr / un)), n_lower=int(np.sum(tr < un)), p=float(wilcoxon(tr, un).pvalue))
    return S


def main():
    scaler = pickle.load(open(CKDIR / "scaler.pkl" if RETRAINED else HERE / "arch_scaler_v2.pkl", "rb"))
    R = json.load(open(HERE / "new_sims_metrics.json"))
    mice = sorted({p.name for p in NEW.iterdir() if p.is_dir()} - DROP, key=int)
    old6 = sorted(OLD_MICE, key=int)
    bn = load(NEW, mice)
    bo = load(OLD, old6)
    v2 = keep_gids("v2")
    s_all = {m: sorted(bn[m]) for m in mice}
    s_v2 = {m: sorted(g for g in bn[m] if g in v2 and g in bo[m]) for m in old6}
    from new_sims_metrics import screened
    keep, _ = screened()
    s_auto = {m: sorted(g for g in bn[m] if g in keep) for m in mice}
    data = {"new_all13": prep(bn, s_all, scaler),
            "new_v2_6": prep(bn, s_v2, scaler),
            "new_auto13": prep(bn, s_auto, scaler)}
    if not RETRAINED:
        data["old_v2_6"] = prep(bo, s_v2, scaler)
    del bn, bo
    nets = evaluate(data)
    res = {"mice13": mice, "mice6": old6, "groups": {}}
    m1_all = {m: R["per_mouse"][f"all|{m}"]["M1"]["tangling"] for m in mice}
    m1_v2 = {m: R["per_mouse"][f"v2|{m}"]["M1"]["tangling"] for m in old6}
    m1_auto = {m: R["per_mouse"][f"auto|{m}"]["M1"]["tangling"] for m in mice}
    for name, mm, m1 in (("new_all13", mice, m1_all), ("new_v2_6", old6, m1_v2), ("old_v2_6", old6, m1_v2),
                         ("new_auto13", mice, m1_auto)):
        if name not in nets:
            continue
        res["groups"][name] = summarise(nets[name], m1, mm)
        res["groups"][name]["M1_tangling_median"] = float(np.median(list(m1.values())))
    sfx = SFX
    json.dump(res, open(HERE / f"new_sims_nets{sfx}.json", "w"), indent=1)
    pickle.dump(nets, open(HERE / f"new_sims_nets{sfx}_raw.pkl", "wb"))
    report(res)


def report(res):
    for name, title in (("new_all13", "NEW sims, all reaches, 13 mice"),
                        ("new_v2_6", "NEW sims, v2 reaches, 6 old mice"),
                        ("old_v2_6", "OLD sims, v2 reaches, 6 old mice (what the nets were trained on)"),
                        ("new_auto13", "NEW sims, SCREENED reaches, 13 mice")):
        if name not in res["groups"]:
            continue
        G = res["groups"][name]
        print(f"\n=== {title}   M1 tangling median {G['M1_tangling_median']:.3f}")
        for cond in CONDS:
            print(f"  {cond}:  {'arch':8s} {'fit R2':>7s} {'tang':>7s} {'xM1':>6s} {'>M1':>4s} {'untr':>7s} {'ratio':>6s} {'lower':>6s} {'p':>8s} | {'R2skew':>6s} {'RGR':>5s} {'Ceig':>5s}")
            for tag in ARCHS:
                t, u = G[f"{cond}|{tag}|trained"], G[f"{cond}|{tag}|untrained"]
                v = t["vs_untrained"]
                print(f"           {LAB[tag]:8s} {t['fit_r2']['median']:7.3f} {t['tangling']['median']:7.3f} "
                      f"{t['fold_M1']:6.2f} {t['n_mice_above_M1']:4d} {u['tangling']['median']:7.3f} "
                      f"{v['ratio']:6.2f} {v['n_lower']:4d}/20 {v['p']:8.1e} | "
                      f"{t['r2_skew']['median']:6.3f} {t['rgr']['median']:5.2f} {t['eigscore']['median']:5.2f}")
            gated = [G[f"{cond}|{a}|trained"]["tangling"]["median"] for a in GATED]
            van, mlp = G[f"{cond}|pure_rnn|trained"]["tangling"]["median"], G[f"{cond}|mlp|trained"]["tangling"]["median"]
            print(f"           ordering M1 < gated(max {max(gated):.3f}) < vanilla {van:.3f} < MLP {mlp:.3f}: "
                  f"{G['M1_tangling_median'] < min(gated) and max(gated) < van < mlp}")


if __name__ == "__main__":
    main()
