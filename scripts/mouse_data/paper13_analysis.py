"""
paper13_analysis.py
===================
All mouse numbers for the paper, on the 13-mouse OpenSim delivery (cortical_data_jesse_11626),
frame-reviewed reaches (reachQuality_reviewed.csv), networks of newsims_ckpt_fb_kinfix/
(14 kinematic inputs: the solver-locked radius_rot / wrist_angle channels removed).

Pipeline = new_sims_metrics / new_sims_nets / new_sims_noise (M1 raw smoothed rates, units
>= 1 spike/reach, onset + 1/3 s, 50 points; networks native 4.76 ms step, hidden states
resampled to 50 points and range-normalised; Russo Q, 6 PCs, eps 0.1, median over time).

  A  M1 vs its spike-time shuffle (100x), muscles, kinematics (14 inputs and all 18), proprio;
     point-by-point Q(t): fraction of time points with M1 Q(t) < muscle Q(t)
  B  networks: delays 0/25/50/100 ms x {GRU+MLP, GRU+lin, LSTM, vanilla, MLP, MLP-filter 20/50},
     20 seeds, trained and untrained (same init); tangling per mouse, held-out R^2 (seeds json);
     trained vs untrained (Wilcoxon over seeds); across-mouse Spearman with M1 (seed-median)
  C  noise robustness on the 80 held-out test reaches: white and smooth (19 ms) noise, sigma grid,
     20 draws, identical noise for all nets. rel_err = MSE(noisy - clean) / var(clean); R^2.
     Pre-specified tests (d50, sigma 0.2): each recurrent net vs MLP (Mann-Whitney, Holm);
     within-arch Spearman(tangling, rel_err) over seeds, Stouffer-combined. Filtered MLP vs
     recurrent nets (control).

Output: paper13_raw.pkl, paper13.json
Run:    cd scripts/mouse_data && conda run -n myosuite python paper13_analysis.py [--skip-noise]
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon, norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SKIP_NOISE = "--skip-noise" in sys.argv
ONLY_A = "--only-a" in sys.argv
REPORT = "--report" in sys.argv
_DEL = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--delays=")), None)
sys.argv = sys.argv[:1]

import arch_common                                                       # noqa: E402
import arch_cue_train as ACT                                             # noqa: E402
import newsims_train as NT                                               # noqa: E402
from arch_common import DEVICE, MuscleMLPSmooth, MuscleMLPSmooth50       # noqa: E402
from arch_rotation_corr import resample                                  # noqa: E402
from tangling_compare import CLS as _CLS, rangenorm                      # noqa: E402
from tangling_robust import tangling                                     # noqa: E402
from fixed_m1_compare import shuffle_counts                              # noqa: E402
from new_sims_metrics import screened, NEW, DROP, BIN, SIG_BINS, m1_counts, fast_resample, proprio  # noqa: E402
from explore_similarity import tang_full                                 # noqa: E402

NT.patch()                                   # 4.762 ms step for delays and the MLP filter
CK = HERE / "newsims_ckpt_fb_kinfix"
CLS = {**_CLS, "mlp_smooth20": MuscleMLPSmooth, "mlp_smooth50": MuscleMLPSmooth50}
ARCHS = ["rnn", "gru_linear", "lstm", "pure_rnn", "mlp", "mlp_smooth20", "mlp_smooth50"]
LAB = dict(rnn="GRU", gru_linear="GRU+lin", lstm="LSTM", pure_rnn="vanilla RNN", mlp="MLP",
           mlp_smooth20="MLP filter 20 ms", mlp_smooth50="MLP filter 50 ms")
RECUR = ["rnn", "gru_linear", "lstm", "pure_rnn"]
DELAYS = [int(x) for x in _DEL.split(",")] if _DEL else [0, 25, 50, 100]
SEEDS = ACT.SEEDS_ALL[:20]
KEEP_COLS = [i for i in range(18) if i not in (4, 5, 10, 11)]
N_SHUF = 100
SIGMAS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.8)
N_DRAWS = 20
PRIMARY = (50, 0.2)
SMOOTH_STEPS = 4
rng = np.random.default_rng(2611)


def tang(A, m1=False):
    return tangling(A if m1 else rangenorm(A), 6, 0.1, "median")


def run_net(net, tag, d, X):
    U = ACT.delayed_only_inputs(X, d)
    with torch.no_grad():
        Ut = torch.from_numpy(np.ascontiguousarray(U)).to(DEVICE)
        H = (net._hidden(Ut) if tag.startswith("mlp") else net.rnn(Ut)[0]).cpu().numpy()
        P = net(Ut).cpu().numpy()
    return H[:, ACT.PREP:], P[:, ACT.PREP:]


def build(tag, d, s, trained, n_in):
    torch.manual_seed(s)
    net = CLS[tag](n_in, 21).to(DEVICE)
    if trained:
        net.load_state_dict(torch.load(CK / f"arch_fb{d}only_{tag}_seed{s}.pt",
                                       map_location=DEVICE, weights_only=True))
    return net.eval()


def holm(p):
    order = sorted(p, key=p.get)
    out, run_max = {}, 0.0
    for k, t in enumerate(order):
        run_max = max(run_max, min(1.0, p[t] * (len(order) - k)))
        out[t] = run_max
    return out


def main():
    keep, src = screened()
    mice = sorted({p.name for p in NEW.iterdir() if p.is_dir()} - DROP, key=int)
    arch_common.SIM_DIR = NEW
    bm = arch_common.load_reaches_by_mouse(keep_mice=set(mice))
    sets = {m: sorted(g for g in bm[m] if g in keep) for m in mice}
    n_reach = {m: len(v) for m, v in sets.items()}
    scaler = pickle.load(open(CK / "scaler.pkl", "rb"))
    print(f"screen {src}; reaches {sum(n_reach.values())} {n_reach}", flush=True)
    R = {"mice": mice, "n_reach": n_reach, "sys": {}, "nets": {}, "noise": {}}

    # ------------------------------------------------------------- A: M1 and data systems
    Qt = {}
    for m in mice:
        Cs = m1_counts(m, sets[m])
        ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= 1.0)[0]
        Cs = [C[:, ku] for C in Cs]
        rate = lambda C: fast_resample(gaussian_filter1d(C / BIN, SIG_BINS, axis=0))
        A = np.mean([rate(C) for C in Cs], 0)
        sh = np.array([tang(np.mean([rate(shuffle_counts(C)) for C in Cs], 0), True) for _ in range(N_SHUF)])
        mus = np.mean([resample(bm[m][g][1]) for g in sets[m]], 0)
        k18 = np.mean([resample(bm[m][g][0]) for g in sets[m]], 0)
        P = [proprio(m, g) for g in sets[m]]
        pro = np.hstack([np.mean([resample(p[0]) for p in P], 0), np.mean([resample(p[1]) for p in P], 0)])
        R["sys"][m] = dict(n_units=len(ku), M1=tang(A, True), M1_shuf_median=float(np.median(sh)),
                           M1_shuf_pct=float(np.mean(sh <= tang(A, True))),
                           muscles=tang(mus), kin14=tang(k18[:, KEEP_COLS]), kin18=tang(k18), proprio=tang(pro))
        q1, qm = tang_full(A), tang_full(rangenorm(mus))
        Qt[m] = dict(m1=q1, mus=qm, frac_below=float(np.mean(q1 < qm)))
        s = R["sys"][m]
        print(f"M{m:>4s} n={n_reach[m]:3d} u={len(ku):3d}  M1 {s['M1']:.3f} (shuf {s['M1_shuf_median']:.3f}, "
              f"pct {s['M1_shuf_pct']:.2f})  mus {s['muscles']:.3f} kin14 {s['kin14']:.3f} pro {s['proprio']:.3f} "
              f"Q(t)<mus {Qt[m]['frac_below']:.2f}", flush=True)
    R["Qt"] = Qt
    if ONLY_A:
        pickle.dump(R, open(HERE / "paper13_rawA.pkl", "wb"))
        return

    # ------------------------------------------------------------- B: networks
    X = {m: np.stack([scaler.transform(bm[m][g][0][:, KEEP_COLS]).astype(np.float32) for g in sets[m]]) for m in mice}
    Y = {m: np.stack([bm[m][g][1] for g in sets[m]]).astype(np.float32) for m in mice}
    for d in DELAYS:
        js = json.load(open(CK / f"arch_fb{d}only_seeds.json"))
        for tag in ARCHS:
            for st in ("trained", "untrained"):
                if st == "untrained" and tag == "gru_linear":
                    continue
                for s in SEEDS:
                    net = build(tag, d, s, st == "trained", len(KEEP_COLS))
                    per = {}
                    for m in mice:
                        H, Pm = run_net(net, tag, d, X[m])
                        per[m] = tang(np.mean([resample(h) for h in H], 0))
                    R["nets"][f"{d}|{tag}|{st}|{s}"] = dict(
                        tang=per, test_r2=js[tag][str(s)]["test_r2"] if st == "trained" else None)
            tr = np.array([np.median(list(R["nets"][f"{d}|{tag}|trained|{s}"]["tang"].values())) for s in SEEDS])
            print(f"  d{d:3d} {LAB[tag]:17s} tangling {np.median(tr):.3f}  test R2 "
                  f"{np.median([R['nets'][f'{d}|{tag}|trained|{s}']['test_r2'] for s in SEEDS]):.3f}", flush=True)
        pickle.dump(R, open(HERE / "paper13_raw.pkl", "wb"))

    # ------------------------------------------------------------- C: noise robustness
    if not SKIP_NOISE:
        split = json.load(open(CK / "split.json"))["split"]
        look = {g: v for dd in bm.values() for g, v in dd.items()}
        gids = [g for g in split["test"] if g in look]
        T = min(look[g][0].shape[0] for g in gids)
        Xt = np.stack([scaler.transform(look[g][0][:T, KEEP_COLS]).astype(np.float32) for g in gids])
        Yt = np.stack([look[g][1][:T] for g in gids]).astype(np.float32)
        white = rng.standard_normal((N_DRAWS,) + Xt.shape).astype(np.float32)
        smooth = gaussian_filter1d(white, SMOOTH_STEPS, axis=2)
        smooth = (smooth / smooth.std()).astype(np.float32)
        var_y = float(((Yt - Yt.reshape(-1, 21).mean(0)) ** 2).mean())
        R["noise"]["n_test"] = len(gids)
        for kind, noise in (("white", white), ("smooth", smooth)):
            for d in DELAYS:
                for tag in ARCHS:
                    per = []
                    for s in SEEDS:
                        net = build(tag, d, s, True, len(KEEP_COLS))
                        clean = run_net(net, tag, d, Xt)[1]
                        v_clean = float(((clean - clean.reshape(-1, 21).mean(0)) ** 2).mean())
                        r2c = 1 - float(((clean - Yt) ** 2).mean()) / var_y
                        rel, r2n = [], []
                        for sg in SIGMAS:
                            e, r = [], []
                            for k in range(N_DRAWS):
                                noisy = run_net(net, tag, d, Xt + sg * noise[k])[1]
                                e.append(float(((noisy - clean) ** 2).mean()) / v_clean)
                                r.append(1 - float(((noisy - Yt) ** 2).mean()) / var_y)
                            rel.append(float(np.mean(e))); r2n.append(float(np.mean(r)))
                        per.append(dict(seed=s, r2_clean=r2c, rel_err=rel, r2=r2n))
                    R["noise"][f"{kind}|{d}|{tag}"] = per
                    i = SIGMAS.index(0.2)
                    print(f"  {kind:6s} d{d:3d} {LAB[tag]:17s} rel_err@0.2 {np.median([p['rel_err'][i] for p in per]):.4f}"
                          f"  R2@0.5 {np.median([p['r2'][SIGMAS.index(0.5)] for p in per]):.3f}", flush=True)
                pickle.dump(R, open(HERE / "paper13_raw.pkl", "wb"))
    pickle.dump(R, open(HERE / "paper13_raw.pkl", "wb"))
    summarise(R)


def seedmed(R, d, tag, st):
    return np.array([np.median(list(R["nets"][f"{d}|{tag}|{st}|{s}"]["tang"].values())) for s in SEEDS])


def summarise(R):
    mice = R["mice"]
    S = {"mice": len(mice), "reaches": int(sum(R["n_reach"].values()))}
    sysv = {k: np.array([R["sys"][m][k] for m in mice]) for k in ("M1", "M1_shuf_median", "muscles", "kin14", "kin18", "proprio", "n_units")}
    m1 = sysv["M1"]
    S["M1"] = dict(median=float(np.median(m1)), range=[float(m1.min()), float(m1.max())],
                   shuf_median=float(np.median(sysv["M1_shuf_median"])),
                   below_shuffle=int(sum(R["sys"][m]["M1_shuf_pct"] < 0.05 for m in mice)),
                   below_shuffle_median=int(np.sum(m1 < sysv["M1_shuf_median"])))
    for k in ("muscles", "kin14", "kin18", "proprio"):
        S[k] = dict(median=float(np.median(sysv[k])), fold=float(np.median(sysv[k] / m1)),
                    M1_below=int(np.sum(m1 < sysv[k])))
    S["Qt_all_points_below"] = int(sum(R["Qt"][m]["frac_below"] == 1.0 for m in mice))
    S["Qt_frac_below_median"] = float(np.median([R["Qt"][m]["frac_below"] for m in mice]))
    S["m1_vs_units"] = float(spearmanr(m1, sysv["n_units"])[0])
    S["m1_vs_reaches"] = float(spearmanr(m1, [R["n_reach"][m] for m in mice])[0])

    S["nets"] = {}
    for d in DELAYS:
        for tag in ARCHS:
            tr = seedmed(R, d, tag, "trained")
            ut = seedmed(R, d, "rnn" if tag == "gru_linear" else tag, "untrained")
            r2 = np.array([R["nets"][f"{d}|{tag}|trained|{s}"]["test_r2"] for s in SEEDS])
            per_mouse = np.median([[R["nets"][f"{d}|{tag}|trained|{s}"]["tang"][m] for m in mice] for s in SEEDS], 0)
            med_tr = np.median([[R["nets"][f"{d}|{tag}|trained|{s}"]["tang"][m] for m in mice] for s in SEEDS], 0)
            med_ut = np.median([[R["nets"][f"{d}|{'rnn' if tag == 'gru_linear' else tag}|untrained|{s}"]["tang"][m]
                                 for m in mice] for s in SEEDS], 0)
            S["nets"][f"{d}|{tag}"] = dict(
                trained=float(np.median(tr)), untrained=float(np.median(ut)), test_r2=float(np.median(r2)),
                n_lower=int(np.sum(tr < ut)), p_train=float(wilcoxon(tr, ut).pvalue),
                reduction=float(1 - np.median(tr / ut)), fold_M1=float(np.median(tr) / np.median(m1)),
                above_M1_mice=int(np.sum(per_mouse > m1)),
                rho_M1_trained=float(spearmanr(m1, med_tr)[0]), p_M1_trained=float(spearmanr(m1, med_tr)[1]),
                rho_M1_untrained=float(spearmanr(m1, med_ut)[0]), p_M1_untrained=float(spearmanr(m1, med_ut)[1]))
        # orderings over seeds (Mann-Whitney)
        g = {t: seedmed(R, d, t, "trained") for t in ARCHS}
        S["nets"][f"{d}|tests"] = {f"{a}<{b}": float(mannwhitneyu(g[a], g[b], alternative="less").pvalue)
                                   for a, b in (("rnn", "mlp"), ("lstm", "pure_rnn"), ("pure_rnn", "mlp"),
                                                ("rnn", "mlp_smooth20"), ("rnn", "mlp_smooth50"), ("lstm", "mlp"))}
        S["nets"][f"{d}|mlp_over_lstm"] = float(np.median(g["mlp"]) / np.median(g["lstm"]))

    if R["noise"]:
        S["noise"] = {}
        i2, i5 = SIGMAS.index(0.2), SIGMAS.index(0.5)
        for kind in ("white", "smooth"):
            for d in DELAYS:
                err = {t: np.array([p["rel_err"][i2] for p in R["noise"][f"{kind}|{d}|{t}"]]) for t in ARCHS}
                r25 = {t: float(np.median([p["r2"][i5] for p in R["noise"][f"{kind}|{d}|{t}"]])) for t in ARCHS}
                ph = holm({t: float(mannwhitneyu(err[t], err["mlp"]).pvalue) for t in RECUR})
                pf = {f"{t}_vs_{f}": float(mannwhitneyu(err[t], err[f]).pvalue) for t in RECUR for f in ("mlp_smooth20", "mlp_smooth50")}
                zs, P2 = [], {}
                for t in ["rnn", "gru_linear", "lstm", "pure_rnn", "mlp"]:
                    tg = seedmed(R, d, t, "trained")
                    rho, p = spearmanr(tg, err[t])
                    zs.append(np.arctanh(rho) * np.sqrt(len(tg) - 3)); P2[t] = dict(rho=float(rho), p=float(p))
                zc = float(np.sum(zs) / np.sqrt(len(zs)))
                P2["combined"] = dict(z=zc, p=float(2 * norm.sf(abs(zc))))
                S["noise"][f"{kind}|{d}"] = dict(rel_err={t: float(np.median(err[t])) for t in ARCHS},
                                                 r2_at_0p5=r25, p_vs_mlp_holm=ph, p_vs_filter=pf, P2=P2)
    json.dump(S, open(HERE / "paper13.json", "w"), indent=1)
    report(S)


def report(S):
    print(f"\n==== {S['mice']} mice, {S['reaches']} reaches")
    a = S["M1"]
    print(f"M1 tangling {a['median']:.3f} [{a['range'][0]:.3f}-{a['range'][1]:.3f}]; shuffle {a['shuf_median']:.3f}; "
          f"below shuffle (p<.05) {a['below_shuffle']}/{S['mice']}, below shuffle median {a['below_shuffle_median']}")
    for k in ("muscles", "kin14", "kin18", "proprio"):
        print(f"  {k:8s} {S[k]['median']:.3f}  x{S[k]['fold']:.1f}  M1 below {S[k]['M1_below']}/{S['mice']}")
    print(f"  Q(t): M1 below muscles at all points in {S['Qt_all_points_below']}/{S['mice']} mice "
          f"(median frac {S['Qt_frac_below_median']:.2f}); M1 vs units rho {S['m1_vs_units']:+.2f}, vs reaches {S['m1_vs_reaches']:+.2f}")
    for d in DELAYS:
        print(f"-- delay {d} ms  (MLP/LSTM {S['nets'][f'{d}|mlp_over_lstm']:.2f})  tests "
              + ", ".join(f"{k} p={v:.1e}" for k, v in S["nets"][f"{d}|tests"].items()))
        for t in ARCHS:
            n = S["nets"][f"{d}|{t}"]
            print(f"   {LAB[t]:17s} tr {n['trained']:.3f} un {n['untrained']:.3f} ({n['n_lower']}/20 lower, -{100*n['reduction']:.0f}%) "
                  f"R2 {n['test_r2']:.3f}  x{n['fold_M1']:.1f} M1, above M1 {n['above_M1_mice']}/{S['mice']}  "
                  f"rho_M1 tr {n['rho_M1_trained']:+.2f} (p {n['p_M1_trained']:.2f}) un {n['rho_M1_untrained']:+.2f} (p {n['p_M1_untrained']:.2f})")
    for k, v in S.get("noise", {}).items():
        print(f"-- noise {k}: rel_err " + ", ".join(f"{LAB[t]} {x:.3f}" for t, x in v["rel_err"].items()))
        print(f"   R2@0.5 " + ", ".join(f"{LAB[t]} {x:.2f}" for t, x in v["r2_at_0p5"].items()))
        print(f"   vs MLP (Holm) " + ", ".join(f"{t} {p:.1e}" for t, p in v["p_vs_mlp_holm"].items()))
        print(f"   P2 combined z {v['P2']['combined']['z']:+.2f} p {v['P2']['combined']['p']:.3f}; "
              + ", ".join(f"{t} {x['rho']:+.2f}" for t, x in v["P2"].items() if t != "combined"))


if __name__ == "__main__":
    if REPORT:
        R0 = pickle.load(open(HERE / "paper13_raw.pkl", "rb"))
        DELAYS[:] = sorted({int(k.split("|")[0]) for k in R0["nets"]})
        summarise(R0)
    else:
        main()
