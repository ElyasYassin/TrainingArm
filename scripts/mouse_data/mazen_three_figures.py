"""
mazen_three_figures.py -- the three figures for the 2026-12-10 summary to Mazen.  GRU = gru_linear.

Fig 1  trajectories: per mouse (all 13), M1 PCs 1-3 vs trained GRU and trained MLP (mean of 20 seeds),
       paper13_trajectory_figure recipe (reach-averaged, top-6 PCs, unit norm, orthogonal Procrustes onto
       M1, delay 50). Below: similarity to M1 untrained -> trained for GRU and MLP, per mouse, and the
       per-mouse GRU - MLP difference.
Fig 2  (merged into Fig 3 as panels C, D on 2026-12-10; raw-rho-vs-null panel only logged) reach count: M1 tangling vs reach count across mice; real across-mouse rho (network tangling vs M1
       tangling) against fake mice with the same reach counts (pseudo_mouse draws, 200), trained GRU and
       MLP, delays 0/25/50/100; training effect (trained - untrained) against the paired fake-mouse null;
       training effect pooled over the 4 delays.
Fig 3  Mazen's seed test: per seed, STRONG = Spearman rho > 0 and p < .05 across 13 mice. Resample the
       20 seeds with replacement 10000x per network; p = share of resamples where the recurrent network
       does not have more strong seeds than the MLP. Shown next to the two nulls that also resample mice
       (mouse-label permutation, 10000x; fake mice with the real reach counts, 200 draws).
Run: cd scripts/mouse_data && python mazen_three_figures.py [--no-traj]
 -> ../images/final_figures/mazen_figures/fig1_*.png, fig3_*.png, mazen_three_figures.log
"""
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.ndimage import gaussian_filter1d
from scipy.stats import rankdata, spearmanr, t as tdist, wilcoxon, binomtest

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
NO_TRAJ = "--no-traj" in sys.argv
sys.argv = [sys.argv[0], "--delays=50"]

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUTD = HERE.parent / "images" / "final_figures" / "mazen_figures"; OUTD.mkdir(parents=True, exist_ok=True)
R = HERE.parent.parent / "results"
EV = R / "12_recurrent_mechanisms" / "eval"
PM = R / "02_across_mouse_M1_correlation" / "pseudo_mouse"
raw = pickle.load(open(HERE / "paper13_raw.pkl", "rb"))
mice = [str(m) for m in raw["mice"]]
n = len(mice)
M1T = np.array([raw["sys"][m]["M1"] for m in mice])
NR = np.array([raw["n_reach"][m] for m in mice])
M1C, GRUC, MLPC, RNNC, LSTMC = "#b2182b", "#1f77b4", "#e6730f", "#7b5ea7", "#0b7a5e"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


# =============================================================================================== Fig 1
TRAJ_PKL = HERE / "mazen_fig1_traj.pkl"
if not NO_TRAJ or not TRAJ_PKL.exists():
    import paper13_analysis as P  # noqa: E402
    import arch_common  # noqa: E402
    from arch_rotation_corr import resample  # noqa: E402
    from tangling_compare import rangenorm  # noqa: E402
    K = 6

    def embed(A):
        X = A - A.mean(0)
        Z = X @ np.linalg.svd(X, full_matrices=False)[2][:K].T
        return Z / np.linalg.norm(Z)

    psim = lambda A, B: float(np.sum(np.linalg.svd(A.T @ B, compute_uv=False)))
    align = lambda B, A: B @ orthogonal_procrustes(B, A)[0]
    keep, _ = P.screened()
    assert sorted({p.name for p in P.NEW.iterdir() if p.is_dir()} - P.DROP, key=int) == mice
    arch_common.SIM_DIR = P.NEW
    bm = arch_common.load_reaches_by_mouse(keep_mice=set(mice))
    sets = {m: sorted(g for g in bm[m] if g in keep) for m in mice}
    scaler = pickle.load(open(P.CK / "scaler.pkl", "rb"))
    A = {}
    for m in mice:
        Cs = P.m1_counts(m, sets[m]); ku = np.where(np.mean([C.sum(0) for C in Cs], 0) >= 1.0)[0]
        A[m] = embed(np.mean([P.fast_resample(gaussian_filter1d(C[:, ku] / P.BIN, P.SIG_BINS, axis=0)) for C in Cs], 0))
    X = {m: np.stack([scaler.transform(bm[m][g][0][:, P.KEEP_COLS]).astype(np.float32) for g in sets[m]]) for m in mice}
    TR = {}
    for tag, lab in (("gru_linear", "GRU"), ("mlp", "MLP")):
        for tr in (True, False):
            sims, Z = np.zeros((20, n)), np.zeros((20, n, 50, K))
            for i, s in enumerate(P.SEEDS):
                net = P.build(tag, 50, s, tr, len(P.KEEP_COLS))
                for j, m in enumerate(mice):
                    H, _ = P.run_net(net, tag, 50, X[m])
                    B = embed(rangenorm(np.mean([resample(h) for h in H], 0)))
                    sims[i, j] = psim(A[m], B); Z[i, j] = align(B, A[m])
            TR[(lab, tr)] = dict(sim=sims, Z=Z)
            say(f"  ran {lab} {'trained' if tr else 'untrained'}: median sim {np.median(sims.mean(0)):.3f}")
    pickle.dump(dict(A=A, TR=TR, nreach={m: len(sets[m]) for m in mice}), open(TRAJ_PKL, "wb"))
T1 = pickle.load(open(TRAJ_PKL, "rb"))
A, TR = T1["A"], T1["TR"]
sim = {k: v["sim"].mean(0) for k, v in TR.items()}          # per mouse, mean of 20 seeds
say("\n=== Fig 1: Procrustes similarity to the same mouse's M1 (top-6 PCs, delay 50), per mouse = mean of 20 seeds")
for k in [("GRU", True), ("MLP", True), ("GRU", False), ("MLP", False)]:
    say(f"  {k[0]} {'trained' if k[1] else 'untrained':9s} median {np.median(sim[k]):.3f} [{sim[k].min():.3f}-{sim[k].max():.3f}]")


def paired(a, b, la, lb):
    w = wilcoxon(a, b); c = int(np.sum(a > b))
    say(f"  {la} > {lb}: {c}/{n} mice, Wilcoxon p {w.pvalue:.4f}, sign test p {binomtest(c, n, .5).pvalue:.4f}")
    return c, w.pvalue


c_gm, p_gm = paired(sim[("GRU", True)], sim[("MLP", True)], "GRU trained", "MLP trained")
c_gt, p_gt = paired(sim[("GRU", True)], sim[("GRU", False)], "GRU trained", "GRU untrained")
c_mt, p_mt = paired(sim[("MLP", True)], sim[("MLP", False)], "MLP trained", "MLP untrained")
gain_g = sim[("GRU", True)] - sim[("GRU", False)]; gain_m = sim[("MLP", True)] - sim[("MLP", False)]
c_gg, p_gg = paired(gain_g, gain_m, "GRU training gain", "MLP training gain")
# per-mouse seed-level test: GRU seeds vs MLP seeds within each mouse
from scipy.stats import mannwhitneyu  # noqa: E402
pm_seed = np.array([mannwhitneyu(TR[("GRU", True)]["sim"][:, j], TR[("MLP", True)]["sim"][:, j], alternative="greater").pvalue
                    for j in range(n)])
say(f"  within-mouse (20 GRU seeds vs 20 MLP seeds, one-sided Mann-Whitney): p < .05 in {int(np.sum(pm_seed < .05))}/{n} mice")

# v2 (2026-12-10): one row per mouse; left = MLP, right = GRU, untrained (dashed, light) -> trained (solid)
from matplotlib.lines import Line2D  # noqa: E402
tt = np.linspace(0, 1000 / 3, 50)
LIGHT = {"MLP": "#f5c08f", "GRU": "#9ecae1"}
DARK = {"MLP": MLPC, "GRU": GRUC}


def fig1(rows, fn):
    nr = len(rows)
    fig, axs = plt.subplots(nr, 7, figsize=(15, 1.55 * nr + 1.6), squeeze=False,
                            gridspec_kw=dict(width_ratios=[1, 1, 1, .18, 1, 1, 1]))
    for r, j in enumerate(rows):
        m = mice[j]
        axs[r, 3].axis("off")
        for b, lab in enumerate(("MLP", "GRU")):
            for k in range(3):
                ax = axs[r, b * 4 + k]
                ax.plot(tt, TR[(lab, False)]["Z"][:, j, :, k].mean(0), color=LIGHT[lab], lw=1.3, ls="--")
                ax.plot(tt, TR[(lab, True)]["Z"][:, j, :, k].mean(0), color=DARK[lab], lw=1.6)
                ax.plot(tt, A[m][:, k], color=M1C, lw=2.2)
                ax.set_yticks([]); ax.set_xticks([0, 150, 300]); ax.tick_params(labelsize=6.5)
                if r < nr - 1:
                    ax.set_xticklabels([])
                else:
                    ax.set_xlabel("ms from onset", fontsize=7)
                if r == 0:
                    ax.set_title(f"{lab}: M1 PC{k + 1}", fontsize=8.5, color=DARK[lab], fontweight="bold", pad=14)
                if k == 1:
                    ax.text(.5, 1.02, f"similarity {sim[(lab, False)][j]:.2f} → {sim[(lab, True)][j]:.2f}",
                            transform=ax.transAxes, ha="center", va="bottom", fontsize=7, color=DARK[lab])
            if b == 0:
                axs[r, 0].set_ylabel(f"M{m}\n({T1['nreach'][m]} reaches)", fontsize=7.5, rotation=0, ha="right", va="center")
    hd = [Line2D([], [], color=M1C, lw=2.4, label="M1 (recorded)"),
          Line2D([], [], color=MLPC, lw=1.8, label="MLP trained"),
          Line2D([], [], color=LIGHT["MLP"], lw=1.5, ls="--", label="MLP untrained"),
          Line2D([], [], color=GRUC, lw=1.8, label="GRU trained"),
          Line2D([], [], color=LIGHT["GRU"], lw=1.5, ls="--", label="GRU untrained")]
    fig.legend(handles=hd, loc="upper center", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(.5, 1.0))
    gm = f"GRU trained {np.median(sim[('GRU', True)]):.2f} vs MLP trained {np.median(sim[('MLP', True)]):.2f} (GRU closer in {c_gm}/13 mice, p {p_gm:.4f}); "
    tr_ = (f"training: MLP {np.median(sim[('MLP', False)]):.2f} → {np.median(sim[('MLP', True)]):.2f} ({c_mt}/13 mice), "
           f"GRU {np.median(sim[('GRU', False)]):.2f} → {np.median(sim[('GRU', True)]):.2f} ({c_gt}/13 mice)")
    fig.suptitle("Reach-averaged M1 trajectory (top 3 PCs) vs networks, 50 ms feedback delay. Each network's top-6 PCs are rotated "
                 "onto that mouse's M1 (Procrustes); mean of 20 seeds.\nSimilarity to M1: 1 = identical shape. Median over mice: "
                 + gm + tr_, fontsize=8.5, y=1.0 + .42 / (1.55 * nr + 1.6))
    fig.tight_layout(rect=(0, 0, 1, 1 - .55 / (1.55 * nr + 1.6)))
    fig.savefig(OUTD / fn, dpi=170, bbox_inches="tight"); plt.close(fig)


order = list(np.argsort(-sim[("GRU", True)]))
fig1(order, "fig1_trajectories_gru_vs_mlp.png")
ex = [order[0], order[4], order[8], order[12]]
fig1(ex, "fig1_trajectories_gru_vs_mlp_4mice.png")


# =============================================================================================== shared loaders
def zr(x):
    r = np.apply_along_axis(rankdata, -1, np.atleast_2d(x)).astype(float)
    r -= r.mean(-1, keepdims=True)
    return r / np.linalg.norm(r, axis=-1, keepdims=True)


def strong(rho):
    tt_ = rho * np.sqrt((n - 2) / np.maximum(1 - rho ** 2, 1e-12))
    return (rho > 0) & (2 * tdist.sf(np.abs(tt_), n - 2) < .05)


def load(tag, D, st):
    """tangling (20, 13) and fake-mouse tangling (200, 20, 13)"""
    fe = EV / f"{tag}_d{D}.pkl"
    if fe.exists():
        e = pickle.load(open(fe, "rb")); assert [str(m) for m in e["mice"]] == mice
        if st in e:
            T, Ps = e[st]["tang"], e[st]["pseudo"]
            if np.size(Ps):
                return np.asarray(T), np.transpose(Ps, (1, 0, 2))
            seeds = list(e[st]["seeds"])
        else:
            seeds = None
    else:
        seeds = None
    if seeds is None:
        seeds = sorted({int(k.split("|")[3]) for k in raw["nets"] if k.startswith(f"{D}|{tag}|trained|")})
        T = np.array([[raw["nets"][f"{D}|{tag}|{st}|{s}"]["tang"][m] for m in mice] for s in seeds])
    pr = pickle.load(open(PM / f"pseudo_d{D}.pkl", "rb"))["pseudo"]
    return np.asarray(T), np.stack([pr[f"{D}|{tag}|{st}|{s}"] for s in seeds], 1)


Mz = zr(M1T)[0]
rng = np.random.default_rng(20261210)
NP = NB = 10000
perms = np.array([zr(M1T[rng.permutation(n)])[0] for _ in range(NP)])
DELAYS = (0, 25, 50, 100)
NETS = [("gru_linear", "GRU", GRUC), ("pure_rnn", "Vanilla RNN", RNNC), ("lstm_cifg_noo", "LSTM (GRU-like)", LSTMC),
        ("mlp", "MLP", MLPC)]
S = {}
for D in DELAYS:
    for tag, _, _ in NETS:
        if tag == "lstm_cifg_noo" and not (EV / f"{tag}_d{D}.pkl").exists():
            continue
        for st in ("trained", "untrained"):
            T, Ps = load(tag, D, st)
            Z = zr(T)
            S[(D, tag, st)] = dict(rho=Z @ Mz, perm=perms @ Z.T, fake=(zr(Ps.reshape(-1, n)) @ Mz).reshape(Ps.shape[:2]))
pv = lambda nl, o: (1 + np.sum(nl >= o - 1e-9)) / (1 + len(nl))

# =============================================================================================== Fig 2
say("\n=== Fig 2: across-mouse tangling correlation vs the reach-count-only (fake-mouse) null")
rr, pr_ = spearmanr(NR, M1T)
say(f"  M1 tangling vs reach count: rho {rr:+.2f} p {pr_:.4f}")
# 2026-12-10: no separate Fig 2 -- its panels A (reach count) and C (training effect) become Fig 3 C and D
fig = plt.figure(figsize=(19, 12.6))
gs = fig.add_gridspec(3, 4, height_ratios=[1.25, 1, 1.15], hspace=.75, wspace=.28, left=.06, right=.99, top=.93, bottom=.05)
axR, axT = fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1:4])
ax = axR
ax.scatter(NR, M1T, color=M1C, s=28, zorder=3)
for m, x, y in zip(mice, NR, M1T):
    ax.annotate(f"M{m}", (x, y), fontsize=6, xytext=(3, 2), textcoords="offset points")
ax.set_xscale("log"); ax.set_xlabel("reaches per mouse"); ax.set_ylabel("M1 tangling")
ax.set_title(f"C   M1 tangling tracks reach count\n(Spearman ρ {rr:+.2f}, p {pr_:.3f}), so any net whose\n"
             f"tangling also tracks reach count will correlate", loc="left", fontsize=8)
# B: real rho vs fake for GRU and MLP trained
_fb, ax = plt.subplots(); xt, xl = [], []          # raw rho vs null: logged only (Fig 3A shows it)
for i, D in enumerate(DELAYS):
    for k, (tag, lab, c) in enumerate([NETS[0], NETS[3]]):
        x = i * 3 + k
        s_ = S[(D, tag, "trained")]
        fk = s_["fake"].mean(1)
        vp = ax.violinplot(fk, [x], widths=.8, showextrema=False)
        for b in vp["bodies"]:
            b.set_facecolor("#cccccc"); b.set_alpha(.8)
        ax.scatter(x + rng.uniform(-.15, .15, 20), s_["rho"], s=7, color=c, alpha=.6, zorder=3)
        ax.scatter([x], [s_["rho"].mean()], marker="D", s=55, color=c, edgecolor="k", zorder=4)
        p = pv(fk, s_["rho"].mean())
        ax.text(x, 1.02, f"p {p:.3f}".replace("0.", "."), ha="center", fontsize=7, fontweight="bold" if p < .05 else None)
        xt.append(x); xl.append(f"{lab}\n{D} ms")
        say(f"  d{D} {lab:4s} trained: mean rho {s_['rho'].mean():+.2f}, fake-mouse median {np.median(fk):+.2f}, p {p:.3f}")
ax.axhline(0, color="k", lw=.6); ax.set_ylim(-.75, 1.1)
ax.set_xticks(xt); ax.set_xticklabels(xl, fontsize=7)
ax.set_ylabel("Spearman ρ, network vs M1 tangling (13 mice)")
ax.set_title("B   Real mice (diamond = mean of 20 seeds, dots = seeds) vs fake mice with the same reach counts "
             "(grey, 200 draws)\np = share of fake-mouse draws ≥ real", loc="left", fontsize=8)
# C: training effect beyond reach count
plt.close(_fb)
ax = axT; xt, xl = [], []
pooled = {}
for k, (tag, lab, c) in enumerate([NETS[0], NETS[3]]):
    te_all, fte_all = [], []
    for i, D in enumerate(DELAYS):
        x = i * 3 + k
        a, u = S[(D, tag, "trained")], S[(D, tag, "untrained")]
        te = a["rho"].mean() - u["rho"].mean()
        fte = a["fake"].mean(1) - u["fake"].mean(1)
        te_all.append(te); fte_all.append(fte)
        vp = ax.violinplot(fte, [x], widths=.8, showextrema=False)
        for b in vp["bodies"]:
            b.set_facecolor("#cccccc"); b.set_alpha(.8)
        ax.scatter([x], [te], marker="D", s=55, color=c, edgecolor="k", zorder=4)
        p = pv(fte, te)
        ax.text(x, .98, f"p {p:.3f}".replace("0.", "."), ha="center", fontsize=7, fontweight="bold" if p < .05 else None)
        xt.append(x); xl.append(f"{lab}\n{D} ms")
        say(f"  d{D} {lab:4s} training effect {te:+.2f}, fake median {np.median(fte):+.2f}, p {p:.3f}")
    L = min(len(f) for f in fte_all)
    pooled[lab] = (np.mean(te_all), pv(np.mean([f[:L] for f in fte_all], 0), np.mean(te_all)))
    say(f"  {lab} training effect pooled over 4 delays {pooled[lab][0]:+.2f}, fake-mouse p {pooled[lab][1]:.3f}")
ax.axhline(0, color="k", lw=.6); ax.set_ylim(-1, 1.1)
ax.set_xticks(xt); ax.set_xticklabels(xl, fontsize=7)
ax.set_ylabel("Δρ, trained − untrained (same init)")
ax.set_title(f"D   What training adds beyond reach count: trained − untrained ρ (diamond)\nvs the same on fake mice with the real reach counts (grey, 200 draws); p = share of fake draws ≥ real; \npooled over delays: "
             f"GRU {pooled['GRU'][0]:+.2f} p {pooled['GRU'][1]:.3f};  MLP {pooled['MLP'][0]:+.2f} p {pooled['MLP'][1]:.3f}",
             loc="left", fontsize=8)

# =============================================================================================== Fig 3
say("\n=== Fig 3: strong seeds (rho > 0, p < .05) per network vs MLP; seed bootstrap 10000x + two mouse-level nulls")
axs = np.array([[fig.add_subplot(gs[r, c]) for c in range(4)] for r in range(2)])
for i, D in enumerate(DELAYS):
    ax = axs[0, i]
    nets = [t for t in NETS if (D, t[0], "trained") in S]
    m_ = S[(D, "mlp", "trained")]
    cm = int(strong(m_["rho"]).sum())
    im = rng.integers(0, 20, (NB, 20))
    boot_m = strong(m_["rho"][im]).sum(1)
    for x, (tag, lab, c) in enumerate(nets):
        a = S[(D, tag, "trained")]
        cnt = int(strong(a["rho"]).sum())
        ia = rng.integers(0, 20, (NB, 20))
        boot_a = strong(a["rho"][ia]).sum(1)
        lo, hi = np.percentile(boot_a, [2.5, 97.5])
        ax.bar(x, cnt, .65, color=c)
        ax.plot([x, x], [lo, hi], color="k", lw=1)
        if tag != "mlp":
            pb = np.mean(boot_a - boot_m <= 0)
            pc = pv(strong(a["perm"]).sum(1) - strong(m_["perm"]).sum(1), cnt - cm)
            pf = pv(strong(a["fake"]).sum(1) - strong(m_["fake"]).sum(1), cnt - cm)
            txt = (f"seed boot {pb:.4f}\nmouse perm {pc:.3f}\nfake mice {pf:.3f}".replace("0.", ".") if cnt else "0 strong\n(n.s.)")
            ax.text(x, hi + .4, txt, ha="center", fontsize=6.3, va="bottom",
                    fontweight="bold" if max(pc, pf) < .05 else None)
            say(f"  d{D} {lab:16s} strong {cnt:2d}/20 vs MLP {cm}: seed-bootstrap p {pb:.4f}, "
                f"mouse-label perm p {pc:.4f}, fake-mouse p {pf:.3f}")
            if i == 1 and tag == "gru_linear":
                boot_diff_gru25 = boot_a - boot_m
    ax.set_xticks(range(len(nets))); ax.set_xticklabels([t[1].replace(" (", "\n(") for t in nets], fontsize=7)
    ax.set_ylim(0, 24); ax.set_title(f"{D} ms feedback delay", fontsize=9)
    if i == 0:
        ax.set_ylabel("strong seeds of 20\n(ρ>0, p<.05 vs M1 across 13 mice)")
TXT_A = ("A   Strong seeds per network (black bar = 95% range over 10000 seed resamples). p values: network has more "
         "strong seeds than the MLP. Bold = also significant against both mouse-level nulls.")
# B: distribution of the bootstrap difference, GRU - MLP, each delay
for i, D in enumerate(DELAYS):
    ax = axs[1, i]
    a, m_ = S[(D, "gru_linear", "trained")], S[(D, "mlp", "trained")]
    ia, im = rng.integers(0, 20, (NB, 20)), rng.integers(0, 20, (NB, 20))
    bd = strong(a["rho"][ia]).sum(1) - strong(m_["rho"][im]).sum(1)
    fd = strong(a["fake"]).sum(1) - strong(m_["fake"]).sum(1)
    obs = int(strong(a["rho"]).sum() - strong(m_["rho"]).sum())
    bins = np.arange(-6.5, 21.5, 1)
    ax.hist(bd, bins=bins, density=True, color=GRUC, alpha=.55, label="seed resamples (Mazen's test)")
    ax.hist(fd, bins=bins, density=True, color="#888888", alpha=.55, label="fake mice, same reach counts")
    ax.axvline(obs, color="k", lw=1.5); ax.axvline(0, color="k", lw=.6, ls=":")
    ax.set_xlabel("strong seeds, GRU − MLP")
    ax.set_title(f"{D} ms: observed {obs:+d} (black)", fontsize=8)
    if i == 0:
        ax.set_ylabel("share of draws"); ax.legend(fontsize=6.5, frameon=False, loc="upper right")
TXT_B = ("B   GRU − MLP strong-seed difference: Mazen's seed resampling (blue) vs what reach count alone produces "
         "(grey). The seed test asks whether the GRU's lead is robust to which seeds were trained; the fake-mouse test asks "
         "whether it exceeds what reach count gives.")
for ax_, t_ in ((axs[0, 0], TXT_A), (axs[1, 0], TXT_B)):
    fig.text(.01, ax_.get_position().y1 + .035, t_, fontsize=9)
fig.savefig(OUTD / "fig3_strong_seed_test.png", dpi=170, bbox_inches="tight"); plt.close(fig)
open(HERE / "mazen_three_figures.log", "w", encoding="utf-8").write("\n".join(LOG) + "\n")
say("wrote", OUTD)
