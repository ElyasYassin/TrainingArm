"""
complex_eig_figure.py
=====================
Focused paper figure for the Complex-eigenvalue rotationality metric.

  eigscore = sum|Im(lambda)| / sum(|Re(lambda)| + |Im(lambda)|)

where lambda are the eigenvalues of A, the best-fit linear dynamics matrix of the
population state (xdot = A x, fit on the top-6 PCs of the reach-windowed activity).
Complex eigenvalues (non-zero imaginary part) = rotation; real eigenvalues = pure
growth/decay. eigscore in [0,1]: 0 = no rotation, 1 = pure oscillation.

Panels:
  A. Concept -- a real-eigenvalue 2D system (trajectories flow straight in, no rotation).
  B. Concept -- a complex-eigenvalue 2D system (trajectories spiral: rotation).
  C. Real eigenvalue spectra (complex plane) for M1 / RNN / MLP, example mouse.
  D. Complex-eig LEVEL per system (M1/RNN/MLP), mean+/-SEM, dots=mice, paired lines.
  E. Cross-mouse correlation MLP-M1 (the headline, magnitude-invariant).
  F. Cross-mouse correlation RNN-M1 (contrast: the co-variation MLP has and RNN lacks).

Levels/correlations read from the cached resemblance_rows_full.pkl (so they match the
reported numbers); the eigenvalue spectra are recomputed once and cached.

Run:  cd scripts/mouse_data && conda run -n myosuite python complex_eig_figure.py
"""
from __future__ import annotations
import pickle
from pathlib import Path
import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from scipy.integrate import odeint
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from arch_common import load_reaches_by_mouse, neural_mice, DEVICE
from arch_rotation_corr import load_models, resample, TIMES
from rotation_metrics import analyse_data, OUT
from rotation_m1_rebuilt import m1_reach, _zscore

HERE = Path(__file__).parent
C_M1, C_RNN, C_MLP = "#444444", "#1f77b4", "#ff7f0e"
SYS = [("m1_new", "M1", C_M1), ("rnn", "RNN", C_RNN), ("mlp", "MLP", C_MLP)]


# ── eigenvalue spectra (recomputed once, cached) ─────────────────────────────
def compute_spectra():
    cache = HERE / "complex_eig_spectra.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    mice = neural_mice()
    by_mouse = load_reaches_by_mouse(keep_mice=mice)
    any_reach = next(iter(next(iter(by_mouse.values())).values()))
    in_sz, out_sz = any_reach[0].shape[1], any_reach[1].shape[1]
    scaler = pickle.load(open(HERE / "arch_scaler.pkl", "rb"))
    models = load_models(in_sz, out_sz)
    out = {}
    for m in sorted(by_mouse, key=int):
        seq = []
        for gid in sorted(by_mouse[m]):
            M = m1_reach(m, gid)
            if M is None:
                continue
            X = by_mouse[m][gid][0]
            xt = torch.from_numpy(scaler.transform(X).astype(np.float32)).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                rnn_h = resample(models["rnn"].hidden_states(xt).cpu().numpy())
                mlp_h = resample(models["mlp"].hidden_states(xt).cpu().numpy())
            seq.append({"rnn": rnn_h, "mlp": mlp_h, "m1_new": _zscore(resample(M))})
        if len(seq) < 3:
            continue
        rot = {k: analyse_data({i: d[k] for i, d in enumerate(seq)}, TIMES)
               for k in ("m1_new", "rnn", "mlp")}
        out[m] = {k: dict(eigvals=rot[k]["eigvals"], eigscore=rot[k]["eigscore"])
                  for k in ("m1_new", "rnn", "mlp")}
        print(f"  M{m}: spectra done")
    pickle.dump(out, cache.open("wb"))
    return out


# ── concept phase portraits ──────────────────────────────────────────────────
def phase_portrait(ax, A, title, eig_txt):
    def f(x, t):
        return A @ x
    t = np.linspace(0, 6, 400)
    th = np.linspace(0, 2 * np.pi, 9)[:-1]
    for a in th:
        x0 = 1.6 * np.array([np.cos(a), np.sin(a)])
        traj = odeint(f, x0, t)
        ax.plot(traj[:, 0], traj[:, 1], color="#3a6ea5", lw=1.1, alpha=0.85)
        ax.plot(x0[0], x0[1], "o", color="#3a6ea5", ms=3)
    ax.plot(0, 0, "k+", ms=9, mew=1.6)
    ax.set_xlim(-2, 2); ax.set_ylim(-2, 2); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=11, loc="left")
    ax.text(0.03, 0.03, eig_txt, transform=ax.transAxes, fontsize=8.5, va="bottom",
            bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))
    for s in ax.spines.values():
        s.set_color("0.6")


def eig_inset(ax, evals, title):
    ax.axhline(0, color="0.7", lw=0.7); ax.axvline(0, color="0.7", lw=0.7)
    for (k, lab, c) in SYS:
        e = np.asarray(evals[k])
        ax.scatter(e.real, e.imag, s=42, color=c, edgecolor="white", linewidth=0.6,
                   label=lab, alpha=0.9, zorder=3)
    ax.set_xlabel("Re(λ)  — growth / decay", fontsize=9)
    ax.set_ylabel("Im(λ)  — rotation", fontsize=9)
    ax.set_title(title, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(alpha=0.15, ls="--")
    ax.spines[["top", "right"]].set_visible(False)


def level_panel(ax, rows):
    np.random.seed(0)
    vals = {k: np.array([r["vals"]["eigscore"][k] for r in rows], float) for k, _, _ in SYS}
    for i in range(len(rows)):
        ax.plot([0, 1, 2], [vals["m1_new"][i], vals["rnn"][i], vals["mlp"][i]],
                color="0.8", lw=0.7, zorder=1)
    for x, (k, lab, c) in enumerate(SYS):
        a = vals[k]
        ax.bar(x, a.mean(), 0.62, color=c, alpha=0.35, zorder=2,
               yerr=a.std()/np.sqrt(len(a)), capsize=4, ecolor=c, error_kw=dict(lw=1.3))
        ax.scatter(x + np.random.uniform(-0.09, 0.09, len(a)), a, s=26, color=c,
                   edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["M1", "RNN", "MLP"])
    ax.set_ylabel("Complex-eig  (Σ|Im| / Σ|λ|)", fontsize=9)
    ax.set_title("D. Rotationality level  (both nets over-rotate vs M1)", fontsize=11, loc="left")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=0.2, ls="--")


def corr_panel(ax, rows, arch, color, label, letter):
    m1 = np.array([r["vals"]["eigscore"]["m1_new"] for r in rows], float)
    x = np.array([r["vals"]["eigscore"][arch] for r in rows], float)
    r, p = pearsonr(x, m1)
    ax.scatter(x, m1, s=55, color=color, edgecolor="white", linewidth=0.7, zorder=3)
    sl, ic = np.polyfit(x, m1, 1); xs = np.array([x.min(), x.max()])
    ax.plot(xs, sl*xs+ic, color=color if p < 0.05 else "0.6", lw=1.6, zorder=2)
    star = "**" if p < 0.01 else ("*" if p < 0.05 else "")
    ax.set_xlabel(f"{label} complex-eig", fontsize=9)
    ax.set_ylabel("M1 complex-eig", fontsize=9)
    ax.set_title(f"{letter}. {label} vs M1:  r={r:+.2f}{star}  (p={p:.3f})", fontsize=11, loc="left",
                 color=color if p < 0.05 else "0.3")
    ax.grid(alpha=0.2, ls="--"); ax.spines[["top", "right"]].set_visible(False)


def slim_level(ax, rows):
    np.random.seed(0)
    vals = {k: np.array([r["vals"]["eigscore"][k] for r in rows], float) for k, _, _ in SYS}
    for i in range(len(rows)):
        ax.plot([0, 1, 2], [vals["m1_new"][i], vals["rnn"][i], vals["mlp"][i]],
                color="0.8", lw=0.7, zorder=1)
    for x, (k, lab, c) in enumerate(SYS):
        a = vals[k]
        ax.bar(x, a.mean(), 0.62, color=c, alpha=0.35, zorder=2,
               yerr=a.std()/np.sqrt(len(a)), capsize=4, ecolor=c, error_kw=dict(lw=1.3))
        ax.scatter(x + np.random.uniform(-0.09, 0.09, len(a)), a, s=26, color=c,
                   edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["M1", "RNN", "MLP"])
    ax.set_ylabel("Complex-eig", fontsize=10)
    ax.set_title("Complex-eig level", fontsize=12, loc="left")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=0.2, ls="--")


def slim_corr(ax, rows, arch, color, label, mark="271"):
    mids = [r["mouse"] for r in rows]
    m1 = np.array([r["vals"]["eigscore"]["m1_new"] for r in rows], float)
    x = np.array([r["vals"]["eigscore"][arch] for r in rows], float)
    r, p = pearsonr(x, m1); rho, ps = spearmanr(x, m1)
    ax.scatter(x, m1, s=55, color=color, edgecolor="white", linewidth=0.7, zorder=3)
    sl, ic = np.polyfit(x, m1, 1); xs = np.array([x.min(), x.max()])
    ax.plot(xs, sl*xs+ic, color=color if p < 0.05 else "0.6", lw=1.6, zorder=2)
    # flag the high-leverage mouse
    if mark in mids:
        i = mids.index(mark)
        ax.scatter(x[i], m1[i], s=180, facecolors="none", edgecolors="crimson",
                   linewidths=1.8, zorder=4)
        ax.annotate(f"M{mark}\n(leverage)", (x[i], m1[i]), fontsize=8, color="crimson",
                    xytext=(8, 6), textcoords="offset points", va="bottom")
    ax.set_xlabel(f"{label} complex-eig", fontsize=10)
    ax.set_ylabel("M1 complex-eig", fontsize=10)
    ax.set_title(f"{label} vs M1    Pearson r={r:+.2f} (p={p:.3f})\n"
                 f"Spearman ρ={rho:+.2f} (p={ps:.3f})", fontsize=11, loc="left")
    ax.grid(alpha=0.2, ls="--"); ax.spines[["top", "right"]].set_visible(False)


def make_slim(rows):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    slim_level(axes[0], rows)
    slim_corr(axes[1], rows, "mlp", C_MLP, "MLP")
    slim_corr(axes[2], rows, "rnn", C_RNN, "RNN")
    plt.tight_layout()
    for ext in ("png", "svg"):
        out = OUT / f"paper_complex_eig_slim.{ext}"
        plt.savefig(out, dpi=200, bbox_inches="tight")
        print(f"Saved {out}")
    plt.close(fig)


def main():
    rows = pickle.load(open(HERE / "resemblance_rows_full.pkl", "rb"))
    make_slim(rows)
    spectra = compute_spectra()
    # example mouse = clearest rotational M1 (highest M1 eigscore)
    ex = max(spectra, key=lambda m: spectra[m]["m1_new"]["eigscore"])
    ex_ev = {k: spectra[ex][k]["eigvals"] for k, _, _ in SYS}
    ex_sc = spectra[ex]["m1_new"]["eigscore"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    # A/B concept
    A_real = np.array([[-0.6, 0.15], [0.15, -1.0]])          # real eigenvalues -> node
    A_rot  = np.array([[-0.15, -1.0], [1.0, -0.15]])         # complex pair -> spiral
    er = np.linalg.eigvals(A_real); ec = np.linalg.eigvals(A_rot)
    phase_portrait(axes[0, 0], A_real, "A. Real eigenvalues → no rotation",
                   f"λ = {er[0].real:.2f}, {er[1].real:.2f}\neigscore = 0.00")
    phase_portrait(axes[0, 1], A_rot, "B. Complex eigenvalues → rotation",
                   f"λ = {ec[0].real:.2f} ± {abs(ec[0].imag):.2f}i\neigscore = 1.00")
    # C real spectra
    eig_inset(axes[0, 2], ex_ev, f"C. Real eigenvalue spectra (mouse M{ex}, M1 eigscore={ex_sc:.2f})")
    # D level, E/F correlations
    level_panel(axes[1, 0], rows)
    corr_panel(axes[1, 1], rows, "mlp", C_MLP, "MLP", "E")
    corr_panel(axes[1, 2], rows, "rnn", C_RNN, "RNN", "F")

    fig.suptitle("Complex-eigenvalue rotationality: what it is (top) and the RNN/MLP–M1 result (bottom)\n"
                 f"n={len(rows)} mice · corrected reach-windowed M1 · eigscore = Σ|Im(λ)| / Σ(|Re(λ)|+|Im(λ)|)",
                 fontsize=13, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT / "paper_complex_eig.png"
    plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
