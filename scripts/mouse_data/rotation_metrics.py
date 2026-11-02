"""
rotation_metrics.py
===================
Five alternative rotational-dynamics metrics per mouse (best-8 reaches), each as
its own figure, to replace the single (fragile) RGR ratio:

  1. Absolute R2_skew  (with R2_full overlaid)  -- how much flow is rotational, honestly
  2. Antisymmetry fraction of M_full            -- ||A||^2 / (||A||^2 + ||S||^2)
  3. Complex-eigenvalue rotationality           -- sum|Im(lambda)| / sum(|Re|+|Im|)
  4. Tangling (Russo et al. 2018), max Q        -- LOWER = cleaner/rotational
  5. Coherent plane circulation                 -- |mean signed angular velocity| in jPC1-2

Importable:  from rotation_metrics import run;  run(keep={"49",...}, suffix="_sim")
Run in the myosuite env:
    cd scripts/mouse_data && python rotation_metrics.py
"""
from pathlib import Path
import numpy as np
import scipy.io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import jPCA
from jPCA.util import preprocess as _jpca_preprocess

DATA_DIR = Path("jpca_mouse_ephys")
OUT      = Path("figures_mouse_ephys"); OUT.mkdir(exist_ok=True)
NUM_JPCS, N_BEST, TSTART, TEND = 4, 8, -0.3, 0.3
EPS = 1e-12


def _snap(v, tl): return min(tl, key=lambda t: abs(t - v))


def _plane_metrics(P, dt=1.0):
    P = np.asarray(P, float)
    if P.ndim != 2 or P.shape[0] < 5:
        return None
    Pc = P - P.mean(0, keepdims=True)
    ev = np.linalg.eigvalsh(np.cov(Pc.T))
    aspect = float(np.sqrt((ev[0] + EPS) / (ev[-1] + EPS)))
    th = np.unwrap(np.arctan2(Pc[:, 1], Pc[:, 0]))
    om = np.diff(th) / dt
    if om.size < 3:
        return None
    mo = float(np.mean(np.abs(om)))
    dom = float(np.sign(np.median(om))) or 1.0
    mono = float(np.mean(np.sign(om) == dom))
    sc = float(1.0 / (1.0 + np.std(om) / (mo + EPS)))
    return dict(aspect=aspect, monotonicity=mono, speed_consistency=sc, mean_omega=mo)


def _reach_score(traj, dt):
    if traj.shape[1] < 2:
        return 0.0
    m = _plane_metrics(traj[:, [0, 1]], dt=dt)
    return 0.0 if m is None else m["aspect"] * m["monotonicity"] * m["speed_consistency"] * m["mean_omega"]


def _select_best(dbc, times):
    keys = sorted(dbc)
    if len(keys) <= N_BEST:
        return keys
    D = next(iter(dbc.values())).shape[1]
    nj = (min(NUM_JPCS, D, len(keys) - 1) // 2) * 2
    if nj < 2:
        return keys[:N_BEST]
    tl = list(times); ts, te = _snap(TSTART, tl), _snap(TEND, tl)
    try:
        m = jPCA.JPCA(num_jpcs=nj)
        proj, _, _, _ = m.fit([dbc[k] for k in keys], times=tl, tstart=ts, tend=te)
    except Exception:
        return keys[:N_BEST]
    dt = float(np.mean(np.diff(np.asarray(times))))
    s = [_reach_score(t, dt) for t in proj]
    return sorted([keys[i] for i in np.argsort(s)[-N_BEST:]])


def load_mat(path):
    mat = scipy.io.loadmat(str(path), squeeze_me=True, struct_as_record=False)
    Data = np.atleast_1d(mat["Data"].ravel())
    dbc, times = {}, None
    for i, d in enumerate(Data):
        A = np.array(d.A, dtype=float)
        if A.ndim > 2:
            A = A.squeeze()
        dbc[i] = A
        if times is None:
            times = np.array(d.times, dtype=float).ravel()
    return dbc, times


def _tangling(traj_list, dt, alpha=0.1):
    A = np.concatenate(traj_list, 0).astype(float)
    ends = np.cumsum([t.shape[0] for t in traj_list]); starts = np.concatenate([[0], ends[:-1]])
    X = A - A.mean(0, keepdims=True)
    Xd = np.zeros_like(X)
    for s, e in zip(starts, ends):
        d = np.diff(X[s:e], axis=0)
        Xd[s:e] = np.vstack([d[[0]], d])
    Xd /= dt
    const = alpha * float(np.sum(np.var(X, axis=0)))
    ds = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
    dd = np.sum((Xd[:, None, :] - Xd[None, :, :]) ** 2, axis=-1)
    q = dd / (ds + const)
    np.fill_diagonal(q, 0.0)
    return float(q.max(axis=1).max())


def _circulation(projected):
    avs = []
    for traj in projected:
        if traj.shape[1] < 2 or len(traj) < 3:
            continue
        x, y = traj[:, 0], traj[:, 1]
        xm, ym = (x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2
        dx, dy = np.diff(x), np.diff(y)
        av = (xm * dy - ym * dx) / (xm ** 2 + ym ** 2 + EPS)
        avs.append(av)
    if not avs:
        return np.nan, np.nan
    av = np.concatenate(avs)
    dom = np.sign(np.median(av)) or 1.0
    consistency = float(np.mean(np.sign(av) == dom))
    return float(abs(np.mean(av))), consistency


def analyse(path):
    dbc, times = load_mat(path)
    return analyse_data(dbc, times)


def analyse_data(dbc, times):
    n_total = len(dbc)
    best = _select_best(dbc, times)
    sel = [dbc[k] for k in best]
    D = sel[0].shape[1]
    nj = (min(NUM_JPCS, D, len(sel) - 1) // 2) * 2
    if nj < 2:
        return None
    tl = list(times); ts, te = _snap(TSTART, tl), _snap(TEND, tl)

    model = jPCA.JPCA(num_jpcs=nj)
    projected, _, _, _ = model.fit(sel, times=tl, tstart=ts, tend=te)

    processed, _, _ = _jpca_preprocess(sel, tl, tstart=ts, tend=te,
                                       pca=True, num_pcs=6, subtract_cc_mean=True)
    X = np.concatenate([x[:-1] for x in processed])
    Xd = np.concatenate([np.diff(x, axis=0) for x in processed])
    M_lstq, _, _, _ = np.linalg.lstsq(X, Xd, rcond=None)
    A = M_lstq.T

    SS = float(np.sum((Xd - Xd.mean(0, keepdims=True)) ** 2))
    r2_skew = 1.0 - float(np.sum((Xd - X @ model.M_skew.T) ** 2)) / SS if SS > EPS else np.nan
    r2_full = 1.0 - float(np.sum((Xd - X @ M_lstq) ** 2)) / SS if SS > EPS else np.nan

    S = 0.5 * (A + A.T); Asym = 0.5 * (A - A.T)
    nA, nS = float(np.sum(Asym ** 2)), float(np.sum(S ** 2))
    antisym = nA / (nA + nS) if (nA + nS) > EPS else np.nan

    lam = np.linalg.eigvals(A)
    denom = float(np.sum(np.abs(lam.real) + np.abs(lam.imag)))
    eigscore = float(np.sum(np.abs(lam.imag)) / denom) if denom > EPS else np.nan

    win = np.asarray(tl); win = win[(win >= ts) & (win <= te)]
    dt = float(np.mean(np.diff(win))) if len(win) >= 2 else 0.02
    tang = _tangling(processed, dt)

    circ, consistency = _circulation(projected)

    return dict(n_total=n_total, r2_skew=r2_skew, r2_full=r2_full,
                antisym=antisym, eigscore=eigscore, tangling=tang,
                circ=circ, consistency=consistency, eigvals=lam)


def collect(keep=None):
    rows = []
    for path in sorted(DATA_DIR.glob("mouse_*_neural.mat"), key=lambda q: int(q.stem.split("_")[1])):
        mid = path.stem.split("_")[1]
        if keep is not None and mid not in keep:
            continue
        try:
            r = analyse(path)
        except Exception as e:
            print(f"  M{mid}: FAILED ({e})"); continue
        if r is None:
            continue
        r["mouse"] = mid
        rows.append(r)
        print(f"  M{mid}: r2skew={r['r2_skew']:.2f} r2full={r['r2_full']:.2f} "
              f"antisym={r['antisym']:.2f} eig={r['eigscore']:.2f} "
              f"tangle={r['tangling']:.2f} circ={r['circ']:.3f}")
    return rows


def _colors(rs):
    return ["#9ecae1" if r["n_total"] < 10 else "#3182bd" for r in rs]


def make_figures(rows, suffix=""):
    def bar(metric, title, ylabel, fname, ascending=False, note=None):
        rs = sorted(rows, key=lambda r: r[metric] if np.isfinite(r[metric]) else (1e9 if ascending else -1e9),
                    reverse=not ascending)
        x = np.arange(len(rs)); vals = [r[metric] for r in rs]
        fig, ax = plt.subplots(figsize=(max(8, len(rs) * 1.1), 5.2))
        ax.bar(x, vals, color=_colors(rs), zorder=3)
        mean = np.nanmean(vals)
        ax.axhline(mean, color="crimson", ls="--", lw=1.3, label=f"mean = {mean:.2f}", zorder=4)
        ax.set_xticks(x); ax.set_xticklabels([f"M{r['mouse']}" for r in rs], rotation=45, ha="right", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title + ("\n" + note if note else ""), fontsize=12)
        ax.legend(fontsize=9, frameon=False)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.25, ls="--")
        plt.tight_layout(); plt.savefig(OUT / fname, dpi=160, bbox_inches="tight"); plt.close(fig)
        print(f"Saved {OUT / fname}")

    # 1. R2_skew with R2_full
    rs1 = sorted(rows, key=lambda r: r["r2_skew"], reverse=True)
    x = np.arange(len(rs1)); w = 0.4
    fig, ax = plt.subplots(figsize=(max(8, len(rs1) * 1.1), 5.2))
    ax.bar(x - w/2, [r["r2_skew"] for r in rs1], w, color="#3182bd", label="R²_skew (rotational fit)", zorder=3)
    ax.bar(x + w/2, [r["r2_full"] for r in rs1], w, color="#bdbdbd", label="R²_full (best linear fit)", zorder=3)
    ax.set_xticks(x); ax.set_xticklabels([f"M{r['mouse']}" for r in rs1], rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("R²  (variance of state-velocity explained)", fontsize=11)
    ax.set_title("Metric 1 — Absolute R²_skew vs R²_full  (best-8)\n"
                 "low R²_full ⇒ RGR ratio is meaningless (the 'spoke' artifact)", fontsize=12)
    ax.legend(fontsize=9, frameon=False)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, ls="--")
    plt.tight_layout(); plt.savefig(OUT / f"metric1_r2skew_r2full{suffix}.png", dpi=160, bbox_inches="tight"); plt.close(fig)
    print(f"Saved {OUT / f'metric1_r2skew_r2full{suffix}.png'}")

    bar("antisym", "Metric 2 — Antisymmetry fraction of best-fit dynamics  (best-8)",
        "‖A‖² / (‖A‖² + ‖S‖²)   (1 = pure rotation)", f"metric2_antisymmetry{suffix}.png")
    bar("eigscore", "Metric 3 — Complex-eigenvalue rotationality  (best-8)",
        "Σ|Im(λ)| / Σ(|Re|+|Im|)   (1 = pure oscillation)", f"metric3_complex_eig{suffix}.png")
    bar("tangling", "Metric 4 — Tangling, max Q (Russo et al. 2018)  (best-8)",
        "max Q   (LOWER = cleaner flow)", f"metric4_tangling{suffix}.png",
        ascending=True, note="sorted low→high: leftmost = most rotational/consistent")
    bar("circ", "Metric 5 — Coherent plane circulation  (best-8)",
        "|mean angular velocity| in jPC1–jPC2  (rad/step)", f"metric5_circulation{suffix}.png",
        note="high = strong, consistent rotation in the displayed plane")

    print("\nmouse  r2skew r2full antisym  eig  tangle  circ  consist")
    for r in sorted(rows, key=lambda r: r["circ"], reverse=True):
        print(f"{r['mouse']:>5}  {r['r2_skew']:6.2f} {r['r2_full']:6.2f} {r['antisym']:7.2f} "
              f"{r['eigscore']:4.2f} {r['tangling']:6.2f} {r['circ']:5.3f} {r['consistency']:6.2f}")


def run(keep=None, suffix=""):
    rows = collect(keep)
    if not rows:
        print("No mice to analyse."); return
    make_figures(rows, suffix)


if __name__ == "__main__":
    run()
