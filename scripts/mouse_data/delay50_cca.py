"""
delay50_cca.py
==============
m1_rsa_cca.py + rotational_plane_cca.py for the delay-50 networks, extended to
the LSTM and to the 12 rebuilt M1 versions (m1_rebuild_cache.pkl: edge cut/pad
x sigma 20/30/40 ms x align onset/warp-to-reachMax).

Networks: delay 50, 5 archs (GRU+MLP, GRU+lin, LSTM, vanilla RNN, MLP) x 20
seeds, trained + untrained (GRU+lin's untrained twin = GRU+MLP's). Per reach:
hidden states, movement window, resampled to 50 points, per-unit range
normalised. For warp versions the SAME per-reach warp as M1 is applied to the
networks and kinematics. M1: per-reach rates, soft-normalised
(rate / (range + 5 Hz)). Kinematics (18-dim input) = reference.
6 mice, v2 reaches. Residual = reach minus the mouse's mean trajectory.

1  CV-CCA     top-10 PCs each side (fitted on training reaches), CCA on
              training reaches, mean of the top-3 held-out canonical
              correlations, 5-fold by reach (folds fixed per mouse). Full and
              residual trajectories. Null: M1 reaches shuffled vs the network's.
2  RSA        reach RDMs on residuals (top-10 PCs, 1 - r); Spearman M1 vs net,
              and partial Spearman controlling for the kinematics RDM.
3  PLANE CCA  jPCA (jPCA package, 6 PCs, cross-condition mean removed, reaches
              = conditions, whole 50-point window) fitted separately to M1 and
              to the network; top rotational plane (jPC1-2) per reach;
              canonical correlations between the two stacked planes (mean of
              2). Null: M1 reach blocks shuffled (N_PERM). Score = obs - null.

Stats per M1 version x arch (n = 20 seeds; mean over mice per seed):
  beyond-shuffle  score - shuffle, Wilcoxon vs 0
  trained-untr    Wilcoxon paired by seed
  vs kinematics   one-sample Wilcoxon of (net - kin)
Holm within each test family over versions x archs.

Output: delay50_cca.json, figures_mouse_ephys/delay50_cca.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python delay50_cca.py
        --cond fb100only / fb150only runs the same pipeline on another delay-only
        condition -> delay100_cca.json / delay150_cca.json (+ figures)
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr, wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import jPCA

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from reach_quality import keep_gids                                    # noqa: E402
from arch_common import DEVICE, load_reaches_by_mouse, neural_mice     # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from tangling_compare import CLS, CONDS, inputs_for                    # noqa: E402
from metrics_vs_untrained import SEEDS, UNTR, holm                     # noqa: E402
from delay50_corr_scatter import ARCH                                  # noqa: E402
from m1_rsa_cca import unitnorm, residual, rdm, partial_spearman, cca_fit, mean_fisher, NPC, NCC, NFOLD  # noqa: E402
from m1_rebuild import warp                                            # noqa: E402

COND = "fb50only"
if "--cond" in sys.argv:
    COND = sys.argv[sys.argv.index("--cond") + 1]
STEM = f"delay{COND[2:-4]}_cca"                                        # fb100only -> delay100_cca
PREFIX = {c: p for c, p, _ in CONDS}
N_PERM = 100
NJ, NJPC = 4, 6
OUT = HERE / f"{STEM}.json"
FIG = HERE / "figures_mouse_ephys"
SCORES = ["cca_full", "cca_resid", "rsa", "rsa_partial", "plane"]
SLAB = {"cca_full": "CV-CCA full", "cca_resid": "CV-CCA residual", "rsa": "RSA",
        "rsa_partial": "RSA | kinematics", "plane": "jPC plane CCA"}
rng = np.random.default_rng(57)


# ------------------------------------------------------------------ blocks
def fold_pcs(R, folds):
    """(n, T, D) -> per fold (train PCs, test PCs) on reach x time samples."""
    out = []
    for f in folds:
        tr = np.setdiff1d(np.arange(len(R)), f)
        a, b = R[tr].reshape(-1, R.shape[-1]), R[f].reshape(-1, R.shape[-1])
        mu = a.mean(0)
        _, _, Vt = np.linalg.svd(a - mu, full_matrices=False)
        out.append(((a - mu) @ Vt[:NPC].T, (b - mu) @ Vt[:NPC].T))
    return out


def cv_from_pcs(PA, PB):
    s = []
    for (a_tr, a_te), (b_tr, b_te) in zip(PA, PB):
        wa, wb, ma, mb = cca_fit(a_tr, b_tr)
        u, v = (a_te - ma) @ wa, (b_te - mb) @ wb
        s.append(np.mean([abs(np.corrcoef(u[:, i], v[:, i])[0, 1]) for i in range(NCC)]))
    return float(np.mean(s))


def jpc_plane(R):
    """(n, T, D) -> (n, T, 2) jPC1-2 projections, or None."""
    D = R.shape[-1]
    npc = min(NJPC, D, len(R) - 1)
    nj = (min(NJ, npc) // 2) * 2
    if nj < 2:
        return None
    try:
        proj, _, _, _ = jPCA.JPCA(num_jpcs=nj).fit(list(R), times=list(range(R.shape[1])), tstart=0,
                                                    tend=R.shape[1] - 1, num_pcs=npc)
    except Exception as e:                                            # noqa: BLE001
        print(f"    jPCA failed: {e}", flush=True)
        return None
    return np.stack([p[:, :2] for p in proj])


def qbasis(P):
    X = P.reshape(-1, P.shape[-1])
    return np.linalg.qr(X - X.mean(0))[0]


def plane_cca(Qnet, M1plane, perms):
    cc = lambda Qy: float(np.clip(np.linalg.svd(Qnet.T @ Qy, compute_uv=False), 0, 1).mean())  # noqa: E731
    obs = cc(qbasis(M1plane))
    null = np.array([cc(qbasis(M1plane[p])) for p in perms])
    return obs, float(null.mean())


# ------------------------------------------------------------------ data
def load():
    M = pickle.load(open(HERE / "m1_rebuild_cache.pkl", "rb"))
    mice = sorted(json.load(open(HERE / "reach_all_metrics.json"))["points"], key=int)
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    bm = load_reaches_by_mouse(keep_mice=neural_mice())
    gids = {m: sorted(g for g in bm[m] if g in keep and g in al.get(m, {}) and g in wk.get(m, {})) for m in mice}
    del al, wk
    for m in mice:
        assert len(gids[m]) == len(M["frac"][m]), m
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    Xm = {m: np.stack([scaler.transform(bm[m][g][0]).astype(np.float32) for g in gids[m]]) for m in mice}
    kin = {m: np.stack([resample(bm[m][g][2]) for g in gids[m]]) for m in mice}
    Mo = bm[mice[0]][gids[mice[0]][0]][1].shape[-1]
    return mice, M, Xm, kin, Mo


def aligned(R, al, frac, F):
    return R if al == "onset" else np.stack([warp(r, f, F) for r, f in zip(R, frac)])


def softnorm(R):
    f = R.reshape(-1, R.shape[-1])
    return R / (f.max(0) - f.min(0) + 5.0)


# ------------------------------------------------------------------ main
def main():
    mice, M, Xm, kin, Mo = load()
    F, frac = M["F"], M["frac"]
    versions = list(M["m1"])
    vname = lambda v: "|".join(map(str, v))                         # noqa: E731
    folds = {m: np.array_split(rng.permutation(len(frac[m])), NFOLD) for m in mice}
    sh = {m: rng.permutation(len(frac[m])) for m in mice}          # CCA null permutation
    perms = {m: [rng.permutation(len(frac[m])) for _ in range(N_PERM)] for m in mice}

    # M1 side, per version x mouse
    V = {}
    for v in versions:
        V[v] = {}
        for m in mice:
            R = softnorm(M["m1"][v][m].astype(float))
            Rs = R[sh[m]]
            V[v][m] = dict(pf=fold_pcs(R, folds[m]), pr=fold_pcs(residual(R), folds[m]),
                           pfs=fold_pcs(Rs, folds[m]), prs=fold_pcs(residual(Rs), folds[m]),
                           rdm=rdm(residual(R)), plane=jpc_plane(R))
        print(f"   M1 {vname(v)} prepared", flush=True)
    KIN = {al: {m: unitnorm(aligned(kin[m], al, frac[m], F)) for m in mice} for al in ("onset", "warp")}
    rdm_kin = {al: {m: rdm(residual(KIN[al][m])) for m in mice} for al in KIN}

    def score_system(H_by_al):
        """H_by_al: {align: {m: (n, T, D)}} -> {version: {score: mean over mice}}."""
        pre = {}
        for al, Hm in H_by_al.items():
            pre[al] = {}
            for m in mice:
                H = Hm[m]
                pl = jpc_plane(H)
                pre[al][m] = dict(pf=fold_pcs(H, folds[m]), pr=fold_pcs(residual(H), folds[m]),
                                  rdm=rdm(residual(H)), q=None if pl is None else qbasis(pl))
        out = {}
        for v in versions:
            al = v[2]
            s = {k: [] for k in SCORES + ["cca_full_shuf", "cca_resid_shuf", "plane_obs", "plane_null"]}
            rs, prs = [], []
            for m in mice:
                a, b = V[v][m], pre[al][m]
                s["cca_full"].append(cv_from_pcs(a["pf"], b["pf"]))
                s["cca_resid"].append(cv_from_pcs(a["pr"], b["pr"]))
                s["cca_full_shuf"].append(cv_from_pcs(a["pfs"], b["pf"]))
                s["cca_resid_shuf"].append(cv_from_pcs(a["prs"], b["pr"]))
                rs.append(spearmanr(a["rdm"], b["rdm"]).correlation)
                prs.append(partial_spearman(a["rdm"], b["rdm"], rdm_kin[al][m]))
                if a["plane"] is not None and b["q"] is not None:
                    o, n0 = plane_cca(b["q"], a["plane"], perms[m])
                    s["plane_obs"].append(o), s["plane_null"].append(n0), s["plane"].append(o - n0)
            row = {k: float(np.mean(x)) for k, x in s.items() if k not in ("rsa", "rsa_partial")}
            row["rsa"], row["rsa_partial"] = mean_fisher(rs), mean_fisher(prs)
            out[vname(v)] = row
        return out

    res = {"mice": mice, "versions": [vname(v) for v in versions], "seeds": list(SEEDS), "n_perm": N_PERM}
    res["kin"] = score_system(KIN)
    print("kinematics done: " + "  ".join(f"{k} {res['kin']['cut|20|onset'][k]:+.3f}" for k in SCORES), flush=True)

    res["nets"] = {}
    for tag, _, _ in ARCH:
        for trained in (True, False):
            t = tag if trained else UNTR.get(tag, tag)
            st = "trained" if trained else "untrained"
            key = f"{tag if trained else t}|{st}"
            if key in res["nets"]:
                continue
            rows = []
            t0 = time.time()
            for s in SEEDS:
                torch.manual_seed(s)
                np.random.seed(s)
                U0, _ = inputs_for(COND, Xm[mice[0]][:1])
                n = CLS[t](U0.shape[-1], Mo).to(DEVICE)
                if trained:
                    n.load_state_dict(torch.load(HERE / f"{PREFIX[COND]}_{t}_seed{s}.pt",
                                                 map_location=DEVICE, weights_only=True))
                n.eval()
                Hraw = {}
                for m in mice:
                    U, off = inputs_for(COND, Xm[m])
                    with torch.no_grad():
                        Ut = torch.from_numpy(U).to(DEVICE)
                        h = (n._hidden(Ut) if t == "mlp" else n.rnn(Ut)[0]).cpu().numpy()[:, off:]
                    Hraw[m] = np.stack([resample(x) for x in h])
                H = {al: {m: unitnorm(aligned(Hraw[m], al, frac[m], F)) for m in mice} for al in ("onset", "warp")}
                rows.append(score_system(H))
            res["nets"][key] = {v: {k: [r[v][k] for r in rows] for k in rows[0][v]} for v in res["versions"]}
            d = res["nets"][key]["cut|20|onset"]
            print(f"   {key:22s} ({time.time() - t0:.0f}s)  " +
                  "  ".join(f"{k} {np.mean(d[k]):+.3f}" for k in SCORES), flush=True)
            json.dump(res, OUT.open("w"), indent=1)

    res["tests"] = tests(res)
    json.dump(res, OUT.open("w"), indent=1)
    report(res)
    figure(res)


# ------------------------------------------------------------------ stats
def tests(res):
    fam = {"beyond_shuffle": [], "trained_vs_untrained": [], "vs_kin": []}
    for v in res["versions"]:
        for tag, _, _ in ARCH:
            d = res["nets"][f"{tag}|trained"][v]
            u = res["nets"][f"{UNTR.get(tag, tag)}|untrained"][v]
            k = res["kin"][v]
            for sc in SCORES:
                a = np.array(d[sc])
                if sc in ("cca_full", "cca_resid"):
                    ex = a - np.array(d[sc + "_shuf"])
                    fam["beyond_shuffle"].append(dict(v=v, arch=tag, score=sc, mean=float(ex.mean()),
                                                      p=float(wilcoxon(ex).pvalue)))
                elif sc == "plane":
                    fam["beyond_shuffle"].append(dict(v=v, arch=tag, score=sc, mean=float(a.mean()),
                                                      p=float(wilcoxon(a).pvalue)))
                b = np.array(u[sc])
                fam["trained_vs_untrained"].append(dict(v=v, arch=tag, score=sc, trained=float(a.mean()),
                                                        untrained=float(b.mean()),
                                                        p=float(wilcoxon(a - b).pvalue) if np.any(a != b) else 1.0))
                fam["vs_kin"].append(dict(v=v, arch=tag, score=sc, net=float(a.mean()), kin=float(k[sc]),
                                          n_above=int(np.sum(a > k[sc])), p=float(wilcoxon(a - k[sc]).pvalue)))
    for rows in fam.values():
        for r, pa in zip(rows, holm(np.array([r["p"] for r in rows]))):
            r["p_holm"] = float(pa)
    return fam


def report(res):
    T = res["tests"]
    print("\n=== default M1 (cut|20|onset) ===")
    for tag, lab, _ in ARCH:
        d = res["nets"][f"{tag}|trained"]["cut|20|onset"]
        u = res["nets"][f"{UNTR.get(tag, tag)}|untrained"]["cut|20|onset"]
        print(f"{lab:12s} " + "  ".join(f"{s} {np.mean(d[s]):+.3f}/{np.mean(u[s]):+.3f}" for s in SCORES))
    k = res["kin"]["cut|20|onset"]
    print(f"{'kinematics':12s} " + "  ".join(f"{s} {k[s]:+.3f}" for s in SCORES))
    print(f"CCA shuffle (GRU+MLP): full {np.mean(res['nets']['rnn|trained']['cut|20|onset']['cca_full_shuf']):.3f} "
          f"resid {np.mean(res['nets']['rnn|trained']['cut|20|onset']['cca_resid_shuf']):.3f}; "
          f"kin full shuf {k['cca_full_shuf']:.3f} resid shuf {k['cca_resid_shuf']:.3f}")
    nv = len(res["versions"])
    print(f"\n=== across {nv} M1 versions: # versions where Holm p<.05 (direction) ===")
    for sc in SCORES:
        line = f"{SLAB[sc]:18s}"
        for tag, lab, _ in ARCH:
            bs = [r for r in T["beyond_shuffle"] if r["arch"] == tag and r["score"] == sc]
            tu = [r for r in T["trained_vs_untrained"] if r["arch"] == tag and r["score"] == sc]
            vk = [r for r in T["vs_kin"] if r["arch"] == tag and r["score"] == sc]
            b = f"{sum(r['p_holm'] < .05 and r['mean'] > 0 for r in bs)}" if bs else "-"
            line += (f" | {lab[:7]:7s} >shuf {b:>2s}  tr>un {sum(r['p_holm'] < .05 and r['trained'] > r['untrained'] for r in tu):2d}"
                     f"  >kin {sum(r['p_holm'] < .05 and r['net'] > r['kin'] for r in vk):2d}"
                     f" <kin {sum(r['p_holm'] < .05 and r['net'] < r['kin'] for r in vk):2d}")
        print(line)


def figure(res):
    vs = res["versions"]
    fig, axes = plt.subplots(1, len(SCORES), figsize=(4.2 * len(SCORES), 5), sharex=True)
    x = np.arange(len(vs))
    w = 0.15
    for ax, sc in zip(axes, SCORES):
        for i, (tag, lab, col) in enumerate(ARCH):
            d = res["nets"][f"{tag}|trained"]
            if sc in ("cca_full", "cca_resid"):
                y = [np.mean(np.array(d[v][sc]) - np.array(d[v][sc + "_shuf"])) for v in vs]
            else:
                y = [np.mean(d[v][sc]) for v in vs]
            ax.bar(x + (i - 2) * w, y, w, color=col, label=lab)
        k = [res["kin"][v][sc] - res["kin"][v].get(sc + "_shuf", 0) if sc.startswith("cca") else res["kin"][v][sc]
             for v in vs]
        ax.plot(x, k, "k_", ms=14, mew=2, label="kinematics")
        ax.axhline(0, color="#333", lw=.8)
        ax.set_title(SLAB[sc] + (" (− shuffle)" if sc.startswith("cca") or sc == "plane" else ""),
                     loc="left", fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels([v.replace("|", "\n") for v in vs], fontsize=6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.2, axis="y")
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"Delay {COND[2:-4]}: network vs M1 subspace / reach-structure similarity over 12 M1 versions "
                 "(trained, mean of 20 seeds)", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"{STEM}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
