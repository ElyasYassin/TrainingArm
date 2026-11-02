"""
trajectory_shape_match.py
=========================
Does the cue-only GRU trajectory LOOK like M1 more than the vanilla RNN's does,
and is that shape-specific or just "a smooth curve"?

Per mouse: reach-averaged trajectory (per-reach z-scored as in
shared_rotation_figure), top-2 PC plane. Shape similarity to M1 =
1 - Procrustes disparity (scipy.spatial.procrustes: optimal translation,
rotation/reflection and scaling, so the arbitrary plane orientation does not
matter). 1 = identical shape, 0 = unrelated.

Systems: trained and untrained networks (kin, delay 50, cue; GRU+MLP, GRU+lin,
vanilla RNN), 20 seeds; kinematics; and a generic smooth U-shaped arc
(half ellipse, 50 points).
Controls:
  own vs other mouse  network trajectory of mouse m vs M1 of mouse m, against
                      M1 of the other mice (specificity)
  generic arc         how far "a smooth curve" gets
Stats: trained vs untrained Wilcoxon over seeds; GRU vs vanilla Mann-Whitney;
own vs other Wilcoxon over seeds.

Output: trajectory_shape_match.json
Run:    cd scripts/mouse_data && conda run -n myosuite python trajectory_shape_match.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import procrustes
from scipy.stats import wilcoxon, mannwhitneyu

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from shared_rotation_figure import zscored                             # noqa: E402
from reach_quality import keep_gids                                    # noqa: E402
from arch_common import DEVICE, load_reaches_by_mouse, neural_mice     # noqa: E402
from arch_rotation_corr import resample                                # noqa: E402
from tangling_compare import CLS, CONDS, inputs_for                    # noqa: E402
from cv_oof import hidden                                              # noqa: E402

SEEDS = json.load(open(HERE / "arch_seeds.json"))["seeds"]
NETS = [("cue", "rnn"), ("cue", "gru_linear"), ("cue", "pure_rnn"),
        ("fb50only", "rnn"), ("kin", "rnn")]
PREFIX = {c: p for c, p, _ in CONDS}
UNTR = {"gru_linear": "rnn"}
LAB = {"kin": "kin-driven", "fb50only": "delay 50", "cue": "cue only",
       "rnn": "GRU+MLP", "gru_linear": "GRU+lin", "pure_rnn": "vanilla RNN"}
OUT = HERE / "trajectory_shape_match.json"


def plane(Z):
    X = Z.mean(0)
    X = X - X.mean(0)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    return X @ Vt[:2].T


def sim(a, b):
    return 1.0 - procrustes(a, b)[2]


def main():
    al = pickle.load(open(HERE / "traj_by_mouse_aligned.pkl", "rb"))
    wk = pickle.load(open(HERE / "traj_with_kin.pkl", "rb"))
    keep = keep_gids("v2")
    bm = load_reaches_by_mouse(keep_mice=neural_mice())
    mice = sorted(json.load(open(HERE / "reach_all_metrics.json"))["points"], key=int)
    gids = {m: sorted(g for g in bm[m] if g in keep and g in al.get(m, {}) and g in wk.get(m, {})) for m in mice}
    M1 = {m: plane(np.stack([zscored(al[m][g]["m1_new"]) for g in gids[m]])) for m in mice}
    KIN = {m: plane(np.stack([zscored(wk[m][g]["kin"]) for g in gids[m]])) for m in mice}
    t = np.linspace(0, np.pi, 50)
    ARC = np.c_[np.cos(t), -np.sin(t) * 0.8]
    scaler = pickle.load(open(HERE / "arch_scaler_v2.pkl", "rb"))
    Xm = {m: np.stack([scaler.transform(bm[m][g][0]).astype(np.float32) for g in gids[m]]) for m in mice}
    Mo = bm[mice[0]][gids[mice[0]][0]][1].shape[-1]

    def score(P):
        own = [sim(M1[m], P[m]) for m in mice]
        other = [np.mean([sim(M1[o], P[m]) for o in mice if o != m]) for m in mice]
        return float(np.mean(own)), float(np.mean(other)), own

    res = {"mice": mice, "refs": {}, "nets": {}}
    m1_other = float(np.mean([np.mean([sim(M1[m], M1[o]) for o in mice if o != m]) for m in mice]))
    res["refs"]["M1 other mice"] = m1_other
    res["refs"]["kinematics"] = score(KIN)[:2]
    res["refs"]["generic U arc"] = float(np.mean([sim(M1[m], ARC) for m in mice]))

    for cond, tag in NETS:
        for trained in (True, False):
            ctag = tag if trained else UNTR.get(tag, tag)
            key = f"{cond}|{'trained' if trained else 'untrained'}|{ctag}"
            if key in res["nets"]:
                continue
            rows = []
            for s in SEEDS:
                torch.manual_seed(s)
                np.random.seed(s)
                U0, _ = inputs_for(cond, Xm[mice[0]][:1])
                n = CLS[ctag](U0.shape[-1], Mo).to(DEVICE)
                if trained:
                    n.load_state_dict(torch.load(HERE / f"{PREFIX[cond]}_{tag}_seed{s}.pt",
                                                 map_location=DEVICE, weights_only=True))
                n.eval()
                P = {}
                for m in mice:
                    U, off = inputs_for(cond, Xm[m])
                    with torch.no_grad():
                        H = hidden(n, torch.from_numpy(U).to(DEVICE)).cpu().numpy()[:, off:]
                    P[m] = plane(np.stack([zscored(resample(h)) for h in H]))
                own, other, per = score(P)
                rows.append(dict(seed=s, own=own, other=other, per_mouse=per,
                                 arc=float(np.mean([sim(ARC, P[m]) for m in mice]))))
            res["nets"][key] = rows
        print(f"   {cond} {tag} done", flush=True)
    json.dump(res, OUT.open("w"), indent=1)
    report(res)


def report(res):
    r = res["refs"]
    print(f"\nShape similarity to M1 (1 - Procrustes disparity; 1 = same shape), mean over 6 mice")
    print(f"   M1 vs other mice' M1 : {r['M1 other mice']:.3f}")
    print(f"   kinematics           : own {r['kinematics'][0]:.3f}  other {r['kinematics'][1]:.3f}")
    print(f"   generic smooth U arc : {r['generic U arc']:.3f}")
    print(f"\n   {'network':30s}{'own M1':>8s}{'other M1':>10s}{'p own>oth':>11s}{'untrained':>11s}{'p tr>un':>9s}"
          f"{'~U arc':>8s}")
    for key, rows in res["nets"].items():
        cond, tr, tag = key.split("|")
        if tr != "trained":
            continue
        u = res["nets"][f"{cond}|untrained|{UNTR.get(tag, tag)}"]
        a = np.array([x["own"] for x in rows]); o = np.array([x["other"] for x in rows])
        b = np.array([x["own"] for x in u])
        print(f"   {LAB[cond] + ' ' + LAB[tag]:30s}{a.mean():8.3f}{o.mean():10.3f}"
              f"{wilcoxon(a - o, alternative='greater').pvalue:11.3f}{b.mean():11.3f}"
              f"{wilcoxon(a - b).pvalue:9.3f}{np.mean([x['arc'] for x in rows]):8.3f}")
    g = np.array([x["own"] for x in res["nets"]["cue|trained|rnn"]])
    v = np.array([x["own"] for x in res["nets"]["cue|trained|pure_rnn"]])
    print(f"\n   cue GRU+MLP vs cue vanilla RNN: {g.mean():.3f} vs {v.mean():.3f}  MWU p {mannwhitneyu(g, v).pvalue:.4f}")
    print("   per mouse, cue GRU+MLP (mean over seeds): " + "  ".join(
        f"M{m} {np.mean([x['per_mouse'][i] for x in res['nets']['cue|trained|rnn']]):.2f}"
        for i, m in enumerate(res["mice"])))


if __name__ == "__main__":
    main()
