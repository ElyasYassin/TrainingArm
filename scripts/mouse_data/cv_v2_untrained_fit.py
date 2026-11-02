"""
cv_v2_untrained_fit.py
======================
Held-out muscle R2 of UNTRAINED networks, same v2 reaches / folds / scalers /
seeds as cv_v2_train.py, to compare with the trained networks' test R2.

Per (cond, arch, seed, fold), untrained net = torch.manual_seed(s); cls(...)
(exactly trained net s's starting point):
  raw     - the untrained network's own output (random readout)
  ridge   - untrained hidden states + a ridge readout fit on the fold's training
            reaches (reservoir / random-features baseline; alpha by 5-fold CV
            over whole training reaches, not time points)
Plus per fold:
  meantc  - predict the training reaches' mean muscle time course
            (no reach-specific information)
Trained test R2 read from cv_v2_state.pkl. R2 = 1 - MSE / var around the
training mean per muscle, as in cv_v2_train.py.

Output: cv_v2_untrained_fit.json
Run:    cd scripts/mouse_data && conda run -n myosuite python cv_v2_untrained_fit.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from cv_oof import folds_by_mouse, hidden, CLS                    # noqa: E402
from arch_common import DEVICE                                    # noqa: E402
from cv_v2_train import load_v2, inputs, ARCHS, K_FOLD, STATE, SEEDS_ALL   # noqa: E402

N_SEEDS = 5
ALPHAS = np.logspace(-3, 5, 17)
OUT = HERE / "cv_v2_untrained_fit.json"


def r2(pred, Y, mu):
    return 1 - float(((pred - Y) ** 2).mean()) / float(((Y - mu) ** 2).mean())


def ridge_by_reach(H, Y, k=5):
    """ridge readout; alpha chosen by k-fold CV over whole reaches (not time points)"""
    n, Hd, Mo = len(H), H.shape[-1], Y.shape[-1]
    grp = np.arange(n) % k
    err = []
    for a in ALPHAS:
        e = 0.0
        for g in range(k):
            m = Ridge(alpha=a).fit(H[grp != g].reshape(-1, Hd), Y[grp != g].reshape(-1, Mo))
            e += ((m.predict(H[grp == g].reshape(-1, Hd)) - Y[grp == g].reshape(-1, Mo)) ** 2).sum()
        err.append(e)
    a = ALPHAS[int(np.argmin(err))]
    m = Ridge(alpha=a).fit(H.reshape(-1, Hd), Y.reshape(-1, Mo))
    m.alpha_ = a
    return m


def main():
    gids, mouse_of, Xraw, Y = load_v2()
    fold = folds_by_mouse(mouse_of, K_FOLD)
    fidx = np.array([fold[g] for g in gids])
    seeds = SEEDS_ALL[:N_SEEDS]
    state = pickle.load(open(STATE, "rb"))
    Mo = Y.shape[-1]

    Xf = {}
    for f in range(K_FOLD):
        tr = np.where(fidx != f)[0]
        sc = StandardScaler().fit(np.concatenate([Xraw[i] for i in tr]))
        Xf[f] = np.stack([sc.transform(x).astype(np.float32) for x in Xraw])

    res = {"meantc": [], "rows": {}}
    for f in range(K_FOLD):
        tr, te = np.where(fidx != f)[0], np.where(fidx == f)[0]
        mu = Y[tr].reshape(-1, Mo).mean(0)
        res["meantc"].append(r2(np.broadcast_to(Y[tr].mean(0), Y[te].shape), Y[te], mu))

    for cond in ARCHS:
        for tag in ARCHS[cond]:
            rows = []
            for s in seeds:
                for f in range(K_FOLD):
                    tr, te = np.where(fidx != f)[0], np.where(fidx == f)[0]
                    mu = Y[tr].reshape(-1, Mo).mean(0)
                    U, off = inputs(cond, Xf[f])
                    torch.manual_seed(s)
                    np.random.seed(s)
                    net = CLS[tag](U.shape[-1], Mo).to(DEVICE).eval()
                    with torch.no_grad():
                        Ut = torch.from_numpy(U).to(DEVICE)
                        out = net(Ut)[:, off:].cpu().numpy()
                        H = hidden(net, Ut).cpu().numpy()[:, off:]
                    Hd = H.shape[-1]
                    rg = ridge_by_reach(H[tr], Y[tr])
                    pr = rg.predict(H[te].reshape(-1, Hd)).reshape(Y[te].shape)
                    rows.append(dict(seed=s, fold=f, trained=state[(cond, tag, s, f)]["test_r2"],
                                     raw=r2(out[te], Y[te], mu), ridge=r2(pr, Y[te], mu),
                                     alpha=float(rg.alpha_)))
            res["rows"][f"{cond}|{tag}"] = rows
            a = {k: np.array([r[k] for r in rows]) for k in ("trained", "ridge", "raw")}
            print(f"{cond:8s} {tag:10s} trained {a['trained'].mean():.3f}  "
                  f"untrained+ridge {a['ridge'].mean():.3f} ± {a['ridge'].std():.3f}  "
                  f"untrained raw {a['raw'].mean():+.2f}  "
                  f"trained>ridge {np.sum(a['trained'] > a['ridge'])}/{len(rows)}", flush=True)
    print(f"\nmean time course baseline: {np.mean(res['meantc']):.3f} ± {np.std(res['meantc']):.3f}")
    json.dump(res, OUT.open("w"), indent=1)


if __name__ == "__main__":
    main()
