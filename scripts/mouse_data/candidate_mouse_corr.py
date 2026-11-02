"""
candidate_mouse_corr.py
=======================
Across-mouse covariation with M1 for the candidate metrics -- the ones where
training goes significantly beyond the input (metrics_vs_untrained.py):
    Tangling      delay 25, delay 50, cue-only
    R2_skew       delay 25, delay 50, cue-only
    Antisymmetry  delay 25, delay 50, cue-only

Per network (20 seeds, trained and untrained): Pearson r over the 6 mice
between the network's and M1's reach-averaged metric (log scale for tangling).
Across seeds: mean r, t-test vs 0, trained vs untrained (Wilcoxon paired by
seed). Reference: r between kinematics and M1 over the same 6 mice -- if the
network correlates with M1 only as much as untrained networks or the
kinematics do, the correlation comes from the input, not from training.

Output: candidate_mouse_corr.json
Run:    cd scripts/mouse_data && conda run -n myosuite python candidate_mouse_corr.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, ttest_1samp, wilcoxon

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from metrics_vs_untrained import ALAB, UNTR, SEEDS, metrics_of          # noqa: E402
from tangling_compare import CONDS, CLAB                               # noqa: E402

CAND = [("tangling", "Tangling", True), ("r2_skew", "R²_skew", False),
        ("antisym", "Antisymmetry", False)]
CCONDS = ["fb25only", "fb50only", "cue"]
OUT = HERE / "candidate_mouse_corr.json"


def main():
    V = pickle.load(open(HERE / "metrics_vs_untrained_vals.pkl", "rb"))
    c = pickle.load(open(HERE / "tangling_robust_cache.pkl", "rb"))
    mice = V["mice"]
    kin = {m: metrics_of(c["sys"]["kinematics"][m]) for m in mice}
    res = {"mice": mice, "rows": {}}
    for mk, lab, logx in CAND:
        f = np.log if logx else (lambda x: x)
        m1 = f(np.array([V["M1"][m][mk] for m in mice]))
        rk = float(pearsonr(f(np.array([kin[m][mk] for m in mice])), m1)[0])
        print(f"\n{lab}: M1 per mouse " + " ".join(f"{V['M1'][m][mk]:.3g}" for m in mice)
              + f"   | kinematics vs M1 r {rk:+.2f}")
        res["rows"][mk] = {"kin_r": rk}
        for cond, _, archs in CONDS:
            if cond not in CCONDS:
                continue
            for tag in archs:
                r = {}
                for st, t in (("trained", tag), ("untrained", UNTR.get(tag, tag))):
                    r[st] = np.array([pearsonr(f(np.array([V["net"][(cond, st, t, s)][m][mk]
                                                           for m in mice])), m1)[0] for s in SEEDS])
                rt, ru = r["trained"], r["untrained"]
                row = dict(r_trained=rt.tolist(), r_untrained=ru.tolist(),
                           mean_trained=float(rt.mean()), mean_untrained=float(ru.mean()),
                           p_trained=float(ttest_1samp(rt, 0).pvalue),
                           p_vs_untrained=float(wilcoxon(rt - ru).pvalue),
                           n_pos=int(np.sum(rt > 0)))
                res["rows"][mk][f"{cond}|{tag}"] = row
                print(f"  {CLAB[cond]:14s}{ALAB[tag]:12s} trained r {row['mean_trained']:+.2f}"
                      f" (p {row['p_trained']:.3f}, {row['n_pos']}/20 +)   untrained r "
                      f"{row['mean_untrained']:+.2f}   trained vs untrained p {row['p_vs_untrained']:.3f}")
    json.dump(res, OUT.open("w"), indent=1)


if __name__ == "__main__":
    main()
