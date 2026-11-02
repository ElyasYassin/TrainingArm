"""
m271_concordance_test.py
========================
Does M271 sit at the same extreme of the rotation metrics in the trained
policies as it does in M1 -- and is that concordance more than chance?

[[m271-joint-extremeness-not-significant]] tested this in 2026-08-11 on the
true-reach window under the v1 screen and got p=0.13. Both of those inputs have
since changed (model window; v2 screen), so it is re-run here rather than
assumed either way.

Orientation: every metric is signed so that HIGHER = LESS rotational, which is
what "M271 is at the extreme" is supposed to mean --
    eigscore, antisym, r2_skew, circ   negated (low value = less rotational)
    tangling                           as-is  (high value = less clean flow)

Two statistics, both with a label-permutation null (mouse labels shuffled
independently inside RNN and MLP, M1 held fixed, so the null preserves each
system's own distribution and destroys only the correspondence):

    concordance   sum |rank_model - rank_M1| over 5 metrics x 2 models; LOW
                  means the models put M271 where M1 does
    extremeness   how many of the 15 cells put M271 in the top 2 least-rotational

Run:  cd scripts/mouse_data && conda run -n myosuite python m271_concordance_test.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
N_PERM = 20000
RNG = np.random.default_rng(0)
TARGET = "271"
SYSTEMS = [("m1_new", "M1"), ("rnn", "RNN"), ("mlp", "MLP")]
# (key, label, sign) -- sign flips the metric so higher = less rotational
METRICS = [("eigscore", "Complex-eig", -1), ("antisym", "Antisymmetry", -1),
           ("r2_skew", "R2_skew", -1), ("circ", "Circulation", -1),
           ("tangling", "Tangling", +1)]


def ranks(vals):
    """1 = most extreme (least rotational) after sign orientation."""
    order = np.argsort(-np.asarray(vals))
    r = np.empty(len(vals), int)
    r[order] = np.arange(1, len(vals) + 1)
    return r


def run(per_mouse, variant, tag):
    rows = per_mouse[variant]
    mice = [r["mouse"] for r in rows]
    if TARGET not in mice:
        return
    ti = mice.index(TARGET)
    n = len(mice)

    R = {}   # (metric, system) -> rank vector over mice
    for mk, lab, sgn in METRICS:
        for sk, slab in SYSTEMS:
            R[(mk, sk)] = ranks([sgn * r["vals"][mk][sk] for r in rows])

    print(f"\n{'='*72}\n{tag}  —  {variant} reaches, {n} mice"
          f"\n{'='*72}")
    print(f"  {'metric':14s}{'M1':>7}{'RNN':>7}{'MLP':>7}    (1 = least rotational)")
    for mk, lab, _ in METRICS:
        print(f"  {lab:14s}" + "".join(
            f"{R[(mk, sk)][ti]:>5}/{n} " for sk, _ in SYSTEMS))

    def concordance(perm_r, perm_m):
        s = 0
        for mk, _, _ in METRICS:
            a = R[(mk, "m1_new")][ti]
            s += abs(R[(mk, "rnn")][perm_r][ti] - a)
            s += abs(R[(mk, "mlp")][perm_m][ti] - a)
        return s

    def extremeness(perm_r, perm_m):
        c = 0
        for mk, _, _ in METRICS:
            c += R[(mk, "m1_new")][ti] <= 2
            c += R[(mk, "rnn")][perm_r][ti] <= 2
            c += R[(mk, "mlp")][perm_m][ti] <= 2
        return c

    ident = np.arange(n)
    obs_c = concordance(ident, ident)
    obs_e = extremeness(ident, ident)

    null_c = np.empty(N_PERM, int)
    null_e = np.empty(N_PERM, int)
    for i in range(N_PERM):
        pr, pm = RNG.permutation(n), RNG.permutation(n)
        null_c[i] = concordance(pr, pm)
        null_e[i] = extremeness(pr, pm)

    p_c = (np.sum(null_c <= obs_c) + 1) / (N_PERM + 1)      # low = concordant
    p_e = (np.sum(null_e >= obs_e) + 1) / (N_PERM + 1)      # high = extreme
    print(f"\n  concordance  sum|rank_model - rank_M1| = {obs_c}"
          f"   null mean {null_c.mean():.1f} (sd {null_c.std():.1f})"
          f"   p = {p_c:.4f}")
    print(f"  extremeness  cells in the top 2 = {obs_e}/15"
          f"   null mean {null_e.mean():.1f} (sd {null_e.std():.1f})"
          f"   p = {p_e:.4f}")
    return {"variant": variant, "tag": tag, "n_mice": n,
            "ranks": {lab: {slab: int(R[(mk, sk)][ti]) for sk, slab in SYSTEMS}
                      for mk, lab, _ in METRICS},
            "concordance": {"obs": int(obs_c), "null_mean": float(null_c.mean()),
                            "p": float(p_c)},
            "extremeness": {"obs": int(obs_e), "null_mean": float(null_e.mean()),
                            "p": float(p_e)}}


def main():
    out = []
    for fname, tag in (("report_summary_aligned.json", "MODEL WINDOW (aligned, v2)"),
                       ("report_summary_qc.json", "TRUE-REACH WINDOW")):
        pm = json.load(open(HERE / fname))["per_mouse"]
        for variant in ("keep", "all"):
            res = run(pm, variant, tag)
            if res:
                out.append(res)
    json.dump(out, open(HERE / "m271_concordance_test.json", "w"), indent=1)
    print(f"\nWrote m271_concordance_test.json  ({N_PERM} permutations)")


if __name__ == "__main__":
    main()
