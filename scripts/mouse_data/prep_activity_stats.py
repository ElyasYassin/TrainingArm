"""
prep_activity_stats.py
======================
Paired statistics for the 20-seed output-null preparation run
(prep_activity.py --seeds 20). Tests fixed before the 20-seed results were seen.

Seed value = median over the 6 mice. Pairing: untrained seed s = trained seed s's
initial weights (gru_linear's untrained twin is the GRU+MLP init, UNTR mapping).
M1 reference = the 76 ms prep window (the networks' prep length).

  PRIMARY    potent_ratio, trained vs untrained, Wilcoxon signed-rank paired by
             seed, Holm over the 7 networks (cue x 4, cue_fb50 x 3)
  SECONDARY  distance to M1, d = median over mice |log net - log M1|, trained vs
             untrained, same pairing and Holm
  DESCRIPTIVE per mouse: seed-median trained net vs M1 (sign over 6 mice);
             seeds whose value lies inside M1's mouse range;
             align_rel / prep_mod trained vs untrained (exploratory, Holm per metric)

Output: prep_activity_stats.json, figures_mouse_ephys/prep_activity_20seed_paired.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python prep_activity_stats.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
IN = HERE / "prep_activity_20seed.json"
OUT = HERE / "prep_activity_stats.json"
FIG = HERE / "figures_mouse_ephys"
M1W = "prep76ms"
LAB = {"rnn": "GRU+MLP", "gru_linear": "GRU+lin", "pure_rnn": "vanilla RNN", "lstm": "LSTM"}
KEYS = ["potent_ratio", "align_rel", "prep_mod"]


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    res = json.load(open(IN))
    mice = [str(m) for m in res["mice"]]
    m1 = {k: np.array([res["M1"][M1W][m][k] for m in mice]) for k in KEYS}
    nets = sorted({k.rsplit("|", 1)[0] for k in res["nets"]}, key=lambda c: (c.split("|")[0] != "cue", c))

    def seed_mat(key, k):                    # (seeds, mice), seeds in a fixed order
        per = res["nets"][key]
        seeds = sorted(per, key=int)
        return seeds, np.array([[per[s][m][k] for m in mice] for s in seeds])

    rows = []
    for net in nets:
        st, T = seed_mat(f"{net}|trained", "potent_ratio")
        su, Un = seed_mat(f"{net}|untrained", "potent_ratio")
        assert st == su
        t, u = np.median(T, 1), np.median(Un, 1)
        dt = np.median(np.abs(np.log(T) - np.log(m1["potent_ratio"])), 1)
        du = np.median(np.abs(np.log(Un) - np.log(m1["potent_ratio"])), 1)
        tm = np.median(T, 0)                                     # per mouse, seed-median trained
        lo, hi = m1["potent_ratio"].min(), m1["potent_ratio"].max()
        expl = {}
        for k in KEYS[1:]:
            _, Tk = seed_mat(f"{net}|trained", k)
            _, Uk = seed_mat(f"{net}|untrained", k)
            a, b = np.median(Tk, 1), np.median(Uk, 1)
            expl[k] = dict(trained=float(np.median(a)), untrained=float(np.median(b)),
                           n_lower=int(np.sum(a < b)), p=float(wilcoxon(a, b).pvalue))
        rows.append(dict(
            net=net, n=len(t),
            trained=float(np.median(t)), untrained=float(np.median(u)),
            trained_iqr=[float(x) for x in np.percentile(t, [25, 75])],
            n_lower=int(np.sum(t < u)), p_primary=float(wilcoxon(t, u).pvalue),
            dist_trained=float(np.median(dt)), dist_untrained=float(np.median(du)),
            n_closer=int(np.sum(dt < du)), p_secondary=float(wilcoxon(dt, du).pvalue),
            mice_net_above_m1=int(np.sum(tm > m1["potent_ratio"])),
            per_mouse_trained=[float(x) for x in tm],
            seeds_in_m1_range=int(np.sum((t >= lo) & (t <= hi))),
            fold_from_m1=float(np.exp(np.median(dt))),
            exploratory=expl,
            _t=t.tolist(), _u=u.tolist()))
    for name, key in (("p_primary", "holm_primary"), ("p_secondary", "holm_secondary")):
        for r, a in zip(rows, holm([r[name] for r in rows])):
            r[key] = float(a)
    for k in KEYS[1:]:
        for r, a in zip(rows, holm([r["exploratory"][k]["p"] for r in rows])):
            r["exploratory"][k]["holm"] = float(a)

    sh = np.median([np.median(res["M1_shuffle"][M1W][m]["potent_ratio"]) for m in mice])
    print(f"M1 potent_ratio ({M1W}): median {np.median(m1['potent_ratio']):.3f}  "
          f"range {m1['potent_ratio'].min():.2f}-{m1['potent_ratio'].max():.2f}  spike shuffle {sh:.3f}")
    print("  per mouse " + " ".join(f"M{m} {v:.2f}" for m, v in zip(mice, m1["potent_ratio"])))
    print("\nPRIMARY potent_ratio trained vs untrained (Wilcoxon paired by seed, Holm over 7)")
    print(f"  {'network':22s} {'untr':>6s} {'trained [IQR]':>20s} {'lower':>6s} {'p':>9s} {'Holm':>8s}")
    for r in rows:
        print(f"  {r['net']:22s} {r['untrained']:6.3f} {r['trained']:7.3f} [{r['trained_iqr'][0]:.2f}-"
              f"{r['trained_iqr'][1]:.2f}] {r['n_lower']:3d}/{r['n']} {r['p_primary']:9.2g} {r['holm_primary']:8.2g}")
    print("\nSECONDARY distance to M1, median |log net - log M1| over mice (Holm over 7)")
    for r in rows:
        print(f"  {r['net']:22s} untr {r['dist_untrained']:.3f} -> trained {r['dist_trained']:.3f} "
              f"(x{r['fold_from_m1']:.2f})  closer {r['n_closer']:2d}/{r['n']}  p {r['p_secondary']:.2g}  "
              f"Holm {r['holm_secondary']:.2g}")
    print("\nDESCRIPTIVE trained net vs M1 per mouse")
    for r in rows:
        print(f"  {r['net']:22s} net > M1 in {r['mice_net_above_m1']}/6 mice   seeds inside M1 range "
              f"{r['seeds_in_m1_range']:2d}/{r['n']}   " + " ".join(f"{v:.2f}" for v in r["per_mouse_trained"]))
    print("\nEXPLORATORY trained vs untrained (Holm over 7 per metric)")
    for k in KEYS[1:]:
        for r in rows:
            e = r["exploratory"][k]
            print(f"  {k:10s} {r['net']:22s} {e['untrained']:8.3f} -> {e['trained']:7.3f}  "
                  f"lower {e['n_lower']:2d}/{r['n']}  Holm {e['holm']:.2g}")

    json.dump(dict(m1_window=M1W, mice=mice, m1_potent=m1["potent_ratio"].tolist(), m1_shuffle_median=float(sh),
                   rows=[{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]),
              OUT.open("w"), indent=1)
    figure(rows, m1["potent_ratio"], sh)


def figure(rows, m1p, sh):
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.axhspan(m1p.min(), m1p.max(), color="k", alpha=.08, lw=0)
    ax.axhline(np.median(m1p), color="k", lw=1.5, label=f"M1 median {np.median(m1p):.2f} (band = mouse range)")
    ax.axhline(sh, color="#999", ls="--", lw=1, label=f"M1 spike shuffle {sh:.2f}")
    for i, r in enumerate(rows):
        for a, b in zip(r["_u"], r["_t"]):
            ax.plot([i - .18, i + .18], [a, b], color="#bbb", lw=.6, zorder=1)
        ax.scatter([i - .18] * r["n"], r["_u"], s=10, color="#bcd8ea", zorder=2)
        ax.scatter([i + .18] * r["n"], r["_t"], s=10, color="#2b8cbe", zorder=2)
        star = "***" if r["holm_primary"] < .001 else "**" if r["holm_primary"] < .01 else \
            "*" if r["holm_primary"] < .05 else "n.s."
        ax.text(i, max(max(r["_u"]), max(r["_t"])) * 1.15, star, ha="center", fontsize=8)
    ax.set_yscale("log")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([("cue\n" if r["net"].startswith("cue|") else "cue+fb50\n") +
                        LAB[r["net"].split("|")[1]] for r in rows], fontsize=8)
    ax.set_ylabel("output-potent ratio (prep / move)\n< 1 = preparation output-null")
    ax.set_title("Output-null preparation, 20 seeds: untrained (light) -> trained (dark), paired by seed",
                 fontsize=10)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"prep_activity_20seed_paired.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
