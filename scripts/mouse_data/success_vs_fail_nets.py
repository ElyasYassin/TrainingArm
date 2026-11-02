"""
success_vs_fail_nets.py
=======================
Do networks show the same failure-vs-success tangling trend as M1? Delay 50,
v2 reaches, 5 mice with both outcomes (M97 has no successes), 5 seeds per
architecture (per-reach cache of within_mouse_split.py), trained + untrained.

Per system, mouse, tangling variant:
  diff = logT(failure average) - logT(success average) at equal n (n = smaller
         group, random draws), z = diff / sd of a label-shuffle null.
Networks: the diff and null are averaged over the 5 seeds (same shuffled labels
for every seed), plus per-seed diffs.

Comparisons with M1:
  direction   pooled Stouffer Z over mice: do failures come out more tangled?
  profile     across-mouse r between M1 diffs and network diffs (n = 5 mice),
              per seed; and the same with the untrained twin's diffs partialled
  training    trained minus untrained diff
Variants: K 3/6/10 x median/p90 (eps 0.1); M1 raw and soft-normalised.

Output: success_vs_fail_nets.json, figures_mouse_ephys/success_vs_fail_nets.{png,svg}
Run:    cd scripts/mouse_data && conda run -n myosuite python success_vs_fail_nets.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from success_vs_fail import meta, logT                                 # noqa: E402
from within_mouse_split import SEEDS                                   # noqa: E402
from delay50_corr_scatter import ARCH                                  # noqa: E402

TV = [(k, 0.1, s) for s in ("median", "p90") for k in (3, 6, 10)]
N_OBS, N_PERM, N_PD = 60, 50, 8           # nets: draws for observed diff, perms, draws per perm
N_OBS_1, N_PERM_1, N_PD_1 = 300, 300, 20  # M1 / kin / muscles
OUT = HERE / "success_vs_fail_nets.json"
FIG = HERE / "figures_mouse_ephys"
rng = np.random.default_rng(23)


def diffs(Rs, name, v, lab, draws):
    """per-array matched diff (fail - success) with shared random draws."""
    a, b = np.where(~lab)[0], np.where(lab)[0]
    n = min(len(a), len(b))
    out = np.zeros(len(Rs))
    for _ in range(draws):
        ia, ib = rng.choice(a, n, replace=False), rng.choice(b, n, replace=False)
        out += [logT(R, ib, name, v) - logT(R, ia, name, v) for R in Rs]
    return out / draws


def stat(Rs, name, v, lab, n_obs, n_perm, n_pd):
    obs = diffs(Rs, name, v, lab, n_obs)
    null = np.array([diffs(Rs, name, v, rng.permutation(lab), n_pd).mean() for _ in range(n_perm)])
    return dict(diff=float(obs.mean()), seeds=obs.tolist(), sd=float(null.std()),
                z=float(obs.mean() / null.std()))


def systems():
    out = [("M1 raw", "M1", "raw"), ("M1 soft", "M1", "soft"), ("kinematics", "kinematics", None),
           ("muscles", "muscles", None)]
    for tag, lab, _ in ARCH:
        for tr in ("trained", "untrained"):
            out.append((f"{lab} {tr}", f"{tag}|{tr}", None))
    return out


def main():
    D = pickle.load(open(HERE / "within_mouse_split_cache.pkl", "rb"))
    S = D["sys"]
    mice = [m for m in D["mice"] if any(meta(g, "behaviors") == "success" for g in D["gids"][m])]
    lab = {m: np.array([str(meta(g, "behaviors")) != "success" for g in D["gids"][m]]) for m in mice}
    res = {"mice": mice, "variants": ["|".join(map(str, v)) for v in TV], "sys": {}}
    for nice, key, mnorm in systems():
        res["sys"][nice] = {}
        for v in TV:
            vk = "|".join(map(str, v))
            res["sys"][nice][vk] = {}
            for m in mice:
                if key == "M1":
                    r = stat([S["M1"][m]], "M1", v + (mnorm,), lab[m], N_OBS_1, N_PERM_1, N_PD_1)
                elif "|" not in key:
                    r = stat([S[key][m]], key, v, lab[m], N_OBS_1, N_PERM_1, N_PD_1)
                else:
                    r = stat([S[f"{key}|{s}"][m] for s in SEEDS], key, v, lab[m], N_OBS, N_PERM, N_PD)
                res["sys"][nice][vk][m] = r
        print(nice, "done", flush=True)
    summarise(res)
    json.dump(res, OUT.open("w"), indent=1)
    report(res)
    figure(res)


def pooled(d, mice):
    Z = sum(d[m]["z"] for m in mice) / np.sqrt(len(mice))
    return float(Z), float(2 * norm.sf(abs(Z)))


def pcorr(x, y, z):
    rx = x - np.polyval(np.polyfit(z, x, 1), z)
    ry = y - np.polyval(np.polyfit(z, y, 1), z)
    return float(np.corrcoef(rx, ry)[0, 1])


def summarise(res):
    mice = res["mice"]
    res["summary"] = {}
    for nice in res["sys"]:
        res["summary"][nice] = {}
        for vk in res["variants"]:
            d = res["sys"][nice][vk]
            Z, p = pooled(d, mice)
            s = dict(Z=Z, p=p, n_pos=int(sum(d[m]["diff"] > 0 for m in mice)))
            for mk in ("M1 raw", "M1 soft"):
                m1 = np.array([res["sys"][mk][vk][m]["diff"] for m in mice])
                if nice.startswith("M1"):
                    continue
                ns = len(d[mice[0]]["seeds"])
                X = np.array([[d[m]["seeds"][i] for m in mice] for i in range(ns)])
                s[f"r_{mk}"] = [float(np.corrcoef(m1, x)[0, 1]) for x in X]
                if nice.endswith("trained") and not nice.endswith("untrained"):
                    u = res["sys"][nice.replace("trained", "untrained")][vk]
                    U = np.array([[u[m]["seeds"][i] for m in mice] for i in range(ns)])
                    s[f"partial_{mk}"] = [pcorr(m1, x, uu) for x, uu in zip(X, U)]
            res["summary"][nice][vk] = s


def report(res):
    print("\nPOOLED DIRECTION: Stouffer Z of failure-minus-success (positive = failures more tangled), "
          "n_pos = mice with diff > 0 (of 5)")
    print(f"{'system':22s}" + "".join(f"{v:>15s}" for v in res["variants"]))
    for nice, d in res["summary"].items():
        print(f"{nice:22s}" + "".join(f"{d[v]['Z']:+7.2f}{'*' if d[v]['p'] < .05 else ' '} ({d[v]['n_pos']}/5)"
                                      for v in res["variants"]))
    for mk in ("M1 raw", "M1 soft"):
        print(f"\nPROFILE: across-mouse r with {mk} diffs, median over 5 seeds [partial | untrained twin]")
        for nice, d in res["summary"].items():
            if nice.startswith("M1"):
                continue
            print(f"{nice:22s}" + "".join(
                f"{np.median(d[v][f'r_{mk}']):+7.2f}" + (f" [{np.median(d[v][f'partial_{mk}']):+.2f}]"
                                                         if f"partial_{mk}" in d[v] else "        ")
                for v in res["variants"]))
    print("\nper-mouse diffs, K6 median")
    v = "6|0.1|median"
    for nice in res["sys"]:
        print(f"{nice:22s}" + "".join(f"{res['sys'][nice][v][m]['diff']:+7.2f}" for m in res["mice"]))


def figure(res):
    mice, V = res["mice"], res["variants"]
    names = list(res["sys"])
    fig, axes = plt.subplots(1, 3, figsize=(17, 6), gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
    ax = axes[0]
    Z = np.array([[res["summary"][n][v]["Z"] for v in V] for n in names])
    im = ax.imshow(Z, cmap="RdBu_r", vmin=-3.5, vmax=3.5, aspect="auto")
    for i in range(len(names)):
        for j in range(len(V)):
            ax.text(j, i, f"{Z[i, j]:+.1f}" + ("*" if res["summary"][names[i]][V[j]]["p"] < .05 else ""),
                    ha="center", va="center", fontsize=7.5)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xticks(range(len(V)))
    ax.set_xticklabels([v.replace("|0.1|", " ") for v in V], rotation=30, fontsize=8)
    ax.set_title("Direction: pooled Z, failure − success\n(red = failures more tangled, * p<.05)", loc="left", fontsize=10)
    plt.colorbar(im, ax=ax, fraction=.04)
    # profile scatter: M1 raw vs each trained arch, K6 median
    ax = axes[1]
    v = "6|0.1|median"
    m1 = np.array([res["sys"]["M1 raw"][v][m]["diff"] for m in mice])
    for tag, lab, col in ARCH:
        y = [res["sys"][f"{lab} trained"][v][m]["diff"] for m in mice]
        ax.plot(m1, y, "o-", color=col, label=lab, alpha=.85, lw=.8)
    y = [res["sys"]["kinematics"][v][m]["diff"] for m in mice]
    ax.plot(m1, y, "s--", color="#777", label="kinematics", lw=.8)
    for x, m in zip(m1, mice):
        ax.annotate(f"M{m}", (x, ax.get_ylim()[0]), fontsize=8, ha="center", va="bottom", color="#555")
    ax.axhline(0, color="#aaa", lw=1)
    ax.axvline(0, color="#aaa", lw=1)
    ax.set_xlabel("M1 failure − success (log tangling)")
    ax.set_ylabel("system failure − success (trained, mean of 5 seeds)")
    ax.set_title("Profile across mice (K6 median)", loc="left", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False)
    # profile r over variants
    ax = axes[2]
    for i, (tag, lab, col) in enumerate(ARCH):
        for j, tr in enumerate(("trained", "untrained")):
            vals = [np.median(res["summary"][f"{lab} {tr}"][v]["r_M1 raw"]) for v in V]
            ax.scatter(np.full(len(V), i + (j - .5) * .3), vals, color=col, marker="o" if j == 0 else "x", s=22,
                       label=None)
    vals = [np.median(res["summary"]["kinematics"][v]["r_M1 raw"]) for v in V]
    ax.scatter(np.full(len(V), len(ARCH)), vals, color="#777", marker="s", s=22)
    ax.axhline(0, color="#888", lw=1)
    ax.set_xticks(range(len(ARCH) + 1))
    ax.set_xticklabels([l for _, l, _ in ARCH] + ["kin"], rotation=20, fontsize=8.5)
    ax.set_ylabel("across-mouse r with M1 raw (median over seeds)")
    ax.set_title("Profile r per variant (o trained, x untrained)", loc="left", fontsize=10)
    for a in axes[1:]:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=.2)
    fig.suptitle("Delay 50: does the failure-vs-success tangling trend in M1 appear in the networks? "
                 f"(mice {', '.join('M' + m for m in mice)}; equal-n, label-shuffle null)", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"success_vs_fail_nets.{ext}", dpi=140, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
