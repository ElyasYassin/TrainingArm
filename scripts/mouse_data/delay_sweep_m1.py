"""
delay_sweep_m1.py
=================
Do the delay-100 and delay-150 networks correspond to M1 better than delay 50?

Same networks, same pipeline, only the feedback delay changes (fb50only /
fb100only / fb150only: delayed joint kinematics, no cue; strict reachQuality_v2
split). 5 architectures x 20 seeds, trained + untrained. Within an architecture
seed s has the same initial weights at every delay (same 18 inputs), so delays
are compared PAIRED BY SEED (Wilcoxon), Holm over architecture x measure.

Measures, all already computed per seed by the upstream scripts:

  tangling_seed_report.json  (6 mice, reach-averaged trajectories, median Q)
    level      median over mice of |log(net / M1)|      -- distance, lower = closer
    across r   Pearson r of log tangling across the 6 mice, net vs M1
    training   trained minus untrained across r (what learning adds)
    robust     across r averaged over the 9 median-Q variants (K x eps)
  delay{50,100,150}_cca.json  (per-reach, 203 reaches)
    CV-CCA full / residual minus reach-shuffle, RSA, RSA | kinematics,
    jPC-plane CCA minus shuffle; default M1 (cut|20|onset) and the mean over
    the 12 rebuilt M1 versions; kinematics reference per delay is identical.

Output: delay_sweep_m1.json, figures_mouse_ephys/delay_sweep_m1.{png,svg}
Run:    cd scripts/mouse_data && python delay_sweep_m1.py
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
FIG = HERE / "figures_mouse_ephys"
OUT = HERE / "delay_sweep_m1.json"
DELAYS = [("fb50only", 50), ("fb100only", 100), ("fb150only", 150)]
ARCH = [("rnn", "GRU+MLP", "#2b8cbe"), ("gru_linear", "GRU+lin", "#4fa3d1"),
        ("lstm", "LSTM", "#2ca25f"), ("pure_rnn", "vanilla RNN", "#8c6bb1"),
        ("mlp", "MLP", "#d1660d")]
UNTR = {"gru_linear": "rnn"}
DEFV = "cut|20|onset"
# (key, label, higher_is_closer)
MEASURES = [("level", "Tangling distance from M1 |log fold|", False),
            ("across_r", "Across-mouse tangling r (log)", True),
            ("training_r", "Across r: trained − untrained", True),
            ("robust_r", "Across r, mean of 9 median-Q variants", True),
            ("cca_full", "CV-CCA full − shuffle", True),
            ("cca_resid", "CV-CCA residual − shuffle", True),
            ("rsa", "RSA (reach RDMs)", True),
            ("rsa_partial", "RSA | kinematics", True),
            ("plane", "jPC-plane CCA − shuffle", True)]


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, (len(ps) - i) * ps[k])
        adj[k] = min(1.0, run)
    return adj


def r_log(x, y):
    return float(np.corrcoef(np.log(x), np.log(y))[0, 1])


def tangling_measures(T, cond, tag, trained):
    st = "trained" if trained else "untrained"
    g = T["groups"][f"{cond}|{st}|{tag if trained else UNTR.get(tag, tag)}"]
    m1 = np.array(T["M1"])
    V = np.array(g["per_seed"])                                   # seeds x mice
    out = {"level": np.median(np.abs(np.log(V / m1)), 1),
           "across_r": np.array(g["r"])}
    # 9 median-Q variants: only means are stored, so recompute per seed is not
    # possible; carry the across-seed mean as a constant vector
    vs = [v for k, v in T["variants"].items() if k.endswith("|median")]
    key = f"{cond}|{st}|{tag if trained else UNTR.get(tag, tag)}"
    out["robust_r"] = np.full(len(V), np.mean([v[key]["mean_r"] for v in vs]))
    return out


def cca_measures(C, tag, trained, version):
    st = "trained" if trained else "untrained"
    d = C["nets"][f"{tag if trained else UNTR.get(tag, tag)}|{st}"]
    vs = C["versions"] if version == "all" else [version]
    get = lambda k: np.mean([np.array(d[v][k]) for v in vs], 0)   # noqa: E731
    return {"cca_full": get("cca_full") - get("cca_full_shuf"),
            "cca_resid": get("cca_resid") - get("cca_resid_shuf"),
            "rsa": get("rsa"), "rsa_partial": get("rsa_partial"), "plane": get("plane")}


def main():
    T = json.load(open(HERE / "tangling_seed_report.json"))
    C = {c: json.load(open(HERE / f"delay{d}_cca.json")) for c, d in DELAYS}
    kin = {v: {k: (C["fb50only"]["kin"][v][k] - C["fb50only"]["kin"][v].get(k + "_shuf", 0))
               if k.startswith("cca") else C["fb50only"]["kin"][v][k]
               for k in ("cca_full", "cca_resid", "rsa", "rsa_partial", "plane")}
           for v in (DEFV,)}
    res = {"seeds": T["seeds"], "mice": T["mice"], "M1": T["M1"], "kin_default": kin[DEFV],
           "values": {}, "tests": []}
    for version in (DEFV, "all"):
        for tag, lab, _ in ARCH:
            for cond, d in DELAYS:
                for trained in (True, False):
                    if not trained and tag == "gru_linear":
                        continue
                    v = tangling_measures(T, cond, tag, trained)
                    v.update(cca_measures(C[cond], tag, trained, version))
                    if trained:
                        u = tangling_measures(T, cond, UNTR.get(tag, tag), False)
                        v["training_r"] = v["across_r"] - u["across_r"]
                    res["values"][f"{version}|{tag}|{d}|{'trained' if trained else 'untrained'}"] = \
                        {k: np.asarray(x).tolist() for k, x in v.items()}

    # paired tests: delay 100 / 150 vs 50, trained networks
    for version in (DEFV, "all"):
        for tag, lab, _ in ARCH:
            base = res["values"][f"{version}|{tag}|50|trained"]
            for d in (100, 150):
                cur = res["values"][f"{version}|{tag}|{d}|trained"]
                for mk, _, hi in MEASURES:
                    if mk == "robust_r" or (version == "all" and mk in ("level", "across_r", "training_r")):
                        continue
                    a, b = np.array(cur[mk]), np.array(base[mk])
                    diff = (a - b) if hi else (b - a)                 # >0 = closer to M1 than delay 50
                    p = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
                    res["tests"].append(dict(version=version, arch=tag, delay=d, measure=mk,
                                             delay_value=float(np.mean(a)), d50_value=float(np.mean(b)),
                                             closer=float(np.mean(diff)), n_closer=int(np.sum(diff > 0)),
                                             p=p))
    for t, pa in zip(res["tests"], holm([t["p"] for t in res["tests"]])):
        t["p_holm"] = float(pa)
    json.dump(res, OUT.open("w"), indent=1)
    report(res)
    figure(res)


def report(res):
    V = res["values"]
    m = lambda k: float(np.mean(k))                                # noqa: E731
    print(f"M1 tangling per mouse {np.round(res['M1'], 3)}\n")
    for version in (DEFV, "all"):
        print(f"=== M1 version: {version}  (trained mean over 20 seeds; untrained in brackets) ===")
        for mk, lab, hi in MEASURES:
            if version == "all" and mk in ("level", "across_r", "training_r", "robust_r"):
                continue
            ref = f"   kin {res['kin_default'][mk]:+.3f}" if mk in res["kin_default"] and version == DEFV else ""
            print(f"{lab}  ({'higher' if hi else 'lower'} = closer){ref}")
            for tag, alab, _ in ARCH:
                cells = []
                for d in (50, 100, 150):
                    tr = V[f"{version}|{tag}|{d}|trained"][mk]
                    uk = f"{version}|{UNTR.get(tag, tag)}|{d}|untrained"
                    un = V[uk].get(mk) if uk in V else None
                    cells.append(f"{d:3d}: {m(tr):+.3f}" + (f" [{m(un):+.3f}]" if un is not None else "         "))
                sig = [t for t in res["tests"] if t["version"] == version and t["arch"] == tag
                       and t["measure"] == mk and t["p_holm"] < .05]
                flag = "  " + ", ".join(f"{t['delay']} {'closer' if t['closer'] > 0 else 'FURTHER'}"
                                         f" (p_holm {t['p_holm']:.3g}, {t['n_closer']}/20)" for t in sig) if sig else ""
                print(f"   {alab:12s} " + "   ".join(cells) + flag)
            print()
    T = [t for t in res["tests"]]
    print(f"{len(T)} paired tests (delay 100/150 vs 50), Holm: "
          f"{sum(t['p_holm'] < .05 and t['closer'] > 0 for t in T)} closer to M1, "
          f"{sum(t['p_holm'] < .05 and t['closer'] < 0 for t in T)} further")


def figure(res):
    V = res["values"]
    fig, axes = plt.subplots(2, 4, figsize=(17, 8))
    show = [mk for mk, _, _ in MEASURES if mk != "robust_r"]
    for ax, mk in zip(axes.flat, show):
        lab, hi = next((l, h) for k, l, h in MEASURES if k == mk)
        for tag, alab, col in ARCH:
            for st, ls, mfc in (("trained", "-", col), ("untrained", "--", "white")):
                if st == "untrained" and (tag == "gru_linear" or mk == "training_r"):
                    continue
                y = [np.array(V[f"{DEFV}|{tag}|{d}|{st}"][mk]) for d in (50, 100, 150)]
                mu = [a.mean() for a in y]
                se = [a.std(ddof=1) / np.sqrt(len(a)) for a in y]
                ax.errorbar([50, 100, 150], mu, se, color=col, ls=ls, marker="o", mfc=mfc,
                            ms=5, lw=1.4, capsize=2, label=f"{alab} {st}" if mk == show[0] else None)
        if mk in res["kin_default"]:
            ax.axhline(res["kin_default"][mk], color="k", lw=1, ls=":", label="kinematics" if mk == "cca_full" else None)
        if mk not in ("level",):
            ax.axhline(0, color="#999", lw=.6)
        ax.set_xticks([50, 100, 150])
        ax.set_xlabel("feedback delay (ms)")
        ax.set_title(lab + ("\n(lower = closer to M1)" if not hi else "\n(higher = closer to M1)"),
                     loc="left", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.2)
    axes.flat[0].legend(fontsize=6, frameon=False, ncol=2)
    axes.flat[4].legend(fontsize=7, frameon=False)
    fig.suptitle("Delay 50 vs 100 vs 150 ms: correspondence with M1 (strict v2 split, 20 seeds, "
                 "mean ± s.e.m.; solid trained, dashed untrained; default M1)", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"delay_sweep_m1.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
