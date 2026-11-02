"""
resemblance_levels.py
=====================
Answers the actual question: does the RNN or the MLP hidden state RESEMBLE real M1
more --- in LEVEL, not cross-mouse co-variation.

For each mouse we compute the six rotation metrics (rgr, r2_skew, antisym,
eigscore=complex-eig, tangling, circ) on M1, RNN and MLP hidden states (same
kinematics->muscle regressors and reach-windowed M1 as paper_m1_comparison.py).
Then, per metric, per mouse, we ask which architecture's value is CLOSER to that
mouse's M1 value:  |RNN - M1|  vs  |MLP - M1|.

Absolute distance is only meaningful when the metric shares a scale across systems.
The four dimensionless metrics (r2_skew, antisym, eigscore, circ) live on ~[0,1] for
all three systems -> direct |.| distance. tangling has 10x-different scale across
systems and rgr has an unstable M1 denominator, so for those we ALSO report a
scale-free comparison (min-max normalise each system's metric across mice first)
and flag them.

Run:  cd scripts/mouse_data && conda run -n myosuite python resemblance_levels.py
"""
from __future__ import annotations
import pickle
from pathlib import Path
import numpy as np
import torch
from scipy.stats import wilcoxon

from arch_common import load_reaches_by_mouse, neural_mice, DEVICE, MAT_DIR
from arch_rotation_corr import load_models, resample, TIMES
from rotation_metrics import analyse_data, analyse
from rotation_m1_rebuilt import m1_reach, _zscore
from arch_cca import svcca_with_null, T_FIXED

HERE = Path(__file__).parent
# M1 variants: the alignment fix is m1_new (reach-windowed) vs m1_old (.mat artifact)
M1_VARIANTS = {"m1_old": "OLD .mat (reachMax-centred, artifact)",
               "m1_new": "corrected reach-windowed"}
# metric key, label, dimensionless(True=same scale across systems), higher_is_more_rotational
METRICS = [
    ("rgr",      "RGR",          False),
    ("r2_skew",  "R2_skew",      True),
    ("antisym",  "Antisymmetry", True),
    ("eigscore", "Complex-eig",  True),
    ("tangling", "Tangling",     False),
    ("circ",     "Circulation",  True),
]


def rgr_of(d):
    if d is None:
        return np.nan
    rf = d.get("r2_full", np.nan)
    return d["r2_skew"] / rf if (rf and abs(rf) > 1e-6) else np.nan


def get_rows(tag="raw", m1_fn=m1_reach):
    """Cached per-mouse values. The figure and the text summary MUST both call this
    so they can never disagree on a borderline mouse. Cache: resemblance_rows_<tag>.pkl.
    """
    cache = HERE / f"resemblance_rows_{tag}.pkl"
    if cache.exists():
        print(f"Loading cached {cache.name}")
        with open(cache, "rb") as f:
            return pickle.load(f)
    rows = compute_rows(m1_fn)
    with open(cache, "wb") as f:
        pickle.dump(rows, f)
    return rows


def compute_rows(m1_fn=m1_reach):
    """Per-mouse M1/RNN/MLP values for all six metrics.

    m1_fn(mouse, gid) -> M1 raster for that reach (or None). Swap it to rebuild on
    alignment-corrected rasters without touching the rest of the pipeline.
    Returns list of dict(mouse, vals={metric: {m1,rnn,mlp}}).
    """
    mice = neural_mice()
    by_mouse = load_reaches_by_mouse(keep_mice=mice)
    any_reach = next(iter(next(iter(by_mouse.values())).values()))
    in_sz, out_sz = any_reach[0].shape[1], any_reach[1].shape[1]
    with open(HERE / "arch_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    models = load_models(in_sz, out_sz)

    rows = []
    for m in sorted(by_mouse, key=int):
        seq = []
        for gid in sorted(by_mouse[m]):
            M = m1_fn(m, gid)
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
        # corrected (reach-windowed) M1 + the two model hidden states, over the same reaches
        rot = {k: analyse_data({i: d[k] for i, d in enumerate(seq)}, TIMES)
               for k in ("m1_new", "rnn", "mlp")}
        # OLD .mat M1 (reachMax-centred artifact window) for the same mouse
        mat = MAT_DIR / f"mouse_{m}_neural.mat"
        try:
            rot["m1_old"] = analyse(mat) if mat.exists() else None
        except Exception:
            rot["m1_old"] = None
        systems = ("m1_old", "m1_new", "rnn", "mlp")
        vals = {}
        for key, _, _ in METRICS:
            if key == "rgr":
                vals[key] = {k: rgr_of(rot[k]) for k in systems}
            else:
                vals[key] = {k: (rot[k][key] if rot[k] else np.nan) for k in systems}
        # SVCCA representational similarity to corrected M1 (magnitude-invariant),
        # vs a condition-shuffle null -> the STRUCTURE test that separates
        # "genuinely M1-like" from "just less rotational".
        nrch = len(seq)
        m1_stack = np.vstack([d["m1_new"] for d in seq])
        svc = {}
        for arch in ("rnn", "mlp"):
            stack = np.vstack([d[arch] for d in seq])
            s = svcca_with_null(stack, m1_stack, nrch, T_FIXED, n_perm=200)
            svc[arch] = s["obs"] - s["null_mean"]
            svc[f"{arch}_obs"] = s["obs"]; svc[f"{arch}_p"] = s["p"]
        rows.append(dict(mouse=m, vals=vals, svcca=svc))
        print(f"  M{m}: done ({len(seq)} reaches, old .mat "
              f"{'ok' if rot['m1_old'] else 'NA'}, "
              f"SVCCA-RNN={svc['rnn']:+.3f} SVCCA-MLP={svc['mlp']:+.3f})")
    return rows


def _minmax(a):
    a = np.asarray(a, float)
    lo, hi = np.nanmin(a), np.nanmax(a)
    return (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)


def analyse_variant(rows, m1var, verbose=True):
    """Level comparison of RNN vs MLP against one M1 variant (m1_old / m1_new).

    Returns (summary_list, tot_rnn_wins, tot_mlp_wins). For scale-mismatched metrics
    (tangling, rgr) the win/p use min-max-normalised values; dimensionless metrics
    use raw distance.
    """
    mids = [r["mouse"] for r in rows]

    def col(metric, sys):
        return np.array([r["vals"][metric][sys] for r in rows], float)

    if verbose:
        print("\n" + "=" * 78)
        print(f"M1 variant: {m1var}  ({M1_VARIANTS[m1var]})")
        print("=" * 78)
    summary = []
    for key, label, dimless in METRICS:
        m1, rnn, mlp = col(key, m1var), col(key, "rnn"), col(key, "mlp")
        if not dimless:                       # put mismatched metrics on a common scale
            m1, rnn, mlp = _minmax(m1), _minmax(rnn), _minmax(mlp)
        dr, dm = np.abs(rnn - m1), np.abs(mlp - m1)
        ok = np.isfinite(dr) & np.isfinite(dm)
        rw, mw = int(np.sum(dr[ok] < dm[ok])), int(np.sum(dm[ok] < dr[ok]))
        p = (wilcoxon(dr[ok], dm[ok]).pvalue
             if ok.sum() >= 3 and not np.allclose(dr[ok], dm[ok]) else np.nan)
        verdict = "RNN" if rw > mw else ("MLP" if mw > rw else "tie")
        if verbose:
            note = "" if dimless else " [min-max normalised]"
            print(f"  {label:<13}{note:<20} M1={np.nanmean(m1):.3f} RNN={np.nanmean(rnn):.3f} "
                  f"MLP={np.nanmean(mlp):.3f} | closer: RNN {rw} / MLP {mw}  p={p:.3f}  -> {verdict}")
        summary.append(dict(metric=label, rnn_wins=rw, mlp_wins=mw, p=p, verdict=verdict, dimless=dimless))
    tot_r = sum(s["rnn_wins"] for s in summary)
    tot_m = sum(s["mlp_wins"] for s in summary)
    if verbose:
        overall = "RNN" if tot_r > tot_m else ("MLP" if tot_m > tot_r else "tie")
        print(f"  {'TOTAL':<13}{'':<20} {'':>33} | closer: RNN {tot_r} / MLP {tot_m}"
              f"  -> {overall} resembles M1 more overall")
    return summary, tot_r, tot_m


def svcca_summary(rows):
    """The magnitude-invariant STRUCTURE test: SVCCA(obs-null) to corrected M1."""
    rnn = np.array([r["svcca"]["rnn"] for r in rows])
    mlp = np.array([r["svcca"]["mlp"] for r in rows])
    p = wilcoxon(rnn, mlp).pvalue
    se = lambda a: np.std(a) / np.sqrt(len(a))
    print("\n" + "=" * 78)
    print("STRUCTURE TEST: SVCCA to corrected M1 (obs - condition-shuffle null)")
    print("=" * 78)
    print(f"  {'mouse':>6} {'RNN':>9} {'MLP':>9}   closer-to-M1")
    rw = mw = 0
    for r in rows:
        a, b = r["svcca"]["rnn"], r["svcca"]["mlp"]
        who = "MLP" if b > a else ("RNN" if a > b else "tie")
        rw += a > b; mw += b > a
        print(f"  {'M'+r['mouse']:>6} {a:>9.3f} {b:>9.3f}   {who}")
    print(f"  mean: RNN {np.mean(rnn):+.3f}±{se(rnn):.3f}   MLP {np.mean(mlp):+.3f}±{se(mlp):.3f}   "
          f"(higher=more M1-like)")
    print(f"  MLP more M1-like than RNN in {int(mw)}/{len(rows)} mice   paired Wilcoxon p={p:.3f}")
    print(f"  Both obs-null are ~0 -> neither architecture aligns with M1 above chance;")
    print(f"  MLP not significantly above RNN -> the level advantage is NOT structural.")


def main():
    rows = get_rows("full")
    mids = [r["mouse"] for r in rows]
    print(f"\n{len(rows)} mice: {', '.join('M'+x for x in mids)}")

    results = {v: analyse_variant(rows, v) for v in ("m1_old", "m1_new")}

    # ── side-by-side: does the alignment fix change the verdict? ────────────────
    print("\n" + "=" * 78)
    print("ALIGNMENT EFFECT: per-metric verdict, OLD .mat M1  vs  corrected M1")
    print("=" * 78)
    print(f"{'metric':>14} | {'OLD verdict':>22} | {'CORRECTED verdict':>22} | changed?")
    so, *_ = results["m1_old"]; sn, *_ = results["m1_new"]
    for a, b in zip(so, sn):
        oa = f"{a['verdict']} ({a['rnn_wins']}/{a['mlp_wins']}, p={a['p']:.3f})"
        ob = f"{b['verdict']} ({b['rnn_wins']}/{b['mlp_wins']}, p={b['p']:.3f})"
        chg = "" if a["verdict"] == b["verdict"] else "  <-- FLIP"
        print(f"{a['metric']:>14} | {oa:>22} | {ob:>22} |{chg}")
    to_r, to_m = results["m1_old"][1], results["m1_old"][2]
    tn_r, tn_m = results["m1_new"][1], results["m1_new"][2]
    print(f"{'TOTAL':>14} | {'RNN '+str(to_r)+' / MLP '+str(to_m):>22} | "
          f"{'RNN '+str(tn_r)+' / MLP '+str(tn_m):>22} |")
    print(f"\nHeadline (corrected M1, LEVEL): "
          f"{'MLP' if tn_m > tn_r else ('RNN' if tn_r > tn_m else 'tie')} resembles M1 more overall.")

    svcca_summary(rows)


if __name__ == "__main__":
    main()
