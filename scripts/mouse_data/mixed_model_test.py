"""
mixed_model_test.py
===================
The test the chunk-level correlations have been owed: a mixed-effects model with
mouse as a random effect.

The problem it fixes. A chunk-level Pearson r treats 39 blocks as 39
observations, but they come from 7 mice and 46% of them are one mouse. Blocks
from the same animal share that animal's neurons, session and behaviour, so the
nominal n is far above the effective one and the p-value is anticonservative.

Two things are reported for every metric x architecture:

  1  MIXED MODEL     m1 ~ model + (1 | mouse). The fixed-effect slope is
                     identified mostly from WITHIN-mouse variation, so it asks:
                     within an animal, do blocks where the network is more
                     rotational have more rotational M1? ICC says how much of
                     the M1 variance is between animals in the first place.

  2  DECOMPOSITION   the naive correlation split into its between-mouse part
                     (correlate the mouse means) and its within-mouse part
                     (correlate after centring each variable within mouse).
                     This shows where a naive r actually comes from.

A naive r that is large while the within component is ~0 and the between
component carries everything is a correlation over ~7 animals wearing a
39-point disguise.

Run:  cd scripts/mouse_data && conda run -n myosuite python mixed_model_test.py
"""
from __future__ import annotations

import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import pearsonr

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

METRICS = [("r2_skew", "R2_skew"), ("eigscore", "Complex-eig"),
           ("antisym", "Antisymmetry"), ("circ", "Circulation"),
           ("tangling", "Tangling")]
MODELS = [("rnn", "RNN"), ("gru_linear", "GRUlin"),
          ("pure_rnn", "pureRNN"), ("mlp", "MLP")]
OUT = HERE / "mixed_model_test.json"


def frame(points, mk, sysk):
    return pd.DataFrame({
        "mouse": [p["mouse"] for p in points],
        "m1": [p["vals"][mk]["m1_new"] for p in points],
        "model": [p["vals"][mk][sysk] for p in points],
    }).dropna()


def decompose(df):
    """Split the naive correlation into between-mouse and within-mouse parts."""
    naive = pearsonr(df["model"], df["m1"])
    g = df.groupby("mouse")
    means = g.mean(numeric_only=True)
    between = pearsonr(means["model"], means["m1"]) if len(means) >= 3 else (np.nan, np.nan)
    w = df.copy()
    w["m1"] -= g["m1"].transform("mean")
    w["model"] -= g["model"].transform("mean")
    keep = w.groupby("mouse")["m1"].transform("size") > 1
    w = w[keep]
    within = pearsonr(w["model"], w["m1"]) if len(w) >= 3 else (np.nan, np.nan)
    return naive, between, within, len(means), len(w)


def fit(df):
    """m1 ~ model + (1 | mouse). Returns slope, p, and the ICC."""
    if df["mouse"].nunique() < 3:
        return None
    # scale both sides so the slope is comparable across metrics
    d = df.copy()
    for c in ("m1", "model"):
        s = d[c].std()
        d[c] = (d[c] - d[c].mean()) / (s if s > 0 else 1)
    try:
        res = smf.mixedlm("m1 ~ model", d, groups=d["mouse"]).fit(reml=True)
    except Exception:
        return None
    slope = float(res.params.get("model", np.nan))
    p = float(res.pvalues.get("model", np.nan))
    try:
        gv = float(res.cov_re.iloc[0, 0])
        icc = gv / (gv + float(res.scale))
    except Exception:
        icc = np.nan
    return slope, p, icc


def main():
    caches = {
        "chunks5": pickle.load(open(HERE / "variant_chunks_K5.pkl", "rb"))["keep"],
        "chunks10": pickle.load(open(HERE / "variant_chunks_K10.pkl", "rb"))["keep"],
    }
    out = {}
    for level, pts in caches.items():
        n_mice = len({p["mouse"] for p in pts})
        print(f"\n{'='*84}\n{level}: {len(pts)} blocks from {n_mice} mice"
              f"\n{'='*84}")
        print(f"  {'metric':13s}{'model':9s}"
              f"{'naive r':>10}{'p':>8}   |{'mixed slope':>13}{'p':>8}{'ICC':>7}"
              f"   |{'between r':>11}{'within r':>10}")
        for mk, mlab in METRICS:
            for sysk, slab in MODELS:
                df = frame(pts, mk, sysk)
                naive, between, within, nm, nw = decompose(df)
                f = fit(df)
                row = f"  {mlab:13s}{slab:9s}{naive[0]:+10.2f}{naive[1]:8.3f}   |"
                if f:
                    row += f"{f[0]:+13.2f}{f[1]:8.3f}{f[2]:7.2f}"
                else:
                    row += f"{'—':>13}{'—':>8}{'—':>7}"
                row += f"   |{between[0]:+11.2f}{within[0]:+10.2f}"
                print(row)
                out[f"{level}|{mlab}|{slab}"] = {
                    "naive_r": naive[0], "naive_p": naive[1],
                    "mixed_slope": f[0] if f else None,
                    "mixed_p": f[1] if f else None,
                    "icc": f[2] if f else None,
                    "between_r": between[0], "within_r": within[0],
                    "n_points": len(df), "n_mice": nm, "n_within": nw,
                }
            print()

    json.dump(out, open(OUT, "w"), indent=1)
    print(f"Wrote {OUT.name}")

    # ---- the headline: what happens to the R2_skew lead ---------------------
    print(f"\n{'='*84}\nthe R2_skew lead, before and after accounting for mouse"
          f"\n{'='*84}")
    print(f"  {'model':9s}{'naive r (p)':>18}{'mixed slope (p)':>20}"
          f"{'between':>10}{'within':>9}")
    for sysk, slab in MODELS:
        k = f"chunks5|R2_skew|{slab}"
        r = out[k]
        ms = (f"{r['mixed_slope']:+.2f} ({r['mixed_p']:.3f})"
              if r["mixed_slope"] is not None else "—")
        print(f"  {slab:9s}{r['naive_r']:+.2f} ({r['naive_p']:.3f})".ljust(29)
              + f"{ms:>18}{r['between_r']:+10.2f}{r['within_r']:+9.2f}")


if __name__ == "__main__":
    main()
