"""
rotational_dynamics_progression_seed2.py
========================================
Show what the *actual* jPCA rotational dynamics look like as training
progresses, side-by-side with the component-score curves.

For a single seed (default 2 — matches progression_components_seed_2.svg),
draw jPC1-vs-jPC2 phase portraits at a handful of training milestones:
MLP on the top row, RNN on the bottom row, columns = training steps.
Each panel is annotated with its RGR / R²_skew so the phase portrait can be
read directly against the metric progression figure.

    cd scripts && python rotational_dynamics_progression_seed2.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import jPCA

import progression_analysis as pa

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 2
# Milestones (in k-steps) spanning the 0–3M window of the metric figure.
MILESTONES_K = [10, 100, 300, 500, 1000, 1500, 2000, 2500, 3000]
SAVE_PATH = os.path.join("figures_progression",
                         f"rotational_dynamics_progression_seed_{SEED}.svg")


def _panel(ax, mat_template, ts_k, model_key):
    """Load one checkpoint's .mat, fit jPCA, draw phase plane + RGR label."""
    path = pa._find_mat(mat_template, SEED, ts_k)
    if path is None:
        ax.set_visible(False)
        return

    datas, times = pa.load_mat_as_list(path)
    if datas is None:
        ax.set_visible(False)
        return

    n_conds = len(datas)
    D = datas[0].shape[1]
    num_jpcs = min(pa.NUM_JPCS, D, n_conds - 1)
    if num_jpcs < 2:
        ax.set_visible(False)
        return

    tstart, tend = times[0], times[-1]
    try:
        jpca_model = jPCA.JPCA(num_jpcs=num_jpcs)
        projected, _, _, _ = jpca_model.fit(
            datas, times=times, tstart=tstart, tend=tend
        )
    except Exception as e:
        print(f"  [{model_key}] {ts_k}k jPCA failed: {e}")
        ax.set_visible(False)
        return

    pa._draw_phase_plane(ax, projected, model_key)

    # Annotate with RGR so the picture lines up with the metric curve.
    rgr, r2_skew, r2_full = pa._compute_rgr(
        datas, times, jpca_model, tstart=tstart, tend=tend
    )
    if np.isfinite(rgr):
        ax.text(0.03, 0.97, f"RGR={rgr:.2f}\nR²sk={r2_skew:.2f}",
                transform=ax.transAxes, fontsize=6, va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none",
                          alpha=0.6))


def main():
    os.makedirs(pa.SAVE_DIR, exist_ok=True)
    ncols = len(MILESTONES_K)
    fig, axes = plt.subplots(2, ncols, figsize=(ncols * 2.0, 4.6),
                             squeeze=False)

    model_items = [("MLP", pa.MLP_MAT_TEMPLATE), ("RNN", pa.RNN_MAT_TEMPLATE)]

    for col, ts_k in enumerate(MILESTONES_K):
        for row, (model_key, mat_template) in enumerate(model_items):
            ax = axes[row, col]
            _panel(ax, mat_template, ts_k, model_key)
            if ax.get_visible():
                if col == 0:
                    ax.set_ylabel(f"{model_key}\njPC2", fontsize=8)
                if row == 1:
                    ax.set_xlabel("jPC1", fontsize=7)
                if row == 0:
                    ax.set_title(pa._format_x(ts_k), fontsize=9)

    plt.suptitle(
        f"Rotational dynamics over training — jPC1 vs jPC2  (seed {SEED})",
        fontsize=11, y=1.02,
    )
    plt.tight_layout()
    plt.savefig(SAVE_PATH, dpi=150, bbox_inches="tight")
    png_path = SAVE_PATH.replace(".svg", ".png")
    plt.savefig(png_path, dpi=150, bbox_inches="tight")
    print(f"Saved {SAVE_PATH}\nSaved {png_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
