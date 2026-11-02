"""
visualize_reach.py
==================
Look at the reaches. Two modes:

  detail   one reach, four panels — the 3D limb path, marker speed against the
           reach and solve windows, the six joint angles, and the 21 muscle
           activations. This is the view for "does this look like a reach".

  grid     many reaches as small paw paths, coloured by whether the quality
           screen kept them. This is the view for scanning a mouse, or for
           seeing what the screen is actually selecting.

Everything is drawn on clip time, where the clip always begins 0.226667 s before
reach onset (clip_duration − reach_duration is constant across all 524 reaches).
The shaded band is the fixed 1/3 s window the OpenSim solve covers and the only
interval the trained networks ever see — so a reach whose movement continues
past the band is a reach the networks only partly observed.

Examples
--------
    python visualize_reach.py --gid 2705                # M271's 8.17 s reach
    python visualize_reach.py --gid 2702 2705 --tag m271
    python visualize_reach.py --mouse 271 --n 24        # grid for one mouse
    python visualize_reach.py --longest 12              # the longest reaches
    python visualize_reach.py --mouse 97 --n 24 --all   # include dropped reaches

Run with the myosuite env (needs numpy + matplotlib; reach_quality is stdlib).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

HERE = Path(__file__).parent
SIM = HERE / "SimulationResults"
OUT = HERE / "figures_reaches"
sys.path.insert(0, str(HERE))
from reach_quality import keep_gids  # noqa: E402

FPS = 150.0
CLIP_OFFSET = 0.226667      # clip start -> reach onset, constant for every reach
SOLVE_WIN = 50 / FPS        # 1/3 s
C_KEEP, C_DROP, C_WIN, C_REACH = "#2f7d5c", "#a6342b", "#4a7fb5", "#3f4650"
JOINTS = ["shoulder elv", "shoulder ext", "shoulder rot",
          "elbow flex", "radius rot", "wrist"]


# ── loading ─────────────────────────────────────────────────────────────────
def reach_table():
    d = json.load(open(HERE / "df_reaches.json"))
    out = {}
    for k in d["index"]:
        gid = int(d["index"][k])
        out[gid] = {
            "mouse": str(d["mouse"][k]),
            "dur": (d["reachEnd"][k] - d["reachInit"][k]) / FPS,
            "to_max": (d["reachMax"][k] - d["reachInit"][k]) / FPS,
            "behavior": str(d["behaviors"][k]),
            "end": str(d["end_category"][k]),
        }
    return out


def csv_paths():
    return {int(p.stem.split("_")[-1]): p
            for p in SIM.glob("*/kinematics_*.csv")
            if p.stem.split("_")[-1].isdigit()}


def read_markers(path):
    """time + paw/wrist/shoulder/elbow xyz. Header misspells shoulder_z."""
    lines = [l for l in path.read_text().splitlines() if l.strip()]
    cols = [c.strip().replace("Sshoulder", "shoulder") for c in lines[0].split(",")]
    data = np.array([r.split(",") for r in lines[1:]], dtype=float)
    d = {c: data[:, i] for i, c in enumerate(cols)}
    marks = {}
    for m in ("paw", "wrist", "shoulder", "elbow"):
        if all(f"{m}_{a}" in d for a in "xyz"):
            marks[m] = np.stack([d[f"{m}_{a}"] for a in "xyz"], axis=1)
    return d["time"], marks


def read_sto(path):
    lines = path.read_text().splitlines()
    hdr = next(i for i, l in enumerate(lines) if l.strip().lower() == "endheader") + 1
    cols = lines[hdr].split("\t")
    data = np.array([l.split("\t") for l in lines[hdr + 1:] if l.strip()], dtype=float)
    ang = [i for i, c in enumerate(cols) if "/jointset/" in c and c.endswith("/value")]
    act = [i for i, c in enumerate(cols) if "/forceset/" in c and c.endswith("/activation")]
    return data[:, ang], data[:, act]


# ── drawing ─────────────────────────────────────────────────────────────────
def _band(ax, dur, ymin, ymax):
    """Shade the solve window and outline the reach."""
    ax.axvspan(CLIP_OFFSET, CLIP_OFFSET + SOLVE_WIN, color=C_WIN, alpha=.16, zorder=0)
    ax.axvline(CLIP_OFFSET, color=C_REACH, lw=1.2, ls="--", zorder=2)
    ax.axvline(CLIP_OFFSET + dur, color=C_REACH, lw=1.2, ls=":", zorder=2)


def detail(gid, meta, cpaths, keep, outdir):
    t, marks = read_markers(cpaths[gid])
    info = meta[gid]
    kept = gid in keep
    sto = cpaths[gid].parent / f"muscle_solution_{gid}.sto"
    angles, acts = read_sto(sto) if sto.exists() else (None, None)

    fig = plt.figure(figsize=(14.5, 8.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.35, 1.0], hspace=.34, wspace=.26)

    # ---- A: 3D limb path ---------------------------------------------------
    ax = fig.add_subplot(gs[:, 0], projection="3d")
    within = (t >= CLIP_OFFSET) & (t <= CLIP_OFFSET + info["dur"])
    for m, col, lw in (("paw", None, 2.2), ("elbow", "#9aa5a0", 1.2)):
        if m not in marks:
            continue
        P = marks[m]
        if col is None:
            pts = P[within].reshape(-1, 1, 3)
            segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
            lc = __import__("mpl_toolkits.mplot3d.art3d", fromlist=["Line3DCollection"]) \
                .Line3DCollection(segs, cmap="viridis", linewidth=lw)
            lc.set_array(np.linspace(0, 1, len(segs)))
            ax.add_collection3d(lc)
            ax.scatter(*P[within][0], s=42, color="#2f7d5c", label="onset", zorder=5)
            ax.scatter(*P[within][-1], s=42, color="#a6342b", label="end", zorder=5)
            lim = np.stack([P[within].min(0), P[within].max(0)])
        else:
            ax.plot(*P[within].T, color=col, lw=lw, alpha=.75, label="elbow")
    pad = max(0.002, 0.25 * float(np.ptp(lim, axis=0).max()))
    c = lim.mean(0)
    for setter, i in ((ax.set_xlim, 0), (ax.set_ylim, 1), (ax.set_zlim, 2)):
        setter(c[i] - pad, c[i] + pad)
    ax.set_xlabel("x", fontsize=8); ax.set_ylabel("y", fontsize=8)
    ax.set_zlabel("z", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title("A  Limb path over the reach\npaw coloured by time, elbow in grey",
                 fontsize=10, loc="left")
    ax.legend(fontsize=8, loc="upper left", frameon=False)

    # ---- B: speed ----------------------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    for m, col, lw in (("paw", C_REACH, 1.9), ("elbow", "#9aa5a0", 1.2)):
        if m not in marks:
            continue
        v = np.linalg.norm(np.gradient(marks[m], t, axis=0), axis=1)
        ax.plot(t, v, color=col, lw=lw, label=m)
    _band(ax, info["dur"], *ax.get_ylim())
    ax.set_xlim(0, t[-1])
    ax.set_xlabel("clip time (s)", fontsize=9)
    ax.set_ylabel("marker speed (m/s)", fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=.25)
    over = info["dur"] > SOLVE_WIN
    ax.axvline(CLIP_OFFSET + info["to_max"], color=C_REACH, lw=1, ls="-.", alpha=.7)
    ax.set_title("B  Speed — band is the solve window; dashed onset, "
                 "dash-dot peak, dotted end", fontsize=10, loc="left")
    if over:
        ax.text(.985, .93, f"reach outlasts the window by "
                           f"{info['dur'] - SOLVE_WIN:.2f} s",
                transform=ax.transAxes, ha="right", va="top", fontsize=9,
                color=C_DROP, fontweight="bold")

    # ---- C: joint angles ---------------------------------------------------
    ax = fig.add_subplot(gs[1, 1])
    if angles is not None and angles.size:
        ts = np.linspace(CLIP_OFFSET, CLIP_OFFSET + SOLVE_WIN, angles.shape[0])
        for j in range(angles.shape[1]):
            ax.plot(ts, np.degrees(angles[:, j]), lw=1.5,
                    label=JOINTS[j] if j < len(JOINTS) else f"dof {j}")
        ax.legend(fontsize=7.5, ncol=2, frameon=False)
    ax.set_xlim(0, t[-1])
    _band(ax, info["dur"], *ax.get_ylim())
    ax.set_xlabel("clip time (s)", fontsize=9)
    ax.set_ylabel("joint angle (deg)", fontsize=9)
    ax.grid(alpha=.25)
    ax.set_title("C  Joint angles — only defined inside the solve window",
                 fontsize=10, loc="left")

    # ---- D: muscle activations --------------------------------------------
    ax = fig.add_subplot(gs[:, 2])
    if acts is not None and acts.size:
        im = ax.imshow(acts.T, aspect="auto", origin="lower", cmap="magma",
                       vmin=0, vmax=1,
                       extent=[CLIP_OFFSET, CLIP_OFFSET + SOLVE_WIN, 0, acts.shape[1]])
        fig.colorbar(im, ax=ax, fraction=.046, pad=.03, label="activation")
        ax.set_yticks(np.arange(0, acts.shape[1], 4) + .5)
        ax.set_yticklabels(np.arange(0, acts.shape[1], 4))
    ax.set_xlabel("clip time (s)", fontsize=9)
    ax.set_ylabel("muscle", fontsize=9)
    ax.set_title("D  21 muscle activations\nOpenSim solution, non-converged",
                 fontsize=10, loc="left")

    tag = "KEPT" if kept else "DROPPED"
    fig.suptitle(f"reach {gid} · M{info['mouse']} · {info['dur']:.3f} s · "
                 f"{info['behavior']} / {info['end']} · quality screen: {tag}",
                 fontsize=13, y=.99,
                 color=C_KEEP if kept else C_DROP)
    outdir.mkdir(exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(outdir / f"reach_{gid}.{ext}", dpi=160 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)
    print(f"  reach_{gid}.png/.svg   M{info['mouse']}  {info['dur']:.3f}s  {tag}")


def grid(gids, meta, cpaths, keep, outdir, name):
    n = len(gids)
    cols = min(6, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.5 * cols, 2.6 * rows),
                             squeeze=False)
    for ax in axes.ravel():
        ax.set_axis_off()
    for i, gid in enumerate(gids):
        ax = axes[i // cols][i % cols]
        ax.set_axis_on()
        t, marks = read_markers(cpaths[gid])
        info = meta[gid]
        within = (t >= CLIP_OFFSET) & (t <= CLIP_OFFSET + info["dur"])
        P = marks["paw"][within]
        pts = P[:, :2].reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap="viridis", linewidth=1.6)
        lc.set_array(np.linspace(0, 1, len(segs)))
        ax.add_collection(lc)
        ax.scatter(*P[0, :2], s=14, color="#2f7d5c", zorder=4)
        ax.scatter(*P[-1, :2], s=14, color="#a6342b", zorder=4)
        ax.autoscale_view()
        ax.set_aspect("equal", adjustable="datalim")
        kept = gid in keep
        ax.set_title(f"{gid} · {info['dur']:.2f}s", fontsize=8.5,
                     color=C_KEEP if kept else C_DROP,
                     fontweight="bold" if kept else "normal")
        for s in ax.spines.values():
            s.set_color(C_KEEP if kept else C_DROP)
            s.set_linewidth(1.6 if kept else .8)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"{name} — paw path in x–y over the reach · "
                 f"green start, red end · title/border: "
                 f"kept vs dropped by the quality screen", fontsize=11, y=1.0)
    fig.tight_layout()
    outdir.mkdir(exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(outdir / f"grid_{name}.{ext}", dpi=150 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)
    print(f"  grid_{name}.png/.svg   {n} reaches")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gid", type=int, nargs="+", help="detail view for these reaches")
    ap.add_argument("--mouse", help="grid view for one mouse")
    ap.add_argument("--longest", type=int, help="grid of the N longest reaches overall")
    ap.add_argument("--n", type=int, default=18, help="reaches in a grid (default 18)")
    ap.add_argument("--all", action="store_true",
                    help="include reaches the screen dropped (default: kept only)")
    ap.add_argument("--tag", help="name for the grid output file")
    ap.add_argument("--out", default=str(OUT), help="output directory")
    a = ap.parse_args()

    meta, cpaths, keep = reach_table(), csv_paths(), set(keep_gids())
    outdir = Path(a.out)
    have = [g for g in cpaths if g in meta]
    print(f"{len(have)} reaches with marker files; {len(keep & set(have))} kept by the screen")

    if a.gid:
        for g in a.gid:
            if g not in cpaths:
                print(f"  gid {g}: no marker file")
                continue
            detail(g, meta, cpaths, keep, outdir)
        return

    pool = have if a.all else [g for g in have if g in keep]
    if a.mouse:
        pool = [g for g in pool if meta[g]["mouse"] == a.mouse]
        pool.sort()
        name = a.tag or f"M{a.mouse}" + ("_all" if a.all else "")
    elif a.longest:
        pool.sort(key=lambda g: -meta[g]["dur"])
        pool = pool[:a.longest]
        name = a.tag or f"longest{a.longest}" + ("_all" if a.all else "")
    else:
        pool.sort()
        name = a.tag or "sample"
    if not pool:
        raise SystemExit("no reaches matched")
    grid(pool[:a.n] if not a.longest else pool, meta, cpaths, keep, outdir, name)


if __name__ == "__main__":
    main()
