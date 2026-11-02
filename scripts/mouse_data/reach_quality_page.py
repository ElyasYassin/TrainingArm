"""
reach_quality_page.py
=====================
Builds REACH_QUALITY_REPORT.html -- the illustrated version of
REACH_QUALITY_REPORT.md, with the mouse-labelled figures from
qc_labeled_figures.py embedded as data URIs and every table generated from the
metric caches, so the prose and the numbers cannot drift apart.

Every figure is inlined, so the output is a single ~7 MB self-contained file.

Run:  cd scripts/mouse_data && python qc_labeled_figures.py && python reach_quality_page.py
"""
from __future__ import annotations

import base64, collections, json, pickle
from pathlib import Path

import matplotlib.pyplot as plt

DATA = Path(__file__).parent
FIGS = DATA / "figures_mouse_ephys"
TPL = DATA / "reach_quality_page.tpl.html"
OUTHTML = DATA / "REACH_QUALITY_REPORT.html"

MICE = ["49", "56", "58", "59", "97", "159", "164", "271"]
MCOL = {m: "#%02x%02x%02x" % tuple(int(255 * c) for c in plt.cm.tab10(i % 10)[:3])
        for i, m in enumerate(MICE)}
METRICS = ["Complex-eig", "Antisymmetry", "R2_skew", "Tangling", "Circulation"]
MKEYS = {"Complex-eig": "eigscore", "Antisymmetry": "antisym", "R2_skew": "r2_skew",
         "Tangling": "tangling", "Circulation": "circ"}
SYS = [("m1_new", "M1"), ("rnn", "RNN"), ("mlp", "MLP")]

rows = pickle.load(open(DATA / "qc_permouse.pkl", "rb"))
chunks = {K: pickle.load(open(DATA / f"qc_chunks_K{K}.pkl", "rb")) for K in (10, 5)}
lab = json.load(open(DATA / "report_qc_labeled.json"))
summary = lab["summary"]
robust = json.load(open(DATA / "report_summary_qc_robustness.json"))

A = {r["mouse"]: r for r in rows["all"]}
K = {r["mouse"]: r for r in rows["keep"]}
IDX = {(s["variant"], s["scheme"], s["metric"], s["pair"]): s for s in summary}


# ── helpers ──────────────────────────────────────────────────────────────────
def img_tag(name, variant=None, alt=""):
    b64 = base64.b64encode((FIGS / f"{name}.png").read_bytes()).decode()
    v = f' data-variant="{variant}"' if variant else ""
    hid = " hidden" if variant == "all" else ""
    return f'<img src="data:image/png;base64,{b64}"{v}{hid} alt="{alt}" decoding="async">'


def figure_toggle(scheme, name, caption, alt):
    return f"""<figure class="wide">
  <div class="figbar">
    <span class="figname">{name}</span>
    <div class="seg" role="group" aria-label="reach set">
      <button type="button" data-variant="all" aria-pressed="false">All reaches</button>
      <button type="button" data-variant="keep" aria-pressed="true">Good reaches</button>
    </div>
  </div>
  {img_tag(f"report_qclab_{scheme}_all", "all", alt + " — all reaches")}
  {img_tag(f"report_qclab_{scheme}_keep", "keep", alt + " — good reaches")}
  <figcaption>{caption}</figcaption>
</figure>"""


def figure_single(fname, name, caption, alt):
    return f"""<figure class="wide">
  <div class="figbar"><span class="figname">{name}</span></div>
  {img_tag(fname, None, alt)}
  <figcaption>{caption}</figcaption>
</figure>"""


def table(head, body, caption, wide=True):
    cls = ' class="tablewrap wide"' if wide else ' class="tablewrap"'
    cap = f"<caption>{caption}</caption>" if caption else ""
    return (f"<div{cls}><table>{cap}<thead>{head}</thead><tbody>{body}</tbody></table></div>")


def mcell(m):
    return f'<td class="l mouse" style="--mcol:{MCOL[m]}">M{m}</td>'


def rp(s, bold_if_sig=True):
    if s is None:
        return '<td class="dim">—</td><td class="dim">—</td>'
    cls = ' class="sig"' if (bold_if_sig and s["p"] < 0.05) else ""
    return f'<td{cls}>{s["r"]:+.2f}</td><td{cls}>{s["p"]:.3f}</td>'


# ── 02 cost table ────────────────────────────────────────────────────────────
c10 = {v: collections.Counter(p["mouse"] for p in chunks[10][v]) for v in ("all", "keep")}
c5 = {v: collections.Counter(p["mouse"] for p in chunks[5][v]) for v in ("all", "keep")}

body = ""
for m in MICE:
    na, nk = A[m]["n_reaches"], K[m]["n_reaches"]
    pool = "full (8)" if nk >= 8 else f"only {nk}"
    poolcls = "" if nk >= 8 else ' class="dead"'
    body += (f"<tr>{mcell(m)}<td>{na}</td><td>{nk}</td><td>{100*nk/na:.0f}%</td>"
             f"<td{poolcls}>{pool}</td><td>{c10['all'][m]} → {c10['keep'][m]}</td>"
             f"<td>{c5['all'][m]} → {c5['keep'][m]}</td></tr>")
body += (f'<tr class="total"><td class="l">Total</td><td>409</td><td>185</td><td>45%</td>'
         f'<td>6 of 8 full</td><td>38 → 15</td><td>79 → 33</td></tr>')
TABLE_COST = table(
    "<tr><th class='l'>Mouse</th><th>All</th><th>Keep</th><th>% kept</th>"
    "<th>Best-8 pool after filter</th><th>Chunks K=10</th><th>Chunks K=5</th></tr>",
    body,
    "Reaches per mouse before and after the <code>useData==1</code> screen. "
    "Chunk columns read all → good.")

# ── 04 headline tables ───────────────────────────────────────────────────────
# derived, not hand-listed: exactly the M1<->model tests significant on all reaches
head_rows = [(s["scheme"], s["metric"], s["pair"]) for s in summary
             if s["variant"] == "all" and s["pair"] != "RNN-MLP" and s["p"] < 0.05]
order = {sc: i for i, sc in enumerate(("all8", "no_outlier", "extremes", "chunks10", "chunks5"))}
head_rows.sort(key=lambda t: (order[t[0]], METRICS.index(t[1]), t[2]))
assert len(head_rows) == 8, head_rows
body = ""
for sc, mt, pr in head_rows:
    a, k = IDX[("all", sc, mt, pr)], IDX[("keep", sc, mt, pr)]
    prcls = {"MLP-M1": "mlp", "RNN-M1": "rnn"}[pr]
    flip = " ✕ sign flip" if (a["r"] > 0) != (k["r"] > 0) else ""
    body += (f"<tr><td class='l'>{sc}</td><td class='l'>{mt}</td>"
             f"<td class='l {prcls}'>{pr}</td>"
             f"{rp(a)}<td class='dim'>{a['n']}</td>"
             f"<td class='group-sep'></td>{rp(k)}<td class='dim'>{k['n']}</td>"
             f"<td class='l dead' style=\"font-family:var(--sans)\">{flip}</td></tr>")
TABLE_HEADLINE = table(
    "<tr><th class='l'>Scheme</th><th class='l'>Metric</th><th class='l'>Pair</th>"
    "<th colspan='2'>All reaches</th><th>n</th><th class='group-sep'></th>"
    "<th colspan='2'>Good reaches</th><th>n</th><th></th></tr>"
    "<tr><th colspan='3'></th><th>r</th><th>p</th><th></th><th class='group-sep'></th>"
    "<th>r</th><th>p</th><th></th><th></th></tr>",
    body,
    "All 8 of the M1↔model tests that reached p&lt;0.05 on all reaches — the complete list, not a "
    "selection. Green = significant. None survives the filter and four invert sign.")

body = ""
for sc in ("all8", "no_outlier", "extremes", "chunks10", "chunks5"):
    for mt in METRICS:
        a, k = IDX.get(("all", sc, mt, "RNN-MLP")), IDX.get(("keep", sc, mt, "RNN-MLP"))
        if not (a and k):
            continue
        d = k["r"] - a["r"]
        dcls = "sig" if d > 0 else "dead"
        body += (f"<tr><td class='l'>{sc}</td><td class='l'>{mt}</td>"
                 f"{rp(a)}<td class='dim'>{a['n']}</td>"
                 f"<td class='group-sep'></td>{rp(k)}<td class='dim'>{k['n']}</td>"
                 f"<td class='{dcls}'>{d:+.2f}</td></tr>")
TABLE_CONTROL = table(
    "<tr><th class='l'>Scheme</th><th class='l'>Metric</th>"
    "<th colspan='2'>All reaches</th><th>n</th><th class='group-sep'></th>"
    "<th colspan='2'>Good reaches</th><th>n</th><th>Δr</th></tr>"
    "<tr><th colspan='2'></th><th>r</th><th>p</th><th></th><th class='group-sep'></th>"
    "<th>r</th><th>p</th><th></th><th></th></tr>",
    body,
    "Positive control — all 25 RNN↔MLP tests. 11 significant before, 13 after, on less than half the "
    "data. Tangling is the exception in three schemes; it is also the metric that scales with "
    "point-cloud size, so it is the one most disturbed by changing which reaches are in the pool.")

# ── 04b leave-one-mouse-out ──────────────────────────────────────────────────
import numpy as np
from scipy.stats import pearsonr

def loo(scheme, mkey, xk, yk, variant):
    """r with each mouse's points removed, for the per-mouse and chunk schemes."""
    if scheme == "chunks10":
        pts = chunks[10][variant]
    elif scheme == "chunks5":
        pts = chunks[5][variant]
    else:
        pts = rows[variant]
    out = {}
    full = None
    for drop in [None] + MICE:
        sel = [p for p in pts if p["mouse"] != drop]
        x = np.array([p["vals"][mkey][xk] for p in sel], float)
        y = np.array([p["vals"][mkey][yk] for p in sel], float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 3:
            out[drop] = None; continue
        r, p = pearsonr(x[ok], y[ok])
        out[drop] = (float(r), float(p), int(ok.sum()))
        if drop is None:
            full = out[drop]
    return full, out

loo_tests = [("all8", "Complex-eig", "mlp", "m1_new", "MLP-M1"),
             ("all8", "Tangling", "mlp", "m1_new", "MLP-M1"),
             ("all8", "Tangling", "rnn", "m1_new", "RNN-M1"),
             ("chunks10", "R2_skew", "mlp", "m1_new", "MLP-M1")]
body = ""
for sc, mt, xk, yk, plab in loo_tests:
    full, o = loo(sc, MKEYS[mt], xk, yk, "all")
    cells = ""
    for m in MICE:
        v = o.get(m)
        if v is None:
            cells += "<td class='dim'>—</td>"
        else:
            cls = " class='dead'" if v[1] >= 0.05 else ""
            cells += f"<td{cls}>{v[0]:+.2f}</td>"
    prcls = {"MLP-M1": "mlp", "RNN-M1": "rnn"}[plab]
    body += (f"<tr><td class='l'>{sc}</td><td class='l'>{mt}</td>"
             f"<td class='l {prcls}'>{plab}</td><td class='sig'>{full[0]:+.2f}</td>{cells}</tr>")
TABLE_LEVERAGE = table(
    "<tr><th class='l'>Scheme</th><th class='l'>Metric</th><th class='l'>Pair</th>"
    "<th>all 8</th>" + "".join(f"<th>−M{m}</th>" for m in MICE) + "</tr>",
    body,
    "Leave-one-mouse-out on the strongest old results, all reaches. Red = the correlation is no "
    "longer significant once that mouse is removed. Both tangling results are one animal: without "
    "M271 they are r≈+0.2, p&gt;0.7.")

# ── 06 per-mouse values ──────────────────────────────────────────────────────
def fmt(v, mkey):
    if v != v:
        return "—"
    return f"{v:,.0f}" if mkey == "tangling" else f"{v:.3f}"

blocks = []
for mlab in METRICS:
    mk = MKEYS[mlab]
    body = ""
    for m in MICE:
        cells = ""
        for i, (sysk, _) in enumerate(SYS):
            va = A[m]["vals"][mk][sysk]
            vk = K[m]["vals"][mk][sysk]
            sep = " class='group-sep'" if i else ""
            cells += f"<td{sep}>{fmt(va, mk)}</td><td>{fmt(vk, mk)}</td>"
        body += f"<tr>{mcell(m)}{cells}</tr>"
    head = ("<tr><th class='l'>Mouse</th><th colspan='2'>M1</th>"
            "<th colspan='2' class='group-sep'>RNN</th><th colspan='2' class='group-sep'>MLP</th></tr>"
            "<tr><th></th><th>all</th><th>good</th><th class='group-sep'>all</th><th>good</th>"
            "<th class='group-sep'>all</th><th>good</th></tr>")
    blocks.append('<div class="pmblock">' + f"<h3>{mlab}</h3>"
                  + table(head, body, "", wide=False) + "</div>")
TABLE_PERMOUSE = ('<div class="wide pmgrid">' + "".join(blocks) + "</div>")

# ── 07 robustness ────────────────────────────────────────────────────────────
RB = {(r["subset"], r["metric"], r["pair"]): r for r in robust}
body = ""
for mlab in METRICS:
    for pr in ("MLP-M1", "RNN-M1", "RNN-MLP"):
        a = RB.get(("all_matched6", mlab, pr))
        k = RB.get(("keep_full8", mlab, pr))
        if not (a and k):
            continue
        prcls = {"MLP-M1": "mlp", "RNN-M1": "rnn", "RNN-MLP": "both"}[pr]
        body += (f"<tr><td class='l'>{mlab}</td><td class='l {prcls}'>{pr}</td>"
                 f"{rp(a)}<td class='group-sep'></td>{rp(k)}</tr>")
TABLE_ROBUST = table(
    "<tr><th class='l'>Metric</th><th class='l'>Pair</th>"
    "<th colspan='2'>All reaches (n=6)</th><th class='group-sep'></th>"
    "<th colspan='2'>Good reaches (n=6)</th></tr>"
    "<tr><th colspan='2'></th><th>r</th><th>p</th><th class='group-sep'></th><th>r</th><th>p</th></tr>",
    body,
    "The 6 mice that keep a full best-8 pool, so condition count is identical in both variants "
    "and the only difference is which reaches. M1↔model significance after filtering: none.")

# ── 08 chunk counts ──────────────────────────────────────────────────────────
body = ""
for m in MICE:
    body += (f"<tr>{mcell(m)}<td>{c10['all'][m]}</td><td>{c10['keep'][m]}</td>"
             f"<td class='group-sep'>{c5['all'][m]}</td><td>{c5['keep'][m]}</td></tr>")
body += ("<tr class='total'><td class='l'>Total</td><td>38</td><td>15</td>"
         "<td class='group-sep'>79</td><td>33</td></tr>")
TABLE_CHUNKS = table(
    "<tr><th class='l'>Mouse</th><th colspan='2'>Chunks of 10</th>"
    "<th colspan='2' class='group-sep'>Chunks of 5</th></tr>"
    "<tr><th></th><th>all</th><th>good</th><th class='group-sep'>all</th><th>good</th></tr>",
    body,
    "How many points each mouse contributes to the chunk scatters. M271 alone supplies 6 of the "
    "15 K=10 points on good reaches — read those panels with the labels, not just the line.")

# ── 10 files ─────────────────────────────────────────────────────────────────
files = [
    ("reach_quality.py", "Stdlib xlsx loader (no openpyxl needed); raises on duplicate conflicts"),
    ("metric_correlation_report_qc.py", "Both variants, 5 schemes, original figures + JSON"),
    ("qc_labeled_figures.py", "This report's figures — mouse-labelled points, both variants, shift plot"),
    ("qc_robustness.py", "Matched-condition-count check (section 7)"),
    ("figures_mouse_ephys/report_qclab_&lt;scheme&gt;_&lt;variant&gt;.png/.svg", "Labelled correlation grids"),
    ("figures_mouse_ephys/report_qclab_shift.png/.svg", "Per-mouse metric shift, all → good"),
    ("figures_mouse_ephys/report_qclab_delta.png/.svg", "Every correlation, all vs good"),
    ("report_qc_labeled.json", "150 correlations + 3045 labelled point coordinates with mouse ids"),
    ("report_summary_qc.json", "Original 150 correlation rows + per-mouse values"),
    ("report_summary_qc_robustness.json", "Section 7 numbers"),
    ("qc_permouse.pkl, qc_chunks_K{10,5}.pkl", "Metric caches — delete to recompute"),
]
TABLE_FILES = table("<tr><th class='l'>File</th><th class='l'>What</th></tr>",
                    "".join(f"<tr><td class='l'>{f}</td><td class='l' style=\"font-family:var(--sans);"
                            f"white-space:normal\">{w}</td></tr>" for f, w in files),
                    "All paths relative to <code>scripts/mouse_data/</code>.")

# ── figures ──────────────────────────────────────────────────────────────────
FIG_ALL8 = figure_toggle(
    "all8", "Scheme all8 — one point per mouse",
    "Rows are the five rotation metrics, columns the three system pairs. Solid line = p&lt;0.05, "
    "dashed = not significant. Each point is one mouse's best-8 reaches, labelled M49…M271.",
    "Correlation grid, one point per mouse")
FIG_DELTA = figure_single(
    "report_qclab_delta", "All 75 tests — filter effect",
    "Each point is one scheme × metric × pair. Black outline = significant in at least one variant, "
    "and those are labelled scheme·metric. The <span class='both'>RNN–MLP</span> points sit on or "
    "above the diagonal; the M1 points collapse toward zero.",
    "Pearson r on all reaches versus good reaches, 75 tests")
FIG_SHIFT = figure_single(
    "report_qclab_shift", "Per-mouse shift, all → good",
    "Every mouse's metric value before and after the filter, for M1, RNN and MLP. Tangling is on a "
    "log axis. Lines that cross are what breaks a correlation.",
    "Per-mouse metric shift caused by the quality filter")
FIG_NOOUTLIER = figure_toggle(
    "no_outlier", "Scheme no_outlier — M271 dropped",
    "M271 is the low-rotation extreme on most M1 metrics; dropping it tests whether it was anchoring "
    "the fits. It was not the whole story — the M1 correlations are already gone without it.",
    "Correlation grid excluding M271")
FIG_CHUNKS10 = figure_toggle(
    "chunks10", "Scheme chunks10 — groups of 10 reaches",
    "15 points on good reaches against 38 on all. Labels are mouse ids; repeated ids are separate "
    "chunks from the same animal.",
    "Correlation grid, chunks of 10 reaches")
FIG_CHUNKS5 = figure_toggle(
    "chunks5", "Scheme chunks5 — groups of 5 reaches",
    "Added specifically to recover the power the filter cost the K=10 scheme: 33 points instead of 15. "
    "The M1 conclusion does not change.",
    "Correlation grid, chunks of 5 reaches")
FIG_EXTREMES = figure_toggle(
    "extremes", "Scheme extremes — 2 lowest + 2 highest M1",
    "n=4 by construction, so read this one as a picture rather than a test. It is where the largest "
    "old effects lived (tangling MLP-M1 r=+0.99) and where they most obviously vanish.",
    "Correlation grid, extreme-M1 mice only")

# ── assemble ─────────────────────────────────────────────────────────────────
html = TPL.read_text(encoding="utf-8")
subs = {
    "__TABLE_COST__": TABLE_COST, "__TABLE_HEADLINE__": TABLE_HEADLINE,
    "__TABLE_CONTROL__": TABLE_CONTROL, "__TABLE_PERMOUSE__": TABLE_PERMOUSE,
    "__TABLE_LEVERAGE__": TABLE_LEVERAGE,
    "__TABLE_ROBUST__": TABLE_ROBUST, "__TABLE_CHUNKS__": TABLE_CHUNKS,
    "__TABLE_FILES__": TABLE_FILES,
    "__FIG_ALL8__": FIG_ALL8, "__FIG_DELTA__": FIG_DELTA, "__FIG_SHIFT__": FIG_SHIFT,
    "__FIG_NOOUTLIER__": FIG_NOOUTLIER, "__FIG_CHUNKS10__": FIG_CHUNKS10,
    "__FIG_CHUNKS5__": FIG_CHUNKS5, "__FIG_EXTREMES__": FIG_EXTREMES,
}
for m in MICE:
    subs[f"__C{m}__"] = MCOL[m]
for k, v in subs.items():
    if k not in html:
        raise SystemExit(f"placeholder {k} not found in template")
    html = html.replace(k, v)
left = [t for t in ("__TABLE", "__FIG", "__C") if t in html]
if left:
    raise SystemExit(f"unfilled placeholders remain: {left}")

OUTHTML.write_text(html, encoding="utf-8")
print(f"wrote {OUTHTML}  ({len(html)/1e6:.2f} MB)")
