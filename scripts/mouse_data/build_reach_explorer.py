"""
build_reach_explorer.py
=======================
Rebuild the interactive reach explorer -- every annotated reach in
df_reaches.json, per mouse, on a shared log axis against the 1/3 s model window.

Emits a single self-contained HTML file: the payload is inlined into
reach_explorer.tpl.html, so the page has no external data dependency.

    payload   978 reaches x [gid, mouse, duration_s, kept, behaviour, end_cat]
              + per-mouse rotation metrics in both windows, for the 8 analysed mice

Run:  cd scripts/mouse_data && conda run -n myosuite python build_reach_explorer.py
Then publish reach_explorer.html as an artifact (or just open it).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from reach_quality import keep_gids  # noqa: E402

FPS = 150.0
MODEL_WIN = 50 / FPS
BEH = ["success", "grasp_fail", "reach_fail", "retrieval_fail"]
CAT = ["handLost", "handStop", "manualAnnotation", "newReach", "noPellet", "reachLost"]
SCREENED = ["49", "56", "58", "59", "97", "159", "164", "271"]
TPL = HERE / "reach_explorer.tpl.html"
OUT = HERE / "reach_explorer.html"


def main():
    d = json.load(open(HERE / "df_reaches.json"))
    keep = set(keep_gids())
    rows = []
    for k in d["index"]:
        gid = int(d["index"][k])
        rows.append([gid, int(d["mouse"][k]),
                     round((d["reachEnd"][k] - d["reachInit"][k]) / FPS, 4),
                     1 if gid in keep else 0,
                     BEH.index(str(d["behaviors"][k])),
                     CAT.index(str(d["end_category"][k]))])

    metrics = {}
    for tag, fname in (("true", "report_summary_qc.json"),
                       ("model", "report_summary_aligned.json")):
        pm = json.load(open(HERE / fname))["per_mouse"]
        for var in ("all", "keep"):
            for r in pm[var]:
                metrics.setdefault(r["mouse"], {})[f"{tag}_{var}"] = {
                    mk: [round(v["m1_new"], 5), round(v["rnn"], 5), round(v["mlp"], 5)]
                    for mk, v in r["vals"].items()}

    payload = {"beh": BEH, "cat": CAT, "rows": rows, "metrics": metrics,
               "screened": SCREENED, "fps": FPS, "model_win": round(MODEL_WIN, 6)}
    html = TPL.read_text(encoding="utf-8").replace(
        "__PAYLOAD__", json.dumps(payload, separators=(",", ":")))
    OUT.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT.name} ({len(html.encode('utf-8'))//1024} KB, "
          f"{len(rows)} reaches, {len({r[1] for r in rows})} mice)")


if __name__ == "__main__":
    main()
