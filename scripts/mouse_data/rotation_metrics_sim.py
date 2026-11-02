"""
rotation_metrics_sim.py
=======================
The 5 rotation metrics (rotation_metrics.py), restricted to mice that have
muscle simulations (a muscle_solution_*.sto in SimulationResults that maps,
via df_reaches.json, to a mouse with a neural .mat). Figures get a _sim suffix.

Run in the myosuite env:
    cd scripts/mouse_data && python rotation_metrics_sim.py
"""
import json
from pathlib import Path

from rotation_metrics import run

# reach index -> mouse id, from df_reaches.json
raw = json.load(open("df_reaches.json"))
idx_to_mouse = {int(raw["index"][k]): int(raw["mouse"][k]) for k in raw["index"]}

# global reach ids that have a muscle simulation
sim_gids = {int(p.stem.split("_")[-1])
            for p in Path("SimulationResults").glob("*/muscle_solution_*.sto")}

sim_mice = sorted({str(idx_to_mouse[g]) for g in sim_gids if g in idx_to_mouse}, key=int)
print(f"Mice with muscle simulations ({len(sim_mice)}): {sim_mice}\n")

run(keep=set(sim_mice), suffix="_sim")
