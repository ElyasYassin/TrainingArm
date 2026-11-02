"""
resim_opensim.py
================
Re-run the per-reach OpenSim/Moco muscle simulations with EXACT time alignment.

The original simulation script is lost. Its setup was reconstructed from the
files it left in SimulationResults/<session>/ (see memory note
opensim-time-stretch and the 2026-10-06 investigation):

    model           scaled_mouse.osim (identical in every session): 6 coords
                    (wrist_angle, radius_rot fixed by a zero-width range),
                    21 DeGrooteFregly2016 muscles, rigid tendon, activation
                    dynamics on (15 ms / 60 ms), markers handm (hand), elbow
                    (humerus), shoulderm (scapula), wristm (ground)
    target          adjusted_kinematics_{gid}.csv: 50 frames at 150 Hz
                    (0 .. 0.3267 s), columns time, paw xyz, wrist xyz,
                    shoulder xyz, elbow xyz, already in the model frame
    stage 1         torque-driven tracking (CoordinateActuators tau_<coord>),
                    250 iterations -> torque_solution_{gid}.sto
    stage 2         muscle-driven tracking + reserves (reserve_jointset_*),
                    goals "goal" (marker tracking) and "myeffort" (controls),
                    300 iterations -> muscle_solution_{gid}.sto
    THE DEFECT      both stages were solved over 0 .. 0.5267 s (44 mesh
                    intervals, 89 output rows) while the 0.3267 s target was
                    spread over that horizon: simulated hand matches the target
                    to 1.8 mm RMS only under t_target = 0.62 t_sim (4.7 mm at
                    real time). The movement was solved ~1.6x too slow, and
                    every solve stopped at Maximum_Iterations_Exceeded.

Modes:
    reproduce   the reconstructed ORIGINAL setup (stretched clock, 44
                intervals, 250/300 iterations) -- used only to validate the
                reconstruction against the existing files
    fixed       real time: horizon = the target's 0.3267 s, one mesh interval
                per video frame (49), so mesh points sit exactly on the 50
                frames; iteration cap MAX_ITER; status, iterations, objective
                terms and hand / elbow RMS tracking error recorded per reach

Outputs (never touches SimulationResults/):
    SimulationResults_v2/<session>/{torque,muscle}_solution_{gid}.sto
    SimulationResults_v2/<session>/muscle_kinematics_{gid}.csv  (handm, elbow)
    SimulationResults_v2/<session>/solve_log_{gid}.json
    (reproduce mode writes to SimulationResults_repro/ instead)

Runs in the `opensim` conda env (OpenSim 4.4, Moco):
    conda run -n opensim python resim_opensim.py --mode reproduce --gids 249,2120
    conda run -n opensim python resim_opensim.py --mode fixed --workers 10
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SRC = HERE / "SimulationResults"
FPS = 150.0
COORDS = ["elv_angle", "extension_angle", "rotation_angle", "elbow_flex",
          "wrist_angle", "radius_rot"]
# adjusted_kinematics column blocks -> model markers
TARGET_COLS = {"handm": (1, 2, 3), "elbow": (10, 11, 12)}
MARKER_WEIGHTS = {"handm": 1.0, "elbow": 0.1}
SETTINGS = {
    "reproduce": dict(stretch=0.5266666666666666 / 0.32666666666666666, intervals=44,
                      torque_iter=250, muscle_iter=300, out="SimulationResults_repro"),
    "fixed": dict(stretch=1.0, intervals=None, torque_iter=1000, muscle_iter=3000,
                  out="SimulationResults_v2"),
}
W_TRACK, W_EFFORT, RESERVE_FORCE, TAU_FORCE = 1.0, 0.001, 0.001, 0.01
SOLVER = "casadi"                         # set from --solver in main()


def find_reaches():
    out = []
    for sto in sorted(SRC.glob("*/muscle_solution_*.sto")):
        gid = int(sto.stem.split("_")[-1])
        out.append((sto.parent.name, gid))
    return out


def target_table(osim, session, gid, stretch):
    A = np.loadtxt(SRC / session / f"adjusted_kinematics_{gid}.csv", delimiter=",")
    table = osim.TimeSeriesTableVec3()
    labels = list(TARGET_COLS)
    table.setColumnLabels(osim.StdVectorString(labels))
    for row in A:
        vec = osim.RowVectorVec3(len(labels))
        for j, m in enumerate(labels):
            c = TARGET_COLS[m]
            vec[j] = osim.Vec3(float(row[c[0]]), float(row[c[1]]), float(row[c[2]]))
        table.appendRow(float(row[0]) * stretch, vec)
    table.addTableMetaDataString("Units", "m")
    return table, float(A[-1, 0]) * stretch, len(A)


def marker_goal(osim, table):
    ws = osim.SetMarkerWeights()
    for m, w in MARKER_WEIGHTS.items():
        ws.cloneAndAppend(osim.MarkerWeight(m, w))
    ref = osim.MarkersReference(table, ws)
    g = osim.MocoMarkerTrackingGoal("goal", W_TRACK)
    g.setMarkersReference(ref)
    g.setAllowUnusedReferences(True)
    return g


def solve_stage(osim, model_proc, table, t_end, intervals, max_iter, guess_traj=None):
    study = osim.MocoStudy()
    prob = study.updProblem()
    prob.setModelProcessor(model_proc)
    prob.setTimeBounds(0.0, t_end)
    prob.addGoal(marker_goal(osim, table))
    prob.addGoal(osim.MocoControlGoal("myeffort", W_EFFORT))
    solver = study.initCasADiSolver() if SOLVER == "casadi" else study.initTropterSolver()
    solver.set_num_mesh_intervals(intervals)
    solver.set_optim_max_iterations(max_iter)
    solver.set_optim_convergence_tolerance(1e-4)
    solver.set_optim_constraint_tolerance(1e-4)
    if SOLVER == "casadi":
        solver.set_parallel(0)
    if guess_traj is not None:
        guess = solver.createGuess()
        guess.insertStatesTrajectory(guess_traj.exportToStatesTable(), True)
        solver.setGuess(guess)
    sol = study.solve()
    if not sol.success():
        sol.unseal()
    return study, sol


def marker_rms(osim, model, sol, table):
    """RMS distance (mm) between solved markers and the target, at target frames."""
    model.initSystem()
    st = sol.exportToStatesTrajectory(model)
    ts = np.array([st.get(i).getTime() for i in range(st.getSize())])
    pos = {m: [] for m in TARGET_COLS}
    for i in range(st.getSize()):
        s = st.get(i)
        model.realizePosition(s)
        for m in pos:
            p = model.getMarkerSet().get(m).getLocationInGround(s)
            pos[m].append([p.get(0), p.get(1), p.get(2)])
    tt = np.array(table.getIndependentColumn())
    out = {}
    for j, m in enumerate(TARGET_COLS):
        P = np.array(pos[m])
        Pi = np.column_stack([np.interp(tt, ts, P[:, k]) for k in range(3)])
        col = table.getDependentColumnAtIndex(j)
        T = np.array([[col[i].get(0), col[i].get(1), col[i].get(2)] for i in range(col.size())])
        out[m] = float(1000 * np.sqrt(np.mean(np.sum((Pi - T) ** 2, 1))))
    return out, ts, pos


def write_markers(osim, path, ts, pos):
    table = osim.TimeSeriesTableVec3()
    labels = ["/markerset/handm", "/markerset/elbow"]
    table.setColumnLabels(osim.StdVectorString(labels))
    for i, t in enumerate(ts):
        vec = osim.RowVectorVec3(2)
        for j, m in enumerate(("handm", "elbow")):
            vec[j] = osim.Vec3(*pos[m][i])
        table.appendRow(float(t), vec)
    osim.STOFileAdapterVec3.write(table, str(path))


def run_one(job):
    session, gid, mode, solver_name = job
    global SOLVER
    SOLVER = solver_name
    import opensim as osim
    cfg = SETTINGS[mode]
    out_dir = HERE / cfg["out"] / session
    out_dir.mkdir(parents=True, exist_ok=True)
    log_p = out_dir / f"solve_log_{gid}.json"
    if log_p.exists():
        return json.load(open(log_p))
    log = {"session": session, "gid": gid, "mode": mode, "solver": solver_name,
           "opensim": osim.__version__}
    t0 = time.time()
    try:
        osim.Logger.setLevelString("error")
        model_path = str(SRC / session / "scaled_mouse.osim")
        table, t_end, n_frames = target_table(osim, session, gid, cfg["stretch"])
        intervals = cfg["intervals"] or (n_frames - 1)       # one interval per frame
        log.update(t_end=t_end, n_frames=n_frames, intervals=intervals)

        # stage 1: torque-driven
        tp = osim.ModelProcessor(model_path)
        tp.append(osim.ModOpRemoveMuscles())
        base = tp.process()
        for c in COORDS:
            act = osim.CoordinateActuator(c)
            act.setName(f"tau_{c}")
            act.setOptimalForce(TAU_FORCE)
            base.addForce(act)
        base.finalizeConnections()
        _, tsol = solve_stage(osim, osim.ModelProcessor(base), table, t_end, intervals,
                              cfg["torque_iter"])
        tsol.write(str(out_dir / f"torque_solution_{gid}.sto"))
        log["torque"] = dict(success=bool(tsol.success()), status=tsol.getStatus(),
                             iterations=int(tsol.getNumIterations()),
                             objective=float(tsol.getObjective()))

        # stage 2: muscle-driven, guess from stage 1
        mp_ = osim.ModelProcessor(model_path)
        mp_.append(osim.ModOpAddReserves(RESERVE_FORCE))
        study, msol = solve_stage(osim, mp_, table, t_end, intervals, cfg["muscle_iter"],
                                  guess_traj=tsol)
        msol.write(str(out_dir / f"muscle_solution_{gid}.sto"))
        log["muscle"] = dict(success=bool(msol.success()), status=msol.getStatus(),
                             iterations=int(msol.getNumIterations()),
                             objective=float(msol.getObjective()),
                             goal=float(msol.getObjectiveTerm("goal")),
                             effort=float(msol.getObjectiveTerm("myeffort")))
        rms, ts, pos = marker_rms(osim, mp_.process(), msol, table)
        write_markers(osim, out_dir / f"muscle_kinematics_{gid}.csv", ts, pos)
        log["rms_mm"] = rms
    except Exception as e:                                    # keep the batch going
        log["error"] = f"{type(e).__name__}: {e}"
        log["trace"] = traceback.format_exc()[-2000:]
    log["seconds"] = round(time.time() - t0, 1)
    json.dump(log, open(log_p, "w"), indent=1)
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=SETTINGS, required=True)
    ap.add_argument("--gids", default="", help="comma list; default = all reaches")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--solver", choices=("casadi", "tropter"), default="casadi")
    a = ap.parse_args()
    reaches = find_reaches()
    if a.gids:
        want = {int(g) for g in a.gids.split(",")}
        reaches = [r for r in reaches if r[1] in want]
    jobs = [(s, g, a.mode, a.solver) for s, g in reaches]
    print(f"{a.mode}: {len(jobs)} reaches, {a.workers} workers -> {SETTINGS[a.mode]['out']}/")
    done = 0
    if a.workers > 1:
        with mp.Pool(a.workers) as P:
            for log in P.imap_unordered(run_one, jobs):
                done += 1
                report(log, done, len(jobs))
    else:
        for j in jobs:
            done += 1
            report(run_one(j), done, len(jobs))


def report(log, i, n):
    if "error" in log:
        print(f"[{i}/{n}] {log['session']} gid {log['gid']}: ERROR {log['error']}", flush=True)
        return
    m = log["muscle"]
    print(f"[{i}/{n}] {log['session']} gid {log['gid']}: torque {log['torque']['status']} "
          f"({log['torque']['iterations']} it) | muscle {m['status']} ({m['iterations']} it) "
          f"goal {m['goal']:.4g} effort {m['effort']:.4g} | RMS hand {log['rms_mm']['handm']:.2f} mm "
          f"elbow {log['rms_mm']['elbow']:.2f} mm | {log['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
