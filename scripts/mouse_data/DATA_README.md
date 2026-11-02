# Mouse Data — Overview

This directory contains real mouse M1 electrophysiology and reach kinematics used to validate
the rotational dynamics analysis from the simulation pipeline.

---

## Origin

All data comes from the **Welle Lab**. Two files were provided directly:

| File | Source |
|---|---|
| `df_neural.json` | Neural spike data — one row per sorted unit |
| `df_reaches.json` | Reach kinematics + behavioral outcome labels — one row per reach attempt |

The two processed directories were built on top of these by Elyas:

| Directory | Built by |
|---|---|
| `IndividualData/` | Elyas — neural + kinematics restructured per session |
| `SimulationResults/` | Elyas — OpenSim muscle simulation results per reach |

---

## df_reaches.json

**978 rows × 12 columns.** One row per reach attempt, across 21 mice.

| Column | Description |
|---|---|
| `reachInit` / `reachMax` / `reachEnd` | Video frame indices for reach start, peak extension, and end |
| `reachMax_ephys` | Time of peak reach in **ephys seconds** — the alignment anchor for all neural analysis |
| `reachMax_ind` | Index of reachMax within the trial |
| `behaviors` | Outcome: `success` (347), `grasp_fail` (388), `reach_fail` (214), `retrieval_fail` (29) |
| `end_category` | Fine-grained outcome label (e.g. `handLost`) |
| `stim` | Stimulation condition — all 0 (no opto stim in this dataset) |
| `xpos_toEnd` / `ypos_toEnd` | Paw trajectory arrays (~30 samples) from reachMax to reach end |
| `mouse` | Mouse ID |

The `behaviors` column is the primary condition axis for jPCA analysis, though the
dataset only has one reach direction (forward), so individual successful reaches are
used as conditions rather than direction.

---

## df_neural.json

**1831 rows × 13 columns.** One row per sorted unit (neuron), across 18 mice.

| Column | Description |
|---|---|
| `times` | Spike timestamps in ephys seconds — the raw spike train |
| `mouse` | Mouse ID (links to `df_reaches.json`) |
| `waveform` | Mean spike waveform, 82 samples |
| `overall_rate` | Mean firing rate (Hz) across the session |
| `waveform_class` | Cell type: `rs` regular-spiking (1273), `fs` fast-spiking (464), `axon` (61), `up` (33) |
| `layer` | Cortical layer: `L5` (1583), `L2-3` (248) |
| `depth` | Recording depth in µm |
| `waveform_duration` | Trough-to-peak duration (s) |
| `waveform_PTratio` | Peak-to-trough amplitude ratio |
| `waveform_repolarizationslope` | Repolarization slope |
| `cohort` | All `cntrl` — no ChR2/stimulation animals in this dataset |
| `timepoint` | Session timepoint: 2.0 (1380 neurons) or 3.0 (451 neurons) |

**Key link:** `reachMax_ephys` in `df_reaches` and `times` in `df_neural` are in the
same time base. Windowing each neuron's spike train to ±1 s around `reachMax_ephys`
aligns neural activity to the reach.

---

## IndividualData/

Built by Elyas from `df_reaches.json` and `df_neural.json`. Restructures the data
per recording session (7 sessions: 2021–2024).

```
IndividualData/
  20210427/
    kinematics.json
    kinematics_pad.json
    muscles.json
    muscles_pad.json
    neural.json
    torques.json
  20210428/ ...
```

All files share the same structure:

```
dict[signal_name → dict[reach_id → list[timestep_values]]]
```

| File | Signals | Timesteps/reach |
|---|---|---|
| `kinematics.json` | 42 — paw/elbow/wrist 3D positions, joint angles (shoulder elv/ext/rot, elbow flex), all with velocity and acceleration derivatives | 521 |
| `kinematics_pad.json` | Same, zero-padded to uniform length | — |
| `muscles.json` | 54 — 18 muscles × activation / velocity / acceleration | 521 |
| `muscles_pad.json` | Same, zero-padded | — |
| `neural.json` | 82 neurons — pre-binned spike rasters, 2000 bins × 1 ms per reach | 2000 |
| `torques.json` | 4 — joint torques (shoulder elevation, extension, rotation; elbow flex) | 521 |

The `neural.json` rasters mirror the logic of `neuralData_reach()` in
`EachMouseStats-Updated.ipynb` (see below): spikes binned at 1 ms resolution,
window centred on `reachMax_ephys`.

---

## SimulationResults/

OpenSim inverse kinematics + static optimisation results, run per reach.
One subfolder per session, matching `IndividualData/`.

```
SimulationResults/
  kinematics_20210427/
    kinematics_249.csv
    muscle_solution_249.sto
    torque_solution_249.sto
    adjusted_kinematics_249.csv
    start_time_kinematics_249.csv
    end_time_kinematics_249.csv
    initpose_adjusted_kinematics_249.csv
    endpose_adjusted_kinematics_249.csv
    muscle_kinematics_249.csv
    torque_kinematics_249.csv
    scaled_mouse.osim
  kinematics_20210428/ ...
```

The number in each filename (e.g. `249`) is the **global reach index**, matching the
`index` column in `df_reaches.json`. This is how simulation results link back to
behavioral outcomes and neural data.

| File type | Contents |
|---|---|
| `kinematics_{id}.csv` | 3D marker positions (paw, wrist, shoulder, elbow) over ~123 timesteps |
| `muscle_solution_{id}.sto` | **Primary labels for RNN training.** Joint angles + speeds (6 DOF), 21 muscle activations, 21 muscle forces, reserve actuators — estimated by OpenSim static optimisation from observed kinematics |
| `torque_solution_{id}.sto` | Same structure, torque-driven variant |
| `muscle_kinematics_{id}.csv` / `torque_kinematics_{id}.csv` | OpenSim Vec3 marker trajectories (hand + elbow), ~89 timesteps |
| `adjusted_kinematics_{id}.csv` | Cleaned / re-aligned kinematic trajectory |
| `start/end_time_kinematics_{id}.csv` | Kinematics trimmed to reach start / end windows |
| `initpose/endpose_adjusted_{id}.csv` | Pose snapshots at reach initiation and end |
| `scaled_mouse.osim` | OpenSim model scaled to this mouse's anatomy |

> **Note:** Many `.sto` files report `success=false` / `status=Maximum_Iterations_Exceeded`,
> meaning OpenSim's optimiser did not fully converge. These still contain usable
> muscle estimates but introduce label noise. `rnn_kinematics_jpca.py` filters
> reaches where all muscle activations are near zero (`act.max() < 0.01`).

---

## Key notebooks (Welle Lab)

### `Get_Rasters.ipynb`
Generates smoothed firing rates from raw spike trains. Takes a long time to run.
End result is Gaussian-smoothed firing rate arrays aligned to reach events.
Starting point for any population-level neural analysis.

### `EachMouseStats-Updated.ipynb`
Large collection of analysis functions. The key function for this project is:

```python
neuralData_reach()
```

Gets firing rates relative to reach timing. Contains the exact raster-building
logic (1 ms bins, Gaussian smoothing, windowed to `[reachInit, reachEnd]`)
that `jpca_prep_ephys.py` replicates.

### `jpca_mouse_ephys.ipynb` / `jpca_prep_ephys.py`
Elyas's implementation. Builds jPCA-ready `.mat` files from `df_neural.json` +
`df_reaches.json`, using the same raster logic as `neuralData_reach()`.
The `.py` script is the canonical version (avoids Jupyter kernel caching issues).

---

## Analysis pipeline summary

```
Welle Lab data
  df_neural.json  ──────────────────────────┐
  df_reaches.json ──────────────────────────┤
                                            ↓
                              jpca_prep_ephys.py
                              (spike rasters → z-scored matrices)
                                            ↓
                              jpca_mouse_ephys/*.mat
                                            ↓
                              jpca_summary_plot.py
                              → figures_mouse_ephys/all_mice_plane1.svg
                              (mice 274, 275, 58 show rotational dynamics)

Elyas's processed data
  SimulationResults/*/muscle_solution_*.sto ┐
                                            ↓
                              rnn_kinematics_jpca.py
                              (train LSTM: kinematics → muscles)
                              (run jPCA on LSTM hidden states)
                              → figures_rnn_jpca/rnn_jpca_summary.svg
```

---

## Per-mouse summary

`—` = mouse not present in that file.  Bold = visually rotational in jPCA plane-1.

| Mouse | Neurons | Total reaches | Successful |
|---|---|---|---|
| 49 | 181 | 27 | 21 |
| 56 | 160 | 40 | 22 |
| **58** | **82** | **26** | **8** |
| 59 | 265 | 33 | 14 |
| 65 | 34 | — | — |
| 67 | 118 | — | — |
| 97 | 126 | 115 | 15 |
| 103 | 121 | 30 | 11 |
| 156 | — | 37 | 23 |
| 159 | 97 | 43 | 21 |
| 161 | — | 25 | 7 |
| 164 | 48 | 14 | 8 |
| 166 | 41 | 48 | 15 |
| 167 | — | 23 | 11 |
| 168 | 42 | 61 | 29 |
| 170 | — | 43 | 20 |
| 203 | 71 | 51 | 27 |
| 208 | — | 35 | 11 |
| 271 | 48 | 115 | 33 |
| 273 | 114 | 85 | 29 |
| **274** | **106** | **27** | **5** |
| **275** | **114** | **41** | **4** |
| 276 | 63 | 59 | 13 |

Mice **274, 275, and 58** show visually rotational jPCA plane-1 trajectories in
`figures_mouse_ephys/all_mice_plane1.svg`.

Note that 274 and 275 have very few successful reaches (5 and 4), so their jPCA
conditions are sparse — the rotational structure may be driven by just those few
reaches rather than a robust population-level signal.
