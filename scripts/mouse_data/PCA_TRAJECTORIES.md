# PCA population trajectories: M1 vs networks and sensory signals

This document covers the code that makes the population-trajectory (PCA) figures and the analysis behind them:
the paper figure `fig:mousetraj` (`results/11_population_trajectories/`) and its follow-ups.

Setting: 13 mice (M49 and M159 dropped), v2-screened reaches (498), 20 seeds per network, the current kinfix
networks (14 kinematic inputs, checkpoints in `newsims_ckpt_fb_kinfix/`). The default feedback delay is 50 ms.

---

## 1. Method

The same recipe is used in every script below.

1. **Reach-averaged trajectory per mouse and system.** Every reach is resampled to 50 time points (onset to
   +333 ms; `arch_rotation_corr.resample`), then averaged over the mouse's kept reaches.
   - **M1:** spike counts per unit, divided by the bin width and Gaussian-smoothed (`P.SIG_BINS`), then resampled
     (`P.fast_resample`). Units with a mean of less than 1 spike per reach are dropped.
   - **Networks:** hidden states of the analysed layer (`P.run_net`) on the mouse's own reaches, z-scored with
     the training scaler, then range-normalised per unit (`tangling_compare.rangenorm`).
   - **Kinematics / muscles / proprioception:** the 14 network inputs (`P.KEEP_COLS`), muscle activations,
     or fibre length / velocity / tendon force (`new_sims_metrics.proprio`), range-normalised per signal.
2. **Embedding.** Mean-centre, project onto the top K principal components (K = 6 unless stated), and scale
   the whole (50 × K) matrix to unit Frobenius norm. Systems with fewer than K signals are zero-padded.
3. **Alignment.** Each system's embedding B is rotated onto the same mouse's M1 embedding A by orthogonal
   Procrustes (`scipy.linalg.orthogonal_procrustes`). Plots show the rotated trajectory in M1's PC1–PC2 plane,
   or M1's PCs over time.
4. **Similarity.** `psim(A, B) = sum of singular values of AᵀB`. It is 1 for identical shapes up to rotation,
   and it does not depend on the rotation, so the alignment only matters for the plots.
   - Networks: mean similarity over 20 seeds per mouse. Plots show the first 5 seeds.
5. **Statistics.** Paired Wilcoxon tests over the 13 mice. Mouse-specificity is tested by permuting mouse
   labels (own mouse's M1 vs other mice's M1, 2,000 permutations).
6. **Reference levels.**
   - Ceiling: other mice's M1.
   - Chance: phase-randomised M1, which keeps the amplitude spectrum of each PC and randomises the phases
     (200 draws).

---

## 2. Scripts

All scripts run from `scripts/mouse_data/` with the myosuite environment's Python. They need the recording data
and network checkpoints, which are gitignored and are not in the repository.

| Script | What it makes | Outputs |
|---|---|---|
| `paper13_trajectory_figure.py [delay]` | **Paper figure.** 4 example mice × (M1, GRU, untrained GRU, LSTM, vanilla RNN, MLP, kinematics, muscles) in M1's PC1–PC2 plane; all 13 mice, PC1–3 over time. Similarity table, paired tests, own-vs-other-mouse test. | `../images/final_figures/mouse_trajectories[_d<delay>].png/.pdf`, `..._all_mice.png`, `paper13_trajectory_<delay>.log/.pkl` |
| `trajectory_followup.py` | PCs 1–3 and 4–6 vs the trained networks (A, B); per-PC capture, K = 6 and 10 (C); which input groups resemble M1, K = 3 and 6 (D). | `../images/final_figures/followup_trajectories/{A,B,C,D}_*.png`, `trajectory_followup_50.log/.pkl` |
| `trajectory_readout_check.py` | Is the network ranking caused by the readout? Compares each network layer's similarity to M1, muscles and kinematics, including the LSTM cell state c. | `trajectory_readout_check_50.log/.pkl` |
| `pc_tangling_split.py` | Do networks match M1's PCs better on low-tangling reaches? Across-mouse correlations, and within-mouse low/high-tangling half splits vs 200 random splits (delays 25 and 50). | `results/11_population_trajectories/pc_tangling_split/{report.txt,.png,.pkl}` |
| `input_groups_figure.py` | Trajectory similarity (K = 3) next to tangling relative to M1, for each input group and each network, trained and untrained. | `../images/final_figures/mazen_figures/fig_input_groups.png`, `input_groups_figure.log/.pkl` |
| `mazen_three_figures.py [--no-traj]` | Fig 1: M1 PCs 1–3 vs trained GRU and MLP for every mouse, plus untrained → trained similarity. Figs 2–3: reach-count null and the seed test (not PCA). | `../images/final_figures/mazen_figures/fig1_*.png`, `mazen_three_figures.log` |
| `explore_trajectories_figure.py` | **Older version** of the paper figure, on the reviewed (pre-kinfix) networks, 5 seeds. Kept for reference. | `figures_mouse_ephys/new_correlation/9_explore/K_trajectories_*.png` |

Shared modules: `paper13_analysis.py` (data loading, M1 counts, network building and running, tangling),
`new_sims_metrics.py` / `new_sims_nets.py` (reach screen, proprioception, older network loaders),
`arch_common.py` (network classes, reach loading), `arch_rotation_corr.py` (`resample`),
`tangling_compare.py` (`rangenorm`), `explore_geometry.py` (`embed`, `psim` for the older script).

Network tags: GRU = `rnn` in `paper13_trajectory_figure.py`, `trajectory_followup.py` and `pc_tangling_split.py`,
and `gru_linear` in `input_groups_figure.py` and `mazen_three_figures.py` (their similarity values agree,
.898 vs .897). Vanilla RNN = `pure_rnn`.

### Reproduce

```bash
cd scripts/mouse_data
python paper13_trajectory_figure.py 50     # paper figure
python trajectory_followup.py
python trajectory_readout_check.py
python pc_tangling_split.py
python input_groups_figure.py
python mazen_three_figures.py
```

Each script builds all 20 seeds of each network and runs them on every mouse. Expect minutes per network on CPU.

---

## 3. Results (delay 50 ms, K = 6, median over 13 mice)

### 3.1 Similarity to the same mouse's M1 (`paper13_trajectory_50.log`)

| System | Similarity | Range |
|---|---|---|
| Other mice's M1 (ceiling) | .914 | .848–.934 |
| **GRU** | **.898** | .810–.934 |
| Kinematics | .885 | .741–.932 |
| LSTM | .866 | .778–.938 |
| MLP | .852 | .677–.922 |
| Vanilla RNN | .838 | .702–.902 |
| Untrained GRU | .818 | .666–.886 |
| Muscles | .759 | .571–.822 |
| Phase-randomised M1 (chance) | .698 | .524–.840 |

- **The trained GRU is the closest system.** It beats the vanilla RNN, the MLP and the muscles in 13/13 mice
  (p .0002), the untrained GRU in 12/13 (p .0005), the LSTM in 10/13 (p .003) and the kinematics in 10/13
  (p .02).
- **Not mouse-specific.** Every system is as close to other mice's M1 as to its own mouse's (GRU own .891 vs
  other .893, p .69; all p > .38).
- The ranking is the same at K = 3 and K = 10 (`trajectory_followup_50.log`).

### 3.2 Per-PC capture (`trajectory_followup_50.log`, figure C)

- M1 variance explained: PC1 67%, PC2 20%, PC3 6%, PC4 3%, PC5 2%, PC6 1%.
- Correlation over time between M1's PC k and the aligned network's PC k (trained GRU): .96, .95, .93, .90, .81,
  .54. Phase-randomised M1 gives .71, .81, .75, .79, .69, .74. So PCs 1–4 (96% of M1's variance) are captured
  above chance, and PC 6 onwards is at or below chance for every system.

### 3.3 Which signals resemble M1 (K = 3, figure D and `input_groups_figure.log`)

- **Position-like inputs are as close as the full kinematics:** elbow position .869, hand position .868, all 14
  kinematic inputs .874.
- **Velocity-like signals and muscles are at the chance level:** joint speeds .513, fibre velocity .522, muscle
  activation .653, tendon force .668, vs phase-randomised M1 .664.
- Kinematics > muscle activation in 13/13 mice (p .0002).

### 3.4 Readout check (`trajectory_readout_check_50.log`)

| Layer | M1 | Muscles | Kinematics |
|---|---|---|---|
| GRU (`rnn`) | .898 | .828 | .890 |
| GRU (`gru_linear`) | .897 | .838 | .889 |
| LSTM h | .866 | .866 | .889 |
| **LSTM cell state c** | **.919** | .795 | .891 |
| Vanilla RNN | .838 | .799 | .844 |
| MLP | .852 | .801 | .865 |

- The LSTM cell state c is the most M1-like layer (beats LSTM h in 11/13 mice, p .002).
- The vanilla RNN is no different from the MLP (3/13, p .27).
- Within a mouse, how close a layer is to the muscles does not predict how close it is to M1 (median r ≈ 0).

### 3.5 Tangling split (`pc_tangling_split/report.txt`)

- **Across mice:** a network's similarity to M1 does not track M1 tangling (GRU d50 ρ −.02, partial given
  reach count +.12).
- **Within mouse:**
  - Splitting reaches by the *network's own* tangling gives a higher similarity on the low half for every
    network (GRU d50 +.028, 12/13 mice, p .005).
  - Splitting by kinematic tangling gives no effect (p > .05).
  - Splitting by M1 tangling gives no effect (p > .89, slightly the wrong direction).
  - So the effect is about the network's trajectory, not M1's.

---

## 4. Caveats

- Similarity is high for every smooth trajectory: the chance level is about .70 and the ceiling about .91. Read
  differences between systems as paired, per-mouse effects, not as absolute levels.
- Nothing here is mouse-specific (§3.1). The GRU matches M1's *average* trajectory shape, not each mouse's own.
- The networks receive position as an input, so position-like structure in their hidden states is partly
  inherited (§3.3).
