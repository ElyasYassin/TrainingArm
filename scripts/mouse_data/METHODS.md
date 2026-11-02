# Methods

Draft Methods section for the mouse-data comparison. Implementation-level detail
— scripts, caches, commands, known failure modes — is in `PIPELINE.md`.

Items marked **[TBC]** need a number or a citation that is not recoverable from
the code and should come from the Welle Lab or from the training records.

---

## Behavioural task and electrophysiology

Data were collected in the Welle Lab. Head-fixed mice performed a single-pellet
reaching task in which the forelimb was extended toward a fixed target location;
the task has a single reach direction. Reaching was filmed at 150 frames per
second and forelimb landmarks were tracked to give three-dimensional marker
trajectories **[TBC: tracking method and camera configuration]**. Extracellular
recordings were made from primary motor cortex and spikes were sorted into single
units **[TBC: probe type, recording and sorting procedures]**.

The full dataset comprises 978 reach attempts from 21 mice and 1,831 sorted units
from 18 mice. Units were labelled by waveform class (regular-spiking, n = 1,273;
fast-spiking, n = 464) and cortical layer (L5, n = 1,583; L2/3, n = 248). The
present analyses used the eight mice for which behavioural, electrophysiological
and musculoskeletal simulation data were all available, comprising 409 reaches
and 48–265 simultaneously recorded units per mouse.

For each reach, video frames marking reach onset, peak extension and reach end
were annotated, and peak extension was additionally recorded in the
electrophysiology time base. The two time bases are related by an exact 150.00 Hz
correspondence (linear fit of peak-extension time on peak-extension frame,
R² = 1.0000 in every mouse), which was used to convert any frame-defined interval
into electrophysiology seconds.

## Reach selection

Reaches were screened manually for reach and tracking quality by two raters
working independently from three-dimensional replays of the tracked limb in
OpenSim Creator; a reach was retained only if the reconstructed movement was
judged anatomically plausible and free of tracking failure. The screen was
applied blind to neural data and is largely independent of task outcome
(retention rate 36–53% across the four behavioural outcome labels). Of the 409
reaches from the eight analysed mice, 213 (52%) were retained. All analyses are
reported on this screened set; results on the unscreened set are reported
alongside where the comparison is informative.

## Musculoskeletal simulation

A generic mouse forelimb model was scaled to each animal, and inverse kinematics
followed by static optimisation was used to estimate, for every reach, six joint
angles and velocities (shoulder elevation, extension and rotation; elbow flexion;
radioulnar rotation; wrist angle) and the activations of 21 forelimb muscles
(OpenSim; **[TBC: version and citation]**). Six reserve actuators were included to
close the dynamics and were excluded from all analyses, being non-physiological.

Two properties of these estimates constrain their interpretation. First, the
solver minimises a muscle-effort term, so smoothness in the estimated activations
is in part a property of the objective rather than of the animal. Second, the
optimiser reached its iteration limit on all reaches without formally converging;
the estimates are therefore treated throughout as approximate and are never used
as the sole basis for a claim.

## Network models

Two feedforward-versus-recurrent architectures were trained to map forelimb
kinematics onto muscle activations, using the simulation output above as targets.
The recurrent model was a two-layer GRU (128 units per layer) followed by a
two-layer readout with a sigmoid output; the feedforward model was a per-timestep
multilayer perceptron with two tanh hidden layers of 128 units and a sigmoid
output. Hidden width was matched at 128 across architectures so that population
comparisons were not confounded by dimensionality. Both were trained with Adam
(learning rate 1e-3, batch size 64, 150 epochs, mean squared error loss), holding
out 15% of whole reaches for checkpoint selection so that no reach contributed to
both training and validation **[TBC: final validation loss per architecture]**.

The population analysed for each network was its hidden representation: the
last-layer GRU state for the recurrent model, and the second hidden layer for the
feedforward model.

## Temporal alignment

Rotational structure was compared across populations that must be measured over
the *same physical interval*. Two constraints determined that interval. The
behavioural reach is variable in duration (median 0.35 s; 10th–90th percentile
0.11–0.66 s). The musculoskeletal simulation, and therefore the network inputs,
covers a fixed interval of 1/3 s (50 frames at 150 Hz) beginning at reach onset,
identical for every reach.

All analyses were therefore restricted to the interval [reach onset, onset +
1/3 s], with neural activity windowed to the same interval in electrophysiology
seconds via the frame-to-ephys correspondence above. Each population's trajectory
was then resampled to 50 samples.

This choice is consequential rather than cosmetic. Because resampling to a common
length assigns a single nominal sampling interval to reaches of differing true
duration, comparing populations over unequal physical spans distorts any measure
with velocity units. Under the earlier convention, in which neural activity
spanned the variable reach while network activity spanned the fixed simulation
window, mean neural trajectory tangling was an order of magnitude higher and
tracked the within-animal variability of reach duration almost perfectly
(Spearman ρ = +0.98 against the coefficient of variation of reach duration,
versus ρ = +0.04 against its median). Under matched windows this dependence is
absent (ρ = +0.10, n.s.). The four fitted-matrix metrics defined below are ratios
and are unaffected; tangling is the only metric carrying physical units and hence
the only one susceptible.

Because the simulation window is fixed, it ends before the reach does for 39% of
reaches and extends past it for the median reach. The complementary alignment,
truncating the network side to each reach's true duration, was also examined; it
places both populations on a variable window and reintroduces the dependence
described above, and is therefore reported only as a control.

## Population trajectories and dimensionality reduction

Neural population trajectories were constructed by binning sorted spike trains at
10 ms over the analysis window, smoothing with a Gaussian kernel (σ = 2 bins),
resampling to 50 samples and z-scoring each unit over time. Muscle activations
and joint states were resampled and z-scored identically. Network hidden states
were resampled without further normalisation.

jPCA (Churchland et al., 2012) was fitted with individual reaches as conditions.
Every set of reaches entering a comparison contained at most eight reaches, and
the same reaches were used for the neural data, the raw signals and every
network. This prevents per-population selection of rotational reaches, which
would bias correlations between populations upward. All rotation metrics were computed on the
first six principal components of the preprocessed trajectories, so that
populations differing in size — 21 muscles, 12 joint states, 128 network units,
48–265 recorded neurons — entered every comparison at identical dimensionality.

## Rotation metrics

Five complementary measures were computed. Writing **X** for the preprocessed
trajectories, **Ẋ** for their time derivative and **A** for the least-squares
dynamics matrix satisfying Ẋ ≈ **XA**ᵀ:

- **Complex-eigenvalue fraction**, the share of the eigenvalue spectrum of **A**
  carried by imaginary components, Σ|Im λ| / Σ(|Re λ| + |Im λ|).
- **Antisymmetry**, the share of **A** carried by its skew-symmetric part,
  ‖A_skew‖² / (‖A_skew‖² + ‖A_sym‖²).
- **R²_skew**, the variance in Ẋ explained by a constrained purely rotational fit.
- **Tangling** (Russo et al., 2018), the maximum over trajectory-point pairs of
  ‖Δẋ‖² / (‖Δx‖² + α·Var(X)), with α = 0.1; high values indicate trajectories
  that pass close together at dissimilar velocities and are therefore
  inconsistent with a smooth autonomous dynamical system.
- **Circulation**, the mean normalised angular sweep of the trajectories in the
  leading jPCA plane.

For the first three and for circulation, higher values indicate more rotational
structure; for tangling the sense is inverted.

The metrics above are computed from a jPCA fit **across the conditions of a
block** (8 reaches, 25 draws per mouse), so they measure rotation shared across a
mouse's reaches. A **second estimator** was added later which scores each reach
on its own and takes the median over the mouse. The two rank the mice
differently — for M1 circulation, Spearman −0.03 and Pearson −0.66 between them —
so results must state which estimator produced them. See
`ROTATION_ESTIMATORS_METHODS.md`, which also documents the M1↔model comparison
battery, the controls each analysis must carry, and the one positive result
(comparable extent of rotation in the trial-averaged trajectories).

## Statistical analysis

Correspondence between populations was assessed by correlating per-unit metric
values across animals, using both Pearson and Spearman coefficients. Because a
correlation over eight animals is weakly powered, each comparison was computed at
five levels of aggregation: all eight animals; the eight with the influential
animal removed; the four animals at the extremes of the neural metric; and
consecutive blocks of ten and of five reaches (18 and 39 points respectively).

Aggregation level was used as the primary criterion for distinguishing genuine
effects from small-sample artefacts. A correlation reflecting real structure
should persist or strengthen as points are added, whereas one driven by a few
extreme animals is significant only at the coarsest levels and vanishes at the
finest. Counts of significant tests are not interpreted on their own: with 50
uncorrected comparisons per condition, approximately 2.5 are expected at α = 0.05.

*Effect sizes.* For comparisons with the trained networks, the per-animal value
of each metric was estimated by averaging it over 25 random subsets of eight
reaches, drawn identically for every population. The per-animal values were then
correlated across animals. This correlation was computed separately for each of 20
independently trained networks per architecture. We report the mean across
networks, with a 95% t-interval and a one-sample t-test against zero. This
interval reflects variability across training runs with the animals held fixed;
it is not an animal-level interval. For the raw sensory and muscle signals, which
have a single series, we report the correlation with a Fisher-z 95% interval.
Each R²_skew correlation was additionally computed as a partial correlation
controlling for the goodness of fit of the unconstrained linear dynamics model
(R²_full) in both populations. The finest aggregation, blocks of three reaches
(69 blocks, all eight animals), was also tested within animals by removing
each animal's mean and by permuting neural values among blocks of the same
animal (2,000 permutations). Full procedure: `EFFECT_SIZES_METHOD.md`.

Block-derived points are not independent, since blocks from one animal share that
animal's data, and one animal contributed 46% of the finest-level points. Reported
p-values at those levels are therefore anticonservative, and every positive result
was additionally recomputed with that animal excluded **[TBC: replace with a
mixed-effects model treating animal as a random effect]**.

Where the question was an ordering rather than a covariation — for example
whether neural trajectories are less tangled than network trajectories — a paired
within-animal sign test was used, which does not depend on across-animal range.
Claims about the joint position of a single animal across populations were tested
against a label-permutation null in which animal identity was shuffled within the
network populations while the neural data were held fixed.

## Controls

Four controls were applied to the comparisons reported here.

*Dimensionality and scale.* Because tangling is defined relative to the total
variance of the population, uniform rescaling leaves it unchanged; this was
verified numerically. The dimensionality of the shared representation was varied
(3, 6, 9 and 12 components) to confirm that ordering results are not an artefact
of the chosen subspace.

*Feedback construction.* The proprioceptive population comprises joint angles
together with their own time derivatives. Because a variable plotted against its
derivative traces a closed orbit by construction, this pairing inflates
plane-based rotation measures independently of any dynamics. Recomputing the
metrics on angles and velocities separately inflated circulation 5.2-fold and
R²_skew 8.6-fold relative to either component alone, and this decomposition is
reported wherever proprioceptive rotation is discussed.

*Influential-animal controls.* One animal was extreme on several measures. Its
position was re-examined after regressing out the goodness of fit of the linear
dynamics model, after subsampling its reaches to the median count of the other
animals, and after matching all animals to the smallest recorded population size.

*Analysis reproducibility.* The neural processing path was found not to be
bit-reproducible across runs, yielding metric values that differ between
recomputations in a minority of animals, while network values reproduce exactly
**[TBC: locate and eliminate this non-determinism before submission]**. Reported
conclusions rest on paired orderings and on effects that exceed this run-to-run
variability; individual marginal p-values are not interpreted.

## Limitations

The task has a single reach direction, so the conditions entering jPCA are
individual reaches rather than movement directions, and the reach-specific
component of rotational variance is correspondingly small. With eight animals,
across-animal correlations are weakly powered, and the block-level analyses that
carry most of the statistical power are dominated by one animal. These are
properties of the dataset rather than of the analysis, and they bound what the
comparison can establish.

---

### References

Churchland, M. M., Cunningham, J. P., Kaufman, M. T., Foster, J. D.,
Nuyujukian, P., Ryu, S. I., & Shenoy, K. V. (2012). Neural population dynamics
during reaching. *Nature*, 487, 51–56.

Russo, A. A., Bittner, S. R., Perkins, S. M., Seely, J. S., London, B. M.,
Lara, A. H., Miri, A., Marshall, N. J., Kohn, A., Jessell, T. M., Abbott, L. F.,
Cunningham, J. P., & Churchland, M. M. (2018). Motor cortex embeds
muscle-like commands in an untangled population response. *Neuron*, 97, 953–966.

**[TBC: OpenSim citation; tracking software citation]**
