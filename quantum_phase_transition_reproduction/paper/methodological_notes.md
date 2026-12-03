# Methodological Notes and Ambiguity Register

Every statement below is tied to the sentence of the paper it is derived
from. Where the paper is silent, the ambiguity is stated, the candidate
interpretations are listed, and the choice used for the *primary* baseline
is justified. Alternative interpretations are implemented and run as
sensitivity experiments, never mixed into the baseline.

---

## A1. "100 MCS for each sample" — sweep or single update?

**Paper:** "we take 100 MCS for each sample using the Metropolis method."

Two readings:

1. 100 full lattice sweeps (each sweep = `L·τ = 1600` single-spin attempts).
2. 100 single spin-flip attempts in total.

Reading 2 is untenable: 100 attempts on a 1600-spin lattice would leave the
configuration almost identical to the random start, and the classification
task would be trivially detecting the *initial* randomness rather than
nonequilibrium relaxation. The paper also speaks of "repeated observations"
and of nonequilibrium relaxation, both of which require a macroscopic number
of updates. Reading 1 is used **`[I]`, primary protocol**.

**Implemented alternative:** `mc_steps_per_sample ∈ {10, 100, 500, 1000,
5000, 10000}` in `configs/equilibrium.yaml` and `configs/sensitivity.yaml`.
Under reading 2 the equivalent sweep count would be `100/1600 ≈ 0.06`
sweeps, which the sensitivity scan brackets from below.

## A2. Site selection within a sweep

**Paper:** silent; cites Newman–Barkema and Landau–Binder.

Implemented: uniformly random site `(i,t)` with replacement, drawn from a
splitmix64 stream. `[A]`

**Implemented alternative:** checkerboard (two half-sweeps over the
bipartite `L×τ` torus). Valid because the effective lattice is bipartite for
even `L` and `τ`. Exact equivalence of the stationary distribution is
guaranteed; only the dynamics differ.

> **Bug found and fixed during this reproduction.** The first kernel used a
> raw xorshift64\* generator and sliced different bit ranges out of a single
> 63-bit draw to pick the site and the acceptance uniform. The
> exact-enumeration test (`tests/test_monte_carlo.py`) failed by many
> standard errors because the low/high bits of xorshift64\* are poorly
> mixed. Replacing the generator with splitmix64 (strong avalanche in all
> bit positions) and drawing site indices and uniforms from independent
> outputs restored agreement to within statistical error. This is exactly
> the class of silent error that an independent exact benchmark is for.

## A3. Independence of samples

**Paper:** "Starting from the random initial configurations, we obtain 100
spin configurations at each k."

Primary protocol (`independent_random`): each of the 100 configurations per
class starts from its **own** independent infinite-temperature random
configuration and is propagated 100 sweeps. `[I]`

**Implemented alternative** (`inherited_trajectory`): one descending-Γ
trajectory per sample index, the final configuration at class `k` seeding
class `k+1`. This creates correlations *between classes*, which the paper's
phrase "the MLP can determine the change of phase from the correlations
between spin configurations of different transverse field values" could be
read as encouraging. It is run as a controlled variant and reported
separately.

## A4. Descending Γ schedule

**Paper:** "tuning the transverse field from its maximum Γ_max to minimum
Γ_min by δΓ = 2/N_class."

Implemented for both protocols by iterating classes in descending `Γ`. For
the `independent_random` protocol the ordering has **no statistical effect**
(each class is independent); it is recorded for fidelity. For the
`inherited_trajectory` protocol it is essential.

## A5. Thermalization

**Paper:** "We do not discard spin configurations generated in the initial
relaxation." Explicit and unambiguous: **no burn-in**.

Implemented: the configuration recorded for a sample is the state after
exactly the prescribed number of sweeps, starting from a random
configuration. No discarding, no equilibration. This is a defining feature
of the study; replacing it with an equilibrium sampler would change the
scientific content, so it is not the baseline.

## A6. Which configuration is recorded

**Paper:** "we obtain 100 spin configurations at each k", after 100 MCS.

Primary: record **only the final** configuration of each independent chain.
`[I]` A variant that records a snapshot every `N` sweeps would give
correlated samples and reduce the effective sample size; it is not used for
the baseline (`trajectory_snapshots` exists for diagnostic use).

## A7. Input flattening order

**Paper:** Eq. 8, `(σ₁₁, σ₂₁, …, σ_L1, σ₁₂, …, σ_Lτ)`.

The first subscript is space, so **space varies fastest**. Implemented as
`spins.transpose(0, 2, 1).reshape(n, L*τ)` — a plain C-order reshape of an
`(L, τ)` array would transpose the meaning of the columns. Tested by
`tests/test_dataset.py::test_flatten_order`.

## A8. Label convention

**Paper:** Eq. 9 defines class `k` by `Γ ∈ [2(k−1)/N_class, 2k/N_class)`,
and Eq. 18 assigns the representative value `Γ̄(k)=(2k−1)/N_class`,
`k=1…N_class`.

Training labels are zero-based (`k−1`). The class *representative* used for
plotting is `Γ̄(k)`, not the interval midpoint of the sampling grid. These
coincide for the paper's grid because `Γ̄(k)` **is** the interval midpoint.

## A9. Hidden-to-output weight orientation

**Paper:** `W^(2)_k` is the weight vector "connected to unit `k` in the
output layer", i.e. a row of the `(N_class, N_h)` matrix. Eq. 16 sums over
the `N_h` components.

Implemented: `W2 = model.fc2.weight`, shape `(100, 2000)`; `W_mean` and
`W_var` are computed along the hidden axis. Figure 1 plots `W2.T`
(`2000 × 100`, hidden on the vertical axis as in the paper). No neuron
reordering, no clipping, no smoothing.

## A10. Variance convention

**Paper:** Eq. 17 is an explicit average of squared deviations over `N_h`
components → **population** variance (`ddof=0`). Using `ddof=1` would
inflate every point by `N_h/(N_h−1) = 1.0005`, a 0.05 % bias — small but
systematic, and it would propagate into `a`, `c` and slightly into `Γ̂`.

## A11. Unspecified MLP hyperparameters

Not in the paper: learning rate, batch size, L2 strength, initialization,
Adam `β₁/β₂/ε`, shuffling, precision, train/validation split. All are `[A]`
and are listed in `reproduction_specification.md` §3. Baseline choices are
the *conventional defaults* (Adam defaults, `λ=1e-4`, `N_m=100`, PyTorch
initialization) rather than values tuned to reproduce the published `Γ̂`.
Sensitivity to each is quantified in the `sensitivity` experiments, so the
reader can see how much of any disagreement is hyperparameter choice.

Note that the paper cites Keskar *et al.* on small batch sizes giving better
generalization, which weakly supports a *small* `N_m`; `N_m=100` is
consistent with that and with the dataset size.

## A12. "Weight decay via L2-norm regularization"

**Paper:** "We utilize the weight decay via L2-norm regularization."

"Weight decay" is sometimes used for the decoupled (AdamW) update and
sometimes for the coupled penalty `½λ‖W‖²` added to the loss. The paper
describes it as **L2-norm regularization**, i.e. the coupled penalty.
Implemented as coupled L2 with `weight_decay=0` in Adam.

## A13. Error bars: "standard error among 100 datasets"

**Paper caption, Fig. 2:** "The error bar is given by the standard error
among 100 datasets D_Transverse."

Read literally: generate 100 independent datasets, train 100 networks, and
take the standard error of the observable at each class:
`SEM = SD/√100`. Implemented exactly, with the *number of repetitions
actually run* reported (never assumed to be 100). The per-run standard
deviation and the SEM are both stored so a reader can rescale.

## A14. `Γ̂` uncertainty

The paper quotes `Γ̂` to 4 decimals with no uncertainty. Two independent
sources of uncertainty are reported here: (i) the nonlinear-fit standard
error from the Jacobian, and (ii) the spread of `Γ̂` over independent
dataset+training repetitions, plus a bootstrap over repetitions. Because
`Γ̄` is discretized on a 0.02 grid, `Γ̂` derived from 100 class points
cannot resolve structure finer than that grid in a model-independent way;
the tanh fit interpolates but its uncertainty is bounded below by the
grid-induced correlation of neighbouring points.

## A15. Finite-size / finite-β / finite-τ caveats

`Γ_c = 1` is exact only in the thermodynamic, zero-temperature limit with
`h=0` and `τ→∞`. Here `L=40`, `β=50` (`T=0.02`), `τ=40` and `h=−10⁻³`. The
longitudinal field explicitly breaks the `Z₂` symmetry, so the transition is
a rounded crossover. Any agreement of `Γ̂` with 1 at the percent level is
therefore an *effective* statement about where the nonequilibrium
configurations change character, not a measurement of a true singularity.
This is stated in the paper itself ("not necessarily in equilibrium around
the critical point") and is quantified in the validation stage.

## A16. What the nonequilibrium data actually encode

The 100-sweep chains are far from equilibrium at low Γ (the ordered phase
has long relaxation times) and essentially equilibrated at high Γ. The
class-correlated signal therefore contains a *relaxation-time* gradient as
well as an equilibrium-phase gradient. The paper acknowledges this and
states it has "no definite conclusion about the effectiveness of the
nonequilibrium behavior". The equilibrium comparison (10 000 MCS) is the
direct test: if the weight transition flattens under equilibration, the
signal is dominated by nonequilibrium dynamics, exactly as the paper
reports.

## A17. Reproducibility of Figure 1

Hidden units are permutation-symmetric and ReLU networks have positive
rescaling symmetries (`W^(1)_k → c W^(1)_k`, `W^(2)_kj → W^(2)_kj / c` for
`c>0` leaves the function unchanged). The heat map is therefore only
defined up to row permutation. Pixel-wise comparison with the published
figure is meaningless; the reproduction compares column statistics
(`W_mean`, `W_var`, quantiles) and the qualitative block structure.
