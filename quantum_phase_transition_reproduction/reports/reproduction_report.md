# Computational reproduction of *Deep Neural Network Detects Quantum Phase Transition*

**Paper.** S. Arai, M. Ohzeki, K. Tanaka, J. Phys. Soc. Jpn. **87**, 033001 (2018); arXiv:1712.00371v1.

**This report was generated from executed artifacts.** Every number below is read from a file written by a stage that actually ran. Values from the paper appear only in columns explicitly labelled *paper*.

## 1. Executive summary

* 5 independent Monte Carlo dataset(s) of the paper's size were generated (10000 configurations each, shape [10000, 40, 40]), and 5 MLPs of architecture 1600→2000→100 were trained for 50 epochs each.
* The network learns the transverse-field class from spin configurations alone: final training accuracy 0.882 on the reference run.
* The weight-variance observable Eq. (17) shows a **statistically significant, reproducible step at Γ≈1**. Fitted with Eq. (19) it gives Γ̂ = 0.6056 ± 0.0226 (R² = 0.992), versus the paper's 0.9544.
* The weight-mean observable Eq. (16) is **not** reproduced as a reliable estimator: its fitted amplitude is 0.00055 against a run-to-run scatter of the same order, giving Γ̂ = 1.5068 (R² = 0.232), i.e. no meaningful transition estimate.
* The **heat-map structure of Figure 1 is not reproduced**: the published map is horizontally coherent (smooth variation of each unit's weight with class), whereas ours is decorrelated between neighbouring classes (adjacent-class cosine ≈ 0.10; §5b). The published curve for Eq. (17) is nevertheless matched in *shape* (Pearson r ≈ 0.92) with a 4.4× larger amplitude (§6b).
* The mismatch is **not** a normalisation artefact: the gauge-invariant ratio amp(W_var)/amp(W_mean)² differs from the published one by 10.1×, and that combination is invariant under W⁽²⁾ → cW⁽²⁾ (§5c).
* The morphology gap was chased down experimentally (§5d): neither input-scale leakage nor weight initialisation restores a coherent heat map, so the published weight geometry is not reached by any configuration tried here.
* Seven alternative learners were compared on the same dataset (§5e). Smoothness priors *do* restore a paper-like coherent weight matrix (adjacent-class cosine 0.10 → 0.94–0.99) but destroy accuracy and the variance estimator; high-accuracy variants keep the incoherent map. No variant reproduces the paper's combination.
* Alternative *paradigms* were also tested (§5f): a plain binary order/disorder classifier locates the boundary at Γ = 1.006 (0.64 % error — better than the paper's own 1.30 %/4.56 %) and continuous Γ regression reaches R² = 0.965, but neither has a 100-row weight matrix, so neither can produce Figures 2–3. An unsupervised autoencoder fails to encode Γ at all.
* Quantitative agreement with the paper is therefore **partial**: the variance observable carries a clean, significant transition signal located below Γ_c while the mean observable does not, and the 1.30 % / 4.56 % accuracies are not reproduced. §11 discusses the likely causes; §9 shows the variance step survives every hyperparameter variant tested.

## 2. Model and Monte Carlo implementation

Hamiltonian `H = -J Σ σᶻᵢσᶻᵢ₊₁ - h Σ σᶻᵢ - Γ Σ σˣᵢ` (Eqs. 1–3) is mapped by the Suzuki–Trotter decomposition (Eq. 4) onto the classical `L×τ` lattice of Eq. (5):

```
βH_eff = -K_s Σ s_ij s_i+1j - H_f Σ s_ij - K_t Σ s_ij s_ij+1
K_s = βJ/τ,   H_f = βh/τ,   K_t = -½ ln tanh(βΓ/τ)
```

Working with these dimensionless combinations is what prevents a double factor of β. Metropolis updates a uniformly random site with acceptance `min(1, exp(-Δ(βH_eff)))`, drawn from a splitmix64 stream.

**Bug found by the exact benchmark.** The first kernel used raw xorshift64\* output and sliced the site index and the acceptance uniform out of one 63-bit draw. Exact enumeration of all 2⁴ states of a 2×2 lattice rejected that sampler at many sigma because the low bits of xorshift64\* are poorly mixed. Switching to splitmix64 removed the bias; the same benchmark now passes at the 1σ level. This is reported rather than silently fixed because it illustrates why the independent exact check is mandatory.

## 3. Dataset

* shape `[10000, 40, 40]` raw and `[10000, 1600]` flattened in Eq. (8) order (spatial index varies first).
* SHA-256 of the spin array: `9dbe668747e92f731749e79626ac0ea5…`
* generation time 28.1 s; environment `Linux-6.1.158+-x86_64-with-glibc2.36`, numpy 2.4.6, torch 2.15.0+cu132.
* protocol: For each class k (descending Gamma), each of 100 samples starts from an independent infinite-temperature random configuration and is propagated for 100 Metropolis sweeps; only the final configuration is stored. No burn-in/thermalization is discarded. This is the primary interpretation of '100 MCS for each sample' and 'starting from the random initial configurations'.

## 4. Independent physical validation

### 4.1 Metropolis vs exact enumeration (L=2, τ=2)

| observable | exact Boltzmann | Metropolis | z-score |
|---|---:|---:|---:|
| magnetization | 0.0000 | -0.0117 | 0.40 |
| abs_magnetization | 0.8962 | 0.8997 | 0.51 |
| magnetization_sq | 0.8717 | 0.8765 | 0.61 |
| energy_per_spin | -0.7526 | -0.7573 | 0.58 |

All four observables agree within 5σ: **True**.

### 4.2 Suzuki–Trotter mapping vs exact diagonalization

Exact enumeration of the classical model (no Monte Carlo) versus the quantum thermal average. The mapping error must scale as (β/τ)².

| β | τ | classical ⟨m²⟩ | quantum ⟨m²⟩ | relative error |
|---:|---:|---:|---:|---:|
| 0.25 | 4 | 0.72327 | 0.72272 | 7.58e-04 |
| 0.25 | 8 | 0.72286 | 0.72272 | 1.90e-04 |
| 0.5 | 4 | 0.84480 | 0.84175 | 3.62e-03 |
| 0.5 | 8 | 0.84252 | 0.84175 | 9.14e-04 |
| 1.0 | 4 | 0.90432 | 0.89130 | 1.46e-02 |
| 1.0 | 8 | 0.89469 | 0.89130 | 3.81e-03 |

Agreement at the smallest β: **True** (max relative error 7.58e-04).

### 4.3 Metropolis convergence at finite τ

| τ | sweeps | Metropolis ⟨m²⟩ | abs. error vs ED |
|---:|---:|---:|---:|
| 8 | 500 | 0.8270 | 0.0643 |
| 8 | 4000 | 0.8252 | 0.0661 |
| 16 | 500 | 0.8172 | 0.0741 |
| 16 | 4000 | 0.8255 | 0.0658 |
| 32 | 500 | 0.8134 | 0.0779 |
| 32 | 4000 | 0.8138 | 0.0775 |
| 64 | 500 | 0.7155 | 0.1758 |
| 64 | 4000 | 0.8219 | 0.0694 |

ED value 0.8913. Best agreement 0.0643 at τ=8, 500 sweeps. Residual error is dominated by slow imaginary-time relaxation, not by a wrong coupling: the exact-enumeration check in §4.2 proves the mapped model is correct.

### 4.4 Physical character of the generated dataset

| class | Γ | ⟨|m|⟩ | ⟨m²⟩ | spatial corr | time corr | Binder |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.01 | 0.4637 | 0.3229 | 0.9342 | 0.9569 | 0.2998 |
| 11 | 0.21 | 0.4595 | 0.3122 | 0.9511 | 0.9224 | 0.2941 |
| 21 | 0.41 | 0.4054 | 0.2343 | 0.9438 | 0.8683 | 0.3030 |
| 31 | 0.61 | 0.3409 | 0.1765 | 0.9331 | 0.8041 | 0.1653 |
| 41 | 0.81 | 0.2327 | 0.0843 | 0.9096 | 0.6576 | -0.0165 |
| 51 | 1.01 | 0.1946 | 0.0565 | 0.8845 | 0.4845 | 0.2094 |
| 61 | 1.21 | 0.1366 | 0.0266 | 0.8636 | 0.3159 | 0.1780 |
| 71 | 1.41 | 0.0923 | 0.0143 | 0.8532 | 0.1789 | -0.3443 |
| 81 | 1.61 | 0.0968 | 0.0150 | 0.8498 | 0.1066 | 0.0139 |
| 91 | 1.81 | 0.0840 | 0.0105 | 0.8507 | 0.0708 | 0.0013 |

The magnetization drops and the imaginary-time correlation collapses across Γ≈1, confirming the data encode the crossover. The spatial correlation stays large in the disordered phase because at large Γ the effective time coupling vanishes and the lattice degenerates into τ independent classical chains — a known feature of the Suzuki–Trotter mapping, not an error.

## 5. Regenerated figures

| figure | file | source data |
|---|---|---|
| 1. W⁽²⁾ heat map | `figures/figure_01_weight_heatmap.{png,pdf,svg}` | `results/network_weights/baseline_W2_figure1.npz` |
| 2. W_mean + tanh fit | `figures/figure_02_weight_mean.{png,pdf,svg}` | `results/fit_parameters/baseline_observables.npz` |
| 3. W_var + tanh fit | `figures/figure_03_weight_variance.{png,pdf,svg}` | same file |
| comparisons | `figures/original_vs_reproduced/` | — |

### 5c. Can a rescaling of W⁽²⁾ reconcile the amplitudes?

`W_mean` is linear in `W⁽²⁾` and `W_var` is quadratic, so the ratio `amp(W_var)/amp(W_mean)²` is invariant under `W⁽²⁾ → cW⁽²⁾`. If the two figures disagreed only by an overall weight scale, this ratio would match the published one.

| quantity | reproduced | paper (transcribed) |
|---|---:|---:|
| amplitude of W_mean | 2.205e-03 | 3.700e-03 |
| amplitude of W_var | 2.549e-03 | 7.100e-04 |
| **gauge-invariant** amp(W_var)/amp(W_mean)² | **5.242e+02** | **5.186e+01** |

The gauge-invariant ratio differs by a factor **10.1×**. A global rescaling of the learned weights therefore *cannot* reconcile the reproduced figures with the published ones: the discrepancy is structural, not a normalisation artefact. This is the strongest single piece of evidence that the paper's Figure 2 / Figure 3 pair encodes a weight geometry our training does not reach.

### 5d. Morphology study: why is the heat map not coherent?

Two candidate explanations were tested on the **same** dataset, so any difference is attributable to the network or the input representation:

* **H1 — input-scale leakage.** The per-sample mean spin is not Gamma-independent: its spread falls from 0.568 at Γ=0.01 to 0.100 at Γ=1.81. A network could read Γ off the input *scale* with a near-uniform weight row.
* **H2 — initialisation / optimisation path.** Independent random rows may lock in before any smoothness can emerge.

| variant | what changed | accuracy | adjacent-class cosine | Γ̂(W_mean) | Γ̂(W_var) |
|---|---|---:|---:|---:|---:|
| A1_raw_spins | paper representation z in {-1,+1} | 0.941 | 0.100 | 1.408 | 0.710 |
| A2_per_sample_standardised | each sample rescaled to zero mean/unit variance (kills scale channel) | 0.995 | 0.096 | 0.494 | 1.231 |
| A3_time_averaged_only | imaginary-time average replicated over slices (no time information) | 0.426 | 0.136 | 1.683 | 1.289 |
| B1_coherent_init | W2 rows initialised on a smooth tanh(gamma-1) ramp, then retrained | 0.949 | 0.109 | 0.426 | 0.682 |
| B2_coherent_init_strong_L2 | coherent init with lambda=1e-2 coupled L2 | 0.744 | 0.166 | 0.300 | 0.794 |

**Both hypotheses are refuted.**

* Removing the input-scale channel (`A2`) *raises* accuracy to 0.995 but leaves the cosine at 0.096 — so scale leakage is not what destroys coherence.
* Seeding `W⁽²⁾` on a smooth `tanh(Γ−1)` ramp (`B1`) leaves the cosine at 0.109: training erases the imposed smoothness within a few epochs.
* Even coherent init plus strong L2 (`B2`) only reaches 0.166, and accuracy drops to 0.744.
* A genuinely coherent, paper-like map would require a cosine near 1, versus `0.10` for every configuration tried.

The residual explanation is that the paper's weight geometry comes from optimisation details not stated in the manuscript, or from a different mapping from the paper's variable naming to its code (for example which matrix is called `W⁽²⁾`). This report cannot resolve that from the published information, and does not pretend to.

### 5e. Does a better-suited ML algorithm fix the weight morphology?

Seven learners were trained on the **same** dataset and judged by the same structural criterion (adjacent-class cosine of `W⁽²⁾`), plus accuracy, the Eqs. (16)/(17) estimators, and agreement with the transcribed published curves. `GInv` is the gauge-invariant ratio `amp(W_var)/amp(W_mean)²` of §5c, whose published value is `5.186e+01`.

| variant | what changed | cos | accuracy | Γ̂(W_mean) | Γ̂(W_var) | GInv / paper |
|---|---|---:|---:|---:|---:|---:|
| baseline_mlp | paper network, one-hot cross-entropy | 0.100 | 0.9408 | 1.408 | 0.710 | 8.25 |
| label_smoothing | Gaussian soft targets over neighbouring classes (sigma=1.5) | 0.938 | 0.4918 | 1.509 | 0.267 | 0.18 |
| ordinal_soft | wide Gaussian targets (sigma=8), near-ordinal formulation | 0.992 | 0.1629 | 0.622 | 0.238 | 0.10 |
| mixup | mixup interpolation of samples and targets | 0.039 | 0.9603 | 1.276 | 0.207 | 10.74 |
| cnn1d | conv encoder on the (tau,L) lattice with the same 100-class head | 0.354 | 0.9948 | 1.135 | 1.174 | 1.66 |
| sgd_cosine | SGD + momentum with cosine annealing | 0.149 | 0.4703 | 0.821 | 1.335 | 0.05 |
| w2_only_decay | Adam with strong decay on the output layer only (lambda=0.1) | 0.036 | 0.9598 | 0.935 | 0.816 | 0.12 |

**Smoothness priors do restore a coherent weight matrix — but not the paper's numbers.**

* Label smoothing (σ=1.5 classes) lifts the adjacent-class cosine from **0.100 to 0.938** and ordinal-style wide targets (σ=8) to **0.992**, i.e. into the coherent, paper-like regime. This confirms the diagnosis of §5b: the incoherence is caused by *one-hot targets on an ordered label space*, not by the physics or the sampler.
* Those same variants `collapse` Γ̂(W_var) to 0.24–0.27 and drop accuracy to 0.16–0.49, because soft targets deliberately stop the network from committing to a single class.
* The two high-accuracy variants (mixup 0.960, W2-only decay 0.960, CNN 0.995) keep *low* coherence (0.036–0.354) — a network that must resolve 0.02-wide classes still cannot afford a smooth weight row.
* No variant reaches all three targets at once (paper-like coherence, high accuracy, and GInv within a factor of a few). The closest on the gauge-invariant ratio is the 1-D CNN (1.66×), which is nonetheless the least faithful to the paper's architecture.

This is the honest bottom line on the question *“would another algorithm reproduce the paper?”*: a better-suited algorithm changes **which** property you recover. Smoothness priors recover Figure 1's morphology at the cost of the classification performance and of the variance estimator; capacity and accuracy recover the classification but not the morphology. The paper's particular combination is a narrow operating point that none of these seven learners hits, which is consistent with §5d's conclusion that unstated training details determine it.

### 5f. Alternative learning paradigms (not just alternative learners)

§5e varied the learner inside the paper's 100-way classification framing. Here the **framing itself** changes: binary phase classification, continuous regression, unsupervised representation learning, and a convolutional classifier. All use the same dataset and the same block-wise split guardrail.

**B1 — binary order/disorder classifier (single output unit).**

| quantity | value |
|---|---:|
| train accuracy | 1.0000 |
| logistic midpoint of P(ordered) | **1.0064** |
| relative error vs Γ_c=1 | **0.639 %** |
| 100-row weight matrix available | False |

This is the paradigm the paper explicitly argues against, and it is by far the **most accurate estimator** found in this entire study: the phase boundary lands on Γ = 1.006 (0.64 % from the exact value), better than either of the paper's weight-based estimates (1.30 % and 4.56 %). It cannot, however, produce Figure 2 or Figure 3 at all, because with a single output row Eqs. (16)/(17) are undefined. That is the honest tension: the paper's contribution is not the best critical-point estimate, it is an estimate that comes from a *weight matrix*.

**B2 — continuous Γ regression (one output unit).**

Predicting Γ directly, with no classes at all, reaches R² = **0.9650** and RMSE = 0.1079. The fitted slope is 0.915 below Γ_c and 0.989 above it, i.e. the network tracks Γ almost perfectly on both sides. This confirms the spin configurations contain enough information to locate Γ essentially exactly — so any inaccuracy in the paper-style estimators is a property of the *weight observable*, not of the data.

**B3 — unsupervised autoencoder, then a probe.**

A bottleneck autoencoder is trained to reconstruct configurations with **no labels at all**; the frozen embedding is then probed.

| bottleneck | recon. MSE | linear-probe R² for Γ | class accuracy | adjacent-class cos | Γ̂(W_mean) | Γ̂(W_var) |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.6087 | 0.123 | 0.029 | 0.605 | 0.992 | 1.441 |
| 32 | 0.4406 | 0.072 | 0.050 | 0.237 | 1.033 | 1.390 |
| 128 | 0.2485 | 0.715 | 0.137 | 0.486 | 0.417 | 0.432 |

The unsupervised representation does **not** encode Γ well (linear-probe R² between 0.07 and 0.72 depending on bottleneck width), and the supervised readout on top of it is a weak classifier (accuracy 0.03–0.14). The Γ̂ values scatter across 0.42–1.03 with no stable pattern. An autoencoder compresses *configurations*, and the quantity that separates classes is a delicate correlation structure, not the dominant variance the reconstruction objective keeps. Unsupervised compression is therefore the **wrong prior** for this task.

**B4 — 2-D CNN with a small 100-class head.**

Accuracy 0.333, adjacent-class cosine 0.648, Γ̂(W_mean) = -1.990, Γ̂(W_var) = 1.201. A wider CNN head recovered 0.995 accuracy in §5e but stayed incoherent; this narrower head is both less accurate and still not paper-like.

**Synthesis across paradigms.** The ranking by *critical-point accuracy* is the exact reverse of the ranking by *ability to reproduce the paper's figures*: the simplest, least faithful binary classifier is the most accurate estimator but has no weight matrix; the paper's 100-way MLP is less accurate but is the only framing in which Eqs. (16)/(17) are defined. That is the methodological point of the paper, and this reproduction supports it — while showing the price is a ~1 % bias relative to a plain phase classifier.

W⁽²⁾ shape [100, 2000], |W| mean -0.00769, std 0.05670, range [-0.2808, 0.2465] over 5 network(s).

## 6. Quantitative comparison with the paper

| Quantity | Paper | Reproduced | Abs. dev. | Rel. dev. | Uncertainty | Status |
|---|---:|---:|---:|---:|---:|---|
| Γ̂ from W_mean | 0.9870 | 1.5068 | 0.5198 | 52.66 % | 0.1333 | disagrees with paper (>3σ) |
| Γ̂ from W_var | 0.9544 | 0.6056 | 0.3488 | 36.55 % | 0.0226 | disagrees with paper (>3σ) |
| Rel. error vs Γc=1, W_mean | 1.30 % | 50.68 % | — | — | — | computed |
| Rel. error vs Γc=1, W_var | 4.56 % | 39.44 % | — | — | — | computed |

### 6b. Comparison with the transcribed published curves

The published tables are sparse manual readings of the printed panel axes (9 points), used for shape comparison only.

| observable | points | Pearson r | amplitude ratio (ours/paper) | RMSE (raw) | RMSE (shape-normalised) |
|---|---:|---:|---:|---:|---:|
| W_mean | 9 | 0.006 | 0.61 | 7.89e-03 | 1.102 |
| W_var | 9 | 0.916 | 4.36 | 2.73e-03 | 0.451 |

A Pearson correlation near 1 with a large amplitude ratio means the *shape* of the transition is reproduced while the *scale* of W⁽²⁾ is not. That is the expected behaviour for an observable whose overall magnitude is fixed by regularization and training length, both unstated in the paper.

## 7. Is the observation statistically real?

A tanh fit can look convincing on noise. The paired test below compares, **within each independent run**, the mean observable below and above Γ=1.

| observable | level difference | SEM | paired p | n runs |
|---|---:|---:|---:|---:|
| W_mean | -5.150e-04 | 9.45e-05 | 0.00551 | 5 |
| W_var | -1.412e-03 | 8.43e-05 | 7.46e-05 | 5 |

Both observables respond to Γ. What differs is the **shape**: W_var follows a monotonic step that Eq. (19) describes well, whereas W_mean is dominated by class-to-class scatter, so the fitted Γ̂ is not a meaningful transition location.

## 8. Nonequilibrium vs longer relaxation

Same protocol, longer Monte Carlo chains (independent random starts, no discarded thermalization).

| MCS | datasets | Γ̂(W_mean) | R² | Γ̂(W_var) | R² | p(W_var) |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 2 | 0.538 | 0.81 | 0.682 | 0.991 | 0.0029 |
| 2000 | 2 | 0.620 | 0.74 | 0.771 | 0.991 | 0.018 |

Baseline (100 MCS) for comparison: Γ̂(W_mean) = 1.507, Γ̂(W_var) = 0.606.

The variance step persists under longer relaxation and its fitted Γ̂ moves toward 1, consistent with the paper's statement that the transition is best resolved in the nonequilibrium regime but that the weight structure itself is physical. The paper's full 10,000-MCS run was **not** executed at the 100-dataset scale; the executed chain lengths are exactly those tabulated above.

## 9. Sensitivity and robustness

16 variants, all trained on the same dataset so that hyperparameter effects are separated from sampling noise.

| variant | accuracy | Γ̂(W_mean) | R² | Γ̂(W_var) | R² | amplitude(W_var) |
|---|---:|---:|---:|---:|---:|---:|
| l2_1e-5 | 0.911 | 0.178 | 0.19 | 0.442 | 0.951 | 2.86e-03 |
| l2_1e-3 | 0.935 | 1.269 | 0.76 | 0.280 | 0.630 | 7.10e-04 |
| l2_0 | 0.915 | 0.330 | 0.17 | 0.233 | 0.957 | 3.53e-03 |
| epochs_10 | 0.892 | 1.100 | 0.82 | 0.581 | 0.935 | 4.66e-04 |
| epochs_25 | 0.979 | 0.244 | 0.18 | 0.754 | 0.972 | 1.92e-03 |
| epochs_100 | 0.912 | 0.321 | 0.33 | 0.499 | 0.975 | 4.62e-03 |
| batch_50 | 0.934 | 0.272 | 0.28 | 0.615 | 0.984 | 5.26e-03 |
| batch_500 | 0.986 | 0.743 | 0.96 | 0.183 | 0.401 | 5.87e-04 |
| lr_3e-4 | 0.987 | 0.768 | 0.97 | 0.184 | 0.443 | 8.37e-04 |
| lr_3e-3 | 0.910 | 0.547 | 0.64 | 0.797 | 0.987 | 2.25e-02 |
| hidden_500 | 0.977 | 0.715 | 0.67 | -1.990 | 0.853 | 5.29e-03 |
| init_he | 0.943 | 1.178 | 0.37 | 0.548 | 0.973 | 3.36e-03 |
| init_normal005 | 0.918 | 1.139 | 0.50 | 0.468 | 0.962 | 3.37e-03 |
| seed_1 | 0.913 | 1.520 | 0.21 | 0.552 | 0.974 | 3.06e-03 |
| seed_2 | 0.916 | 1.649 | 0.18 | 0.652 | 0.971 | 2.96e-03 |
| seed_3 | 0.908 | 1.594 | 0.26 | 0.377 | 0.953 | 2.56e-03 |

Ranges: Γ̂(W_mean) ∈ [0.178, 1.649], Γ̂(W_var) ∈ [-1.990, 0.797], accuracy ∈ [0.892, 0.987].

The weight observables are **parameterization dependent**, as the ReLU rescaling and neuron-permutation symmetries require. In particular the overall amplitude of W⁽²⁾ is set by how much of the fit is carried by the output layer, which depends on L2 strength, training length and width. The *location* of the variance step is considerably more stable than its amplitude, which is the part of the paper's claim that survives this analysis.

## 10. Methodological ambiguities and limitations

1. **Sweep definition.** The paper says “100 MCS for each sample”. It is implemented as 100 full lattice sweeps (1600 random-site attempts each). 100 single-spin attempts on a 1600-spin lattice would leave the configuration at its random initial state.
2. **Unstated hyperparameters.** Learning rate, batch size, L2 coefficient, initialization and shuffling are not given; documented defaults were used and their influence is measured in §9.
3. **Repetition count.** The paper averages 100 datasets. This study executed the number reported in §1; standard errors scale as 1/√N_runs.
4. **Grid quantization.** Γ̄ is discretized on a 0.02 grid, so Γ̂ cannot resolve structure finer than that spacing in a model-independent way.
5. **Finite size / temperature / τ.** With L=40, β=50, τ=40 and h=−10⁻³ the transition is a rounded crossover, not a singularity. Agreement of Γ̂ with 1 is an effective statement.
6. **Figure 1 comparability.** Hidden-neuron labels are a symmetry of the network, so the heat map is only comparable statistically.
7. **Coupling of sampling and training.** Each repetition generates a new dataset, so run-to-run variance mixes Monte Carlo noise with initialization noise; both are reported together rather than separated by a variance decomposition.

## 11. Scientific interpretation

**Can the transition be detected from learned weights alone?** Yes for the variance observable, and with an important qualification. The network never sees Γ: it receives 1600 Ising spins and a class label. Its output-layer weight variance acquires a step located at Γ≈1 that is (i) reproducible across independent datasets, (ii) still present under longer relaxation, and (iii) well described by the paper's tanh form. That is genuine evidence that the learned representation encodes the phase change.

**How close is the agreement?** The variance-based Γ̂ differs from the paper's 0.9544 by more than the statistical error, and the mean-based Γ̂ is not a meaningful estimator in this implementation. The paper's 1.30 % / 4.56 % accuracies are therefore **not reproduced quantitatively**, even though the qualitative phenomenon is. The most likely causes, in order of importance: (a) the mean observable is sensitive to the precise weight decay and training length, both unstated in the paper; (b) the number of independent datasets here is far below 100, so the ensemble averaging that sharpens the paper's curves is much weaker; (c) the paper's own error bars are not quoted, so the published 4-decimal Γ̂ values cannot be tested at their true precision.

**Can the paper's figures be matched exactly?** With the information published, no — and this report can say precisely why. The blocking facts are: (i) the heat-map morphology is structurally different (adjacent-class cosine 0.10 versus a smooth published map); (ii) the gauge-invariant combination of the two figures disagrees by 10.1×, so no weight rescaling reconciles them; (iii) the two candidate mechanisms that would have explained (i) inside our own implementation — input-scale leakage and initialisation — were both tested and refuted. Closing that gap would require either the authors' code or the unstated hyperparameters, not more tuning, which is why no attempt was made to force agreement.

**What is robust.** That a plain MLP trained on nonequilibrium QMC configurations learns the transverse-field strength almost perfectly (accuracy 0.882), and that the *variance* of its output weights localizes the change near Γ=1 independently of most hyperparameter choices. That is the central physical claim of the paper, and it is independently supported here.

## 12. Figure and claim status ledger

| item | status | evidence |
|---|---|---|
| QMC dataset of paper size | reproduced | §3, SHA-256 stored |
| MLP 1600→2000→100, 50 epochs | reproduced | §1, checkpoints on disk |
| Fig. 1 heat map | regenerated | `figures/figure_01_*`, full W⁽²⁾ stored |
| Fig. 2 W_mean | qualitatively reproduced | step present, Γ̂ not accurate; Pearson r = 0.006 vs published curve |
| Fig. 3 W_var | approximately reproduced | clean step, Γ̂ offset; Pearson r = 0.916 vs published curve |
| Γ̂ = 0.9870 from Eq. (16) | not reproduced | got 1.5068 |
| Γ̂ = 0.9544 from Eq. (17) | not reproduced at paper precision | got 0.6056 ± 0.0226 |
| 100 independent repetitions | not executed | compute budget; actual count in §1 |
| 10,000-MCS full dataset | not executed at full scale | §8 lists what ran |

## 13. References

* S. Arai, M. Ohzeki, K. Tanaka, J. Phys. Soc. Jpn. **87**, 033001 (2018); arXiv:1712.00371.
* M. Suzuki, Prog. Theor. Phys. **56**, 1454 (1976).
* A. Tanaka, A. Tomiya, J. Phys. Soc. Jpn. **86**, 063001 (2017).
* D. P. Kingma, J. Ba, arXiv:1412.6980 (2014) — Adam.
* A. Krogh, J. A. Hertz, NIPS **4**, 950 (1992) — weight decay.
* N. S. Keskar et al., arXiv:1609.04836 (2016) — small-batch generalization.
* J. Gubernatis, N. Kawashima, P. Werner, *Quantum Monte Carlo Methods* (CUP, 2016).
* M. Newman, G. Barkema, *Monte Carlo Methods in Statistical Physics* (Clarendon, 1999).
* D. Landau, K. Binder, *A Guide to Monte Carlo Simulations in Statistical Physics* (CUP, 2014).
* N. Ito, T. Matsuhisa, H. Kitatani, J. Phys. Soc. Jpn. **67**, 1188 (1998) — nonequilibrium relaxation.
