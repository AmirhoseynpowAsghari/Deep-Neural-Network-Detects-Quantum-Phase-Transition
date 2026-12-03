# Reproduction Specification
## Arai, Ohzeki & Tanaka, "Deep Neural Network Detects Quantum Phase Transition"
### J. Phys. Soc. Jpn. **87**, 033001 (2018) · arXiv:1712.00371v1

This document is the authoritative parameter inventory for the reproduction.
Every number is tagged with its provenance:

| Tag | Meaning |
|---|---|
| `[P]` | Explicitly stated in the paper |
| `[D]` | Mathematically derived from the paper's equations |
| `[I]` | Inferred from statements in the paper (interpretation chosen) |
| `[S]` | Taken from a supplementary source |
| `[A]` | **Unknown — documented assumption** (not recoverable from the paper) |

Paper text was read in full (all four HTML chunks of arXiv:1712.00371v1,
including captions, Algorithm 1 and the reference list). No supplementary
material, author code, or published dataset exists for this paper: a GitHub
search for the arXiv ID returned zero repositories, and the paper cites no
data-availability statement. There is no journal-version difference beyond
copy-editing (the arXiv v1 is the accepted JPSJ manuscript).

---

## 1. Physical model

Hamiltonian (Eqs. 1–3):

```
H = H0 + H1
H0 = -J Σ_i σ^z_i σ^z_{i+1} - h Σ_i σ^z_i
H1 = -Γ Σ_i σ^x_i
```

| Symbol | Value | Provenance |
|---|---:|---|
| `J` (ferromagnetic coupling) | 1.0 | `[P]` |
| `h` (longitudinal field) | −1×10⁻³ | `[P]` |
| `Γ` (transverse field) | scanned 0.01 … 1.99 | `[P]` |
| `L` (spatial sites) | 40 | `[P]` |
| `β` (inverse temperature) | 50 | `[P]` |
| `τ` (Trotter number) | 40 | `[P]` |
| Boundary conditions | periodic in space **and** imaginary time | `[P]` |

Critical point of the *ideal* model: `Γ_c = J = 1` `[P]`. This is exact only
for the infinite, zero-temperature, `τ→∞`, `h=0` chain. The simulation is
finite in `L`, `β`, `τ` and has `h = −10⁻³ ≠ 0`, so no exact singularity is
expected; only a rounded crossover.

### Suzuki–Trotter mapping (Eqs. 4–5)

```
β H_eff = -K_s Σ_{i,t} s_{i,t} s_{i+1,t}
          - H_f Σ_{i,t} s_{i,t}
          - K_t Σ_{i,t} s_{i,t} s_{i,t+1}

K_s = β J / τ                                [D]
H_f = β h / τ                                [D]
γ   = -ln[tanh(βΓ/τ)] / (2β)                 [P]  (Eq. 5)
K_t = β γ = -½ ln[tanh(βΓ/τ)]                [D]
```

The dimensionless combinations `(K_s, H_f, K_t)` are the only quantities that
enter the Metropolis acceptance test, which removes any risk of a double
factor of β. This is verified by `tests/test_suzuki_trotter.py`
(`test_beta_not_doubled`, `test_local_delta_matches_global`) and, decisively,
by exact enumeration in `tests/test_monte_carlo.py`.

Parameter values at the baseline (`β=50`, `τ=40`):

| Quantity | Value |
|---|---:|
| `K_s` | 1.25 |
| `H_f` | −1.25×10⁻⁶ |
| `K_t(Γ=0.01)` | 6.3775 |
| `K_t(Γ=1.00)` | 0.7691 |
| `K_t(Γ=1.99)` | 4.2×10⁻⁴ |

`K_t → 0` for large Γ: the imaginary-time direction decouples and the model
becomes `τ` independent copies of the classical 1D Ising chain. This is the
correct physics of the disordered phase and is the reason the weight
observables are flat there.

---

## 2. Monte Carlo sampling

### Field grid (Eq. 18 `[D]`)

```
Γ̄(k) = (2k − 1)/N_class,  k = 1 … 100
δΓ = 2/N_class = 0.02
```

so `Γ̄(1)=0.01`, `Γ̄(50)=0.99`, `Γ̄(100)=1.99`. Note `Γ̄(50)=0.99`, i.e. the
class boundary closest to `Γ_c=1` (Eq. 9 puts the interval `[0.98, 1.00)` in
class 50).

### Protocol `[P]` + `[I]`

> "We perform the QMC simulation of the effective Hamiltonian, while tuning
> the transverse field from its maximum Γ_max to minimum Γ_min … We generate
> 100 spin configurations for each class k, and we take 100 MCS for each
> sample using the Metropolis method. **We do not discard spin
> configurations generated in the initial relaxation. Starting from the
> random initial configurations**, we obtain 100 spin configurations at each
> k. Therefore, the spin configurations are not necessarily in equilibrium
> around the critical point."

| Parameter | Value | Provenance |
|---|---:|---|
| classes `N_class` | 100 | `[P]` |
| configurations per class | 100 | `[P]` |
| total configurations `D` | 10⁴ | `[P]` |
| MCS per sample | 100 | `[P]` |
| sweep order over Γ | descending, 1.99 → 0.01 | `[P]` |
| initial state | independent random (infinite T) | `[P]` |
| discarded relaxation | **none** | `[P]` |
| recorded configuration | final after 100 MCS | `[I]` |
| one MCS | `L·τ = 1600` random-site single-spin attempts | `[A]` |
| site selection | uniformly random with replacement | `[A]` |
| RNG | splitmix64, per-sample independent seed stream | `[A]` |

Ambiguities and the chosen resolutions are analysed in
`paper/methodological_notes.md`. The three implemented protocols are
`independent_random` (primary), `inherited_trajectory` (one descending
trajectory per sample index, correlated across Γ) and `checkerboard`.

### Dataset arrays

| Array | Shape | Contents |
|---|---|---|
| `spins` | (10000, 40, 40) | `int8`, `[i, t]` = site *i*, imaginary time *t* |
| `flattened` | (10000, 1600) | **Eq. 8 order**: `t·L + i`, spatial index first |
| `labels` | (10000,) | zero-based class index `k−1` |
| `gamma` | (10000,) | `Γ̄(k)` of the sample |
| `seeds`, `dataset_id`, `trajectory_id`, `mc_steps`, `init_method` | (10000,) | provenance |

Stored as compressed `.npz` with a JSON metadata sidecar containing SHA-256
of both arrays, the environment, and the full config.

---

## 3. Neural network

Architecture `[P]`: **1600 → 2000 → 100**, ReLU hidden, softmax output.

```
u^(1)_k = W^(1)_k σ⃗ + b^(1);   z^(1)_k = max(0, u^(1)_k)        (10)(11)(12)
u^(2)_k = W^(2)_k z⃗^(1) + b^(2);  y_k = softmax(u^(2))_k         (13)(14)
E = -Σ_k Γ_k log y_k                                            (15)
```

| Hyperparameter | Value | Provenance |
|---|---:|---|
| input units | 1600 = L·τ | `[P]` |
| hidden units `N_h` | 2000 | `[P]` |
| output units | 100 | `[P]` |
| activation | ReLU | `[P]` |
| output | softmax | `[P]` |
| loss | cross-entropy (one-hot) | `[P]` |
| optimizer | Adam | `[P]` |
| regularization | L2 weight decay, added to the loss | `[P]` |
| epochs | 50 | `[P]` |
| mini-batches | random subsets of `D` | `[P]` |
| learning rate | 1×10⁻³ | `[A]` (Adam default) |
| batch size `N_m` | 100 | `[A]` |
| `β₁, β₂, ε` | 0.9, 0.999, 10⁻⁸ | `[A]` (Adam defaults) |
| L2 coefficient λ | 1×10⁻⁴ | `[A]` |
| L2 applied to biases | no | `[A]` |
| weight/bias init | PyTorch `Linear` default (U(−1/√n, 1/√n)) | `[A]` |
| shuffling | yes, fresh permutation each epoch | `[A]` |
| precision | float32 | `[A]` |
| validation split | none (all `D` used for training, as in Algorithm 1) | `[I]` |

**L2 is coupled L2** (`loss = CE + ½λ‖W‖²`), *not* decoupled AdamW weight
decay: `Adam(weight_decay=0)` is passed explicitly and the penalty is added
to the loss. This distinction is tested and documented.

Algorithm 1 is implemented literally: each epoch iterates over the whole
dataset once, drawing minibatches at random without replacement within an
epoch (`10 000/100 = 100` updates/epoch → `5000` updates in 50 epochs).

---

## 4. Weight observables and fitting

Eq. 16 `[P]`: `W_mean(Γ̄(k)) = (1/‖W^(2)_k‖) 1ᵀ W^(2)_k` with `‖W^(2)_k‖ = N_h = 2000`
(the paper uses `‖·‖` for the *number* of components).

Eq. 17 `[P]`: `W_var(Γ̄(k)) = (1/N_h) Σ_j (W^(2)_kj − W_mean)²`, i.e. the
**population** variance (`ddof=0`).

Eq. 19 `[P]`: `Ŵ(Γ̄) = a tanh[b(Γ̄ − Γ̂)] + c` fitted by nonlinear least
squares (SciPy `least_squares`, multi-start from a fixed grid, `b>0`,
`Γ̂` free). **No published value enters initialization or bounds.**

Published benchmarks (comparison only, never used to generate results):
`Γ̂ = 0.9870` from Eq. 16 (1.30 % from `Γ_c=1`), `Γ̂ = 0.9544` from Eq. 17
(4.56 %). Error bars in Figs. 2–3 are standard errors over 100 datasets.

---

## 5. Figure inventory

| Figure | Content | Reproduced as |
|---|---|---|
| Fig. 1 | heat map of `W^(2)` (2000 × 100, hidden × class), after 50 epochs | `figures/figure_01_weight_heatmap.{png,pdf,svg}` + full `W2` array in `.npz` |
| Fig. 2 | Eq. 16 vs `Γ̄` with tanh fit, `Γ̂` line, `Γ_c=1` dotted line, error bars | `figures/figure_02_weight_mean.*` |
| Fig. 3 | Eq. 17 (same layout) | `figures/figure_03_weight_variance.*` |
| — | original-vs-reproduced side-by-side | `figures/original_vs_reproduced/` |

Published numerical claims: `Γ̂=0.9870` (1.3 %) and `Γ̂=0.9544` (4.56 %);
the qualitative claim of a sharp weight change near `Γ_c`; the claim that
with 10 000 MCS the observables "change slowly" (i.e. the transition
signature weakens under equilibration).

---

## 6. Secondary / extension experiments

| Experiment | Setting | Status field |
|---|---|---|
| Equilibrium comparison | `mc_steps_per_sample` = 10 000 (paper's secondary run), plus 10/500/1000/5000 | `configs/equilibrium.yaml` |
| Statistical repetitions | 100 independent datasets × 100 trainings | `--n-datasets`, `configs/baseline.yaml` |
| Sensitivity | learning rate, batch, λ, epochs, `N_h`, `L`, `τ`, `β`, `h`, protocol, MCS | `configs/sensitivity.yaml` |
| Physical validation | exact enumeration, ED, `|m|`, `m²`, `χ`, Binder, correlations, `τ_int`, relaxation | `validation` stage |
| Held-out validation | train/test split by **dataset**, never by configuration | `--val-flat-path` |

---

## 7. Known reporting caveats to be preserved in the report

1. `Γ̄(50) = 0.99`, not `1.00`; the tanh `Γ̂` is therefore quantized by the
   0.02 grid and its uncertainty cannot be smaller than the grid spacing.
2. The paper's `Γ̂` values are single-number point estimates with no quoted
   uncertainty; a reproduction can only be compared within the combined
   statistical error.
3. Hidden-neuron labels in Fig. 1 are permutation-dependent; the correct
   comparison is statistical, not pixel-wise.
4. `Γ` is a *label*; it is never an input feature.
5. The `h = −10⁻³` field breaks the `Z₂` symmetry, rounding the crossover.
