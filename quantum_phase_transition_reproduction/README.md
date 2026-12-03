# Computational reproduction of *Deep Neural Network Detects Quantum Phase Transition*

Reproduction of

> Shunta Arai, Masayuki Ohzeki, Kazuyuki Tanaka,
> **"Deep Neural Network Detects Quantum Phase Transition"**,
> J. Phys. Soc. Jpn. **87**, 033001 (2018) — [arXiv:1712.00371](https://arxiv.org/abs/1712.00371)

The pipeline is complete and executable: it runs a Metropolis quantum Monte
Carlo of the Suzuki–Trotter-mapped transverse-field Ising model, builds the
paper's 10 000-configuration dataset, trains the paper's 1600→2000→100 MLP,
extracts the hidden→output weights, and regenerates Figures 1–3.

---

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# 1. fast smoke test (reduced L, tau, classes, epochs — NOT a reproduction)
python reproduce_all.py --config configs/baseline.yaml --mode test

# 2. unit + physics tests (exact enumeration, exact diagonalization, symmetries)
pytest -q

# 3. full-scale baseline: one 10 000-configuration dataset, 50-epoch MLP, Figs 1-3
python reproduce_all.py --config configs/baseline.yaml

# 4. the paper's statistical protocol: 100 independent datasets x 1 training
python reproduce_all.py --config configs/baseline.yaml --n-datasets 100

# 5. selected stages only (everything is resumable and cached)
python reproduce_all.py --config configs/baseline.yaml --stages analysis figures report
```

`--mode test` scales the problem down (L=8, τ=8, 10 classes, 3 epochs). Its
outputs are tagged `*_test` and are never presented as the full reproduction.

## What each stage does

| stage | output |
|---|---|
| `data` | `data/raw/*.npz` (10000, 40, 40), `data/processed/*_flat.npz` (10000, 1600) in Eq. (8) order, `data/metadata/*.json` with SHA-256 and environment |
| `train` | `checkpoints/*.pt`, `results/training_metrics/*.json`, `results/network_weights/*_weights.npz` (W1, b1, W2, b2) |
| `analysis` | W_mean/W_var per run (CSV), tanh fits, ensemble SEM, bootstrap, `results/comparison_tables/*.csv` |
| `figures` | `figures/figure_0{1,2,3}_*` in PNG (300 dpi), PDF and SVG, plus `figures/original_vs_reproduced/` |
| `validation` | exact enumeration vs Metropolis, QMC vs exact diagonalization, relaxation, autocorrelation, physical observables |
| `report` | `reports/reproduction_report_*.md` generated purely from the computed artifacts |

## Physics

1D transverse-field Ising model, `H = -J Σ σᶻσᶻ - h Σ σᶻ - Γ Σ σˣ`, mapped by
Suzuki–Trotter onto an `L×τ` classical Ising lattice with

```
βH_eff = -K_s Σ s s - H_f Σ s - K_t Σ s s
K_s = βJ/τ,  H_f = βh/τ,  K_t = -½ ln tanh(βΓ/τ)
```

`tests/test_suzuki_trotter.py` and `tests/test_monte_carlo.py` verify the
couplings, the local energy differences and the Boltzmann distribution
against exact enumeration of all `2^(Lτ)` states; `tests/test_hamiltonian.py`
verifies the quantum Hamiltonian against exact diagonalization.

## Sampling protocol

The paper's own protocol is reproduced, not replaced:

* `Γ̄(k) = (2k-1)/100`, descending from 1.99 to 0.01;
* 100 independent random (infinite-temperature) starts per class;
* 100 Metropolis sweeps per sample (`L·τ = 1600` random-site attempts each);
* **no discarded thermalization** — the recorded configuration is the state
  after the prescribed sweeps.

Alternatives (`inherited_trajectory`, `checkerboard`, longer relaxation) exist
only as controlled sensitivity configurations.

## Honest status

`reports/` is generated from what actually ran. Anything not executed is
labelled as such; nothing is digitized, interpolated or tuned toward the
published `Γ̂` values. The published values 0.9870 and 0.9544 appear only in
comparison tables and figure annotations.

## Layout

```
reproduce_all.py            single entry point, resumable stages
configs/                    baseline.yaml, equilibrium.yaml, sensitivity.yaml
src/                        hamiltonian, suzuki_trotter, monte_carlo, dataset,
                            model, train, observables, fitting, statistics,
                            validation, plotting, report
tests/                      physics + ML tests (pytest)
paper/                      reproduction_specification.md, methodological_notes.md
data/                       raw / processed / metadata / reference_digitized
results/                    metrics, weights, fits, comparison tables
figures/                    regenerated Figures 1-3 and comparisons
notebooks/                  complete_reproduction.ipynb
reports/                    generated scientific report
```
