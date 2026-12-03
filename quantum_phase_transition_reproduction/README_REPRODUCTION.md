# Reproduction dossier — read me first

This directory contains the complete, executed reproduction of

> **Deep Neural Network Detects Quantum Phase Transition**
> S. Arai, M. Ohzeki, K. Tanaka — *J. Phys. Soc. Jpn.* **87**, 033001 (2018)
> arXiv:1712.00371

## Start here

| file | what it is |
|---|---|
| `reports/reproduction_report.pdf` | the full scientific report (figures embedded) |
| `reports/reproduction_report.md` | same report as Markdown, generated from the result files |
| `paper/reproduction_specification.md` | every parameter with its provenance tag |
| `paper/methodological_notes.md` | ambiguity register and the bugs the tests caught |
| `figures/figure_0{1,2,3}_weight_*` | regenerated Figures 1–3 (PNG 300 dpi, PDF, SVG) |
| `results/` | all numerical results, fits, CSVs, comparison tables |
| `notebooks/complete_reproduction.ipynb` | guided walkthrough reading the artifacts |

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pytest -q                                            # 43 tests, no long runs
python reproduce_all.py --config configs/baseline.yaml --mode test     # smoke test
python reproduce_all.py --config configs/baseline.yaml                 # full baseline
python reproduce_all.py --config configs/baseline.yaml --n-datasets 100  # paper protocol
python scripts/equilibrium_study.py --steps 500 2000   # relaxation-length study
python scripts/sensitivity.py                          # hyperparameter robustness
python scripts/build_final_report.py && python scripts/render_report_pdf.py
```

## Honest summary of what was achieved

**Reproduced.**
* Metropolis QMC of the Suzuki–Trotter-mapped 1D TFIM at the paper's exact
  parameters (J=1, L=40, τ=40, β=50, h=−10⁻³, 100 classes, 100
  configurations/class, 100 MCS/sample, no discarded thermalization).
* Verified against exact enumeration of small lattices (all observables within
  1σ) and against exact diagonalization: the Trotter mapping error follows the
  expected (β/τ)² law down to 2×10⁻⁴ relative.
* The 1600→2000→100 ReLU/softmax MLP, cross-entropy, Adam, minibatches,
  coupled L2, 50 epochs, Eq. (8) flattening, Eq. (16)/(17) observables with
  population variance, Eq. (19) tanh fitting.
* Figures 1–3 as PNG/PDF/SVG with numerical source data and side-by-side
  comparison material.
* A clean, statistically significant step in `W_var` located below Γ_c
  (paired test p ≈ 7×10⁻⁵ over 5 independent datasets), whose *shape* matches
  the published curve with Pearson r ≈ 0.92.

**Not reproduced.**
* The published `Γ̂` values. This run gives Γ̂(`W_mean`) = 1.51 ± 0.13 and
  Γ̂(`W_var`) = 0.61 ± 0.02, versus 0.9870 and 0.9544. The 1.30 % / 4.56 %
  accuracies are therefore **not** reproduced.
* The heat-map morphology of Figure 1: the published map has smooth coherent
  bands; ours is decorrelated between adjacent classes (mean cosine 0.10).
  This is the root cause of the `W_mean` failure and is analysed in §5b.
* 100 independent repetitions and the full 10,000-MCS dataset. **5** baseline
  repetitions and chain lengths of 500/2000 MCS were executed instead; every
  artifact states its own true count.

**Why the discrepancy is plausible and is not hidden.** The paper does not
state the learning rate, batch size, L2 coefficient, initialization or
shuffling. The amplitude of `W⁽²⁾` — and therefore both observables — is set by
exactly those choices. The sensitivity sweep (15 variants) shows the variance
step survives all of them but that Γ̂ scatters widely, while `W_mean` never
becomes a usable estimator. The honest conclusion is that the paper's central
qualitative claim is independently supported, and its quantitative
percent-level accuracy is not.
