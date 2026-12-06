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

**Can the published figures be matched exactly?** No, with the published
information — and this was tested rather than assumed:

* **Gauge test (§5c).** `W_mean` is linear in `W⁽²⁾` and `W_var` quadratic, so
  `amp(W_var)/amp(W_mean)²` is invariant under `W⁽²⁾ → cW⁽²⁾`. Reproduced
  `5.24×10²` versus published `5.19×10¹` — a factor **10.1×**. No overall
  rescaling of the learned weights can reconcile the two figures.
* **Morphology study (§5d).** Two candidate causes of the incoherent heat map
  were tested on the same dataset and both were **refuted**: removing the
  input-scale channel (which does carry Γ: the per-sample mean spread falls
  from 0.568 to 0.100 across the scan) raises accuracy to 0.995 but leaves the
  adjacent-class cosine at 0.096; seeding `W⁽²⁾` on a smooth `tanh(Γ−1)` ramp
  is erased by training (cosine 0.109). Every configuration tried sits near
  0.10, against ~1.0 for a paper-like coherent map.

**Would a better ML algorithm match the paper?** Tested with seven learners on
the same dataset (§5e):

| variant | adjacent-class cos | accuracy | Γ̂(W_var) | GInv/paper |
|---|---:|---:|---:|---:|
| MLP, one-hot (paper) | 0.100 | 0.941 | 0.710 | 8.25 |
| + label smoothing σ=1.5 | **0.938** | 0.492 | 0.267 | 0.18 |
| + ordinal targets σ=8 | **0.992** | 0.163 | 0.238 | 0.10 |
| mixup | 0.039 | 0.960 | 0.207 | 10.74 |
| 1-D CNN head | 0.354 | 0.995 | 1.174 | **1.66** |
| SGD + cosine | 0.149 | 0.470 | 1.335 | 0.05 |
| strong W2-only decay | 0.036 | 0.960 | 0.816 | 0.12 |

Smoothness priors **do** recover the paper-like coherent weight matrix
(cosine 0.10 → 0.94–0.99), which confirms the root cause is one-hot targets on
an *ordered* label space rather than the physics. But they collapse accuracy
and the variance estimator, while the high-accuracy variants stay incoherent.
No single learner hits coherence + accuracy + the published estimators
together — the paper's result sits at a narrow operating point.

**Would a different ML *paradigm* match the paper?** Also tested (§5f) — not
just different learners, but different framings:

| paradigm | result | has W⁽²⁾? |
|---|---|---|
| binary order/disorder classifier | boundary Γ = **1.006** (0.64 % error) | no |
| continuous Γ regression | R² = **0.965**, RMSE 0.108 | no |
| unsupervised autoencoder + probe | probe R² 0.07–0.72, acc 0.03–0.14 | yes (weak) |
| 2-D CNN, 100-class head | acc 0.33, incoherent map | yes |
| **paper: 100-way MLP** | acc 0.94, coherent-ish map | **yes** |

The ranking by *critical-point accuracy* is the **reverse** of the ranking by
*ability to reproduce Figures 2–3*: the plain binary classifier is the most
accurate estimator in the whole study (0.64 %, better than the paper's own
1.30 %/4.56 %) but has a single output row, so Eqs. (16)/(17) are undefined.
Continuous regression is likewise excellent but produces no weight matrix.
The unsupervised autoencoder — the paradigm most often proposed for this kind
of problem — fails outright: it compresses configurations, not the correlation
structure that carries Γ.

This supports the paper's methodological point (a *weight matrix* estimate is
the contribution, not the best possible Γ estimate) while quantifying its
price: about a 1 % bias relative to a plain phase classifier.

**Why the discrepancy is plausible and is not hidden.** The paper does not
state the learning rate, batch size, L2 coefficient, initialization or
shuffling. The amplitude of `W⁽²⁾` — and therefore both observables — is set by
exactly those choices. The sensitivity sweep (15 variants) shows the variance
step survives all of them but that Γ̂ scatters widely, while `W_mean` never
becomes a usable estimator. The honest conclusion is that the paper's central
qualitative claim is independently supported, and its quantitative
percent-level accuracy is not.
