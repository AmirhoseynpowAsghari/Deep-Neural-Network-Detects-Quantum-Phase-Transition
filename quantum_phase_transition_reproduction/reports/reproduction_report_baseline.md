# Reproduction Report — baseline

## 1. Executive summary

- Independent Monte Carlo datasets: **5** (100 classes x 100 configurations each, `L=40`, `tau=40`, `beta=50.0`).
- Networks trained: **5** (1600 -> 2000 -> 100, 50 epochs, Adam, coupled L2).
- `Gamma_hat` from Eq. 16 (W_mean): **1.5068** +- 0.1333 (paper: 0.9870).
- `Gamma_hat` from Eq. 17 (W_var): **0.6056** +- 0.0226 (paper: 0.9544).
- Relative errors: 50.68 % and 39.44 % (paper: 1.30 % and 4.56 %).

## 2. Fit parameters (Eq. 19)

| observable | a | b | Gamma_hat | c | R^2 | RMSE | runs |
|---|---:|---:|---:|---:|---:|---:|---:|
| W_mean | 0.000548 | 4.020 | 1.5068 | -0.007524 | 0.2320 | 0.000706 | 5 |
| W_var | 0.001438 | 1.566 | 0.6056 | 0.002683 | 0.9915 | 0.000076 | 5 |

## 3. Comparison with the published values

| Quantity | Original paper | Reproduced | Abs. dev. | Rel. dev. (%) | Unc. | Status |
|---|---:|---:|---:|---:|---:|---|
| Theoretical critical point Gamma_c | 1.0 | nan | nan | nan | nan | exact (input) |
| Critical point from W_mean | 0.987 | 1.5068004884231394 | 0.5198004884231394 | 52.66468980984189 | 0.1333317272773161 | differs from paper (>3 sigma) |
| Critical point from W_var | 0.9544 | 0.6055817346332489 | 0.3488182653667511 | 36.548435180925296 | 0.022588343887027292 | differs from paper (>3 sigma) |
| Relative error from W_mean (%) | 1.3 | 50.68004884231394 | 49.38004884231394 | 3798.46529556261 | nan | computed |
| Relative error from W_var (%) | 4.56 | 39.44182653667511 | 34.881826536675106 | 764.9523363305946 | nan | computed |

## 4. Per-run distribution of Gamma_hat

| observable | n | mean | std | sem | min | max |
|---|---:|---:|---:|---:|---:|---:|
| W_mean | 5 | 1.3342 | 1.4234 | 0.6366 | -0.7683 | 3.2109 |
| W_var | 5 | 0.6017 | 0.0386 | 0.0173 | 0.5563 | 0.6474 |

## 5. Numerical source data

Per-class ensemble means and standard errors actually used for the plots:

| Gamma | W_mean | SEM | W_var | SEM |
|---:|---:|---:|---:|---:|
| 0.01 | -0.006639 | 0.000397 | 1.552856e-03 | 5.548941e-05 |
| 0.09 | -0.006277 | 0.000434 | 1.651948e-03 | 6.450206e-05 |
| 0.17 | -0.007111 | 0.000256 | 1.894626e-03 | 1.334923e-04 |
| 0.25 | -0.007466 | 0.000488 | 1.949156e-03 | 4.195547e-05 |
| 0.33 | -0.007412 | 0.000224 | 2.069691e-03 | 8.878039e-05 |
| 0.41 | -0.008031 | 0.000100 | 2.296435e-03 | 1.006501e-04 |
| 0.49 | -0.007646 | 0.000275 | 2.461706e-03 | 9.328843e-05 |
| 0.57 | -0.008972 | 0.000218 | 2.693595e-03 | 6.914860e-05 |
| 0.65 | -0.008499 | 0.000450 | 2.822294e-03 | 3.149892e-05 |
| 0.73 | -0.008578 | 0.000434 | 2.980436e-03 | 3.464119e-05 |
| 0.81 | -0.008619 | 0.000475 | 3.156960e-03 | 4.853749e-05 |
| 0.89 | -0.009234 | 0.000368 | 3.314040e-03 | 7.544532e-05 |
| 0.97 | -0.009241 | 0.000853 | 3.449862e-03 | 1.052094e-04 |
| 1.05 | -0.007690 | 0.000467 | 3.478273e-03 | 6.938672e-05 |
| 1.13 | -0.008002 | 0.000633 | 3.647566e-03 | 1.176691e-04 |
| 1.21 | -0.008382 | 0.000314 | 3.643483e-03 | 1.214143e-04 |
| 1.29 | -0.007055 | 0.000696 | 3.867493e-03 | 6.604805e-05 |
| 1.37 | -0.007606 | 0.000393 | 3.799400e-03 | 1.085876e-04 |
| 1.45 | -0.008441 | 0.000463 | 3.846563e-03 | 1.052869e-04 |
| 1.53 | -0.007548 | 0.000676 | 3.977265e-03 | 1.542031e-04 |
| 1.61 | -0.006961 | 0.000317 | 4.138666e-03 | 1.578806e-04 |
| 1.69 | -0.007796 | 0.000938 | 3.895030e-03 | 1.054851e-04 |
| 1.77 | -0.007113 | 0.000959 | 4.157665e-03 | 1.932599e-04 |
| 1.85 | -0.007392 | 0.001173 | 4.140898e-03 | 2.141736e-04 |
| 1.93 | -0.006852 | 0.001288 | 4.109691e-03 | 2.049260e-04 |

## 6. Independent physical validation

_Validation stage not executed for this configuration._

## 7. Status ledger

| Claim / artifact | Status |
|---|---|
| QMC dataset of the paper's size | reproduced |
| MLP 1600-2000-100 trained 50 epochs | reproduced |
| Figure 1 weight heat map | regenerated from the trained W2 (files on disk) |
| Figure 2 W_mean + tanh fit | regenerated |
| Figure 3 W_var + tanh fit | regenerated |
| Gamma_hat from W_mean | differs from paper (>3 sigma) |
| Gamma_hat from W_var | differs from paper (>3 sigma) |
| 100 independent repetitions | only 5 executed |

## 8. Honest limitations

- The paper averages over **100** datasets. This run used **5**. Standard errors here are therefore larger than the paper's by a factor of about sqrt(100/5) = 4.5.
- Several MLP hyperparameters (learning rate, batch size, L2 strength, initialization) are not stated in the paper; see `paper/reproduction_specification.md` §3.
- `Gamma_bar` is discretized on a 0.02 grid, which bounds the resolvable precision of `Gamma_hat`.
- Hidden-neuron labels are permutation dependent, so Figure 1 is compared statistically, not pixel-wise.
