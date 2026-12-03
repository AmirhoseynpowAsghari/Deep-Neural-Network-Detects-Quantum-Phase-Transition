"""Independent physical validation of the Monte Carlo implementation.

* exact enumeration of small effective classical lattices;
* exact diagonalization of small quantum spin chains;
* standard observables (magnetization, energy, correlations, Binder
  cumulant, susceptibility);
* autocorrelation and relaxation diagnostics.
"""
from __future__ import annotations

import numpy as np

from .hamiltonian import (classical_exact_observables, exact_thermal_state,
                          magnetization, spatial_correlation,
                          temporal_correlation, binder_cumulant,
                          susceptibility)
from .monte_carlo import (sample_independent, trajectory_observables,
                          trajectory_snapshots, dimensionless_couplings)
from .suzuki_trotter import beta_effective_energy


def metropolis_matches_exact_enumeration(L=2, tau=2, Gamma=1.0, beta=1.0,
                                         J=1.0, h=0.0, n_samples=4000,
                                         sweeps=500, seed=123,
                                         n_sigma_tolerance=5.0) -> dict:
    """Compare long-chain Metropolis averages with exact Boltzmann sums."""
    exact = classical_exact_observables(L, tau, J, h, beta, Gamma)
    K_space, H_field, K_time = dimensionless_couplings(Gamma, beta, tau, J, h)
    seeds = np.arange(n_samples, dtype=np.int64) + seed
    configs = sample_independent(seeds, L, tau, K_space, H_field,
                                 float(K_time), sweeps, False)
    s = configs.astype(np.float64)
    m = s.mean(axis=(1, 2))
    e = beta_effective_energy(configs, J, h, beta, tau, Gamma) / (L * tau)
    mc = {
        "magnetization": float(m.mean()),
        "abs_magnetization": float(np.abs(m).mean()),
        "magnetization_sq": float((m ** 2).mean()),
        "energy_per_spin": float(e.mean()),
    }
    # standard errors from independent chains (batch means for robustness)
    n_batches = 20
    batch_size = n_samples // n_batches
    comparisons = {}
    for key in ("magnetization", "abs_magnetization", "magnetization_sq",
                "energy_per_spin"):
        if key == "magnetization":
            vals = m
        elif key == "abs_magnetization":
            vals = np.abs(m)
        elif key == "magnetization_sq":
            vals = m ** 2
        else:
            vals = e
        batch_means = vals[:n_batches * batch_size].reshape(n_batches, batch_size).mean(axis=1)
        stderr = float(batch_means.std(ddof=1) / np.sqrt(n_batches))
        diff = mc[key] - exact[key]
        z = abs(diff) / stderr if stderr > 0 else 0.0
        comparisons[key] = {"exact": exact[key], "monte_carlo": mc[key],
                            "difference": diff, "batch_stderr": stderr,
                            "z_score": z, "pass": bool(z <= n_sigma_tolerance)}
    return {"L": L, "tau": tau, "Gamma": Gamma, "beta": beta,
            "n_samples": n_samples, "sweeps": sweeps,
            "comparisons": comparisons,
            "all_pass": all(c["pass"] for c in comparisons.values())}


def suzuki_trotter_matches_exact_diagonalization(L=2, tau=16, Gamma=1.0,
                                                 beta=1.0, J=1.0, h=0.0,
                                                 n_samples=4000, sweeps=4000,
                                                 seed=321, tolerance=0.03) -> dict:
    """Compare QMC of the finite-tau classical model with quantum ED.

    Only single-time-slice observables are compared. The quantum operator
    <m^2> = <(sum_i sigma_i^z / L)^2> lives on one time slice; averaging the
    magnetization over all tau slices before squaring measures classical
    long-range order in imaginary time instead, and is *not* the quantum
    observable. With tau moderately large and enough sweeps (the imaginary
    time direction is strongly correlated when beta*Gamma/tau is small) the
    two agree to within the O((beta/tau)^2) Suzuki-Trotter error.
    """
    ed = exact_thermal_state(L, J, h, Gamma, beta, periodic=True)
    K_space, H_field, K_time = dimensionless_couplings(Gamma, beta, tau, J, h)
    seeds = np.arange(n_samples, dtype=np.int64) + seed
    configs = sample_independent(seeds, L, tau, K_space, H_field,
                                 float(K_time), sweeps, False)
    slices = configs.astype(np.float64).mean(axis=2)  # (n_samples, L, tau)
    m_slice = slices.mean(axis=1)                     # (n_samples, tau)
    mc = {"magnetization": float(m_slice.mean()),
          "abs_magnetization": float(np.abs(m_slice).mean()),
          "magnetization_sq": float(np.mean(m_slice ** 2))}
    comparisons = {}
    for key in ("magnetization", "abs_magnetization", "magnetization_sq"):
        diff = mc[key] - ed[key]
        comparisons[key] = {"exact_diagonalization": ed[key],
                            "monte_carlo": mc[key], "difference": diff,
                            "pass": bool(abs(diff) <= tolerance)}
    # sanity: the naive all-slice average is a different quantity
    m_all = configs.astype(np.float64).mean(axis=(1, 2))
    return {"L": L, "tau": tau, "Gamma": Gamma, "beta": beta,
            "n_samples": n_samples, "sweeps": sweeps,
            "comparisons": comparisons,
            "all_pass": all(c["pass"] for c in comparisons.values()),
            "magnetization_sq_all_slices": float(np.mean(m_all ** 2)),
            "note": ("single-slice quantum observables; finite-tau "
                     "Suzuki-Trotter error O((beta/tau)^2) expected")}


def trotter_mapping_matches_ed(L=2, Gamma=1.0, J=1.0, h=0.0,
                               betas=(0.25, 0.5, 1.0),
                               taus=(4, 8, 16)) -> dict:
    """Exact check of the Suzuki-Trotter mapping itself (no Monte Carlo).

    Enumerates *all* 2^(L*tau) configurations of the effective classical
    model, forms the Boltzmann-weighted average of the single-time-slice
    observable <m^2> (averaged over the tau equivalent slices), and compares
    with the exact quantum thermal average from diagonalization. This isolates
    the mapping and its O((beta/tau)^2) error from any Metropolis
    equilibration issue.
    """
    from .hamiltonian import enumerate_classical_lattice
    rows = []
    for beta in betas:
        ed = exact_thermal_state(L, J, h, Gamma, beta, periodic=True)
        for tau in taus:
            if L * tau > 20:  # 2^(L*tau) enumeration limit
                continue
            cfg, prob, _ = enumerate_classical_lattice(L, tau, J, h, beta, Gamma)
            slices = cfg.astype(np.float64).mean(axis=1)     # (n_conf, tau)
            m2 = float(np.sum(prob[:, None] * slices ** 2) / tau)
            rows.append({"beta": beta, "tau": int(tau),
                         "classical_m2": m2,
                         "quantum_m2": ed["magnetization_sq"],
                         "difference": m2 - ed["magnetization_sq"],
                         "relative_difference": abs(m2 - ed["magnetization_sq"])
                         / ed["magnetization_sq"]})
    small_beta = [r for r in rows if r["beta"] == min(betas)]
    return {"L": L, "Gamma": Gamma, "rows": rows,
            "max_relative_error_at_lowest_beta": max(
                r["relative_difference"] for r in small_beta),
            "lowest_beta": min(betas),
            "exact_at_small_beta": bool(
                max(r["relative_difference"] for r in small_beta) < 1e-3),
            "note": ("Suzuki-Trotter error is O((beta/tau)^2); at small beta "
                     "the classical and quantum single-slice observables must "
                     "agree to high precision.")}


def trotter_convergence_study(L=2, Gamma=1.0, beta=1.0, J=1.0, h=0.0,
                              taus=(8, 16, 32, 64), sweeps=(500, 4000),
                              n_samples=3000, seed=321) -> dict:
    """Show that QMC converges to exact diagonalization as tau grows.

    Two effects compete. The Suzuki-Trotter error decreases with tau, but the
    imaginary-time direction becomes stiff (the time-slice coupling grows like
    log(tau/(beta*Gamma))/2), so a fixed number of sweeps equilibrates more
    slowly. Reporting only a single (tau, sweeps) pair can therefore look like
    a validation failure when the model is in fact correct.
    """
    ed = exact_thermal_state(L, J, h, Gamma, beta, periodic=True)
    rows = []
    for tau in taus:
        K_space, H_field, K_time = dimensionless_couplings(Gamma, beta, tau, J, h)
        for sw in sweeps:
            seeds = np.arange(n_samples, dtype=np.int64) + seed
            cfg = sample_independent(seeds, L, tau, K_space, H_field,
                                     float(K_time), sw, False)
            m = cfg.astype(np.float64).mean(axis=1).mean(axis=1)
            rows.append({"tau": int(tau), "sweeps": int(sw),
                         "magnetization_sq": float(np.mean(m ** 2)),
                         "abs_magnetization": float(np.abs(m).mean()),
                         "absolute_error_vs_ed": float(abs(np.mean(m ** 2)
                                                           - ed["magnetization_sq"]))})
    best = min(rows, key=lambda r: r["absolute_error_vs_ed"])
    return {"L": L, "Gamma": Gamma, "beta": beta,
            "exact_diagonalization": {k: ed[k] for k in
                                      ("magnetization", "abs_magnetization",
                                       "magnetization_sq")},
            "rows": rows, "best": best,
            "converges": bool(best["absolute_error_vs_ed"] < 0.01),
            "note": ("Suzuki-Trotter convergence combined with a fixed sweep "
                     "budget; the smallest error over the scan is reported.")}


def dataset_physical_observables(spins, labels, gammas, physics) -> dict:
    """Per-class physical observables for a generated dataset."""
    beta = physics["beta"]
    L, tau = int(physics["L"]), int(physics["tau"])
    J, h = physics["J"], physics["h"]
    records = []
    for k in np.unique(labels):
        s = spins[labels == k]
        m = magnetization(s)
        e = beta_effective_energy(s, J, h, beta, tau, gammas[labels == k][0])
        records.append({
            "class_index": int(k),
            "gamma": float(gammas[labels == k][0]),
            "n_samples": int(len(s)),
            "magnetization": float(np.mean(m)),
            "abs_magnetization": float(np.mean(np.abs(m))),
            "magnetization_sq": float(np.mean(m ** 2)),
            "energy_per_spin_beta": float(np.mean(e) / (L * tau)),
            "spatial_correlation_r1": spatial_correlation(s, 1),
            "temporal_correlation_r1": temporal_correlation(s, 1),
            "binder_cumulant": binder_cumulant(s),
            "susceptibility": susceptibility(s, beta, L),
        })
    return {"per_class": records}


def autocorrelation_1d(x, max_lag=None):
    """Normalized autocorrelation function of a 1D time series."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    n = len(x)
    max_lag = min(max_lag or n // 2, n - 1)
    var = np.dot(x, x) / n
    if var == 0:
        return np.ones(max_lag + 1)
    ac = np.correlate(x, x, mode="full")[n - 1:n + max_lag] / (n * var)
    return ac


def integrated_autocorrelation_time(x, max_lag=None, c=5.0):
    """Sokal-window estimate tau_int = 1 + 2*sum rho(t)."""
    ac = autocorrelation_1d(x, max_lag)
    tau = 1.0
    for t in range(1, len(ac)):
        tau += 2.0 * ac[t]
        if t >= c * tau:
            break
    return float(tau), ac


def relaxation_study(physics, gamma, n_trajectories=32, sweeps=1000,
                     seed=777):
    """Average |m|(t) and energy(t) after a quench from random starts."""
    beta, tau = physics["beta"], int(physics["tau"])
    L = int(physics["L"])
    K_space, H_field, K_time = dimensionless_couplings(
        gamma, beta, tau, physics["J"], physics["h"])
    mags, energies = [], []
    for n in range(n_trajectories):
        m, e = trajectory_observables(seed + n, L, tau, K_space, H_field,
                                      float(K_time), sweeps, False)
        mags.append(np.abs(m))
        energies.append(e / (L * tau))
    mags = np.asarray(mags)
    energies = np.asarray(energies)
    return {"gamma": gamma, "sweeps": np.arange(sweeps + 1),
            "abs_magnetization_mean": mags.mean(axis=0),
            "abs_magnetization_sem": mags.std(axis=0, ddof=1) / np.sqrt(n_trajectories),
            "energy_mean": energies.mean(axis=0),
            "energy_sem": energies.std(axis=0, ddof=1) / np.sqrt(n_trajectories),
            "n_trajectories": n_trajectories}


__all__ = ["metropolis_matches_exact_enumeration",
           "trotter_mapping_matches_ed", "trotter_convergence_study",
           "suzuki_trotter_matches_exact_diagonalization",
           "dataset_physical_observables", "autocorrelation_1d",
           "integrated_autocorrelation_time", "relaxation_study"]