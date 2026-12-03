"""Quantum Hamiltonian, exact diagonalization and the Suzuki-Trotter mapping."""
import numpy as np
import pytest

from src.hamiltonian import (binder_cumulant, classical_exact_observables,
                             enumerate_classical_lattice, exact_thermal_state,
                             spatial_correlation, susceptibility,
                             temporal_correlation, tfim_hamiltonian)
from src.validation import trotter_mapping_matches_ed


def test_hamiltonian_is_hermitian_and_real_symmetric():
    H = tfim_hamiltonian(4, J=1.0, h=0.0, Gamma=0.7, periodic=True)
    assert np.allclose(H, H.conj().T)
    assert np.allclose(H.imag, 0.0)


def test_hamiltonian_spectrum_matches_analytic_two_site_limit():
    """For L=1, H = -Gamma sigma^x and the gap is 2*Gamma."""
    for Gamma in (0.3, 1.0, 2.5):
        H = tfim_hamiltonian(1, J=0.0, h=0.0, Gamma=Gamma, periodic=True)
        e = np.linalg.eigvalsh(H)
        assert np.isclose(e[1] - e[0], 2 * Gamma)


def test_classical_limit_gamma_zero_is_ferromagnetic():
    """Without a transverse field the ground state is the GHZ doublet."""
    H = tfim_hamiltonian(6, J=1.0, h=0.0, Gamma=0.0, periodic=True)
    e = np.linalg.eigvalsh(H)
    assert np.isclose(e[0], -6.0)          # -J*L for the aligned state
    assert np.isclose(e[1], -6.0)          # two-fold degenerate


def test_longitudinal_field_splits_ghz_degeneracy():
    H = tfim_hamiltonian(4, J=1.0, h=-0.001, Gamma=0.0, periodic=True)
    e = np.linalg.eigvalsh(H)
    assert not np.isclose(e[0], e[1])
    assert e[1] - e[0] > 0


def test_high_temperature_magnetization_vanishes():
    ed = exact_thermal_state(4, 1.0, 0.0, 1.0, beta=1e-6)
    assert abs(ed["magnetization"]) < 1e-9
    assert abs(ed["abs_magnetization"] - 0.375) < 1e-6  # E|m| for random spins


def test_zero_temperature_energy_per_spin_approaches_minus_one():
    ed = exact_thermal_state(6, 1.0, 0.0, 0.5, beta=200.0)
    assert ed["ground_state_energy_per_spin"] < -1.0
    # at beta=200 the thermal average is within a few 1e-4 of the ground state
    assert abs(ed["energy_per_spin"] - ed["ground_state_energy_per_spin"]) < 1e-3
    assert np.isfinite(ed["log_partition_function"])


@pytest.mark.slow
def test_suzuki_trotter_mapping_matches_exact_diagonalization():
    """The classical Boltzmann average must reproduce quantum ED at small beta."""
    res = trotter_mapping_matches_ed(L=2, Gamma=1.0, betas=(0.25,),
                                     taus=(4, 8))
    assert res["exact_at_small_beta"], res["rows"]


@pytest.mark.slow
def test_trotter_error_decreases_with_tau():
    res = trotter_mapping_matches_ed(L=2, Gamma=1.0, betas=(0.5,),
                                     taus=(4, 8, 10))
    errs = [r["relative_difference"] for r in res["rows"]]
    assert errs[0] > errs[1] > errs[2], errs
    # error scales like (beta/tau)^2
    assert np.isclose(errs[0] / errs[1], (8 / 4) ** 2, rtol=0.5)


def test_exact_enumeration_probabilities_normalized():
    cfg, prob, energies = enumerate_classical_lattice(2, 2, 1.0, 0.0, 1.0, 1.0)
    assert len(cfg) == 16
    assert np.isclose(prob.sum(), 1.0)
    # Boltzmann weights consistent with the energies
    w = np.exp(-(energies - energies.min()))
    assert np.allclose(prob, w / w.sum())


def test_observables_on_known_configurations():
    up = np.ones((3, 4, 5))
    assert np.isclose(spatial_correlation(up), 1.0)
    assert np.isclose(temporal_correlation(up), 1.0)
    staggered = np.ones((1, 4, 5))
    staggered[0, ::2] = -1
    assert spatial_correlation(staggered) < 0
    assert np.isclose(binder_cumulant(up), 1.0 - 1.0 / 3.0)


def test_abs_magnetization_is_operator_average_not_absolute_mean():
    """<|m|> must exceed |<m>| whenever the distribution is symmetric."""
    ed = exact_thermal_state(3, 1.0, 0.0, 0.8, beta=0.5)
    assert ed["abs_magnetization"] > abs(ed["magnetization"])
