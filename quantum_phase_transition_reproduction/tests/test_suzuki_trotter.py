import numpy as np
import pytest

from src.suzuki_trotter import (log_tanh, gamma_st, dimensionless_couplings,
                                finite_trotter_critical_gamma)


def test_gamma_matches_direct_formula():
    for Gamma in (0.01, 0.5, 1.0, 1.99):
        beta, tau = 50.0, 40
        expected = -np.log(np.tanh(beta * Gamma / tau)) / (2 * beta)
        assert np.isclose(gamma_st(Gamma, beta, tau), expected, rtol=1e-12)


def test_dimensionless_couplings_no_double_beta():
    beta, tau, J, h = 50.0, 40, 1.0, -0.001
    Gamma = 1.0
    Ks, H, Kt = dimensionless_couplings(Gamma, beta, tau, J, h)
    assert np.isclose(Ks, beta * J / tau)
    assert np.isclose(H, beta * h / tau)
    assert np.isclose(Kt, beta * gamma_st(Gamma, beta, tau))
    # beta*gamma must equal -0.5 log(tanh(beta*Gamma/tau))
    assert np.isclose(Kt, -0.5 * np.log(np.tanh(beta * Gamma / tau)))


def test_log_tanh_stable_extremes():
    x = np.array([1e-12, 1e-6, 1e-3, 1.0, 20.0, 100.0, 1e4])
    vals = log_tanh(x)
    assert np.all(np.isfinite(vals))
    assert np.all(vals <= 0)
    assert np.isclose(vals[0], np.log(1e-12), rtol=1e-10)
    assert np.isclose(vals[-1], 0.0, atol=1e-300)


def test_gamma_limits():
    beta, tau = 50.0, 40
    # gamma ~ log(tau/(beta*Gamma))/(2*beta) for small Gamma
    assert np.isclose(gamma_st(1e-8, beta, tau),
                      np.log(tau / (beta * 1e-8)) / (2 * beta), rtol=1e-8)
    assert gamma_st(1e-8, beta, tau) > gamma_st(1.0, beta, tau)
    assert gamma_st(1e4, beta, tau) < 1e-6  # weak imaginary-time coupling


def test_finite_trotter_critical_gamma_near_one():
    gc = finite_trotter_critical_gamma(J=1.0, beta=50.0, tau=40)
    # Independent Onsager condition for the anisotropic classical lattice.
    assert 0.95 < gc < 1.05
    # Larger tau should approach the zero-temperature quantum value 1.
    gc_large = finite_trotter_critical_gamma(J=1.0, beta=50.0, tau=200)
    assert abs(gc_large - 1.0) < abs(gc - 1.0) + 1e-12