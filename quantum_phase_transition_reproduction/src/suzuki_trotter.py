"""Suzuki–Trotter couplings for the 1D transverse-field Ising model.

The quantum partition function is mapped onto an anisotropic classical
Ising model on an L x tau lattice (Eqs. 4-5 of the paper):

    beta * H_eff = -K_space * sum s[i,t] s[i+1,t]
                   - H_field * sum s[i,t]
                   - K_time  * sum s[i,t] s[i,t+1]

with

    K_space = beta * J / tau
    H_field = beta * h / tau
    K_time  = beta * gamma = -0.5 * log(tanh(beta*Gamma/tau)).

Working with these dimensionless couplings makes the Metropolis weight
exp(-Delta(beta H_eff)) explicit and avoids multiplying by beta twice.
"""
from __future__ import annotations

import numpy as np


def log_tanh(x):
    """Numerically stable log(tanh(x)) for real x > 0."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    small = x < 1.0e-3
    large = x > 20.0
    mid = ~(small | large)
    # tanh(x) = x * (1 - x^2/3 + 2 x^4/15 - ...)
    xs = x[small]
    out[small] = np.log(xs) + np.log1p(-xs**2 / 3.0 + 2.0 * xs**4 / 15.0)
    out[mid] = np.log(np.tanh(x[mid]))
    # tanh(x) = (1-exp(-2x))/(1+exp(-2x)); avoids tanh rounding to 1.
    e = np.exp(-2.0 * x[large])
    out[large] = np.log1p(-2.0 * e / (1.0 + e))
    return out


def gamma_st(Gamma, beta: float, tau: int):
    """Imaginary-time coupling gamma of Eq. (5), in units of energy."""
    x = beta * np.asarray(Gamma, dtype=np.float64) / float(tau)
    return -log_tanh(x) / (2.0 * beta)


def dimensionless_couplings(Gamma, beta: float, tau: int, J: float = 1.0,
                            h: float = 0.0):
    """Return (K_space, H_field, K_time) = (beta*J/tau, beta*h/tau, beta*gamma)."""
    K_space = beta * J / float(tau)
    H_field = beta * h / float(tau)
    K_time = -0.5 * log_tanh(beta * np.asarray(Gamma, dtype=np.float64) / float(tau))
    return K_space, H_field, K_time


def effective_energy(spins, J: float, h: float, beta: float, tau: int, Gamma):
    """Dimensionful effective Hamiltonian H_eff of Eq. (5).

    Parameters
    ----------
    spins : (..., L, tau) array with entries +/-1
    """
    s = np.asarray(spins, dtype=np.float64)
    L = s.shape[-2]
    tau_axis = s.shape[-1]
    if tau_axis != tau:
        raise ValueError(f"last axis ({tau_axis}) must equal tau ({tau})")
    gamma = gamma_st(Gamma, beta, tau)
    space = np.sum(s * np.roll(s, -1, axis=-2), axis=(-2, -1))
    time = np.sum(s * np.roll(s, -1, axis=-1), axis=(-2, -1))
    field = np.sum(s, axis=(-2, -1))
    return -(J / tau) * space - (h / tau) * field - gamma * time


def beta_effective_energy(spins, J: float, h: float, beta: float, tau: int, Gamma):
    """Dimensionless beta*H_eff, the quantity entering Boltzmann weights."""
    return beta * effective_energy(spins, J, h, beta, tau, Gamma)


def local_delta_beta_energy(spins, i: int, t: int, J: float, h: float,
                            beta: float, tau: int, Gamma) -> float:
    """Exact change of beta*H_eff when spin (i,t) is flipped."""
    s = np.asarray(spins)
    L = s.shape[-2]
    K_space, H_field, K_time = dimensionless_couplings(Gamma, beta, tau, J, h)
    ns = s[i - 1, t] + s[(i + 1) % L, t]
    nt = s[i, t - 1] + s[i, (t + 1) % tau]
    return float(2.0 * s[i, t] * (K_space * ns + H_field + K_time * nt))


def anisotropic_critical_condition(K_space: float, K_time: float) -> float:
    """Onsager anisotropy combination sinh(2Kx)sinh(2Ky) - 1.

    Zero marks the critical manifold of the anisotropic square-lattice
    Ising model (thermodynamic limit).
    """
    return float(np.sinh(2.0 * K_space) * np.sinh(2.0 * K_time) - 1.0)


def finite_trotter_critical_gamma(J: float, beta: float, tau: int) -> float:
    """Critical Gamma of the finite-(beta,tau) anisotropic classical model.

    Solves sinh(2*beta*J/tau) * sinh(2*K_time(Gamma)) = 1, i.e. the
    Onsager condition for the effective 2D classical lattice. This is an
    independent finite-Trotter estimate, not the zero-temperature quantum
    value Gamma_c = J.
    """
    from scipy.optimize import brentq

    K_space = beta * J / float(tau)
    target = 1.0 / np.sinh(2.0 * K_space)
    K_time_c = 0.5 * np.arcsinh(target)

    def f(Gamma):
        return float(dimensionless_couplings(Gamma, beta, tau, J, 0.0)[2]) - K_time_c

    lo, hi = 1.0e-8, max(10.0, J * 5.0)
    if f(lo) * f(hi) > 0:
        return float("nan")
    return brentq(f, lo, hi, xtol=1e-14)