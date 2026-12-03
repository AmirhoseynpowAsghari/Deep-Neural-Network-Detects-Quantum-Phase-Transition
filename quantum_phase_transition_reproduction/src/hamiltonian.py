"""Hamiltonian definitions and exact reference calculations.

Quantum model (Eqs. 1-3):
    H = -J sum_i sigma^z_i sigma^z_{i+1} - h sum_i sigma^z_i
        - Gamma sum_i sigma^x_i.

Classical effective model (Eq. 5) on an L x tau periodic lattice:
    H_eff = -(J/tau) sum_{i,t} s_{i,t} s_{i+1,t}
            -(h/tau) sum_{i,t} s_{i,t}
            -gamma sum_{i,t} s_{i,t} s_{i,t+1}.
"""
from __future__ import annotations

import itertools
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .suzuki_trotter import (dimensionless_couplings, effective_energy,
                             beta_effective_energy, local_delta_beta_energy)

PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
PAULI_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
IDENTITY = np.eye(2, dtype=np.complex128)


def _kron_list(ops):
    out = np.array([[1.0 + 0.0j]])
    for op in ops:
        out = np.kron(out, op)
    return out


def tfim_hamiltonian(L: int, J: float = 1.0, h: float = 0.0,
                     Gamma: float = 1.0, periodic: bool = True) -> np.ndarray:
    """Dense exact Hamiltonian of the transverse-field Ising chain."""
    if L > 14:
        raise ValueError("Dense ED is intended for L <= 14")
    dim = 2 ** L
    H = np.zeros((dim, dim), dtype=np.complex128)
    # diagonal sigma^z sigma^z and sigma^z terms
    for state in range(dim):
        bits = [(state >> (L - 1 - i)) & 1 for i in range(L)]
        sz = [1.0 if b == 0 else -1.0 for b in bits]
        e = 0.0
        for i in range(L - 1):
            e -= J * sz[i] * sz[i + 1]
        if periodic:
            e -= J * sz[-1] * sz[0]
        e -= h * sum(sz)
        H[state, state] += e
    # off-diagonal sigma^x term
    for i in range(L):
        for state in range(dim):
            flipped = state ^ (1 << (L - 1 - i))
            H[flipped, state] += -Gamma
    return H


def exact_thermal_state(L: int, J: float, h: float, Gamma: float, beta: float,
                        periodic: bool = True):
    """Exact thermal density-matrix observables for small chains."""
    H = tfim_hamiltonian(L, J, h, Gamma, periodic)
    evals, evecs = np.linalg.eigh(H)
    weights = np.exp(-beta * (evals - evals.min()))
    Z = weights.sum()
    probs = weights / Z
    # diagonal observables in the sigma^z product basis
    dim = 2 ** L
    sz_diag = np.zeros((L, dim))
    for state in range(dim):
        for i in range(L):
            bit = (state >> (L - 1 - i)) & 1
            sz_diag[i, state] = 1.0 if bit == 0 else -1.0
    mag = np.zeros(dim)
    for state in range(dim):
        mag[state] = sz_diag[:, state].mean()
    energy_diag = np.zeros(dim)
    for state in range(dim):
        e = 0.0
        for i in range(L - 1):
            e -= J * sz_diag[i, state] * sz_diag[i + 1, state]
        if periodic:
            e -= J * sz_diag[-1, state] * sz_diag[0, state]
        e -= h * sz_diag[:, state].sum()
        energy_diag[state] = e
    # rotate diagonal observables into eigenbasis
    def thermal_expectation(diag):
        op_eig = evecs.conj().T @ (diag[:, None] * evecs)
        return float(np.sum(probs * np.diag(op_eig).real))

    m = thermal_expectation(mag)
    m2 = thermal_expectation(mag ** 2)
    # <|m|> is the thermal average of the operator |m|, not |<m>|
    m_abs = thermal_expectation(np.abs(mag))
    e_z = thermal_expectation(energy_diag)
    # full energy includes transverse part
    e_full = float(np.sum(probs * evals))
    return {
        "magnetization": m,
        "abs_magnetization": m_abs,
        "magnetization_sq": m2,
        "energy_z_per_spin": e_z / L,
        "energy_per_spin": e_full / L,
        # Z up to the numerically harmless factor exp(-beta*E_min) that was
        # divided out above (kept finite for large beta)
        "log_partition_function": float(np.log(Z) - beta * evals.min()),
        "ground_state_energy_per_spin": float(evals.min() / L),
    }


def enumerate_classical_lattice(L: int, tau: int, J: float, h: float,
                                beta: float, Gamma: float):
    """Exact Boltzmann distribution of the effective classical lattice.

    Feasible for L*tau <= ~20. Returns configurations, probabilities and
    the dimensionless energies beta*H_eff.
    """
    n = L * tau
    if n > 22:
        raise ValueError("Exact enumeration is intended for L*tau <= 22")
    configs = np.array(list(itertools.product([-1, 1], repeat=n)),
                       dtype=np.int8).reshape(-1, L, tau)
    energies = beta_effective_energy(configs, J, h, beta, tau, Gamma)
    weights = np.exp(-(energies - energies.min()))
    probs = weights / weights.sum()
    return configs, probs, energies


def classical_exact_observables(L: int, tau: int, J: float, h: float,
                                beta: float, Gamma: float):
    """Exact thermal averages for the effective classical model."""
    configs, probs, energies = enumerate_classical_lattice(
        L, tau, J, h, beta, Gamma)
    s = configs.astype(np.float64)
    mag = s.mean(axis=(1, 2))
    abs_mag = np.abs(mag)
    energy_per_spin = energies / (L * tau)
    return {
        "magnetization": float(np.sum(probs * mag)),
        "abs_magnetization": float(np.sum(probs * abs_mag)),
        "magnetization_sq": float(np.sum(probs * mag ** 2)),
        "energy_per_spin": float(np.sum(probs * energy_per_spin)),
        "n_configurations": len(configs),
    }


def magnetization(spins):
    """Mean sigma^z per configuration; spins shape (..., L, tau)."""
    return np.asarray(spins, dtype=np.float64).mean(axis=(-2, -1))


def spatial_correlation(spins, r: int = 1):
    """<s_{i,t} s_{i+r,t}> averaged over i, t and configurations."""
    s = np.asarray(spins, dtype=np.float64)
    return float(np.mean(s * np.roll(s, -r, axis=-2)))


def temporal_correlation(spins, r: int = 1):
    """<s_{i,t} s_{i,t+r}> averaged over i, t and configurations."""
    s = np.asarray(spins, dtype=np.float64)
    return float(np.mean(s * np.roll(s, -r, axis=-1)))


def binder_cumulant(spins):
    """Binder cumulant U = 1 - <m^4>/(3 <m^2>^2) of the z-magnetization."""
    m = magnetization(spins)
    m2 = np.mean(m ** 2)
    m4 = np.mean(m ** 4)
    if m2 == 0:
        return 0.0
    return float(1.0 - m4 / (3.0 * m2 ** 2))


def susceptibility(spins, beta: float, L: int):
    """Zero-field-like susceptibility chi = beta*L*(<m^2>-<|m|>^2)."""
    m = magnetization(spins)
    return float(beta * L * (np.mean(m ** 2) - np.mean(np.abs(m)) ** 2))


__all__ = [
    "PAULI_X", "PAULI_Z", "tfim_hamiltonian", "exact_thermal_state",
    "enumerate_classical_lattice", "classical_exact_observables",
    "effective_energy", "beta_effective_energy",
    "local_delta_beta_energy", "magnetization", "spatial_correlation",
    "temporal_correlation", "binder_cumulant", "susceptibility",
]