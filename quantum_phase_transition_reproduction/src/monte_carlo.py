"""Metropolis Quantum Monte Carlo on the Suzuki–Trotter effective lattice.

Protocol (baseline, [inferred from paper]):
  * one Monte Carlo step (MCS) = L*tau random single-spin update attempts
    (one lattice sweep) [assumption];
  * for every transverse-field class, 100 independent infinite-temperature
    random starts are propagated for 100 MCS and the final configuration is
    recorded [paper: "100 MCS for each sample", "starting from the random
    initial configurations"];
  * no thermalization/burn-in configurations are discarded [paper];
  * the Gamma schedule descends from 1.99 to 0.01 [paper].

Alternative protocols (inherited trajectories, checkerboard updates,
snapshot recording) are implemented for controlled sensitivity experiments.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from .suzuki_trotter import dimensionless_couplings

try:  # pragma: no cover - numba always present in the target environment
    from numba import set_num_threads
except ImportError:  # pragma: no cover
    set_num_threads = None


@njit(cache=True, inline="always")
def _mix64(z):
    """splitmix64 finalizer: strong avalanche mixing in all bit positions."""
    z = (z ^ (z >> np.int64(30))) * np.int64(-4658895280553007687)
    z = (z ^ (z >> np.int64(27))) * np.int64(-7723592293110705685)
    return z ^ (z >> np.int64(31))


@njit(cache=True, inline="always")
def _xs_next(state):
    """splitmix64 stream; returns a non-negative 63-bit integer.

    splitmix64 is used (rather than a raw xorshift64*) because low/high bits
    extracted from a poorly mixed generator bias the Metropolis site choice
    and the acceptance test. The exact-enumeration test in
    tests/test_monte_carlo.py pins this down.
    """
    state[0] = state[0] + np.int64(-7046029254386353131)
    return _mix64(state[0]) & np.int64(0x7FFFFFFFFFFFFFFF)


@njit(cache=True, inline="always")
def _uniform(state):
    """Uniform double in [0,1) built from the top 53 bits."""
    return (_xs_next(state) >> np.int64(10)) * (1.0 / 9007199254740992.0)


@njit(cache=True)
def _acceptance_table(K_space, H_field, K_time):
    """exp(-Delta beta E) for the 18 distinct local environments."""
    tab = np.ones((2, 3, 3), dtype=np.float64)
    for si in range(2):
        s = 1 if si == 0 else -1
        for a in range(3):
            ns = 2 * a - 2
            for b in range(3):
                nt = 2 * b - 2
                dE = 2.0 * s * (K_space * ns + H_field + K_time * nt)
                if dE > 0.0:
                    tab[si, a, b] = np.exp(-dE)
    return tab


@njit(cache=True)
def _random_configuration(state, L, tau):
    s = np.empty((L, tau), dtype=np.int8)
    for i in range(L):
        for t in range(tau):
            s[i, t] = 1 if _uniform(state) < 0.5 else -1
    return s


@njit(cache=True)
def _sweep_random_sites(s, state, tab, L, tau):
    """One sweep = L*tau random-site Metropolis attempts."""
    n_attempts = L * tau
    for _ in range(n_attempts):
        i = _xs_next(state) % L
        t = _xs_next(state) % tau
        ip = i + 1
        if ip == L:
            ip = 0
        im = i - 1
        if im < 0:
            im = L - 1
        tp = t + 1
        if tp == tau:
            tp = 0
        tm = t - 1
        if tm < 0:
            tm = tau - 1
        sv = s[i, t]
        ns = s[im, t] + s[ip, t]
        nt = s[i, tm] + s[i, tp]
        si = 0 if sv == 1 else 1
        p = tab[si, (ns + 2) // 2, (nt + 2) // 2]
        if p >= 1.0:
            s[i, t] = -sv
        else:
            u = _uniform(state)
            if u < p:
                s[i, t] = -sv
    return s


@njit(cache=True)
def _sweep_checkerboard(s, state, tab, L, tau):
    """Two half-sweeps; valid because the periodic square lattice is bipartite.

    L and tau must be even for a periodic bipartite lattice.
    """
    for parity in range(2):
        for i in range(L):
            for t in range(tau):
                if (i + t) % 2 != parity:
                    continue
                ip = i + 1
                if ip == L:
                    ip = 0
                im = i - 1
                if im < 0:
                    im = L - 1
                tp = t + 1
                if tp == tau:
                    tp = 0
                tm = t - 1
                if tm < 0:
                    tm = tau - 1
                sv = s[i, t]
                ns = s[im, t] + s[ip, t]
                nt = s[i, tm] + s[i, tp]
                si = 0 if sv == 1 else 1
                p = tab[si, (ns + 2) // 2, (nt + 2) // 2]
                if p >= 1.0:
                    s[i, t] = -sv
                else:
                    u = _uniform(state)
                    if u < p:
                        s[i, t] = -sv
    return s


@njit(cache=True)
def _sample_one(seed, L, tau, K_space, H_field, K_time, sweeps, init,
                checkerboard):
    state = np.array([np.int64(seed) | np.int64(1)], dtype=np.int64)
    if init.shape[0] == 0:
        s = _random_configuration(state, L, tau)
    else:
        s = init.copy()
    tab = _acceptance_table(K_space, H_field, K_time)
    for _ in range(sweeps):
        if checkerboard:
            s = _sweep_checkerboard(s, state, tab, L, tau)
        else:
            s = _sweep_random_sites(s, state, tab, L, tau)
    return s


@njit(cache=True, parallel=True)
def sample_independent(seeds, L, tau, K_space, H_field, K_time, sweeps,
                       checkerboard=False):
    """Generate independent samples, one per seed, from random starts."""
    n = len(seeds)
    out = np.empty((n, L, tau), dtype=np.int8)
    empty = np.zeros((0, 0), dtype=np.int8)
    for k in prange(n):
        out[k] = _sample_one(seeds[k], L, tau, K_space, H_field, K_time,
                             sweeps, empty, checkerboard)
    return out


@njit(cache=True, parallel=True)
def sample_from_initial(seeds, initial_configs, K_space, H_field, K_time,
                        sweeps, checkerboard=False):
    """Propagate supplied initial configurations (used by inherited protocol)."""
    n = len(seeds)
    L, tau = initial_configs.shape[1], initial_configs.shape[2]
    out = np.empty((n, L, tau), dtype=np.int8)
    for k in prange(n):
        out[k] = _sample_one(seeds[k], L, tau, K_space, H_field, K_time,
                             sweeps, initial_configs[k], checkerboard)
    return out


@njit(cache=True)
def trajectory_observables(seed, L, tau, K_space, H_field, K_time, sweeps,
                           checkerboard=False):
    """Record magnetization and dimensionless energy after every sweep."""
    state = np.array([np.int64(seed) | np.int64(1)], dtype=np.int64)
    s = _random_configuration(state, L, tau)
    tab = _acceptance_table(K_space, H_field, K_time)
    mags = np.empty(sweeps + 1, dtype=np.float64)
    energies = np.empty(sweeps + 1, dtype=np.float64)
    mags[0] = np.mean(s)
    energies[0] = _dimensionless_energy(s, K_space, H_field, K_time)
    for sw in range(sweeps):
        if checkerboard:
            s = _sweep_checkerboard(s, state, tab, L, tau)
        else:
            s = _sweep_random_sites(s, state, tab, L, tau)
        mags[sw + 1] = np.mean(s)
        energies[sw + 1] = _dimensionless_energy(s, K_space, H_field, K_time)
    return mags, energies


@njit(cache=True)
def _dimensionless_energy(s, K_space, H_field, K_time):
    L, tau = s.shape
    space = 0.0
    time = 0.0
    field = 0.0
    for i in range(L):
        ip = i + 1
        if ip == L:
            ip = 0
        for t in range(tau):
            tp = t + 1
            if tp == tau:
                tp = 0
            space += s[i, t] * s[ip, t]
            time += s[i, t] * s[i, tp]
            field += s[i, t]
    return -K_space * space - H_field * field - K_time * time


@njit(cache=True)
def trajectory_snapshots(seed, L, tau, K_space, H_field, K_time,
                         snapshot_steps, checkerboard=False):
    """Save configurations at the requested sweep numbers."""
    state = np.array([np.int64(seed) | np.int64(1)], dtype=np.int64)
    s = _random_configuration(state, L, tau)
    tab = _acceptance_table(K_space, H_field, K_time)
    snaps = np.empty((len(snapshot_steps), L, tau), dtype=np.int8)
    wanted = set(snapshot_steps)
    max_step = max(snapshot_steps)
    idx = 0
    if 0 in wanted:
        snaps[idx] = s
        idx += 1
    for sw in range(1, max_step + 1):
        if checkerboard:
            s = _sweep_checkerboard(s, state, tab, L, tau)
        else:
            s = _sweep_random_sites(s, state, tab, L, tau)
        if sw in wanted:
            snaps[idx] = s
            idx += 1
    return snaps


def class_gamma_grid(n_classes: int = 100) -> np.ndarray:
    """Gamma_bar(k) = (2k-1)/N_class for k=1..N_class (Eq. 18)."""
    k = np.arange(1, n_classes + 1, dtype=np.float64)
    return (2.0 * k - 1.0) / n_classes


def class_index_from_gamma(gamma, n_classes: int = 100) -> int:
    """Zero-based class index for a Gamma in [0, 2), following Eq. (9)."""
    idx = int(np.floor(np.asarray(gamma) * n_classes / 2.0))
    return min(max(idx, 0), n_classes - 1)


def make_seeds(base_seed: int, dataset_id: int, class_index: int,
               n_samples: int) -> np.ndarray:
    """Deterministic, independent seed stream for every sample."""
    ss = np.random.SeedSequence([int(base_seed), int(dataset_id),
                                 int(class_index)])
    return np.array([s.generate_state(1, dtype=np.uint64)[0]
                     for s in ss.spawn(n_samples)], dtype=np.uint64).astype(np.int64)


def generate_independent(physics: dict, sampling: dict, base_seed: int,
                         dataset_id: int = 0, n_classes: int | None = None,
                         n_samples: int | None = None, steps: int | None = None,
                         checkerboard: bool = False, verbose: bool = True):
    """Baseline protocol: independent random starts, final config after N MCS."""
    J, h = physics["J"], physics["h"]
    beta, tau = physics["beta"], int(physics["tau"])
    L = int(physics["L"])
    n_classes = n_classes or int(physics["n_classes"])
    n_samples = n_samples or int(sampling["n_samples_per_class"])
    steps = steps if steps is not None else int(sampling["mc_steps_per_sample"])
    gammas = class_gamma_grid(n_classes)
    order = np.argsort(-gammas) if sampling.get("descending_gamma_schedule", True) \
        else np.arange(n_classes)

    all_configs, all_labels, all_gammas, all_seeds = [], [], [], []
    for k in order:
        gamma = gammas[k]
        K_space, H_field, K_time = dimensionless_couplings(gamma, beta, tau, J, h)
        seeds = make_seeds(base_seed, dataset_id, int(k), n_samples)
        configs = sample_independent(seeds, L, tau, K_space, H_field,
                                     float(K_time), steps, checkerboard)
        all_configs.append(configs)
        all_labels.append(np.full(n_samples, k, dtype=np.int64))
        all_gammas.append(np.full(n_samples, gamma, dtype=np.float64))
        all_seeds.append(seeds)
        if verbose:
            print(f"  class {k + 1:3d}/{n_classes} Gamma={gamma:.2f} "
                  f"K_time={float(K_time):.5f} done", flush=True)
    return {
        "spins": np.concatenate(all_configs).astype(np.int8),
        "labels": np.concatenate(all_labels),
        "gamma": np.concatenate(all_gammas),
        "seeds": np.concatenate(all_seeds),
        "class_order": order,
        "gammas": gammas,
    }


def generate_inherited(physics: dict, sampling: dict, base_seed: int,
                       dataset_id: int = 0, n_trajectories: int = 100,
                       steps: int | None = None, checkerboard: bool = False,
                       verbose: bool = True):
    """Alternative: one descending-Gamma trajectory per sample index.

    The final configuration at class k becomes the initial configuration at
    class k+1, so configurations at different Gamma are correlated.
    """
    J, h = physics["J"], physics["h"]
    beta, tau = physics["beta"], int(physics["tau"])
    L = int(physics["L"])
    n_classes = int(physics["n_classes"])
    steps = steps if steps is not None else int(sampling["mc_steps_per_sample"])
    gammas = class_gamma_grid(n_classes)
    order = np.argsort(-gammas)

    configs_by_class = {int(k): [] for k in order}
    seeds_by_class = {int(k): [] for k in order}
    for n in range(n_trajectories):
        current = np.zeros((0, 0), dtype=np.int8)
        for k in order:
            gamma = gammas[k]
            K_space, H_field, K_time = dimensionless_couplings(gamma, beta, tau, J, h)
            seed = make_seeds(base_seed, dataset_id, int(k), n_trajectories)[n]
            if current.shape[0] == 0:
                cfg = sample_independent(np.array([seed]), L, tau, K_space,
                                         H_field, float(K_time), steps,
                                         checkerboard)[0]
            else:
                cfg = sample_from_initial(np.array([seed]),
                                          current[None, ...], K_space, H_field,
                                          float(K_time), steps,
                                          checkerboard)[0]
            current = cfg
            configs_by_class[int(k)].append(cfg)
            seeds_by_class[int(k)].append(seed)
        if verbose and (n + 1) % 10 == 0:
            print(f"  inherited trajectory {n + 1}/{n_trajectories}", flush=True)

    spins = np.stack([np.stack(configs_by_class[int(k)]) for k in order])
    labels = np.stack([np.full(n_trajectories, int(k), dtype=np.int64)
                       for k in order])
    seeds = np.stack([np.array(seeds_by_class[int(k)], dtype=np.int64)
                      for k in order])
    gamma_arr = np.stack([np.full(n_trajectories, gammas[k]) for k in order])
    return {
        "spins": spins.reshape(-1, L, tau).astype(np.int8),
        "labels": labels.reshape(-1),
        "gamma": gamma_arr.reshape(-1),
        "seeds": seeds.reshape(-1),
        "class_order": order,
        "gammas": gammas,
    }


__all__ = [
    "sample_independent", "sample_from_initial", "trajectory_observables",
    "trajectory_snapshots", "class_gamma_grid", "class_index_from_gamma",
    "make_seeds", "generate_independent", "generate_inherited",
]