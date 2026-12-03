import numpy as np
import pytest

from src.monte_carlo import sample_independent, trajectory_observables
from src.suzuki_trotter import dimensionless_couplings
from src.validation import metropolis_matches_exact_enumeration


def test_sample_shape_and_values():
    Ks, H, Kt = dimensionless_couplings(1.0, 50.0, 40, 1.0, -0.001)
    seeds = np.arange(5, dtype=np.int64) + 42
    s = sample_independent(seeds, 8, 8, Ks, H, float(Kt), 10, False)
    assert s.shape == (5, 8, 8)
    assert set(np.unique(s)).issubset({-1, 1})


def test_same_seed_is_deterministic():
    Ks, H, Kt = dimensionless_couplings(0.7, 50.0, 40, 1.0, -0.001)
    seeds = np.array([1234567], dtype=np.int64)
    a = sample_independent(seeds, 8, 8, Ks, H, float(Kt), 25, False)
    b = sample_independent(seeds, 8, 8, Ks, H, float(Kt), 25, False)
    assert np.array_equal(a, b)


def test_trajectory_observables_relax():
    Ks, H, Kt = dimensionless_couplings(0.2, 50.0, 40, 1.0, -0.001)
    m, e = trajectory_observables(7, 8, 8, Ks, H, float(Kt), 200, False)
    assert len(m) == 201 and len(e) == 201
    # At small Gamma the system orders: |m| should grow from ~0.5 (random).
    assert np.mean(np.abs(m[-50:])) > np.mean(np.abs(m[:10]))


@pytest.mark.slow
def test_metropolis_matches_exact_enumeration():
    result = metropolis_matches_exact_enumeration(
        L=2, tau=2, Gamma=1.0, beta=1.0, n_samples=2000, sweeps=300,
        seed=123, n_sigma_tolerance=6.0)
    assert result["all_pass"], result["comparisons"]