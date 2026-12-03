import numpy as np

from src.dataset import flatten_eq8
from src.monte_carlo import class_gamma_grid, class_index_from_gamma


def test_flatten_eq8_spatial_index_first():
    # config[i,t] = 10*i + t with L=3, tau=2
    s = np.array([[0, 1], [10, 11], [20, 21]])
    flat = flatten_eq8(s)
    # Eq. 8: sigma_11, sigma_21, sigma_31, sigma_12, ...
    assert np.array_equal(flat, np.array([0, 10, 20, 1, 11, 21]))


def test_flatten_batch_matches_single():
    rng = np.random.default_rng(0)
    s = rng.choice([-1, 1], size=(7, 4, 5)).astype(np.int8)
    batch = flatten_eq8(s)
    assert batch.shape == (7, 20)
    for n in range(7):
        assert np.array_equal(batch[n], flatten_eq8(s[n]))


def test_class_gamma_grid_eq18():
    g = class_gamma_grid(100)
    assert len(g) == 100
    assert np.isclose(g[0], 0.01)
    assert np.isclose(g[-1], 1.99)
    assert np.allclose(np.diff(g), 0.02)


def test_class_index_from_gamma():
    assert class_index_from_gamma(0.01, 100) == 0
    assert class_index_from_gamma(0.019, 100) == 0
    assert class_index_from_gamma(0.02, 100) == 1
    assert class_index_from_gamma(1.0, 100) == 50
    assert class_index_from_gamma(1.99, 100) == 99