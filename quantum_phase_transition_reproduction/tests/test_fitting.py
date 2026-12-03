import numpy as np

from src.fitting import tanh_model, fit_tanh, relative_error


def test_fit_recovers_synthetic_parameters():
    # Synthetic data are used only to unit-test the fitter, never in figures.
    rng = np.random.default_rng(0)
    gamma = np.linspace(0.01, 1.99, 100)
    true = (0.0018, 4.0, 0.97, 0.0001)
    y = tanh_model(gamma, *true) + rng.normal(0, 1e-5, size=len(gamma))
    fit = fit_tanh(gamma, y)
    assert abs(fit["gamma_hat"] - 0.97) < 0.02
    assert abs(fit["a"] - 0.0018) < 2e-4
    assert abs(fit["b"] - 4.0) < 0.5
    assert fit["r_squared"] > 0.99


def test_fit_decreasing_curve():
    gamma = np.linspace(0.01, 1.99, 100)
    y = tanh_model(gamma, -0.002, 3.0, 1.1, 0.0)
    fit = fit_tanh(gamma, y)
    assert abs(fit["gamma_hat"] - 1.1) < 1e-3
    assert fit["a"] < 0


def test_relative_error():
    assert np.isclose(relative_error(0.987, 1.0), 1.3)
    assert np.isclose(relative_error(0.9544, 1.0), 4.56)