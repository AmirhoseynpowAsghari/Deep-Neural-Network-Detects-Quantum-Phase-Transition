"""Tests for weight observables (Eqs. 16-17) and the tanh fit (Eq. 19)."""
import numpy as np
import pytest

from src.fitting import bootstrap_gamma_hat, fit_tanh, relative_error, tanh_model
from src.observables import (non_symmetric_W2_row_shift, permutation_invariance_check,
                             relu_rescale, softmax_logit_shift, weight_mean,
                             weight_var)

GAMMA = np.array([(2 * k - 1) / 100 for k in range(1, 101)])


def test_weight_mean_matches_definition():
    rng = np.random.default_rng(0)
    W2 = rng.normal(size=(100, 2000))
    # Eq. 16: (1/N_h) * 1^T W_k
    expected = W2.sum(axis=1) / 2000
    assert np.allclose(weight_mean(W2), expected)


def test_weight_var_is_population_variance():
    rng = np.random.default_rng(1)
    W2 = rng.normal(size=(7, 50))
    # Eq. 17 uses 1/N_h -> ddof=0
    assert np.allclose(weight_var(W2, ddof=0), W2.var(axis=1, ddof=0))
    assert not np.allclose(weight_var(W2, ddof=0), W2.var(axis=1, ddof=1))


def test_weight_var_relation_to_mean_square():
    rng = np.random.default_rng(2)
    W2 = rng.normal(size=(5, 30))
    assert np.allclose(weight_var(W2), (W2 ** 2).mean(axis=1) - weight_mean(W2) ** 2)


def test_hidden_permutation_leaves_observables_invariant():
    rng = np.random.default_rng(3)
    W2 = rng.normal(size=(10, 40))
    ok = permutation_invariance_check(W2)
    assert ok["mean_invariant"] and ok["var_invariant"]


def test_relu_rescale_scaling_of_W2():
    rng = np.random.default_rng(4)
    W1 = rng.normal(size=(25, 20))
    b1 = rng.normal(size=25)
    W2 = rng.normal(size=(4, 25))
    c = 3.0
    W1s, b1s, W2s = relu_rescale(W1, b1, W2, c)
    # exact functional symmetry: relu(c*u)/c == relu(u)
    assert np.allclose(W1s, c * W1) and np.allclose(b1s, c * b1)
    assert np.allclose(weight_mean(W2s), weight_mean(W2) / c)
    assert np.allclose(weight_var(W2s), weight_var(W2) / c ** 2)


def test_softmax_logit_shift_is_bias_only_and_exact():
    rng = np.random.default_rng(3)
    W2 = rng.normal(size=(5, 20))
    b2 = rng.normal(size=5)
    z = rng.normal(size=(7, 20))
    logits = z @ W2.T + b2
    W2s, b2s = softmax_logit_shift(W2, b2, constant=2.5)
    logits2 = z @ W2s.T + b2s
    # exact common logit shift, softmax invariant
    assert np.allclose(logits2 - logits, 2.5)
    p1 = np.exp(logits - logits.max(axis=1, keepdims=True))
    p1 /= p1.sum(axis=1, keepdims=True)
    p2 = np.exp(logits2 - logits2.max(axis=1, keepdims=True))
    p2 /= p2.sum(axis=1, keepdims=True)
    assert np.allclose(p1, p2)
    # W2 and its observables are unchanged by the exact symmetry
    assert np.array_equal(W2, W2s)
    assert np.allclose(weight_mean(W2), weight_mean(W2s))


def test_row_shift_is_not_a_symmetry():
    rng = np.random.default_rng(5)
    W2 = rng.normal(size=(6, 15))
    shifted = non_symmetric_W2_row_shift(W2, np.full(15, 0.1))
    # a common row shift changes W_mean by exactly that constant, so any
    # observed level of W_mean is not parameterization invariant
    assert np.allclose(weight_mean(shifted), weight_mean(W2) + 0.1)


def test_tanh_model_values():
    assert np.isclose(tanh_model(1.0, 2.0, 3.0, 1.0, 0.5), 0.5)
    assert np.isclose(tanh_model(0.0, 2.0, 3.0, -1.0, 0.5),
                      2.0 * np.tanh(3.0) + 0.5)


@pytest.mark.parametrize("true_hat,true_b", [(0.95, 3.0), (1.0, 2.0), (1.1, 5.0)])
def test_fit_recovers_synthetic_parameters(true_hat, true_b):
    """The estimator must recover known parameters from synthetic curves."""
    rng = np.random.default_rng(11)
    y_true = 0.01 * np.tanh(true_b * (GAMMA - true_hat)) - 0.004
    y = y_true + rng.normal(0, 0.0002, len(GAMMA))
    fit = fit_tanh(GAMMA, y)
    assert abs(fit["gamma_hat"] - true_hat) < 0.05
    assert fit["r_squared"] > 0.9


def test_fit_is_not_told_the_answer():
    """Fitting a flat curve must not return a spurious critical point claim."""
    rng = np.random.default_rng(12)
    y = rng.normal(0.0, 1e-6, len(GAMMA))
    fit = fit_tanh(GAMMA, y)
    # an amplitude far below the noise scale cannot support a transition
    assert abs(fit["a"]) < 1e-4


def test_relative_error_matches_paper_definition():
    assert np.isclose(relative_error(0.9870, 1.0), 1.30)
    assert np.isclose(relative_error(0.9544, 1.0), 4.56)


def test_bootstrap_returns_sane_interval():
    rng = np.random.default_rng(13)
    y = 0.01 * np.tanh(3.0 * (GAMMA - 1.0)) + rng.normal(0, 0.0002, len(GAMMA))
    b = bootstrap_gamma_hat(GAMMA, y, n_bootstrap=40, seed=1)
    assert b["ci_low"] <= b["gamma_hat_mean"] <= b["ci_high"]
    assert b["n_bootstrap"] > 20
