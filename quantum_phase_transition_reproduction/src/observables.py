"""Learned-weight observables of Eqs. (16)-(18).

    W_mean(Gamma_bar(k)) = (1/N_h) sum_j W^{(2)}_{k j}
    W_var(Gamma_bar(k))  = (1/N_h) sum_j (W^{(2)}_{k j} - W_mean)^2

where W^{(2)} has shape (N_class, N_h). Population variance (ddof=0).
"""
from __future__ import annotations

import numpy as np

from .monte_carlo import class_gamma_grid


def weight_mean(W2) -> np.ndarray:
    W2 = np.asarray(W2, dtype=np.float64)
    if W2.ndim != 2:
        raise ValueError("W2 must be (N_class, N_hidden)")
    return W2.mean(axis=1)


def weight_var(W2, ddof: int = 0) -> np.ndarray:
    W2 = np.asarray(W2, dtype=np.float64)
    if W2.ndim != 2:
        raise ValueError("W2 must be (N_class, N_hidden)")
    return W2.var(axis=1, ddof=ddof)


def observables_from_W2(W2, n_classes: int = 100) -> dict:
    W2 = np.asarray(W2, dtype=np.float64)
    return {
        "gamma": class_gamma_grid(n_classes),
        "W_mean": weight_mean(W2),
        "W_var": weight_var(W2, ddof=0),
        "W2_shape": list(W2.shape),
    }


def permutation_invariance_check(W2, seed: int = 0) -> dict:
    """Mean and variance over hidden units are exactly permutation invariant."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(W2.shape[1])
    return {"mean_invariant": bool(np.allclose(weight_mean(W2),
                                               weight_mean(W2[:, perm]))),
            "var_invariant": bool(np.allclose(weight_var(W2),
                                              weight_var(W2[:, perm])))}


def relu_rescale(W1, b1, W2, scale: float):
    """Exact ReLU rescaling symmetry: (W1,b1,W2) -> (s*W1, s*b1, W2/s).

    The network function is unchanged, but W2-based observables change by
    1/s. This demonstrates their parameterization dependence.
    """
    return scale * W1, scale * b1, W2 / scale


def softmax_logit_shift(W2, b2, constant):
    """Exact softmax-invariant common logit shift.

    Adding the same constant to every output logit leaves softmax unchanged.
    In a standard MLP this direction is realized *only* by the output bias:

        b2 -> b2 + constant,   W2 unchanged.

    Consequently the exact symmetry leaves W2, W_mean and W_var unchanged.
    Adding a common vector to every row of W2 is NOT an exact symmetry:
    it changes logits by z^(1) . delta, which is input dependent. This
    distinction matters when discussing the parameterization dependence of
    the learned-weight observables.
    """
    return np.array(W2, dtype=np.float64, copy=True), \
        np.asarray(b2, dtype=np.float64) + float(constant)


def non_symmetric_W2_row_shift(W2, shift_vector):
    """Add the same vector to every row of W2 (NOT a softmax symmetry).

    Provided to quantify how much W_mean/W_var would change under a
    transformation that is sometimes mistakenly treated as a gauge freedom.
    """
    delta = np.asarray(shift_vector, dtype=np.float64)
    return np.asarray(W2, dtype=np.float64) + delta[None, :]


__all__ = ["weight_mean", "weight_var", "observables_from_W2",
           "permutation_invariance_check", "relu_rescale",
           "softmax_logit_shift", "non_symmetric_W2_row_shift"]