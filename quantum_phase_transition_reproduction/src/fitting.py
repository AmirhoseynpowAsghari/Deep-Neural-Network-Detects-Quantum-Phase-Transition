"""Nonlinear least-squares fit of Eq. (19): a*tanh(b*(Gamma-Gamma_hat))+c."""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares


def tanh_model(gamma, a, b, gamma_hat, c):
    return a * np.tanh(b * (np.asarray(gamma) - gamma_hat)) + c


def _initial_guesses(gamma, y, sigma=None):
    """Multi-start grid whose sign/scale are set by significantly varying runs.

    The weight observables are non-monotonic and noise dominated at small
    amplitude. Naive guesses then drive the optimizer into the bounds
    (b -> 100, Gamma_hat outside the data range), which produces
    unphysically narrow transitions and meaningless parameter errors. The
    guesses below use a *significance-weighted* left/right contrast so that
    the amplitude always has the correct sign.
    """
    gamma = np.asarray(gamma, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.ones_like(y) if sigma is None else 1.0 / np.square(
        np.where(np.asarray(sigma, dtype=np.float64) > 0,
                 np.asarray(sigma, dtype=np.float64),
                 np.median(np.asarray(sigma, dtype=np.float64) > 0)))
    gmin, gmax = float(np.min(gamma)), float(np.max(gamma))
    ymin, ymax = float(np.min(y)), float(np.max(y))
    amp = max((ymax - ymin) / 2.0, 1e-12)
    mid = 0.5 * (ymin + ymax)

    def wmean(mask):
        return float(np.sum(w[mask] * y[mask]) / np.sum(w[mask])) if mask.any() else 0.0

    left = wmean(gamma < 1.0)
    right = wmean(gamma >= 1.0)
    total = abs(right - left)
    if total < 1e-15:
        sign = 1.0
    else:
        sign = 1.0 if right >= left else -1.0
    # residual scale relative to a smooth step of size `total`
    guesses = []
    for b in (0.5, 1.0, 2.0, 4.0, 8.0):
        for gh in (0.6, 0.8, 0.95, 1.0, 1.05, 1.2, 1.4):
            guesses.append([sign * max(amp * 0.5, total * 0.5), b, gh, mid])
    guesses.append([sign * max(amp * 0.5, 1e-12), 1.0, 0.5 * (gmin + gmax), mid])
    return guesses


def fit_tanh(gamma, y, sigma=None, multistart: bool = True,
             max_nfev: int = 5000) -> dict:
    """Fit Eq. (19) by nonlinear least squares.

    Returns parameters (a, b, Gamma_hat, c), standard errors from the
    Jacobian, and goodness-of-fit diagnostics. No published critical-point
    value is used in initialization or bounds.
    """
    gamma = np.asarray(gamma, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if sigma is not None:
        sigma = np.asarray(sigma, dtype=np.float64)
        sigma = np.where(sigma > 0, sigma, np.median(sigma[sigma > 0]))

    def residual(p):
        r = tanh_model(gamma, *p) - y
        return r / sigma if sigma is not None else r

    lower = [-np.inf, 1.0e-3, float(np.min(gamma)) - 2.0, -np.inf]
    upper = [np.inf, 50.0, float(np.max(gamma)) + 2.0, np.inf]
    guesses = _initial_guesses(gamma, y) if multistart else [
        [np.sign(y[-1] - y[0]) * max(np.ptp(y) / 2, 1e-6), 2.0, 1.0,
         float(np.mean(y))]]

    best = None
    for p0 in guesses:
        try:
            res = least_squares(residual, p0, bounds=(lower, upper),
                                x_scale="jac", max_nfev=max_nfev)
        except Exception:
            continue
        sse = float(np.sum(res.fun ** 2))
        if best is None or sse < best[0]:
            best = (sse, res)
    if best is None:
        raise RuntimeError("All tanh fits failed")
    sse, res = best
    p = res.x
    n = len(y)
    n_par = len(p)
    dof = max(n - n_par, 1)
    s2 = sse / dof
    try:
        cov = np.linalg.pinv(res.jac.T @ res.jac) * s2
        stderr = np.sqrt(np.clip(np.diag(cov), 0, np.inf))
    except Exception:
        cov = np.full((n_par, n_par), np.nan)
        stderr = np.full(n_par, np.nan)
    y_fit = tanh_model(gamma, *p)
    resid = y - y_fit
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else float("nan")
    return {
        "a": float(p[0]), "b": float(p[1]), "gamma_hat": float(p[2]),
        "c": float(p[3]),
        "a_stderr": float(stderr[0]), "b_stderr": float(stderr[1]),
        "gamma_hat_stderr": float(stderr[2]), "c_stderr": float(stderr[3]),
        "covariance": cov.tolist(),
        "sse": sse, "rmse": float(np.sqrt(np.mean(resid ** 2))),
        "mae": float(np.mean(np.abs(resid))), "r_squared": float(r2),
        "n_points": int(n), "n_parameters": int(n_par),
        "residuals": resid.tolist(),
        "fitted_curve": y_fit.tolist(),
        "success": bool(res.success),
    }


def relative_error(gamma_hat: float, gamma_c: float = 1.0) -> float:
    return float(100.0 * abs(gamma_hat - gamma_c) / abs(gamma_c))


def bootstrap_gamma_hat(gamma, y, n_bootstrap: int = 2000, seed: int = 0,
                        ci_level: float = 0.95) -> dict:
    """Nonparametric bootstrap over class points for Gamma_hat."""
    rng = np.random.default_rng(seed)
    n = len(gamma)
    estimates = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        if len(np.unique(idx)) < 5:
            continue
        try:
            fit = fit_tanh(np.asarray(gamma)[idx], np.asarray(y)[idx],
                           multistart=False)
            estimates.append(fit["gamma_hat"])
        except Exception:
            continue
    estimates = np.asarray(estimates)
    alpha = (1.0 - ci_level) / 2.0
    return {
        "n_bootstrap": int(len(estimates)),
        "gamma_hat_mean": float(np.mean(estimates)),
        "gamma_hat_std": float(np.std(estimates, ddof=1)),
        "ci_low": float(np.quantile(estimates, alpha)),
        "ci_high": float(np.quantile(estimates, 1.0 - alpha)),
    }


__all__ = ["tanh_model", "fit_tanh", "relative_error", "bootstrap_gamma_hat"]