"""Ensemble statistics, uncertainty quantification and comparison tables."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .fitting import fit_tanh, relative_error
from .monte_carlo import class_gamma_grid


def ensemble_summary(values, ci_level: float = 0.95) -> dict:
    """values: (n_runs, n_classes) array of an observable."""
    values = np.asarray(values, dtype=np.float64)
    n = values.shape[0]
    mean = values.mean(axis=0)
    sd = values.std(axis=0, ddof=1) if n > 1 else np.zeros_like(mean)
    sem = sd / np.sqrt(n) if n > 1 else np.zeros_like(mean)
    from scipy.stats import t as student_t
    tcrit = float(student_t.ppf(0.5 + ci_level / 2.0, df=n - 1)) if n > 1 else 0.0
    return {"n_runs": int(n), "mean": mean, "sd": sd, "sem": sem,
            "ci_low": mean - tcrit * sem, "ci_high": mean + tcrit * sem,
            "t_critical": tcrit, "ci_level": ci_level}


def fit_curve_summary(gamma, curve, sigma=None, multistart=True) -> dict:
    fit = fit_tanh(gamma, curve, sigma=sigma, multistart=multistart)
    fit["relative_error_percent"] = relative_error(fit["gamma_hat"])
    return fit


def analyze_observable(gamma, runs, ci_level: float = 0.95,
                       n_bootstrap: int = 2000, seed: int = 0,
                       fit_each: bool = True) -> dict:
    """Analyze one observable (W_mean or W_var) across independent runs.

    Parameters
    ----------
    runs : (n_runs, n_classes) array; one row per independent dataset+training.
    """
    runs = np.asarray(runs, dtype=np.float64)
    if runs.ndim == 1:
        runs = runs[None, :]
    summary = ensemble_summary(runs, ci_level)
    mean_curve = summary["mean"]
    sem = summary["sem"]
    fit_mean = fit_curve_summary(gamma, mean_curve, sigma=None)
    fit_mean_weighted = fit_curve_summary(
        gamma, mean_curve, sigma=sem if np.all(sem > 0) else None)

    individual = []
    if fit_each:
        for i, row in enumerate(runs):
            try:
                f = fit_curve_summary(gamma, row)
                individual.append({"run": i, "gamma_hat": f["gamma_hat"],
                                   "a": f["a"], "b": f["b"], "c": f["c"],
                                   "rmse": f["rmse"], "r_squared": f["r_squared"],
                                   "relative_error_percent": f["relative_error_percent"]})
            except Exception as exc:
                individual.append({"run": i, "error": str(exc)})
    gh = np.array([r["gamma_hat"] for r in individual if "gamma_hat" in r])

    # Bootstrap over independent runs (resample runs, refit ensemble mean).
    rng = np.random.default_rng(seed)
    boot = []
    n_runs = runs.shape[0]
    for _ in range(n_bootstrap if n_runs > 1 else 0):
        idx = rng.integers(0, n_runs, n_runs)
        curve = runs[idx].mean(axis=0)
        try:
            boot.append(fit_tanh(gamma, curve, multistart=False)["gamma_hat"])
        except Exception:
            continue
    boot = np.asarray(boot)
    alpha = (1 - ci_level) / 2
    boot_stats = None
    if len(boot):
        boot_stats = {
            "n_bootstrap": int(len(boot)),
            "mean": float(boot.mean()), "std": float(boot.std(ddof=1)),
            "ci_low": float(np.quantile(boot, alpha)),
            "ci_high": float(np.quantile(boot, 1 - alpha)),
        }

    return {
        "n_runs": int(n_runs),
        "ensemble": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                     for k, v in summary.items()},
        "fit_ensemble_mean_unweighted": fit_mean,
        "fit_ensemble_mean_sem_weighted": fit_mean_weighted,
        "individual_fits": individual,
        "individual_gamma_hat": {
            "n": int(len(gh)),
            "mean": float(gh.mean()) if len(gh) else None,
            "std": float(gh.std(ddof=1)) if len(gh) > 1 else None,
            "sem": float(gh.std(ddof=1) / np.sqrt(len(gh))) if len(gh) > 1 else None,
            "min": float(gh.min()) if len(gh) else None,
            "max": float(gh.max()) if len(gh) else None,
        },
        "bootstrap_over_runs": boot_stats,
    }


def transition_significance(gamma, runs, split: float = 1.0) -> dict:
    """Is the low-Gamma/high-Gamma level difference real across runs?

    For each independent run the average observable is taken on the two sides
    of ``split``; a paired t-test across runs then asks whether the two levels
    differ. A large p-value means the "transition" amplitude is inside the
    run-to-run noise and the fitted ``Gamma_hat`` is not meaningful, which is
    exactly the diagnostic needed for the weight observables.
    """
    from scipy import stats
    runs = np.asarray(runs, dtype=np.float64)
    if runs.ndim == 1:
        runs = runs[None, :]
    gamma = np.asarray(gamma, dtype=np.float64)
    left = runs[:, gamma < split].mean(axis=1)
    right = runs[:, gamma >= split].mean(axis=1)
    diff = left - right
    if runs.shape[0] > 1:
        t = stats.ttest_rel(left, right)
        statistic, pvalue = float(t.statistic), float(t.pvalue)
    else:
        statistic, pvalue = float("nan"), float("nan")
    return {
        "split_gamma": float(split),
        "n_runs": int(runs.shape[0]),
        "left_mean": float(left.mean()), "right_mean": float(right.mean()),
        "difference_mean": float(diff.mean()),
        "difference_sem": float(diff.std(ddof=1) / np.sqrt(len(diff)))
        if len(diff) > 1 else float("nan"),
        "paired_t": statistic, "p_value": pvalue,
        "relative_amplitude": float(abs(diff.mean()) / (abs(left.mean()) + 1e-30)),
    }


def save_observables_csv(path, gamma, runs, observable_name: str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    runs = np.asarray(runs)
    df = pd.DataFrame(runs, columns=[f"{g:.4f}" for g in gamma])
    df.insert(0, "run", np.arange(len(runs)))
    df.to_csv(path, index=False)
    return str(path)


def comparison_table(rows, path=None) -> pd.DataFrame:
    """rows: list of dicts with Quantity/Original/Reproduced/Uncertainty."""
    records = []
    for r in rows:
        orig = r.get("original")
        repro = r.get("reproduced")
        abs_dev = abs(repro - orig) if (orig is not None and repro is not None) else None
        rel_dev = (100.0 * abs_dev / abs(orig)
                   if (abs_dev is not None and orig not in (0, None)) else None)
        records.append({
            "Quantity": r["quantity"],
            "Original paper": orig,
            "Reproduced result": repro,
            "Absolute deviation": abs_dev,
            "Relative deviation (%)": rel_dev,
            "Uncertainty": r.get("uncertainty"),
            "Status": r.get("status", ""),
        })
    df = pd.DataFrame(records)
    # round for readability; keep full precision in the JSON artifacts
    for col, nd in (("Original paper", 6), ("Reproduced result", 6),
                    ("Absolute deviation", 6), ("Relative deviation (%)", 4),
                    ("Uncertainty", 6)):
        df[col] = pd.to_numeric(df[col], errors="coerce").round(nd)
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, na_rep="")
    return df


def collect_weight_observables(weight_files, n_classes: int = 100):
    """Load W2 from .npz weight files and return W_mean/W_var run arrays."""
    from .observables import weight_mean, weight_var
    means, variances = [], []
    for f in weight_files:
        with np.load(f, allow_pickle=False) as z:
            W2 = z["W2"]
        if W2.shape[0] != n_classes:
            raise ValueError(f"{f}: W2 has {W2.shape[0]} rows, expected {n_classes}")
        means.append(weight_mean(W2))
        variances.append(weight_var(W2, ddof=0))
    return np.asarray(means), np.asarray(variances)


def save_analysis_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=_json_default)
    return str(path)


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    raise TypeError(type(obj))


__all__ = ["ensemble_summary", "fit_curve_summary", "analyze_observable",
           "transition_significance",
           "save_observables_csv", "comparison_table",
           "collect_weight_observables", "save_analysis_json"]