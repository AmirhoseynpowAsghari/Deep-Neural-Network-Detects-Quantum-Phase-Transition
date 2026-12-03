"""Publication-quality figures for the reproduction.

All plotted values come from generated datasets / trained networks. The
only external values are the clearly labelled published reference tables
transcribed from the paper, used exclusively for comparison.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from .fitting import tanh_model

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "axes.grid": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PAPER_GREEN = "#2ca02c"
PAPER_BLUE = "#1f77b4"


def _export(fig, path_base):
    path_base = Path(path_base)
    path_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(path_base.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)
    return {ext: str(path_base.with_suffix(f".{ext}")) for ext in ("png", "pdf", "svg")}


def plot_weight_heatmap(W2, path_base, title="Hidden-to-output weights $W^{(2)}$",
                        class_gammas=None):
    """Figure 1: W2.T (hidden neuron x class), GnBu colormap.

    The paper's original figure uses a green-blue sequential map whose
    endpoints match matplotlib's GnBu (#f7fcf0 -> #084081).
    """
    W2 = np.asarray(W2, dtype=np.float64)
    n_class, n_hidden = W2.shape
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    im = ax.imshow(W2.T, origin="lower", aspect="auto", cmap="GnBu",
                   extent=[0.5, n_class + 0.5, 0, n_hidden],
                   interpolation="nearest")
    ax.set_xlabel("transverse-field class $k$")
    ax.set_ylabel("hidden neuron index $j$")
    ax.set_title(title)
    ax.set_xlim(0.5, n_class + 0.5)
    ax.set_ylim(0, n_hidden)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(r"$W^{(2)}_{kj}$")
    if class_gammas is not None:
        sec = ax.secondary_xaxis("top", functions=(
            lambda k: np.interp(k, np.arange(1, n_class + 1), class_gammas),
            lambda g: np.interp(g, class_gammas, np.arange(1, n_class + 1))))
        sec.set_xlabel(r"$\bar{\Gamma}(k)$")
    files = _export(fig, path_base)
    return {"files": files, "W2_shape": list(W2.shape),
            "vmin": float(W2.min()), "vmax": float(W2.max()),
            "mean": float(W2.mean()), "std": float(W2.std())}


def plot_observable(gamma, values, sem, fit, path_base, observable="mean",
                    title=None, reference=None):
    """Figures 2/3: observable vs Gamma with SEM, tanh fit and critical lines."""
    gamma = np.asarray(gamma)
    values = np.asarray(values)
    sem = np.asarray(sem)
    if observable == "mean":
        ylabel = r"$W_{\mathrm{mean}}(\bar{\Gamma})$"
        default_title = "Mean of learned output weights (Eq. 16)"
    else:
        ylabel = r"$W_{\mathrm{var}}(\bar{\Gamma})$"
        default_title = "Variance of learned output weights (Eq. 17)"
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.errorbar(gamma, values, yerr=sem, fmt="o", ms=3.5, color=PAPER_GREEN,
                ecolor=PAPER_GREEN, elinewidth=0.8, capsize=2,
                label=f"{observable} (data)", zorder=3)
    grid = np.linspace(float(np.min(gamma)), float(np.max(gamma)), 1000)
    curve = tanh_model(grid, fit["a"], fit["b"], fit["gamma_hat"], fit["c"])
    ax.plot(grid, curve, "-", color=PAPER_BLUE, lw=1.6,
            label=r"$a\tanh[b(\Gamma-\hat{\Gamma})]+c$")
    ax.axvline(fit["gamma_hat"], color=PAPER_BLUE, lw=1.4,
               label=rf"$\hat{{\Gamma}}={fit['gamma_hat']:.4f}$")
    ax.axvline(1.0, color=PAPER_BLUE, ls=":", lw=1.4,
               label=r"exact $\Gamma_c=J=1$")
    if reference is not None:
        ax.plot(reference["gamma"], reference["values"], "s", ms=5,
                markerfacecolor="none", markeredgecolor="black",
                label="published tabulated values", zorder=4)
    ax.set_xlabel(r"transverse field $\bar{\Gamma}(k)$")
    ax.set_ylabel(ylabel)
    ax.set_title(title or default_title)
    ax.legend(loc="best", framealpha=0.9)
    files = _export(fig, path_base)
    return {"files": files}


def plot_overlay_comparison(gamma, reproduced, sem, fit, reference, path_base,
                            observable="mean"):
    """Overlay reproduced curve on published tabulated reference values."""
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.errorbar(gamma, reproduced, yerr=sem, fmt="o", ms=3, color=PAPER_GREEN,
                ecolor=PAPER_GREEN, elinewidth=0.7, capsize=2,
                label="reproduced", zorder=3)
    grid = np.linspace(float(np.min(gamma)), float(np.max(gamma)), 1000)
    ax.plot(grid, tanh_model(grid, fit["a"], fit["b"],
                             fit["gamma_hat"], fit["c"]),
            color=PAPER_BLUE, lw=1.5, label="reproduced tanh fit")
    ax.plot(reference["gamma"], reference["values"], "ks", ms=6,
            markerfacecolor="none", label="published table", zorder=4)
    ax.axvline(1.0, color="gray", ls=":", lw=1.2, label=r"$\Gamma_c=1$")
    ax.set_xlabel(r"transverse field $\bar{\Gamma}(k)$")
    ax.set_ylabel(r"$W_{\mathrm{mean}}$" if observable == "mean"
                  else r"$W_{\mathrm{var}}$")
    ax.set_title("Reproduced vs published tabulated values")
    ax.legend(loc="best", framealpha=0.9)
    return _export(fig, path_base)


def plot_side_by_side_image(original_path, reproduced_path, out_base,
                            left_title="Original (published)",
                            right_title="Reproduced (this work)"):
    """Side-by-side comparison of two existing images."""
    from PIL import Image
    orig = np.asarray(Image.open(original_path).convert("RGB"))
    repro = np.asarray(Image.open(reproduced_path).convert("RGB"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].imshow(orig)
    axes[0].set_title(left_title)
    axes[0].axis("off")
    axes[1].imshow(repro)
    axes[1].set_title(right_title)
    axes[1].axis("off")
    return _export(fig, out_base)


def plot_side_by_side_reference(gamma, reproduced, sem, fit, reference,
                                out_base, observable="mean"):
    """Left: published tabulated curve; right: reproduced curve."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharex=True)
    grid = np.linspace(0, 2, 500)
    axes[0].plot(reference["gamma"], reference["values"], "ks", ms=6,
                 markerfacecolor="none", label="published data")
    if reference.get("fit_values") is not None:
        axes[0].plot(reference["gamma"], reference["fit_values"], "b-",
                     lw=1.5, label="published fit")
    axes[0].axvline(reference.get("gamma_hat", 1.0), color="b", lw=1.2)
    axes[0].axvline(1.0, color="b", ls=":", lw=1.2)
    axes[0].set_title("Original (published tabulated values)")
    axes[0].set_xlabel(r"$\bar{\Gamma}$")
    axes[0].legend(loc="best")

    axes[1].errorbar(gamma, reproduced, yerr=sem, fmt="o", ms=3,
                     color=PAPER_GREEN, ecolor=PAPER_GREEN,
                     elinewidth=0.7, capsize=2, label="reproduced")
    axes[1].plot(grid, tanh_model(grid, fit["a"], fit["b"],
                                  fit["gamma_hat"], fit["c"]),
                 color=PAPER_BLUE, lw=1.5, label="reproduced fit")
    axes[1].axvline(fit["gamma_hat"], color=PAPER_BLUE, lw=1.2,
                    label=rf"$\hat{{\Gamma}}={fit['gamma_hat']:.4f}$")
    axes[1].axvline(1.0, color=PAPER_BLUE, ls=":", lw=1.2)
    axes[1].set_title("Reproduced (this work)")
    axes[1].set_xlabel(r"$\bar{\Gamma}$")
    axes[1].legend(loc="best")
    for ax in axes:
        ax.set_ylabel(r"$W_{\mathrm{mean}}$" if observable == "mean"
                      else r"$W_{\mathrm{var}}$")
    return _export(fig, out_base)


def plot_relaxation(relaxation, path_base, title="Relaxation from random starts"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    t = relaxation["sweeps"]
    axes[0].errorbar(t, relaxation["abs_magnetization_mean"],
                     yerr=relaxation["abs_magnetization_sem"], lw=1)
    axes[0].set_xlabel("Monte Carlo sweeps")
    axes[0].set_ylabel(r"$\langle |m| \rangle$")
    axes[0].set_title(rf"$\Gamma={relaxation['gamma']:.3f}$")
    axes[1].errorbar(t, relaxation["energy_mean"],
                     yerr=relaxation["energy_sem"], lw=1, color="darkred")
    axes[1].set_xlabel("Monte Carlo sweeps")
    axes[1].set_ylabel(r"$\beta H_eff/(L\tau)$")
    axes[1].set_title("Energy relaxation")
    fig.suptitle(title)
    return _export(fig, path_base)


def plot_physical_observables(per_class, path_base):
    gamma = np.array([r["gamma"] for r in per_class])
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    axes[0, 0].plot(gamma, [r["abs_magnetization"] for r in per_class], "o-", ms=3)
    axes[0, 0].set_ylabel(r"$\langle |m| \rangle$")
    axes[0, 1].plot(gamma, [r["energy_per_spin_beta"] for r in per_class], "o-", ms=3)
    axes[0, 1].set_ylabel(r"$\beta H_eff/(L\tau)$")
    axes[1, 0].plot(gamma, [r["spatial_correlation_r1"] for r in per_class],
                    "o-", ms=3, label="spatial")
    axes[1, 0].plot(gamma, [r["temporal_correlation_r1"] for r in per_class],
                    "s-", ms=3, label="imaginary time")
    axes[1, 0].set_ylabel("nearest-neighbour correlation")
    axes[1, 0].legend()
    axes[1, 1].plot(gamma, [r["binder_cumulant"] for r in per_class], "o-", ms=3)
    axes[1, 1].set_ylabel("Binder cumulant $U$")
    for ax in axes.flat:
        ax.set_xlabel(r"$\bar{\Gamma}$")
        ax.axvline(1.0, color="gray", ls=":", lw=1)
    fig.suptitle("Physical observables of the generated nonequilibrium dataset")
    return _export(fig, path_base)


__all__ = ["plot_weight_heatmap", "plot_observable", "plot_overlay_comparison",
           "plot_side_by_side_image", "plot_side_by_side_reference",
           "plot_trotter_convergence",
           "plot_relaxation", "plot_physical_observables"]

def plot_trotter_convergence(study, path_base):
    """QMC <m^2> versus tau for several sweep budgets, against ED."""
    import matplotlib.pyplot as plt
    rows = study["rows"]
    taus = sorted({r["tau"] for r in rows})
    sweeps = sorted({r["sweeps"] for r in rows})
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for sw in sweeps:
        y = [next(r["magnetization_sq"] for r in rows
                  if r["tau"] == t and r["sweeps"] == sw) for t in taus]
        ax.plot(taus, y, "o-", label=f"{sw} sweeps")
    ed = study["exact_diagonalization"]["magnetization_sq"]
    ax.axhline(ed, color="k", ls="--", lw=1.2,
               label=rf"exact diagonalization ({ed:.4f})")
    ax.set_xscale("log", base=2)
    ax.set_xlabel(r"Trotter number $\tau$")
    ax.set_ylabel(r"$\langle m^2\rangle$ (single slice)")
    ax.set_title(rf"QMC vs ED, $L={study['L']}$, $\Gamma={study['Gamma']}$, $\beta={study['beta']}$")
    ax.legend()
    return _export(fig, path_base)
