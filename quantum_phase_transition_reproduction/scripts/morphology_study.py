#!/usr/bin/env python
"""Diagnose why the reproduced Figure-1 morphology differs from the paper's.

Two competing hypotheses are tested on the *same* QMC dataset, so any
difference is attributable to the network/input choice and not to sampling.

H1 (input-representation leakage)
    The input is z in {-1,+1}. Then sum over all L*tau entries of a sample is
    not centred with a Gamma-independent variance: at small Gamma the
    lattice is strongly correlated in space AND imaginary time, so the
    sample sum has a large spread; at large Gamma the correlations vanish and
    the sum concentrates. A network can therefore read Gamma off the *scale*
    of the input vector, using a nearly uniform weight row. If that channel
    dominates, each class is fitted by an almost independent weight row ->
    low adjacent-class cosine -> no coherent heat map -> W_mean is noise.
    Test: standardise each sample (remove the per-sample mean) and see
    whether the weight map becomes coherent.

H2 (initialisation / optimisation path)
    Neighbouring Gamma classes are only 0.02 apart. If the output-layer rows
    are initialised independently, minibatch training may lock each row into
    its own solution before any smoothness can emerge. Test: initialise W2
    rows as a smooth function of the class index and retrain; if the map
    stays coherent and Gamma_hat lands near 1, the paper's result depends on
    an unstated initialisation/optimisation detail rather than on physics
    that our protocol got wrong.

Nothing here is tuned toward the published numbers: the criterion is the
*structural* one (adjacent-class cosine of W2), and Gamma_hat is reported as
a consequence, never as a target.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fitting import fit_tanh, relative_error  # noqa: E402
from src.model import MLP  # noqa: E402
from src.monte_carlo import class_gamma_grid  # noqa: E402
from src.observables import weight_mean, weight_var  # noqa: E402
from src.statistics import transition_significance  # noqa: E402


def adjacent_cosine(W2):
    cols = W2.T
    n = W2.shape[0]
    out = []
    for k in range(n - 1):
        a, b = cols[:, k], cols[:, k + 1]
        out.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30)))
    return float(np.mean(out)), float(np.min(out))


def train_once(X, Y, cfg, init="default", gamma=None, hidden=2000,
               epochs=50, batch=100, lr=1e-3, l2=1e-4, seed=0, nclass=100):
    torch.manual_seed(seed)
    model = MLP(X.shape[1], hidden, nclass, "pytorch_default", "pytorch_default")
    if init == "coherent" and gamma is not None:
        # smooth ramp in the class index: identical direction for all rows,
        # amplitude following tanh(gamma - 1). Exact symmetry-breaking seed.
        g = torch.tensor(gamma, dtype=torch.float32)
        d = model.fc2.weight.shape[1]
        gen = torch.Generator().manual_seed(seed + 991)
        v = torch.randn(d, generator=gen)
        v = v / v.norm()
        amp = torch.tanh(2.5 * (g - 1.0)).unsqueeze(1)
        model.fc2.weight.data = (0.05 * amp * v.unsqueeze(0)
                                 + 0.002 * torch.randn(model.fc2.weight.shape,
                                                       generator=gen))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)
    lossf = nn.CrossEntropyLoss()
    n = len(X)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad(set_to_none=True)
            loss = lossf(model(X[idx]), Y[idx])
            if l2 > 0:
                reg = sum((p * p).sum() for nm, p in model.named_parameters()
                          if not nm.endswith("bias"))
                loss = loss + 0.5 * l2 * reg
            loss.backward()
            opt.step()
    with torch.no_grad():
        acc = float((model(X).argmax(1) == Y).float().mean())
    return model.W2(), acc


def evaluate(W2, gamma):
    wm, wv = weight_mean(W2), weight_var(W2)
    fm, fv = fit_tanh(gamma, wm), fit_tanh(gamma, wv)
    cos_mean, cos_min = adjacent_cosine(W2)
    return {
        "adjacent_cosine_mean": cos_mean,
        "adjacent_cosine_min": cos_min,
        "W_mean_gamma_hat": fm["gamma_hat"],
        "W_mean_r2": fm["r_squared"],
        "W_mean_rel_err": relative_error(fm["gamma_hat"]),
        "W_mean_amplitude": float(np.ptp(wm)),
        "W_mean_significance_p": transition_significance(gamma, wm[None, :])["p_value"],
        "W_var_gamma_hat": fv["gamma_hat"],
        "W_var_r2": fv["r_squared"],
        "W_var_rel_err": relative_error(fv["gamma_hat"]),
        "W_var_amplitude": float(np.ptp(wv)),
        "W_var_significance_p": transition_significance(gamma, wv[None, :])["p_value"],
        "W_mean_curve": wm.tolist(),
        "W_var_curve": wv.tolist(),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--flat", default="data/processed/baseline_dataset_000_flat.npz")
    ap.add_argument("--out", default="results/statistical_analysis/morphology_study.json")
    ap.add_argument("--figures", default="figures/additional_validation/morphology_study")
    ap.add_argument("--epochs", type=int, default=50)
    args = ap.parse_args(argv)

    z = np.load(ROOT / args.flat)
    X_raw = z["flattened"].astype(np.float32)
    Y = torch.from_numpy(z["labels"].astype(np.int64))
    nclass = int(Y.max()) + 1
    gamma = class_gamma_grid(nclass)
    n = len(X_raw)
    print(f"[morph] dataset {X_raw.shape}, {nclass} classes", flush=True)

    # ---- diagnostic: does the input *scale* encode Gamma? ----
    s = X_raw.mean(axis=1)                      # per-sample mean spin
    lab = z["labels"]
    scale_rows = []
    for k in range(0, nclass, max(1, nclass // 10)):
        m = s[lab == k]
        scale_rows.append({"class": int(k + 1), "gamma": float(gamma[k]),
                           "mean_of_sample_mean": float(m.mean()),
                           "std_of_sample_mean": float(m.std()),
                           "mean_abs_sample_mean": float(np.abs(m).mean())})
    print("[morph] input-scale diagnostic (std of per-sample mean):",
          [round(r["std_of_sample_mean"], 4) for r in scale_rows], flush=True)

    variants = {}

    def add(name, desc, W2, acc, extra=None):
        rec = {"description": desc, "accuracy": acc}
        rec.update(evaluate(W2, gamma))
        if extra:
            rec.update(extra)
        variants[name] = rec
        print(f"[morph] {name:32s} cos={rec['adjacent_cosine_mean']:.3f} "
              f"hat_mean={rec['W_mean_gamma_hat']:.3f} "
              f"hat_var={rec['W_var_gamma_hat']:.3f} acc={acc:.3f}", flush=True)

    t0 = time.time()
    # ---------- H1: input representation ----------
    X = torch.from_numpy(X_raw)
    W2, acc = train_once(X, Y, {}, init="default", gamma=gamma,
                         epochs=args.epochs, nclass=nclass)
    add("A1_raw_spins", "paper representation z in {-1,+1}", W2, acc)

    # per-sample standardisation removes the Gamma-dependent input scale
    mu = X_raw.mean(axis=1, keepdims=True)
    sd = X_raw.std(axis=1, keepdims=True) + 1e-12
    Xz = torch.from_numpy(((X_raw - mu) / sd).astype(np.float32))
    W2, acc = train_once(Xz, Y, {}, init="default", gamma=gamma,
                         epochs=args.epochs, nclass=nclass)
    add("A2_per_sample_standardised",
        "each sample rescaled to zero mean/unit variance (kills scale channel)",
        W2, acc)

    # time-averaged configuration replicated over tau: removes all
    # imaginary-time information, keeps only the equilibrium-like snapshot
    L = int(round(np.sqrt(X_raw.shape[1])))
    tau = X_raw.shape[1] // L
    cfg = X_raw.reshape(n, tau, L).mean(axis=1)          # Eq.8 order: t*L+i
    Xt = torch.from_numpy(np.repeat(cfg, tau, axis=1).astype(np.float32))
    W2, acc = train_once(Xt, Y, {}, init="default", gamma=gamma,
                         epochs=args.epochs, nclass=nclass)
    add("A3_time_averaged_only",
        "imaginary-time average replicated over slices (no time information)",
        W2, acc)

    # ---------- H2: initialisation ----------
    W2, acc = train_once(X, Y, {}, init="coherent", gamma=gamma,
                         epochs=args.epochs, nclass=nclass)
    add("B1_coherent_init",
        "W2 rows initialised on a smooth tanh(gamma-1) ramp, then retrained",
        W2, acc)

    # same idea but with strong L2 so the ramp is not immediately destroyed
    W2, acc = train_once(X, Y, {}, init="coherent", gamma=gamma,
                         epochs=args.epochs, l2=1e-2, nclass=nclass)
    add("B2_coherent_init_strong_L2",
        "coherent init with lambda=1e-2 coupled L2", W2, acc)

    payload = {
        "dataset": args.flat, "epochs": args.epochs, "gamma": gamma.tolist(),
        "input_scale_diagnostic": scale_rows,
        "variants": variants,
        "seconds": time.time() - t0,
        "note": ("Structural criterion only: adjacent-class cosine of W2. "
                 "Gamma_hat is reported as a consequence, never as a target."),
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    _plot(payload, ROOT / args.figures)
    print(f"[morph] wrote {out}", flush=True)


def _plot(payload, path_base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gamma = np.asarray(payload["gamma"])
    v = payload["variants"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for name, r in v.items():
        axes[0].plot(gamma, r["W_mean_curve"], lw=1, label=name)
        axes[1].plot(gamma, r["W_var_curve"], lw=1, label=name)
    axes[0].set_ylabel(r"$W_{\mathrm{mean}}$")
    axes[1].set_ylabel(r"$W_{\mathrm{var}}$")
    for ax in axes[:2]:
        ax.axvline(1.0, color="k", ls=":", lw=1)
        ax.set_xlabel(r"$\bar{\Gamma}$")
        ax.legend(fontsize=6)
    names = list(v)
    axes[2].bar(range(len(names)), [v[k]["adjacent_cosine_mean"] for k in names],
                color=["C0" if n.startswith("A") else "C1" for n in names])
    axes[2].axhline(1.0, color="k", ls="--", lw=1,
                    label="coherent (paper-like)")
    axes[2].set_xticks(range(len(names)))
    axes[2].set_xticklabels(names, rotation=25, ha="right", fontsize=7)
    axes[2].set_ylabel("adjacent-class cosine of $W^{(2)}$")
    axes[2].legend(fontsize=7)
    fig.suptitle("Morphology study: is the missing coherence leakage (A) or "
                 "initialisation (B)?")
    path_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(path_base.with_suffix(f".{ext}"), dpi=250, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
