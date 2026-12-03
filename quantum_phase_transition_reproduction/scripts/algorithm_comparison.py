#!/usr/bin/env python
"""Compare ML algorithms for the transverse-field-classification task.

Motivation. The baseline MLP fits each Gamma class with a nearly independent
output-layer weight row (adjacent-class cosine ~0.10), which is what destroys
W_mean and the Figure-1 morphology. The obvious scientific question is whether
a *better-suited* algorithm fixes that.

Design. All variants are trained on the SAME Monte Carlo dataset and judged by
the same structural criterion (adjacent-class cosine of the hidden->output
weight matrix) plus accuracy and the Eqs. (16)/(17) estimators. Structural
criterion is primary; Gamma_hat is a consequence, never a target.

Variants
  baseline_mlp      the paper's network, cross-entropy on one-hot labels
  label_smoothing   soft targets spread over neighbouring classes; the classes
                    are ORDERED in Gamma, so a peaked target that leaks into
                    neighbours explicitly rewards smooth class-to-class weights
  mixup             interpolates samples and targets, a strong smoothness prior
  cnn1d             convolutional encoder respecting lattice translation /
                    time structure, with the same 100-class head (so Eqs. 16/17
                    remain directly comparable to the MLP)
  sgd_cosine        SGD + momentum with cosine annealing instead of Adam
  w2_only_decay     much stronger decay applied ONLY to the output layer, which
                    directly shrinks the observable that is misbehaving
  ordinal_soft      very wide Gaussian targets (sigma ~ 8 classes): an almost
                    ordinal formulation while keeping 100 outputs

Usage:
  python scripts/algorithm_comparison.py --variants baseline_mlp cnn1d
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fitting import fit_tanh, relative_error  # noqa: E402
from src.monte_carlo import class_gamma_grid  # noqa: E402
from src.observables import weight_mean, weight_var  # noqa: E402
from src.statistics import transition_significance  # noqa: E402


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------
def mlp(inp, hidden, nclass):
    return nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(),
                         nn.Linear(hidden, nclass))


class CNN1D(nn.Module):
    """Small conv encoder on the (tau, L) configuration, 100-class head."""

    def __init__(self, L=40, tau=40, nclass=100, width=8, feat=1600):
        super().__init__()
        self.L, self.tau = L, tau
        self.enc = nn.Sequential(
            nn.Conv2d(1, width, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                      # (w, tau/2, L/2)
            nn.Conv2d(width, 2 * width, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                      # (2w, tau/4, L/4)
            nn.Conv2d(2 * width, 4 * width, 3, padding=1), nn.ReLU(),
        )
        flat = 4 * width * (tau // 4) * (L // 4)
        self.proj = nn.Linear(flat, feat)
        self.head = nn.Linear(feat, nclass)

    def forward(self, x):
        # x: (n, tau*L) in Eq. (8) order -> (n, 1, tau, L)
        b = x.shape[0]
        x = x.view(b, self.tau, self.L).unsqueeze(1)
        h = torch.relu(self.proj(self.enc(x).flatten(1)))
        return self.head(h)

    def W2(self):
        return self.head.weight.detach().cpu().numpy().astype(np.float64)


def get_W2(model):
    if isinstance(model, CNN1D):
        return model.W2()
    if isinstance(model, nn.Sequential):
        return model[-1].weight.detach().cpu().numpy().astype(np.float64)
    raise TypeError(type(model))


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def adjacent_cosine(W2):
    cols = W2.T
    vals = []
    for k in range(W2.shape[0] - 1):
        a, b = cols[:, k], cols[:, k + 1]
        vals.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30)))
    return float(np.mean(vals)), float(np.min(vals))


def evaluate(W2, gamma, acc, seconds, n_params):
    wm, wv = weight_mean(W2), weight_var(W2)
    fm, fv = fit_tanh(gamma, wm), fit_tanh(gamma, wv)
    cos, cos_min = adjacent_cosine(W2)
    return {
        "accuracy": acc,
        "n_parameters": int(n_params),
        "seconds": seconds,
        "adjacent_cosine_mean": cos,
        "adjacent_cosine_min": cos_min,
        "W_mean_gamma_hat": fm["gamma_hat"],
        "W_mean_rel_err": relative_error(fm["gamma_hat"]),
        "W_mean_r2": fm["r_squared"],
        "W_mean_amplitude": float(np.ptp(wm)),
        "W_mean_significance_p": transition_significance(gamma, wm[None, :])["p_value"],
        "W_var_gamma_hat": fv["gamma_hat"],
        "W_var_rel_err": relative_error(fv["gamma_hat"]),
        "W_var_r2": fv["r_squared"],
        "W_var_amplitude": float(np.ptp(wv)),
        "W_var_significance_p": transition_significance(gamma, wv[None, :])["p_value"],
        "W_mean_curve": wm.tolist(),
        "W_var_curve": wv.tolist(),
    }


def soft_targets(y, nclass, sigma, smoothing=0.0):
    """Gaussian soft labels centred on y, plus optional uniform mixing."""
    k = torch.arange(nclass, dtype=torch.float32, device=y.device)[None, :]
    t = torch.exp(-((k - y[:, None].float()) ** 2) / (2.0 * sigma ** 2))
    t = t / t.sum(dim=1, keepdim=True)
    if smoothing > 0:
        t = (1 - smoothing) * t + smoothing / nclass
    return t


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------
def train(variant, X, Y, gamma, cfg, seed=0, verbose=True):
    torch.manual_seed(seed)
    n, inp = X.shape
    nclass = int(cfg["nclass"])
    hidden, epochs, batch = cfg["hidden"], cfg["epochs"], cfg["batch"]
    lr = cfg["lr"]

    if variant == "cnn1d":
        model = CNN1D(cfg["L"], cfg["tau"], nclass, width=cfg.get("cnn_width", 8),
                      feat=cfg.get("cnn_feat", 1600))
    else:
        model = mlp(inp, hidden, nclass)

    n_params = sum(p.numel() for p in model.parameters())

    if variant == "sgd_cosine":
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)
        sched = None

    l2 = cfg["l2"]
    l2_w2 = cfg.get("l2_w2", l2)
    lossf = nn.CrossEntropyLoss()

    def output_params(m):
        if isinstance(m, CNN1D):
            return m.head.weight
        return m[-1].weight

    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            xb, yb = X[idx], Y[idx]
            opt.zero_grad(set_to_none=True)

            if variant == "mixup":
                lam = float(np.random.beta(0.4, 0.4))
                j = torch.randperm(len(idx))
                xb = lam * xb + (1 - lam) * X[idx][j]
                logits = model(xb)
                loss = (lam * lossf(logits, yb)
                        + (1 - lam) * lossf(logits, Y[idx][j]))
            elif variant in ("label_smoothing", "ordinal_soft"):
                sigma = 1.5 if variant == "label_smoothing" else 8.0
                tgt = soft_targets(yb, nclass, sigma,
                                   smoothing=0.05 if variant == "label_smoothing" else 0.0)
                logits = model(xb)
                loss = -(tgt * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()
            else:
                loss = lossf(model(xb), yb)

            if l2 > 0 or l2_w2 > 0:
                others = sum((p * p).sum() for nm, p in model.named_parameters()
                             if not nm.endswith("bias") and p is not output_params(model))
                reg = 0.5 * l2 * others + 0.5 * l2_w2 * (output_params(model) ** 2).sum()
                loss = loss + reg
            loss.backward()
            opt.step()
        if sched is not None:
            sched.step()

    with torch.no_grad():
        model.eval()
        acc = float((model(X).argmax(1) == Y).float().mean())
    return get_W2(model), acc, time.time() - t0, n_params


VARIANTS = {
    "baseline_mlp": "paper network, one-hot cross-entropy",
    "label_smoothing": "Gaussian soft targets over neighbouring classes (sigma=1.5)",
    "ordinal_soft": "wide Gaussian targets (sigma=8), near-ordinal formulation",
    "mixup": "mixup interpolation of samples and targets",
    "cnn1d": "conv encoder on the (tau,L) lattice with the same 100-class head",
    "sgd_cosine": "SGD + momentum with cosine annealing",
    "w2_only_decay": "Adam with strong decay on the output layer only (lambda=0.1)",
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--flat", default="data/processed/baseline_dataset_000_flat.npz")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--hidden", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--l2", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/statistical_analysis/algorithm_comparison.json")
    ap.add_argument("--figures", default="figures/additional_validation/algorithm_comparison")
    args = ap.parse_args(argv)

    z = np.load(ROOT / args.flat)
    X = torch.from_numpy(z["flattened"].astype(np.float32))
    Y = torch.from_numpy(z["labels"].astype(np.int64))
    nclass = int(Y.max()) + 1
    gamma = class_gamma_grid(nclass)
    L = tau = int(round(math.sqrt(X.shape[1])))
    cfg = {"nclass": nclass, "hidden": args.hidden, "epochs": args.epochs,
           "batch": args.batch, "lr": args.lr, "l2": args.l2, "L": L, "tau": tau}

    records = {}
    for v in args.variants:
        if v not in VARIANTS:
            raise SystemExit(f"unknown variant {v}")
        c = dict(cfg)
        if v == "w2_only_decay":
            c["l2_w2"] = 0.1
        print(f"[algo] {v}: {VARIANTS[v]}", flush=True)
        W2, acc, secs, npar = train(v, X, Y, gamma, c, seed=args.seed)
        rec = evaluate(W2, gamma, acc, secs, npar)
        rec["description"] = VARIANTS[v]
        records[v] = rec
        print(f"[algo] {v:18s} cos={rec['adjacent_cosine_mean']:.3f} "
              f"acc={acc:.4f} hat_mean={rec['W_mean_gamma_hat']:.3f} "
              f"hat_var={rec['W_var_gamma_hat']:.3f} "
              f"W2={W2.shape} ({secs:.0f}s)", flush=True)

    payload = {"dataset": args.flat, "config": cfg, "gamma": gamma.tolist(),
               "variants": records,
               "criterion": ("adjacent-class cosine of W2 is the primary, "
                             "structural criterion; Gamma_hat is a "
                             "consequence, never a target")}
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    _plot(payload, ROOT / args.figures)
    print(f"[algo] wrote {out}", flush=True)


def _plot(payload, path_base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gamma = np.asarray(payload["gamma"])
    V = payload["variants"]
    n = len(V)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
    cmap = plt.get_cmap("tab10")
    for i, (name, r) in enumerate(V.items()):
        axes[0].plot(gamma, r["W_mean_curve"], lw=1.1, color=cmap(i % 10), label=name)
        axes[1].plot(gamma, r["W_var_curve"], lw=1.1, color=cmap(i % 10), label=name)
    axes[0].set_ylabel(r"$W_{\mathrm{mean}}$")
    axes[1].set_ylabel(r"$W_{\mathrm{var}}$")
    for ax in axes[:2]:
        ax.axvline(1.0, color="k", ls=":", lw=1)
        ax.set_xlabel(r"$\bar{\Gamma}$")
        ax.legend(fontsize=6)
    names = list(V)
    axes[2].barh(range(n), [V[k]["adjacent_cosine_mean"] for k in names],
                 color=[cmap(i % 10) for i in range(n)])
    axes[2].axvline(1.0, color="k", ls="--", lw=1, label="coherent (paper-like)")
    axes[2].set_yticks(range(n))
    axes[2].set_yticklabels(names, fontsize=8)
    axes[2].set_xlabel("adjacent-class cosine of $W^{(2)}$")
    axes[2].legend(fontsize=7)
    axes[2].set_xlim(0, 1.05)
    fig.suptitle("Algorithm comparison: does a better-suited learner give a "
                 "coherent, paper-like weight matrix?")
    path_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(path_base.with_suffix(f".{ext}"), dpi=250, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
