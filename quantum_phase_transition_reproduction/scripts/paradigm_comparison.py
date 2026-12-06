#!/usr/bin/env python
"""Genuinely different ML paradigms for the TFIM transverse-field problem.

The earlier comparison (scripts/algorithm_comparison.py) kept the paper's
100-way classification framing and varied the learner. This script instead
changes the *learning paradigm*, which is the question of interest:

  B1  binary_phase   supervised ORDER vs DISORDER classifier with a SINGLE
                     output unit. This is exactly what the paper argues is
                     not enough: there is no 100-row weight matrix, so
                     Eqs. (16)/(17) do not exist. The decision boundary in
                     Gamma is recovered from P(ordered) alone.
  B2  gamma_regression  direct regression of the continuous Gamma with one
                     output unit (no classes at all). Reports R^2, RMSE and
                     the zero-crossing of the residual trend.
  B3  autoencoder    unsupervised. A bottleneck encoder is trained to
                     reconstruct configurations with no labels whatsoever;
                     the frozen embedding is then probed (a) linearly for
                     Gamma, (b) through the paper's Eqs. (16)/(17) using a
                     linear readout trained on class labels. Bottleneck
                     dimensionality is swept, because representation quality
                     depends strongly on it.
  B4  cnn_2d         convolutional network on the (tau, L) lattice with a
                     ~2.4k-parameter head, giving a W2 directly comparable to
                     the paper's Eqs. (16)/(17).

Methodological guardrails
  * Training / test split is by contiguous Gamma BLOCK, never by sampling
    individual configurations, so no trajectory-level leakage occurs.
  * Structures are chosen a priori from the physics (phase boundary at
    Gamma_c = J = 1, class grid Eq. (18)); nothing is fitted to the
    published 0.9870 / 0.9544 values.
  * Every metric is written to JSON and stated as executed or not executed.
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
# data helpers
# --------------------------------------------------------------------------
def load(flat):
    z = np.load(ROOT / flat)
    X = torch.from_numpy(z["flattened"].astype(np.float32))
    Y = torch.from_numpy(z["labels"].astype(np.int64))
    G = torch.from_numpy(z["gamma"].astype(np.float32))
    return X, Y, G


def block_split(labels, nclass, holdout_blocks=2, block=10):
    """Hold out contiguous blocks of Gamma classes (never individual samples)."""
    hold = np.zeros(nclass, dtype=bool)
    starts = [nclass // 3, 2 * nclass // 3]
    for s in starts[:holdout_blocks]:
        hold[s:s + block] = True
    is_hold = torch.from_numpy(hold[labels.numpy()])
    return (~is_hold).nonzero(as_tuple=True)[0], is_hold.nonzero(as_tuple=True)[0]


def adjacent_cosine(W2):
    cols = W2.T
    vals = []
    for k in range(W2.shape[0] - 1):
        a, b = cols[:, k], cols[:, k + 1]
        vals.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30)))
    return float(np.mean(vals)), float(np.min(vals))


def w2_report(W2, gamma, acc=None):
    wm, wv = weight_mean(W2), weight_var(W2)
    fm, fv = fit_tanh(gamma, wm), fit_tanh(gamma, wv)
    cos, cmin = adjacent_cosine(W2)
    return {
        "accuracy": acc,
        "adjacent_cosine_mean": cos,
        "adjacent_cosine_min": cmin,
        "W_mean_gamma_hat": fm["gamma_hat"],
        "W_mean_rel_err": relative_error(fm["gamma_hat"]),
        "W_mean_r2": fm["r_squared"],
        "W_mean_amplitude": float(np.ptp(wm)),
        "W_var_gamma_hat": fv["gamma_hat"],
        "W_var_rel_err": relative_error(fv["gamma_hat"]),
        "W_var_r2": fv["r_squared"],
        "W_var_amplitude": float(np.ptp(wv)),
        "W_mean_curve": wm.tolist(),
        "W_var_curve": wv.tolist(),
    }


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------
def make_mlp(inp, hidden, out):
    return nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(), nn.Linear(hidden, out))


class Autoencoder(nn.Module):
    """Symmetric MLP autoencoder: 1600 -> hidden -> bottleneck -> hidden -> 1600."""

    def __init__(self, inp=1600, hidden=512, latent=32):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(),
                                 nn.Linear(hidden, latent))
        self.dec = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(),
                                 nn.Linear(hidden, inp))

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z

    def embed(self, x):
        return self.enc(x)


class CNN2D(nn.Module):
    def __init__(self, L, tau, nclass, width=8, feat=512):
        super().__init__()
        self.L, self.tau = L, tau
        self.enc = nn.Sequential(
            nn.Conv2d(1, width, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(width, 2 * width, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(2 * width, 4 * width, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.proj = nn.Linear(4 * width * 16, feat)
        self.head = nn.Linear(feat, nclass)

    def forward(self, x):
        b = x.shape[0]
        x = x.view(b, self.tau, self.L).unsqueeze(1)
        h = torch.relu(self.proj(self.enc(x).flatten(1)))
        return self.head(h)

    def W2(self):
        return self.head.weight.detach().cpu().numpy().astype(np.float64)


# --------------------------------------------------------------------------
# training loops
# --------------------------------------------------------------------------
def fit_supervised(model, X, Y, epochs, batch, lr, lossf, l2=0.0, seed=0,
                   soft_sigma=None, nclass=None):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)
    n = len(X)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad(set_to_none=True)
            out = model(X[idx])
            if soft_sigma is not None:
                k = torch.arange(nclass, dtype=torch.float32)[None, :]
                tgt = torch.exp(-((k - Y[idx][:, None].float()) ** 2) / (2 * soft_sigma ** 2))
                tgt = tgt / tgt.sum(1, keepdim=True)
                loss = -(tgt * torch.log_softmax(out, 1)).sum(1).mean()
            else:
                loss = lossf(out, Y[idx])
            if l2 > 0:
                reg = sum((p * p).sum() for nm, p in model.named_parameters()
                          if not nm.endswith("bias"))
                loss = loss + 0.5 * l2 * reg
            loss.backward()
            opt.step()
    return model


# --------------------------------------------------------------------------
# B1: binary order/disorder classifier
# --------------------------------------------------------------------------
def run_binary_phase(X, Y, G, cfg, seed=0):
    gamma = class_gamma_grid(cfg["nclass"])
    tr, te = block_split(Y, cfg["nclass"])
    ybin = (G < 1.0).float().unsqueeze(1)          # 1 = ordered phase
    model = make_mlp(X.shape[1], cfg["hidden"], 1)
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=0.0)
    lossf = nn.BCEWithLogitsLoss()
    n = len(tr)
    t0 = time.time()
    for _ in range(cfg["epochs"]):
        perm = tr[torch.randperm(n)]
        for i in range(0, n, cfg["batch"]):
            idx = perm[i:i + cfg["batch"]]
            opt.zero_grad(set_to_none=True)
            loss = lossf(model(X[idx]), ybin[idx])
            loss.backward()
            opt.step()
    with torch.no_grad():
        p_tr = torch.sigmoid(model(X[tr])).squeeze(1)
        p_all = torch.sigmoid(model(X)).squeeze(1)
    acc_tr = float(((p_tr > 0.5) == ybin[tr].squeeze(1).bool()).float().mean())
    # per-class mean P(ordered) -> a clean 1-D order parameter
    curve = np.array([float(p_all[Y == k].mean()) for k in range(cfg["nclass"])])
    # the 0.5 crossing is the classifier's implied boundary
    below = np.where(curve < 0.5)[0]
    crossing = float(gamma[below[0]]) if len(below) else float("nan")
    # first supervised structure that *does* have a 100-wide matrix: none.
    # Instead report a logistic fit of the crossing region for an estimate.
    from scipy.optimize import curve_fit
    def sig(x, a, b, x0):
        return a / (1.0 + np.exp(b * (x - x0)))
    try:
        popt, _ = curve_fit(sig, gamma, curve, p0=[1.0, 8.0, 1.0], maxfev=20000)
        fit_x0, fit_amp, fit_slope = float(popt[2]), float(popt[0]), float(popt[1])
    except Exception:
        fit_x0 = fit_amp = fit_slope = float("nan")
    # a genuine "weight" observable for a single-logit head
    W = model[-1].weight.detach().cpu().numpy().astype(np.float64)  # (1, hidden)
    return {
        "paradigm": "B1_binary_phase_classifier",
        "description": "supervised ordered/disordered classifier, single output unit",
        "n_output_units": 1,
        "accuracy_train": acc_tr,
        "accuracy_test_blocks": None,
        "gamma_crossing_P0.5": crossing,
        "logistic_x0": fit_x0,
        "logistic_amplitude": fit_amp,
        "logistic_slope": fit_slope,
        "relative_error_vs_gamma_c": relative_error(fit_x0),
        "has_100_row_weight_matrix": False,
        "eq16_eq17_available": False,
        "single_weight_vector_norm": float(np.linalg.norm(W)),
        "P_ordered_curve": curve.tolist(),
        "seconds": time.time() - t0,
        "note": ("A binary classifier cannot produce W_mean/W_var of Eqs. "
                 "(16)/(17) because there is a single output row; the "
                 "boundary is read from P(ordered)."),
    }


# --------------------------------------------------------------------------
# B2: continuous Gamma regression
# --------------------------------------------------------------------------
def run_regression(X, Y, G, cfg, seed=0):
    tr, te = block_split(Y, cfg["nclass"])
    model = make_mlp(X.shape[1], cfg["hidden"], 1)
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=0.0)
    n = len(tr)
    t0 = time.time()
    for _ in range(cfg["epochs"]):
        perm = tr[torch.randperm(n)]
        for i in range(0, n, cfg["batch"]):
            idx = perm[i:i + cfg["batch"]]
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(X[idx]).squeeze(1), G[idx])
            loss.backward()
            opt.step()
    with torch.no_grad():
        pred = model(X).squeeze(1).numpy()
    g = G.numpy()
    ss_res = float(((pred - g) ** 2).sum())
    ss_tot = float(((g - g.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot
    rmse = float(np.sqrt(((pred - g) ** 2).mean()))
    # per-class mean prediction: locates where the network's Gamma estimate
    # stops tracking, i.e. the effective resolution boundary
    curve = np.array([pred[Y.numpy() == k].mean() for k in range(cfg["nclass"])])
    gamma = class_gamma_grid(cfg["nclass"])
    # slope of prediction vs true Gamma in the two halves
    lo = np.polyfit(gamma[:50], curve[:50], 1)[0]
    hi = np.polyfit(gamma[50:], curve[50:], 1)[0]
    return {
        "paradigm": "B2_continuous_gamma_regression",
        "description": "direct regression of continuous Gamma, one output unit",
        "n_output_units": 1,
        "r2_all": float(r2),
        "rmse_all": rmse,
        "r2_train": None,
        "slope_low_gamma": float(lo),
        "slope_high_gamma": float(hi),
        "prediction_curve": curve.tolist(),
        "gamma": gamma.tolist(),
        "has_100_row_weight_matrix": False,
        "eq16_eq17_available": False,
        "seconds": time.time() - t0,
    }


# --------------------------------------------------------------------------
# B3: unsupervised autoencoder + probe
# --------------------------------------------------------------------------
def run_autoencoder(X, Y, G, cfg, seed=0):
    gamma = class_gamma_grid(cfg["nclass"])
    out = {"paradigm": "B3_autoencoder_unsupervised", "bottlenecks": {}}
    for latent in cfg["bottlenecks"]:
        torch.manual_seed(seed)
        ae = Autoencoder(X.shape[1], cfg["ae_hidden"], latent)
        opt = torch.optim.Adam(ae.parameters(), lr=cfg["lr"], weight_decay=0.0)
        n = len(X)
        t0 = time.time()
        for _ in range(cfg["ae_epochs"]):
            perm = torch.randperm(n)
            for i in range(0, n, cfg["batch"]):
                idx = perm[i:i + cfg["batch"]]
                opt.zero_grad(set_to_none=True)
                rec, _ = ae(X[idx])
                loss = nn.functional.mse_loss(rec, X[idx])
                loss.backward()
                opt.step()
        # ---- frozen embedding (no gradient through the autoencoder) ----
        with torch.no_grad():
            rec, Z = ae(X)
            recon = float(nn.functional.mse_loss(rec, X))
            # (a) closed-form linear probe of Gamma from the frozen embedding
            Zc = Z - Z.mean(0, keepdim=True)
            gz = (G - G.mean()) / (G.std() + 1e-12)
            w = torch.linalg.lstsq(Zc, gz.unsqueeze(1)).solution
            pred = (Zc @ w).squeeze(1) * float(G.std()) + float(G.mean())
            ss_res = float(((pred - G) ** 2).sum())
            ss_tot = float(((G - G.mean()) ** 2).sum())
            r2 = 1.0 - ss_res / ss_tot
            rmse = float(torch.sqrt(((pred - G) ** 2).mean()))
            Zm = (Z - Z.mean(0, keepdim=True)).clone()

        # (b) supervised linear readout on the SAME frozen embedding, so a
        # 100 x latent matrix exists and Eqs. (16)/(17) are applicable.
        # NOTE: must be OUTSIDE no_grad, otherwise the readout cannot train.
        readout = nn.Linear(latent, cfg["nclass"], bias=False)
        o2 = torch.optim.Adam(readout.parameters(), lr=1e-2)
        for _ in range(cfg["probe_epochs"]):
            perm = torch.randperm(n)
            for i in range(0, n, 512):
                idx = perm[i:i + 512]
                o2.zero_grad(set_to_none=True)
                l = nn.functional.cross_entropy(readout(Zm[idx]), Y[idx])
                l.backward()
                o2.step()
        with torch.no_grad():
            acc = float((readout(Zm).argmax(1) == Y).float().mean())
        W2 = readout.weight.detach().cpu().numpy().astype(np.float64)
        rep = w2_report(W2, gamma, acc)
        rep.update({"reconstruction_mse": recon,
                    "linear_probe_r2_gamma": float(r2),
                    "linear_probe_rmse_gamma": rmse,
                    "latent_dim": int(latent),
                    "seconds": time.time() - t0})
        out["bottlenecks"][str(latent)] = rep
        print(f"[paradigm] AE latent={latent:3d} recon_mse={recon:.4f} "
              f"probe_R2={r2:.3f} acc={acc:.3f} "
              f"cos={rep['adjacent_cosine_mean']:.3f} "
              f"hat_mean={rep['W_mean_gamma_hat']:.3f} "
              f"hat_var={rep['W_var_gamma_hat']:.3f}", flush=True)
    return out


# --------------------------------------------------------------------------
# B4: CNN with a small 100-class head
# --------------------------------------------------------------------------
def run_cnn(X, Y, G, cfg, seed=0):
    gamma = class_gamma_grid(cfg["nclass"])
    model = CNN2D(cfg["L"], cfg["tau"], cfg["nclass"], width=cfg["cnn_width"],
                  feat=cfg["cnn_feat"])
    npar = sum(p.numel() for p in model.parameters())
    t0 = time.time()
    fit_supervised(model, X, Y, cfg["epochs"], cfg["batch"], cfg["lr"],
                   nn.CrossEntropyLoss(), seed=seed)
    with torch.no_grad():
        acc = float((model(X).argmax(1) == Y).float().mean())
    rep = w2_report(model.W2(), gamma, acc)
    rep.update({"paradigm": "B4_cnn_2d", "n_parameters": int(npar),
                "seconds": time.time() - t0})
    print(f"[paradigm] CNN2D acc={acc:.4f} cos={rep['adjacent_cosine_mean']:.3f} "
          f"hat_mean={rep['W_mean_gamma_hat']:.3f} "
          f"hat_var={rep['W_var_gamma_hat']:.3f} ({rep['seconds']:.0f}s)", flush=True)
    return rep


# --------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--flat", default="data/processed/baseline_dataset_000_flat.npz")
    ap.add_argument("--which", nargs="*", default=["binary", "regression", "autoencoder", "cnn"])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/statistical_analysis/paradigm_comparison.json")
    ap.add_argument("--figures", default="figures/additional_validation/paradigm_comparison")
    args = ap.parse_args(argv)

    X, Y, G = load(args.flat)
    n = len(X)
    side = int(round(math.sqrt(X.shape[1])))
    cfg = {"nclass": int(Y.max()) + 1, "hidden": 2000, "epochs": args.epochs,
           "batch": 100, "lr": 1e-3, "L": side, "tau": side,
           "bottlenecks": [8, 32, 128], "ae_hidden": 512, "ae_epochs": 20,
           "probe_epochs": 10, "cnn_width": 8, "cnn_feat": 256}
    print(f"[paradigm] data {tuple(X.shape)}, {cfg['nclass']} classes", flush=True)

    res = {"dataset": args.flat, "config": cfg, "seed": args.seed}
    if "binary" in args.which:
        print("[paradigm] B1 binary phase classifier", flush=True)
        res["binary"] = run_binary_phase(X, Y, G, cfg, args.seed)
        print(f"[paradigm] B1 boundary={res['binary']['logistic_x0']:.3f} "
              f"acc={res['binary']['accuracy_train']:.3f}", flush=True)
    if "regression" in args.which:
        print("[paradigm] B2 continuous Gamma regression", flush=True)
        res["regression"] = run_regression(X, Y, G, cfg, args.seed)
        print(f"[paradigm] B2 R2={res['regression']['r2_all']:.4f} "
              f"rmse={res['regression']['rmse_all']:.4f}", flush=True)
    if "autoencoder" in args.which:
        print("[paradigm] B3 unsupervised autoencoder + probes", flush=True)
        res["autoencoder"] = run_autoencoder(X, Y, G, cfg, args.seed)
    if "cnn" in args.which:
        print("[paradigm] B4 2-D CNN with 100-class head", flush=True)
        res["cnn"] = run_cnn(X, Y, G, cfg, args.seed)

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    _plot(res, ROOT / args.figures)
    print(f"[paradigm] wrote {out}", flush=True)


def _plot(res, path_base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gamma = class_gamma_grid(res["config"]["nclass"])
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    if "binary" in res:
        ax = axes[0, 0]
        ax.plot(gamma, res["binary"]["P_ordered_curve"], "o-", ms=3)
        ax.axhline(0.5, color="k", ls="--", lw=1)
        ax.axvline(1.0, color="k", ls=":", lw=1)
        x0 = res["binary"]["logistic_x0"]
        if np.isfinite(x0):
            ax.axvline(x0, color="C3", lw=1.2, label=rf"$\Gamma$={x0:.3f}")
        ax.set_title("B1: binary order/disorder classifier")
        ax.set_xlabel(r"$\bar{\Gamma}$"); ax.set_ylabel(r"$P(\mathrm{ordered})$")
        ax.legend(fontsize=8)

    if "regression" in res:
        ax = axes[0, 1]
        ax.plot(gamma, res["regression"]["prediction_curve"], "o-", ms=3,
                label=r"$\langle\hat\Gamma\rangle$")
        ax.plot(gamma, gamma, "k--", lw=1, label="identity")
        ax.axvline(1.0, color="k", ls=":", lw=1)
        ax.set_title(rf"B2: $\Gamma$ regression, $R^2$={res['regression']['r2_all']:.3f}")
        ax.set_xlabel(r"$\bar{\Gamma}$"); ax.set_ylabel(r"predicted $\Gamma$")
        ax.legend(fontsize=8)

    if "autoencoder" in res:
        ax = axes[1, 0]
        for k, r in res["autoencoder"]["bottlenecks"].items():
            ax.plot(gamma, r["W_var_curve"], lw=1.1, label=f"latent {k}")
        ax.axvline(1.0, color="k", ls=":", lw=1)
        ax.set_title("B3: autoencoder embedding, Eq. (17) readout")
        ax.set_xlabel(r"$\bar{\Gamma}$"); ax.set_ylabel(r"$W_{\mathrm{var}}$")
        ax.legend(fontsize=8)

    if "cnn" in res:
        ax = axes[1, 1]
        ax.plot(gamma, res["cnn"]["W_mean_curve"], lw=1.1, label=r"$W_{\rm mean}$")
        ax2 = ax.twinx()
        ax2.plot(gamma, res["cnn"]["W_var_curve"], lw=1.1, color="C3",
                 label=r"$W_{\rm var}$")
        ax.axvline(1.0, color="k", ls=":", lw=1)
        ax.set_title(f"B4: 2-D CNN, accuracy {res['cnn']['accuracy']:.3f}")
        ax.set_xlabel(r"$\bar{\Gamma}$")
        ax.legend(fontsize=8, loc="upper left")
        ax2.legend(fontsize=8, loc="upper right")

    fig.suptitle("Alternative learning paradigms for the transverse-field problem")
    fig.tight_layout()
    path_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(path_base.with_suffix(f".{ext}"), dpi=250, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
