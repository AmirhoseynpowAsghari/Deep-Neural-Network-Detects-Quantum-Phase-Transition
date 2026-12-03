#!/usr/bin/env python
"""Controlled sensitivity experiments (kept separate from the baseline).

Each variant changes exactly one factor of the baseline and retrains the same
MLP on the *same* dataset, so differences come from the factor under test.
The factors that matter for the paper's claim are the ones that control how
much of the model's capacity ends up in the output weights:

    L2 coefficient, epochs, batch size, learning rate, hidden width,
    weight initialization, random seed.

For every variant the script records W_mean(Γ), W_var(Γ), the Eq. (19) fit,
the paired low/high significance test, and the classification accuracy.
Nothing is selected or discarded: all variants are written to one JSON file.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import load_config  # noqa: E402
from src.fitting import fit_tanh, relative_error  # noqa: E402
from src.monte_carlo import class_gamma_grid  # noqa: E402
from src.observables import weight_mean, weight_var  # noqa: E402
from src.statistics import transition_significance  # noqa: E402
from src.train import train_model  # noqa: E402

VARIANTS = [
    # (name, path into training config, value)
    ("l2_1e-5", ("l2_lambda",), 1e-5),
    ("l2_1e-3", ("l2_lambda",), 1e-3),
    ("l2_0", ("l2_lambda",), 0.0),
    ("epochs_10", ("epochs",), 10),
    ("epochs_25", ("epochs",), 25),
    ("epochs_100", ("epochs",), 100),
    ("batch_50", ("batch_size",), 50),
    ("batch_500", ("batch_size",), 500),
    ("lr_3e-4", ("learning_rate",), 3e-4),
    ("lr_3e-3", ("learning_rate",), 3e-3),
    ("hidden_500", ("hidden_size",), 500),
    ("init_he", ("weight_init",), "he_normal"),
    ("init_normal005", ("weight_init",), "normal_0.05"),
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sensitivity.yaml")
    ap.add_argument("--dataset-id", type=int, default=0)
    ap.add_argument("--out", default="results/statistical_analysis/sensitivity.json")
    ap.add_argument("--figures", default="figures/additional_validation/sensitivity")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args(argv)

    base = load_config(ROOT / args.config)
    nclass = int(base["physics"]["n_classes"])
    gammas = class_gamma_grid(nclass)
    flat = ROOT / base["output"]["processed_dir"] / \
        f"baseline_dataset_{args.dataset_id:03d}_flat.npz"
    if not flat.exists():
        raise SystemExit(f"missing {flat}; run the baseline data stage first")

    records = []
    variants = [v for v in VARIANTS if args.only is None or v[0] in args.only]
    # a pure-seed variant: same everything, different initialization seed
    for seed_offset in (1, 2, 3):
        variants.append((f"seed_{seed_offset}", ("__seed__",), seed_offset))

    for name, (key,), value in variants:
        cfg = json.loads(json.dumps(base))
        cfg["experiment"] = f"sens_{name}"
        cfg["training"]["run_id"] = 0
        if key == "__seed__":
            # train_model derives its seed from config seed and run_id
            cfg["seed"] = int(base["seed"]) + 104729 * int(value)
        else:
            cfg["training"][key] = value
        cfg["training"]["checkpoint_every"] = max(1, int(cfg["training"]["epochs"]))
        t0 = time.time()
        res = train_model(cfg, str(flat), run_id=0, dataset_id=0,
                          output_dirs=cfg["output"], verbose=False)
        W2 = res["W2"]
        wm = weight_mean(W2)
        wv = weight_var(W2)
        fm = fit_tanh(gammas, wm)
        fv = fit_tanh(gammas, wv)
        rec = {
            "variant": name,
            "changed": {key: value} if key != "__seed__" else {"seed_offset": value},
            "accuracy": res["summary"]["final_train_accuracy"],
            "train_ce": res["summary"]["final_train_ce"],
            "W_mean_gamma_hat": fm["gamma_hat"],
            "W_mean_rel_err": relative_error(fm["gamma_hat"]),
            "W_mean_r2": fm["r_squared"],
            "W_mean_amplitude": float(np.ptp(wm)),
            "W_mean_significance": transition_significance(gammas, wm[None, :]),
            "W_var_gamma_hat": fv["gamma_hat"],
            "W_var_rel_err": relative_error(fv["gamma_hat"]),
            "W_var_r2": fv["r_squared"],
            "W_var_amplitude": float(np.ptp(wv)),
            "W_var_significance": transition_significance(gammas, wv[None, :]),
            "W_mean_curve": wm.tolist(),
            "W_var_curve": wv.tolist(),
            "seconds": time.time() - t0,
        }
        records.append(rec)
        print(f"[sens] {name:16s} acc={rec['accuracy']:.3f} "
              f"hat_mean={fm['gamma_hat']:.3f} (amp {np.ptp(wm):.1e}) "
              f"hat_var={fv['gamma_hat']:.3f} (amp {np.ptp(wv):.1e}) "
              f"[{rec['seconds']:.0f}s]", flush=True)

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset_id": args.dataset_id,
        "dataset_note": ("All variants are trained on the SAME single Monte "
                         "Carlo dataset, so this isolates hyperparameter "
                         "effects from sampling noise."),
        "gamma": gammas.tolist(),
        "records": records,
        "summary": {
            "n_variants": len(records),
            "W_mean_gamma_hat_range": [min(r["W_mean_gamma_hat"] for r in records),
                                       max(r["W_mean_gamma_hat"] for r in records)],
            "W_var_gamma_hat_range": [min(r["W_var_gamma_hat"] for r in records),
                                      max(r["W_var_gamma_hat"] for r in records)],
            "W_mean_r2_range": [min(r["W_mean_r2"] for r in records),
                                max(r["W_mean_r2"] for r in records)],
            "W_var_r2_range": [min(r["W_var_r2"] for r in records),
                               max(r["W_var_r2"] for r in records)],
            "accuracy_range": [min(r["accuracy"] for r in records),
                               max(r["accuracy"] for r in records)],
        },
    }
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    _plot(payload, ROOT / args.figures)
    print(f"[sens] wrote {out}", flush=True)


def _plot(payload, path_base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gamma = np.asarray(payload["gamma"])
    recs = payload["records"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    cmap = plt.get_cmap("viridis")
    for i, r in enumerate(recs):
        c = cmap(i / max(len(recs) - 1, 1))
        axes[0].plot(gamma, r["W_mean_curve"], lw=1, color=c, label=r["variant"])
        axes[1].plot(gamma, r["W_var_curve"], lw=1, color=c, label=r["variant"])
    for ax, lab in zip(axes, (r"$W_{\mathrm{mean}}$", r"$W_{\mathrm{var}}$")):
        ax.axvline(1.0, color="k", ls=":", lw=1)
        ax.set_xlabel(r"$\bar{\Gamma}$")
        ax.set_ylabel(lab)
    axes[0].set_title("Weight mean: hyperparameter sensitivity")
    axes[1].set_title("Weight variance: hyperparameter sensitivity")
    axes[1].legend(fontsize=6, ncol=2)
    path_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(path_base.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    names = [r["variant"] for r in recs]
    x = np.arange(len(names))
    ax.bar(x - 0.2, [r["W_mean_gamma_hat"] for r in recs], 0.4, label=r"$\hat\Gamma$ from $W_{\rm mean}$")
    ax.bar(x + 0.2, [r["W_var_gamma_hat"] for r in recs], 0.4, label=r"$\hat\Gamma$ from $W_{\rm var}$")
    ax.axhline(1.0, color="k", ls="--", lw=1.2, label=r"$\Gamma_c=1$")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel(r"$\hat{\Gamma}$")
    ax.set_title("Estimated critical point across all sensitivity variants")
    ax.legend()
    out2 = path_base.parent / (path_base.name + "_gamma_hats")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out2.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
