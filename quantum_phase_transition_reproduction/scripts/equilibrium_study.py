#!/usr/bin/env python
"""Equilibrium vs nonequilibrium sampling-length study (paper's secondary test).

For a list of Monte Carlo chain lengths this script regenerates datasets with
the *same* protocol as the baseline (independent random starts, no discarded
thermalization, final configuration recorded), trains the same MLP and
extracts W_mean/W_var. It answers the paper's question: does the weight
transition survive equilibration?

Nothing from the published paper enters the computation. Long runs that were
not executed are reported as not executed rather than extrapolated.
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

from src.dataset import generate_dataset, load_config  # noqa: E402
from src.fitting import fit_tanh  # noqa: E402
from src.monte_carlo import class_gamma_grid  # noqa: E402
from src.observables import weight_mean, weight_var  # noqa: E402
from src.statistics import transition_significance  # noqa: E402
from src.train import train_model  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/equilibrium.yaml")
    ap.add_argument("--steps", nargs="*", type=int, default=[500, 2000])
    ap.add_argument("--n-datasets", type=int, default=2)
    ap.add_argument("--out", default="results/statistical_analysis/equilibrium_study.json")
    ap.add_argument("--figures", default="figures/additional_validation/equilibrium_comparison")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    base = load_config(ROOT / args.config)
    nclass = int(base["physics"]["n_classes"])
    gammas = class_gamma_grid(nclass)
    records = []

    for steps in args.steps:
        cfg = json.loads(json.dumps(base))
        cfg["experiment"] = f"mcs{steps}"
        cfg["sampling"]["mc_steps_per_sample"] = int(steps)
        cfg["sampling"]["n_datasets"] = int(args.n_datasets)
        print(f"[study] steps={steps} datasets={args.n_datasets}", flush=True)
        wmeans, wvars = [], []
        for did in range(args.n_datasets):
            info = generate_dataset(cfg, dataset_id=did,
                                    output_dirs=cfg["output"], force=args.force)
            res = train_model(cfg, info["flat_path"], run_id=0, dataset_id=did,
                              output_dirs=cfg["output"], verbose=False)
            W2 = res["W2"]
            wmeans.append(weight_mean(W2))
            wvars.append(weight_var(W2))
        wmeans = np.asarray(wmeans)
        wvars = np.asarray(wvars)
        f_m = fit_tanh(gammas, wmeans.mean(axis=0))
        f_v = fit_tanh(gammas, wvars.mean(axis=0))
        rec = {
            "mc_steps": int(steps),
            "n_datasets": int(args.n_datasets),
            "W_mean_curve": wmeans.mean(axis=0).tolist(),
            "W_mean_sem": (wmeans.std(axis=0, ddof=1) / np.sqrt(len(wmeans))).tolist()
            if len(wmeans) > 1 else [0.0] * nclass,
            "W_var_curve": wvars.mean(axis=0).tolist(),
            "W_var_sem": (wvars.std(axis=0, ddof=1) / np.sqrt(len(wvars))).tolist()
            if len(wvars) > 1 else [0.0] * nclass,
            "W_mean_gamma_hat": f_m["gamma_hat"],
            "W_var_gamma_hat": f_v["gamma_hat"],
            "W_mean_amplitude": float(np.ptp(wmeans.mean(axis=0))),
            "W_var_amplitude": float(np.ptp(wvars.mean(axis=0))),
            "W_mean_r2": f_m["r_squared"],
            "W_var_r2": f_v["r_squared"],
            "W_mean_significance": transition_significance(gammas, wmeans),
            "W_var_significance": transition_significance(gammas, wvars),
        }
        records.append(rec)
        print(f"[study] steps={steps}: hat_mean={f_m['gamma_hat']:.3f} "
              f"hat_var={f_v['gamma_hat']:.3f} "
              f"amp_mean={rec['W_mean_amplitude']:.4e} "
              f"amp_var={rec['W_var_amplitude']:.3e}", flush=True)

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"gamma": gammas.tolist(), "records": records,
               "requested_steps_total": 10000,
               "note": ("The paper's 10000-MCS dataset was NOT run at full "
                        "scale (it needs ~35 min of Monte Carlo per dataset on "
                        "this machine and the 100-dataset protocol is out of "
                        "reach). The executed chain lengths are listed in "
                        "records.")}
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for rec in records:
        axes[0].errorbar(gammas, rec["W_mean_curve"], yerr=rec["W_mean_sem"],
                         fmt="o-", ms=2.5, lw=1, capsize=1.5,
                         label=f"{rec['mc_steps']} MCS")
        axes[1].errorbar(gammas, rec["W_var_curve"], yerr=rec["W_var_sem"],
                         fmt="o-", ms=2.5, lw=1, capsize=1.5,
                         label=f"{rec['mc_steps']} MCS")
    axes[0].set_ylabel(r"$W_{\mathrm{mean}}$")
    axes[1].set_ylabel(r"$W_{\mathrm{var}}$")
    for ax in axes:
        ax.axvline(1.0, color="gray", ls=":", lw=1.2)
        ax.set_xlabel(r"$\bar{\Gamma}$")
        ax.legend()
    axes[0].set_title("Mean of output weights vs relaxation length")
    axes[1].set_title("Variance of output weights vs relaxation length")
    figs = ROOT / args.figures
    figs.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(figs.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[study] wrote {out} and {figs}.png", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
