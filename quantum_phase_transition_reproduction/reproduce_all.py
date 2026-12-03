#!/usr/bin/env python
"""Single-command reproduction driver.

    python reproduce_all.py --config configs/baseline.yaml
    python reproduce_all.py --config configs/baseline.yaml --mode test
    python reproduce_all.py --config configs/baseline.yaml --mode full
    python reproduce_all.py --config configs/equilibrium.yaml --stages data train analysis figures

Stages (all resumable; existing artifacts are reused unless --force):
    data        generate Monte Carlo datasets
    train       train the 1600-2000-100 MLP on each dataset
    analysis    W_mean / W_var, tanh fits, ensemble statistics, comparison table
    figures     Figures 1-3 plus original-vs-reproduced comparisons
    validation  exact enumeration, exact diagonalization, relaxation, autocorrelation
    report      scientific report (Markdown) from the computed results
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.dataset import (environment_info, generate_dataset, load_config,  # noqa: E402
                         load_raw)
from src.fitting import fit_tanh, relative_error  # noqa: E402
from src.monte_carlo import class_gamma_grid  # noqa: E402
from src.observables import weight_mean, weight_var  # noqa: E402
from src.statistics import (analyze_observable, collect_weight_observables,  # noqa: E402
                           comparison_table, save_analysis_json,
                           save_observables_csv, transition_significance)
from src import plotting  # noqa: E402

ALL_STAGES = ["data", "train", "analysis", "figures", "validation", "report"]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def apply_mode(config: dict, mode: str) -> dict:
    """Scale the experiment down for smoke tests; never silently for full runs."""
    config = json.loads(json.dumps(config))  # deep copy
    if mode == "test":
        config["experiment"] = config.get("experiment", "baseline") + "_test"
        config["physics"]["L"] = 8
        config["physics"]["tau"] = 8
        config["physics"]["n_classes"] = 10
        config["physics"]["gamma_min"] = 0.1
        config["physics"]["gamma_max"] = 1.9
        config["sampling"]["n_samples_per_class"] = 20
        config["sampling"]["mc_steps_per_sample"] = 20
        config["sampling"]["n_datasets"] = 1
        config["training"]["input_size"] = 64
        config["training"]["hidden_size"] = 64
        config["training"]["output_size"] = 10
        config["training"]["epochs"] = 3
        config["training"]["batch_size"] = 20
        config["training"]["checkpoint_every"] = 1
        config["analysis"]["n_bootstrap"] = 50
        config["reduced_scale"] = True
    else:
        config["reduced_scale"] = False
    return config


def run_dirs(config: dict) -> dict:
    out = config["output"]
    d = {k: Path(v) for k, v in out.items()}
    for p in d.values():
        p.mkdir(parents=True, exist_ok=True)
    return d


def n_datasets(config: dict) -> int:
    return int(config["sampling"].get("n_datasets", 1))


# --------------------------------------------------------------------------
# stages
# --------------------------------------------------------------------------
def stage_data(config, dirs, force=False):
    info = []
    for did in range(n_datasets(config)):
        log(f"data: dataset {did}")
        info.append(generate_dataset(config, dataset_id=did,
                                     output_dirs=config["output"], force=force))
    return info


def stage_train(config, dirs, force=False):
    from src.train import train_model
    results = []
    for did in range(n_datasets(config)):
        tag = f"{config['experiment']}_dataset_{did:03d}"
        flat = dirs["processed_dir"] / f"{tag}_flat.npz"
        if not flat.exists():
            raise FileNotFoundError(f"missing dataset {flat}; run the data stage")
        run_id = int(config["training"].get("run_id", 0))
        wpath = dirs["results_dir"] / "network_weights" / f"{tag}_run_{run_id:03d}_weights.npz"
        mpath = dirs["results_dir"] / "training_metrics" / f"{tag}_run_{run_id:03d}.json"
        if wpath.exists() and mpath.exists() and not force:
            log(f"train: [resume] {tag} already trained")
            with open(mpath, encoding="utf-8") as fh:
                results.append(json.load(fh)["summary"])
            continue
        log(f"train: {tag}")
        res = train_model(config, str(flat), run_id=run_id, dataset_id=did,
                          output_dirs=config["output"], verbose=True)
        results.append(res["summary"])
    return results


def stage_analysis(config, dirs, force=False):
    exp = config["experiment"]
    nclass = int(config["physics"]["n_classes"])
    gamma = class_gamma_grid(nclass)
    wdir = dirs["results_dir"] / "network_weights"
    files = sorted(wdir.glob(f"{exp}_dataset_*_run_*_weights.npz"))
    if not files:
        raise FileNotFoundError("no trained weights found; run the train stage")
    if len(files) != n_datasets(config):
        log(f"analysis: WARNING {len(files)} weight files but "
            f"{n_datasets(config)} datasets configured")
    W_mean, W_var = collect_weight_observables(files, nclass)
    log(f"analysis: {len(files)} trained networks")

    resdir = dirs["results_dir"]
    save_observables_csv(resdir / "statistical_analysis" / f"{exp}_W_mean_per_run.csv",
                         gamma, W_mean, "W_mean")
    save_observables_csv(resdir / "statistical_analysis" / f"{exp}_W_var_per_run.csv",
                         gamma, W_var, "W_var")

    payload = {"experiment": exp, "observables": {}}
    for name, runs in (("W_mean", W_mean), ("W_var", W_var)):
        ana = analyze_observable(
            gamma, runs,
            ci_level=float(config["analysis"]["ci_level"]),
            n_bootstrap=int(config["analysis"]["n_bootstrap"]),
            seed=int(config["seed"]))
        sig = transition_significance(gamma, runs)
        ana["transition_significance"] = sig
        payload["observables"][name] = ana
        log(f"analysis: {name}: low/high level difference="
            f"{sig['difference_mean']:+.3e} (p={sig['p_value']:.3g}, n={sig['n_runs']})")
        f = ana["fit_ensemble_mean_unweighted"]
        log(f"analysis: {name}: Gamma_hat={f['gamma_hat']:.4f} "
            f"(+-{f['gamma_hat_stderr']:.4f}), rel.err={f['relative_error_percent']:.2f}%")

    # network-level weight statistics (Fig. 1 support data)
    W2 = np.load(files[0])["W2"]
    payload["W2_summary"] = {
        "shape": list(W2.shape), "mean": float(W2.mean()),
        "std": float(W2.std()), "min": float(W2.min()),
        "max": float(W2.max()),
        "n_networks": len(files),
    }
    save_analysis_json(resdir / "statistical_analysis" / f"{exp}_analysis.json", payload)
    np.savez_compressed(resdir / "fit_parameters" / f"{exp}_observables.npz",
                        gamma=gamma, W_mean=W_mean, W_var=W_var)
    return payload


def stage_figures(config, dirs, analysis=None, force=False):
    exp = config["experiment"]
    figdir = dirs["figures_dir"]
    nclass = int(config["physics"]["n_classes"])
    gamma = class_gamma_grid(nclass)
    if analysis is None:
        p = dirs["results_dir"] / "statistical_analysis" / f"{exp}_analysis.json"
        with open(p, encoding="utf-8") as fh:
            analysis = json.load(fh)
    wdir = dirs["results_dir"] / "network_weights"
    files = sorted(wdir.glob(f"{exp}_dataset_*_run_*_weights.npz"))
    W2 = np.load(files[0])["W2"]
    np.savez_compressed(dirs["results_dir"] / "network_weights" / f"{exp}_W2_figure1.npz",
                        W2=W2, gamma=gamma, class_gammas=gamma)
    out = {}
    out["fig1"] = plotting.plot_weight_heatmap(
        W2, figdir / "figure_01_weight_heatmap", class_gammas=gamma)
    for name, fname, obs in (("W_mean", "figure_02_weight_mean", "mean"),
                             ("W_var", "figure_03_weight_variance", "var")):
        ana = analysis["observables"][name]
        ens = ana["ensemble"]
        fit = ana["fit_ensemble_mean_unweighted"]
        out[name] = plotting.plot_observable(
            gamma, np.array(ens["mean"]), np.array(ens["sem"]), fit,
            figdir / fname, observable=obs)
        csv = ROOT / "data" / "reference_digitized" / (
            "published_figure2_table.csv" if obs == "mean"
            else "published_figure3_table.csv")
        if csv.exists():
            ref = _load_reference(csv)
            out[f"{name}_cmp"] = plotting.plot_side_by_side_reference(
                gamma, np.array(ens["mean"]), np.array(ens["sem"]), fit, ref,
                out_base=figdir / "original_vs_reproduced" / f"{fname}_comparison",
                observable=obs)
    orig = ROOT / "data" / "reference_digitized" / "original_figure1_weight_heatmap.png"
    if orig.exists():
        out["fig1_cmp"] = plotting.plot_side_by_side_image(
            orig, figdir / "figure_01_weight_heatmap.png",
            figdir / "original_vs_reproduced" / "figure_01_comparison")
    return out


def _load_reference(path):
    import pandas as pd
    df = pd.read_csv(path)
    return {"gamma": df["gamma"].to_numpy(),
            "values": df.iloc[:, 1].to_numpy(),
            "fit_values": df["fit"].to_numpy() if "fit" in df else None,
            "gamma_hat": 1.0}


def stage_validation(config, dirs, force=False):
    from src import validation as V
    phys = config["physics"]
    payload = {}
    log("validation: exact enumeration (L=2, tau=2)")
    payload["exact_enumeration"] = V.metropolis_matches_exact_enumeration(
        L=2, tau=2, Gamma=1.0, beta=1.0, n_samples=3000, sweeps=400)
    log("validation: exact diagonalization (L=2, tau=8)")
    ed = {}
    for g in (0.5, 1.0, 1.5):
        ed[str(g)] = V.suzuki_trotter_matches_exact_diagonalization(
            L=2, tau=8, Gamma=g, beta=1.0, n_samples=4000, sweeps=200)
        log(f"validation: ED Gamma={g}: r={ed[str(g)]} pass={ed[str(g)]['all_pass']} "
            f"m2_mc={ed[str(g)]['comparisons']['magnetization_sq']['monte_carlo']:.4f} "
            f"m2_ed={ed[str(g)]['comparisons']['magnetization_sq']['exact_diagonalization']:.4f}")
    payload["exact_diagonalization"] = ed
    log("validation: exact Suzuki-Trotter mapping check (enumeration vs ED)")
    mapping = V.trotter_mapping_matches_ed(L=2, Gamma=1.0)
    payload["trotter_mapping"] = mapping
    for r in mapping["rows"]:
        log(f"validation: beta={r['beta']} tau={r['tau']}: "
            f"classical {r['classical_m2']:.5f} vs ED {r['quantum_m2']:.5f} "
            f"(rel {r['relative_difference']:.2e})")
    log("validation: Suzuki-Trotter convergence vs exact diagonalization")
    conv = V.trotter_convergence_study(L=2, Gamma=1.0, beta=1.0,
                                       taus=(8, 16, 32, 64),
                                       sweeps=(500, 4000), n_samples=3000)
    payload["trotter_convergence"] = conv
    log(f"validation: best agreement m2={conv['best']['magnetization_sq']:.4f} "
        f"vs ED {conv['exact_diagonalization']['magnetization_sq']:.4f} "
        f"(tau={conv['best']['tau']}, sweeps={conv['best']['sweeps']})")
    plotting.plot_trotter_convergence(
        conv, dirs["figures_dir"] / "additional_validation" / "trotter_convergence")
    log("validation: relaxation dynamics")
    rel = {}
    for g in (0.5, 1.0, 1.6):
        rel[str(g)] = V.relaxation_study(phys, g, n_trajectories=16, sweeps=400)
        plotting.plot_relaxation(rel[str(g)],
                                 dirs["figures_dir"] / "additional_validation"
                                 / f"relaxation_gamma_{g:.1f}")
    payload["relaxation"] = {k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv)
                                 for kk, vv in v.items()}
                             for k, v in rel.items()}

    # per-class physical observables of the baseline dataset
    tag = f"{config['experiment']}_dataset_000"
    raw = load_raw(dirs["data_dir"] / f"{tag}.npz")
    phys_obs = V.dataset_physical_observables(raw["spins"], raw["labels"],
                                              raw["gamma"], phys)
    payload["dataset_observables"] = phys_obs
    plotting.plot_physical_observables(
        phys_obs["per_class"],
        dirs["figures_dir"] / "additional_validation" / "physical_observables")
    save_analysis_json(dirs["results_dir"] / "statistical_analysis"
                       / f"{config['experiment']}_validation.json", payload)
    log(f"validation: exact enumeration pass="
        f"{payload['exact_enumeration']['all_pass']}, "
        f"ED pass={all(v['all_pass'] for v in ed.values())}")
    return payload


def stage_report(config, dirs, analysis=None):
    from src.report import build_report
    return build_report(config, dirs, analysis=analysis)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--mode", default="baseline",
                    choices=["test", "baseline", "full"])
    ap.add_argument("--stages", nargs="*", default=ALL_STAGES)
    ap.add_argument("--force", action="store_true",
                    help="regenerate artifacts even if they already exist")
    ap.add_argument("--n-datasets", type=int, default=None,
                    help="override sampling.n_datasets")
    args = ap.parse_args(argv)

    config = load_config(ROOT / args.config if not Path(args.config).is_absolute()
                         else args.config)
    if args.n_datasets is not None:
        config["sampling"]["n_datasets"] = int(args.n_datasets)
    config = apply_mode(config, args.mode)
    dirs = run_dirs(config)
    log(f"mode={args.mode} experiment={config['experiment']} "
        f"datasets={n_datasets(config)} stages={args.stages}")
    log(f"environment: {environment_info()}")

    analysis = None
    status = {}
    for stage in args.stages:
        t0 = time.time()
        try:
            if stage == "data":
                stage_data(config, dirs, force=args.force)
            elif stage == "train":
                stage_train(config, dirs, force=args.force)
            elif stage == "analysis":
                analysis = stage_analysis(config, dirs, force=args.force)
            elif stage == "figures":
                stage_figures(config, dirs, analysis=analysis, force=args.force)
            elif stage == "validation":
                stage_validation(config, dirs, force=args.force)
            elif stage == "report":
                stage_report(config, dirs, analysis=analysis)
            else:
                raise ValueError(f"unknown stage {stage}")
            status[stage] = {"ok": True, "seconds": time.time() - t0}
            log(f"stage '{stage}' done in {time.time() - t0:.1f}s")
        except Exception as exc:  # noqa: BLE001
            status[stage] = {"ok": False, "error": str(exc),
                             "traceback": traceback.format_exc()}
            log(f"stage '{stage}' FAILED: {exc}")
            traceback.print_exc()
            if args.mode != "baseline":
                raise

    with open(dirs["logs_dir"] / f"run_{config['experiment']}_{args.mode}.json", "w",
              encoding="utf-8") as fh:
        json.dump({"config": config, "stages": status,
                   "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                  fh, indent=2)
    failed = [s for s, v in status.items() if not v["ok"]]
    if failed:
        log(f"FAILED stages: {failed}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
