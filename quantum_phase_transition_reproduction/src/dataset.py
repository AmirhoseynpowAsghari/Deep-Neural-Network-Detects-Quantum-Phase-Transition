"""Dataset generation, flattening (Eq. 8), persistence and metadata."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import time
from pathlib import Path

import numpy as np
import yaml

from .monte_carlo import generate_independent, generate_inherited


def load_config(path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def flatten_eq8(spins) -> np.ndarray:
    """Flatten L x tau configurations in the order of Eq. (8).

    Eq. (8): (sigma_11, sigma_21, ..., sigma_L1, sigma_12, ..., sigma_Ltau)
    i.e. the spatial index varies first, then imaginary time. A C-order
    reshape of an (L, tau) array would be wrong; transpose first.
    """
    s = np.asarray(spins)
    if s.ndim == 2:
        return s.T.reshape(-1).copy()
    if s.ndim == 3:
        n, L, tau = s.shape
        return s.transpose(0, 2, 1).reshape(n, L * tau).copy()
    raise ValueError("spins must have shape (L,tau) or (N,L,tau)")


def sha256_array(arr) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def environment_info() -> dict:
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "numpy": np.__version__,
    }
    try:
        import numba
        info["numba"] = numba.__version__
    except ImportError:
        pass
    try:
        import torch
        info["torch"] = torch.__version__
        info["torch_cuda_available"] = bool(torch.cuda.is_available())
    except ImportError:
        pass
    return info


def generate_dataset(config: dict, dataset_id: int = 0,
                     output_dirs: dict | None = None,
                     force: bool = False, verbose: bool = True) -> dict:
    """Generate one dataset and persist raw + flattened arrays and metadata."""
    physics = config["physics"]
    sampling = config["sampling"]
    out = output_dirs or config["output"]
    raw_dir = Path(out["data_dir"])
    processed_dir = Path(out["processed_dir"])
    meta_dir = Path("data/metadata")
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    experiment = config.get("experiment", "baseline")
    tag = f"{experiment}_dataset_{dataset_id:03d}"
    raw_path = raw_dir / f"{tag}.npz"
    flat_path = processed_dir / f"{tag}_flat.npz"
    meta_path = meta_dir / f"{tag}.json"

    if raw_path.exists() and flat_path.exists() and not force:
        if verbose:
            print(f"[resume] {tag} already exists; skipping generation")
        with open(meta_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        return {"tag": tag, "raw_path": str(raw_path),
                "flat_path": str(flat_path), "metadata": meta}

    protocol = sampling.get("protocol", "independent_random")
    t0 = time.time()
    if protocol == "independent_random":
        data = generate_independent(
            physics, sampling, config["seed"], dataset_id=dataset_id,
            checkerboard=False, verbose=verbose)
    elif protocol == "checkerboard":
        data = generate_independent(
            physics, sampling, config["seed"], dataset_id=dataset_id,
            checkerboard=True, verbose=verbose)
    elif protocol == "inherited_trajectory":
        data = generate_inherited(
            physics, sampling, config["seed"], dataset_id=dataset_id,
            n_trajectories=int(sampling["n_samples_per_class"]),
            checkerboard=False, verbose=verbose)
    else:
        raise ValueError(f"Unknown sampling protocol: {protocol}")

    spins = data["spins"]
    n_expected = int(physics["n_classes"]) * int(sampling["n_samples_per_class"])
    if spins.shape != (n_expected, int(physics["L"]), int(physics["tau"])):
        raise RuntimeError(f"Unexpected spin array shape {spins.shape}")
    flattened = flatten_eq8(spins)

    n = len(spins)
    dataset_ids = np.full(n, dataset_id, dtype=np.int64)
    trajectory_ids = np.arange(n, dtype=np.int64) // int(sampling["n_samples_per_class"])
    mc_steps = np.full(n, int(sampling["mc_steps_per_sample"]), dtype=np.int64)
    init_method = np.full(n, sampling.get("init", "random_infinite_temperature"))

    np.savez_compressed(
        raw_path, spins=spins, labels=data["labels"], gamma=data["gamma"],
        seeds=data["seeds"], dataset_id=dataset_ids,
        trajectory_id=trajectory_ids, mc_steps=mc_steps,
        init_method=init_method, class_order=data["class_order"],
        gammas=data["gammas"])
    np.savez_compressed(
        flat_path, flattened=flattened, labels=data["labels"],
        gamma=data["gamma"], seeds=data["seeds"], dataset_id=dataset_ids)

    elapsed = time.time() - t0
    meta = {
        "tag": tag,
        "experiment": experiment,
        "dataset_id": dataset_id,
        "paper": "Arai, Ohzeki, Tanaka, J. Phys. Soc. Jpn. 87, 033001 (2018); arXiv:1712.00371",
        "physics": physics,
        "sampling": sampling,
        "protocol_interpretation": PROTOCOL_NOTES.get(protocol, ""),
        "n_configurations": int(n),
        "raw_shape": list(spins.shape),
        "flattened_shape": list(flattened.shape),
        "flatten_order": "Eq. (8): index = t*L + i (spatial index varies first)",
        "class_definition": "Gamma_bar(k) = (2k-1)/N_class, k=1..N_class (Eq. 18)",
        "label_convention": "zero-based class index k-1",
        "generation_seconds": elapsed,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": int(config["seed"]),
        "sha256_spins": sha256_array(spins),
        "sha256_flattened": sha256_array(flattened),
        "environment": environment_info(),
        "raw_file": str(raw_path),
        "flattened_file": str(flat_path),
    }
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    if verbose:
        print(f"[data] {tag}: {spins.shape} -> {flattened.shape} "
              f"in {elapsed:.1f}s; sha256={meta['sha256_spins'][:16]}")
    return {"tag": tag, "raw_path": str(raw_path),
            "flat_path": str(flat_path), "metadata": meta}


PROTOCOL_NOTES = {
    "independent_random": (
        "For each class k (descending Gamma), each of 100 samples starts from "
        "an independent infinite-temperature random configuration and is "
        "propagated for 100 Metropolis sweeps; only the final configuration "
        "is stored. No burn-in/thermalization is discarded. This is the "
        "primary interpretation of '100 MCS for each sample' and 'starting "
        "from the random initial configurations'."),
    "inherited_trajectory": (
        "Sensitivity variant: 100 trajectories descend through all Gamma "
        "classes; the final configuration at one Gamma initializes the next. "
        "Configurations at different Gamma are therefore correlated."),
    "checkerboard": (
        "Sensitivity variant: same as independent_random but with "
        "checkerboard (two half-sweep) updates instead of random-site "
        "updates. Valid only for even L and tau."),
}


def load_raw(path) -> dict:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def load_flat(path) -> dict:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


__all__ = ["load_config", "flatten_eq8", "generate_dataset", "load_raw",
           "load_flat", "sha256_array", "environment_info", "PROTOCOL_NOTES"]