"""Training loop for the 1600-2000-100 MLP (Algorithm 1 of the paper).

Explicit L2 regularization is implemented as

    loss = cross_entropy + 0.5 * l2_lambda * (||W1||^2 + ||W2||^2)

which is *coupled* L2 (added to the loss), not decoupled AdamW weight decay.
Adam itself is configured with weight_decay=0 so the two are not confused.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .model import MLP


def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_flat_tensors(path):
    with np.load(path, allow_pickle=False) as f:
        x = torch.from_numpy(f["flattened"].astype(np.float32))
        y = torch.from_numpy(f["labels"].astype(np.int64))
    return x, y


def evaluate(model, x, y, batch_size=1000):
    model.eval()
    correct = 0
    total = 0
    ce_sum = 0.0
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            xb = x[i:i + batch_size]
            yb = y[i:i + batch_size]
            logits = model(xb)
            ce_sum += float(loss_fn(logits, yb))
            correct += int((logits.argmax(dim=1) == yb).sum())
            total += len(yb)
    model.train()
    return {"loss": ce_sum / total, "accuracy": correct / total,
            "n": total}


def train_model(config: dict, flat_path: str, run_id: int = 0,
                dataset_id: int = 0, output_dirs: dict | None = None,
                val_flat_path: str | None = None, resume: bool = False,
                verbose: bool = True, log_every: int = 5) -> dict:
    tcfg = config["training"]
    out = output_dirs or config["output"]
    ckpt_dir = Path(out["checkpoint_dir"])
    metrics_dir = Path(out["results_dir"]) / "training_metrics"
    weights_dir = Path(out["results_dir"]) / "network_weights"
    for d in (ckpt_dir, metrics_dir, weights_dir):
        d.mkdir(parents=True, exist_ok=True)

    experiment = config.get("experiment", "baseline")
    tag = f"{experiment}_dataset_{dataset_id:03d}_run_{run_id:03d}"
    ckpt_path = ckpt_dir / f"{tag}.pt"
    metrics_path = metrics_dir / f"{tag}.json"
    weights_path = weights_dir / f"{tag}_weights.npz"

    seed = int(config["seed"]) + 1000003 * run_id + 7919 * dataset_id
    set_global_seed(seed)
    torch.set_num_threads(int(tcfg.get("num_threads", 2)))

    x, y = load_flat_tensors(flat_path)
    val = None
    if val_flat_path is not None:
        val = load_flat_tensors(val_flat_path)

    model = MLP(tcfg["input_size"], tcfg["hidden_size"],
                tcfg["output_size"], tcfg.get("weight_init", "pytorch_default"),
                tcfg.get("bias_init", "pytorch_default"))
    model.train()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(tcfg["learning_rate"]),
        betas=(float(tcfg["adam_beta1"]), float(tcfg["adam_beta2"])),
        eps=float(tcfg["adam_epsilon"]), weight_decay=0.0)
    loss_fn = nn.CrossEntropyLoss()
    l2_lambda = float(tcfg.get("l2_lambda", 0.0))
    l2_on_bias = bool(tcfg.get("l2_on_bias", False))
    epochs = int(tcfg["epochs"])
    batch_size = int(tcfg["batch_size"])
    n = len(x)
    steps_per_epoch = int(np.ceil(n / batch_size))

    history = {"epoch": [], "train_loss": [], "train_ce": [],
               "train_l2": [], "train_accuracy": [], "val_loss": [],
               "val_accuracy": [], "epoch_seconds": []}
    start_epoch = 0
    if resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        history = ckpt["history"]
        start_epoch = int(ckpt["epoch"]) + 1
        if verbose:
            print(f"[resume] {tag} from epoch {start_epoch}")

    generator = torch.Generator()
    generator.manual_seed(seed)
    t_start = time.time()
    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        perm = torch.randperm(n, generator=generator)
        ce_sum = 0.0
        l2_sum = 0.0
        total_loss_sum = 0.0
        seen = 0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = x[idx], y[idx]
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            ce = loss_fn(logits, yb)
            if l2_lambda > 0:
                l2_terms = []
                for name, p in model.named_parameters():
                    if not l2_on_bias and name.endswith("bias"):
                        continue
                    l2_terms.append(torch.sum(p * p))
                l2 = torch.stack(l2_terms).sum()
            else:
                l2 = torch.zeros((), dtype=torch.float32)
            loss = ce + 0.5 * l2_lambda * l2
            loss.backward()
            optimizer.step()
            bs = len(yb)
            ce_sum += float(ce.detach()) * bs
            l2_sum += float(l2.detach()) * bs
            total_loss_sum += float(loss.detach()) * bs
            seen += bs
        train_metrics = evaluate(model, x, y)
        history["epoch"].append(epoch)
        history["train_loss"].append(total_loss_sum / seen)
        history["train_ce"].append(ce_sum / seen)
        history["train_l2"].append(l2_sum / seen)
        history["train_accuracy"].append(train_metrics["accuracy"])
        history["epoch_seconds"].append(time.time() - t0)
        if val is not None:
            vm = evaluate(model, *val)
            history["val_loss"].append(vm["loss"])
            history["val_accuracy"].append(vm["accuracy"])
        else:
            history["val_loss"].append(None)
            history["val_accuracy"].append(None)
        if verbose and (epoch % log_every == 0 or epoch == epochs - 1):
            msg = (f"  epoch {epoch + 1:3d}/{epochs} "
                   f"loss={history['train_loss'][-1]:.4f} "
                   f"ce={history['train_ce'][-1]:.4f} "
                   f"acc={history['train_accuracy'][-1]:.4f}")
            if val is not None:
                msg += f" val_acc={history['val_accuracy'][-1]:.4f}"
            msg += f" ({history['epoch_seconds'][-1]:.1f}s)"
            print(msg, flush=True)
        if (epoch + 1) % int(tcfg.get("checkpoint_every", 10)) == 0 or epoch == epochs - 1:
            torch.save({
                "epoch": epoch, "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "history": history, "config": config, "seed": seed,
                "tag": tag,
            }, ckpt_path)
            with open(metrics_path, "w", encoding="utf-8") as fh:
                json.dump({"tag": tag, "seed": seed, "history": history,
                           "config": config}, fh, indent=2)

    W1 = model.W1()
    W2 = model.W2()
    b1 = model.fc1.bias.detach().cpu().numpy().astype(np.float64)
    b2 = model.fc2.bias.detach().cpu().numpy().astype(np.float64)
    np.savez_compressed(weights_path, W1=W1, b1=b1, W2=W2, b2=b2)
    total_time = time.time() - t_start
    summary = {
        "tag": tag, "seed": seed, "dataset_id": dataset_id, "run_id": run_id,
        "epochs": epochs, "steps_per_epoch": steps_per_epoch,
        "total_optimizer_updates": steps_per_epoch * epochs,
        "final_train_accuracy": history["train_accuracy"][-1],
        "final_train_ce": history["train_ce"][-1],
        "final_train_loss": history["train_loss"][-1],
        "total_training_seconds": total_time,
        "weights_file": str(weights_path), "checkpoint": str(ckpt_path),
        "W2_shape": list(W2.shape),
        "l2_lambda": l2_lambda,
        "explicit_l2_not_adamw": True,
    }
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump({"tag": tag, "seed": seed, "history": history,
                   "summary": summary, "config": config}, fh, indent=2)
    if verbose:
        print(f"[train] {tag}: acc={summary['final_train_accuracy']:.4f} "
              f"updates={summary['total_optimizer_updates']} "
              f"time={total_time:.1f}s W2={W2.shape}")
    return {"tag": tag, "weights_path": str(weights_path),
            "metrics_path": str(metrics_path), "checkpoint": str(ckpt_path),
            "summary": summary, "W2": W2, "W1": W1, "b1": b1, "b2": b2}


__all__ = ["set_global_seed", "load_flat_tensors", "evaluate", "train_model"]