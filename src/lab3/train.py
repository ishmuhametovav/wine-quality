"""Isolated CPU worker: fit, early stopping, resource measurement, checkpoint."""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.lab1 import FEATURES
from src.lab2.data import file_sha, write_json
from src.lab3.config import load_config
from src.lab3.data import loader
from src.lab3.model import MLP, configure, load_checkpoint, state_hash


def peak_mib():
    if sys.platform == "win32":
        import psutil
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (2**20 if sys.platform == "darwin" else 1024)


def train_epoch(model, data, loss_fn, optimizer):
    model.train()
    total, n = 0.0, 0
    for x, y in data:
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / n


def validation(model, data, loss_fn, thresholds):
    model.eval()
    totals, n = 0.0, 0
    counts = np.zeros((len(thresholds), 3), dtype=np.int64)
    with torch.inference_mode():
        for x, y in data:
            logits = model(x)
            totals += loss_fn(logits, y).item() * len(y)
            n += len(y)
            probability = torch.sigmoid(logits).numpy()
            truth = y.numpy() == 1
            for i, threshold in enumerate(thresholds):
                pos = probability >= threshold
                counts[i] += [np.sum(pos & truth), np.sum(pos & ~truth), np.sum(~pos & truth)]
    candidates = []
    for threshold, (tp, fp, fn) in zip(thresholds, counts):
        candidates.append({"threshold": threshold, "f1": float(2 * tp / max(1, 2 * tp + fp + fn)),
                           "precision": float(tp / max(1, tp + fp)), "recall": float(tp / max(1, tp + fn))})
    best = max(candidates, key=lambda row: (row["f1"], row["precision"]))
    return totals / n, best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "chunk"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--unseeded", action="store_true")
    args = parser.parse_args()
    cfg = load_config()
    configure(None if args.unseeded else cfg.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    normalization = json.loads(args.normalization.read_text())
    split = cfg.path("split_dir")
    manifest = json.loads((split / "split_manifest.json").read_text())
    train_stats = manifest["parts"]["train"]
    weight = train_stats["class_0"] / train_stats["class_1"]
    baseline, begin = peak_mib(), time.perf_counter()
    model = MLP(cfg.hidden_layers)
    initial_hash = state_hash(model)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    training = loader(args.train or split / "train.csv", cfg, normalization, args.mode)
    if args.benchmark:
        train_epoch(model, training, loss_fn, optimizer)
        write_json(args.out / "worker.json", {"seconds": time.perf_counter() - begin,
                   "peak_mib": peak_mib(), "baseline_mib": baseline})
        return
    val = loader(split / "validation.csv", cfg, normalization, args.mode)
    best_loss, last_improved, best_state = float("inf"), 0, None
    history = []
    for epoch in range(1, cfg.max_epochs + 1):
        loss = train_epoch(model, training, loss_fn, optimizer)
        val_loss, candidate = validation(model, val, loss_fn, cfg.probability_thresholds)
        history.append({"epoch": epoch, "train_loss": loss, "validation_loss": val_loss,
                        "validation_f1": candidate["f1"]})
        if val_loss < best_loss - cfg.min_delta:
            best_loss = val_loss
            last_improved = epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch - last_improved >= cfg.patience:
            break
    model.load_state_dict(best_state)
    val_loss, candidate = validation(model, val, loss_fn, cfg.probability_thresholds)
    elapsed, peak = time.perf_counter() - begin, peak_mib()
    output = args.out / "model.pt"
    torch.save({"state_dict": model.state_dict(), "hidden_layers": cfg.hidden_layers, "features": FEATURES,
                "normalization": normalization, "threshold": candidate["threshold"],
                "quality_threshold": cfg.quality_threshold, "seed": None if args.unseeded else cfg.seed}, output)
    reloaded, checkpoint = load_checkpoint(output)
    model.eval()
    with torch.inference_mode():
        for x, _ in val:
            if not torch.equal(model(x), reloaded(x)):
                raise AssertionError("Checkpoint reload predictions differ")
    write_json(args.out / "worker.json", {
        "seconds": elapsed, "peak_mib": peak, "baseline_mib": baseline,
        "epochs": len(history), "best_epoch": last_improved, "validation_loss": val_loss,
        "best": candidate, "history": history, "initial_state_sha256": initial_hash,
        "final_state_sha256": state_hash(model), "model_sha256": file_sha(output),
        "parameters": sum(p.numel() for p in model.parameters()), "pos_weight": weight,
        "reload_match": True, "seed_fixed": not args.unseeded})


if __name__ == "__main__":
    main()
