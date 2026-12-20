"""Group-bootstrap intervals, one frozen test pass, and device parity."""
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from src.lab3.data import frames, tensors


def metrics(y, probability, prediction):
    tp = int(np.sum((y == 1) & (prediction == 1)))
    tn = int(np.sum((y == 0) & (prediction == 0)))
    fp = int(np.sum((y == 0) & (prediction == 1)))
    fn = int(np.sum((y == 1) & (prediction == 0)))
    recall = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp)
    return {"accuracy": (tp + tn) / len(y), "balanced_accuracy": (recall + specificity) / 2,
            "precision": tp / max(1, tp + fp), "recall": recall,
            "f1": 2 * tp / max(1, 2 * tp + fp + fn), "roc_auc": roc_auc_score(y, probability),
            "average_precision": average_precision_score(y, probability)}


def bootstrap(y, groups, probability, prediction, cfg):
    rng = np.random.default_rng(cfg.seed)
    group_rows = {}
    for i, group in enumerate(groups):
        group_rows.setdefault(group, []).append(i)
    samples = list(group_rows.values())
    point = metrics(y, probability, prediction)
    draws = {key: [] for key in point}
    while len(draws["f1"]) < cfg.bootstrap_repeats:
        indices = np.concatenate([samples[i] for i in rng.integers(len(samples), size=len(samples))])
        if len(np.unique(y[indices])) < 2:
            continue
        for key, value in metrics(y[indices], probability[indices], prediction[indices]).items():
            draws[key].append(value)
    return [{"metric": key, "value": float(value), "ci_low": float(np.quantile(draws[key], 0.025)),
             "ci_high": float(np.quantile(draws[key], 0.975))} for key, value in point.items()]


def score_test(cfg, normalization, models, accelerator_models):
    y, groups = [], []
    scores = {label: [] for label in models}
    accel_scores = {label: [] for label in accelerator_models}
    with torch.inference_mode():
        for frame in frames(cfg.path("split_dir") / "test.csv", cfg.chunk_size):
            x, labels = tensors(frame, normalization)
            # Use the same mini-batches on CPU and the accelerator.
            y.extend(labels.numpy())
            groups.extend(frame.group_id)
            for start in range(0, len(labels), cfg.batch_size):
                batch = x[start:start + cfg.batch_size]
                for label, (model, _) in models.items():
                    scores[label].extend(torch.sigmoid(model(batch)).numpy())
                for label, model in accelerator_models.items():
                    device = next(model.parameters()).device
                    accel_scores[label].extend(torch.sigmoid(model(batch.to(device))).cpu().numpy())
    return np.asarray(y, dtype=int), groups, {k: np.asarray(v) for k, v in scores.items()}, {
        k: np.asarray(v) for k, v in accel_scores.items()}


def validation_probabilities(cfg, normalization, model):
    out = []
    with torch.inference_mode():
        for frame in frames(cfg.path("split_dir") / "validation.csv", cfg.chunk_size):
            x, _ = tensors(frame, normalization)
            out.extend(torch.sigmoid(model(x)).numpy())
    return np.asarray(out)
