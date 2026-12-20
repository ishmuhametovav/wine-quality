"""Train logistic regression with the same SGD update rule in both modes."""
import argparse
import json
import resource
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.lab1 import FEATURES
from src.lab2.config import load_config
from src.lab2.data import Dataset, file_sha, write_json


def peak_mib():
    # Linux ru_maxrss is in KiB; each worker is a fresh process.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def fit_scaler(data, mode):
    scaler = StandardScaler()
    for x, _ in data.batches():
        if mode == "full":
            scaler.fit(x)
        else:
            scaler.partial_fit(x)
    return scaler


def check_scaler(scaler, reference):
    if not np.array_equal(scaler.n_samples_seen_, reference.n_samples_seen_):
        raise AssertionError("Scaler used a different number of observed training values")
    for key in ("mean_", "var_"):
        np.testing.assert_allclose(getattr(scaler, key), getattr(reference, key), rtol=1e-10, atol=1e-12)


def preprocessing(data, mode):
    scaler = fit_scaler(data, mode)
    first_x, _ = next(data.batches())
    # In standardized units, zero is the training mean. No test statistics are used.
    imputer = SimpleImputer(strategy="constant", fill_value=0)
    imputer.fit(scaler.transform(first_x))
    return scaler, imputer


def fit_model(data, scaler, imputer, cfg, alpha, weights, epochs):
    model = SGDClassifier(loss="log_loss", penalty="l2", alpha=alpha,
                          learning_rate="constant", eta0=cfg.learning_rate,
                          average=False, shuffle=False, random_state=cfg.seed,
                          class_weight=weights)
    for _ in range(epochs):
        for x, y in data.batches():
            x = imputer.transform(scaler.transform(x))
            model.partial_fit(x, y, classes=np.array([0, 1]))
    return Pipeline([("scaler", scaler), ("imputer", imputer), ("classifier", model)])


def validate(pipe, data, thresholds):
    # Bounded-memory validation: accumulate confusion counts for each threshold.
    counts = np.zeros((len(thresholds), 3), dtype=np.int64)
    for x, y in data.batches():
        probability = pipe.predict_proba(x)[:, 1]
        for j, threshold in enumerate(thresholds):
            p = probability >= threshold
            counts[j] += [np.sum(p & (y == 1)), np.sum(p & (y == 0)), np.sum(~p & (y == 1))]
    rows = []
    for threshold, (tp, fp, fn) in zip(thresholds, counts):
        rows.append({"threshold": threshold, "f1": float(2 * tp / max(1, 2 * tp + fp + fn)),
                     "precision": float(tp / max(1, tp + fp)), "recall": float(tp / max(1, tp + fn))})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "chunk"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--benchmark-alpha", type=float)
    args = parser.parse_args()
    cfg = load_config()
    split = cfg.path("split_dir")
    manifest = json.loads((split / "split_manifest.json").read_text())
    counts = [manifest["parts"]["train"][f"class_{i}"] for i in (0, 1)]
    weights = {i: sum(counts) / (2 * n) for i, n in enumerate(counts)}
    args.out.mkdir(parents=True, exist_ok=True)
    baseline = peak_mib()
    begin = time.perf_counter()
    data = Dataset(args.train or split / "train.csv", args.mode, cfg.chunk_size)
    scaler, imputer = preprocessing(data, args.mode)

    if args.benchmark_alpha is not None:
        fit_model(data, scaler, imputer, cfg, args.benchmark_alpha, weights, 1)
        write_json(args.out / "worker.json", {"seconds": time.perf_counter() - begin,
                   "peak_mib": peak_mib(), "baseline_mib": baseline})
        return

    validation = Dataset(split / "validation.csv", args.mode, cfg.chunk_size)
    grid, best, best_pipe = [], None, None
    for alpha in cfg.alpha_grid:
        pipe = fit_model(data, scaler, imputer, cfg, alpha, weights, cfg.epochs)
        for row in validate(pipe, validation, cfg.probability_thresholds):
            row["alpha"] = alpha
            grid.append(row)
            # Stable tie-breaking in declared grid order.
            if best is None or (row["f1"], row["precision"]) > (best["f1"], best["precision"]):
                best, best_pipe = row.copy(), pipe
    duration, peak = time.perf_counter() - begin, peak_mib()
    bundle = {"pipeline": best_pipe, "threshold": best["threshold"], "features": FEATURES,
              "quality_threshold": cfg.quality_threshold, "alpha": best["alpha"], "seed": cfg.seed}
    path = args.out / "model.joblib"
    joblib.dump(bundle, path, compress=3)
    reloaded = joblib.load(path)
    for x, _ in validation.batches():
        np.testing.assert_array_equal(best_pipe.predict_proba(x), reloaded["pipeline"].predict_proba(x))
    write_json(args.out / "worker.json", {"best": best, "grid": grid, "weights": weights,
               "seconds": duration, "peak_mib": peak, "baseline_mib": baseline,
               "model_sha256": file_sha(path), "reload_match": True})


if __name__ == "__main__":
    main()
