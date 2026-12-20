"""Two data loading modes and streaming class statistics using NumPy."""
import json

import numpy as np
import pandas as pd

from src.lab2.data import COLUMNS, file_sha
from src.lab4.config import ROOT
from src.lab4.reference import confidence

MODES = ("full", "chunk")


def verify_split(cfg):
    folder = cfg.path("split_dir")
    manifest = json.loads((ROOT / "reports/LAB2/split_manifest.json").read_text())
    if manifest != json.loads((ROOT / "reports/LAB3/split_manifest.json").read_text()):
        raise ValueError("Lab 2 and Lab 3 split manifests differ")
    if manifest["seed"] != cfg.seed or manifest["cross_split_groups"] != 0:
        raise ValueError("Seed or group audit mismatch")
    for part, row in manifest["parts"].items():
        if file_sha(folder / f"{part}.csv") != row["sha256"]:
            raise ValueError(f"Split hash mismatch: {part}")
    return manifest


def batches(path, mode, cfg):
    frame = pd.read_csv(path, chunksize=None if mode == "full" else cfg.chunk_size, float_precision="round_trip")
    for chunk in (frame,) if mode == "full" else frame:
        if list(chunk.columns) != COLUMNS:
            raise ValueError("Unexpected CSV columns")
        x = chunk[cfg.features].to_numpy(dtype=np.float64)
        y = chunk.target.to_numpy(dtype=np.int64)
        if not np.isfinite(x).all() or not np.isin(y, [0, 1]).all():
            raise ValueError("Non-finite value or invalid training label")
        yield x, y


def merge(n, mean, m2, x):
    """Chan/Welford batch merge: no storage of old observations."""
    k = len(x)
    if k == 0:
        return n, mean, m2
    mu = x.mean(axis=0)
    centered = x - mu
    delta = mu - mean
    return n + k, mean + delta * k / (n + k), m2 + centered.T @ centered + np.outer(delta, delta) * n * k / (n + k)


def fit(path, mode, cfg):
    d = len(cfg.features)
    counts = np.zeros(2, dtype=np.int64)
    means = np.zeros((2, d))
    m2s = np.zeros((2, d, d))
    lower, upper = np.full(d, np.inf), np.full(d, -np.inf)
    for x, y in batches(path, mode, cfg):
        lower, upper = np.minimum(lower, x.min(axis=0)), np.maximum(upper, x.max(axis=0))
        for label in (0, 1):
            counts[label], means[label], m2s[label] = merge(counts[label], means[label], m2s[label], x[y == label])
    if min(counts) < 2:
        raise ValueError("Need both classes")
    center = np.average(means, axis=0, weights=counts)
    delta = means - center
    scale = np.sqrt((np.diagonal(m2s, axis1=1, axis2=2).sum(axis=0) + (counts[:, None] * delta**2).sum(axis=0)) / counts.sum())
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Zero or invalid scale")
    covariance = m2s / (counts[:, None, None] - 1) / np.outer(scale, scale)
    covariance += cfg.ridge * np.eye(d)
    return {"counts": counts, "center": center, "scale": scale, "means": delta / scale,
            "covariance": covariance, "inverse": np.linalg.inv(covariance),
            "minimum": lower, "maximum": upper}


def distance(x, params):
    z = (x - params["center"]) / params["scale"]
    diff = z[:, None, :] - params["means"][None, :, :]
    squared = np.einsum("nki,kij,nkj->nk", diff, params["inverse"], diff)
    return np.sqrt(np.maximum(0, squared.min(axis=1)))


def calibrate(params, path, cfg, reference):
    # Only two scalar arrays of validation scores; never use test for thresholds.
    distances, confidences = [], []
    for x, _ in batches(path, "chunk", cfg):
        distances.append(distance(x, params))
        confidences.append(confidence(reference.probability(x), reference.threshold))
    return {**params, "distance_threshold": np.array(np.quantile(np.concatenate(distances), cfg.distance_quantile)),
            "confidence_threshold": np.array(np.quantile(np.concatenate(confidences), cfg.confidence_quantile)),
            "features": np.array(cfg.features), "reference_sha256": np.array(reference.sha256),
            "decision_threshold": np.array(reference.threshold)}


def validate_features(x, params):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(params["features"]) or not np.isfinite(x).all():
        raise ValueError("Invalid feature vector")
    return x


def assess(x, params, reference):
    """Check feature schema before calling the working model."""
    x = validate_features(x, params)
    return evaluate(x, params, reference.probability(x), reference.threshold)


def evaluate(x, params, probability, threshold):
    """Input-only validator; probability can come from any active serving model."""
    x = validate_features(x, params)
    p = np.asarray(probability, dtype=np.float64)
    if p.shape != (len(x),) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)) or not 0 < threshold < 1:
        raise ValueError("Invalid model probabilities")
    dist = distance(x, params)
    margin = confidence(p, threshold)
    score = np.maximum(dist / params["distance_threshold"],
                       (1 - margin) / (1 - params["confidence_threshold"]))
    return {"distance": dist, "confidence": margin, "score": score, "refuse": score > 1,
            "distance_refusal": dist > params["distance_threshold"],
            "confidence_refusal": margin < params["confidence_threshold"]}


def load_params(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def compare(a, b, tolerance):
    differences = {}
    if set(a) != set(b):
        raise AssertionError("Parameter keys differ")
    for key in a:
        if a[key].dtype.kind in "US":
            np.testing.assert_array_equal(a[key], b[key])
        else:
            differences[key] = float(np.max(np.abs(a[key] - b[key])))
            np.testing.assert_allclose(a[key], b[key], rtol=tolerance, atol=tolerance, err_msg=key)
    return differences
