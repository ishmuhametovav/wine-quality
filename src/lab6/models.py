"""Verify and load the exact published ML and DL models and validator."""
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.lab2.data import file_sha
from src.lab4.config import load_config as validator_config
from src.lab4.reference import Reference, confidence
from src.lab4.validator import evaluate, load_params
from src.lab6.config import BOUNDS, FEATURES, ROOT


def verify_hash(path, expected):
    if file_sha(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}")


def load_ml(path, expected, sklearn_version):
    """The pinned trusted checkpoint is verified before joblib deserialization."""
    verify_hash(path, expected)
    if sklearn.__version__ != sklearn_version:
        raise RuntimeError(f"ML checkpoint requires scikit-learn {sklearn_version}; found {sklearn.__version__}")
    bundle = joblib.load(path)
    if bundle["features"] != FEATURES or bundle["quality_threshold"] != 7:
        raise ValueError("ML model schema mismatch")
    return bundle


def actual_metrics(folder, filename):
    with (folder / filename).open(encoding="utf-8") as f:
        return {r["metric"]: float(r["value"]) for r in csv.DictReader(f)
                if r["mode"] == "full" and r["metric"] in ("f1", "roc_auc", "average_precision")}


@dataclass(frozen=True)
class VersionedModel:
    version: str
    path: str
    sha256: str
    threshold: float
    confidence_threshold: float
    probability: object
    metrics: dict
    source_run_id: str

    def description(self):
        return {key: getattr(self, key) for key in ("version", "path", "sha256", "threshold",
                                                    "confidence_threshold", "metrics", "source_run_id")}


def load_models(cfg):
    folder_ml, folder_dl, folder_val = (ROOT / "reports" / name for name in ("LAB2", "LAB3", "LAB4"))
    m = json.loads((folder_ml / "model_manifest.json").read_text())["full"]
    d = json.loads((folder_dl / "model_manifest.json").read_text())["full"]
    v = json.loads((folder_val / "model_manifest.json").read_text())
    if (m["sha256"], d["sha256"], v["parameter_hashes"]["validator_params.npz"]) != (
            cfg.ml_sha256, cfg.dl_sha256, cfg.validator_sha256):
        raise ValueError("Published model manifest mismatch")
    path_ml, path_dl, path_val = folder_ml / "ml_model.joblib", folder_dl / "dl_model.pt", folder_val / "validator_params.npz"
    ml = load_ml(path_ml, cfg.ml_sha256, cfg.sklearn_version)
    verify_hash(path_dl, cfg.dl_sha256)
    vcfg = validator_config()
    dl = Reference(vcfg)
    verify_hash(path_val, cfg.validator_sha256)
    params = load_params(path_val)
    if (params["features"].tolist() != FEATURES or str(params["reference_sha256"]) != cfg.dl_sha256
            or float(params["decision_threshold"]) != dl.threshold):
        raise ValueError("Validator schema or reference mismatch")
    np.testing.assert_allclose(np.array(BOUNDS).T, [params["minimum"], params["maximum"]], rtol=0, atol=1e-10)
    if float(ml["threshold"]) != m["threshold"] or dl.threshold != d["threshold"]:
        raise ValueError("Model threshold mismatch")

    # Recalibrate the ML margin on the same verified validation partition only.
    val_path = ROOT / "data/processed/lab2/validation.csv"
    split = json.loads((folder_ml / "split_manifest.json").read_text())
    verify_hash(val_path, split["parts"]["validation"]["sha256"])
    val = pd.read_csv(val_path, float_precision="round_trip")[FEATURES].to_numpy()
    ml_proba = lambda x: ml["pipeline"].predict_proba(x)[:, 1]
    ml_margin = float(np.quantile(confidence(ml_proba(val), ml["threshold"]), vcfg.confidence_quantile))

    result = {
        cfg.baseline: VersionedModel(cfg.baseline, str(path_ml.relative_to(ROOT)), cfg.ml_sha256,
                                     float(ml["threshold"]), ml_margin, ml_proba,
                                     actual_metrics(folder_ml, "ml_metrics.csv"), m["run_id"]),
        cfg.candidate: VersionedModel(cfg.candidate, str(path_dl.relative_to(ROOT)), cfg.dl_sha256,
                                      dl.threshold, float(params["confidence_threshold"]), dl.probability,
                                      actual_metrics(folder_dl, "dl_metrics.csv"), d["run_id"]),
    }
    return result, params


def predict_version(model, params, req):
    x = np.asarray([req.features.vector()], dtype=np.float64)
    probability = model.probability(x)
    assessment = evaluate(x, {**params, "confidence_threshold": np.array(model.confidence_threshold)},
                          probability, model.threshold)
    reasons = []
    if assessment["distance_refusal"][0]:
        reasons.append("distance")
    if assessment["confidence_refusal"][0]:
        reasons.append("confidence")
    p = float(probability[0])
    return {"request_id": req.request_id, "version": model.version, "model_sha256": model.sha256,
            "probability": p, "threshold": model.threshold,
            "prediction": int(p >= model.threshold) if not reasons else None, "accepted": not reasons,
            "reasons": reasons, "distance": float(assessment["distance"][0]),
            "confidence": float(assessment["confidence"][0])}
