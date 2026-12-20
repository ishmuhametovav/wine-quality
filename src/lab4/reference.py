"""Portable inference for the exact published Lab 3 MLP, without torch on Alpine."""
import hashlib
import json
from zipfile import ZipFile

import numpy as np

from src.lab2.data import file_sha
from src.lab4.config import ROOT

# Verified against the actual Lab 3 checkpoint and state_dict hash. This reader
# is deliberately limited to this exact checkpoint, not a generic pickle loader.
CHECKPOINT_SHA = "3016cde70b440dbc06065e0a3e43e476647c575c96d67ad9670b809b0779ff6a"
STATE_SHA = "60baaa5b91f151cde2d5328d3245066e8ce4b43b40f708ac3f8ff345b246e7df"
SHAPES = [(64, 11), (64,), (32, 64), (32,), (1, 32), (1,)]
KEYS = [f"network.{i}.{name}" for i in (0, 2, 4) for name in ("weight", "bias")]


class Reference:
    def __init__(self, cfg):
        folder = ROOT / "reports/LAB3"
        self.path = folder / "dl_model.pt"
        manifest = json.loads((folder / "model_manifest.json").read_text())["full"]
        run = json.loads((folder / "run_manifest.json").read_text())
        normalization_path = folder / "normalization.json"
        if file_sha(self.path) != CHECKPOINT_SHA or manifest["sha256"] != CHECKPOINT_SHA:
            raise ValueError("Lab 3 reference checkpoint hash mismatch")
        if manifest["state_sha256"] != STATE_SHA or manifest["features"] != cfg.features:
            raise ValueError("Lab 3 model manifest mismatch")
        if file_sha(normalization_path) != run["files"]["normalization.json"]:
            raise ValueError("Lab 3 normalization hash mismatch")
        normal = json.loads(normalization_path.read_text())
        self.mean, self.scale = np.array(normal["mean"]), np.array(normal["scale"])
        self.threshold = float(manifest["threshold"])
        self.sha256, self.run_id = CHECKPOINT_SHA, manifest["run_id"]
        if not 0 < self.threshold < 1 or np.any(self.scale <= 0):
            raise ValueError("Invalid Lab 3 normalization/threshold")
        digest = hashlib.sha256()
        self.weights = []
        # No pickle is executed. The six storage offsets, order and shapes are
        # known for the pinned archive; byte order and state hash are verified.
        with ZipFile(self.path) as archive:
            if archive.read("model/byteorder") != b"little":
                raise ValueError("Unexpected checkpoint byte order")
            for i, (key, shape) in enumerate(zip(KEYS, SHAPES)):
                name = f"model/data/{i}"
                if archive.getinfo(name).file_size != 4 * int(np.prod(shape)):
                    raise ValueError(f"Unexpected tensor storage: {name}")
                raw = archive.read(name)
                digest.update(key.encode())
                digest.update(raw)
                self.weights.append(np.frombuffer(raw, dtype="<f4").reshape(shape).copy())
        if digest.hexdigest() != STATE_SHA:
            raise ValueError("Lab 3 state hash mismatch")

    def probability(self, x):
        z = ((x - self.mean) / self.scale).astype(np.float32)
        for i in (0, 2, 4):
            z = z @ self.weights[i].T + self.weights[i + 1]
            if i < 4:
                z = np.maximum(z, np.float32(0))
        return (1 / (1 + np.exp(-np.clip(z[:, 0], -80, 80)))).astype(np.float64)


def confidence(probability, threshold):
    """Normalized margin from actual class decision threshold; not calibrated posterior."""
    return np.where(probability >= threshold, (probability - threshold) / (1 - threshold),
                    (threshold - probability) / threshold)


def torch_parity(reference, x):
    """On GitHub Actions, compare portable inference with actual PyTorch."""
    import torch
    from src.lab3.model import load_checkpoint

    model, checkpoint = load_checkpoint(reference.path)
    np.testing.assert_array_equal(reference.mean, checkpoint["normalization"]["mean"])
    np.testing.assert_array_equal(reference.scale, checkpoint["normalization"]["scale"])
    if float(checkpoint["threshold"]) != reference.threshold:
        raise AssertionError("DL threshold mismatch")
    z = ((x - reference.mean) / reference.scale).astype(np.float32)
    with torch.inference_mode():
        expected = torch.sigmoid(model(torch.from_numpy(z))).numpy()
    error = float(np.max(np.abs(expected - reference.probability(x))))
    if error > 1e-5:
        raise AssertionError(f"NumPy/PyTorch parity failed: {error}")
    if not np.array_equal(expected >= reference.threshold, reference.probability(x) >= reference.threshold):
        raise AssertionError("NumPy/PyTorch predicted classes differ")
    return error
