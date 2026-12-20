"""Reuse the verified Lab 2 split and implement two equivalent batch streams."""
import json

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, IterableDataset, TensorDataset

from src.lab1 import FEATURES
from src.lab2.data import COLUMNS, file_sha
from src.lab3.config import ROOT


def verify_split(cfg):
    manifest = json.loads((ROOT / "reports/LAB2/split_manifest.json").read_text())
    if manifest["seed"] != cfg.seed or manifest["cross_split_groups"] != 0:
        raise ValueError("Lab 2 split does not match Lab 3 seed or group constraints")
    for part, record in manifest["parts"].items():
        path = cfg.path("split_dir") / f"{part}.csv"
        if file_sha(path) != record["sha256"]:
            raise ValueError(f"Lab 2 split hash mismatch: {part}")
    return manifest


def frames(path, size=None):
    data = pd.read_csv(path, chunksize=size, float_precision="round_trip")
    iterable = (data,) if size is None else data
    for frame in iterable:
        if list(frame.columns) != COLUMNS:
            raise ValueError("Unexpected CSV schema")
        yield frame


def fit_normalization(cfg):
    scaler = StandardScaler()
    for frame in frames(cfg.path("split_dir") / "train.csv", cfg.chunk_size):
        scaler.partial_fit(frame[FEATURES].to_numpy(dtype=np.float64))
    return {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "n_features": len(FEATURES), "fit_on": "train"}


def tensors(frame, normalization):
    x = frame[FEATURES].to_numpy(dtype=np.float64)
    x = (x - np.array(normalization["mean"])) / np.array(normalization["scale"])
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    y = frame.target.to_numpy(dtype=np.float32)
    return torch.from_numpy(x), torch.from_numpy(y)


class CSVStream(IterableDataset):
    """Read only one CSV chunk at a time; DataLoader forms mini-batches."""

    def __init__(self, path, chunk_size, normalization):
        super().__init__()
        self.path = path
        self.chunk_size = chunk_size
        self.normalization = normalization

    def __iter__(self):
        for frame in frames(self.path, self.chunk_size):
            x, y = tensors(frame, self.normalization)
            for idx in range(len(y)):
                yield x[idx], y[idx]


def loader(path, cfg, normalization, mode):
    if mode == "full":
        frame = next(frames(path))
        x, y = tensors(frame, normalization)
        dataset = TensorDataset(x, y)
    elif mode == "chunk":
        dataset = CSVStream(path, cfg.chunk_size, normalization)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    # Both modes emit the identical ordered mini-batches, without dropping rows.
    return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=0)


def compare_loaders(cfg, normalization):
    from itertools import zip_longest

    path = cfg.path("split_dir") / "train.csv"
    count = 0
    for pair in zip_longest(loader(path, cfg, normalization, "full"),
                            loader(path, cfg, normalization, "chunk")):
        if pair[0] is None or pair[1] is None:
            raise AssertionError("Batch counts differ")
        (x1, y1), (x2, y2) = pair
        if not torch.equal(x1, x2) or not torch.equal(y1, y2):
            raise AssertionError("Loader content or order differs")
        count += len(y1)
    return count
