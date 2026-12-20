"""A bounded, seed-controlled generator for labeled Wine Quality tabular data."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.lab5.config import COLUMNS, CONFIG, FEATURES, ROOT, GeneratorConfig, load_config


def load_reference():
    """Read only the verified real training partition, never validation or test."""
    path = ROOT / "data/processed/lab2/train.csv"
    manifest = json.loads((ROOT / "reports/LAB2/split_manifest.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["parts"]["train"]["sha256"]:
        raise ValueError("Real train hash mismatch")
    frame = pd.read_csv(path, float_precision="round_trip")
    if list(frame.columns) != COLUMNS + ["group_id"]:
        raise ValueError("Unexpected reference schema")
    return frame[COLUMNS]


class Generator:
    """Fit once to the real train; generate independent reproducible batches."""

    def __init__(self, reference: pd.DataFrame):
        if list(reference.columns) != COLUMNS:
            raise ValueError("Unexpected reference columns")
        x = reference[FEATURES].to_numpy(dtype=float)
        y = reference.target.to_numpy()
        if not np.isfinite(x).all() or set(y) != {0, 1}:
            raise ValueError("Reference must be finite and contain both binary classes")
        self.minimum = x.min(axis=0)
        self.maximum = x.max(axis=0)
        self.std = x.std(axis=0)
        self.positive_share = float(y.mean())
        self.by_class = [x[y == label] for label in (0, 1)]

    def generate(self, cfg: GeneratorConfig) -> pd.DataFrame:
        rng = np.random.default_rng(cfg.seed)
        share = self.positive_share if cfg.positive_class_share is None else cfg.positive_class_share
        count = round(cfg.n_rows * share)
        y = np.zeros(cfg.n_rows, dtype=np.int64)
        y[:count] = 1
        rng.shuffle(y)

        if cfg.mode == "similar":
            # Conditional bootstrap preserves multivariate dependence and label association.
            x = np.empty((cfg.n_rows, len(FEATURES)))
            for label, pool in enumerate(self.by_class):
                mask = y == label
                x[mask] = pool[rng.integers(len(pool), size=int(mask.sum()))]
            x += rng.normal(size=x.shape) * (self.std * cfg.jitter_std)
        else:
            # Independent uniform noise within the observed train bounds.
            x = rng.uniform(self.minimum, self.maximum, size=(cfg.n_rows, len(FEATURES)))

        for name, amount in cfg.mean_shift_std.items():
            index = FEATURES.index(name)
            x[:, index] += amount * self.std[index]
        x = np.clip(x, self.minimum, self.maximum)

        n_flip = round(cfg.n_rows * cfg.label_flip_fraction)
        if n_flip:
            indices = rng.choice(cfg.n_rows, n_flip, replace=False)
            y[indices] = 1 - y[indices]

        frame = pd.DataFrame(x, columns=FEATURES)
        frame["target"] = y
        return frame


def csv_bytes(frame):
    """Canonical UTF-8 CSV with LF, fixed precision and no index."""
    stream = io.StringIO(newline="")
    frame.to_csv(stream, index=False, float_format="%.12g", lineterminator="\n")
    return stream.getvalue().encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=ROOT / "data/synthetic/lab5/generated.csv")
    parser.add_argument("--mode", choices=["similar", "random"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--rows", type=int)
    args = parser.parse_args()
    cfg = load_config(args.config)
    changes = {key: value for key, value in (("mode", args.mode), ("seed", args.seed),
                                           ("n_rows", args.rows)) if value is not None}
    cfg = cfg.changed(**changes)
    payload = csv_bytes(Generator(load_reference()).generate(cfg))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(payload)
    print(f"{args.output}: rows={cfg.n_rows}; SHA-256={hashlib.sha256(payload).hexdigest()}")


if __name__ == "__main__":
    main()
