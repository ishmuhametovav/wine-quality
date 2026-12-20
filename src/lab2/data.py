"""Deterministic, group-safe CSV split and streaming input."""
import hashlib
import json
import sqlite3

import numpy as np
import pandas as pd

from src.lab1 import FEATURES, SOURCE
from src.lab2.config import load_config

PARTS = ("train", "validation", "test")
COLUMNS = FEATURES + ["target", "group_id"]


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def group_id(values, seed):
    # Serialize exact numeric values, not labels or wine type.
    canonical = np.array(values, dtype="<f8", copy=True)
    canonical[canonical == 0] = 0
    canonical[np.isnan(canonical)] = np.nan
    return hashlib.sha256(seed.to_bytes(4, "little") + canonical.tobytes()).hexdigest()


def partition(key, ratios):
    number = int(key[:16], 16) / 2**64
    return PARTS[0] if number < ratios[0] else PARTS[1] if number < sum(ratios[:2]) else PARTS[2]


def prepare(cfg):
    raw_dir, split_dir = cfg.path("raw_dir"), cfg.path("split_dir")
    split_dir.mkdir(parents=True, exist_ok=True)
    sources = []
    for item in SOURCE["files"]:
        file = raw_dir / item["name"]
        if file.stat().st_size != item["size"] or file_sha(file) != item["sha256"]:
            raise ValueError(f"Raw hash mismatch: {file}")
        sources.append({"file": item["name"], "sha256": item["sha256"], "bytes": item["size"]})
    counts = {part: [0, 0] for part in PARTS}
    for part in PARTS:
        pd.DataFrame(columns=COLUMNS).to_csv(split_dir / f"{part}.csv", index=False)
    for source in sources:
        for frame in pd.read_csv(raw_dir / source["file"], sep=";", chunksize=cfg.chunk_size, float_precision="round_trip"):
            if list(frame.columns) != FEATURES + ["quality"]:
                raise ValueError("Unexpected input schema")
            batch = frame[FEATURES].copy()
            batch["target"] = (frame["quality"] >= cfg.quality_threshold).astype(int)
            batch["group_id"] = [group_id(row, cfg.seed) for row in batch[FEATURES].to_numpy()]
            labels = batch["group_id"].map(lambda key: partition(key, cfg.split_ratios))
            for part in PARTS:
                selected = batch.loc[labels == part, COLUMNS]
                counts[part][0] += int((selected.target == 0).sum())
                counts[part][1] += int((selected.target == 1).sum())
                selected.to_csv(split_dir / f"{part}.csv", mode="a", header=False, index=False, float_format="%.17g")
    if sum(map(sum, counts.values())) != 6497 or any(min(n) == 0 for n in counts.values()):
        raise AssertionError(f"Unexpected split counts: {counts}")
    # Disk-backed audit: no feature group may occur in two different parts.
    audit_file = split_dir / "group_audit.sqlite"
    audit_file.unlink(missing_ok=True)
    with sqlite3.connect(audit_file) as db:
        db.execute("CREATE TABLE groups (id TEXT PRIMARY KEY, part TEXT NOT NULL)")
        for part in PARTS:
            for frame in pd.read_csv(split_dir / f"{part}.csv", chunksize=cfg.chunk_size, float_precision="round_trip"):
                for values, key in zip(frame[FEATURES].to_numpy(), frame.group_id):
                    if group_id(values, cfg.seed) != key or partition(key, cfg.split_ratios) != part:
                        raise AssertionError("Split group hash mismatch")
                    db.execute("INSERT OR IGNORE INTO groups VALUES (?,?)", (key, part))
                    if db.execute("SELECT part FROM groups WHERE id=?", (key,)).fetchone()[0] != part:
                        raise AssertionError("Feature group leakage")
        groups = db.execute("SELECT COUNT(*) FROM groups").fetchone()[0]
    audit_file.unlink()
    manifest = {"sources": sources, "seed": cfg.seed, "split_ratios": cfg.split_ratios, "feature_groups": groups,
                "cross_split_groups": 0, "parts": {part: {"rows": sum(counts[part]), "class_0": counts[part][0],
                                                   "class_1": counts[part][1], "sha256": file_sha(split_dir / f"{part}.csv")}
                                               for part in PARTS}}
    write_json(split_dir / "split_manifest.json", manifest)
    return manifest


class Dataset:
    """Full mode stores one frame; chunk mode rereads bounded CSV batches."""

    def __init__(self, path, mode, chunk_size):
        self.path, self.mode, self.chunk_size = path, mode, chunk_size
        self.frame = pd.read_csv(path, float_precision="round_trip") if mode == "full" else None

    def batches(self):
        frames = [self.frame] if self.frame is not None else pd.read_csv(
            self.path, chunksize=self.chunk_size, float_precision="round_trip")
        for frame in frames:
            if list(frame.columns) != COLUMNS:
                raise ValueError("Unexpected processed columns")
            yield frame[FEATURES].to_numpy(dtype=float), frame.target.to_numpy(dtype=int)


if __name__ == "__main__":
    print(json.dumps(prepare(load_config()), indent=2))
