"""Isolated process for fitting and measuring Linux resident memory."""
import argparse
import resource
import time
from pathlib import Path

import numpy as np

from src.lab2.data import write_json
from src.lab4.config import load_config
from src.lab4.reference import Reference
from src.lab4.validator import calibrate, fit


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "chunk"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    cfg = load_config()
    reference = Reference(cfg)
    split = cfg.path("split_dir")
    args.out.mkdir(parents=True, exist_ok=True)
    baseline, start = rss(), time.perf_counter()
    params = fit(args.train or split / "train.csv", args.mode, cfg)
    if not args.benchmark:
        params = calibrate(params, split / "validation.csv", cfg, reference)
    elapsed, peak = time.perf_counter() - start, rss()
    np.savez_compressed(args.out / "params.npz", **params)
    write_json(args.out / "worker.json", {"seconds": elapsed, "peak_mib": peak, "baseline_mib": baseline,
                                          "rows": int(params["counts"].sum())})


if __name__ == "__main__":
    main()
