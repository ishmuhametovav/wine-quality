"""Windowed drift using Evidently PSI, SciPy KS-D and prediction CSI."""
import argparse
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import ValueDrift
from scipy.stats import ks_2samp

from src.lab7.config import FEATURES, load_config

COLUMNS = FEATURES + ["probability"]


class WindowMonitor:
    """Fit reference once; evaluate a window independently of synthetic labels."""

    def __init__(self, cfg, reference):
        self.cfg = cfg
        self.reference = reference.reset_index(drop=True)
        self.definition = DataDefinition(numerical_columns=COLUMNS)
        self.reference_data = Dataset.from_pandas(self.reference[COLUMNS], self.definition)

    def inspect(self, current, scenario, start, onset=None):
        cfg = self.cfg
        if len(current) != cfg.window_size:
            raise ValueError("Incomplete monitoring window")
        measures = [ValueDrift(column=c, method="psi", threshold=cfg.psi_threshold) for c in FEATURES]
        measures.append(ValueDrift(column="probability", method="psi", threshold=cfg.csi_threshold))
        snapshot = Report(measures).run(Dataset.from_pandas(current[COLUMNS].reset_index(drop=True), self.definition),
                                        self.reference_data, name=f"{scenario}_{start}")
        # CSI is PSI applied to the continuous model score. KS here is the D statistic, not p-value.
        metric_rows = snapshot.dict()["metrics"]
        scores = {m["config"]["column"]: float(m["value"]) for m in metric_rows}
        if set(scores) != set(COLUMNS) or not all(np.isfinite(list(scores.values()))):
            raise ValueError("Unexpected Evidently drift metrics")
        end = start + len(current)
        features = []
        for feature in FEATURES:
            d = float(ks_2samp(self.reference[feature], current[feature], method="asymp").statistic)
            psi = scores[feature]
            features.append({"scenario": scenario, "window_start": start, "window_end": end,
                             "feature": feature, "psi": psi, "ks": d,
                             "psi_alert": psi >= cfg.psi_threshold, "ks_alert": d >= cfg.ks_threshold})
        psi_alert = [r["feature"] for r in features if r["psi_alert"]]
        ks_alert = [r["feature"] for r in features if r["ks_alert"]]
        csi = scores["probability"]
        alert = bool(psi_alert or ks_alert or csi >= cfg.csi_threshold)
        summary = {"scenario": scenario, "window_start": start, "window_end": end,
                   "onset": "" if onset is None else onset,
                   "phase": "clean" if onset is None or end <= onset else ("mixed" if start < onset else "drift"),
                   "max_psi": max(r["psi"] for r in features), "max_ks": max(r["ks"] for r in features),
                   "csi": csi, "psi_alert_features": ";".join(psi_alert), "ks_alert_features": ";".join(ks_alert),
                   "csi_alert": csi >= cfg.csi_threshold, "alert": alert,
                   "target_share": float(current.target.mean()), "predicted_share": float(current.predicted.mean()),
                   "refusal_rate": float(current.refused.mean())}
        return summary, features, snapshot

    def scan(self, stream, scenario, onset=None):
        rows, features, representative = [], [], None
        cfg = self.cfg
        for start in range(0, len(stream) - cfg.window_size + 1, cfg.window_step):
            row, ff, snapshot = self.inspect(stream.iloc[start:start+cfg.window_size], scenario, start, onset)
            rows.append(row)
            features.extend(ff)
            if representative is None and row["alert"] and row["phase"] != "clean":
                representative = snapshot
        if representative is None:
            representative = snapshot
        return rows, features, representative


def summarize(cfg, windows, scenario, onset):
    clean = sum(r["alert"] for r in windows if r["phase"] == "clean")
    alerts = [r for r in windows if r["alert"] and r["phase"] != "clean"]
    first = alerts[0] if alerts else None
    delay = first["window_end"] - onset if first and onset is not None else None
    passed = clean <= cfg.max_clean_alerts and (onset is None or (delay is not None and delay <= cfg.detection_deadline_rows))
    return {"scenario": scenario, "windows": len(windows), "onset": "" if onset is None else onset,
            "first_alert_start": first["window_start"] if first else "",
            "first_alert_end": first["window_end"] if first else "", "delay_rows": delay if delay is not None else "",
            "deadline_rows": cfg.detection_deadline_rows, "false_alerts": clean,
            "alert_windows": sum(r["alert"] for r in windows), "verdict": "PASS" if passed else "FAIL"}

def main():
    parser = argparse.ArgumentParser(description="Compute Evidently drift in a compatible Python runtime")
    parser.add_argument("--streams", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config()
    combined = pd.read_csv(args.streams, float_precision="round_trip")
    streams = {
        name: combined.loc[combined.scenario == name].sort_values("row_index").reset_index(drop=True)
        for name in ("reference", "clean", "mean_shift", "class_share")
    }
    for name, frame in streams.items():
        expected = cfg.reference_rows if name == "reference" else cfg.stream_rows
        if len(frame) != expected or frame.row_index.tolist() != list(range(expected)):
            raise ValueError(f"Invalid stream: {name}")
    mon = WindowMonitor(cfg, streams["reference"])
    windows, features, summaries = [], [], []
    for name in ("clean", "mean_shift", "class_share"):
        onset = None if name == "clean" else cfg.drift_onset
        rr, ff, snapshot = mon.scan(streams[name], name, onset)
        result = summarize(cfg, rr, name, onset)
        print("Drift", result, flush=True)
        if result["verdict"] != "PASS":
            raise AssertionError(f"Drift drill failed: {result}")
        windows.extend(rr)
        features.extend(ff)
        summaries.append(result)
        if name == "class_share":
            snapshot.save_html(str(args.output / "evidently_report.html"))
            (args.output / "evidently_report.json").write_text(
                json.dumps(snapshot.dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.output / "drift_results.json").write_text(json.dumps({
        "windows": windows, "features": features, "summaries": summaries
    }, ensure_ascii=False), encoding="utf-8")
    versions = [f"{name}=={version(name)}" for name in ("evidently", "pydantic", "numpy", "pandas", "scipy", "scikit-learn")]
    (args.output / "evidently_environment.txt").write_text(
        "\n".join([platform.platform(), sys.version, sys.executable, *versions]) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
