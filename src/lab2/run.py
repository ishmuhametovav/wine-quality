"""Run Lab 2, register experiments, and generate the report from results."""
import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

# Fix numerical-library thread counts before their imports.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score

from src.lab1 import FEATURES
from src.lab2.config import CONFIG, ROOT, load_config, negative_config_tests
from src.lab2.data import Dataset, file_sha, prepare, write_json
from src.lab2.report import generate
from src.lab2.train import check_scaler, fit_scaler

MODES = ("full", "chunk")


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def worker(mode, path, *args):
    subprocess.run([sys.executable, "-m", "src.lab2.train", "--mode", mode, "--out", str(path), *map(str, args)],
                   check=True, cwd=ROOT)
    return json.loads((path / "worker.json").read_text())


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
    for index, group in enumerate(groups):
        group_rows.setdefault(group, []).append(index)
    samples = list(group_rows.values())
    point = metrics(y, probability, prediction)
    draws = {key: [] for key in point}
    while len(draws["f1"]) < cfg.bootstrap_repeats:
        indices = np.concatenate([samples[i] for i in rng.integers(len(samples), size=len(samples))])
        if len(np.unique(y[indices])) < 2:
            continue
        values = metrics(y[indices], probability[indices], prediction[indices])
        for key, value in values.items():
            draws[key].append(value)
    return [{"metric": key, "value": float(value), "ci_low": float(np.quantile(draws[key], 0.025)),
             "ci_high": float(np.quantile(draws[key], 0.975))} for key, value in point.items()]


def score_once(cfg, bundles, manifest):
    # Test is traversed once after both modes and repeats have been frozen.
    labels, groups = [], []
    probs = {mode: [] for mode in bundles}
    for frame in pd.read_csv(cfg.path("split_dir") / "test.csv", chunksize=cfg.chunk_size, float_precision="round_trip"):
        labels.extend(frame.target)
        groups.extend(frame.group_id)
        for mode, bundle in bundles.items():
            probs[mode].extend(bundle["pipeline"].predict_proba(frame[FEATURES].to_numpy(dtype=float))[:, 1])
    y = np.asarray(labels)
    scores = {key: np.asarray(value) for key, value in probs.items()}
    prior = manifest["parts"]["train"]["class_1"] / manifest["parts"]["train"]["rows"]
    scores["baseline"] = np.full(len(y), prior)
    prediction = {key: (scores[key] >= bundle["threshold"]).astype(int) for key, bundle in bundles.items()}
    prediction["baseline"] = np.zeros(len(y), dtype=int)
    return y, groups, scores, prediction


def leakage_check(cfg, bundles):
    split = cfg.path("split_dir")
    reference = fit_scaler(Dataset(split / "train.csv", "chunk", cfg.chunk_size), "chunk")
    for mode in MODES:
        check_scaler(bundles[mode]["pipeline"].named_steps["scaler"], reference)
    wrong = fit_scaler(Dataset(split / "train.csv", "chunk", cfg.chunk_size), "chunk")
    # Intentionally fit on held-out data, only as a negative control after test scoring.
    for part in ("validation", "test"):
        for x, _ in Dataset(split / f"{part}.csv", "chunk", cfg.chunk_size).batches():
            wrong.partial_fit(x)
    try:
        check_scaler(wrong, reference)
    except AssertionError as exc:
        return f"full/chunk train-only scaler: PASS\nall-data scaler: BLOCKED; {exc}\n"
    raise AssertionError("Leakage trap was not detected")


def benchmark(cfg, temp, manifest, alpha):
    rows = []
    original = cfg.path("split_dir") / "train.csv"
    for multiplier in cfg.memory_multipliers:
        target = temp / "benchmark.csv"
        with target.open("wb") as dest:
            for i in range(multiplier):
                with original.open("rb") as src:
                    if i:
                        src.readline()
                    shutil.copyfileobj(src, dest, length=65536)
        for mode in MODES:
            w = worker(mode, temp / f"bench_{mode}_{multiplier}", "--train", target, "--benchmark-alpha", alpha)
            rows.append({"mode": mode, "multiplier": multiplier,
                         "rows": manifest["parts"]["train"]["rows"] * multiplier, **w})
        target.unlink()
    return rows


def figures(out, y, scores, prediction, bench):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dest = out / "figures"
    dest.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    for mode in MODES:
        precision, recall, _ = precision_recall_curve(y, scores[mode])
        ap = average_precision_score(y, scores[mode])
        ax.plot(recall, precision, label=f"{mode}: AP={ap:.3f}")
    ax.axhline(y.mean(), linestyle="--", color="gray", label="Positive class share")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall on held-out test")
    ax.legend()
    fig.tight_layout()
    fig.savefig(dest / "precision_recall.png", dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, mode in zip(axes, MODES):
        m = confusion_matrix(y, prediction[mode], labels=[0, 1])
        ax.imshow(m, cmap="Blues", vmin=0)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(m[i, j]), ha="center", va="center",
                        color="white" if m[i, j] > m.max() / 2 else "black")
        ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted", ylabel="Actual", title=mode)
    fig.tight_layout()
    fig.savefig(dest / "confusion_matrices.png", dpi=140)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for mode in MODES:
        r = [b for b in bench if b["mode"] == mode]
        ax.plot([b["rows"] for b in r], [b["peak_mib"] for b in r], "o-", label=mode)
    ax.set(xlabel="Training rows", ylabel="Peak RSS (MiB)", title="Memory scaling: one epoch")
    ax.set_xscale("log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(dest / "memory_scaling.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="CI: validate schema and actual split/training checks")
    args = parser.parse_args()
    cfg = load_config()
    negative = negative_config_tests(cfg)
    manifest = prepare(cfg)
    print("Split:", manifest["parts"], flush=True)
    with tempfile.TemporaryDirectory(prefix="wine_lab2_") as directory:
        temp = Path(directory)
        workers, bundles = {}, {}
        labels = list(MODES) if args.check else ["full", "chunk", "full_repeat", "chunk_repeat"]
        for label in labels:
            print("Training", label, flush=True)
            workers[label] = worker(label.split("_")[0], temp / label)
            bundles[label] = joblib.load(temp / label / "model.joblib")
        if args.check:
            leakage_check(cfg, bundles)
            print("LAB2 smoke check passed")
            return
        y, groups, scores, prediction = score_once(cfg, bundles, manifest)
        leakage = leakage_check(cfg, bundles)
        repeats = {}
        for mode in MODES:
            label = mode + "_repeat"
            difference = float(np.max(np.abs(scores[mode] - scores[label])))
            repeats[mode] = difference
            if workers[mode]["best"] != workers[label]["best"] or difference > 1e-12:
                raise AssertionError(f"Repeat mismatch: {mode}: {difference}")
        all_metrics = {label: bootstrap(y, groups, scores[label], prediction[label], cfg)
                       for label in ["baseline", *labels]}
        print("Measuring memory scaling", flush=True)
        benches = benchmark(cfg, temp, manifest, workers["full"]["best"]["alpha"])

        import mlflow
        out = cfg.path("report_dir")
        out.mkdir(parents=True, exist_ok=True)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        shutil.copyfile(temp / "full" / "model.joblib", out / "ml_model.joblib")
        shutil.copyfile(temp / "chunk" / "model.joblib", out / "ml_model_chunk.joblib")
        write_json(out / "split_manifest.json", manifest)
        (out / "config_negative_test.log").write_text(negative, encoding="utf-8")
        (out / "leakage_test.log").write_text(leakage, encoding="utf-8")
        (out / "environment.txt").write_text(
            f"Python {platform.python_version()}\n{platform.platform()}\n"
            f"scikit-learn=={sklearn.__version__}\npandas=={pd.__version__}\nnumpy=={np.__version__}\n"
            f"joblib=={joblib.__version__}\nmlflow-skinny=={mlflow.__version__}\n", encoding="utf-8")
        grid = [{"mode": mode, **item} for mode in MODES for item in workers[mode]["grid"]]
        save_csv(out / "validation_grid.csv", grid)
        save_csv(out / "memory_compare.csv", [{"mode": mode, **{k: workers[mode][k] for k in ("seconds", "peak_mib", "baseline_mib")}} for mode in MODES])
        save_csv(out / "memory_scaling.csv", benches)
        figures(out, y, scores, prediction, benches)
        mlflow.set_tracking_uri(cfg.path("tracking_dir").as_uri())
        mlflow.set_experiment("wine_quality_lab2")
        runs = {}
        results = []
        for label in ["baseline", *labels]:
            with mlflow.start_run(run_name=label) as run:
                runs[label] = run.info.run_id
                mlflow.log_params({"mode": label, "seed": cfg.seed, "quality_threshold": 7,
                                   "code_commit": commit, "config_sha256": file_sha(CONFIG),
                                   "train_sha256": manifest["parts"]["train"]["sha256"],
                                   "validation_sha256": manifest["parts"]["validation"]["sha256"],
                                   "test_sha256": manifest["parts"]["test"]["sha256"]})
                mlflow.log_artifact(str(CONFIG))
                mlflow.log_artifact(str(out / "split_manifest.json"))
                if label != "baseline":
                    w = workers[label]
                    mlflow.log_params({"alpha": w["best"]["alpha"], "probability_threshold": w["best"]["threshold"],
                                       "epochs": cfg.epochs, "chunk_size": cfg.chunk_size,
                                       "model_sha256": w["model_sha256"]})
                    mlflow.log_metrics({"seconds": w["seconds"], "peak_mib": w["peak_mib"], "validation_f1": w["best"]["f1"]})
                    mlflow.log_artifact(str(temp / label / "model.joblib"))
                    mlflow.log_artifact(str(temp / label / "worker.json"))
                entries = []
                for metric in all_metrics[label]:
                    for key in ("value", "ci_low", "ci_high"):
                        mlflow.log_metric(f"{metric['metric']}_{key}", metric[key])
                    entries.append({"mode": label, **metric, "run_id": runs[label]})
                save_csv(temp / f"{label}_metrics.csv", entries)
                mlflow.log_artifact(str(temp / f"{label}_metrics.csv"))
                results.extend(entries)
                if label in MODES:
                    mlflow.log_artifact(str(out / "memory_scaling.csv"))
                    mlflow.log_artifact(str(out / "validation_grid.csv"))
                    mlflow.log_artifacts(str(out / "figures"), artifact_path="figures")
        for b in benches:
            with mlflow.start_run(run_name=f"memory_{b['mode']}_{b['multiplier']}x") as run:
                runs[f"memory_{b['mode']}_{b['multiplier']}x"] = run.info.run_id
                mlflow.log_params({"mode": b["mode"], "multiplier": b["multiplier"], "rows": b["rows"],
                                   "seed": cfg.seed, "alpha": workers["full"]["best"]["alpha"],
                                   "chunk_size": cfg.chunk_size, "epochs": 1, "code_commit": commit})
                mlflow.log_metrics({key: b[key] for key in ("peak_mib", "baseline_mib", "seconds")})
        save_csv(out / "memory_compare.csv", [
            {"mode": mode, **{k: workers[mode][k] for k in ("seconds", "peak_mib", "baseline_mib")},
             "run_id": runs[mode]} for mode in MODES])
        save_csv(out / "memory_scaling.csv", [
            {**b, "run_id": runs[f"memory_{b['mode']}_{b['multiplier']}x"]} for b in benches])
        save_csv(out / "ml_metrics.csv", results)
        write_json(out / "model_manifest.json", {
            mode: {"file": "ml_model.joblib" if mode == "full" else "ml_model_chunk.joblib",
                   "sha256": workers[mode]["model_sha256"], "threshold": bundles[mode]["threshold"],
                   "alpha": bundles[mode]["alpha"], "features": FEATURES,
                   "run_id": runs[mode], "reload_match": workers[mode]["reload_match"]} for mode in MODES})
        mode_probability_diff = float(np.max(np.abs(scores["full"] - scores["chunk"])))
        (out / "reproduce.log").write_text(
            "\n".join(f"{m}: primary={runs[m]}; repeat={runs[m+'_repeat']}; max_probability_diff={repeats[m]:.17g}; match=True"
                      for m in MODES) + f"\nfull_vs_chunk: max_probability_diff={mode_probability_diff:.17g}\n",
            encoding="utf-8")
        metric_diff = max(abs(a["value"] - b["value"]) for a, b in zip(all_metrics["full"], all_metrics["chunk"]))
        chunk_peaks = [b["peak_mib"] for b in benches if b["mode"] == "chunk"]
        growth = max(chunk_peaks) - chunk_peaks[0]
        checks = {"date": date.today().isoformat(), "config_sha": file_sha(CONFIG),
                  "full_repeat": repeats["full"], "chunk_repeat": repeats["chunk"],
                  "metric_diff": metric_diff, "memory_growth": growth, "mode_probability_diff": mode_probability_diff,
                  "memory_verdict": "в пределах допуска" if growth <= cfg.memory_tolerance_mib else "превышен допуск; требуется исследование",
                  "metric_explanation": "совпадение в пределах допуска" if metric_diff <= cfg.metric_tolerance else
                  f"допуск превышен; alpha/порог full={workers['full']['best']['alpha']}/{workers['full']['best']['threshold']}, "
                  f"chunk={workers['chunk']['best']['alpha']}/{workers['chunk']['best']['threshold']}; "
                  f"максимальная разница вероятностей={mode_probability_diff:.3g}. Возможны численные различия "
                  "при накоплении статистик и различия выбора параметров на validation"}
        generate(cfg, out, manifest, workers, results, benches, runs, checks, commit)
        print("Run IDs:", json.dumps(runs), "\nReport:", out / "lab2_report.md", flush=True)


if __name__ == "__main__":
    main()
