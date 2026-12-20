"""Orchestrate isolated training, evaluate frozen models, log MLflow and report."""
import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
from datetime import date
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve

from src.lab1 import FEATURES
from src.lab2.data import file_sha, write_json
from src.lab3.config import CONFIG, ROOT, load_config, negative_config_tests
from src.lab3.data import compare_loaders, fit_normalization, verify_split
from src.lab3.evaluate import bootstrap, score_test, validation_probabilities
from src.lab3.model import configure, load_checkpoint

MODES = ("full", "chunk")


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def worker(mode, out, normalization, *args):
    subprocess.run([sys.executable, "-m", "src.lab3.train", "--mode", mode,
                    "--out", str(out), "--normalization", str(normalization), *map(str, args)],
                   check=True, cwd=ROOT)
    return json.loads((out / "worker.json").read_text())


def benchmark(cfg, temp, manifest, normpath):
    rows = []
    source = cfg.path("split_dir") / "train.csv"
    for multiplier in cfg.memory_multipliers:
        dest = temp / "bench.csv"
        with dest.open("wb") as file:
            for i in range(multiplier):
                with source.open("rb") as src:
                    if i:
                        src.readline()
                    shutil.copyfileobj(src, file, length=65536)
        for mode in MODES:
            print("Memory benchmark", mode, multiplier, flush=True)
            result = worker(mode, temp / f"memory_{mode}_{multiplier}x", normpath,
                            "--train", dest, "--benchmark")
            rows.append({"mode": mode, "multiplier": multiplier,
                         "rows": manifest["parts"]["train"]["rows"] * multiplier, **result})
        dest.unlink()
    return rows


def plots(out, workers, y, probabilities, predictions, bench):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = out / "figures"
    folder.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for mode in MODES:
        history = workers[mode]["history"]
        epochs = [x["epoch"] for x in history]
        axes[0].plot(epochs, [x["train_loss"] for x in history], label=f"{mode} train")
        axes[0].plot(epochs, [x["validation_loss"] for x in history], "--", label=f"{mode} validation")
        axes[1].plot(epochs, [x["validation_f1"] for x in history], label=mode)
    axes[0].set(xlabel="Epoch", ylabel="Weighted BCE loss", title="Learning curves")
    axes[1].set(xlabel="Epoch", ylabel="F1", title="Validation F1")
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "learning_curves.png", dpi=140)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for mode in MODES:
        precision, recall, _ = precision_recall_curve(y, probabilities[mode])
        ax.plot(recall, precision, label=f"{mode} AP={average_precision_score(y, probabilities[mode]):.3f}")
    ax.axhline(y.mean(), color="gray", linestyle="--", label="Positive class share")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall on held-out test")
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "precision_recall.png", dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, mode in zip(axes, MODES):
        m = confusion_matrix(y, predictions[mode], labels=[0, 1])
        ax.imshow(m, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(m[i, j]), ha="center", va="center",
                        color="white" if m[i, j] > m.max() / 2 else "black")
        ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted", ylabel="Actual", title=mode)
    fig.tight_layout()
    fig.savefig(folder / "confusion_matrices.png", dpi=140)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for mode in MODES:
        values = [b for b in bench if b["mode"] == mode]
        ax.plot([b["rows"] for b in values], [b["peak_mib"] for b in values], "o-", label=mode)
    ax.set(xlabel="Training rows", ylabel="Peak RSS (MiB)", title="Memory scaling: one epoch")
    ax.set_xscale("log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "memory_scaling.png", dpi=140)
    plt.close(fig)


def get_commit():
    exported = ROOT / "lab3_code_commit.txt"
    if exported.exists():
        result = exported.read_text().strip()
    else:
        result = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if len(result) != 40 or any(x not in "0123456789abcdef" for x in result):
        raise ValueError("Invalid source commit")
    return result


def accelerator():
    if torch.cuda.is_available():
        return "cuda", torch.cuda.get_device_name(0)
    if torch.backends.mps.is_available():
        return "mps", "Apple MPS"
    return None, "unavailable"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="CPU smoke check, no report")
    parser.add_argument("--allow-cpu-only", action="store_true", help="Only when no accelerator is available; parity explicitly untested")
    parser.add_argument("--archive", type=Path, help="Write actual result bundle for repository publication")
    args = parser.parse_args()
    cfg = load_config()
    configure(cfg.seed)
    device, device_name = accelerator()
    if not args.check and device is None and not args.allow_cpu_only:
        raise SystemExit("GPU/accelerator unavailable. Enable a GPU runtime or explicitly use --allow-cpu-only (parity NOT_TESTED).")
    manifest = verify_split(cfg)
    norm = fit_normalization(cfg)
    loader_rows = compare_loaders(cfg, norm)
    if loader_rows != manifest["parts"]["train"]["rows"]:
        raise AssertionError("Train loader row count differs from manifest")
    negative = negative_config_tests(cfg)
    with tempfile.TemporaryDirectory(prefix="wine_lab3_") as directory:
        temp = Path(directory)
        normpath = temp / "normalization.json"
        write_json(normpath, norm)
        if args.check:
            for mode in MODES:
                worker(mode, temp / mode, normpath, "--benchmark")
            print("LAB3 smoke passed: schema, verified split, same batches, one epoch each mode.")
            return
        workers, models = {}, {}
        labels = ["full", "chunk", "full_repeat", "chunk_repeat", "unseeded_1", "unseeded_2"]
        for label in labels:
            print("Training", label, flush=True)
            mode = "chunk" if label.startswith("chunk") else "full"
            worker_args = ("--unseeded",) if label.startswith("unseeded") else ()
            workers[label] = worker(mode, temp / label, normpath, *worker_args)
            models[label] = load_checkpoint(temp / label / "model.pt")
        for mode in MODES:
            a, b = workers[mode], workers[mode + "_repeat"]
            if a["final_state_sha256"] != b["final_state_sha256"] or a["best"] != b["best"] or a["history"] != b["history"]:
                raise AssertionError(f"Deterministic training mismatch for {mode}")
        negative_probs = [validation_probabilities(cfg, norm, models[l][0]) for l in ("unseeded_1", "unseeded_2")]
        unseeded_diff = float(np.max(np.abs(negative_probs[0] - negative_probs[1])))
        if workers["unseeded_1"]["initial_state_sha256"] == workers["unseeded_2"]["initial_state_sha256"] or unseeded_diff == 0:
            raise AssertionError("Unseeded negative control did not produce a difference")
        accelerator_models = {mode: load_checkpoint(temp / mode / "model.pt", device)[0]
                              for mode in MODES} if device else {}
        y, groups, probabilities, accel_probs = score_test(
            cfg, norm, {l: models[l] for l in labels[:4]}, accelerator_models)
        predictions = {l: (p >= models[l][1]["threshold"]).astype(int) for l, p in probabilities.items()}
        repeats = {m: float(np.max(np.abs(probabilities[m] - probabilities[m + "_repeat"]))) for m in MODES}
        if any(value != 0 for value in repeats.values()):
            raise AssertionError(f"Repeat probabilities differ: {repeats}")
        parity = []
        for mode in MODES:
            diff = float(np.max(np.abs(probabilities[mode] - accel_probs[mode]))) if device else None
            parity.append({"mode": mode, "device": device_name, "max_abs_diff": diff if diff is not None else "N/A",
                           "tolerance": cfg.device_tolerance,
                           "verdict": "PASS" if diff is not None and diff <= cfg.device_tolerance else
                           "FAIL" if diff is not None else "NOT_TESTED"})
        del accelerator_models
        if device == "cuda":
            torch.cuda.empty_cache()
        all_metrics = {l: bootstrap(y, groups, probabilities[l], predictions[l], cfg) for l in labels[:4]}
        benches = benchmark(cfg, temp, manifest, normpath)

        import mlflow
        from src.lab3.report import generate

        commit = get_commit()
        out = cfg.path("report_dir")
        out.mkdir(parents=True, exist_ok=True)
        for label, name in (("full", "dl_model.pt"), ("chunk", "dl_model_chunk.pt")):
            shutil.copyfile(temp / label / "model.pt", out / name)
        write_json(out / "split_manifest.json", manifest)
        write_json(out / "normalization.json", norm)
        (out / "loader_check.log").write_text(f"Same rows and batch order: PASS; rows={loader_rows}\n", encoding="utf-8")
        (out / "config_negative_test.log").write_text(negative, encoding="utf-8")
        (out / "seed_negative.log").write_text(
            "\n".join(f"{l}: initial={workers[l]['initial_state_sha256']}; final={workers[l]['final_state_sha256']}; seed_fixed=False"
                      for l in ("unseeded_1", "unseeded_2")) + f"\nmax_validation_probability_diff={unseeded_diff:.17g}\n",
            encoding="utf-8")
        (out / "environment.txt").write_text(
            f"Python {platform.python_version()}\n{platform.platform()}\n"
            f"torch=={torch.__version__}\nCUDA build={torch.version.cuda}\naccelerator={device_name}\n"
            f"scikit-learn=={sklearn.__version__}\npandas=={pd.__version__}\nnumpy=={np.__version__}\nmlflow=={mlflow.__version__}\n",
            encoding="utf-8")
        save_csv(out / "device_parity.csv", parity)
        curves = [{"mode": l, **r} for l in labels for r in workers[l]["history"]]
        save_csv(out / "learning_curves.csv", curves)
        plots(out, workers, y, probabilities, predictions, benches)
        mlflow.set_tracking_uri(cfg.path("tracking_dir").as_uri())
        experiment = mlflow.set_experiment("wine_quality_lab3")
        runs, results = {}, []
        for l in labels:
            w = workers[l]
            with mlflow.start_run(run_name=l) as run:
                runs[l] = run.info.run_id
                mlflow.log_params({"mode": l, "seed": cfg.seed if w["seed_fixed"] else "not_fixed",
                                   "code_commit": commit, "config_sha256": file_sha(CONFIG),
                                   "hidden_layers": str(cfg.hidden_layers), "batch_size": cfg.batch_size,
                                   "chunk_size": cfg.chunk_size, "pos_weight": w["pos_weight"],
                                   "threshold": w["best"]["threshold"], "model_sha256": w["model_sha256"],
                                   "best_epoch": w["best_epoch"], "train_sha256": manifest["parts"]["train"]["sha256"],
                                   "test_sha256": manifest["parts"]["test"]["sha256"]})
                mlflow.log_metrics({"seconds": w["seconds"], "peak_mib": w["peak_mib"], "epochs": w["epochs"],
                                    "validation_f1": w["best"]["f1"], "validation_loss_best": w["validation_loss"]})
                for row in w["history"]:
                    mlflow.log_metrics({k: row[k] for k in ("train_loss", "validation_loss", "validation_f1")}, step=row["epoch"])
                mlflow.log_artifact(str(temp / l / "model.pt"))
                mlflow.log_artifact(str(temp / l / "worker.json"))
                mlflow.log_artifact(str(CONFIG))
                if l in all_metrics:
                    entries = []
                    for metric in all_metrics[l]:
                        for k in ("value", "ci_low", "ci_high"):
                            mlflow.log_metric(f"{metric['metric']}_{k}", metric[k])
                        entries.append({"mode": l, **metric, "run_id": runs[l]})
                    results.extend(entries)
                    save_csv(temp / f"{l}_metrics.csv", entries)
                    mlflow.log_artifact(str(temp / f"{l}_metrics.csv"))
                if l in MODES:
                    mlflow.log_artifact(str(out / "device_parity.csv"))
                    mlflow.log_artifact(str(out / "normalization.json"))
                    mlflow.log_artifact(str(out / "split_manifest.json"))
                    mlflow.log_artifacts(str(out / "figures"), artifact_path="figures")
                if l.startswith("unseeded"):
                    mlflow.log_artifact(str(out / "seed_negative.log"))
        for b in benches:
            label = f"memory_{b['mode']}_{b['multiplier']}x"
            with mlflow.start_run(run_name=label) as run:
                runs[label] = run.info.run_id
                mlflow.log_params({"mode": b["mode"], "multiplier": b["multiplier"], "rows": b["rows"],
                                   "seed": cfg.seed, "epochs": 1, "code_commit": commit})
                mlflow.log_metrics({k: b[k] for k in ("seconds", "peak_mib", "baseline_mib")})
        save_csv(out / "dl_metrics.csv", results)
        save_csv(out / "memory_compare.csv", [
            {"mode": mode, **{k: workers[mode][k] for k in ("seconds", "peak_mib", "baseline_mib")},
             "run_id": runs[mode]} for mode in MODES])
        save_csv(out / "memory_scaling.csv", [{**b, "run_id": runs[f"memory_{b['mode']}_{b['multiplier']}x"]} for b in benches])
        write_json(out / "model_manifest.json", {
            mode: {"file": "dl_model.pt" if mode == "full" else "dl_model_chunk.pt",
                   "sha256": workers[mode]["model_sha256"], "parameters": workers[mode]["parameters"],
                   "state_sha256": workers[mode]["final_state_sha256"], "features": FEATURES,
                   "threshold": models[mode][1]["threshold"], "run_id": runs[mode],
                   "reload_match": workers[mode]["reload_match"]} for mode in MODES})
        (out / "reproduce.log").write_text(
            "\n".join(f"{m}: primary={runs[m]}; repeat={runs[m+'_repeat']}; state_match=True; max_probability_diff={repeats[m]:.17g}"
                      for m in MODES) + "\n", encoding="utf-8")
        metric_diff = max(abs(a["value"] - b["value"]) for a, b in zip(all_metrics["full"], all_metrics["chunk"]))
        chunk_peaks = [b["peak_mib"] for b in benches if b["mode"] == "chunk"]
        growth = max(chunk_peaks) - chunk_peaks[0]
        checks = {"date": date.today().isoformat(), "config_sha": file_sha(CONFIG), "loader_rows": loader_rows,
                  "full_repeat": repeats["full"], "chunk_repeat": repeats["chunk"], "unseeded_diff": unseeded_diff,
                  "metric_diff": metric_diff, "memory_growth": growth,
                  "memory_verdict": "в пределах допуска" if growth <= cfg.memory_tolerance_mib else "допуск превышен",
                  "parity_summary": ", ".join(f"{r['mode']}={r['verdict']}" for r in parity)}
        ml_rows = list(csv.DictReader((ROOT / "reports/LAB2/ml_metrics.csv").open()))
        generate(cfg, out, manifest, workers, results, ml_rows, benches, runs, parity, checks, commit)
        write_json(out / "run_manifest.json", {"code_commit": commit, "config_sha256": file_sha(CONFIG),
                   "experiment_id": experiment.experiment_id, "runs": runs, "checks": checks,
                   "files": {str(f.relative_to(out)): file_sha(f) for f in sorted(out.rglob("*")) if f.is_file() and f.name != "run_manifest.json"}})
        if args.archive:
            with tarfile.open(args.archive, "w:gz") as archive:
                archive.add(out, arcname="reports/LAB3")
                experiment_dir = cfg.path("tracking_dir") / experiment.experiment_id
                archive.add(experiment_dir, arcname=f"mlruns/{experiment.experiment_id}")
            print("Archive:", args.archive, flush=True)
        print("Report:", out / "lab3_report.md", "Parity:", checks["parity_summary"], "Run IDs:", runs, flush=True)


if __name__ == "__main__":
    main()
