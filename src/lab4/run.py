"""Run the validator, check invariants, register experiments and write the report."""
import argparse
import csv
import datetime
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, f1_score, roc_auc_score, average_precision_score

from src.lab2.data import file_sha, write_json
from src.lab4.config import CONFIG, ROOT, load_config, negative_config_tests
from src.lab4.evaluate import evaluate_test, assert_quality
from src.lab4.reference import Reference, torch_parity
from src.lab4.report import render
from src.lab4.validator import MODES, batches, compare, evaluate, load_params, verify_split


def worker(mode, path, *extra):
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
    subprocess.run([sys.executable, "-m", "src.lab4.worker", "--mode", mode, "--out", str(path), *map(str, extra)],
                   cwd=ROOT, env=env, check=True)
    return json.loads((path / "worker.json").read_text())


def csv_write(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def reference_check(cfg, ref, check_torch):
    y, p, xs = [], [], []
    for x, target in batches(cfg.path("split_dir") / "test.csv", "chunk", cfg):
        p.extend(ref.probability(x))
        y.extend(target)
        if check_torch:
            xs.append(x)
    metrics = {"f1": f1_score(y, np.array(p) >= ref.threshold),
               "roc_auc": roc_auc_score(y, p), "average_precision": average_precision_score(y, p)}
    # Prediction/ranking agreement with the published test metrics (numerical FP32 tolerance).
    with (ROOT / "reports/LAB3/dl_metrics.csv").open() as file:
        original = {r["metric"]: float(r["value"]) for r in csv.DictReader(file) if r["mode"] == "full"}
    for k, v in metrics.items():
        if abs(v - original[k]) > 1e-5:
            raise AssertionError(f"Reference {k} differs from published Lab 3: {v} vs {original[k]}")
    parity = torch_parity(ref, np.concatenate(xs)) if check_torch else None
    return {k: float(v) for k, v in metrics.items()}, parity


def scale_file(original, destination, multiplier):
    with original.open("rb") as source, destination.open("wb") as dest:
        header = source.readline()
        offset = source.tell()
        dest.write(header)
        for _ in range(multiplier):
            source.seek(offset)
            shutil.copyfileobj(source, dest, length=65536)


def benchmark(cfg, temp):
    rows = []
    for multiplier in cfg.memory_multipliers:
        train = temp / f"train_{multiplier}.csv"
        scale_file(cfg.path("split_dir") / "train.csv", train, multiplier)
        for mode in MODES:
            label = f"memory_{mode}_{multiplier}x"
            print("Memory", label, flush=True)
            record = worker(mode, temp / label, "--train", train, "--benchmark")
            rows.append({"label": label, "mode": mode, "multiplier": multiplier, **record})
        train.unlink()
    return rows


def figures(out, results, scaling):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = out / "figures"
    folder.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for mode in MODES:
        fpr, tpr, _ = roc_curve(results[mode]["expected"], results[mode]["scores"])
        ax.plot(fpr, tpr, label=f"{mode} AUC={results[mode]['metrics']['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="False refusal rate", ylabel="OOD refusal recall", title="ROC: held-out inputs")
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "refusal_roc.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    for mode in MODES:
        rr = [r for r in scaling if r["mode"] == mode]
        ax.plot([r["multiplier"] for r in rr], [r["peak_mib"] for r in rr], marker="o", label=mode)
    ax.set(xlabel="Train multiplier", ylabel="Peak RSS (MiB)", title="Fit memory scaling", xscale="log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "memory_scaling.png", dpi=150)
    plt.close(fig)


def collect(cfg, ref, temp, check=False):
    labels = list(MODES) if check else ["full", "chunk", "full_repeat", "chunk_repeat"]
    summaries, params, results = {}, {}, {}
    for label in labels:
        mode = label.split("_")[0]
        print("Fit", label, flush=True)
        record = worker(mode, temp / label)
        params[label] = load_params(temp / label / "params.npz")
        summaries[label] = {**record, "distance_threshold": float(params[label]["distance_threshold"]),
                            "confidence_threshold": float(params[label]["confidence_threshold"])}
        results[label] = evaluate_test(cfg, params[label], ref)
        assert_quality(results[label], cfg)
    differences = compare(params["full"], params["chunk"], cfg.statistics_tolerance)
    max_diff = max(abs(results["full"]["metrics"][k] - results["chunk"]["metrics"][k]) for k in results["full"]["metrics"])
    if max_diff > cfg.metric_tolerance:
        raise AssertionError("Mode metric mismatch")
    np.testing.assert_array_equal(results["full"]["refused"], results["chunk"]["refused"])
    repeats = {}
    for mode in MODES:
        if not check:
            label = mode + "_repeat"
            repeats[mode] = compare(params[mode], params[label], cfg.statistics_tolerance)
            np.testing.assert_array_equal(results[mode]["refused"], results[label]["refused"])
            np.testing.assert_allclose(results[mode]["scores"], results[label]["scores"], rtol=cfg.statistics_tolerance, atol=cfg.statistics_tolerance)
    return summaries, params, results, differences, repeats


def log_mlflow(cfg, out, summaries, results, scale, info):
    import mlflow
    mlflow.set_tracking_uri(cfg.path("tracking_dir").as_uri())
    experiment = mlflow.set_experiment("wine_quality_lab4")
    run_ids, metric_rows, memory_rows, scale_rows = {}, [], [], []
    for label, summary in summaries.items():
        mode = label.split("_")[0]
        with mlflow.start_run(run_name=label) as run:
            rid = run.info.run_id
            run_ids[label] = rid
            mlflow.log_params({"mode": mode, "seed": cfg.seed, "chunk_size": cfg.chunk_size, "ridge": cfg.ridge,
                               "distance_quantile": cfg.distance_quantile, "confidence_quantile": cfg.confidence_quantile,
                               "min_ood_recall": cfg.min_ood_recall, "max_false_refusal": cfg.max_false_refusal,
                               "reference_sha256": info["reference_sha256"], "code_commit": info["code_commit"],
                               "config_sha256": info["config_sha256"]})
            mlflow.log_metrics({**results[label]["metrics"], **summary})
            mlflow.log_artifact(str(CONFIG))
            for key, value in results[label]["metrics"].items():
                metric_rows.append({"mode": label, "metric": key, "value": value, "run_id": rid})
            if label in MODES:
                memory_rows.append({"mode": mode, **{k: summary[k] for k in ("seconds", "peak_mib", "baseline_mib")}, "run_id": rid})
    for row in scale:
        with mlflow.start_run(run_name=row["label"]) as run:
            rid = run.info.run_id
            run_ids[row["label"]] = rid
            mlflow.log_params({"mode": row["mode"], "multiplier": row["multiplier"], "chunk_size": cfg.chunk_size,
                               "code_commit": info["code_commit"], "config_sha256": info["config_sha256"]})
            mlflow.log_metrics({k: row[k] for k in ("seconds", "peak_mib", "baseline_mib", "rows")})
            scale_rows.append({k: row[k] for k in ("mode", "multiplier", "rows", "seconds", "peak_mib", "baseline_mib")} | {"run_id": rid})
    # Read actual stored metrics back from MLflow before publishing the CSV.
    client = mlflow.tracking.MlflowClient()
    for entry in metric_rows:
        actual = client.get_run(entry["run_id"]).data.metrics[entry["metric"]]
        if not np.isclose(actual, entry["value"], rtol=1e-12, atol=1e-12):
            raise AssertionError("MLflow metrics mismatch")
    csv_write(out / "validator_metrics.csv", ["mode", "metric", "value", "run_id"], metric_rows)
    csv_write(out / "memory_compare.csv", ["mode", "seconds", "peak_mib", "baseline_mib", "run_id"], memory_rows)
    csv_write(out / "memory_scaling.csv", ["mode", "multiplier", "rows", "seconds", "peak_mib", "baseline_mib", "run_id"], scale_rows)
    return experiment.experiment_id, run_ids, memory_rows, scale_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Run real CPU validation without publishing or MLflow")
    parser.add_argument("--torch-parity", action="store_true", help="Optional PyTorch cross-check in CI")
    args = parser.parse_args()
    cfg = load_config()
    negative = negative_config_tests(cfg)
    manifest = verify_split(cfg)
    ref = Reference(cfg)
    reference_metrics, parity = reference_check(cfg, ref, args.torch_parity)
    print("Lab 3 reference metrics:", reference_metrics, flush=True)
    if parity is not None:
        print("NumPy/PyTorch probability parity:", parity, flush=True)
    with tempfile.TemporaryDirectory(prefix="wine_lab4_") as directory:
        temp = Path(directory)
        summaries, params, results, differences, repeats = collect(cfg, ref, temp, args.check)
        print("Full:", results["full"]["metrics"], flush=True)
        print("Chunk:", results["chunk"]["metrics"], flush=True)
        print("Max statistics difference:", max(differences.values()), flush=True)
        if args.check:
            print("LAB4 check passed: configuration, verified split, reference, statistics, refusal and negative controls.")
            return
        # Import before publishing anything. Existing user environment has mlflow-skinny.
        import mlflow
        scaling = benchmark(cfg, temp)
        chunk_peaks = [row["peak_mib"] for row in scaling if row["mode"] == "chunk"]
        growth = max(chunk_peaks) - chunk_peaks[0]
        checks = {"negative_pass": True, "memory_growth": growth,
                  "memory_verdict": "в пределах допуска" if growth <= cfg.memory_tolerance_mib else "превышение допуска"}
        if growth > cfg.memory_tolerance_mib:
            raise AssertionError(f"Chunk memory growth {growth:.2f} MiB exceeds tolerance")
        out = temp / "report"
        out.mkdir()
        info = {"date": datetime.date.today().isoformat(),
                "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "config_sha256": file_sha(CONFIG), "reference_sha256": ref.sha256,
                "reference_run_id": ref.run_id, "reference_threshold": ref.threshold, "parameter_hashes": {}}
        reload_info = {}
        for mode, filename in (("full", "validator_params.npz"), ("chunk", "validator_params_chunk.npz")):
            shutil.copyfile(temp / mode / "params.npz", out / filename)
            reloaded = load_params(out / filename)
            for key in params[mode]:
                np.testing.assert_array_equal(reloaded[key], params[mode][key])
            r = evaluate_test(cfg, reloaded, ref)
            np.testing.assert_array_equal(r["refused"], results[mode]["refused"])
            np.testing.assert_array_equal(r["scores"], results[mode]["scores"])
            info["parameter_hashes"][filename] = file_sha(out / filename)
            reload_info[mode] = True
        with (out / "validator_negative.log").open("w", newline="", encoding="utf-8") as file:
            w = csv.writer(file, delimiter=";")
            w.writerow(["mode", "case", "test_row_index", "expected", "observed", "reason", "distance", "confidence"])
            for mode in MODES:
                for record in results[mode]["records"]:
                    w.writerow([mode, *record])
        csv_write(out / "statistics_compare.csv", ["parameter", "max_abs_diff", "tolerance"],
                  [{"parameter": k, "max_abs_diff": v, "tolerance": cfg.statistics_tolerance} for k, v in differences.items()])
        (out / "reproduce.log").write_text("\n".join(f"{m}: max_abs_parameter_diff={max(repeats[m].values()):.12g}; "
                                                        f"same_refusals=True; reload_match={reload_info[m]}" for m in MODES) + "\n")
        (out / "config_negative_test.log").write_text("\n".join(negative) + "\n")
        (out / "reference_check.log").write_text("Lab 3 checkpoint SHA-256: " + ref.sha256 +
            "\nRecorded test metrics checked against NumPy inference: " + json.dumps(reference_metrics) +
            "\nPyTorch parity: " + (str(parity) if parity is not None else "NOT_TESTED locally; CI includes --torch-parity") + "\n")
        write_json(out / "split_manifest.json", manifest)
        (out / "environment.txt").write_text(f"Python {platform.python_version()}\n{platform.platform()}\n"
            f"numpy=={np.__version__}\npandas=={pd.__version__}\nmlflow=={mlflow.__version__}\n", encoding="utf-8")
        figures(out, results, scaling)
        eid, runs, memory, scale = log_mlflow(cfg, out, summaries, results, scaling, info)
        write_json(out / "model_manifest.json", {"reference_sha256": ref.sha256, "parameter_hashes": info["parameter_hashes"],
                                                "reload_match": reload_info, "reference_metrics": reference_metrics})
        render(out, cfg, info, manifest, summaries, results, memory, scale, differences, repeats, reload_info, runs, checks)
        with mlflow.start_run(run_id=runs["full"]):
            mlflow.log_artifacts(str(out))
        with mlflow.start_run(run_id=runs["chunk"]):
            mlflow.log_artifact(str(out / "validator_params_chunk.npz"))
        files = {p.relative_to(out).as_posix(): file_sha(p) for p in out.rglob("*") if p.is_file()}
        write_json(out / "run_manifest.json", {**info, "experiment_id": eid, "runs": runs, "checks": checks, "files": files})
        dest = cfg.path("report_dir")
        if dest.exists():
            raise FileExistsError(f"{dest} already exists; not overwriting")
        shutil.copytree(out, dest)
        print("Report:", dest / "lab4_report.md", flush=True)


if __name__ == "__main__":
    main()
