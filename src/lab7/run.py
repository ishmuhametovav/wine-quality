"""Real HTTP batch benchmark, worker-fault drill and Evidently stream experiments."""
import argparse
import csv
from datetime import date
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from src.lab2.data import file_sha, write_json
from src.lab5.config import load_config as generator_config
from src.lab5.generator import Generator, load_reference
from src.lab6.config import load_config as service_config
from src.lab6.run import free_port, make_request, csv_write
from src.lab7.config import BatchResponse, CONFIG, FEATURES, ROOT, load_config

OUT = ROOT / "reports/LAB7"
LOCAL = ROOT / "data/service/lab7"
MODELS = ("ml-v1", "dl-v1")


def wait_service(client, proc):
    for _ in range(300):
        if proc.poll() is not None:
            raise RuntimeError(f"Service exited: {proc.returncode}")
        try:
            r = client.get("/batch/info")
            if r.status_code == 200:
                return r.json()
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    raise RuntimeError("Timed out waiting for Lab 7 service")


def use_model(client, version):
    r = client.post("/promote", json={"version": version})
    r.raise_for_status()
    assert r.json()["active"] == version
    assert client.get("/health").json()["active"] == version


def payload(frame, label, workers):
    return {"workers": workers, "requests": [make_request(frame, i, f"{label}-{i}") for i in range(len(frame))]}


def send_batch(client, body, cfg6, version, path="/predict/batch", allow_fallback=False):
    start = time.perf_counter()
    response = client.post(path, json=body)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.raise_for_status()
    batch = BatchResponse.model_validate(response.json())
    assert batch.version == version and batch.workers == body["workers"]
    assert [r.request_id for r in batch.results] == [r["request_id"] for r in body["requests"]]
    assert len({r.request_id for r in batch.results}) == len(body["requests"])
    expected_hash = cfg6.ml_sha256 if version == cfg6.baseline else cfg6.dl_sha256
    for r in batch.results:
        assert r.version == version and r.model_sha256 == expected_hash
        assert r.accepted == (r.prediction is not None) and r.accepted != bool(r.reasons)
        if r.accepted:
            assert r.prediction == int(r.probability >= r.threshold)
    assert batch.worker_pids and len(batch.worker_pids) <= body["workers"]
    if not allow_fallback:
        assert not batch.fallback
    return batch, elapsed_ms


def parity(a, b):
    assert len(a.results) == len(b.results)
    errors = [abs(x.probability - y.probability) for x, y in zip(a.results, b.results)]
    for x, y in zip(a.results, b.results):
        assert x.accepted == y.accepted and x.prediction == y.prediction and x.reasons == y.reasons
    maximum = max(errors, default=0.0)
    assert maximum <= 1e-5, maximum
    return maximum


def contracts(client, cfg6, frame, workers):
    good = payload(frame.iloc[:16], "contract", 1)
    baseline, _ = send_batch(client, good, cfg6, cfg6.baseline)
    errors = []
    for item, result in zip(good["requests"], baseline.results):
        r = client.post("/predict", json=item)
        r.raise_for_status()
        single = r.json()
        errors.append(abs(single["probability"] - result.probability))
        assert single["prediction"] == result.prediction and single["accepted"] == result.accepted
    assert max(errors) <= 1e-5
    cases = [{"case": "single_vs_batch", "expected": 200, "actual": 200,
              "verdict": "PASS", "detail": f"max_probability_delta={max(errors):.9g}"}]
    if workers >= 2:
        parallel, _ = send_batch(client, {**good, "workers": workers}, cfg6, cfg6.baseline)
        delta = parity(baseline, parallel)
        cases.append({"case": "single_worker_vs_multi", "expected": 200, "actual": 200,
                      "verdict": "PASS", "detail": f"max_probability_delta={delta:.9g}"})
    broken = {"workers": 1, "requests": [good["requests"][0], good["requests"][0]]}
    bad_item = {"request_id": "missing", "features": {k: v for k, v in good["requests"][0]["features"].items() if k != "alcohol"}}
    for name, body in (("duplicate_ids", broken), ("invalid_item", {"workers": 1, "requests": [bad_item]}),
                       ("too_many_workers", {**good, "workers": workers+1})):
        r = client.post("/predict/batch", json=body)
        assert r.status_code == 422 and r.json().get("detail")
        cases.append({"case": name, "expected": 422, "actual": r.status_code, "verdict": "PASS",
                      "detail": str(r.json()["detail"])})
    return cases


def benchmark(client, cfg, cfg6, frame, workers):
    rows = []
    for version in MODELS:
        use_model(client, version)
        reference, _ = send_batch(client, payload(frame, f"{version}-reference", 1), cfg6, version)
        for n in sorted({1, workers}):
            for i in range(cfg.warmup + cfg.repeats):
                phase = "warmup" if i < cfg.warmup else "measured"
                run_number = i + 1 if phase == "warmup" else i - cfg.warmup + 1
                body = payload(frame, f"{version}-{n}-{phase}-{run_number}", n)
                batch, elapsed = send_batch(client, body, cfg6, version)
                discrepancy = parity(reference, batch)
                row = {"model": version, "workers": n, "phase": phase, "repeat": run_number,
                       "rows": len(frame), "latency_ms": elapsed, "rows_per_second": len(frame) / (elapsed/1000),
                       "observed_workers": len(batch.worker_pids), "worker_pids": ";".join(map(str, batch.worker_pids)),
                       "max_probability_delta": discrepancy, "fallback": batch.fallback}
                rows.append(row)
            if n > 1:
                assert any(r["observed_workers"] >= 2 for r in rows if r["model"] == version and r["workers"] == n), "Pool used only one executor"
    summaries = []
    for version in MODELS:
        baseline = [r for r in rows if r["model"] == version and r["workers"] == 1 and r["phase"] == "measured"]
        base_latency = np.median([r["latency_ms"] for r in baseline])
        for n in sorted({1, workers}):
            selected = [r for r in rows if r["model"] == version and r["workers"] == n and r["phase"] == "measured"]
            latency = [r["latency_ms"] for r in selected]
            p50, p95, p99 = np.percentile(latency, [50, 95, 99])
            summaries.append({"model": version, "workers": n, "repeats": len(selected),
                              "batch_rows": len(frame), "p50_ms": float(p50), "p95_ms": float(p95),
                              "p99_ms": float(p99), "rows_per_second": float(len(frame) / (p50/1000)),
                              "speedup": float(base_latency/p50),
                              "max_observed_workers": max(r["observed_workers"] for r in selected)})
    return rows, summaries


def worker_fault(client, cfg6, frame, workers, info, marker):
    use_model(client, cfg6.candidate)
    body = payload(frame.iloc[:64], "fault", max(1, workers))
    reference, _ = send_batch(client, {**body, "workers": 1}, cfg6, cfg6.candidate)
    if workers < 2:
        return {"verdict": "SKIPPED", "reason": "only one available CPU", "workers": workers}
    batch, _ = send_batch(client, body, cfg6, cfg6.candidate, path="/internal/stop-worker", allow_fallback=True)
    assert batch.fallback and batch.fallback_reason == "worker_terminated"
    stopped_pid = int(marker.read_text())
    assert stopped_pid != info["service_pid"] and batch.worker_pids == [info["service_pid"]]
    delta = parity(reference, batch)
    health = client.get("/health")
    assert health.status_code == 200 and health.json()["active"] == cfg6.candidate
    after, _ = send_batch(client, body, cfg6, cfg6.candidate)
    assert stopped_pid not in after.worker_pids and not after.fallback
    delta = max(delta, parity(reference, after))
    return {"verdict": "PASS", "workers": workers, "stopped_worker_pid": stopped_pid,
            "service_pid": info["service_pid"], "fallback": batch.fallback, "reason": batch.fallback_reason,
            "sent": len(body["requests"]), "successful": len(batch.results), "lost": 0,
            "health_status": health.status_code, "recovered_worker_pids": after.worker_pids,
            "max_probability_delta": delta}


def predict_frame(client, cfg6, frame, scenario, workers):
    records = []
    for start in range(0, len(frame), 512):
        chunk = frame.iloc[start:start+512]
        body = payload(chunk, f"{scenario}-{start}", workers)
        batch, _ = send_batch(client, body, cfg6, cfg6.baseline)
        records.extend({"probability": r.probability, "predicted": int(r.probability >= r.threshold),
                        "refused": int(not r.accepted)} for r in batch.results)
    result = frame.reset_index(drop=True).copy()
    for col in ("probability", "predicted", "refused"):
        result[col] = [r[col] for r in records]
    return result


def drift_experiment(client, cfg, cfg6, generator, workers, temp):
    use_model(client, cfg6.baseline)
    base = generator_config().changed(mode="similar", mean_shift_std={}, positive_class_share=None, label_flip_fraction=0.0)
    def generate(n, seed, **changes):
        return generator.generate(base.changed(n_rows=n, seed=seed, **changes))

    reference = predict_frame(client, cfg6, generate(cfg.reference_rows, cfg.seed), "reference", workers)
    clean_input = generate(cfg.stream_rows, cfg.seed+1)
    prefix = clean_input.iloc[:cfg.drift_onset]
    tail = cfg.stream_rows - cfg.drift_onset
    inputs = {
        "clean": clean_input,
        "mean_shift": pd.concat([prefix, generate(tail, cfg.seed+2, mean_shift_std=cfg.shift_std)], ignore_index=True),
        "class_share": pd.concat([prefix, generate(tail, cfg.seed+3, positive_class_share=cfg.drift_positive_share)], ignore_index=True),
    }
    streams = {"reference": reference}
    for scenario, frame in inputs.items():
        streams[scenario] = predict_frame(client, cfg6, frame, scenario, workers)
    combined = pd.concat([frame.assign(scenario=name, row_index=np.arange(len(frame)))
                          for name, frame in streams.items()], ignore_index=True)
    combined.to_csv(temp / "drift_streams.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}, float_format="%.17g")
    # Keep inference in the original environment; only monitoring needs Python <= 3.13.
    interpreter = os.environ.get("EVIDENTLY_PYTHON")
    if not interpreter and sys.version_info >= (3, 14):
        interpreter = str(ROOT / ".venv-evidently" / "bin" / "python")
    interpreter = interpreter or sys.executable
    env = os.environ.copy()
    if interpreter != sys.executable:
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        env["PYTHONNOUSERSITE"] = "1"
    if not Path(interpreter).is_file():
        raise FileNotFoundError(f"Evidently Python not found: {interpreter}")
    subprocess.run([interpreter, "-m", "src.lab7.drift", "--streams", str(temp / "drift_streams.csv.gz"),
                    "--output", str(temp)], cwd=ROOT, env=env, check=True)
    result_path = temp / "drift_results.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result_path.unlink()
    return result["windows"], result["features"], result["summaries"], streams


def exercise(cfg, cfg6, generator, out):
    port = free_port()
    marker = out / "stopped_worker.pid"
    log = out / "service_server.log"
    frame = generator.generate(generator_config().changed(n_rows=cfg.benchmark_rows, seed=cfg.seed+4, mode="similar"))
    with log.open("w", encoding="utf-8") as f:
        process = subprocess.Popen([sys.executable, "-m", "src.lab7.service", "--port", str(port),
                                    "--registry", str(out / "registry.json"), "--fault-marker", str(marker)],
                                   cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=120, trust_env=False) as client:
                info = wait_service(client, process)
                workers = info["available_workers"]
                print("Batch workers:", info, flush=True)
                cases = contracts(client, cfg6, frame, workers)
                raw, summaries = benchmark(client, cfg, cfg6, frame, workers)
                for item in summaries:
                    print("Benchmark", item, flush=True)
                fault = worker_fault(client, cfg6, frame, workers, info, marker)
                print("Worker fault:", fault, flush=True)
                windows, features, drills, streams = drift_experiment(client, cfg, cfg6, generator, workers, out)
                health, metrics = client.get("/health"), client.get("/metrics")
                assert health.status_code == 200 and metrics.status_code == 200
                assert metrics.json()["http_5xx"] == 0
                write_json(out / "service_metrics.json", metrics.json())
                return info, cases, raw, summaries, fault, windows, features, drills, streams
        finally:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def register_runs(cfg, raw, cases, fault, windows, features, drills):
    import mlflow

    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    exp = mlflow.set_experiment("wine_quality_lab7")
    runs = {}

    def record(name, row, tags):
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params({"variant": cfg.variant, "seed": cfg.seed, **tags})
            mlflow.log_metrics({k: float(v) for k, v in row.items() if isinstance(v, (int, float))})
            mlflow.log_dict(row, "result.json")
            runs[name] = run.info.run_id
            row["run_id"] = run.info.run_id

    for row in raw:
        name = f"bench_{row['model']}_{row['workers']}_{row['phase']}_{row['repeat']}"
        record(name, row, {"model": row["model"], "workers": row["workers"], "phase": row["phase"]})
    for drill in drills:
        scenario = drill["scenario"]
        name = f"drift_{scenario}"
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params({"scenario": scenario, "seed": cfg.seed, "window_size": cfg.window_size,
                               "window_step": cfg.window_step, "psi_threshold": cfg.psi_threshold,
                               "ks_threshold": cfg.ks_threshold, "csi_threshold": cfg.csi_threshold})
            mlflow.log_metrics({k: float(v) for k, v in drill.items() if isinstance(v, (int, float))})
            for row in [r for r in windows if r["scenario"] == scenario]:
                end = row["window_end"]
                measures = {k: float(row[k]) for k in ("max_psi", "max_ks", "csi", "alert", "target_share", "predicted_share", "refusal_rate")}
                for feature in [r for r in features if r["scenario"] == scenario and r["window_end"] == end]:
                    key = feature["feature"].replace(" ", "_")
                    measures[f"psi_{key}"] = feature["psi"]
                    measures[f"ks_{key}"] = feature["ks"]
                    feature["run_id"] = run.info.run_id
                mlflow.log_metrics(measures, step=end)
                row["run_id"] = run.info.run_id
            mlflow.log_dict(drill, "result.json")
            runs[name] = run.info.run_id
            drill["run_id"] = run.info.run_id
    record("worker_fault", fault, {"verdict": fault["verdict"]})
    summary = {"passed": len(cases), "expected_422": sum(r["actual"] == 422 for r in cases)}
    record("contracts", summary, {})
    return exp.experiment_id, runs


def plots(cfg, windows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 7))
    for ax, key, threshold, label in zip(axes, ("max_psi", "max_ks", "csi"),
                                         (cfg.psi_threshold, cfg.ks_threshold, cfg.csi_threshold),
                                         ("Max PSI", "Max KS-D", "CSI (probabilities)")):
        for scenario in ("clean", "mean_shift", "class_share"):
            data = [r for r in windows if r["scenario"] == scenario]
            ax.plot([r["window_end"] for r in data], [r[key] for r in data], marker="o", label=scenario)
        ax.axhline(threshold, color="tab:red", linestyle="--", label="Alert threshold")
        ax.axvline(cfg.drift_onset, color="gray", linestyle=":", label="Drift onset")
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    axes[0].legend(ncol=2, fontsize=8)
    axes[-1].set_xlabel("Window end (rows, exclusive)")
    fig.tight_layout()
    fig.savefig(output, dpi=140)
    plt.close(fig)


def render(cfg, cfg6, info, raw, summaries, cases, fault, windows, drills, manifest):
    lines = [
        "# Лабораторная работа № 7. Параллельный FastAPI-сервис и мониторинг качества",
        "", "## Паспорт работы", "", "| Параметр | Значение |", "| --- | --- |",
        "| Студент | Ишмухаметов А.В., ЕТ-122 |", "| Преподаватель | Гончаров И.Д. |",
        "| Вариант | № 26 — Wine Quality: порог |", f"| Дата | {date.today().isoformat()} |",
        f"| Коммит кода | `{manifest['code_commit']}` |",
        f"| Конфигурация | [configs/lab7.json](../../configs/lab7.json), SHA-256 `{manifest['config_sha256']}` |",
        f"| Train ЛР 2 | `{manifest['reference_sha256']}` |",
        "| Окружение | [environment.txt](environment.txt), [evidently_environment.txt](evidently_environment.txt) |",
        "", "## 1. Цель работы", "",
        "Расширить сервис ЛР 6 пакетным параллельным инференсом, измерить производительность и настроить оконный контроль дрейфа признаков и предсказаний.",
        "", "## 2. Данные и реализация", "",
        "Использованы модель ML ЛР 2, MLP ЛР 3, валидатор ЛР 4, генератор ЛР 5 и API ЛР 6. Хеши исходных файлов:",
        "", "| Файл | SHA-256 |", "| --- | --- |",
    ]
    for source in manifest["sources"]:
        lines.append(f"| {source['file']} | `{source['sha256']}` |")
    lines += [
        "", "| Модель / параметры | SHA-256 |", "| --- | --- |",
        f"| ml-v1 | `{cfg6.ml_sha256}` |", f"| dl-v1 | `{cfg6.dl_sha256}` |", f"| validator_params.npz | `{cfg6.validator_sha256}` |",
        "",
        "Добавлен POST /predict/batch: поля workers и requests (от 1 до 1024 объектов PredictRequest из ЛР 6, уникальные request_id), ответ содержит version, workers, worker_pids, fallback, fallback_reason и упорядоченный results. На весь пакет берётся один снимок активной модели. Вход и выход каждого объекта валидируются Pydantic, вероятности и отказы вычисляются по правилам ЛР 6. /batch/info возвращает доступный предел исполнителей.",
        f"Joblib использует loky (процессы), объекты группируются в блоки по {cfg.worker_chunk_size} строк для векторизованного вычисления. Верхняя граница — минимум CPU affinity, joblib.cpu_count и max_workers={cfg.max_workers}; доступно {info['available_workers']} исполнителей. BLAS ограничен одним потоком на процесс. При workers=1 применяется последовательный backend joblib без дочерних процессов.",
        "Сервис запускается локально командой `python -m src.lab7.service`, сохраняя все адреса ЛР 6. Тестовое отключение исполнителя не доступно при штатном запуске.",
        "", "## 3. Контракты пакетного API", "",
        "| Случай | Ожидаемый HTTP | Фактический HTTP | Результат |", "| --- | --- | --- | --- |",
    ]
    for case in cases:
        lines.append(f"| {case['case']} | {case['expected']} | {case['actual']} | {case['verdict']} |")
    lines += [
        "", "Сравниваются идентификаторы, порядок, версии, хеши, классы, отказы и вероятности. Допуск вероятностей 10⁻⁵. См. [batch_contracts.csv](batch_contracts.csv).",
        "", "## 4. Параллельный бенчмарк", "",
        f"Одинаковый набор {cfg.benchmark_rows} похожих строк для каждого режима, {cfg.warmup} прогрева и {cfg.repeats} измеряемых повторов на модель и число исполнителей. Замеряется реальный HTTP-запрос от клиента до ответа, включая сериализацию, планирование и валидатор. p50/p95/p99 — задержки всего пакета, RPS — строк в секунду по медианной задержке. Ускорение = p50 одного исполнителя / p50 нескольких.",
        "",
        "| Модель | Исполнителей | Фактически (макс.) | p50, мс | p95, мс | p99, мс | Строк/с | Ускорение |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in summaries:
        lines.append(f"| {r['model']} | {r['workers']} | {r['max_observed_workers']} | {r['p50_ms']:.3f} | {r['p95_ms']:.3f} | {r['p99_ms']:.3f} | {r['rows_per_second']:.2f} | {r['speedup']:.3f}× |")
    if info["available_workers"] < 2:
        lines += ["", "Доступен только один исполнитель: сравнение с несколькими и тест падения дочернего процесса невозможны в этом окружении; эти критерии не подтверждены."]
    else:
        for r in summaries:
            if r["workers"] > 1:
                if r["speedup"] < 1:
                    lines.append(f"\n{r['model']}: при {r['workers']} исполнителях ускорение {r['speedup']:.3f}× (замедление). Вероятные причины — короткая векторизованная операция и накладные расходы loky: сериализация задач и результатов, IPC, планирование; HTTP также добавляет последовательную часть. Ускорение не доказано, замер не подменяется.")
                elif r["speedup"] < r["workers"]:
                    lines.append(f"\n{r['model']}: ускорение {r['speedup']:.3f}× сублинейно относительно {r['workers']} исполнителей из-за последовательной части, обмена данными и планирования.")
                else:
                    lines.append(f"\n{r['model']}: наблюдаемое ускорение {r['speedup']:.3f}×; измерение локальное, возможны колебания нагрузки.")
    lines += [
        "", "Все повторы, прогрев, фактические PID и контроль совпадения предсказаний: [parallel_benchmark.csv](parallel_benchmark.csv); агрегаты: [parallel_summary.csv](parallel_summary.csv).",
        "", "## 5. Оконный мониторинг дрейфа", "",
        f"Опорная выборка — {cfg.reference_rows} похожих строк из генератора ЛР 5 (seed={cfg.seed}). Каждый поток содержит {cfg.stream_rows} строк. Чистый поток seed={cfg.seed+1}; дрейф начинается после {cfg.drift_onset} строк (индекс {cfg.drift_onset}, нумерация с нуля). Для сдвига используется seed={cfg.seed+2}, для доли классов seed={cfg.seed+3}. Префикс чистый, затем хвост создаётся с заданными ручками генератора.",
        f"Все строки отправлены через /predict/batch на активную ml-v1. В API передаются только признаки, target остаётся на стороне эксперимента. CSI считается по непрерывным вероятностям, в том числе отказанным входам; target используется лишь для описания сценария, не для принятия решения об алерте.",
        "",
        "| Параметр | Значение |", "| --- | --- |",
        f"| Окно / шаг | {cfg.window_size} / {cfg.window_step} строк |",
        f"| PSI по признакам (Evidently ValueDrift) | ≥ {cfg.psi_threshold} |",
        f"| KS-D по признакам (SciPy, не p-value) | ≥ {cfg.ks_threshold} |",
        f"| CSI по вероятностям (Evidently PSI) | ≥ {cfg.csi_threshold} |",
        f"| Максимальная задержка | {cfg.detection_deadline_rows} строк после начала дрейфа |",
        f"| Допустимые ложные алерты | {cfg.max_clean_alerts} на чистом потоке |",
        "",
        "Алерт окна возникает, если хотя бы один PSI, KS-D или CSI достигает своего порога. PSI и CSI вычисляет Evidently 0.7.23 для каждого окна, KS-D — scipy.stats.ks_2samp. Задержка — конец первого сработавшего окна (исключающая граница) минус индекс начала дрейфа. Перекрывающиеся окна не являются независимыми тестами. Размеры, пороги и сценарии зафиксированы в конфигурации до формального прогона.",
        f"Сценарии: clean без изменений; mean_shift — сдвиг {json.dumps(cfg.shift_std, ensure_ascii=False)} в σ train с ограничением диапазонами; class_share — доля класса 1 в хвосте {cfg.drift_positive_share:.2f}. Словаря и сезонности в Wine Quality нет. Изменение только меток без изменения признаков нельзя гарантированно выявить по предсказаниям без истинных меток.",
        "", "| Сценарий | Окон | Начало дрейфа | Первое окно алерта | Задержка, строк | Ложные алерты | Вердикт |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in drills:
        first = f"[{row['first_alert_start']}, {row['first_alert_end']})" if row["first_alert_end"] != "" else "—"
        lines.append(f"| {row['scenario']} | {row['windows']} | {row['onset'] if row['onset'] != '' else '—'} | {first} | {row['delay_rows'] if row['delay_rows'] != '' else '—'} | {row['false_alerts']} | {row['verdict']} |")
    false = [r for r in windows if r["scenario"] == "clean" and r["alert"]]
    if false:
        lines.append("\nЛожный алерт на чистом потоке: " + "; ".join(f"окно {r['window_start']}–{r['window_end']}, PSI {r['max_psi']:.3f}, KS {r['max_ks']:.3f}, CSI {r['csi']:.3f}" for r in false) + ". Возможна выборочная вариативность; не более допустимого одного.")
    lines += [
        "", "![Оконные метрики дрейфа](drift_plot.png)",
        "", "Рисунок 1 — максимальные PSI и KS-D по признакам и CSI по предсказаниям, пороги и начало дрейфа. [drift_metrics.csv](drift_metrics.csv), [feature_drift.csv](feature_drift.csv), [drift_drills.csv](drift_drills.csv).",
        "",
        "Мониторинг выполняется отдельным процессом Python. На Python 3.14 используется отдельное окружение Python 3.12, поскольку Evidently 0.7.23 использует Pydantic V1; модель и HTTP-сервис остаются в исходном окружении. В Alpine используется готовый scikit-learn 1.5.2 из подписанного пакета Alpine 3.21 для Python 3.12, без изменения системного Python. Между процессами передаются только размеченные строки и реальные предсказания. Версии библиотек мониторинга: [evidently_environment.txt](evidently_environment.txt).",
        "",
        "Представительный отчёт Evidently — первое сработавшее окно class_share. [evidently_report.json](evidently_report.json) содержит фактические метрики Snapshot; оригинальный HTML и размеченные потоки с ответами сервиса сохранены локально в data/service/lab7/ и включены в архив результатов (лимит Git 1 МиБ). Их хеши: [run_manifest.json](run_manifest.json).",
        "", "## 6. Негативный контроль: остановка исполнителя", "",
    ]
    if fault["verdict"] == "PASS":
        lines += [
            f"В специальном локальном тестовом маршруте дочерний процесс PID {fault['stopped_worker_pid']} завершён через os._exit(77), процесс сервиса PID {fault['service_pid']} не завершался. Joblib сообщил TerminatedWorkerError; пакет чистых вычислений повторён последовательно без двойного учёта. Успешных ответов {fault['successful']}/{fault['sent']}, потерь {fault['lost']}, /health = {fault['health_status']}. Следующий параллельный пакет обработан новым пулом PID {fault['recovered_worker_pids']} без fallback. Максимальное расхождение вероятностей {fault['max_probability_delta']:.3g}. Вердикт PASS.",
        ]
    else:
        lines.append("Остановка дочернего исполнителя не проверена: доступен только один CPU. Вердикт SKIPPED, требование не подтверждено.")
    lines += [
        "", "[worker_fault.json](worker_fault.json). Контроль доступен только при явном включении тестового маршрута с локальным файлом-маркером; штатный API не позволяет останавливать процессы.",
        "", "## 7. Прогоны MLflow", "",
        "| Прогон | Run ID |", "| --- | --- |",
    ]
    for name, rid in manifest["runs"].items():
        lines.append(f"| {name} | `{rid}` |")
    lines += [
        "", "В MLflow зарегистрированы прогревы, измерения, контракты, негативный контроль и оконные сценарии (метрики каждого окна с шагом, равным его конечному индексу).",
        "", "## 8. Выводы", "",
        "1. Добавлен пакетный инференс с сохранением контракта, версий и валидатора; совпадение предсказаний проверено.",
        f"2. Выполнены {len([r for r in raw if r['phase'] == 'measured'])} измеряемых повторов после прогрева; реальная задержка и ускорение представлены в таблице, без гарантии выигрыша распараллеливания.",
        f"3. Внесённые изменения обнаружены в пределах {cfg.detection_deadline_rows} строк. На чистом потоке ложных алертов: {len(false)}.",
        f"4. Контроль остановки исполнителя: {fault['verdict']}; результаты зафиксированы.",
        "5. Сохранены таблицы окон, исходный отчёт Evidently и идентификаторы прогонов.",
        "", "## 9. Артефакты", "",
        "- [parallel_benchmark.csv](parallel_benchmark.csv), [parallel_summary.csv](parallel_summary.csv) — замеры.",
        "- [drift_metrics.csv](drift_metrics.csv), [feature_drift.csv](feature_drift.csv), [drift_drills.csv](drift_drills.csv) — мониторинг.",
        "- [evidently_report.json](evidently_report.json), [drift_plot.png](drift_plot.png) — отчёт и график.",
        "- [batch_contracts.csv](batch_contracts.csv), [worker_fault.json](worker_fault.json) — негативные проверки.",
        "- [src/lab7/](../../src/lab7), [run_manifest.json](run_manifest.json) — код и манифест.",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="CI: execute all local tests without persisting reports")
    args = parser.parse_args()
    cfg, cfg6 = load_config(), service_config()
    local_names = ("drift_streams.csv.gz", "evidently_report.html")
    if not args.check and (OUT.exists() or any((LOCAL / n).exists() for n in local_names)):
        raise FileExistsError("Lab 7 results already exist; do not overwrite them")
    reference = load_reference()
    gen = Generator(reference)
    with tempfile.TemporaryDirectory(prefix="lab7_") as directory:
        out = Path(directory)
        try:
            info, cases, raw, summaries, fault, windows, features, drills, streams = exercise(cfg, cfg6, gen, out)
        except BaseException:
            log = out / "service_server.log"
            if log.exists():
                print(log.read_text(), file=sys.stderr)
            raise
        plots(cfg, windows, out / "drift_plot.png")
        if args.check:
            print("LAB7 CI: contracts, batch benchmark, drift and worker recovery checked")
            return
        exp, runs = register_runs(cfg, raw, cases, fault, windows, features, drills)
        for name, rows in (("batch_contracts.csv", cases), ("parallel_benchmark.csv", raw),
                           ("parallel_summary.csv", summaries), ("drift_metrics.csv", windows),
                           ("feature_drift.csv", features), ("drift_drills.csv", drills)):
            csv_write(out / name, rows)
        write_json(out / "worker_fault.json", fault)
        write_json(out / "stream_manifest.json", {
            "reference_rows": len(streams["reference"]), "rows": {k: len(v) for k, v in streams.items()},
            "seed_reference": cfg.seed, "seed_clean": cfg.seed+1, "seed_mean_shift": cfg.seed+2,
            "seed_class_share": cfg.seed+3, "onset": cfg.drift_onset, "model": cfg6.baseline,
            "mean_shift_std": cfg.shift_std, "positive_class_share": cfg.drift_positive_share,
        })
        if (out / "service_server.log").stat().st_size == 0:
            (out / "service_server.log").unlink()
        (out / "environment.txt").write_text(platform.platform() + "\n" + sys.version + "\n" +
                                             subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
        split = json.loads((ROOT / "reports/LAB2/split_manifest.json").read_text())
        local_hashes = {str((LOCAL / n).relative_to(ROOT)): file_sha(out / n) for n in local_names}
        manifest = {"code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    "config_sha256": file_sha(CONFIG), "reference_sha256": split["parts"]["train"]["sha256"],
                    "sources": split["sources"], "models": {"ml-v1": cfg6.ml_sha256, "dl-v1": cfg6.dl_sha256},
                    "validator_sha256": cfg6.validator_sha256, "experiment_id": exp, "runs": runs,
                    "available_workers": info["available_workers"], "local_files": local_hashes}
        (out / "lab7_report.md").write_text(render(cfg, cfg6, info, raw, summaries, cases, fault, windows, drills, manifest), encoding="utf-8")
        manifest["files"] = {p.name: file_sha(p) for p in out.iterdir() if p.is_file() and p.name not in local_names}
        write_json(out / "run_manifest.json", manifest)
        LOCAL.mkdir(parents=True, exist_ok=True)
        for n in local_names:
            shutil.copyfile(out / n, LOCAL / n)
        shutil.copytree(out, OUT, ignore=shutil.ignore_patterns(*local_names))
        print(f"Report: {OUT / 'lab7_report.md'}; MLflow runs: {len(runs)}")


if __name__ == "__main__":
    main()
