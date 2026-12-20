"""Run actual localhost HTTP contract, endpoint load, switch/rollback and monitoring drills."""
import argparse
import asyncio
import csv
from datetime import date
import json
import os
import platform
import shutil
import socket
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
from src.lab6.config import CONFIG, ROOT, FEATURES, PredictResponse, load_config
from src.lab6.models import load_ml, load_models, predict_version

OUT = ROOT / "reports/LAB6"


def csv_write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


async def ready(client, path, process, expected=None):
    for _ in range(300):
        if process.poll() is not None:
            raise RuntimeError(f"Server exited: {process.returncode}")
        try:
            r = await client.get(path)
            if r.status_code == 200 and (expected is None or expected(r.json())):
                return r.json()
        except httpx.HTTPError:
            pass
        await asyncio.sleep(0.1)
    raise RuntimeError(f"Timed out waiting for {path}")


def make_request(frame, i, name):
    row = frame.iloc[i % len(frame)]
    return {"request_id": name, "features": {f: float(row[f]) for f in FEATURES}}


def good_response(response, request, cfg):
    response.raise_for_status()
    result = PredictResponse.model_validate(response.json())
    if result.request_id != request["request_id"]:
        raise AssertionError("Request ID mismatch")
    expected = cfg.ml_sha256 if result.version == cfg.baseline else cfg.dl_sha256
    if result.model_sha256 != expected:
        raise AssertionError("Response model hash mismatch")
    if result.accepted != (result.prediction is not None) or result.accepted == bool(result.reasons):
        raise AssertionError("Inconsistent refusal response")
    if result.accepted and result.prediction != int(result.probability >= result.threshold):
        raise AssertionError("Prediction threshold mismatch")
    return result


async def contract(client, cfg, similar, random, models, params):
    from src.lab6.config import PredictRequest

    rows = []
    base = make_request(similar, 0, "contract_good")
    # Search a valid accepted example, and an in-range but statistically OOD example.
    for i in range(len(similar)):
        base = make_request(similar, i, "contract_good")
        if predict_version(models[cfg.baseline], params, PredictRequest.model_validate(base))["accepted"]:
            break
    else:
        raise AssertionError("No accepted synthetic input")
    for i in range(len(random)):
        ood = make_request(random, i, "contract_ood")
        if "distance" in predict_version(models[cfg.baseline], params, PredictRequest.model_validate(ood))["reasons"]:
            break
    else:
        raise AssertionError("No in-range OOD synthetic input")

    async def record(name, path, body, expected, check=None, method="POST"):
        response = await client.request(method, path, json=body)
        explanation = ""
        if response.status_code == 422:
            errors = response.json().get("detail")
            assert isinstance(errors, list) and errors and errors[0]["msg"]
            explanation = str(errors[0]["msg"])
        if response.status_code != expected:
            raise AssertionError(f"{name}: {response.status_code}, expected {expected}")
        if check:
            check(response)
        rows.append({"case": name, "path": path, "expected": expected, "actual": response.status_code,
                     "explanation": explanation, "verdict": "PASS"})

    def check_model(response, request, version, accepted):
        result = good_response(response, request, cfg)
        direct = predict_version(models[version], params, PredictRequest.model_validate(request))
        assert result.version == version and result.accepted == accepted
        assert abs(result.probability - direct["probability"]) <= 1e-6
        assert result.prediction == direct["prediction"]

    await record("valid_ml", "/predict", base, 200, lambda r: check_model(r, base, cfg.baseline, True))
    await record("in_range_ood", "/predict", ood, 200, lambda r: check_model(r, ood, cfg.baseline, False))
    missing = {"request_id": "missing", "features": {k: v for k, v in base["features"].items() if k != "alcohol"}}
    await record("missing", "/predict", missing, 422)
    await record("wrong_type", "/predict", {**base, "features": {**base["features"], "alcohol": "10.5"}}, 422)
    await record("out_of_range", "/predict", {**base, "features": {**base["features"], "alcohol": 100.0}}, 422)
    await record("extra_target", "/predict", {**base, "features": {**base["features"], "target": 1}}, 422)
    await record("missing_id", "/predict", {"features": base["features"]}, 422)
    await record("unknown_version", "/promote", {"version": "missing"}, 422)
    return rows, base


async def endpoint_load(client, cfg, similar):
    summaries = []
    semaphore = asyncio.Semaphore(cfg.concurrency)
    routes = [("GET", "/health"), ("POST", "/predict"), ("GET", "/metrics"), ("GET", "/models"),
              ("POST", "/promote"), ("POST", "/rollback")]
    for method, path in routes:
        async def one(i):
            payload = (make_request(similar, i, f"load-{i}") if path == "/predict" else
                       {"version": cfg.candidate} if path == "/promote" else None)
            async with semaphore:
                start = time.perf_counter()
                response = await client.request(method, path, json=payload)
                elapsed = (time.perf_counter() - start) * 1000
            if path == "/predict":
                good_response(response, payload, cfg)
            elif path in ("/promote", "/rollback") and response.status_code == 200:
                target = cfg.candidate if path == "/promote" else cfg.baseline
                assert response.json()["active"] == target
            return response.status_code, elapsed

        started = time.perf_counter()
        values = await asyncio.gather(*(one(i) for i in range(cfg.requests_per_endpoint)))
        duration = time.perf_counter() - started
        good = sum(code == 200 for code, _ in values)
        ms = [ms for _, ms in values]
        q = np.percentile(ms, [50, 95, 99])
        summary = {"endpoint": path, "method": method, "sent": len(values), "successful": good,
                   "errors": len(values) - good, "lost": 0, "seconds": duration, "rps": len(values) / duration,
                   "p50_ms": float(q[0]), "p95_ms": float(q[1]), "p99_ms": float(q[2])}
        if good != len(values):
            raise AssertionError(f"Endpoint load failed: {summary}")
        summaries.append(summary)
    return summaries


async def drill(client, cfg, similar, label, old, new, path):
    """Continuous independent clients; a control HTTP call overlaps their requests."""
    records = []
    trigger = asyncio.Event()
    expected_total = cfg.concurrency * cfg.requests_per_worker
    started = time.perf_counter_ns()

    async def worker(w):
        for i in range(cfg.requests_per_worker):
            req = make_request(similar, w * cfg.requests_per_worker + i, f"{label}-{w}-{i}")
            begin = time.perf_counter_ns()
            code, response_id, version, model_hash, error = 0, "", "", "", ""
            try:
                response = await client.post("/predict", json=req)
                code = response.status_code
                result = good_response(response, req, cfg)
                response_id, version, model_hash = result.request_id, result.version, result.model_sha256
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            end = time.perf_counter_ns()
            records.append({"phase": label, "request_id": req["request_id"], "response_id": response_id,
                            "status": code, "version": version, "model_sha256": model_hash,
                            "start_ns": begin, "end_ns": end, "latency_ms": (end - begin) / 1e6, "error": error})
            if len(records) >= 2 * cfg.concurrency:
                trigger.set()

    tasks = [asyncio.create_task(worker(w)) for w in range(cfg.concurrency)]
    await asyncio.wait_for(trigger.wait(), timeout=30)
    control_start = time.perf_counter_ns()
    response = await client.post(path, json={"version": new} if path == "/promote" else None)
    control_end = time.perf_counter_ns()
    response.raise_for_status()
    result = response.json()
    assert result["active"] == new and result["changed"]
    await asyncio.gather(*tasks)
    duration = (time.perf_counter_ns() - started) / 1e9
    successful = [r for r in records if r["status"] == 200 and not r["error"] and r["response_id"] == r["request_id"]]
    unique = len({r["response_id"] for r in successful})
    before = [r for r in successful if r["end_ns"] <= control_start]
    after = [r for r in successful if r["start_ns"] >= control_end]
    overlap = [r for r in records if r["start_ns"] < control_end and r["end_ns"] > control_start]
    assert before and after and overlap, "No verifiable overlapping client requests"
    assert all(r["version"] == old for r in before), "Wrong version before transition"
    assert all(r["version"] == new for r in after), "Wrong version after acknowledged transition"
    assert all(r["version"] in (old, new) for r in successful)
    summary = {"phase": label, "from": old, "to": new, "sent": expected_total, "successful": len(successful),
               "lost": expected_total - unique, "errors": expected_total - len(successful),
               "success_rate": len(successful) / expected_total, "before": len(before), "after": len(after),
               "overlap": len(overlap), "control_start_ns": control_start, "control_end_ns": control_end,
               "control_ms": (control_end - control_start) / 1e6, "seconds": duration,
               "p95_ms": float(np.percentile([r["latency_ms"] for r in successful], 95)),
               "sequence": result["sequence"]}
    assert summary["success_rate"] >= cfg.min_success_rate and summary["lost"] == 0 and summary["errors"] == 0
    return summary, records


async def exercise(cfg, out, similar, random, models, params, ports):
    port, mon_port = ports
    service_url = f"http://{cfg.host}:{port}"
    registry = out / "registry.json"
    monitor_log = out / "monitor.jsonl"
    processes = []
    logs = []
    try:
        for module, args in (
            ("service", ["--port", str(port), "--registry", str(registry)]),
            ("monitor", ["--port", str(mon_port), "--service-url", service_url, "--log", str(monitor_log)]),
        ):
            f = (out / f"{module}_server.log").open("w", encoding="utf-8")
            logs.append(f)
            process = subprocess.Popen([sys.executable, "-m", f"src.lab6.{module}", *args],
                                       cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
            processes.append(process)
            if module == "service":
                async with httpx.AsyncClient(base_url=service_url, timeout=10, trust_env=False) as c:
                    await ready(c, "/health", process)
        limits = httpx.Limits(max_connections=cfg.concurrency + 4, max_keepalive_connections=cfg.concurrency + 4)
        async with httpx.AsyncClient(base_url=service_url, timeout=20, limits=limits, trust_env=False) as client, \
                httpx.AsyncClient(base_url=f"http://{cfg.host}:{mon_port}", timeout=20, trust_env=False) as mon:
            await ready(mon, "/health", processes[1], lambda r: r["target_status"] == "ok")
            contract_rows, request = await contract(client, cfg, similar, random, models, params)
            endpoint_rows = await endpoint_load(client, cfg, similar)
            assert (await client.get("/health")).json()["active"] == cfg.baseline

            first, rr1 = await drill(client, cfg, similar, "promote", cfg.baseline, cfg.candidate, "/promote")
            await ready(mon, "/metrics", processes[1], lambda r: r.get("latest", {}).get("active") == cfg.candidate)
            req = {**request, "request_id": "contract_dl"}
            dl = good_response(await client.post("/predict", json=req), req, cfg)
            from src.lab6.config import PredictRequest
            direct = predict_version(models[cfg.candidate], params, PredictRequest.model_validate(req))
            assert dl.version == cfg.candidate and abs(dl.probability - direct["probability"]) <= 1e-6
            assert dl.prediction == direct["prediction"] and dl.accepted == direct["accepted"]
            contract_rows.append({"case": "valid_dl", "path": "/predict", "expected": 200, "actual": 200,
                                  "explanation": "model probability parity", "verdict": "PASS"})
            second, rr2 = await drill(client, cfg, similar, "rollback", cfg.candidate, cfg.baseline, "/rollback")
            await ready(mon, "/metrics", processes[1], lambda r: r.get("latest", {}).get("active") == cfg.baseline)
            final = (await client.get("/models")).json()
            assert final["active"] == cfg.baseline and final["previous"] is None
            assert final == json.loads(registry.read_text())
            metrics = (await client.get("/metrics")).json()
            assert metrics["http_5xx"] == 0
            expected_predictions = cfg.requests_per_endpoint + first["successful"] + second["successful"] + 3
            assert metrics["predictions"] == expected_predictions, (metrics["predictions"], expected_predictions)
            assert sum(metrics["by_version"].values()) == expected_predictions
            assert metrics["accepted"] > 0 and metrics["refused"] > 0
            (out / "service_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
            plot = await mon.get("/plot")
            plot.raise_for_status()
            assert plot.headers["content-type"] == "image/png" and plot.content.startswith(b"\x89PNG\r\n\x1a\n")
            (out / "monitor.png").write_bytes(plot.content)
            return contract_rows, endpoint_rows, [first, second], rr1 + rr2, final
    finally:
        # Stop monitor before model service, so expected shutdown is not logged as an outage.
        for proc in reversed(processes):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        for f in logs:
            f.close()


def negative_hash(cfg, out):
    bad = out / "bad_model.joblib"
    original = ROOT / "reports/LAB2/ml_model.joblib"
    bad.write_bytes(original.read_bytes() + b"tampered")
    try:
        load_ml(bad, cfg.ml_sha256, cfg.sklearn_version)
    except ValueError as exc:
        assert "SHA-256 mismatch" in str(exc)
        message = f"Tampered checkpoint load: BLOCKED; {exc}"
    else:
        raise AssertionError("Tampered model was loaded")
    finally:
        bad.unlink()
    (out / "hash_negative.log").write_text(message + "\n")
    return message


def register_runs(cfg, endpoints, drills, contracts, monitor):
    import mlflow

    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    exp = mlflow.set_experiment("wine_quality_lab6")
    runs = {}
    groups = [(f"endpoint_{r['endpoint'][1:]}", r) for r in endpoints]
    groups += [(r["phase"], r) for r in drills]
    groups += [("contracts", {"passed": len(contracts), "expected_422": sum(r["actual"] == 422 for r in contracts)}),
               ("monitor", {"samples": len(monitor), "down_samples": sum(r["status"] != "ok" for r in monitor)})]
    for name, record in groups:
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params({"variant": cfg.variant, "scenario": name, "seed": cfg.seed,
                               "concurrency": cfg.concurrency, "ml_sha256": cfg.ml_sha256, "dl_sha256": cfg.dl_sha256,
                               "validator_sha256": cfg.validator_sha256})
            mlflow.log_metrics({k: v for k, v in record.items() if isinstance(v, (int, float)) and not k.endswith("_ns")})
            mlflow.log_dict(record, "result.json")
            runs[name] = run.info.run_id
            record["run_id"] = run.info.run_id
    return exp.experiment_id, runs


def render(cfg, endpoints, drills, contracts, registry, monitor, manifest, negative):
    ep = {r["endpoint"]: r for r in endpoints}
    lines = [
        "# Лабораторная работа № 6. FastAPI-сервис модели с бесшовным переключением",
        "", "## Паспорт работы", "", "| Параметр | Значение |", "| --- | --- |",
        "| Студент | Ишмухаметов А.В., ЕТ-122 |", "| Преподаватель | Гончаров И.Д. |",
        "| Вариант | № 26 — Wine Quality: порог |", f"| Дата | {date.today().isoformat()} |",
        f"| Коммит кода | `{manifest['code_commit']}` |",
        f"| Конфигурация | [configs/lab6.json](../../configs/lab6.json), SHA-256 `{manifest['config_sha256']}` |",
        f"| Train ЛР 2 | `{manifest['reference_sha256']}` |",
        f"| Валидатор ЛР 4 | `{cfg.validator_sha256}` |",
        "| Окружение | [environment.txt](environment.txt) |",
        "", "## 1. Цель работы", "",
        "Предоставить модели Wine Quality как сетевой сервис с проверкой входов, переключением версий без остановки процесса и отдельным сервисом мониторинга.",
        "", "## 2. Реестр моделей и данные", "",
        "Использованы сохранённые модели ЛР 2 и ЛР 3, генератор ЛР 5 (похожие и случайные записи), статистики валидатора ЛР 4. В запросе нет метки качества; положительный класс — quality ≥ 7. Хеши сырых файлов:", "",
        "| Файл | SHA-256 |", "| --- | --- |",
    ]
    for source in manifest["sources"]:
        lines.append(f"| {source['file']} | `{source['sha256']}` |")
    lines += ["", "| Версия | Файл | F1 (test) | ROC-AUC (test) | Порог класса | Порог уверенности | Статус после отката |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for k, m in registry["versions"].items():
        lines.append(f"| {k} | [{Path(m['path']).name}](../../{m['path']}) | {m['metrics']['f1']:.4f} | {m['metrics']['roc_auc']:.4f} | {m['threshold']:.2f} | {m['confidence_threshold']:.6f} | {m['status']} |")
    lines += ["", "| Версия | SHA-256 | Run ID исходной модели |", "| --- | --- | --- |"]
    for k, m in registry["versions"].items():
        lines.append(f"| {k} | `{m['sha256']}` | `{m['source_run_id']}` |")
    lines += [
        "",
        "ML загружается через joblib только после проверки закреплённого SHA-256 и версии scikit-learn 1.5.2. DL использует проверенный NumPy-инференс ЛР 4 без PyTorch на Alpine. Порог уверенности ML откалиброван на прежнем validation (квантиль из конфигурации ЛР 4); DL использует свой сохранённый порог. Test не используется для калибровки.",
        "Статусы: preparing — готовится, trial — пробная, active — рабочая, retired — снята. Реестр содержит историю причин, номера смен и хеши; одна активная версия. Оба объекта загружены заранее. Атомарный указатель заменяется под блокировкой после атомарной записи JSON; запрос, начавший инференс, сохраняет свой объект модели. Сервис работает одним процессом Uvicorn (без перезапуска при смене).",
        "", "## 3. API и схема входа", "",
        "Основной сервис запускается на 127.0.0.1; схема Pydantic требует request_id и объект features с 11 именованными числовыми полями. Типы строгие, диапазоны соответствуют train ЛР 4; NaN, лишние поля, строки и значения за диапазоном отвергаются.",
        "", "| Метод | Адрес | Запрос | Ответ |", "| --- | --- | --- | --- |",
        "| GET | /health | — | status, active |",
        "| POST | /predict | request_id, features | request_id, version, model_sha256, probability, threshold, prediction, accepted, reasons, distance, confidence |",
        "| GET | /metrics | — | счётчики HTTP, прогнозов, отказов, p50/p95/p99 |",
        "| GET | /models | — | реестр, версии, статусы, история |",
        "| POST | /promote | version | active, changed, sequence |",
        "| POST | /rollback | — | active, changed, sequence |",
        "",
        "422 с detail означает нарушение контракта. Числовой вход в установленных диапазонах может быть чужеродным: валидатор применяет расстояние Махаланобиса и порог уверенности; при отказе HTTP 200, accepted=false, prediction=null, reasons содержит объяснение. Это штатный отказ, не ошибка сети. Повтор промоута уже активной версии и откат без предыдущей версии идемпотентны.",
        "",
        "Локальный запуск: после подготовки данных `python -m src.lab6.service` и в другом терминале `python -m src.lab6.monitor`. Интерфейсы доступны на портах из configs/lab6.json; документация /docs. Это локальный учебный сервис без авторизации для внешней сети.",
        "", "## 4. Контрактные тесты и нагрузка", "",
        "| Случай | Адрес | Ожидаемый код | Фактический код | Вердикт |", "| --- | --- | --- | --- | --- |",
    ]
    for r in contracts:
        lines.append(f"| {r['case']} | {r['path']} | {r['expected']} | {r['actual']} | {r['verdict']} |")
    lines += ["", f"Выполнено по {cfg.requests_per_endpoint} валидных запросов на каждый основной адрес при {cfg.concurrency} клиентах; измерено реальное время HTTP-клиента (без искусственной паузы).",
              "", "| Адрес | Запросов | Успешных | Ошибок | p50, мс | p95, мс | p99, мс | RPS |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in endpoints:
        lines.append(f"| {r['endpoint']} | {r['sent']} | {r['successful']} | {r['errors']} | {r['p50_ms']:.3f} | {r['p95_ms']:.3f} | {r['p99_ms']:.3f} | {r['rps']:.2f} |")
    lines += [
        "", "См. [contracts.csv](contracts.csv), [endpoint_load.csv](endpoint_load.csv), [service_tests.log](service_tests.log).",
        "", "## 5. Бесшовное переключение и откат", "",
        f"По {cfg.concurrency} независимых клиентов отправляют непрерывно по {cfg.requests_per_worker} прогнозов. После первых завершённых запросов отдельный HTTP-запрос продвигает DL; в следующем дрилле выполняется откат на ML. Проверяются уникальные request_id, хеш и версия, ответы до начала и после подтверждения смены; пересечение интервалов клиентских запросов и команды подтверждает нагрузку в момент смены.",
        "", "| Этап | Было → Стало | Отправлено | Успешно | Потеряно | Перекрытие | До / после | Успех | Смена, мс |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in drills:
        lines.append(f"| {r['phase']} | {r['from']} → {r['to']} | {r['sent']} | {r['successful']} | {r['lost']} | {r['overlap']} | {r['before']} / {r['after']} | {r['success_rate']:.2%} | {r['control_ms']:.3f} |")
    lines += [
        "", f"Критерии: успех ≥ {cfg.min_success_rate:.1%}, потерянных запросов 0. Вердикт PASS. После отката active={registry['active']}. Под нагрузкой не было HTTP-ошибок; все запросы, начатые после подтверждения операции, получили новую версию. Перекрытие измерено на клиентской стороне, а не как точное время обработки в серверном потоке.",
        "См. [drill_summary.csv](drill_summary.csv), [drill_requests.csv](drill_requests.csv), [registry.json](registry.json).",
        "", "## 6. Сервис мониторинга", "",
        f"Отдельный процесс FastAPI опрашивает /health, /metrics, /models основного процесса с интервалом ожидания {cfg.monitor_interval_seconds} с между опросами. Записываются время, доступность, активная версия, состояния моделей, счётчики, p95. Монитор имеет /health, /metrics и /plot (PNG).",
        f"Записано {len(monitor)} снимков, недоступных целевых состояний {sum(r['status'] != 'ok' for r in monitor)}. Наблюдались обе активные версии.",
        "", "![График мониторинга](monitor.png)", "",
        "Рисунок 1 — количество прогнозов и отказов, p95 задержки и активная версия во времени. Источник: [monitor.jsonl](monitor.jsonl), [service_metrics.json](service_metrics.json).",
        "", "## 7. Негативные контроли и MLflow", "",
        "| Контроль | Результат |", "| --- | --- |",
        "| Пропуск, неверный тип, диапазон, лишнее поле | 422 с объяснением |",
        "| Чужеродный вход внутри диапазонов | 200, accepted=false |",
        "| Загрузка изменённого файла модели | BLOCKED по SHA-256 до десериализации |",
        "| Смена под нагрузкой / откат | PASS, потерь нет |",
        "",
        f"Проверка хеша: {negative}. [hash_negative.log](hash_negative.log).",
        "", "| Прогон | MLflow Run ID |", "| --- | --- |",
    ]
    for name, rid in manifest["runs"].items():
        lines.append(f"| {name} | `{rid}` |")
    lines += [
        "", "## 8. Выводы", "",
        f"1. Реализовано шесть основных адресов; {len(contracts)} контрактных проверок прошли.",
        f"2. Все {sum(r['sent'] for r in endpoints)} валидных запросов к адресам завершились успешно. Базовая p95 HTTP /predict — {ep['/predict']['p95_ms']:.3f} мс (источник для следующей работы, [endpoint_load.csv](endpoint_load.csv)).",
        f"3. При продвижении DL и откате ML обработано {sum(r['successful'] for r in drills)} запросов без потерь; в каждом дрилле успешность 100%.",
        "4. Реестр фиксирует статусы и причины смены; испорченный хеш блокирует загрузку.",
        "5. Отдельный мониторинг подтвердил работоспособность и записал состояния обеих моделей.",
        "", "## 9. Артефакты", "",
        "- [service_tests.log](service_tests.log) — контракты, нагрузка, переключение и негативный контроль.",
        "- [registry.json](registry.json) — версии, метрики, история.",
        "- [endpoint_load.csv](endpoint_load.csv), [drill_summary.csv](drill_summary.csv), [drill_requests.csv](drill_requests.csv) — фактические измерения.",
        "- [monitor.jsonl](monitor.jsonl), [monitor.png](monitor.png) — мониторинг.",
        "- [src/lab6/](../../src/lab6), [run_manifest.json](run_manifest.json) — реализация, хеши и прогоны.",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="CI checks: no persisted results or MLflow")
    args = parser.parse_args()
    cfg = load_config()
    if OUT.exists() and not args.check:
        raise FileExistsError("Lab 6 results already exist")
    reference = load_reference()
    gen = Generator(reference)
    base = generator_config().changed(n_rows=2000, seed=cfg.seed, mode="similar")
    similar, random = gen.generate(base), gen.generate(base.changed(mode="random"))
    models, params = load_models(cfg)
    port, mon_port = free_port(), free_port()
    while port == mon_port:
        mon_port = free_port()
    with tempfile.TemporaryDirectory(prefix="lab6_") as directory:
        out = Path(directory)
        negative = negative_hash(cfg, out)
        try:
            contracts, endpoints, drills, requests, registry = asyncio.run(exercise(cfg, out, similar, random, models, params, (port, mon_port)))
        except BaseException:
            for name in ("service_server.log", "monitor_server.log"):
                p = out / name
                if p.exists():
                    print(name, p.read_text(), file=sys.stderr)
            raise
        monitor = [json.loads(s) for s in (out / "monitor.jsonl").read_text().splitlines()]
        assert monitor and {r["active"] for r in monitor if r["status"] == "ok"} == {cfg.baseline, cfg.candidate}
        assert all(r["status"] == "ok" for r in monitor)
        print(f"Contracts: {len(contracts)} PASS; endpoint load: {sum(r['successful'] for r in endpoints)} successful")
        for row in drills:
            print(row)
        print(f"Monitor: {len(monitor)} samples, both versions; {negative}")
        if args.check:
            print("LAB6 CI: PASS")
            return
        exp, runs = register_runs(cfg, endpoints, drills, contracts, monitor)
        csv_write(out / "contracts.csv", contracts)
        csv_write(out / "endpoint_load.csv", endpoints)
        csv_write(out / "drill_summary.csv", drills)
        csv_write(out / "drill_requests.csv", requests)
        lines = ["Actual localhost HTTP test", f"Contracts: {len(contracts)} PASS"] + [
            f"{r['case']}: expected {r['expected']}, actual {r['actual']}; {r['explanation']}" for r in contracts]
        lines += [f"{r['endpoint']}: {r['successful']}/{r['sent']} successful, errors {r['errors']}" for r in endpoints]
        lines += [f"{r['phase']}: {r['successful']}/{r['sent']} successful; lost {r['lost']}, overlap {r['overlap']}" for r in drills]
        lines += [negative, f"Monitor: {len(monitor)} samples, both versions; PASS", "VERDICT: PASS"]
        (out / "service_tests.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
        for name in ("service_server.log", "monitor_server.log"):
            p = out / name
            if p.stat().st_size == 0:
                p.unlink()
        (out / "environment.txt").write_text(platform.platform() + "\n" + sys.version + "\n" +
                                             subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
        split = json.loads((ROOT / "reports/LAB2/split_manifest.json").read_text())
        manifest = {"code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    "config_sha256": file_sha(CONFIG), "reference_sha256": split["parts"]["train"]["sha256"],
                    "sources": split["sources"], "validation_sha256": split["parts"]["validation"]["sha256"],
                    "models": {k: v.sha256 for k, v in models.items()}, "validator_sha256": cfg.validator_sha256,
                    "experiment_id": exp, "runs": runs}
        (out / "lab6_report.md").write_text(render(cfg, endpoints, drills, contracts, registry, monitor, manifest, negative), encoding="utf-8")
        manifest["files"] = {p.name: file_sha(p) for p in out.iterdir() if p.is_file()}
        write_json(out / "run_manifest.json", manifest)
        shutil.copytree(out, OUT)
        print(f"Report: {OUT / 'lab6_report.md'}; MLflow: {runs}")


if __name__ == "__main__":
    main()
