"""Run the generator experiments and tests; publish evidence, not raw data."""

import argparse
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.lab2.data import file_sha, write_json
from src.lab5.config import CONFIG, FEATURES, ROOT, load_config
from src.lab5.generator import Generator, csv_bytes, load_reference
from src.lab5.metrics import compare

OUT = ROOT / "reports/LAB5"
SAMPLES = ROOT / "data/synthetic/lab5"
EXPERIMENT = "wine_quality_lab5"


def run_tests(out):
    """The regular suite must pass; an intentional changed-seed repeat must fail."""
    env = os.environ.copy()
    env.pop("LAB5_BREAK_SEED", None)
    env["COVERAGE_FILE"] = str(out / ".coverage")
    cmd = [sys.executable, "-m", "pytest", "-q", "tests/lab5", "--cov=src.lab5.generator",
           "--cov-report=term-missing", f"--cov-report=json:{out / 'coverage.json'}",
           "--cov-fail-under=80"]
    result = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    log = "$ " + " ".join(cmd) + "\n" + result.stdout + result.stderr
    (out / "generator_tests.log").write_text(log, encoding="utf-8")
    print(result.stdout, end="", flush=True)
    if result.returncode:
        print(result.stderr, file=sys.stderr)
        raise RuntimeError("Generator pytest suite failed")
    env["LAB5_BREAK_SEED"] = "1"
    cmd = [sys.executable, "-m", "pytest", "-q",
           "tests/lab5/test_generator.py::test_seed_reproduces"]
    result = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    output = result.stdout + result.stderr
    blocked = result.returncode == 1 and "Repeat with the same seed must produce identical CSV bytes" in output
    (out / "seed_negative.log").write_text(
        "$ LAB5_BREAK_SEED=1 " + " ".join(cmd) + "\n" + output
        + f"\nexit={result.returncode}; verdict={'BLOCKED' if blocked else 'FAILED'}\n",
        encoding="utf-8")
    if not blocked:
        raise AssertionError("The broken seed-repeat invariant was not detected by pytest")
    (out / ".coverage").unlink(missing_ok=True)
    coverage = json.loads((out / "coverage.json").read_text())["totals"]
    return coverage


def scenarios(cfg):
    """Declare the experimental inputs before generation."""
    similar = cfg.changed(mode="similar")
    random = cfg.changed(mode="random")
    return {
        "similar": similar,
        "similar_repeat": similar,
        "random": random,
        "random_repeat": random,
        "shift": similar.changed(mean_shift_std={"alcohol": 1.0, "pH": -1.0}),
        "class_share": similar.changed(positive_class_share=0.65),
        "label_flip": similar.changed(label_flip_fraction=0.25),
        "changed_seed": similar.changed(seed=(similar.seed + 1) % 2**32),
    }


def experiment(cfg, real, out, sample_dir, register):
    """Record actual generated CSV bytes and measure the round-tripped samples."""
    generator = Generator(real)
    configs = scenarios(cfg)
    samples, hashes, details, baseline_rows = {}, {}, [], []
    run_ids = {}
    client = None
    if register:
        import mlflow

        mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
        exp = mlflow.set_experiment(EXPERIMENT)
        client = mlflow
        experiment_id = exp.experiment_id
    else:
        experiment_id = None

    for name, config in configs.items():
        payload = csv_bytes(generator.generate(config))
        hashes[name] = hashlib.sha256(payload).hexdigest()
        (sample_dir / f"{name}.csv").write_bytes(payload)
        frame = pd.read_csv(io.BytesIO(payload), float_precision="round_trip")
        samples[name] = frame
        rows = compare(real, frame, config.mode)
        base = samples["similar"]
        detail = {
            "scenario": name, "mode": config.mode, "rows": len(frame), "seed": config.seed,
            "positive_share": float(frame.target.mean()),
            "mean_alcohol": float(frame.alcohol.mean()), "mean_ph": float(frame.pH.mean()),
            "alcohol_delta_vs_similar": float(frame.alcohol.mean() - base.alcohol.mean()),
            "ph_delta_vs_similar": float(frame.pH.mean() - base.pH.mean()),
            "changed_labels_vs_similar": int((frame.target != base.target).sum()),
            "mean_psi": float(np.mean([r["psi"] for r in rows])),
            "mean_ks": float(np.mean([r["ks"] for r in rows])),
            "criterion_fraction": float(np.mean([r["criterion_met"] for r in rows])),
            "sha256": hashes[name],
        }
        if client is not None:
            with client.start_run(run_name=name) as run:
                rid = run.info.run_id
                client.log_params({
                    **{k: json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (dict, list)) else str(v)
                       for k, v in config.model_dump().items()},
                    "scenario": name, "sample_sha256": hashes[name],
                    "reference_sha256": file_sha(ROOT / "data/processed/lab2/train.csv"),
                })
                client.log_metrics({k: v for k, v in detail.items() if isinstance(v, (int, float))})
                for r in rows:
                    key = r["feature"].replace(" ", "_")
                    client.log_metrics({f"psi_{key}": r["psi"], f"ks_{key}": r["ks"],
                                        f"mean_{key}": r["synthetic_mean"]})
                client.log_dict(config.model_dump(), "generator_config.json")
                run_ids[name] = rid
        else:
            rid = "check"
        detail["run_id"] = rid
        details.append(detail)
        if name in ("similar", "random"):
            baseline_rows.extend({**r, "run_id": rid} for r in rows)

    # Byte identity, not just rounded statistics.
    for mode in ("similar", "random"):
        if (sample_dir / f"{mode}.csv").read_bytes() != (sample_dir / f"{mode}_repeat.csv").read_bytes():
            raise AssertionError(f"{mode}: repeat CSV bytes differ")
    if hashes["similar"] == hashes["changed_seed"]:
        raise AssertionError("Changed seed unexpectedly reproduced the same bytes")
    fractions = {d["scenario"]: d["criterion_fraction"] for d in details}
    if fractions["similar"] < 0.8 or fractions["random"] < 0.5:
        raise AssertionError(f"Distribution criteria not met: {fractions}")
    d = {item["scenario"]: item for item in details}
    if d["shift"]["alcohol_delta_vs_similar"] <= 0.4 * generator.std[FEATURES.index("alcohol")] or d["shift"]["ph_delta_vs_similar"] >= -0.4 * generator.std[FEATURES.index("pH")]:
        raise AssertionError("Mean shifts not observed")
    if abs(d["class_share"]["positive_share"] - 0.65) > 0.5 / cfg.n_rows + 1e-12:
        raise AssertionError("Class share drift not observed")
    if d["label_flip"]["changed_labels_vs_similar"] != round(0.25 * cfg.n_rows):
        raise AssertionError("Incorrect number of flipped labels")
    if not samples["label_flip"][FEATURES].equals(samples["similar"][FEATURES]):
        raise AssertionError("Label-only drift must leave the features unchanged")

    pd.DataFrame(baseline_rows).to_csv(out / "synthetic_metrics.csv", index=False)
    pd.DataFrame(details).to_csv(out / "scenario_metrics.csv", index=False)
    write_json(out / "scenario_configs.json", {k: v.model_dump() for k, v in configs.items()})
    return baseline_rows, details, hashes, run_ids, experiment_id


def render_report(cfg, real, rows, details, coverage, manifest):
    by = {d["scenario"]: d for d in details}
    count_similar = sum(r["criterion_met"] for r in rows if r["mode"] == "similar")
    count_random = sum(r["criterion_met"] for r in rows if r["mode"] == "random")
    lines = [
        "# Лабораторная работа № 5. Управляемый генератор синтетических данных",
        "", "## Паспорт работы", "",
        "| Параметр | Значение |", "| --- | --- |",
        "| Студент | Ишмухаметов А.В., ЕТ-122 |",
        "| Преподаватель | Гончаров И.Д. |",
        "| Вариант | № 26 — Wine Quality: порог |",
        f"| Дата | {date.today().isoformat()} |",
        f"| Коммит кода | `{manifest['code_commit']}` |",
        f"| Конфигурация | [generator_config.json](generator_config.json), SHA-256 `{manifest['config_sha256']}` |",
        f"| Train ЛР 2 | `{manifest['reference_sha256']}` |",
        "| Окружение | [environment.txt](environment.txt) |",
        "", "## 1. Цель работы", "",
        "Реализовать воспроизводимый генератор похожих и случайных табличных данных с управляемым дрейфом, проверить статистическую близость режимов и покрытие тестами.",
        "", "## 2. Реальные данные", "",
        f"Для настройки генератора использовано {len(real)} наблюдений train ЛР 2: {int((real.target == 0).sum())} объектов класса 0 и {int(real.target.sum())} класса 1 (quality ≥ 7). Validation и test не используются. Сырые файлы проверены по SHA-256:",
        "", "| Файл | SHA-256 |", "| --- | --- |",
    ]
    for s in manifest["sources"]:
        lines.append(f"| {s['file']} | `{s['sha256']}` |")
    lines += [
        "", "Источник: [split_manifest.json ЛР 2](../LAB2/split_manifest.json).",
        "", "## 3. Настройки и алгоритм генерации", "",
        "В режиме similar используется бутстрэп строк внутри выбранного класса с независимой гауссовой добавкой к каждому признаку. Это сохраняет основные зависимости и связь признаков с меткой. В режиме random признаки независимо выбираются из равномерного распределения между минимумом и максимумом train, а метки от признаков не зависят.",
        "",
        "Порядок: формирование нужного числа объектов каждого класса → случайное перемешивание меток → генерация признаков → сдвиг средних → ограничение диапазонами train → переворот выбранных меток. Случайность задаётся локальным NumPy Generator; CSV сохраняется в UTF-8 с LF, без индекса, с 12 значащими цифрами. Совпадение проверяется в одном зафиксированном окружении.",
        "", "| Поле схемы Pydantic | Значение / ограничение |", "| --- | --- |",
        "| mode | similar / random |",
        f"| n_rows | {cfg.n_rows}; 1–1 000 000 |",
        f"| seed | {cfg.seed}; 0–2³²−1 |",
        f"| jitter_std | {cfg.jitter_std} σ train; 0–0.1 |",
        "| mean_shift_std | словарь признак → сдвиг в σ train, от −10 до +10 |",
        "| positive_class_share | null (доля train) или число от 0 до 1 |",
        "| label_flip_fraction | от 0 до 1; точное округлённое число инверсий без повторов |",
        "| seasonality_amplitude | только 0: временной координаты нет |",
        "| output_columns | 11 исходных числовых признаков, затем бинарный target |",
        "",
        "Сезонность к Wine Quality (профиль P1) не применима: ненулевое значение отклоняется Pydantic. Данные могут использоваться как источник для ЛР 6–8, но не являются независимыми реальными наблюдениями. Конфигурации всех сценариев: [scenario_configs.json](scenario_configs.json).",
        "", "## 4. Сравнение с реальными данными", "",
        "PSI: сумма (q−p)·ln(q/p), где p и q — доли в десяти квантильных корзинах train (совпадающие границы удалены, крайние открыты, счётчики сглажены добавкой 0.5). KS — максимальное расстояние между эмпирическими функциями распределения (статистика, не p-value). Для similar критерий по признаку: PSI ≤ 0.1 **или** KS ≤ 0.1. Для random: PSI ≥ 0.2.",
        "",
        "| Признак | Среднее train | Similar: среднее | PSI | KS | Вердикт | Random: среднее | PSI | KS | Вердикт |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    pairs = {(r["mode"], r["feature"]): r for r in rows}
    for name in FEATURES:
        a, b = pairs["similar", name], pairs["random", name]
        verdict = lambda r: "PASS" if r["criterion_met"] else "нет"
        lines.append(f"| {name} | {a['real_mean']:.5g} | {a['synthetic_mean']:.5g} | {a['psi']:.4f} | {a['ks']:.4f} | {verdict(a)} | {b['synthetic_mean']:.5g} | {b['psi']:.4f} | {b['ks']:.4f} | {verdict(b)} |")
    lines += [
        "", "| Режим | Доля признаков, прошедших критерий | Требование | Вердикт |",
        "| --- | --- | --- | --- |",
        f"| similar | {count_similar}/11 ({count_similar/11:.1%}) | ≥ 80% | PASS |",
        f"| random | {count_random}/11 ({count_random/11:.1%}) | ≥ 50% | PASS |",
        "", "| Выборка | Доля класса 0 | Доля класса 1 |",
        "| --- | --- | --- |",
        f"| train | {1-real.target.mean():.4f} | {real.target.mean():.4f} |",
        f"| similar | {1-by['similar']['positive_share']:.4f} | {by['similar']['positive_share']:.4f} |",
        f"| random | {1-by['random']['positive_share']:.4f} | {by['random']['positive_share']:.4f} |",
        "",
        "Доля классов в обоих базовых режимах задаётся одинаково. Отличие random — в распределении признаков и отсутствии их зависимости от метки. Статистика не доказывает равенство многомерных распределений.",
        "См. [synthetic_metrics.csv](synthetic_metrics.csv), [scenario_metrics.csv](scenario_metrics.csv).",
        "", "## 5. Дрейф и воспроизводимость", "",
        "| Проверка | Ожидание | Фактический результат | Вердикт |",
        "| --- | --- | --- | --- |",
        f"| Сдвиг alcohol / pH | +1 / −1 σ train | Δ {by['shift']['alcohol_delta_vs_similar']:+.4f} / {by['shift']['ph_delta_vs_similar']:+.4f} | PASS |",
        f"| Доля класса 1 | 0.65 | {by['class_share']['positive_share']:.4f} | PASS |",
        f"| Переворот меток | 25% строк, признаки неизменны | {by['label_flip']['changed_labels_vs_similar']}/{cfg.n_rows} | PASS |",
        "| Повтор similar | Совпадение байтов CSV | SHA-256 совпал | PASS |",
        "| Повтор random | Совпадение байтов CSV | SHA-256 совпал | PASS |",
        "| Другое зерно | Другие байты | SHA-256 отличается | PASS |",
        "",
        "Ограничение диапазонами train может уменьшать наблюдаемый сдвиг относительно заданного. Переворот меток меняет только target, не признаки. См. [scenario_metrics.csv](scenario_metrics.csv), [run_manifest.json](run_manifest.json).",
        "", "## 6. Тесты и негативные контроли", "",
        "| Проверка | Результат |", "| --- | --- |",
        "| pytest: схема выхода, диапазоны, seed, дрейф, отличие режимов, неверные настройки и CLI | PASS |",
        f"| Покрытие модуля generator.py | {coverage['percent_covered']:.2f}% (порог 80%) |",
        f"| Исполнено строк | {coverage['covered_lines']} из {coverage['num_statements']} |",
        "| Нарушение повторяемости (в отдельном запуске намеренно подставлено другое зерно) | BLOCKED: ожидаемое падение теста |",
        "| Плохая конфигурация, включая ненулевую сезонность | BLOCKED |",
        "",
        "[generator_tests.log](generator_tests.log), [coverage.json](coverage.json), [seed_negative.log](seed_negative.log).",
        "", "## 7. Прогоны MLflow и хеши выборок", "",
        "| Сценарий | Seed | Run ID | SHA-256 CSV |", "| --- | --- | --- | --- |",
    ]
    for d in details:
        lines.append(f"| {d['scenario']} | {d['seed']} | `{d['run_id']}` | `{d['sha256']}` |")
    lines += [
        "",
        "Синтетические CSV находятся в локальном data/synthetic/lab5/ и не добавляются в Git; их можно воспроизвести по сохранённым настройкам. В MLflow сохранены настройки, метрики и хеши.",
        "", "## 8. Выводы", "",
        f"1. Реализованы два режима генерации: похожий бутстрэп и случайный равномерный шум. В похожем режиме критерий близости выполнили {count_similar} из 11 признаков.",
        f"2. В случайном режиме порог PSI ≥ 0.2 выполнен для {count_random} из 11 признаков.",
        f"3. Сдвиг средних, изменение доли класса и переворот меток отработали; повтор с тем же зерном дал одинаковые байты в обоих режимах.",
        f"4. Покрытие генератора составило {coverage['percent_covered']:.2f}%, все штатные тесты прошли. Нарушение seed обнаружено отдельным негативным тестом.",
        f"5. Зарегистрировано {len(details)} прогонов MLflow; генератор готов для использования в следующих работах.",
        "",
        "Метрики и источники: [synthetic_metrics.csv](synthetic_metrics.csv), [scenario_metrics.csv](scenario_metrics.csv), [generator_tests.log](generator_tests.log), [run_manifest.json](run_manifest.json).",
        "", "## 9. Артефакты", "",
        "- [generator_config.json](generator_config.json) — базовая конфигурация.",
        "- [scenario_configs.json](scenario_configs.json) — параметры всех прогонов.",
        "- [synthetic_metrics.csv](synthetic_metrics.csv) — средние, PSI, KS и вердикты.",
        "- [scenario_metrics.csv](scenario_metrics.csv) — дрейф, доли, Run ID и хеши.",
        "- [generator_tests.log](generator_tests.log), [seed_negative.log](seed_negative.log), [coverage.json](coverage.json) — тесты.",
        "- [src/lab5/](../../src/lab5), [tests/lab5/](../../tests/lab5) — код и тесты.",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="CI: test and compare without publishing files")
    args = parser.parse_args()
    cfg = load_config()
    # This formal comparison has neutral drift in its baseline.
    if cfg.mean_shift_std or cfg.label_flip_fraction or cfg.positive_class_share is not None or cfg.mode != "similar":
        raise ValueError("Baseline lab5.json must have neutral drift and mode similar")
    real = load_reference()
    if not args.check and (OUT.exists() or SAMPLES.exists()):
        raise FileExistsError("Lab 5 results already exist; do not overwrite them")

    with tempfile.TemporaryDirectory(prefix="lab5_") as directory:
        temp = Path(directory)
        out = temp / "report"
        samples = temp / "samples"
        out.mkdir()
        samples.mkdir()
        coverage = run_tests(out)
        rows, detail, hashes, runs, exp = experiment(cfg, real, out, samples, register=not args.check)
        if args.check:
            print("LAB5 CI: schema, drift, distribution, seed negative and coverage passed")
            return

        shutil.copyfile(CONFIG, out / "generator_config.json")
        env = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
        (out / "environment.txt").write_text(platform.platform() + "\n" + sys.version + "\n" + env, encoding="utf-8")
        split = json.loads((ROOT / "reports/LAB2/split_manifest.json").read_text())
        manifest = {
            "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "config_sha256": file_sha(CONFIG),
            "reference_sha256": file_sha(ROOT / "data/processed/lab2/train.csv"),
            "sources": split["sources"], "experiment_id": exp, "runs": runs,
            "sample_hashes": {f"{name}.csv": digest for name, digest in hashes.items()},
        }
        (out / "lab5_report.md").write_text(render_report(cfg, real, rows, detail, coverage, manifest), encoding="utf-8")
        manifest["files"] = {str(p.relative_to(out)): file_sha(p) for p in out.rglob("*") if p.is_file()}
        write_json(out / "run_manifest.json", manifest)
        SAMPLES.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(samples, SAMPLES)
        shutil.copytree(out, OUT)
        print(f"Report: {OUT / 'lab5_report.md'}")
        print(f"Generated samples: {SAMPLES}")
        print("MLflow run IDs:", json.dumps(runs))


if __name__ == "__main__":
    main()
