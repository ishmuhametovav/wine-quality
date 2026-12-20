"""Academic Markdown report, populated only with actual measured values."""
def generate(cfg, out, manifest, workers, results, ml_rows, bench, runs, parity, checks, commit):
    def f(value):
        return f"{float(value):.4f}"

    def lookup(rows, label, metric):
        return next(r for r in rows if r["mode"] == label and r["metric"] == metric)

    def metric_cell(row):
        return f"{f(row['value'])} [{f(row['ci_low'])}; {f(row['ci_high'])}]"

    lines = [
        "# Лабораторная работа № 3. Пайплайн DL-модели: полный датасет и чанки", "",
        "## Паспорт работы", "", "| Параметр | Значение |", "|---|---|",
        "| Студент | Ишмухаметов А.В., ЕТ-122 |", "| Преподаватель | Гончаров И.Д. |",
        "| Вариант | № 26 — Wine Quality: порог |",
        f"| Дата | {checks['date']} |", f"| Коммит кода | `{commit}` |",
        "| Источник | [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) |",
        f"| Конфигурация | [configs/lab3.json](../../configs/lab3.json), SHA-256 `{checks['config_sha']}` |",
        "| Окружение | [environment.txt](environment.txt) |", "",
        "**Режим воспроизводимости объявлен конфигурацией:** детерминированные алгоритмы PyTorch, "
        "точное совпадение ключевых метрик повторных запусков на одном CPU с тем же зерном. "
        f"Допуск паритета CPU/ускоритель — {cfg.device_tolerance:g} по вероятностям float32.", "",
        "## 1. Цель работы", "",
        "Построить воспроизводимый конвейер нейросетевой классификации качества вина, сравнить полный "
        "и потоковый режимы по качеству и ресурсам, сопоставить DL с моделью ЛР 2.", "",
        "## 2. Данные и разделение", "",
        "Использовано неизменное групповое разделение ЛР 2, проверенное по SHA-256. "
        "Положительный класс — quality ≥ 7; в модель входят только 11 физико-химических признаков.", "",
        "| Сырой файл | SHA-256 |", "|---|---|",
    ]
    for row in manifest["sources"]:
        lines.append(f"| {row['file']} | `{row['sha256']}` |")
    lines += ["", "| Часть | Строк | Класс 0 | Класс 1 | SHA-256 |", "|---|---:|---:|---:|---|"]
    for part, row in manifest["parts"].items():
        lines.append(f"| {part} | {row['rows']} | {row['class_0']} | {row['class_1']} | `{row['sha256']}` |")
    lines += ["", f"Пересечений групп — {manifest['cross_split_groups']}; проверено {checks['loader_rows']} строк "
              "train: оба загрузчика возвращают одинаковые порции и порядок. "
              "Нормализация StandardScaler обучена исключительно на train; NaN после масштабирования "
              "заменяется нулём. Подтверждение: [split_manifest.json](split_manifest.json), "
              "[normalization.json](normalization.json), [loader_check.log](loader_check.log).", "",
              "## 3. Архитектура и условия обучения", "",
              f"MLP: 11 → {' → '.join(map(str,cfg.hidden_layers))} → 1; после скрытых слоёв ReLU. "
              f"Число обучаемых параметров — {workers['full']['parameters']}. Выход — логит; sigmoid "
              "преобразует его в вероятность положительного класса.", "",
              "| Параметр | Значение |", "|---|---|",
              f"| Архитектура | {cfg.hidden_layers} |", f"| Зерно | {cfg.seed} |",
              f"| Чанк CSV / мини-батч | {cfg.chunk_size} / {cfg.batch_size} |",
              f"| Оптимизатор Adam | lr={cfg.learning_rate}; weight_decay={cfg.weight_decay} |",
              f"| BCEWithLogitsLoss, pos_weight | {workers['full']['pos_weight']:.6f} |",
              f"| Эпохи / patience / min_delta | {cfg.max_epochs} / {cfg.patience} / {cfg.min_delta} |",
              f"| Сетка порогов вероятности | {cfg.probability_thresholds} |",
              f"| Бутстрэп | {cfg.bootstrap_repeats} повторов, 95 % ДИ |",
              "| Устройство обучения | CPU (для корректного сравнения RSS) |", "",
              "Full: TensorDataset хранит матрицу train в памяти. Chunk: IterableDataset читает "
              "CSV порциями, DataLoader формирует мини-батчи; num_workers=0, shuffle=False. "
              "Веса BCE рассчитаны по train. Ранняя остановка — по взвешенной validation loss, "
              "восстанавливаются лучшие веса; порог вероятности выбирается только по F1 validation, "
              "при равенстве по precision. Test не используется для выбора параметров.", "",
              "## 4. Ход обучения", "",
              "| Режим | Выполнено эпох | Лучшая эпоха | Validation loss | Порог | Validation F1 |",
              "|---|---:|---:|---:|---:|---:|"]
    for label in ("full", "chunk"):
        w = workers[label]
        lines.append(f"| {label} | {w['epochs']} | {w['best_epoch']} | {f(w['validation_loss'])} | {w['best']['threshold']} | {f(w['best']['f1'])} |")
    lines += ["", "![Кривые обучения](figures/learning_curves.png)", "",
              "Рисунок 1 — кривые train/validation loss и validation F1; "
              "F1 каждой эпохи рассчитан с лучшим порогом сетки для этой эпохи.", "",
              "## 5. Качество на контрольной выборке", "",
              "Метрики вычислены на тех же тестовых группах, что и в ЛР 2. "
              "Интервалы — процентильный групповой бутстрэп с возвращением; precision, recall, F1 "
              "для класса 1, при отсутствии положительных предсказаний precision=0. "
              "Числа ML взяты из [ml_metrics.csv](../LAB2/ml_metrics.csv), режим full.", "",
              "| Метрика | ML (ЛР 2, full) | DL full | DL chunk | Разница DL |",
              "|---|---|---|---|---:|"]
    for metric in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"):
        a = lookup(ml_rows, "full", metric)
        b, c = (lookup(results, m, metric) for m in ("full", "chunk"))
        lines.append(f"| {metric} | {metric_cell(a)} | {metric_cell(b)} | {metric_cell(c)} | {f(abs(b['value']-c['value']))} |")
    lines += ["", "![PR-кривые](figures/precision_recall.png)", "",
              "Рисунок 2 — PR-кривые DL на test.", "",
              "![Матрицы ошибок](figures/confusion_matrices.png)", "",
              "Рисунок 3 — матрицы ошибок при порогах validation.", "",
              "## 6. Время и память", "",
              "Измерены отдельные CPU-процессы: обучение до ранней остановки, загрузка train/validation, "
              "выбор порога. Пик RSS и начальный пик процесса; подготовка общей нормализации, "
              "проверка устройств и вычисление итоговых метрик вне замера. "
              "Точные метрики используют только итоговые вероятности, метки и группы test.", "",
              "| Режим | Время, с | Пик RSS, МиБ | Прирост, МиБ |", "|---|---:|---:|---:|"]
    for label in ("full", "chunk"):
        w = workers[label]
        lines.append(f"| {label} | {w['seconds']:.3f} | {w['peak_mib']:.2f} | {max(0,w['peak_mib']-w['baseline_mib']):.2f} |")
    lines += ["", "Отдельный нагрузочный замер — один проход по train, повторённому в 1, 4, 16 раз; "
              "это не эксперимент качества.", "",
              "| Режим | Множитель | Строк | Пик RSS, МиБ | Время, с |",
              "|---|---:|---:|---:|---:|"]
    for b in bench:
        lines.append(f"| {b['mode']} | {b['multiplier']} | {b['rows']} | {b['peak_mib']:.2f} | {b['seconds']:.3f} |")
    lines += ["", f"Прирост максимального пика chunk относительно 1×: {checks['memory_growth']:.2f} МиБ; "
              f"допуск {cfg.memory_tolerance_mib} МиБ, вердикт **{checks['memory_verdict']}**.", "",
              "![Рост памяти](figures/memory_scaling.png)", "",
              "Рисунок 4 — масштабирование памяти при увеличении train.", "",
              "## 7. Воспроизводимость, паритет и негативные контроли", "",
              "| Контроль | Результат | Артефакт |", "|---|---|---|",
              "| Три невалидные конфигурации | Отклонены | [config_negative_test.log](config_negative_test.log) |",
              f"| Повтор full (max Δ вероятностей) | {checks['full_repeat']:.3g} | [reproduce.log](reproduce.log) |",
              f"| Повтор chunk (max Δ вероятностей) | {checks['chunk_repeat']:.3g} | [reproduce.log](reproduce.log) |",
              f"| Два обучения без seed | max Δ validation = {checks['unseeded_diff']:.6g} | [seed_negative.log](seed_negative.log) |",
              "| Загрузка чекпоинтов | Совпадение предсказаний | [model_manifest.json](model_manifest.json) |", "",
              "| Модель | Устройство | Максимум Δ вероятностей CPU/ускоритель | Допуск | Вердикт |", "|---|---|---:|---:|---|"]
    for row in parity:
        lines.append(f"| {row['mode']} | {row['device']} | {row['max_abs_diff']} | {row['tolerance']} | {row['verdict']} |")
    lines += ["", "Подтверждение: [device_parity.csv](device_parity.csv). "
              "На обоих устройствах используются одинаковые веса, входные мини-батчи, float32, TF32 отключён. "
              "Если ускоритель недоступен, фиксируется NOT_TESTED, а не успешное сравнение.", "",
              "Прогоны MLflow:", "", "| Прогон | Run ID |", "|---|---|"]
    for label, run in runs.items():
        lines.append(f"| {label} | `{run}` |")
    lines += ["", "| Чекпоинт | SHA-256 |", "|---|---|"]
    for label in ("full", "chunk"):
        name = "dl_model.pt" if label == "full" else "dl_model_chunk.pt"
        lines.append(f"| [{name}]({name}) | `{workers[label]['model_sha256']}` |")
    ml_f1 = float(lookup(ml_rows, "full", "f1")["value"])
    dl_f1 = float(lookup(results, "full", "f1")["value"])
    lines += ["", "## 8. Выводы", "",
              f"1. MLP содержит {workers['full']['parameters']} обучаемых параметров ([model_manifest.json](model_manifest.json)).",
              f"2. F1 DL full составил {f(dl_f1)} против {f(ml_f1)} в ЛР 2; абсолютная разность DL–ML {dl_f1-ml_f1:+.4f} ([dl_metrics.csv](dl_metrics.csv)).",
              f"3. Максимальное расхождение метрик full и chunk — {checks['metric_diff']:.6g} при допуске {cfg.metric_tolerance} ([dl_metrics.csv](dl_metrics.csv)).",
              f"4. Повтор с тем же зерном дал максимальную разницу вероятностей {max(checks['full_repeat'], checks['chunk_repeat']):.3g} ([reproduce.log](reproduce.log)).",
              f"5. При снятии фиксации seed максимальная разница предсказаний validation составила {checks['unseeded_diff']:.6g} ([seed_negative.log](seed_negative.log)).",
              f"6. При увеличении train до 16× прирост пика памяти chunk составил {checks['memory_growth']:.2f} МиБ: {checks['memory_verdict']} ([memory_scaling.csv](memory_scaling.csv)).",
              f"7. Паритет устройств: {checks['parity_summary']} ([device_parity.csv](device_parity.csv)).", "",
              "## 9. Приложения и артефакты", "",
              "- [dl_metrics.csv](dl_metrics.csv) — метрики, интервалы и номера прогонов.",
              "- [dl_model.pt](dl_model.pt), [dl_model_chunk.pt](dl_model_chunk.pt) — чекпоинты.",
              "- [memory_compare.csv](memory_compare.csv), [memory_scaling.csv](memory_scaling.csv) — измерения.",
              "- [learning_curves.csv](learning_curves.csv), [model_manifest.json](model_manifest.json) — ход обучения и веса.",
              "- [device_parity.csv](device_parity.csv), [reproduce.log](reproduce.log), [seed_negative.log](seed_negative.log) — проверки.",
              "- [src/lab3/](../../src/lab3) — программная реализация."]
    (out / "lab3_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
