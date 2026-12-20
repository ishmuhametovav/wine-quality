"""Generate the Markdown report from measured artifacts, not hard-coded scores."""
def generate(cfg, out, manifest, workers, results, benchmarks, runs, checks, commit):
    def f(x):
        return f"{x:.4f}"

    def row(mode, metric):
        return next(r for r in results if r["mode"] == mode and r["metric"] == metric)

    lines = [
        "# Лабораторная работа № 2. Пайплайн ML-модели: полный датасет и чанки",
        "", "## Паспорт работы", "",
        "| Параметр | Значение |", "|---|---|",
        "| Студент | Ишмухаметов А.В., ЕТ-122 |",
        "| Преподаватель | Гончаров И.Д. |",
        "| Вариант | № 26 — Wine Quality: порог |",
        f"| Дата выполнения | {checks['date']} |",
        f"| Коммит кода | `{commit}` |",
        "| Источник | [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) |",
        f"| Конфигурация | [configs/lab2.json](../../configs/lab2.json), SHA-256 `{checks['config_sha']}` |",
        "| Окружение | [environment.txt](environment.txt) |", "",
        "Исходные данные проверены по зафиксированным в ЛР 1 эталонам:",
        "", "| Файл | SHA-256 |", "|---|---|",
    ]
    for source in manifest["sources"]:
        lines.append(f"| {source['file']} | `{source['sha256']}` |")
    lines += [
        "", "## 1. Цель работы", "",
        "Построить воспроизводимый конвейер классической модели для бинарной классификации качества вина, "
        "сравнить обучение на полной обучающей выборке и на чанках по качеству, времени и памяти.",
        "", "## 2. Подготовка данных и разделение выборки", "",
        "Целевая переменная равна 1 при `quality >= 7`, иначе 0. Используются 11 физико-химических признаков. "
        "Исходная оценка качества, целевая метка, тип вина и идентификатор группы не входят в признаки модели.",
        "",
        f"Разбиение определяется SHA-256 вектора признаков и зерном {cfg.seed}. "
        "Плановые доли train/validation/test — 70/15/15 %. Группы одинаковых входных признаков целиком попадают "
        "в одну часть; точные доли и стратификация не гарантируются, фактическое распределение показано ниже. "
        "Подбор параметров проведён исключительно на validation; после фиксации параметров выполнен один проход "
        "по test для итогового сравнения моделей и их повторов.",
        "", "| Часть | Наблюдений | Класс 0 | Класс 1 | Доля класса 1 | SHA-256 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for part, values in manifest["parts"].items():
        lines.append(f"| {part} | {values['rows']} | {values['class_0']} | {values['class_1']} | {values['class_1']/values['rows']:.2%} | `{values['sha256']}` |")
    lines += [
        "", f"Групп признаков: {manifest['feature_groups']}; пересечений между частями: {manifest['cross_split_groups']}. "
        "Подтверждение: [split_manifest.json](split_manifest.json), [data.py](../../src/lab2/data.py).",
        "", "## 3. Конфигурация и конвейер", "",
        "Выбрана логистическая регрессия с L2-регуляризацией, реализованная через scikit-learn "
        "`SGDClassifier(loss='log_loss')`. Эта реализация поддерживает `partial_fit` и позволяет сравнить "
        "одну и ту же модель в обоих режимах; отдельная HistGradientBoosting-модель не использовалась.",
        "", "| Параметр | Значение |", "|---|---|",
        f"| Зерно | {cfg.seed} |", f"| Чанк | {cfg.chunk_size} строк |",
        f"| Эпохи | {cfg.epochs} |", f"| Шаг SGD | {cfg.learning_rate} |",
        f"| Сетка alpha | {cfg.alpha_grid} |", f"| Сетка порогов вероятности | {cfg.probability_thresholds} |",
        f"| Веса классов | {workers['full']['weights']} |",
        f"| Число бутстрэп-повторов | {cfg.bootstrap_repeats} |",
        f"| Допуск различия метрик | {cfg.metric_tolerance} |", "",
        "Вход → StandardScaler → заполнение NaN нулём в стандартизированных координатах "
        "(это соответствует среднему обучающего признака) → взвешенная логистическая регрессия. "
        "Масштабирование обучается только на train: `fit` для полного режима, `partial_fit` для чанков. "
        "Веса классов рассчитаны из частот train. В обоих режимах порядок наблюдений и число эпох одинаковы, "
        "перемешивание и усреднение SGD отключены; для чанков параметры обновляются последовательно на каждой порции.",
        "", "Наивный ориентир — всегда класс 0, вероятность класса 1 равна обучающей доле класса 1.",
        "", "## 4. Подбор параметров на валидации", "",
        "Перебраны значения alpha и пороги вероятности; критерий выбора — максимальный F1 класса 1, "
        "при равенстве — precision, затем порядок сетки. Порог качества 7 не меняется.",
        "", "| Режим | alpha | Порог вероятности | F1 validation | Precision | Recall |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode in ("full", "chunk"):
        v = workers[mode]["best"]
        lines.append(f"| {mode} | {v['alpha']} | {v['threshold']} | {f(v['f1'])} | {f(v['precision'])} | {f(v['recall'])} |")
    lines += [
        "", "Полная сетка: [validation_grid.csv](validation_grid.csv).",
        "", "## 5. Результаты на контрольной выборке", "",
        "Интервалы — 95 % процентильные бутстрэп-интервалы, ресэмплирование целых групп совпадающих "
        "входных признаков с возвращением. AP (average precision) отражает качество ранжирования редкого класса; "
        "precision, recall и F1 рассчитываются для класса 1; precision при отсутствии положительных предсказаний принят равным 0.",
        "", "| Метрика | Наивный ориентир | Полный режим | Чанки | Разница full–chunk по модулю |",
        "|---|---|---|---|---:|",
    ]
    def cell(r):
        return f"{f(r['value'])} [{f(r['ci_low'])}; {f(r['ci_high'])}]"

    for metric in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"):
        a, b, c = (row(mode, metric) for mode in ("baseline", "full", "chunk"))
        lines.append(f"| {metric} | {cell(a)} | {cell(b)} | {cell(c)} | {f(abs(b['value']-c['value']))} |")
    lines += [
        "", "![PR-кривые](figures/precision_recall.png)", "",
        "Рисунок 1 — precision-recall на test; пунктир соответствует доле положительного класса.",
        "", "![Матрицы ошибок](figures/confusion_matrices.png)", "",
        "Рисунок 2 — матрицы ошибок при порогах, выбранных на validation.",
        "", "## 6. Сравнение времени и памяти", "",
        "Каждый режим выполнялся в отдельном процессе. Время включает загрузку обучающей и валидационной "
        "частей, предобработку, обучение кандидатов и выбор порога. Память — абсолютный пик RSS процесса "
        "и разница между пиком и исходным пиком RSS; Linux `ru_maxrss`. Подготовка разбиения, итоговая оценка "
        "и бутстрэп вне этого измерения. Chunk-режим не хранит полную матрицу признаков, выбор порога "
        "выполняется накоплением счётчиков. Для точных PR/ROC и бутстрэп хранится компактный массив "
        "только итоговых меток, групп и вероятностей test.",
        "", "| Режим | Время, с | Пик RSS, МиБ | Прирост над исходным пиком, МиБ |",
        "|---|---:|---:|---:|",
    ]
    for mode in ("full", "chunk"):
        w = workers[mode]
        lines.append(f"| {mode} | {w['seconds']:.3f} | {w['peak_mib']:.2f} | {max(0,w['peak_mib']-w['baseline_mib']):.2f} |")
    lines += [
        "", "Дополнительно создана нагрузочная обучающая выборка путём повторения строк train; "
        "каждый замер — один проход обучения с фиксированным alpha, без подбора параметров. "
        "Это проверка масштаба памяти, а не новый эксперимент качества.",
        "", "| Режим | Множитель | Строк | Пик RSS, МиБ | Время, с |",
        "|---|---:|---:|---:|---:|",
    ]
    for b in benchmarks:
        lines.append(f"| {b['mode']} | {b['multiplier']} | {b['rows']} | {b['peak_mib']:.2f} | {b['seconds']:.3f} |")
    lines += [
        "", f"Максимальный прирост пика RSS чанков относительно масштаба 1× составил {checks['memory_growth']:.2f} МиБ. "
        f"Заранее установленный допуск для вариации измерения — {cfg.memory_tolerance_mib} МиБ. "
        f"Вердикт: **{checks['memory_verdict']}**. Абсолютный RSS содержит память библиотек; "
        "малый исходный датасет не гарантирует меньший пик RSS в чанках.",
        "", "![Масштабирование памяти](figures/memory_scaling.png)", "",
        "Рисунок 3 — измеренные пики RSS при увеличении объёма train.",
        "", "## 7. Воспроизводимость и негативные проверки", "",
        "| Проверка | Результат | Подтверждение |", "|---|---|---|",
        "| Невалидная конфигурация | 3 отказа | [config_negative_test.log](config_negative_test.log) |",
        "| Обучение scaler на train | Пройдено | [leakage_test.log](leakage_test.log) |",
        "| Ловушка scaler на всех данных | Утечка обнаружена | [leakage_test.log](leakage_test.log) |",
        f"| Full и chunk, max разница вероятностей | {checks['mode_probability_diff']:.3g} | [reproduce.log](reproduce.log) |",
        f"| Повтор full, max разница вероятностей | {checks['full_repeat']:.3g} | [reproduce.log](reproduce.log) |",
        f"| Повтор chunk, max разница вероятностей | {checks['chunk_repeat']:.3g} | [reproduce.log](reproduce.log) |",
        "| Загрузка моделей и повтор предсказаний | Совпадение | [model_manifest.json](model_manifest.json) |",
        "", "Все измерения зарегистрированы в MLflow. Идентификаторы:",
        "", "| Прогон | Run ID |", "|---|---|",
    ]
    for mode, run in runs.items():
        lines.append(f"| {mode} | `{run}` |")
    lines += [
        "", "| Сохранённая модель | SHA-256 |", "|---|---|",
        f"| [ml_model.joblib](ml_model.joblib) (full) | `{workers['full']['model_sha256']}` |",
        f"| [ml_model_chunk.joblib](ml_model_chunk.joblib) | `{workers['chunk']['model_sha256']}` |",
        "", "## 8. Выводы", "",
        f"1. Данные разделены без пересечения групп одинаковых признаков: {manifest['cross_split_groups']} пересечений "
        "([split_manifest.json](split_manifest.json)).",
        f"2. AP полного режима составила {f(row('full','average_precision')['value'])}, "
        f"при наивном ориентире {f(row('baseline','average_precision')['value'])} "
        "([ml_metrics.csv](ml_metrics.csv)).",
        f"3. F1 редкого класса в чанковом режиме составил {f(row('chunk','f1')['value'])} "
        "([ml_metrics.csv](ml_metrics.csv)).",
        f"4. Максимальное расхождение метрик режимов равно {f(checks['metric_diff'])}; "
        f"{checks['metric_explanation']} ([ml_metrics.csv](ml_metrics.csv)).",
        f"5. При увеличении объёма train в {max(cfg.memory_multipliers)} раз прирост максимального пика RSS "
        f"чанков составил {checks['memory_growth']:.2f} МиБ; {checks['memory_verdict']} "
        "([memory_scaling.csv](memory_scaling.csv)).",
        f"6. Повтор обучения с тем же зерном дал максимальное расхождение вероятностей "
        f"{max(checks['full_repeat'],checks['chunk_repeat']):.3g} ([reproduce.log](reproduce.log)).",
        "", "## 9. Приложения и артефакты", "",
        "- [ml_metrics.csv](ml_metrics.csv) — метрики, интервалы, идентификаторы MLflow.",
        "- [ml_model.joblib](ml_model.joblib), [ml_model_chunk.joblib](ml_model_chunk.joblib) — модели.",
        "- [model_manifest.json](model_manifest.json) — хеши и параметры моделей.",
        "- [memory_compare.csv](memory_compare.csv), [memory_scaling.csv](memory_scaling.csv) — измерения.",
        "- [validation_grid.csv](validation_grid.csv), [split_manifest.json](split_manifest.json) — подбор и разделение.",
        "- [config_negative_test.log](config_negative_test.log), [leakage_test.log](leakage_test.log), [reproduce.log](reproduce.log) — проверки.",
        "- [src/lab2/](../../src/lab2) — реализация; [configs/lab2.json](../../configs/lab2.json) — настройки.",
    ]
    (out / "lab2_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
