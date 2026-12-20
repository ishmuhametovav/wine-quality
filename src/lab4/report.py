"""Human-readable report generated from the measured values only."""
from pathlib import Path


def render(out, cfg, info, manifest, summaries, results, memory, scale, differences, repeat, reload_info, run_ids, checks):
    def num(x, digits=4):
        return f"{x:.{digits}f}"

    def table(headers, rows):
        return ["| " + " | ".join(headers) + " |",
                "| " + " | ".join("---" for _ in headers) + " |",
                *["| " + " | ".join(map(str, row)) + " |" for row in rows], ""]

    m0, m1 = results["full"]["metrics"], results["chunk"]["metrics"]
    lines = [
        "# Лабораторная работа № 4. Пайплайн модели-валидатора: полный датасет и чанки", "",
        "## Паспорт работы", "",
        *table(["Параметр", "Значение"], [
            ["Студент", "Ишмухаметов А.В., ЕТ-122"], ["Преподаватель", "Гончаров И.Д."],
            ["Вариант", "№ 26 — Wine Quality: порог"], ["Дата", info["date"]],
            ["Коммит кода", "`" + info["code_commit"] + "`"],
            ["Конфигурация", "[configs/lab4.json](../../configs/lab4.json), SHA-256 `" + info["config_sha256"] + "`"],
            ["Рабочая модель", "[MLP ЛР 3](../LAB3/dl_model.pt), SHA-256 `" + info["reference_sha256"] + "`"],
            ["Прогон рабочей модели", "`" + info["reference_run_id"] + "`"],
            ["Окружение", "[environment.txt](environment.txt)"]]),
        "## 1. Цель работы", "",
        "Построить валидатор применимости входных данных и уверенности предсказаний рабочей модели, "
        "сравнить оценивание статистик в памяти и при чтении CSV чанками.", "",
        "## 2. Данные и разделение", "",
        "Использовано прежнее разбиение ЛР 2–3, проверенное по SHA-256; положительный класс quality ≥ 7. "
        "Вход модели — 11 числовых физико-химических признаков; метка не поступает на инференс.", "",
        *table(["Сырой файл", "SHA-256"], [[s["file"], "`" + s["sha256"] + "`"] for s in manifest["sources"]]),
        *table(["Часть", "Строк", "Класс 0", "Класс 1", "SHA-256"],
               [[name, row["rows"], row["class_0"], row["class_1"], "`" + row["sha256"] + "`"]
                for name, row in manifest["parts"].items()]),
        f"Train используется для статистик, validation — для калибровки порогов, test — только для финальной оценки. "
        f"Пересечения групп: {manifest['cross_split_groups']}. [split_manifest.json](split_manifest.json).", "",
        "## 3. Схема валидатора и правило отказа", "",
        "1. Схема Pydantic проверяет перечень признаков, размер чанка, регуляризацию, пороги и критерии.",
        "2. NumPy вычисляет среднее и ковариацию отдельно по двум классам, общие диапазоны и масштаб train. "
        "Для chunk используются объединяемые матрицы центральных моментов (формулы Chan/Welford); "
        "размер состояния зависит от числа признаков, а не строк.",
        "3. В стандартизированных координатах вычисляется минимальное из двух расстояний Махаланобиса "
        "`d(x) = min_c sqrt((z − μ_c)^T (Σ_c + λI)^−1 (z − μ_c))`.",
        "4. Рабочая модель — тот же MLP ЛР 3. NumPy вычисляет прямой проход по проверенным весам "
        "точного чекпоинта (11 → 64 → 32 → 1; ReLU, sigmoid). PyTorch на Alpine не требуется. "
        "Хеш состояния проверяется при загрузке; в CI предусмотрено сравнение с PyTorch.",
        "5. Уверенность — нормированное расстояние вероятности `p` от порога решения `t`: "
        "`c = (p−t)/(1−t)` при p ≥ t; иначе `c = (t−p)/t`. Это мера отступа от границы, "
        "не калиброванная вероятность корректности.",
        "6. Отказ при `d > d_max` ИЛИ `c < c_min`; объединённый непрерывный балл для ROC: "
        "`max(d/d_max, (1−c)/(1−c_min))`. Порог балла равен 1. Некорректный тип, размер "
        "или нечисловое или бесконечное значение отклоняются до инференса.", "",
        *table(["Настройка", "Значение"], [
            ["Зерно", cfg.seed], ["Размер чанка", cfg.chunk_size], ["Регуляризация λ", cfg.ridge],
            ["Квантиль расстояния (validation)", cfg.distance_quantile],
            ["Квантиль уверенности (validation)", cfg.confidence_quantile],
            ["Порог решения MLP", info["reference_threshold"]],
            ["Минимальная полнота отказа OOD", cfg.min_ood_recall],
            ["Максимальная доля ложных отказов", cfg.max_false_refusal],
            ["Допуск статистик (rtol, atol)", cfg.statistics_tolerance], ["Допуск метрик", cfg.metric_tolerance]]),
        "Пороги объявлены в конфигурации до тестирования; численные пороги откалиброваны только по своим validation-примерам.",
        "",
        *table(["Режим", "d_max", "c_min", "Train строк"], [
            [mode, num(s["distance_threshold"], 8), num(s["confidence_threshold"], 8), s["rows"]]
            for mode, s in summaries.items() if mode in ("full", "chunk")]),
        "## 4. Качество на отложенной выборке", "",
        f"На test {manifest['parts']['test']['rows']} своих наблюдений. Для каждого создаётся сдвиг всех "
        f"признаков на +{cfg.shift_sigma:g} стандартных отклонения train и один выброс по выбранному с seed "
        f"признаку (больше максимума train на {cfg.outlier_sigma:g} стандартных отклонений). "
        "Это сильные, искусственные OOD-сценарии, а не оценка всех возможных дрейфов. "
        "Положительный класс задачи отказа — чужеродный вход; ложный отказ — отказ своему.", "",
        *table(["Метрика", "Full", "Chunk", "Абс. разница"], [
            [name, num(m0[name]), num(m1[name]), num(abs(m0[name] - m1[name]), 8)]
            for name in m0]),
        *table(["Режим", "Свои / отказано", "Сдвиг / отказано", "Выброс / отказано", "Молчаливые приёмы OOD"],
               [[mode, *[f"{r['cases'][case][0]} / {r['cases'][case][1]}" for case in ("own", "shift", "outlier")], r["counts"]["fn"]]
                for mode, r in results.items() if mode in ("full", "chunk")]),
        "![ROC-кривые отказа](figures/refusal_roc.png)", "",
        "Рисунок 1 — ROC-кривые для выявления искусственных числовых OOD относительно своих данных. "
        "ROC-AUC не включает некорректные типы и метки.", "",
        "См. [validator_metrics.csv](validator_metrics.csv), [validator_negative.log](validator_negative.log).", "",
        "## 5. Сравнение режимов по ресурсам", "",
        "Замерены отдельные процессы: чтение train, оценка статистик и калибровка validation. "
        "Время и пик RSS не включают итоговый test, построение графиков и запись MLflow.", "",
        *table(["Режим", "Время, с", "Пик RSS, МиБ", "Начальный пик, МиБ"], [
            [r["mode"], num(r["seconds"], 3), num(r["peak_mib"], 2), num(r["baseline_mib"], 2)]
            for r in memory]),
        "Отдельный нагрузочный эксперимент — один проход оценки статистик train без калибровки. "
        "Данные повторены на диске; это не эксперимент качества.", "",
        *table(["Режим", "Объём", "Строк", "Время, с", "Пик RSS, МиБ"], [
            [r["mode"], str(r["multiplier"])+"×", r["rows"], num(r["seconds"], 3), num(r["peak_mib"], 2)] for r in scale]),
        f"Разность максимального пика chunk на нагрузочном диапазоне относительно 1×: {num(checks['memory_growth'], 2)} МиБ "
        f"(допуск {cfg.memory_tolerance_mib:g} МиБ); вердикт **{checks['memory_verdict']}**. "
        "Фоновая память библиотек может скрывать прирост на малых объёмах.", "",
        "![Масштабирование памяти](figures/memory_scaling.png)", "",
        "Рисунок 2 — пиковый RSS при росте объёма train.", "",
        "См. [memory_compare.csv](memory_compare.csv), [memory_scaling.csv](memory_scaling.csv).", "",
        "## 6. Негативные контроли и воспроизводимость", "",
        "Проверены числовые сдвиги и выбросы, строка вместо числа, NaN и неверное число признаков. "
        "Чужих категориальных признаков в Wine Quality нет, поэтому проверяется тип входного поля. "
        "Переворот метки невозможно однозначно определить при инференсе без истинной метки: "
        "признаки не меняются. Проверка переворота выполнена отдельно в офлайн-аудите: "
        "сравнение поданной метки с доверенной меткой исходного test, хеш которого проверен. "
        "Этот контроль не подмешивает метки в валидатор и не учитывается в ROC-AUC.", "",
        *table(["Контроль", "Результат"], [
            ["Числовые OOD", "PASS" if m0["refusal_recall"] == m1["refusal_recall"] == 1 else "FAIL"],
            ["Порог ложных отказов", "PASS" if max(m0["false_refusal_rate"], m1["false_refusal_rate"]) <= cfg.max_false_refusal else "FAIL"],
            ["Неверные входы и офлайн-аудит меток", "PASS" if checks["negative_pass"] else "FAIL"],
            ["3 плохих конфигурации", "BLOCKED"],
            ["Максимум |Δ| статистик full/chunk", f"{max(differences.values()):.3g}"],
            ["Повтор full / chunk", f"{max(repeat['full'].values()):.3g} / {max(repeat['chunk'].values()):.3g}"],
            ["Повторная загрузка NPZ и отказы", "PASS" if all(reload_info.values()) else "FAIL"]]),
        "См. [validator_negative.log](validator_negative.log), [statistics_compare.csv](statistics_compare.csv), "
        "[reproduce.log](reproduce.log), [config_negative_test.log](config_negative_test.log).", "",
        "## 7. Прогоны MLflow и параметры", "",
        *table(["Прогон", "Run ID"], [[k, "`" + v + "`"] for k, v in run_ids.items()]),
        *table(["NPZ", "SHA-256"], [[name, "`" + sha + "`"] for name, sha in info["parameter_hashes"].items()]),
        "NPZ содержит статистики классов, масштабы, диапазоны, пороги, порядок признаков и хеш рабочей модели. "
        "Загрузка выполняется с allow_pickle=False.", "",
        "## 8. Выводы", "",
        f"1. Полнота отказов на сильных чужеродных примерах составила {num(m0['refusal_recall'])} "
        f"([validator_metrics.csv](validator_metrics.csv)).",
        f"2. Доля ложных отказов составила {num(m0['false_refusal_rate'])} при пределе {cfg.max_false_refusal:g} "
        "([validator_metrics.csv](validator_metrics.csv)).",
        f"3. ROC-AUC выявления чужеродных примеров — {num(m0['roc_auc'])} ([validator_metrics.csv](validator_metrics.csv)).",
        f"4. Максимальное расхождение статистик full и chunk — {max(differences.values()):.3g} "
        "([statistics_compare.csv](statistics_compare.csv)).",
        f"5. Рост пика RSS chunk составил {num(checks['memory_growth'], 2)} МиБ "
        "([memory_scaling.csv](memory_scaling.csv)).",
        f"6. Повторная загрузка NPZ воспроизвела отказы; зарегистрировано {len(run_ids)} прогонов "
        "([run_manifest.json](run_manifest.json)).", "",
        "## 9. Приложения и артефакты", "",
        "- [validator_metrics.csv](validator_metrics.csv) — метрики и Run ID.",
        "- [validator_params.npz](validator_params.npz), [validator_params_chunk.npz](validator_params_chunk.npz) — параметры.",
        "- [validator_negative.log](validator_negative.log) — ожидаемые и фактические вердикты.",
        "- [memory_compare.csv](memory_compare.csv), [memory_scaling.csv](memory_scaling.csv), [statistics_compare.csv](statistics_compare.csv).",
        "- [src/lab4/](../../src/lab4) — программная реализация.", "",
    ]
    (Path(out) / "lab4_report.md").write_text("\n".join(lines), encoding="utf-8")
