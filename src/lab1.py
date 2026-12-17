"""Variant 26: verified download, EDA and reproducibility."""
import argparse
import hashlib
import io
import json
import platform
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
SOURCE = json.loads((ROOT / "configs/wine_source.json").read_text())
FEATURES = [
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
    "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
    "pH", "sulphates", "alcohol",
]


class Lab1Config(BaseModel):
    """Validated parameters used throughout the first laboratory."""
    model_config = ConfigDict(extra="forbid")
    variant: int = Field(ge=26, le=26)
    quality_threshold: int = Field(ge=4, le=8)
    seed: int = Field(ge=0)
    raw_dir: str
    report_dir: str
    tracking_dir: str
    expected_rows: dict[str, int]

    def path(self, key):
        """Resolve file paths relative to the repository."""
        target = (ROOT / getattr(self, key)).resolve()
        if not target.is_relative_to(ROOT):
            raise ValueError(f"{key} outside repository")
        return target


def load_config():
    return Lab1Config.model_validate_json(
        (ROOT / "configs/lab1.json").read_text(encoding="utf-8")
    )


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    return sha256(path.read_bytes())


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def verify_raw(raw_dir):
    """Compare every original CSV with the pinned SHA-256 and byte size."""
    verified = []
    for item in SOURCE["files"]:
        path = raw_dir / item["name"]
        actual_hash = file_sha(path)
        actual_size = path.stat().st_size
        if actual_hash != item["sha256"] or actual_size != item["size"]:
            raise ValueError(f"НЕ СОВПАДАЕТ: {path.name}; SHA-256={actual_hash}; bytes={actual_size}")
        verified.append({"path": "data/raw/" + path.name, "sha256": actual_hash,
                         "size_bytes": actual_size, "verdict": "совпадает"})
    return verified


def download(cfg):
    raw = cfg.path("raw_dir")
    raw.mkdir(parents=True, exist_ok=True)
    if all((raw / x["name"]).exists() for x in SOURCE["files"]):
        verify_raw(raw)
        print("Already downloaded; all SHA-256 match.")
        return
    req = urllib.request.Request(SOURCE["download"], headers={"User-Agent": "WineQuality-Lab1/1.0"})
    with urllib.request.urlopen(req, timeout=90) as response:
        archive = response.read()
    with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
        with tempfile.TemporaryDirectory(dir=raw) as temp:
            temp = Path(temp)
            for item in SOURCE["files"]:
                (temp / item["name"]).write_bytes(zipped.read(item["name"]))
            verify_raw(temp)
            for item in SOURCE["files"]:
                # Only verified files are installed.
                shutil.move(str(temp / item["name"]), raw / item["name"])
    print("Download successful; SHA-256 match pinned UCI reference.")


def load_data(cfg):
    import pandas as pd

    raw = cfg.path("raw_dir")
    verify_raw(raw)
    frames = []
    for kind in ("red", "white"):
        frame = pd.read_csv(raw / f"winequality-{kind}.csv", sep=";")
        if list(frame.columns) != FEATURES + ["quality"]:
            raise ValueError(f"Unexpected CSV schema: {kind}")
        if len(frame) != cfg.expected_rows[kind]:
            raise ValueError(f"Unexpected row count: {kind}")
        frame["wine_type"] = kind
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data["target"] = (data["quality"] >= cfg.quality_threshold).astype(int)
    return data


def eda(cfg, output):
    """Create deterministic numeric summaries and interpretable figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns

    output.mkdir(parents=True, exist_ok=True)
    data = load_data(cfg)
    n = len(data)
    pos = int(data["target"].sum())
    missing = int(data[FEATURES + ["quality"]].isna().sum().sum())
    duplicates = int(data.duplicated(subset=FEATURES + ["quality", "wine_type"]).sum())
    invalid = int((data[FEATURES] < 0).sum().sum()
                  + (~data["quality"].between(0, 10)).sum())
    quality_counts = data["quality"].value_counts().sort_index()
    stats = []

    def record(section, field, metric, value):
        stats.append({"section": section, "field": field, "metric": metric, "value": value})

    for key, value in {
        "rows": n, "raw_columns": len(FEATURES) + 1, "input_features": len(FEATURES),
        "missing_cells": missing, "duplicates_beyond_first": duplicates,
        "invalid_range_cells": invalid,
    }.items():
        record("dataset", "all", key, value)
    for kind, count in data["wine_type"].value_counts().sort_index().items():
        record("wine_type", kind, "count", int(count))
    for q, count in quality_counts.items():
        record("quality", str(q), "count", int(count))
        record("quality", str(q), "share", count / n)
    for label in (0, 1):
        count = int((data["target"] == label).sum())
        record("class", str(label), "count", count)
        record("class", str(label), "share", count / n)
    for t in range(5, 9):
        count = int((data["quality"] >= t).sum())
        record("threshold", str(t), "positive_count", count)
        record("threshold", str(t), "positive_share", count / n)
    outliers = {}
    for feature in FEATURES + ["quality"]:
        col = data[feature]
        q1, q3 = col.quantile([0.25, 0.75])
        iqr = q3 - q1
        outliers[feature] = int(((col < q1 - 1.5 * iqr) | (col > q3 + 1.5 * iqr)).sum())
        record("feature", feature, "dtype", str(col.dtype))
        for metric, value in {
            "count": col.count(), "missing": col.isna().sum(), "min": col.min(),
            "max": col.max(), "mean": col.mean(), "std": col.std(),
            "median": col.median(), "q1": q1, "q3": q3,
            "iqr_outliers": outliers[feature],
        }.items():
            record("feature", feature, metric, value)
    corr = data[FEATURES + ["quality", "target"]].corr()
    for feature in corr.columns:
        for other in corr.columns:
            record("correlation", f"{feature} / {other}", "pearson_r", corr.loc[feature, other])
    pd.DataFrame(stats).to_csv(output / "eda_stats.csv", index=False, float_format="%.10g")
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9, 5))
    values = quality_counts.index.to_numpy()
    colors = ["#386fa4" if value < cfg.quality_threshold else "#cb7823" for value in values]
    bars = ax.bar(values, quality_counts.to_numpy(), color=colors)
    ax.bar_label(bars, padding=3)
    ax.axvline(cfg.quality_threshold - 0.5, color="#9d2525", linestyle="--",
               label=f"Threshold: quality >= {cfg.quality_threshold}")
    ax.set(xlabel="Quality score", ylabel="Number of wines",
           title=f"Wine Quality: N={n}, positive={pos} ({pos / n:.1%})")
    ax.legend()
    ax.set_ylim(0, float(quality_counts.max()) * 1.13)
    fig.tight_layout()
    fig.savefig(output / "quality_threshold.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    thresholds = np.arange(5, 9)
    shares = [(data["quality"] >= t).mean() * 100 for t in thresholds]
    ax.plot(thresholds, shares, marker="o", color="#386fa4")
    for t, share in zip(thresholds, shares):
        ax.annotate(f"{share:.1f}%", (t, share), xytext=(0, 9),
                    textcoords="offset points", ha="center")
    ax.set(xlabel="Quality threshold", ylabel="Positive class (%)", xticks=thresholds,
           ylim=(0, 105), title=f"Effect of threshold on class balance (N={n})")
    ax.axvline(cfg.quality_threshold, color="#9d2525", linestyle="--")
    fig.tight_layout()
    fig.savefig(output / "threshold_sensitivity.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(3, 4, figsize=(14, 9))
    for i, (feature, ax) in enumerate(zip(FEATURES, axes.flat)):
        sns.histplot(data=data, x=feature, hue="wine_type", bins=30, ax=ax,
                     legend=(i == 0), element="step")
        ax.set_ylabel("Count")
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0.05, 0.65, "red: {}\nwhite: {}\nN = {}".format(
        cfg.expected_rows["red"], cfg.expected_rows["white"], n), fontsize=14)
    fig.suptitle("Distributions of physicochemical features", fontsize=15)
    fig.tight_layout()
    fig.savefig(output / "feature_distributions.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, ax=ax, cmap="vlag", center=0, vmin=-1, vmax=1,
                annot=True, fmt=".2f", annot_kws={"size": 7})
    ax.set_title(f"Pearson correlation (N={n})")
    fig.tight_layout()
    fig.savefig(output / "correlation_heatmap.png", dpi=140)
    plt.close(fig)
    strongest = corr.loc[FEATURES, "quality"].abs().idxmax()
    outlier_feature = max(FEATURES, key=lambda col: outliers[col])
    return {
        "rows": n, "positive": pos, "negative": n - pos, "positive_share": pos / n,
        "missing": missing, "duplicates": duplicates, "invalid": invalid,
        "strongest": strongest, "correlation": float(corr.loc[strongest, "quality"]),
        "outlier_feature": outlier_feature, "outliers": outliers[outlier_feature],
        "red": cfg.expected_rows["red"], "white": cfg.expected_rows["white"],
        "quality_counts": {str(q): int(count) for q, count in quality_counts.items()},
        "threshold_counts": {str(t): int((data["quality"] >= t).sum()) for t in range(5, 9)},
        "fields": [
            {"name": f, "type": str(data[f].dtype), "min": float(data[f].min()),
             "max": float(data[f].max()), "missing": int(data[f].isna().sum()),
             "iqr": outliers[f]}
            for f in FEATURES + ["quality"]
        ],
    }


def run_eda(cfg, output, label, code_hash):
    import mlflow

    mlflow.set_tracking_uri(cfg.path("tracking_dir").as_uri())
    mlflow.set_experiment("wine_quality_lab1")
    with mlflow.start_run(run_name=label) as run:
        mlflow.log_params({"variant": cfg.variant, "seed": cfg.seed,
                           "quality_threshold": cfg.quality_threshold,
                           "code_commit": code_hash})
        for item in SOURCE["files"]:
            mlflow.log_param(item["name"] + "_sha256", item["sha256"])
        summary = eda(cfg, output)
        for key in ("rows", "positive", "negative", "positive_share", "missing",
                    "duplicates", "invalid", "correlation", "outliers"):
            mlflow.log_metric(key, summary[key])
        for path in sorted(output.glob("*.png")) + [output / "eda_stats.csv"]:
            mlflow.log_artifact(str(path))
        run_id = run.info.run_id
    return summary, run_id


def hash_negative(cfg, out):
    with tempfile.TemporaryDirectory() as tmp:
        test_dir = Path(tmp)
        for item in SOURCE["files"]:
            shutil.copy(cfg.path("raw_dir") / item["name"], test_dir)
        victim = test_dir / SOURCE["files"][0]["name"]
        victim.write_bytes(victim.read_bytes() + b"\n")
        try:
            verify_raw(test_dir)
        except ValueError as error:
            (out / "hash_negative.log").write_text(
                f"EXPECTED BLOCK: {error}\nOriginal data unchanged.\n", encoding="utf-8")
            return
        raise RuntimeError("Hash negative control was not detected")


def make_report(cfg, out, summary, first, second, digest, code_hash):
    t = cfg.quality_threshold
    s = summary
    n = s["rows"]
    hashes = verify_raw(cfg.path("raw_dir"))
    lines = [
        "# ЛР 1. Git-окружение, прекоммитные проверки и EDA",
        "",
        f"Вариант: № {cfg.variant} — Wine Quality: порог.",
        f"Автор: Ишмухаметов А.В., ЕТ-122. Дата: {date.today().isoformat()}.",
        f"Коммит кода: `{code_hash}`.",
        f"MLflow: основной прогон `{first}`, повтор `{second}`.",
        "",
        "## Паспорт данных",
        "Источник: [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality). "
        "Cortez et al., 2009, DOI: 10.24432/C56S3T, лицензия CC BY 4.0.",
        "SHA-256 рассчитаны заранее по оригинальному архиву UCI, а не опубликованы отдельно UCI. "
        "Скрипт проверяет совпадение с эталонами configs/wine_source.json.",
        "",
        "| Файл | Байт | SHA-256 | Вердикт |",
        "|---|---:|---|---|",
    ]
    for row in hashes:
        lines.append(f"| {row['path']} | {row['size_bytes']} | `{row['sha256']}` | {row['verdict']} |")
    lines.extend([
        "",
        f"Сырые данные: {n} строк, {len(FEATURES) + 1} столбцов; красное вино — {s['red']}, "
        f"белое — {s['white']}. Входы — {len(FEATURES)} физико-химических признаков; quality — "
        f"исходная оценка, целевая метка target = 1 при quality ≥ {t}, иначе 0. "
        "wine_type используется в EDA как метаданные источника. "
        "quality и target не включаются в признаки будущей модели.",
        "",
        f"План: групповое разбиение train/validation/test в пропорции 70/15/15 с seed={cfg.seed}, "
        "группы по совпадающим входным признакам, стратификация по целевой метке насколько возможно. "
        "Подбор порога вероятности и параметров только на validation; test — только финальная проверка. "
        "Разбиение ещё не выполнено в ЛР 1.",
        "",
        "## Разведочный анализ",
        f"Все числа и рисунки ниже получены скриптом `python -m src.lab1 run`, "
        f"сводки — eda_stats.csv, MLflow `{first}`.",
        "",
        "| Показатель | Значение |",
        "|---|---:|",
        f"| Пропуски (ячейки) | {s['missing']} |",
        f"| Полные дубликаты сверх первого | {s['duplicates']} |",
        f"| Нарушения базовых диапазонов (отрицательное значение признака или quality вне 0–10) | {s['invalid']} |",
        f"| Класс 0 | {s['negative']} ({s['negative']/n:.2%}) |",
        f"| Класс 1 | {s['positive']} ({s['positive_share']:.2%}) |",
        "",
        "| Поле | Тип | Минимум | Максимум | Пропуски | Выбросы IQR |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for row in s["fields"]:
        lines.append(f"| {row['name']} | {row['type']} | {row['min']:g} | {row['max']:g} | {row['missing']} | {row['iqr']} |")
    lines.extend([
        "",
        "Выбросы определены по границам Q1 − 1.5×IQR и Q3 + 1.5×IQR; "
        "это статистические кандидаты, а не доказанные ошибки. Данные не удалялись.",
        "",
        "![Распределение качества](quality_threshold.png)",
        f"Рисунок 1 — при пороге {t} положительный класс: {s['positive']}/{n} ({s['positive_share']:.2%}).",
        "",
        "![Чувствительность к порогу](threshold_sensitivity.png)",
        "Рисунок 2 — число положительных записей по порогам: " +
        "; ".join(f"≥{k}: {v} ({v/n:.2%})" for k, v in s["threshold_counts"].items()) + ".",
        "",
        "![Распределения признаков](feature_distributions.png)",
        f"Рисунок 3 — распределения {len(FEATURES)} признаков по типам вина (N={n}).",
        "",
        "![Корреляции](correlation_heatmap.png)",
        f"Рисунок 4 — максимальная абсолютная корреляция признака с quality: "
        f"{s['strongest']}, r={s['correlation']:.4f}.",
        "",
        "## Проверки и воспроизводимость",
        "- Конфигурация: configs/lab1.json (Pydantic).",
        "- Три отрицательных коммита: precommit_config.yaml и precommit_block.log.",
        "- Подмена копии сырых данных: hash_negative.log; ожидаемый отказ подтверждён.",
        f"- Повтор EDA: eda_stats.csv побайтово совпадает; SHA-256 `{digest}`.",
        "- Хеши и объёмы: hash_manifest.json; окружение: environment.txt.",
        "- Защита main, PR, CI, ревью: проверяются на GitHub; статус не заявляется до фактической проверки.",
        "",
        "## Выводы",
        f"1. Проанализированы {n} записей, обе части UCI объединены без удаления строк.",
        f"2. Положительный класс при пороге {t} составляет {s['positive_share']:.2%}; "
        "необходимы метрики, учитывающие дисбаланс.",
        f"3. Обнаружено {s['missing']} пропущенных ячеек.",
        f"4. Найдено {s['duplicates']} полных дубликатов сверх первого; "
        "разбиение должно предотвращать утечки между частями.",
        f"5. Корреляция {s['strongest']} с quality равна {s['correlation']:.4f}; "
        "корреляция не доказывает причинность.",
        "",
        "Числа выводов: eda_stats.csv и основной MLflow-прогон, указанный в шапке.",
    ])
    (out / "lab1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_all(cfg):
    out = cfg.path("report_dir")
    out.mkdir(parents=True, exist_ok=True)
    verified = verify_raw(cfg.path("raw_dir"))
    save_json(out / "hash_manifest.json", {"source": SOURCE["source"], "algorithm": "SHA-256",
              "checksum_origin": SOURCE["checksum_origin"], "files": verified})
    hash_negative(cfg, out)
    code_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    summary, first = run_eda(cfg, out, "eda_primary", code_hash)
    digest = file_sha(out / "eda_stats.csv")
    with tempfile.TemporaryDirectory() as tmp:
        summary2, second = run_eda(cfg, Path(tmp), "eda_repeat", code_hash)
        digest2 = file_sha(Path(tmp) / "eda_stats.csv")
    matched = digest == digest2 and summary == summary2
    (out / "reproduce.log").write_text(
        f"primary={first}\nrepeat={second}\nsha256_primary={digest}\n"
        f"sha256_repeat={digest2}\nmatch={matched}\n", encoding="utf-8")
    if not matched:
        raise RuntimeError("Repeated EDA differs")
    import importlib.metadata as metadata
    versions = [f"{pkg}=={metadata.version(pkg)}" for pkg in (
        "pandas", "numpy", "matplotlib", "seaborn", "pydantic", "mlflow-skinny", "pre-commit")]
    (out / "environment.txt").write_text(
        f"Python {platform.python_version()}\n{platform.platform()}\n" + "\n".join(versions) + "\n",
        encoding="utf-8")
    make_report(cfg, out, summary, first, second, digest, code_hash)
    import mlflow
    with mlflow.start_run(run_id=first):
        for name in ("lab1_report.md", "hash_manifest.json", "hash_negative.log",
                     "reproduce.log", "environment.txt", "precommit_block.log",
                     "precommit_config.yaml"):
            path = out / name
            if path.exists():
                mlflow.log_artifact(str(path))
    print(f"Rows={summary['rows']}; class 1={summary['positive']}; class 0={summary['negative']}")
    print(f"MLflow primary={first}; repeat={second}; EDA repeat match={matched}")
    print(f"Report: {out / 'lab1_report.md'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["config", "download", "verify", "run"])
    args = parser.parse_args()
    cfg = load_config()
    if args.command == "config":
        for name in ("raw_dir", "report_dir", "tracking_dir"):
            cfg.path(name)
        print("LAB1 config valid")
    elif args.command == "download":
        download(cfg)
    elif args.command == "verify":
        print(json.dumps(verify_raw(cfg.path("raw_dir")), ensure_ascii=False, indent=2))
    else:
        run_all(cfg)


if __name__ == "__main__":
    main()
