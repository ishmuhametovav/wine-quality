#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
. .venv/bin/activate
git rev-parse --verify HEAD >/dev/null
if ! git diff --quiet || ! git diff --cached --quiet; then
    echo "Сначала закоммить изменения исходного кода, чтобы отчёт ссылался на правильный коммит."
    exit 1
fi
python -m src.lab1 config
python -m src.lab1 download
python -m src.lab1 verify
python scripts/negative_controls.py
python -m src.lab1 run
echo "Готово. Отчёты: reports/LAB1/"
