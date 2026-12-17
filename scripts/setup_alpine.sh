#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
if [ "$(id -u)" -eq 0 ]; then
    PRIV=""
elif command -v doas >/dev/null 2>&1; then
    PRIV="doas"
elif command -v sudo >/dev/null 2>&1; then
    PRIV="sudo"
else
    echo "Нужен doas/sudo или установка пакетов от root." >&2
    exit 1
fi
$PRIV apk update
$PRIV apk add git github-cli ca-certificates python3 py3-pip py3-numpy py3-pandas py3-matplotlib py3-seaborn py3-pydantic py3-yaml py3-cryptography
python3 -m venv --system-site-packages .venv
. .venv/bin/activate
python -m pip install -r requirements-lab1.txt
python -c 'import pandas, numpy, seaborn, matplotlib, pydantic, mlflow; print("All imports OK; MLflow", mlflow.__version__)'
python -m src.lab1 config
echo "Setup complete. Activate: . .venv/bin/activate"
