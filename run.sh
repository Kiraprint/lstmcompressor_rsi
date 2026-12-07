#!/usr/bin/env bash
# Однострочный запуск: сжатие, распаковка и сверка MD5.
#   bash run.sh                 # data/enwik5
#   bash run.sh data/файл.bin   # произвольный файл
set -euo pipefail
SRC="${1:-data/enwik5}"

command -v uv >/dev/null || { echo "нужен uv: https://docs.astral.sh/uv"; exit 1; }

[ -x .venv/bin/python ] || uv venv --python 3.12 .venv

if ! .venv/bin/python -c "import torch, numpy" 2>/dev/null; then
  # torch под CUDA, с откатом на сборку с PyPI
  uv pip install --python .venv torch --index-url https://download.pytorch.org/whl/cu128 \
    || uv pip install --python .venv torch
  uv pip install --python .venv -r requirements.txt
fi

.venv/bin/python -m codec.cli --config config.json --input "$SRC"
