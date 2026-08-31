#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

DATA_ROOT="${LOCAL_INFERENCE_DATA_ROOT:-${WEB_OSINT_DATA_ROOT:-data}}"
VENV="${LOCAL_INFERENCE_VENV:-${WEB_OSINT_QWEN_INFERENCE_VENV:-$DATA_ROOT/.venv-local-inference}}"
REQUIREMENTS_FILE="${LOCAL_INFERENCE_REQUIREMENTS:-$REPO_ROOT/requirements.txt}"
PADDLEOCR_HOME="${LOCAL_INFERENCE_PADDLEOCR_HOME:-${PADDLEOCR_HOME:-$DATA_ROOT/paddleocr}}"
PADDLEX_CACHE_HOME="${LOCAL_INFERENCE_PADDLE_PDX_CACHE_HOME:-${PADDLE_PDX_CACHE_HOME:-$PADDLEOCR_HOME/paddlex-cache}}"

mkdir -p "$DATA_ROOT" "$PADDLEOCR_HOME" "$PADDLEX_CACHE_HOME"
export PADDLEOCR_HOME
export PADDLE_PDX_CACHE_HOME="$PADDLEX_CACHE_HOME"
export PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT="${PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT:-0}"

UV_BIN="${UV_BIN:-$(command -v uv || echo "$HOME/.local/bin/uv")}"

if [[ ! -x "$VENV/bin/python" ]] || ! "$VENV/bin/python" -c "import sys; assert sys.version_info[:2] == (3, 12)" >/dev/null 2>&1; then
  echo "[$(date -Is)] creating local inference Python 3.12 venv: $VENV"
  rm -rf "$VENV"
  "$UV_BIN" venv --python 3.12 "$VENV"
fi

if [[ -x "$UV_BIN" ]]; then
  echo "[$(date -Is)] installing CPU PyTorch runtime and dependencies via uv"
  "$UV_BIN" pip install --python "$VENV" \
    --index-url https://download.pytorch.org/whl/cpu \
    "torch==2.8.0" "torchvision==0.23.0"
  "$UV_BIN" pip install --python "$VENV" -r "$REQUIREMENTS_FILE"
else
  echo "[$(date -Is)] upgrading pip"
  "$VENV/bin/python" -m pip install -U pip setuptools wheel
  echo "[$(date -Is)] installing CPU PyTorch runtime on data disk"
  "$VENV/bin/python" -m pip install \
    --index-url https://download.pytorch.org/whl/cpu \
    "torch==2.8.0" "torchvision==0.23.0"
  echo "[$(date -Is)] installing local inference dependencies from $REQUIREMENTS_FILE"
  "$VENV/bin/python" -m pip install -r "$REQUIREMENTS_FILE"
fi

echo "[$(date -Is)] local inference venv ready"
"$VENV/bin/python" - <<'PY'
import importlib.metadata as md

for package in ["torch", "transformers", "sentence-transformers", "fastapi", "uvicorn", "paddlepaddle", "paddlex", "paddleocr", "llama-cpp-python", "json-repair"]:
    print(f"{package}={md.version(package)}")

import llama_cpp
import json_repair
import paddleocr
import sentence_transformers
import torch

assert torch.__version__
assert llama_cpp.__file__
assert json_repair.__file__
PY
