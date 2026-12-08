#!/usr/bin/env bash
set -Eeuo pipefail

DATA_ROOT="${LOCAL_INFERENCE_DATA_ROOT:-${WEB_OSINT_DATA_ROOT:-data}}"
MODELS_DIR="${LOCAL_INFERENCE_CANDIDATE_MODELS_DIR:-${WEB_OSINT_MODELS_DIR:-${LOCAL_INFERENCE_MODELS_DIR:-$DATA_ROOT/models}/candidates}}"
HF_VENV="${LOCAL_INFERENCE_HF_VENV:-${WEB_OSINT_HF_VENV:-$DATA_ROOT/.venv-hf}}"
LOG_DIR="${LOCAL_INFERENCE_CANDIDATE_MODEL_LOG_DIR:-${WEB_OSINT_MODEL_LOG_DIR:-$DATA_ROOT/logs/candidate-model-downloads}}"
HF_HOME="${HF_HOME:-$DATA_ROOT/huggingface}"
HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
HF_XET_CACHE="${HF_XET_CACHE:-$HF_HOME/xet}"
HF_TOKEN_FILE="${HF_TOKEN_FILE:-${LOCAL_INFERENCE_HF_TOKEN_FILE:-}}"
MODEL_MANIFEST="${LOCAL_INFERENCE_CANDIDATE_MODEL_MANIFEST:-${WEB_OSINT_CANDIDATE_MODEL_MANIFEST:-}}"
MAX_PARALLEL="${LOCAL_INFERENCE_CANDIDATE_DOWNLOAD_JOBS:-${WEB_OSINT_CANDIDATE_DOWNLOAD_JOBS:-4}}"

if [[ -z "$MODEL_MANIFEST" ]]; then
  # Earlier standalone runs stored the operator's selection in the data root.
  MODEL_MANIFEST="$DATA_ROOT/model-download-manifests/candidate-models.tsv"
  if [[ ! -e "$MODEL_MANIFEST" && ! -L "$MODEL_MANIFEST" ]]; then
    MODEL_MANIFEST="$(dirname -- "${BASH_SOURCE[0]}")/../config/candidate-models.tsv"
  fi
fi
if [[ ! -f "$MODEL_MANIFEST" || ! -r "$MODEL_MANIFEST" || ! -s "$MODEL_MANIFEST" ]]; then
  echo "Expected a readable, nonempty candidate manifest at $MODEL_MANIFEST" >&2
  exit 1
fi
if [[ ! "$MAX_PARALLEL" =~ ^[1-9][0-9]*$ ]]; then
  echo "Candidate download jobs must be a positive integer" >&2
  exit 1
fi

mkdir -p "$MODELS_DIR" "$LOG_DIR/jobs" "$HF_HOME" "$HF_HUB_CACHE" "$HF_XET_CACHE"
LOG_FILE="$LOG_DIR/candidate-model-downloads-$(date -u +%Y%m%dT%H%M%SZ).log"
ln -sfn "${LOG_FILE##*/}" "$LOG_DIR/latest.log"
exec > >(tee -a "$LOG_FILE") 2>&1

export HF_HOME HF_HUB_CACHE HF_XET_CACHE HF_HUB_VERBOSITY="${HF_HUB_VERBOSITY:-info}"
export PIP_DISABLE_PIP_VERSION_CHECK=1

if [[ -z "${HF_TOKEN:-}" && -n "$HF_TOKEN_FILE" && -r "$HF_TOKEN_FILE" ]]; then
  HF_TOKEN="$(
    python3 - "$HF_TOKEN_FILE" <<'PY'
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text(errors="replace")
match = re.search(r"hf_[A-Za-z0-9_-]{10,}", text)
if match:
    print(match.group(0))
PY
  )"
  if [[ -n "$HF_TOKEN" ]]; then
    export HF_TOKEN
    echo "[$(date -Is)] loaded Hugging Face token from $HF_TOKEN_FILE"
  fi
fi

echo "[$(date -Is)] local inference candidate model download service starting"
echo "data_root=$DATA_ROOT"
echo "models_dir=$MODELS_DIR"
echo "model_manifest=$MODEL_MANIFEST"
echo "max_parallel=$MAX_PARALLEL"
echo "hf_venv=$HF_VENV"
echo "hf_home=$HF_HOME"
if [[ -n "${HF_TOKEN:-}" ]]; then
  echo "hf_token_loaded=yes"
else
  echo "hf_token_loaded=no"
fi

if [[ ! -x "$HF_VENV/bin/python" ]]; then
  echo "[$(date -Is)] creating isolated Hugging Face downloader venv"
  python3 -m venv "$HF_VENV"
fi

if "$HF_VENV/bin/python" - <<'PY' >/dev/null 2>&1
import huggingface_hub
import hf_xet
PY
then
  echo "[$(date -Is)] Hugging Face downloader already available in isolated venv"
else
  echo "[$(date -Is)] installing/updating huggingface_hub downloader in isolated venv"
  "$HF_VENV/bin/python" -m pip install -q -U pip "huggingface_hub[hf_xet]"
fi

if [[ -x "$HF_VENV/bin/hf" ]]; then
  HF_CLI=("$HF_VENV/bin/hf" download)
elif [[ -x "$HF_VENV/bin/huggingface-cli" ]]; then
  HF_CLI=("$HF_VENV/bin/huggingface-cli" download)
else
  echo "No Hugging Face download CLI found in $HF_VENV/bin" >&2
  exit 1
fi

download_model() {
  local repo_id="$1"
  local local_subdir="$2"
  local purpose="${3:-candidate model}"
  local target_dir="$MODELS_DIR/$local_subdir"
  local safe_name job_log
  safe_name="$(printf "%s" "$repo_id" | tr '/:' '__')"
  job_log="$LOG_DIR/jobs/${safe_name}.log"
  mkdir -p "$target_dir"
  {
    echo "[$(date -Is)] starting download: $repo_id -> $target_dir"
    echo "purpose=$purpose"
    "${HF_CLI[@]}" "$repo_id" \
      --local-dir "$target_dir"
    echo "[$(date -Is)] finished download command: $repo_id"
  } > >(sed -u "s|^|[$repo_id] |" | tee -a "$job_log") 2>&1
}

declare -A pids=()
failures=0

wait_for_slot() {
  local finished_pid status=0
  wait -n -p finished_pid "${!pids[@]}" 2>/dev/null || status=$?
  if [[ -z "${finished_pid:-}" ]]; then
    # Bash can skip already-finished jobs in wait -n. Their statuses are
    # still available by PID (also used on Bash versions without wait -p).
    for finished_pid in "${!pids[@]}"; do break; done
    status=0
    wait "$finished_pid" || status=$?
  fi
  if (( status != 0 )); then
    echo "Download failed: ${pids[$finished_pid]} (status $status)" >&2
    failures=$((failures + 1))
  fi
  unset 'pids[$finished_pid]'
}

wait_for_remaining() {
  while (( ${#pids[@]} > 0 )); do
    wait_for_slot
  done
}

launch_model() {
  local repo_id="$1"
  local local_subdir="$2"
  local purpose="$3"
  download_model "$repo_id" "$local_subdir" "$purpose" &
  pids[$!]="$repo_id"
}

while IFS=$'\t' read -r repo_id local_subdir purpose || [[ -n "$repo_id" ]]; do
  [[ -n "${repo_id:-}" ]] || continue
  [[ "$repo_id" =~ ^# ]] && continue
  local_subdir="${local_subdir:-$repo_id}"
  purpose="${purpose:-candidate model}"
  if (( ${#pids[@]} >= MAX_PARALLEL )); then
    wait_for_slot
  fi
  echo "[$(date -Is)] queueing parallel download: $repo_id"
  launch_model "$repo_id" "$local_subdir" "$purpose"
done < "$MODEL_MANIFEST"

wait_for_remaining

echo
echo "[$(date -Is)] final candidate model directory sizes"
du -sh "$MODELS_DIR"/* 2>/dev/null || true
if (( failures > 0 )); then
  echo "[$(date -Is)] local inference candidate model download service completed with failures=$failures" >&2
  exit 1
fi
echo "[$(date -Is)] local inference candidate model download service completed"
