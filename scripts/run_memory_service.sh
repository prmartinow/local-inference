#!/usr/bin/env bash
# Executables and credentials are supplied by the deployment, never by clients.
set -euo pipefail
release_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
src="$release_dir/src/local_inference"
export PYTHONDONTWRITEBYTECODE=1
if [[ -f "$release_dir/RELEASE" ]]; then
    LOCAL_INFERENCE_RELEASE=$(<"$release_dir/RELEASE")
    export LOCAL_INFERENCE_RELEASE
fi
case "${1:?expected a worker name}" in
    decision)
        export PYTHONPATH="${LOCAL_INFERENCE_DECISION_PACKAGE:?}"
        exec "${LOCAL_INFERENCE_DECISION_PYTHON:?}" "$src/hindsight_models.py"
        ;;
    decision-ready)
        exec "${LOCAL_INFERENCE_DECISION_PYTHON:?}" "$src/hindsight_readiness.py"
        ;;
    embeddings)
        exec "${LOCAL_INFERENCE_API_PYTHON:?}" -m uvicorn --app-dir "$src" nemotron_embeddings:app \
            --host 127.0.0.1 --port "${LOCAL_INFERENCE_EMBEDDINGS_PORT:-18207}" --no-access-log
        ;;
    llama)
        # Verify the selected bytes even when a deployment overrides the file path.
        expected=$(awk '$2 ~ /\/Nemotron-3[.]5-Embed-1B-Q8_0[.]gguf$/ {print $1}' "$release_dir/config/memory-weights.sha256")
        [[ "$expected" =~ ^[[:xdigit:]]{64}$ ]] || { echo "Missing Nemotron digest" >&2; exit 1; }
        printf '%s  %s\n' "$expected" "${LOCAL_INFERENCE_NEMOTRON_GGUF:?}" | sha256sum --check --status || {
            echo "Nemotron GGUF differs from the qualified embedding space" >&2; exit 1;
        }
        exec "${LOCAL_INFERENCE_LLAMA_SERVER:?}" -m "${LOCAL_INFERENCE_NEMOTRON_GGUF:?}" \
            --host 127.0.0.1 --port "${LOCAL_INFERENCE_LLAMA_PORT:-18208}" --metrics \
            --embeddings --pooling mean --n-gpu-layers 0 --threads "${LOCAL_INFERENCE_LLAMA_THREADS:-16}" \
            --threads-batch "${LOCAL_INFERENCE_LLAMA_THREADS:-16}" --parallel "${LOCAL_INFERENCE_LLAMA_SLOTS:-8}" \
            --ctx-size 65536 --batch-size 8192 --ubatch-size 8192 --alias nemotron-3.5-embed-1b-q8_0 \
            --cors-origins "http://127.0.0.1:${LOCAL_INFERENCE_EMBEDDINGS_PORT:-18207}" --no-cors-credentials --log-verbosity 1
        ;;
    relay)
        exec "${LOCAL_INFERENCE_API_PYTHON:?}" "$src/memory_relay.py"
        ;;
    *)
        echo "Unknown memory worker: $1" >&2
        exit 2
        ;;
esac
