#!/usr/bin/env bash
set -Eeuo pipefail

is_uint() {
  [[ "${1:-}" =~ ^[0-9]+$ ]]
}

detected_total="${LOCAL_INFERENCE_CPU_TOTAL_THREADS:-${WEB_OSINT_CPU_TOTAL_THREADS:-}}"
if ! is_uint "$detected_total" || [[ "$detected_total" -lt 1 ]]; then
  detected_total="$(nproc --all 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || nproc 2>/dev/null || echo 1)"
fi
if ! is_uint "$detected_total" || [[ "$detected_total" -lt 1 ]]; then
  detected_total=1
fi

reserved="${LOCAL_INFERENCE_CPU_RESERVED_THREADS:-${WEB_OSINT_CPU_RESERVED_THREADS:-2}}"
if ! is_uint "$reserved"; then
  reserved=2
fi
if [[ "$reserved" -ge "$detected_total" ]]; then
  reserved=$((detected_total > 1 ? detected_total - 1 : 0))
fi

effective=$((detected_total - reserved))
if [[ "$effective" -lt 1 ]]; then
  effective=1
fi

# Hard-coded, permanent rule: 8 cores / 16 threads max per model for optimal 8-channel memory bus saturation
MODEL_THREAD_CEILING=16

clamp_thread_var() {
  local name="$1"
  local fallback="$2"
  local raw="${!name:-$fallback}"

  if ! is_uint "$raw" || [[ "$raw" -lt 1 ]]; then
    raw="$fallback"
  fi
  # Enforce hard ceiling of 16 threads max per model
  if [[ "$raw" -gt "$MODEL_THREAD_CEILING" ]]; then
    raw="$MODEL_THREAD_CEILING"
  fi
  if [[ "$raw" -gt "$effective" ]]; then
    raw="$effective"
  fi
  export "$name=$raw"
}

export LOCAL_INFERENCE_CPU_TOTAL_THREADS="$detected_total"
export LOCAL_INFERENCE_CPU_RESERVED_THREADS="$reserved"
export LOCAL_INFERENCE_CPU_EFFECTIVE_THREADS="$effective"
# Compatibility for clients that still read the older Web OSINT names during migration.
export WEB_OSINT_CPU_TOTAL_THREADS="$detected_total"
export WEB_OSINT_CPU_RESERVED_THREADS="$reserved"
export WEB_OSINT_CPU_EFFECTIVE_THREADS="$effective"

clamp_thread_var INFERENCE_TORCH_THREADS "${INFERENCE_TORCH_THREADS:-${QWEN_INFERENCE_TORCH_THREADS:-16}}"
export QWEN_INFERENCE_TORCH_THREADS="$INFERENCE_TORCH_THREADS"
clamp_thread_var OMP_NUM_THREADS "${OMP_NUM_THREADS:-16}"
clamp_thread_var MKL_NUM_THREADS "${MKL_NUM_THREADS:-16}"
clamp_thread_var OPENBLAS_NUM_THREADS "${OPENBLAS_NUM_THREADS:-16}"
clamp_thread_var NUMEXPR_NUM_THREADS "${NUMEXPR_NUM_THREADS:-16}"
clamp_thread_var BLIS_NUM_THREADS "${BLIS_NUM_THREADS:-16}"
clamp_thread_var VECLIB_MAXIMUM_THREADS "${VECLIB_MAXIMUM_THREADS:-16}"
clamp_thread_var PADDLE_NUM_THREADS "${PADDLE_NUM_THREADS:-16}"
clamp_thread_var RAYON_NUM_THREADS "${RAYON_NUM_THREADS:-16}"
clamp_thread_var LOCAL_INFERENCE_GGUF_THREADS "${LOCAL_INFERENCE_GGUF_THREADS:-16}"
export QWEN_INFERENCE_GGUF_THREADS="$LOCAL_INFERENCE_GGUF_THREADS"

# Memory allocator guards: restrict glibc arenas and enable aggressive trim to prevent multi-threaded memory bloat
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-131072}"

# Preload jemalloc if present to eliminate heap fragmentation and multi-arena retention
use_jemalloc="${LOCAL_INFERENCE_USE_JEMALLOC:-1}"
if [[ "$use_jemalloc" =~ ^(1|true|yes|on)$ ]] && [[ -z "${LD_PRELOAD:-}" ]]; then
  for jepath in /usr/lib/x86_64-linux-gnu/libjemalloc.so.2 /usr/lib/x86_64-linux-gnu/libjemalloc.so /usr/lib/libjemalloc.so.2; do
    if [[ -f "$jepath" ]]; then
      export LD_PRELOAD="$jepath"
      export MALLOC_CONF="${MALLOC_CONF:-background_thread:true,dirty_decay_ms:10000,muzzy_decay_ms:10000}"
      break
    fi
  done
fi

affinity_enabled="${LOCAL_INFERENCE_CPU_GUARD_AFFINITY:-${WEB_OSINT_CPU_GUARD_AFFINITY:-1}}"
affinity_range=""
if [[ "$affinity_enabled" =~ ^(1|true|yes|on)$ ]] && command -v taskset >/dev/null 2>&1; then
  # On SMT systems (e.g. 48 threads on 24 physical cores), pin strictly to physical cores to avoid SMT cache/ALU contention
  physical_cores=$(lscpu -p=CORE 2>/dev/null | grep -v '^#' | sort -u | wc -l || echo 24)
  if [[ "$physical_cores" -ge 1 && "$physical_cores" -lt "$detected_total" ]]; then
    affinity_range="0-$((physical_cores - 1))"
  elif [[ "$effective" -eq 1 ]]; then
    affinity_range="0"
  else
    affinity_range="0-$((effective - 1))"
  fi
fi

echo "[local-inference-cpu-guard] total=$LOCAL_INFERENCE_CPU_TOTAL_THREADS reserved=$LOCAL_INFERENCE_CPU_RESERVED_THREADS effective=$LOCAL_INFERENCE_CPU_EFFECTIVE_THREADS affinity=${affinity_range:-none} torch=$INFERENCE_TORCH_THREADS omp=$OMP_NUM_THREADS mkl=$MKL_NUM_THREADS openblas=$OPENBLAS_NUM_THREADS paddle=$PADDLE_NUM_THREADS jemalloc=${LD_PRELOAD:-none} arena_max=$MALLOC_ARENA_MAX" >&2

if [[ -n "$affinity_range" ]]; then
  exec taskset -c "$affinity_range" "$@"
fi

exec "$@"
