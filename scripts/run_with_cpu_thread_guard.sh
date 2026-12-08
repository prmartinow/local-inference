#!/usr/bin/env bash
set -Eeuo pipefail

uint_or_default() {
  if [[ "$1" =~ ^0*([1-9][0-9]*|0)$ ]]; then
    echo "${BASH_REMATCH[1]}"
  else
    echo "$2"
  fi
}

allowed_cpus=()
if [[ -r /proc/self/status ]]; then
  # Read the inherited mask, including systemd CPUAffinity and container cpusets.
  allowed_list=$(awk '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)
  IFS=, read -ra ranges <<< "$allowed_list"
  for range in "${ranges[@]}"; do
    for ((cpu=${range%-*}; cpu<=${range#*-}; cpu++)); do
      allowed_cpus+=("$cpu")
    done
  done
fi

detected_total=$(uint_or_default "${LOCAL_INFERENCE_CPU_TOTAL_THREADS:-${WEB_OSINT_CPU_TOTAL_THREADS:-}}" 0)
if ((detected_total < 1)); then
  detected_total=${#allowed_cpus[@]}
  if ((detected_total == 0)); then
    detected_total="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)"
  fi
fi
if ((detected_total < 1)); then
  detected_total=1
fi
if ((${#allowed_cpus[@]} > 0 && detected_total > ${#allowed_cpus[@]})); then
  detected_total=${#allowed_cpus[@]}
fi

reserved=$(uint_or_default "${LOCAL_INFERENCE_CPU_RESERVED_THREADS:-${WEB_OSINT_CPU_RESERVED_THREADS:-}}" 2)
if [[ "$reserved" -ge "$detected_total" ]]; then
  reserved=$((detected_total > 1 ? detected_total - 1 : 0))
fi

effective=$((detected_total - reserved))
if [[ "$effective" -lt 1 ]]; then
  effective=1
fi

# Hard-coded, permanent rule: 8 cores / 16 threads max per model for optimal 8-channel memory bus saturation
MODEL_THREAD_CEILING=16
thread_limit=$((effective < MODEL_THREAD_CEILING ? effective : MODEL_THREAD_CEILING))

affinity_enabled="${LOCAL_INFERENCE_CPU_GUARD_AFFINITY:-${WEB_OSINT_CPU_GUARD_AFFINITY:-1}}"
affinity_range=""
if [[ "$affinity_enabled" =~ ^(1|true|yes|on)$ ]] && command -v taskset >/dev/null 2>&1; then
  declare -A seen_cores=()
  pinned=()
  for cpu in "${allowed_cpus[@]}"; do
    # Siblings share a list even when the allowed IDs are sparse or on another socket.
    topology="/sys/devices/system/cpu/cpu$cpu/topology/thread_siblings_list"
    siblings=$cpu
    if [[ -r "$topology" ]]; then
      read -r siblings < "$topology" || siblings=$cpu
    fi
    if [[ -z "${seen_cores[$siblings]:-}" ]]; then
      seen_cores[$siblings]=1
      pinned+=("$cpu")
      if ((${#pinned[@]} == effective)); then break; fi
    fi
  done
  if ((${#pinned[@]})); then
    affinity_range=$(IFS=,; echo "${pinned[*]}")
    if ((${#pinned[@]} < thread_limit)); then thread_limit=${#pinned[@]}; fi
  fi
fi

clamp_thread_var() {
  local name="$1"
  local raw
  raw=$(uint_or_default "${!name:-${2:-}}" "$MODEL_THREAD_CEILING")

  if ((raw < 1)); then
    raw="$MODEL_THREAD_CEILING"
  fi
  if [[ "$raw" -gt "$thread_limit" ]]; then
    raw="$thread_limit"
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

clamp_thread_var INFERENCE_TORCH_THREADS "${QWEN_INFERENCE_TORCH_THREADS:-}"
export QWEN_INFERENCE_TORCH_THREADS="$INFERENCE_TORCH_THREADS"
clamp_thread_var OMP_NUM_THREADS
clamp_thread_var MKL_NUM_THREADS
clamp_thread_var OPENBLAS_NUM_THREADS
clamp_thread_var NUMEXPR_NUM_THREADS
clamp_thread_var BLIS_NUM_THREADS
clamp_thread_var VECLIB_MAXIMUM_THREADS
clamp_thread_var PADDLE_NUM_THREADS
clamp_thread_var RAYON_NUM_THREADS
clamp_thread_var LOCAL_INFERENCE_GGUF_THREADS "${QWEN_INFERENCE_GGUF_THREADS:-}"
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

echo "[local-inference-cpu-guard] total=$LOCAL_INFERENCE_CPU_TOTAL_THREADS reserved=$LOCAL_INFERENCE_CPU_RESERVED_THREADS effective=$LOCAL_INFERENCE_CPU_EFFECTIVE_THREADS affinity=${affinity_range:-none} torch=$INFERENCE_TORCH_THREADS omp=$OMP_NUM_THREADS mkl=$MKL_NUM_THREADS openblas=$OPENBLAS_NUM_THREADS paddle=$PADDLE_NUM_THREADS jemalloc=${LD_PRELOAD:-none} arena_max=$MALLOC_ARENA_MAX" >&2

if [[ -n "$affinity_range" ]]; then
  exec taskset -c "$affinity_range" "$@"
fi

exec "$@"
