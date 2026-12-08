FROM ghcr.io/astral-sh/uv:0.11.16@sha256:265d074d08ed8080bc578087ca68a8e94611f9c7be671d40e18b3d3b1ad0dad4 AS uv
FROM python:3.12.13-slim-bookworm@sha256:6e13e65c55e33adf203d77ee371cf8bf5d81bd4902ef07565721f46bf44917af AS base

# Snapshot date pins the OS dependency graph, including compiler inputs.
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    rm /etc/apt/sources.list.d/debian.sources /etc/apt/apt.conf.d/docker-clean \
    && printf '%s\n' \
       'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian/20261207T000000Z/ bookworm main' \
       'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian-security/20261207T000000Z/ bookworm-security main' \
       > /etc/apt/sources.list.d/snapshot.list \
    && apt-get update -o Acquire::Retries=3 \
    && apt-get install -y --no-install-recommends \
       fonts-dejavu-core libgl1 libglib2.0-0 libgomp1 libjemalloc2 util-linux

FROM base AS dependencies
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update -o Acquire::Retries=3 \
    && apt-get install -y --no-install-recommends build-essential cmake ninja-build

COPY --from=uv /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    UV_COMPILE_BYTECODE=1 CMAKE_BUILD_PARALLEL_LEVEL=4 \
    CMAKE_ARGS="-DGGML_NATIVE=OFF"
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    --mount=type=bind,source=container/build.lock,target=/tmp/build.lock \
    --mount=type=bind,source=container/runtime.lock,target=/tmp/runtime.lock \
    uv venv --python /usr/local/bin/python3.12 /opt/inference-venv \
    && uv pip install --python /opt/inference-venv/bin/python --require-hashes -r /tmp/build.lock \
    && uv pip install --python /opt/inference-venv/bin/python --require-hashes \
       --no-build-isolation -r /tmp/runtime.lock \
    && uv pip uninstall --python /opt/inference-venv/bin/python scikit-build-core pathspec \
    && uv pip check --python /opt/inference-venv/bin/python

# Preserve the wheel's default paths while keeping its bundled weights on the
# same read-only runtime mount as the other model files.
RUN --mount=type=bind,source=container/ddddocr.sha256,target=/tmp/ddddocr.sha256 \
    cd /opt/inference-venv/lib/python3.12/site-packages/ddddocr \
    && sha256sum -c /tmp/ddddocr.sha256 \
    && for asset in common.onnx common_det.onnx common_old.onnx; do \
         ln -sf "/data/models/ddddocr/$asset" "$asset" || exit; \
       done

FROM base AS runtime
ARG VCS_REF
LABEL org.opencontainers.image.source="https://github.com/prmartinow/local-inference" \
      org.opencontainers.image.revision="${VCS_REF}"
ENV LOCAL_INFERENCE_VENV=/opt/inference-venv \
    PATH=/opt/inference-venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY --from=dependencies /opt/inference-venv /opt/inference-venv
COPY scripts/run_inference_service.sh scripts/run_with_cpu_thread_guard.sh scripts/
COPY src/local_inference/ src/local_inference/
RUN printf '%s' "$VCS_REF" | grep -Eq '^[0-9a-f]{40}$' \
    && printf '%s\n' "$VCS_REF" > RELEASE \
    && mkdir -p /data/models /data/cache /data/state /data/tmp \
    && groupadd --gid 10001 inference \
    && useradd --uid 10001 --gid 10001 --home-dir /data/state inference

USER 10001:10001
EXPOSE 18200
ENTRYPOINT ["/app/scripts/run_inference_service.sh"]
