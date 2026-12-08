# Local Inference

`local-inference` is a shared local model API for CPU-hosted inference on an RPC-style node. It is intentionally separate from application services such as repo-analysis, Web OSINT workers, dashboards, and batch jobs.

## Model Set

| Role | Default model | Default directory |
| --- | --- | --- |
| Text embeddings | `Qwen/Qwen3-Embedding-8B` | `models/Qwen3-Embedding-8B` |
| Reranking | `Qwen/Qwen3-Reranker-8B` | `models/Qwen3-Reranker-8B` |
| VL embeddings | `Qwen/Qwen3-VL-Embedding-8B` | `models/Qwen3-VL-Embedding-8B` |
| Generative chat (systemd default) | `Qwen/Qwen3-VL-8B-Instruct` | `models/Qwen3-VL-8B-Instruct` |
| reCAPTCHA tile classifier | `DannyLuna/recaptcha-classification-57k` | `models/recaptcha-yolov8n/recaptcha_classification_57k.onnx` |
| OCR / slider gap | `ddddocr` bundled ONNX | Python wheel cache |
| Media/document OCR | PaddleOCR 3.7 / PaddleX 3.7 / PaddlePaddle 3.3 | `paddleocr/` cache under `LOCAL_INFERENCE_DATA_ROOT` |

The chat and warmup routes use `VL_GENERATIVE_MODEL_DIR` or its legacy alias
`QWEN_VL_GENERATIVE_MODEL_DIR` for the configured chat model. Running the API
directly without either setting defaults to `models/Qwen3-VL-4B-Instruct-GGUF`.
An explicit `Qwen3-VL-4B-Instruct-GGUF` or `Qwen3-VL-8B-Instruct` selector
uses the corresponding installed checkpoint. An unknown chat selector returns
HTTP 400, and a known selector whose model path is absent returns HTTP 503.
For GGUF image input, supply a local `image_path` and install the matching
`mmproj*.gguf` alongside the weights. Text requests only need the model weights.

`LOCAL_INFERENCE_DATA_ROOT` defaults to `data` when running directly from the
repo. The systemd unit defaults to `%h/.local/share/local-inference`.

For RPC deployments, use `/mnt/data/local-inference` as the target data root and
`/mnt/data/local-inference/models` as the target model root. During migration,
the older live Web OSINT service may still report model paths under
`/mnt/data/web-osint-platform/models`; treat `/healthz` as authoritative before
moving, deleting, or assuming a model root. `ddddocr` is intentionally listed as
Python wheel cache because it does not use a separate model directory.

The helper model lanes have their own runtime dependencies in the service venv:
`ultralytics`, `onnxruntime`, and `opencv-python-headless` for the YOLOv8n
reCAPTCHA classifier, plus `ddddocr` for OCR and slide matching. The
filesystem-backed helper artifact is the reCAPTCHA ONNX file; ddddocr's ONNX
models are bundled in the wheel and become visible only through loaded-model
state and route behavior, not as `model_path_exists` entries.

PaddleOCR is model-serving runtime too. Local inference owns the PaddleOCR,
PaddleX, and PaddlePaddle install, model/cache directories, CPU policy, startup
self-test, and `/media/ocr` route. Web OSINT media workers call this route and
must not install or load PaddleOCR themselves.

## API

Default bind: `127.0.0.1:18200`.

```text
GET  /healthz
GET  /metrics
POST /warmup
POST /embed
POST /v1/embeddings
POST /rerank
POST /v1/chat/completions
POST /classify_recaptcha
POST /ocr
POST /media/ocr
POST /slide_gap
```

`/healthz` reports model paths, loaded-model inventory, CPU thread guard state, and per-operation guardrails. `/metrics` exposes Prometheus-format request, duration, queue-wait, and guardrail gauges with `local_inference_*` metric names.

Each operation admits work in FIFO order before assigning a model thread. Full queues return HTTP 429. Disconnecting while queued frees the waiting position. Once native execution starts, the operation retains its slot until the worker finishes.

`local_inference_admission_wait_seconds` and `local_inference_execution_seconds` are Prometheus histograms grouped by operation and workload (`interactive`, `batch` or `warmup`). Admission includes rejected and abandoned attempts. Execution covers submitted work, including cold loads. `local_inference_input_count` measures submitted embedding inputs and `local_inference_batch_size` records the requested encoder minibatch size. To track individual service names in the existing caller-labeled metrics, set `LOCAL_INFERENCE_METRIC_CALLERS` to a comma-separated allowlist. Other values are grouped under `other`.

## Slow-Model Contract

Slow transformer lanes do not timeout while queued:

| Operation | Default policy |
| --- | --- |
| Offline/chunk embedding | concurrency `1`, queue `64`, no queue timeout |
| Batch embedding | concurrency `1`, queue `1`, no queue timeout |
| Query embedding | concurrency `1`, queue `4`, no queue timeout |
| Rerank | concurrency `1`, queue `2`, no queue timeout, max `5` candidates |
| VL embedding | concurrency `1`, queue `16`, no queue timeout |
| Generative VL chat | concurrency `1`, queue `4`, no queue timeout |

Clients should not add retries or HTTP timeouts for these slow lanes while a request may still be active. Use `/healthz` `active` / `waiting` and `/metrics` counters/durations to decide whether work is moving, queued, idle, or failing.

Small helper lanes remain timeout-bounded because they are expected to be fast:

```text
reCAPTCHA classifier: concurrency 2, queue 8, timeout 60s
OCR:                  concurrency 2, queue 8, timeout 60s
Media OCR:            concurrency 1, queue 8, no queue timeout
slide gap:            concurrency 2, queue 8, timeout 60s
```

The Web OSINT Part A2 route smoke checked synthetic fixtures only:
`/classify_recaptcha` synthetic traffic-light classification at 90.6% in about
302 ms, `/ocr` in about 20 ms, and `/slide_gap` correct offset in about 81 ms.
Do not treat these numbers as production SLAs or as broad CAPTCHA benchmark
coverage.

## Install

```bash
mkdir -p ~/.config/systemd/user ~/.config/local-inference
cp systemd/user/local-inference*.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now local-inference.service
```

Use a drop-in or `~/.config/local-inference/local-inference.env` for host-specific paths. Keep secrets out of the repo.

## Download Models

```bash
systemctl --user enable --now local-inference-model-downloads.service
systemctl --user enable --now local-inference-model-download-progress.service
tail -F ~/.local/share/local-inference/logs/model-downloads/latest-progress.log
```

The progress log reports service state, elapsed time, active model, transfer rates, socket count, per-model directory sizes, and active `.incomplete` file sizes. Hugging Face auth is optional for public models and must come from `HF_TOKEN`, `HF_TOKEN_FILE`, or `LOCAL_INFERENCE_HF_TOKEN_FILE`.

## Candidate Model Downloads

The research-backed CPU embedding and reranker inventory is maintained in
[`docs/MODEL_CANDIDATES.md`](MODEL_CANDIDATES.md). It is documentation only:
candidate entries are not downloaded until they are explicitly added to the
candidate manifest and an evaluation is scheduled.

Application repos should not own model download scripts or manifests. Candidate
and evaluation model downloads are managed by local-inference as separate
optional units:

```bash
systemctl --user enable --now local-inference-candidate-model-downloads.service
systemctl --user enable --now local-inference-candidate-model-download-progress.service
tail -F ~/.local/share/local-inference/logs/candidate-model-downloads/latest-progress.log
```

The default manifest is `config/candidate-models.tsv`, and the default target is
`models/candidates` under `LOCAL_INFERENCE_DATA_ROOT`. Use
`LOCAL_INFERENCE_CANDIDATE_MODEL_MANIFEST`,
`LOCAL_INFERENCE_CANDIDATE_MODELS_DIR`, and
`LOCAL_INFERENCE_CANDIDATE_DOWNLOAD_JOBS` for host-specific overrides.
Standalone runs without a manifest override also honor an existing
`model-download-manifests/candidate-models.tsv` in the data root for compatibility.
A missing or empty selected manifest stops the job before any downloads.

## Checks

From the repository root, use the Python 3.12 inference environment for the
regression suite. It exercises the API and startup scripts with local fixtures.

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
for script in scripts/*.sh; do bash -n "$script" || exit 1; done
```

Inspect the running service with two read-only requests.

```bash
curl -fsS http://127.0.0.1:18200/healthz | python3 -m json.tool
curl -fsS http://127.0.0.1:18200/metrics
```

## Embedding identity

The `text` and `vl` selectors follow deployment defaults. The explicit supported BGE and Qwen IDs resolve to the requested artifact or return an unavailable-model error. Different aliases for a loaded directory share one model instance. `/healthz` reports the release ID and the selected artifact path and content revision after model load. A GGUF vision projector appears after its first successful use.

Both `POST /embed` and `POST /v1/embeddings` return an `embedding_contract` with the vector-space `id`, model, content revision, tokenizer fingerprint, pooling, prompt policy, output dimensions, normalization and runtime settings. The service hashes the model and preprocessing files once on cold load. The request's effective `input_prompt_hash` is separate because document and query prompts can intentionally differ. Persistent consumers must pin both the space ID and their role's prompt hash, and verify the actual returned vector length. If the contract is unavailable, persistent consumers cannot verify compatibility. A change to an encoder or its settings requires a validated migration before an existing index can use it.
