#!/usr/bin/env python3
from __future__ import annotations

import asyncio
import os
import re
import sys
import threading
import time
from collections import defaultdict
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field


def trim_process_memory() -> None:
    import gc
    gc.collect()
    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6")
        if hasattr(libc, "malloc_trim"):
            libc.malloc_trim(0)
    except Exception:
        pass


def env_first(*names: str, default: str) -> str:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default


DATA_ROOT = Path(env_first("LOCAL_INFERENCE_DATA_ROOT", "WEB_OSINT_DATA_ROOT", default="data"))
PADDLEOCR_HOME = Path(
    env_first("LOCAL_INFERENCE_PADDLEOCR_HOME", "PADDLEOCR_HOME", default=str(DATA_ROOT / "paddleocr"))
)
PADDLE_PDX_CACHE_HOME = Path(
    env_first(
        "LOCAL_INFERENCE_PADDLE_PDX_CACHE_HOME",
        "PADDLE_PDX_CACHE_HOME",
        default=str(PADDLEOCR_HOME / "paddlex-cache"),
    )
)
os.environ.setdefault("PADDLEOCR_HOME", str(PADDLEOCR_HOME))
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(PADDLE_PDX_CACHE_HOME))
os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "0")


def env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


def env_int_any(names: tuple[str, ...], default: int) -> int:
    for name in names:
        if name in os.environ:
            return env_int(name, default)
    return default


def env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except ValueError:
        return default


def env_float_any(names: tuple[str, ...], default: float) -> float:
    for name in names:
        if name in os.environ:
            return env_float(name, default)
    return default


def env_str_any(names: tuple[str, ...], default: str) -> str:
    for name in names:
        if name in os.environ:
            return os.environ[name]
    return default


TEXT_MODEL_DIR = Path(
    env_str_any(
        ("TEXT_EMBEDDING_MODEL_DIR", "QWEN_TEXT_EMBEDDING_MODEL_DIR"),
        str(DATA_ROOT / "models/Qwen3-Embedding-8B"),
    )
)
RERANKER_MODEL_DIR = Path(
    env_str_any(
        ("RERANKER_MODEL_DIR", "QWEN_RERANKER_MODEL_DIR"),
        str(DATA_ROOT / "models/Qwen3-Reranker-8B"),
    )
)
VL_MODEL_DIR = Path(
    env_str_any(
        ("VL_EMBEDDING_MODEL_DIR", "QWEN_VL_EMBEDDING_MODEL_DIR"),
        str(DATA_ROOT / "models/Qwen3-VL-Embedding-8B"),
    )
)
# The embedding checkpoint does not provide a trained generation head. Keep the
# text-generating VLM separate from the SentenceTransformer VL embedding path.
VL_GENERATIVE_8B_MODEL_DIR = DATA_ROOT / "models/Qwen3-VL-8B-Instruct"
VL_GENERATIVE_4B_MODEL_DIR = DATA_ROOT / "models/Qwen3-VL-4B-Instruct-GGUF"
VL_GENERATIVE_MODEL_DIR = Path(
    env_str_any(
        ("VL_GENERATIVE_MODEL_DIR", "QWEN_VL_GENERATIVE_MODEL_DIR"),
        str(VL_GENERATIVE_4B_MODEL_DIR),
    )
)
BGE_M3_MODEL_DIR = Path(
    env_str_any(
        ("BGE_M3_MODEL_DIR", "BAAI_BGE_M3_MODEL_DIR"),
        str(DATA_ROOT / "models/BAAI/bge-m3"),
    )
)

DEFAULT_BATCH_SIZE = env_int_any(("INFERENCE_BATCH_SIZE", "QWEN_INFERENCE_BATCH_SIZE"), 1)
DEFAULT_MAX_LENGTH = env_int_any(("INFERENCE_MAX_LENGTH", "QWEN_INFERENCE_MAX_LENGTH"), 8192)
DEVICE = env_str_any(("INFERENCE_DEVICE", "QWEN_INFERENCE_DEVICE"), "cpu")


def resolve_model_name(model_path: Path, fallback: str) -> str:
    path = Path(model_path)
    if path.is_file():
        return path.stem
    if path.is_dir():
        config_json_path = path / "config.json"
        if config_json_path.is_file():
            try:
                import json
                with open(config_json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                name = data.get("_name_or_path")
                if name:
                    name = Path(name).name
                    if name:
                        return name
            except Exception:
                pass
        name = path.name
        if name:
            return name
    return fallback


RESOLVED_TEXT_MODEL_NAME = resolve_model_name(TEXT_MODEL_DIR, "text-embedding")
RESOLVED_RERANKER_MODEL_NAME = resolve_model_name(RERANKER_MODEL_DIR, "reranker")
RESOLVED_VL_MODEL_NAME = resolve_model_name(VL_MODEL_DIR, "vl-embedding")
RESOLVED_VL_GENERATIVE_MODEL_NAME = resolve_model_name(VL_GENERATIVE_MODEL_DIR, "vl-generative")


def chat_model_target(requested_model: str | None) -> tuple[Path, str] | None:
    selector = (requested_model or "").strip().lower().replace("_", "-").removeprefix("qwen/")
    default_aliases = {
        "", "default", "local", "chat", "vl", "vl-generate", "vl-generative",
        RESOLVED_VL_GENERATIVE_MODEL_NAME.lower().replace("_", "-"),
        VL_GENERATIVE_MODEL_DIR.name.lower().replace("_", "-"),
    }
    if selector in default_aliases:
        return VL_GENERATIVE_MODEL_DIR, RESOLVED_VL_GENERATIVE_MODEL_NAME
    paths = {
        "4b": VL_GENERATIVE_4B_MODEL_DIR,
        "qwen3-vl-4b-instruct": VL_GENERATIVE_4B_MODEL_DIR,
        "qwen3-vl-4b-instruct-gguf": VL_GENERATIVE_4B_MODEL_DIR,
        "8b": VL_GENERATIVE_8B_MODEL_DIR,
        "qwen3-vl-8b-instruct": VL_GENERATIVE_8B_MODEL_DIR,
        "qwen3-vl-8b-instruct-gguf": DATA_ROOT / "models/Qwen3-VL-8B-Instruct-GGUF",
        "qwen3.5-4b-gguf": DATA_ROOT / "models/Qwen3.5-4B-GGUF",
    }
    path = paths.get(selector)
    if path is not None:
        if VL_GENERATIVE_MODEL_DIR.is_file() and path.resolve() == VL_GENERATIVE_MODEL_DIR.parent.resolve():
            return VL_GENERATIVE_MODEL_DIR, RESOLVED_VL_GENERATIVE_MODEL_NAME
        return path, resolve_model_name(path, path.name)
    return None


# Hard-coded, permanent rule: 8 cores / 16 threads max per model for optimal 8-channel memory bus utilization
MAX_MODEL_THREADS = 16


def cpu_thread_guard() -> dict[str, int]:
    total = env_int_any(("LOCAL_INFERENCE_CPU_TOTAL_THREADS", "WEB_OSINT_CPU_TOTAL_THREADS"), os.cpu_count() or 1)
    total = max(1, total)
    reserved = max(0, env_int_any(("LOCAL_INFERENCE_CPU_RESERVED_THREADS", "WEB_OSINT_CPU_RESERVED_THREADS"), 2))
    if reserved >= total:
        reserved = total - 1 if total > 1 else 0
    effective = max(1, total - reserved)
    requested = max(1, env_int_any(("INFERENCE_TORCH_THREADS", "QWEN_INFERENCE_TORCH_THREADS"), effective))
    # Enforce hard invariant: never exceed 16 threads (8c/16t) per model
    torch_threads = min(requested, effective, MAX_MODEL_THREADS)
    return {
        "total_threads": total,
        "reserved_threads": reserved,
        "effective_threads": effective,
        "requested_torch_threads": requested,
        "max_model_threads": MAX_MODEL_THREADS,
        "torch_threads": torch_threads,
    }


CPU_THREAD_GUARD = cpu_thread_guard()
torch.set_num_threads(CPU_THREAD_GUARD["torch_threads"])


EMBED_CONCURRENCY = env_int_any(("EMBED_CONCURRENCY", "QWEN_EMBED_CONCURRENCY"), 1)
EMBED_QUEUE_LIMIT = env_int_any(("EMBED_QUEUE_LIMIT", "QWEN_EMBED_QUEUE_LIMIT"), 64)
BATCH_EMBED_QUEUE_LIMIT = env_int_any(("BATCH_EMBED_QUEUE_LIMIT", "QWEN_BATCH_EMBED_QUEUE_LIMIT"), 1)
QUERY_EMBED_QUEUE_LIMIT = env_int_any(("QUERY_EMBED_QUEUE_LIMIT", "QWEN_QUERY_EMBED_QUEUE_LIMIT"), 4)
RERANK_CONCURRENCY = env_int_any(("RERANK_CONCURRENCY", "QWEN_RERANK_CONCURRENCY"), 1)
RERANK_QUEUE_LIMIT = env_int_any(("RERANK_QUEUE_LIMIT", "QWEN_RERANK_QUEUE_LIMIT"), 2)
VL_CONCURRENCY = env_int_any(("VL_CONCURRENCY", "QWEN_VL_CONCURRENCY"), 1)
VL_QUEUE_LIMIT = env_int_any(("VL_QUEUE_LIMIT", "QWEN_VL_QUEUE_LIMIT"), 16)
# Generative VL route runs on CPU; expect tens of seconds per image+prompt.
# Single-flight with a small queue and no queue timeout.
CHAT_CONCURRENCY = env_int_any(("CHAT_CONCURRENCY", "QWEN_CHAT_CONCURRENCY"), 1)
CHAT_QUEUE_LIMIT = env_int_any(("CHAT_QUEUE_LIMIT", "QWEN_CHAT_QUEUE_LIMIT"), 4)
# Specialized solvers (reCAPTCHA classifier, OCR, slider gap). Small ONNX models,
# CPU-fast (~50-300ms), so they can run at higher concurrency than the big
# transformer routes above. Two dedicated guards so a slow VLM/rerank call never
# blocks a quick classifier call.
RECAPTCHA_CONCURRENCY = env_int_any(("RECAPTCHA_CONCURRENCY", "QWEN_RECAPTCHA_CONCURRENCY"), 2)
RECAPTCHA_QUEUE_LIMIT = env_int_any(("RECAPTCHA_QUEUE_LIMIT", "QWEN_RECAPTCHA_QUEUE_LIMIT"), 8)
RECAPTCHA_QUEUE_TIMEOUT = env_float_any(("RECAPTCHA_QUEUE_TIMEOUT_SECONDS", "QWEN_RECAPTCHA_QUEUE_TIMEOUT_SECONDS"), 60)
OCR_CONCURRENCY = env_int_any(("OCR_CONCURRENCY", "QWEN_OCR_CONCURRENCY"), 2)
OCR_QUEUE_LIMIT = env_int_any(("OCR_QUEUE_LIMIT", "QWEN_OCR_QUEUE_LIMIT"), 8)
OCR_QUEUE_TIMEOUT = env_float_any(("OCR_QUEUE_TIMEOUT_SECONDS", "QWEN_OCR_QUEUE_TIMEOUT_SECONDS"), 60)
SLIDE_CONCURRENCY = env_int_any(("SLIDE_CONCURRENCY", "QWEN_SLIDE_CONCURRENCY"), 2)
SLIDE_QUEUE_LIMIT = env_int_any(("SLIDE_QUEUE_LIMIT", "QWEN_SLIDE_QUEUE_LIMIT"), 8)
SLIDE_QUEUE_TIMEOUT = env_float_any(("SLIDE_QUEUE_TIMEOUT_SECONDS", "QWEN_SLIDE_QUEUE_TIMEOUT_SECONDS"), 60)
PADDLEOCR_CONCURRENCY = env_int_any(("LOCAL_INFERENCE_PADDLEOCR_CONCURRENCY", "PADDLEOCR_CONCURRENCY"), 1)
PADDLEOCR_QUEUE_LIMIT = env_int_any(("LOCAL_INFERENCE_PADDLEOCR_QUEUE_LIMIT", "PADDLEOCR_QUEUE_LIMIT"), 8)
PADDLEOCR_LANG = env_str_any(("LOCAL_INFERENCE_PADDLEOCR_LANG", "MEDIA_OCR_LANG"), "en")

EMBED_MAX_INPUT_CHARS = env_int_any(("EMBED_MAX_INPUT_CHARS", "QWEN_EMBED_MAX_INPUT_CHARS"), 32000)
RERANK_MAX_QUERY_CHARS = env_int_any(("RERANK_MAX_QUERY_CHARS", "QWEN_RERANK_MAX_QUERY_CHARS"), 1500)
RERANK_MAX_CANDIDATES = env_int_any(("RERANK_MAX_CANDIDATES", "QWEN_RERANK_MAX_CANDIDATES"), 5)
RERANK_MAX_CANDIDATE_CHARS = env_int_any(("RERANK_MAX_CANDIDATE_CHARS", "QWEN_RERANK_MAX_CANDIDATE_CHARS"), 2500)
RERANK_MAX_TOTAL_CANDIDATE_CHARS = env_int_any(("RERANK_MAX_TOTAL_CANDIDATE_CHARS", "QWEN_RERANK_MAX_TOTAL_CANDIDATE_CHARS"), 12000)
CHAT_MAX_INPUT_CHARS = env_int_any(("CHAT_MAX_INPUT_CHARS", "QWEN_CHAT_MAX_INPUT_CHARS"), 6000)
CHAT_MAX_NEW_TOKENS = max(1, env_int_any(("CHAT_MAX_NEW_TOKENS", "QWEN_CHAT_MAX_NEW_TOKENS"), 64))
# Specialized solver model path (YOLOv8n classifier fine-tuned on the 14
# reCAPTCHA classes; ddddocr ships its own bundled ONNX in the wheel, no dir).
RECAPTCHA_MODEL_PATH = Path(
    env_str_any(
        ("RECAPTCHA_MODEL_PATH", "QWEN_RECAPTCHA_MODEL_PATH"),
        str(DATA_ROOT / "models/recaptcha-yolov8n/recaptcha_classification_57k.onnx"),
    )
)
RECAPTCHA_CONFIDENCE_THRESHOLD = env_float_any(("RECAPTCHA_CONFIDENCE_THRESHOLD", "QWEN_RECAPTCHA_CONFIDENCE_THRESHOLD"), 0.40)
RESOLVED_RECAPTCHA_MODEL_NAME = resolve_model_name(RECAPTCHA_MODEL_PATH, "recaptcha-yolov8n-57k")


class EmbeddingRequest(BaseModel):
    inputs: list[str | dict[str, Any]] = Field(default_factory=list)
    model: str = "text"
    prompt: str | None = None
    prompt_name: str | None = None
    batch_size: int | None = None
    normalize: bool = True


class OpenAIEmbeddingRequest(BaseModel):
    input: str | list[str]
    model: str | None = None
    encoding_format: str | None = None


class RerankRequest(BaseModel):
    query: str
    documents: list[str]
    instruction: str | None = None
    normalize: bool = False


class WarmupRequest(BaseModel):
    models: list[str] = Field(default_factory=lambda: ["text"])


class ChatCompletionRequest(BaseModel):
    # OpenAI-shaped request. `image_path` is a server-side file path read by the
    # server (same-host convention used by the existing /embed VL path), not base64.
    model: str | None = None
    messages: list[dict[str, Any]]
    image_path: str | None = None
    max_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = Field(default=None, ge=0)
    response_format: Any | None = None


class ClassifyRecaptchaRequest(BaseModel):
    # One or more tile image paths. The classifier returns a label + confidence
    # per tile. `target` optionally filters results to only that class.
    image_paths: list[str]
    target: str | None = None
    confidence_threshold: float | None = None


class OcrRequest(BaseModel):
    image_path: str


class PaddleOcrRequest(BaseModel):
    image_path: str
    lang: str | None = None


class SlideGapRequest(BaseModel):
    # Two server-side image paths: the full background and the slider piece.
    bg_path: str
    slider_path: str
    # simple=True is faster but slightly less accurate; matches ddddocr's API.
    simple: bool = True


@dataclass
class LoadedModel:
    name: str
    loaded_at: float
    model: Any


def messages_with_local_image(messages: list[dict[str, Any]], image: dict[str, Any]) -> list[dict[str, Any]]:
    patched = list(messages)
    for index in reversed(range(len(patched))):
        message = patched[index]
        if message.get("role") == "user":
            content = message.get("content")
            parts = content if isinstance(content, list) else [{"type": "text", "text": content or ""}]
            patched[index] = {**message, "content": [image, *parts]}
            return patched
    raise HTTPException(status_code=400, detail="image_path requires a user message")


class GGUFChat:
    def __init__(self, model: Any, model_dir: Path):
        self.model = model
        self.model_dir = model_dir
        self.image_handler = None
        self.lock = threading.Lock()

    def create_chat_completion(self, *, messages, image_path: Path | None = None, **kwargs):
        # Text and vision share the mutable llama context, including its KV cache.
        with self.lock:
            if image_path is None:
                return self.model.create_chat_completion(messages=messages, **kwargs)
            if self.image_handler is None:
                projectors = list(self.model_dir.glob("mmproj*.gguf"))
                if len(projectors) != 1:
                    raise HTTPException(status_code=400, detail="GGUF image input requires one mmproj file")
                from llama_cpp.llama_chat_format import MTMDChatHandler

                self.image_handler = MTMDChatHandler(str(projectors[0]), use_gpu=False, verbose=False)
            import base64

            data = base64.b64encode(image_path.read_bytes()).decode("ascii")
            image = {"type": "image_url", "image_url": {"url": f"data:application/octet-stream;base64,{data}"}}
            return self.image_handler(llama=self.model, messages=messages_with_local_image(messages, image), **kwargs)


class InferenceMetrics:
    def __init__(self) -> None:
        self.started_at = time.time()
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = defaultdict(float)
        self._observations: dict[tuple[str, tuple[tuple[str, str], ...]], dict[str, float]] = defaultdict(
            lambda: {"count": 0.0, "sum": 0.0, "max": 0.0}
        )

    def _labels(self, labels: dict[str, Any] | None = None) -> tuple[tuple[str, str], ...]:
        return tuple(sorted((str(key), str(value)) for key, value in (labels or {}).items()))

    def inc(self, name: str, labels: dict[str, Any] | None = None, amount: float = 1.0) -> None:
        with self._lock:
            self._counters[(name, self._labels(labels))] += amount

    def observe(self, name: str, value: float, labels: dict[str, Any] | None = None) -> None:
        with self._lock:
            item = self._observations[(name, self._labels(labels))]
            item["count"] += 1
            item["sum"] += float(value)
            item["max"] = max(item["max"], float(value))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "started_at": self.started_at,
                "counters": [
                    {"name": name, "labels": dict(labels), "value": value}
                    for (name, labels), value in sorted(self._counters.items())
                ],
                "observations": [
                    {"name": name, "labels": dict(labels), **values}
                    for (name, labels), values in sorted(self._observations.items())
                ],
            }

    def prometheus(self, guards: dict[str, "Guardrail"]) -> str:
        lines = [
            "# HELP local_inference_requests_total Inference requests by operation and status.",
            "# TYPE local_inference_requests_total counter",
        ]
        with self._lock:
            for (name, labels), value in sorted(self._counters.items()):
                lines.append(f"{name}{format_labels(dict(labels))} {value}")
            for (name, labels), values in sorted(self._observations.items()):
                label_text = format_labels(dict(labels))
                lines.append(f"{name}_count{label_text} {values['count']}")
                lines.append(f"{name}_sum{label_text} {values['sum']}")
                lines.append(f"{name}_max{label_text} {values['max']}")
        lines.extend(
            [
                "# HELP local_inference_guardrail_active Active requests inside each guardrail.",
                "# TYPE local_inference_guardrail_active gauge",
            ]
        )
        for name, guard in sorted(guards.items()):
            snapshot = guard.snapshot()
            label = format_labels({"operation": name})
            lines.append(f"local_inference_guardrail_active{label} {snapshot['active']}")
            lines.append(f"local_inference_guardrail_waiting{label} {snapshot['waiting']}")
            lines.append(f"local_inference_guardrail_concurrency{label} {snapshot['concurrency']}")
            lines.append(f"local_inference_guardrail_queue_limit{label} {snapshot['queue_limit']}")
        return "\n".join(lines) + "\n"


class Guardrail:
    def __init__(self, name: str, concurrency: int, queue_limit: int, queue_timeout: float | None) -> None:
        self.name = name
        self.concurrency = max(1, concurrency)
        self.queue_limit = max(0, queue_limit)
        self.queue_timeout = None if queue_timeout is None else max(0.0, queue_timeout)
        self._condition = threading.Condition()
        self._waiting = 0
        self._active = 0
        self._active_requests: dict[int, dict[str, Any]] = {}
        self._next_request_id = 0

    @contextmanager
    def slot(self, metadata: dict[str, Any] | None = None):
        queued_at = time.monotonic()
        with self._condition:
            if self._active >= self.concurrency:
                if self._waiting >= self.queue_limit:
                    raise HTTPException(status_code=429, detail=f"{self.name} queue is full")
                self._waiting += 1
                try:
                    if not self._condition.wait_for(lambda: self._active < self.concurrency, self.queue_timeout):
                        raise HTTPException(status_code=503, detail=f"{self.name} queue wait timed out")
                finally:
                    self._waiting -= 1
            wait_seconds = time.monotonic() - queued_at
            self._next_request_id += 1
            request_id = self._next_request_id
            started_at = time.time()
            self._active_requests[request_id] = {
                "request_id": request_id,
                "operation": self.name,
                "started_at": started_at,
                "started_at_iso": utc_timestamp(started_at),
                **json_safe(metadata or {}),
            }
            self._active += 1
        try:
            yield wait_seconds
        finally:
            with self._condition:
                self._active -= 1
                self._active_requests.pop(request_id, None)
                self._condition.notify()

    def snapshot(self) -> dict[str, Any]:
        now = time.time()
        with self._condition:
            active_requests = []
            for request in self._active_requests.values():
                started_at = float(request.get("started_at") or now)
                active_requests.append(
                    {
                        **request,
                        "active_for_seconds": round(max(now - started_at, 0.0), 3),
                    }
                )
            return {
                "concurrency": self.concurrency,
                "queue_limit": self.queue_limit,
                "queue_timeout_seconds": self.queue_timeout,
                "waiting": self._waiting,
                "active": self._active,
                "active_requests": active_requests,
            }


class ModelRegistry:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        # Model construction holds _lock. Health checks only need published entries.
        self._models_lock = threading.Lock()
        self._models: dict[str, LoadedModel] = {}

    def _publish(self, key: str, name: str, model: Any) -> None:
        with self._models_lock:
            self._models[key] = LoadedModel(name=name, loaded_at=time.time(), model=model)

    def loaded(self) -> dict[str, Any]:
        with self._models_lock:
            return {
                item.name: {
                    "loaded_at": item.loaded_at,
                    "loaded_for_seconds": round(time.time() - item.loaded_at, 2),
                }
                for item in self._models.values()
            }

    def get_sentence_transformer(self, name: str, path: Path):
        with self._lock:
            item = self._models.get(name)
            if item is not None:
                return item.model
            if not path.exists():
                raise RuntimeError(f"model path does not exist: {path}")

            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(
                str(path),
                device=DEVICE,
                trust_remote_code=True,
                model_kwargs={"torch_dtype": torch.bfloat16},
                tokenizer_kwargs={"padding_side": "left"},
            )
            if hasattr(model, "max_seq_length"):
                model.max_seq_length = DEFAULT_MAX_LENGTH
            if name == "vl":
                resolved_name = RESOLVED_VL_MODEL_NAME
            elif name == "bge-m3":
                resolved_name = "BAAI/bge-m3"
            else:
                resolved_name = RESOLVED_TEXT_MODEL_NAME
            self._publish(name, resolved_name, model)
            return model

    def get_cross_encoder(self):
        with self._lock:
            item = self._models.get("reranker")
            if item is not None:
                return item.model
            if not RERANKER_MODEL_DIR.exists():
                raise RuntimeError(f"model path does not exist: {RERANKER_MODEL_DIR}")

            from sentence_transformers import CrossEncoder

            model = CrossEncoder(
                str(RERANKER_MODEL_DIR),
                device=DEVICE,
                automodel_args={"torch_dtype": torch.bfloat16},
                tokenizer_args={"padding_side": "left"},
                trust_remote_code=True,
                max_length=DEFAULT_MAX_LENGTH,
            )
            self._publish("reranker", RESOLVED_RERANKER_MODEL_NAME, model)
            return model

    def get_vl_generative(self, model_dir: Path, model_name: str):
        key = f"vl_generative:{model_dir.resolve()}"
        with self._lock:
            item = self._models.get(key)
            if item is not None:
                return item.model
            if not model_dir.exists():
                raise HTTPException(status_code=503, detail=f"chat model is not installed: {model_name}")

            gguf_files = [model_dir] if model_dir.is_file() else list(model_dir.glob("*.gguf"))
            if gguf_files:
                from llama_cpp import Llama

                weights = []
                for path in gguf_files:
                    if path.name.startswith("mmproj") or path.suffix != ".gguf":
                        continue
                    # llama.cpp opens all shards from the first file.
                    shard = re.search(r"-(\d{5})-of-\d{5}\.gguf$", path.name)
                    if shard is None or shard[1] == "00001":
                        weights.append(path)
                if len(weights) != 1:
                    raise RuntimeError(f"select a single GGUF weight file for {model_name}")
                n_threads_val = env_int_any(
                    ("LOCAL_INFERENCE_GGUF_THREADS", "QWEN_INFERENCE_GGUF_THREADS"),
                    MAX_MODEL_THREADS,
                )
                threads = max(1, min(n_threads_val, CPU_THREAD_GUARD["effective_threads"], MAX_MODEL_THREADS))
                llm = Llama(
                    model_path=str(weights[0]),
                    n_ctx=8192,
                    n_threads=threads,
                    n_threads_batch=threads,
                    verbose=False,
                )
                model = GGUFChat(llm, weights[0].parent)
                self._publish(key, model_name, (model, None))
                return model, None

            from transformers import AutoModelForImageTextToText, AutoProcessor

            model = AutoModelForImageTextToText.from_pretrained(
                str(model_dir),
                device_map=None if DEVICE == "cpu" else DEVICE,
                dtype=torch.bfloat16,
                trust_remote_code=True,
            )
            processor = AutoProcessor.from_pretrained(
                str(model_dir),
                trust_remote_code=True,
            )
            self._publish(key, model_name, (model, processor))
            return model, processor

    def get_recaptcha_classifier(self):
        # YOLOv8n classifier (ONNX). Cached as a single ultralytics.YOLO instance.
        with self._lock:
            item = self._models.get("recaptcha_classifier")
            if item is not None:
                return item.model
            if not RECAPTCHA_MODEL_PATH.exists():
                raise RuntimeError(f"model path does not exist: {RECAPTCHA_MODEL_PATH}")

            from ultralytics import YOLO

            model = YOLO(str(RECAPTCHA_MODEL_PATH), task="classify")
            self._publish("recaptcha_classifier", RESOLVED_RECAPTCHA_MODEL_NAME, model)
            return model

    def get_ocr(self):
        # ddddocr ships its own bundled ONNX in the wheel. Three separate
        # instances because ddddocr configures them with different flags.
        with self._lock:
            item = self._models.get("ocr")
            if item is not None:
                return item.model
            import ddddocr

            bundle = {
                "ocr": ddddocr.DdddOcr(show_ad=False),
                "slide": ddddocr.DdddOcr(ocr=False, det=False, show_ad=False),
            }
            self._publish("ocr", "ocr", bundle)
            return bundle

    def get_paddleocr(self, lang: str):
        # PaddleOCR/PaddleX/PaddlePaddle are heavyweight model-serving runtime.
        # Cache one loaded instance per language selector.
        model_key = f"paddleocr:{lang}"
        with self._lock:
            item = self._models.get(model_key)
            if item is not None:
                return item.model
            from paddleocr import PaddleOCR

            kwargs = {"lang": lang}
            with suppress(TypeError):
                model = PaddleOCR(use_textline_orientation=True, **kwargs)
                self._publish(model_key, model_key, model)
                return model
            with suppress(TypeError):
                model = PaddleOCR(use_angle_cls=True, **kwargs)
                self._publish(model_key, model_key, model)
                return model
            model = PaddleOCR(**kwargs)
            self._publish(model_key, model_key, model)
            return model


registry = ModelRegistry()
metrics = InferenceMetrics()
guardrails = {
    "embed": Guardrail("embed", EMBED_CONCURRENCY, EMBED_QUEUE_LIMIT, None),
    "batch_embed": Guardrail("batch_embed", EMBED_CONCURRENCY, BATCH_EMBED_QUEUE_LIMIT, None),
    "query_embed": Guardrail("query_embed", EMBED_CONCURRENCY, QUERY_EMBED_QUEUE_LIMIT, None),
    "rerank": Guardrail("rerank", RERANK_CONCURRENCY, RERANK_QUEUE_LIMIT, None),
    "vl": Guardrail("vl", VL_CONCURRENCY, VL_QUEUE_LIMIT, None),
    "chat": Guardrail("chat", CHAT_CONCURRENCY, CHAT_QUEUE_LIMIT, None),
    "recaptcha": Guardrail("recaptcha", RECAPTCHA_CONCURRENCY, RECAPTCHA_QUEUE_LIMIT, RECAPTCHA_QUEUE_TIMEOUT),
    "ocr": Guardrail("ocr", OCR_CONCURRENCY, OCR_QUEUE_LIMIT, OCR_QUEUE_TIMEOUT),
    "slide": Guardrail("slide", SLIDE_CONCURRENCY, SLIDE_QUEUE_LIMIT, SLIDE_QUEUE_TIMEOUT),
    "paddleocr": Guardrail("paddleocr", PADDLEOCR_CONCURRENCY, PADDLEOCR_QUEUE_LIMIT, None),
}
app = FastAPI(title="Local Inference API", version="0.1.0")


@app.on_event("startup")
def _start_memory_trim_worker() -> None:
    def _trim_worker() -> None:
        while True:
            time.sleep(60)
            try:
                trim_process_memory()
            except Exception:
                pass

    worker = threading.Thread(target=_trim_worker, name="memory_trim_worker", daemon=True)
    worker.start()


def _as_list(input_value: str | list[str]) -> list[str]:
    if isinstance(input_value, str):
        return [input_value]
    return input_value


def format_labels(labels: dict[str, Any]) -> str:
    if not labels:
        return ""
    parts = []
    for key, value in sorted(labels.items()):
        safe_value = str(value).replace("\\", "\\\\").replace('"', '\\"')
        parts.append(f'{key}="{safe_value}"')
    return "{" + ",".join(parts) + "}"


def utc_timestamp(value: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(value or time.time()))


def caller_from(request: Request | None) -> str:
    if request is None:
        return "internal"
    return request.headers.get("x-caller") or request.headers.get("user-agent", "unknown").split(" ", 1)[0][:60]


def request_metadata_from_headers(request: Request | None) -> dict[str, str]:
    if request is None:
        return {}
    header_map = {
        "x-repo-analysis-repo": "repo",
        "x-repo-analysis-embedding-batch-index": "embedding_batch_index",
        "x-repo-analysis-batch-docs": "embedding_batch_docs",
        "x-repo-analysis-processed-docs": "embedding_processed_docs",
        "x-repo-analysis-total-docs": "embedding_total_docs",
        "x-repo-analysis-batch-input-chars": "embedding_batch_input_chars",
    }
    metadata: dict[str, str] = {}
    for header, key in header_map.items():
        value = request.headers.get(header)
        if value:
            metadata[key] = value[:240]
    return metadata


def is_batch_embedding_request(request: Request | None) -> bool:
    if request is None:
        return False
    workload = (request.headers.get("x-workload") or request.headers.get("x-qwen-workload") or "").strip().lower()
    return workload in {"batch", "offline", "backfill"}


def input_char_count(inputs: list[str | dict[str, Any]]) -> int:
    total = 0
    for item in inputs:
        if isinstance(item, str):
            total += len(item)
        else:
            total += len(json_dumps_compact(item))
    return total


def json_dumps_compact(value: Any) -> str:
    import json

    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if hasattr(value, "tolist"):
        with suppress(Exception):
            return value.tolist()
    return value


def validate_embedding_inputs(inputs: list[str | dict[str, Any]]) -> None:
    for idx, item in enumerate(inputs):
        text = item if isinstance(item, str) else json_dumps_compact(item)
        if len(text) > EMBED_MAX_INPUT_CHARS:
            raise HTTPException(
                status_code=413,
                detail=f"embedding input {idx} is {len(text)} chars; max is {EMBED_MAX_INPUT_CHARS}",
            )


def validate_rerank_request(request: RerankRequest) -> None:
    if len(request.query) > RERANK_MAX_QUERY_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"rerank query is {len(request.query)} chars; max is {RERANK_MAX_QUERY_CHARS}",
        )
    if len(request.documents) > RERANK_MAX_CANDIDATES:
        raise HTTPException(
            status_code=413,
            detail=f"rerank documents has {len(request.documents)} candidates; max is {RERANK_MAX_CANDIDATES}",
        )
    total = 0
    for idx, doc in enumerate(request.documents):
        if len(doc) > RERANK_MAX_CANDIDATE_CHARS:
            raise HTTPException(
                status_code=413,
                detail=f"rerank document {idx} is {len(doc)} chars; max is {RERANK_MAX_CANDIDATE_CHARS}",
            )
        total += len(doc)
    if total > RERANK_MAX_TOTAL_CANDIDATE_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"rerank documents total {total} chars; max is {RERANK_MAX_TOTAL_CANDIDATE_CHARS}",
        )


def _embedding_target(model_name: str) -> tuple[str, Path, str]:
    normalized = model_name.lower().replace("_", "-")
    if normalized in {
        "text",
        "qwen3-embedding-8b",
        "qwen/qwen3-embedding-8b",
        "text-embedding",
        RESOLVED_TEXT_MODEL_NAME.lower().replace("_", "-"),
    }:
        return "text", TEXT_MODEL_DIR, RESOLVED_TEXT_MODEL_NAME
    if normalized in {
        "vl",
        "vl-image",
        "qwen3-vl-embedding-8b",
        "qwen/qwen3-vl-embedding-8b",
        "vl-embedding",
        RESOLVED_VL_MODEL_NAME.lower().replace("_", "-"),
    }:
        return "vl", VL_MODEL_DIR, RESOLVED_VL_MODEL_NAME
    if normalized in {
        "bge-m3",
        "bge_m3",
        "baai/bge-m3",
        "baai-bge-m3",
    }:
        return "bge-m3", BGE_M3_MODEL_DIR, "BAAI/bge-m3"
    raise HTTPException(status_code=400, detail=f"unknown embedding model selector: {model_name}")


def _to_python_vectors(vectors: Any) -> list[list[float]]:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr.tolist()


def parse_paddle_result(result: Any) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []

    def add(text: Any, score: Any = None, box: Any = None) -> None:
        clean = str(text or "").strip()
        if not clean:
            return
        try:
            confidence = float(score) if score is not None else 0.0
        except (TypeError, ValueError):
            confidence = 0.0
        blocks.append({"text": clean, "confidence": confidence, "box": json_safe(box)})

    def walk(value: Any) -> None:
        if value is None:
            return
        if isinstance(value, dict):
            texts = value.get("rec_texts") or value.get("texts")
            scores = value.get("rec_scores") or value.get("scores") or []
            boxes = value.get("dt_polys") or value.get("rec_boxes") or value.get("boxes") or []
            if isinstance(texts, list):
                for idx, text in enumerate(texts):
                    add(text, scores[idx] if idx < len(scores) else None, boxes[idx] if idx < len(boxes) else None)
                return
            for item in value.values():
                walk(item)
            return
        if isinstance(value, (list, tuple)):
            if (
                len(value) >= 2
                and isinstance(value[1], (list, tuple))
                and len(value[1]) >= 2
                and isinstance(value[1][0], str)
            ):
                add(value[1][0], value[1][1], value[0])
                return
            for item in value:
                walk(item)

    walk(result)
    return blocks


def package_version(package: str) -> str:
    try:
        import importlib.metadata as md

        return md.version(package)
    except Exception:
        return ""


def paddleocr_version() -> str:
    return package_version("paddleocr")


def paddleocr_runtime_info() -> dict[str, str]:
    return {
        "paddleocr_version": paddleocr_version(),
        "paddlepaddle_version": package_version("paddlepaddle"),
        "paddlex_version": package_version("paddlex"),
        "python_version": sys.version.split()[0],
        "paddleocr_home": str(PADDLEOCR_HOME),
        "paddle_pdx_enable_mkldnn_bydefault": os.environ.get("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", ""),
        "paddle_pdx_cache_home": os.environ.get("PADDLE_PDX_CACHE_HOME", ""),
    }


def run_paddleocr(path: Path, lang: str) -> dict[str, Any]:
    model = registry.get_paddleocr(lang)
    started = time.time()
    if hasattr(model, "predict"):
        result = model.predict(str(path))
    else:
        result = model.ocr(str(path), cls=True)
    elapsed_ms = round((time.time() - started) * 1000, 2)
    blocks = parse_paddle_result(result)
    text = "\n".join(str(block["text"]) for block in blocks)
    confidences = [float(block.get("confidence") or 0.0) for block in blocks]
    mean_confidence = float(sum(confidences) / len(confidences)) if confidences else 0.0
    min_confidence = float(min(confidences)) if confidences else 0.0
    return {
        "model": "paddleocr",
        "lang": lang,
        "text": text,
        "blocks": blocks,
        "engine": "paddleocr",
        "engine_module": type(model).__module__,
        "engine_version": paddleocr_version(),
        "runtime": paddleocr_runtime_info(),
        "elapsed_ms": elapsed_ms,
        "text_chars": len(text),
        "block_count": len(blocks),
        "mean_confidence": mean_confidence,
        "min_confidence": min_confidence,
    }


def run_with_guard(
    operation: str,
    model: str,
    caller: str,
    input_chars: int,
    batch_size: int,
    candidate_count: int,
    fn,
    *,
    metadata: dict[str, Any] | None = None,
) -> Any:
    labels = {"operation": operation, "model": model, "caller": caller}
    request_metadata = {
        "model": model,
        "caller": caller,
        "input_chars": input_chars,
        "batch_size": batch_size,
        "candidate_count": candidate_count,
    }
    request_metadata.update(metadata or {})
    started = time.time()
    try:
        with guardrails[operation].slot(request_metadata) as wait_seconds:
            metrics.observe("local_inference_queue_wait_seconds", wait_seconds, labels)
            result = fn()
        metrics.inc("local_inference_requests_total", {**labels, "status": "ok"})
        return result
    except HTTPException as exc:
        metrics.inc("local_inference_requests_total", {**labels, "status": str(exc.status_code)})
        raise
    except Exception:
        metrics.inc("local_inference_requests_total", {**labels, "status": "error"})
        raise
    finally:
        elapsed = time.time() - started
        metrics.observe("local_inference_request_duration_seconds", elapsed, labels)
        metrics.observe("local_inference_input_chars", input_chars, labels)
        metrics.observe("local_inference_batch_size", batch_size, labels)
        if candidate_count:
            metrics.observe("local_inference_rerank_candidates", candidate_count, labels)
        if batch_size > 32 or input_chars > 32000 or operation in {"batch_embed", "vl"}:
            trim_process_memory()


@app.get("/healthz")
async def healthz() -> dict[str, Any]:
    # Synchronous inference can occupy all of Starlette's AnyIO worker slots.
    # Run diagnostics on asyncio's bounded default executor.
    return await asyncio.to_thread(health_snapshot)


def health_snapshot() -> dict[str, Any]:
    return {
        "ok": True,
        "device": DEVICE,
        "torch_threads": torch.get_num_threads(),
        "cpu_thread_guard": CPU_THREAD_GUARD,
        "model_paths": {
            "text": str(TEXT_MODEL_DIR),
            "bge_m3": str(BGE_M3_MODEL_DIR),
            "reranker": str(RERANKER_MODEL_DIR),
            "vl": str(VL_MODEL_DIR),
            "vl_generative": str(VL_GENERATIVE_MODEL_DIR),
            "recaptcha_classifier": str(RECAPTCHA_MODEL_PATH),
            "paddleocr_home": str(PADDLEOCR_HOME),
            "paddle_pdx_cache_home": str(PADDLE_PDX_CACHE_HOME),
        },
        "model_path_exists": {
            "text": TEXT_MODEL_DIR.exists(),
            "bge_m3": BGE_M3_MODEL_DIR.exists(),
            "reranker": RERANKER_MODEL_DIR.exists(),
            "vl": VL_MODEL_DIR.exists(),
            "vl_generative": VL_GENERATIVE_MODEL_DIR.exists(),
            "recaptcha_classifier": RECAPTCHA_MODEL_PATH.exists(),
            "paddleocr_home": PADDLEOCR_HOME.exists(),
            "paddle_pdx_cache_home": PADDLE_PDX_CACHE_HOME.exists(),
        },
        "paddleocr_runtime": paddleocr_runtime_info(),
        "loaded": registry.loaded(),
        "guardrails": {name: guard.snapshot() for name, guard in guardrails.items()},
        "metrics": metrics.snapshot(),
    }


@app.post("/warmup")
def warmup(request: WarmupRequest, http_request: Request) -> dict[str, Any]:
    warmed = []
    for name in request.models:
        selector = name.lower().replace("_", "-")
        if selector in {"text", "embedding", "text-embedding", RESOLVED_TEXT_MODEL_NAME.lower().replace("_", "-")}:
            def do_text():
                model = registry.get_sentence_transformer("text", TEXT_MODEL_DIR)
                model.encode(["local inference warmup"], batch_size=1, normalize_embeddings=True)

            run_with_guard("embed", RESOLVED_TEXT_MODEL_NAME, caller_from(http_request), 16, 1, 0, do_text)
            warmed.append("text")
        elif selector in {"reranker", "rank", "rerank", RESOLVED_RERANKER_MODEL_NAME.lower().replace("_", "-")}:
            def do_rerank():
                model = registry.get_cross_encoder()
                model.predict([("local inference query", "local inference document")])

            run_with_guard("rerank", RESOLVED_RERANKER_MODEL_NAME, caller_from(http_request), 33, 1, 1, do_rerank)
            warmed.append("reranker")
        elif selector in {"vl", "vl-image", "vl-embedding", RESOLVED_VL_MODEL_NAME.lower().replace("_", "-")}:
            def do_vl():
                model = registry.get_sentence_transformer("vl", VL_MODEL_DIR)
                model.encode(["local inference visual warmup"], batch_size=1, normalize_embeddings=True)

            run_with_guard("vl", RESOLVED_VL_MODEL_NAME, caller_from(http_request), 24, 1, 0, do_vl)
            warmed.append("vl")
        elif selector in {"bge-m3", "bge_m3", "baai-bge-m3"}:
            def do_bge_m3():
                model = registry.get_sentence_transformer("bge-m3", BGE_M3_MODEL_DIR)
                model.encode(["local inference warmup"], batch_size=1, normalize_embeddings=True)

            run_with_guard("embed", "BAAI/bge-m3", caller_from(http_request), 16, 1, 0, do_bge_m3)
            warmed.append("bge-m3")
        elif (chat_target := chat_model_target(name)) is not None:
            def do_chat():
                model, processor = registry.get_vl_generative(*chat_target)
                if processor is None:
                    model.create_chat_completion(messages=[{"role": "user", "content": "Reply with OK"}], max_tokens=4)
                    return
                # Tiny text-only generation to load weights + processor without
                # requiring an image file during warmup.
                prompt = processor.apply_chat_template(
                    [{"role": "user", "content": "Reply with the single word: OK"}],
                    add_generation_prompt=True,
                    tokenize=False,
                )
                inputs = processor(text=[prompt], return_tensors="pt").to(model.device)
                with torch.no_grad():
                    out = model.generate(**inputs, max_new_tokens=4, do_sample=False)
                processor.batch_decode(out, skip_special_tokens=True)

            run_with_guard("chat", chat_target[1], caller_from(http_request), 48, 1, 0, do_chat)
            warmed.append("chat")
        elif selector in {"recaptcha", "recaptcha-classifier", "yolo", RESOLVED_RECAPTCHA_MODEL_NAME.lower().replace("_", "-")}:
            def do_recaptcha():
                model = registry.get_recaptcha_classifier()
                # Probe on a 1x1 transparent PNG generated in-memory so warmup
                # never depends on a real tile file being present.
                from PIL import Image

                probe = "/tmp/local_inference_recaptcha_warmup.png"
                Image.new("RGB", (64, 64), "gray").save(probe)
                model(probe, verbose=False)

            run_with_guard("recaptcha", RESOLVED_RECAPTCHA_MODEL_NAME, caller_from(http_request), 8, 1, 0, do_recaptcha)
            warmed.append("recaptcha")
        elif selector in {"ocr", "ddddocr"}:
            def do_ocr():
                bundle = registry.get_ocr()
                # A tiny synthetic image with a couple of characters exercises
                # the CRNN path without depending on a real CAPTCHA file.
                from PIL import Image, ImageDraw

                img = Image.new("RGB", (80, 30), "white")
                ImageDraw.Draw(img).text((8, 6), "OK", fill="black")
                probe = "/tmp/local_inference_ocr_warmup.png"
                img.save(probe)
                bundle["ocr"].classification(open(probe, "rb").read())

            run_with_guard("ocr", "ddddocr", caller_from(http_request), 8, 1, 0, do_ocr)
            warmed.append("ocr")
        elif selector in {"slide", "slide-gap", "slider"}:
            def do_slide():
                bundle = registry.get_ocr()
                # Just instantiate the slide model; slide_match needs real input
                # images to be meaningful, so warmup only confirms it loaded.
                _ = bundle["slide"]

            run_with_guard("slide", "ddddocr-slide", caller_from(http_request), 8, 1, 0, do_slide)
            warmed.append("slide")
        elif selector in {"paddleocr", "media-ocr", "layout-ocr"}:
            def do_paddleocr():
                from PIL import Image, ImageDraw, ImageFont

                probe = DATA_ROOT / "tmp" / "local_inference_paddleocr_warmup.png"
                probe.parent.mkdir(parents=True, exist_ok=True)
                image = Image.new("RGB", (1200, 260), "white")
                draw = ImageDraw.Draw(image)
                try:
                    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 48)
                except Exception:
                    font = ImageFont.load_default()
                draw.text((40, 88), "SELFTESTALPHA123", fill="black", font=font)
                image.save(probe)
                result = run_paddleocr(probe, PADDLEOCR_LANG)
                normalized = "".join(ch for ch in result["text"].upper() if ch.isalnum())
                if "TESTALPHA123" not in normalized:
                    raise RuntimeError(f"PaddleOCR warmup self-test failed: {result['text'][:200]!r}")

            run_with_guard("paddleocr", "paddleocr", caller_from(http_request), 16, 1, 0, do_paddleocr)
            warmed.append("paddleocr")
        else:
            raise HTTPException(status_code=400, detail=f"unknown warmup model: {name}")
    return {"ok": True, "warmed": warmed, "loaded": registry.loaded()}


@app.post("/embed")
def embed(request: EmbeddingRequest, http_request: Request) -> dict[str, Any]:
    if not request.inputs:
        raise HTTPException(status_code=400, detail="inputs must not be empty")
    validate_embedding_inputs(request.inputs)
    model_key, model_path, served_name = _embedding_target(request.model)
    batch_size = request.batch_size or DEFAULT_BATCH_SIZE
    operation = "vl" if model_key == "vl" else "embed"
    if request.prompt or request.prompt_name:
        operation = "vl" if operation == "vl" else "query_embed"
    elif operation == "embed" and is_batch_embedding_request(http_request):
        operation = "batch_embed"
    input_chars = input_char_count(request.inputs)
    metadata = {
        **request_metadata_from_headers(http_request),
        "input_count": len(request.inputs),
        "requested_model": request.model,
    }

    def run_encode() -> dict[str, Any]:
        model = registry.get_sentence_transformer(model_key, model_path)
        kwargs: dict[str, Any] = {
            "batch_size": batch_size,
            "normalize_embeddings": request.normalize,
            "convert_to_numpy": True,
            "show_progress_bar": False,
        }
        if request.prompt is not None:
            kwargs["prompt"] = request.prompt
        if request.prompt_name is not None:
            kwargs["prompt_name"] = request.prompt_name
        started = time.time()
        with torch.inference_mode():
            vectors = model.encode(request.inputs, **kwargs)
        elapsed_ms = round((time.time() - started) * 1000, 2)
        py_vectors = _to_python_vectors(vectors)
        return {
            "model": served_name,
            "dimension": len(py_vectors[0]) if py_vectors else 0,
            "count": len(py_vectors),
            "elapsed_ms": elapsed_ms,
            "data": [{"index": idx, "embedding": vector} for idx, vector in enumerate(py_vectors)],
        }

    return run_with_guard(
        operation,
        served_name,
        caller_from(http_request),
        input_chars,
        batch_size,
        0,
        run_encode,
        metadata=metadata,
    )


@app.post("/v1/embeddings")
def openai_embeddings(request: OpenAIEmbeddingRequest, http_request: Request) -> dict[str, Any]:
    inputs = _as_list(request.input)
    response = embed(EmbeddingRequest(inputs=inputs, model=request.model or "text"), http_request)
    return {
        "object": "list",
        "model": response["model"],
        "data": [
            {"object": "embedding", "index": item["index"], "embedding": item["embedding"]}
            for item in response["data"]
        ],
        "usage": {"prompt_tokens": 0, "total_tokens": 0},
    }


@app.post("/v1/chat/completions")
def openai_chat_completions(request: ChatCompletionRequest, http_request: Request) -> dict[str, Any]:
    if not request.messages:
        raise HTTPException(status_code=400, detail="messages must not be empty")
    messages_text = sum(len(json_dumps_compact(m)) for m in request.messages)
    if messages_text > CHAT_MAX_INPUT_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"chat input is {messages_text} chars; max is {CHAT_MAX_INPUT_CHARS}",
        )
    target = chat_model_target(request.model)
    if target is None:
        raise HTTPException(status_code=400, detail=f"unknown chat model: {request.model}")
    # The only source of image bytes is image_path. Do not pass client-supplied
    # media references to a multimodal handler that can fetch URLs.
    for message in request.messages:
        content = message.get("content")
        if isinstance(content, list) and any(
            not isinstance(part, dict) or part.get("type") != "text" for part in content
        ):
            raise HTTPException(status_code=400, detail="use image_path for media and text parts for message content")
    image_path = Path(request.image_path.strip()) if request.image_path and request.image_path.strip() else None
    if image_path:
        if not image_path.is_absolute():
            raise HTTPException(
                status_code=400,
                detail="image_path must be an absolute server-side filesystem path",
            )
        if not image_path.is_file():
            raise HTTPException(status_code=400, detail=f"image_path is not a file: {image_path}")
        if not any(message.get("role") == "user" for message in request.messages):
            raise HTTPException(status_code=400, detail="image_path requires a user message")
    max_new_tokens = min(request.max_tokens or CHAT_MAX_NEW_TOKENS, CHAT_MAX_NEW_TOKENS)

    def run_generate() -> dict[str, Any]:
        from PIL import Image

        model, processor = registry.get_vl_generative(*target)
        if processor is None:
            started = time.time()
            llama_kwargs: dict[str, Any] = {
                "messages": request.messages,
                "image_path": image_path,
                "max_tokens": max_new_tokens,
                "temperature": float(request.temperature) if request.temperature is not None else 0.0,
            }
            if request.response_format:
                llama_kwargs["response_format"] = request.response_format
            elif any("json" in str(m.get("content", "")).lower() for m in request.messages):
                llama_kwargs["response_format"] = {"type": "json_object"}

            try:
                res = model.create_chat_completion(**llama_kwargs)
            except ValueError as exc:
                if "context window" in str(exc).lower() or "exceeds n_ctx" in str(exc).lower():
                    raise HTTPException(status_code=413, detail=str(exc))
                raise
            elapsed_ms = round((time.time() - started) * 1000, 2)
            choice = res["choices"][0]
            usage = res.get("usage", {})
            content_str = choice["message"]["content"] or ""
            if "json" in str(request.messages).lower() or request.response_format:
                from json_repair import repair_json
                content_str = repair_json(content_str)

            return {
                "object": "chat.completion",
                "model": target[1],
                "elapsed_ms": elapsed_ms,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content_str},
                        "finish_reason": choice.get("finish_reason", "stop"),
                    }
                ],
                "usage": {
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "total_tokens": usage.get("total_tokens", 0),
                },
            }

        chat_messages = request.messages
        proc_kwargs: dict[str, Any] = {"return_tensors": "pt"}
        if image_path:
            with Image.open(image_path) as source:
                image = source.copy()
            chat_messages = messages_with_local_image(chat_messages, {"type": "image", "image": image})
            proc_kwargs["images"] = image
        prompt = processor.apply_chat_template(
            chat_messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        inputs = processor(text=[prompt], **proc_kwargs).to(model.device)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
        }
        if request.temperature is not None and request.temperature > 0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = float(request.temperature)
        started = time.time()
        with torch.no_grad():
            out = model.generate(**inputs, **gen_kwargs)
        elapsed_ms = round((time.time() - started) * 1000, 2)
        # Trim prompt tokens so decoded text is only the model's response.
        input_len = inputs["input_ids"].shape[1]
        new_tokens = out[0, input_len:]
        text = processor.decode(new_tokens, skip_special_tokens=True).strip()
        completion_tokens = int(new_tokens.shape[0])
        return {
            "object": "chat.completion",
            "model": target[1],
            "elapsed_ms": elapsed_ms,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": int(input_len),
                "completion_tokens": completion_tokens,
                "total_tokens": int(input_len) + completion_tokens,
            },
        }

    caller = caller_from(http_request)
    return run_with_guard(
        "chat",
        target[1],
        caller,
        messages_text,
        1,
        0,
        run_generate,
    )


@app.post("/classify_recaptcha")
def classify_recaptcha(request: ClassifyRecaptchaRequest, http_request: Request) -> dict[str, Any]:
    if not request.image_paths:
        raise HTTPException(status_code=400, detail="image_paths must not be empty")
    for path in request.image_paths:
        p = Path(path)
        if not p.is_absolute():
            raise HTTPException(status_code=400, detail="image_paths must be absolute server-side paths")
        if not p.exists():
            raise HTTPException(status_code=400, detail=f"image_path does not exist: {path}")
    threshold = (
        request.confidence_threshold
        if request.confidence_threshold is not None
        else RECAPTCHA_CONFIDENCE_THRESHOLD
    )
    target = request.target.strip().lower() if request.target else None

    def run_classify() -> dict[str, Any]:
        model = registry.get_recaptcha_classifier()
        started = time.time()
        tiles = []
        for idx, path in enumerate(request.image_paths):
            results = model(path, verbose=False)
            probs = results[0].probs
            top1_idx = int(probs.top1)
            label = model.names[top1_idx]
            conf = float(probs.top1conf)
            is_other = label.lower() == "other"
            matches_target = (target is None) or (label.lower() == target)
            tiles.append(
                {
                    "index": idx,
                    "image_path": path,
                    "label": label,
                    "confidence": round(conf, 4),
                    "is_match": (not is_other) and matches_target and conf >= threshold,
                }
            )
        elapsed_ms = round((time.time() - started) * 1000, 2)
        return {
            "model": RESOLVED_RECAPTCHA_MODEL_NAME,
            "target": target,
            "confidence_threshold": threshold,
            "elapsed_ms": elapsed_ms,
            "tiles": tiles,
            "matching_indexes": [t["index"] for t in tiles if t["is_match"]],
        }

    caller = caller_from(http_request)
    return run_with_guard(
        "recaptcha",
        RESOLVED_RECAPTCHA_MODEL_NAME,
        caller,
        len(request.image_paths) * 32,
        len(request.image_paths),
        0,
        run_classify,
    )


@app.post("/ocr")
def ocr(request: OcrRequest, http_request: Request) -> dict[str, Any]:
    p = Path(request.image_path)
    if not p.is_absolute():
        raise HTTPException(status_code=400, detail="image_path must be an absolute server-side path")
    if not p.exists():
        raise HTTPException(status_code=400, detail=f"image_path does not exist: {request.image_path}")

    def run_ocr() -> dict[str, Any]:
        bundle = registry.get_ocr()
        docr = bundle["ocr"]
        with open(request.image_path, "rb") as fh:
            image_bytes = fh.read()
        started = time.time()
        text = docr.classification(image_bytes)
        elapsed_ms = round((time.time() - started) * 1000, 2)
        return {"model": "ddddocr", "text": text, "elapsed_ms": elapsed_ms}

    return run_with_guard(
        "ocr",
        "ddddocr",
        caller_from(http_request),
        32,
        1,
        0,
        run_ocr,
    )


@app.post("/media/ocr")
def media_ocr(request: PaddleOcrRequest, http_request: Request) -> dict[str, Any]:
    p = Path(request.image_path)
    if not p.is_absolute():
        raise HTTPException(status_code=400, detail="image_path must be an absolute server-side path")
    if not p.exists():
        raise HTTPException(status_code=400, detail=f"image_path does not exist: {request.image_path}")
    lang = (request.lang or PADDLEOCR_LANG or "en").strip() or "en"

    def run_media_ocr() -> dict[str, Any]:
        return run_paddleocr(p, lang)

    return run_with_guard(
        "paddleocr",
        "paddleocr",
        caller_from(http_request),
        32,
        1,
        0,
        run_media_ocr,
    )


@app.post("/slide_gap")
def slide_gap(request: SlideGapRequest, http_request: Request) -> dict[str, Any]:
    for label, path in (("bg_path", request.bg_path), ("slider_path", request.slider_path)):
        p = Path(path)
        if not p.is_absolute():
            raise HTTPException(status_code=400, detail=f"{label} must be an absolute server-side path")
        if not p.exists():
            raise HTTPException(status_code=400, detail=f"{label} does not exist: {path}")

    def run_slide() -> dict[str, Any]:
        bundle = registry.get_ocr()
        dslide = bundle["slide"]
        with open(request.bg_path, "rb") as fh:
            bg_bytes = fh.read()
        with open(request.slider_path, "rb") as fh:
            slider_bytes = fh.read()
        started = time.time()
        res = dslide.slide_match(slider_bytes, bg_bytes, simple_target=request.simple)
        elapsed_ms = round((time.time() - started) * 1000, 2)
        # ddddocr returns {"target_y": ..., "target": [x1, y1, x2, y2]} on success.
        target = res.get("target") if isinstance(res, dict) else None
        x = int(target[0]) if target and len(target) >= 2 else None
        y = int(target[1]) if target and len(target) >= 2 else None
        return {
            "model": "ddddocr-slide",
            "x": x,
            "y": y,
            "target_box": target,
            "elapsed_ms": elapsed_ms,
        }

    return run_with_guard(
        "slide",
        "ddddocr-slide",
        caller_from(http_request),
        32,
        1,
        0,
        run_slide,
    )


@app.post("/rerank")
def rerank(request: RerankRequest, http_request: Request) -> dict[str, Any]:
    if not request.query:
        raise HTTPException(status_code=400, detail="query must not be empty")
    if not request.documents:
        raise HTTPException(status_code=400, detail="documents must not be empty")
    caller = caller_from(http_request)
    input_chars = len(request.query) + sum(len(doc) for doc in request.documents)
    try:
        validate_rerank_request(request)
    except HTTPException as exc:
        labels = {"operation": "rerank", "model": RESOLVED_RERANKER_MODEL_NAME, "caller": caller}
        metrics.inc("local_inference_requests_total", {**labels, "status": str(exc.status_code)})
        metrics.observe("local_inference_request_duration_seconds", 0.0, labels)
        metrics.observe("local_inference_input_chars", input_chars, labels)
        metrics.observe("local_inference_batch_size", len(request.documents), labels)
        metrics.observe("local_inference_rerank_candidates", len(request.documents), labels)
        raise

    def run_predict() -> dict[str, Any]:
        model = registry.get_cross_encoder()
        pairs = [(request.query, doc) for doc in request.documents]
        started = time.time()
        kwargs: dict[str, Any] = {}
        if request.normalize:
            kwargs["activation_fn"] = torch.nn.Sigmoid()
        with torch.inference_mode():
            scores = model.predict(pairs, **kwargs)
        elapsed_ms = round((time.time() - started) * 1000, 2)
        raw_scores = np.asarray(scores, dtype=np.float32).reshape(-1).tolist()
        ranked = sorted(
            [
                {"index": idx, "score": float(score), "document": request.documents[idx]}
                for idx, score in enumerate(raw_scores)
            ],
            key=lambda item: item["score"],
            reverse=True,
        )
        return {"model": RESOLVED_RERANKER_MODEL_NAME, "elapsed_ms": elapsed_ms, "results": ranked}

    return run_with_guard(
        "rerank",
        RESOLVED_RERANKER_MODEL_NAME,
        caller,
        input_chars,
        len(request.documents),
        len(request.documents),
        run_predict,
    )


@app.get("/metrics")
async def prometheus_metrics() -> Response:
    data = await asyncio.to_thread(metrics.prometheus, guardrails)
    return Response(data, media_type="text/plain; version=0.0.4")
