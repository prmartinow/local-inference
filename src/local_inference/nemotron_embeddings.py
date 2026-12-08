import asyncio
from base64 import b64encode
from contextlib import asynccontextmanager
import os

from fastapi import FastAPI, HTTPException
import httpx
import numpy as np
from pydantic import BaseModel, Field

MODEL = "nemotron-3.5-embed-1b-q8_0"
NATIVE_WIDTH = 2048
WIDTH = 1536


@asynccontextmanager
async def lifespan(app):
    upstream = "http://127.0.0.1:" + os.getenv("LOCAL_INFERENCE_LLAMA_PORT", "18208")
    async with (
        httpx.AsyncClient(base_url=upstream, timeout=httpx.Timeout(240, connect=3), trust_env=False) as client,
        httpx.AsyncClient(base_url=upstream, timeout=httpx.Timeout(2, pool=0.25), trust_env=False,
                          limits=httpx.Limits(max_connections=8)) as probes,
    ):
        app.state.llama = client
        app.state.probes = probes
        yield


app = FastAPI(lifespan=lifespan)


class EmbeddingsRequest(BaseModel):
    model: str
    input: str | list[str] = Field(repr=False)
    dimensions: int = WIDTH
    encoding_format: str = "float"


@app.get("/health")
async def health():
    try:
        # A healthy native listener alone is insufficient if it serves another checkpoint.
        async with asyncio.timeout(2):
            alive, models = await asyncio.gather(app.state.probes.get("/health"),
                                                 app.state.probes.get("/v1/models"))
            alive.raise_for_status()
            models.raise_for_status()
            loaded = models.json()["data"]
            if not any(row["id"] == MODEL and row["meta"]["n_embd"] == NATIVE_WIDTH for row in loaded):
                raise ValueError("Unexpected native model")
    except (httpx.HTTPError, TimeoutError, ValueError, KeyError, TypeError):
        raise HTTPException(503, "Embedding model is unavailable") from None
    return {"status": "ok", "model": MODEL, "dimensions": WIDTH}


@app.post("/v1/embeddings")
async def embeddings(request: EmbeddingsRequest):
    if (request.model, request.dimensions) != (MODEL, WIDTH) or request.encoding_format not in {"float", "base64"}:
        raise HTTPException(400, "Unsupported model, dimensions or encoding")
    inputs = [request.input] if isinstance(request.input, str) else request.input
    if not 1 <= len(inputs) <= 64:
        raise HTTPException(400, "Expected 1 to 64 input texts")

    # The NVIDIA retrieval template escapes opening special-token delimiters.
    rendered = [s.replace("[", "[\u200c").replace("<", "<\u200c") for s in inputs]
    try:
        response = await app.state.llama.post("/v1/embeddings", json={"model": MODEL, "input": rendered})
        response.raise_for_status()
        result = response.json()
        rows = sorted(result["data"], key=lambda row: row["index"])
        native = np.asarray([row["embedding"] for row in rows], dtype=np.float32)
        if native.shape != (len(inputs), NATIVE_WIDTH) or [r["index"] for r in rows] != list(range(len(inputs))):
            raise ValueError("Invalid embedding response")
        # Nemotron supports Matryoshka truncation. Normalize in the returned space.
        vectors = native[:, :WIDTH].copy()
        norms = np.linalg.norm(vectors, axis=1)
        if not np.isfinite(norms).all() or np.any(norms <= 0):
            raise ValueError("Invalid embedding norm")
        vectors /= norms[:, None]
        usage = result["usage"]
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        raise HTTPException(502, "Embedding model failed to return valid vectors") from None
    encoded = (
        [b64encode(row.tobytes()).decode("ascii") for row in vectors.astype("<f4", copy=False)]
        if request.encoding_format == "base64"
        else vectors.tolist()
    )
    return {
        "object": "list",
        "model": MODEL,
        "data": [
            {"object": "embedding", "index": index, "embedding": vector}
            for index, vector in enumerate(encoded)
        ],
        "usage": usage,
    }
