# Model Service Architecture

## Direction

Model execution belongs in a shared local model-serving layer. Application services and batch jobs call that layer through an API; they do not own model weights, loading, concurrency, CPU thread policy, or retry policy.

## Serving paths

```mermaid
flowchart TB
    general["Application and batch clients"] --> api["General API 18200"]
    api --> queue["Bounded async queue per operation"]
    queue --> cpu["Admitted CPU workers and shared model cache"]
    rpc["RPC Hindsight"] --> decision["Decision and reranking 18206"]
    rpc --> adapter["1536-dimensional embedding adapter 18207"]
    guest["Guest Hindsight"] --> relay["Guest adapter and private mTLS relay"]
    relay --> decision
    relay --> adapter
    adapter --> native["Resident Nemotron llama.cpp runtime 18208"]
```

The general API owns loading, weights, CPU scheduling and metrics for its clients.
An embedding request waiting for capacity consumes a queue position. Each lane
dispatches admitted requests to its executor. Currently executing native code
keeps its slot until completion, including after a caller disconnects.

Applications may use the configurable text or visual embedding default or request
an exact model ID. Search and indexing clients persist the returned embedding
identity and their query/document prompt contracts. Moving a default or changing
encoders can require an index migration. The deployed BGE text vectors, general
Qwen visual vectors, and Hindsight Nemotron vectors occupy separate spaces.

The memory workers have independent systemd identities. Both Hindsight installations
use the same resident model instances and the guest keeps its own database and
application credentials. Inspect the embedding, reranking and decision readiness
on the actual caller path. See [release and recovery](MEMORY_SERVING.md) and
[the mixed CPU replay](../benchmarks/README.md).

## Operational Rules

- Slow transformer lanes have no queue timeout: text embedding, query embedding, batch embedding, rerank, VL embedding, and VL chat.
- Queue limits and concurrency limits are backpressure.
- `/healthz` exposes guardrail state so operators can see whether work is active, waiting, idle, or blocked.
- `/metrics` exposes counters and durations by operation, model, and caller.
- Clients should not retry a slow model request while the model may still be working on it.
- Host-specific paths, tokens, and model caches live in env files or ignored data directories, not in Git.
- Downloader scripts, Hugging Face cache setup, model-root paths, and
  candidate/evaluation model manifests live here rather than in client repos.
- PaddleOCR/PaddleX/PaddlePaddle installs and caches also live here rather than
  inside Web OSINT media workers.

## Migration Notes

The code was extracted from the Web OSINT Qwen inference service. During migration, the API accepts selected older `WEB_OSINT_*` environment names as fallbacks, but new deployments should use `LOCAL_INFERENCE_*` and the `local-inference.service` unit names.
