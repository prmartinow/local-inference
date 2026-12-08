"""Measure dense CPU embedding backends on the same mixed query and indexing workload."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import resource
import threading
import time
from urllib.request import Request, urlopen

import numpy as np


def encoder(backend, model_dir, threads, port):
    if backend in {"tei", "llama"}:
        if not port:
            raise ValueError("specify an isolated loopback port")
        def encode(texts):
            if backend == "tei":
                path, body = "/embed", {"inputs": texts, "normalize": True}
            else:
                path = "/v1/embeddings"
                body = {"input": texts, "model": "nemotron-3.5-embed-1b-q8_0"}
            req = Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=120) as response:
                data = json.load(response)
            if backend == "tei":
                return np.asarray(data, dtype=np.float32)
            vectors = np.array([row["embedding"][:1536] for row in sorted(data["data"], key=lambda r: r["index"])],
                               dtype=np.float32)
            return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        return encode
    if backend == "torch":
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        model = SentenceTransformer(
            str(model_dir), device="cpu", local_files_only=True,
            model_kwargs={"torch_dtype": torch.bfloat16}, tokenizer_kwargs={"padding_side": "left"},
        )
        return lambda texts: model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    import onnxruntime as ort
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, padding_side="left")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(model_dir / "onnx/model.onnx"), options, providers=["CPUExecutionProvider"])
    names = {field.name for field in session.get_inputs()}

    def encode(texts):
        tokens = tokenizer(texts, padding=True, truncation=True, max_length=8192, return_tensors="np")
        vectors, = session.run(["sentence_embedding"], {k: v for k, v in tokens.items() if k in names})
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    return encode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("torch", "onnx", "tei", "llama"))
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--port", type=int)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--fixture", type=Path, default=Path(__file__).with_name("retrieval-fixture.json"))
    args = parser.parse_args()
    if min(args.threads, args.rounds) < 1:
        parser.error("threads and rounds must be positive")
    pairs = json.loads(args.fixture.read_text())
    queries = [q for q, _ in pairs]
    docs = [" ".join([d] * (1 + 3 * (i % 4))) for i, (_, d) in enumerate(pairs)]
    if args.backend == "llama":
        queries = ["query: " + q for q in queries]
        docs = ["passage: " + d for d in docs]
    encode = encoder(args.backend, args.model_dir, args.threads, args.port)
    encode(queries[:1])
    sync = threading.Barrier(2)
    durations = []

    def search():
        sync.wait()
        for _ in range(args.rounds):
            vectors = []
            for q in queries:
                t = time.perf_counter()
                vectors.append(encode([q])[0])
                durations.append(time.perf_counter() - t)
        return np.stack(vectors)

    def index():
        sync.wait()
        t = time.perf_counter()
        for _ in range(args.rounds):
            vectors = np.concatenate([encode(docs[i:i + 4]) for i in range(0, len(docs), 4)])
        return vectors, time.perf_counter() - t

    cpu = time.process_time()
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.submit(search), pool.submit(index)
        q, (d, indexing_time) = a.result(), b.result()
    assert q.shape == d.shape == (len(pairs), 1536 if args.backend == "llama" else 1024)
    assert np.isfinite(q).all() and np.isfinite(d).all()
    if args.reference and args.output.resolve() == args.reference.resolve():
        parser.error("output would overwrite reference vectors")
    np.savez(args.output, query=q, doc=d)
    result = dict(backend=args.backend, threads=args.threads, queries=len(durations),
                  documents=len(docs) * args.rounds, query_p95_ms=1000 * float(np.percentile(durations, 95)),
                  index_docs_s=args.rounds * len(docs) / indexing_time, cpu_seconds=time.process_time() - cpu,
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    with np.load(args.reference or args.output) as ref:
        original = (ref["query"] @ ref["doc"].T).argmax(axis=1)
        for label, scores in (("cross", q @ ref["doc"].T), ("candidate_index", ref["query"] @ d.T)):
            ranking = np.argsort(-scores, axis=1)
            ranks = (ranking == np.arange(len(queries))[:, None]).argmax(axis=1) + 1
            discounts = np.where(ranks <= 10, 1 / np.log2(1 + ranks), 0)
            result[f"{label}_ndcg_at_10"] = float(np.mean(discounts))
            result[f"{label}_top1_agreement"] = float(np.mean(ranking[:, 0] == original))
        result["minimum_query_cosine"] = float(np.min(np.sum(q * ref["query"], axis=1)))
        result["minimum_document_cosine"] = float(np.min(np.sum(d * ref["doc"], axis=1)))
    if args.backend in {"tei", "llama"}:
        # Remote runtime memory/CPU belong to its own process or container.
        result.pop("cpu_seconds")
        result.pop("peak_rss_mib")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
