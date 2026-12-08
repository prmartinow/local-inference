# Mixed query and indexing replay

The fixture contains 12 labeled synthetic query and document pairs. Document lengths vary. The benchmark warms the backend and overlaps a stream of individual queries with batches of four documents. It saves query and document vectors and checks retrieval in both directions against a baseline. Each fixture has one relevant document per query. Supply `--fixture` for the same JSON format with domain examples. Use a fresh process for each configuration and the same CPU allocation for each comparison.

```sh
python benchmarks/compare_embeddings.py torch "$BGE_MODEL" /tmp/reference.npz
python benchmarks/compare_embeddings.py onnx "$BGE_MODEL" /tmp/onnx.npz --reference /tmp/reference.npz
python benchmarks/compare_embeddings.py tei "$BGE_MODEL" /tmp/tei.npz --port "$TEST_TEI_PORT" --reference /tmp/reference.npz
```

The PyTorch reference uses the service's bfloat16 weights, left padding, CLS pooling and normalization. The ONNX candidate uses the installed graph's sentence_embedding output, left padding and L2 normalization. The HTTP comparison uses a separately started, loopback-only TEI instance with an identical CPU mask. Report cgroup CPU and memory separately for servers outside the benchmark process. For Nemotron, run the pinned llama.cpp server on an isolated loopback port with mean pooling and use the `llama` backend. It adds the query/passage prefixes, takes the first 1536 dimensions and normalizes. Give each trial its own output path.

## Results on 8 December 2026

One AMD EPYC 7F72, 24 physical cores. The BGE comparison used four physical cores, 24 queries and 24 documents per trial, with two trials per backend. p95 is per individual query. Throughput is completed documents divided by indexing time. These synthetic results describe this mixed workload.

| Dense BGE backend | Query p95 | Documents/s | CPU time per trial | Peak memory |
|---|---:|---:|---:|---:|
| Current PyTorch bfloat16 | 934–1009 ms | 0.22–0.24 | 400–403 s | 3.59 GiB process RSS |
| Bundled float ONNX graph | 144–162 ms | 1.98–2.19 | 42–45 s | 1.94 GiB process RSS |
| TEI CPU 1.10, float32 CLS | 1702–1940 ms | 2.26–2.45 | 90 s across both trials | 10.32 GiB peak container memory including cache and startup |

ONNX query vectors found the original top document for all 12 reference queries against the existing PyTorch fixture index. In the reverse direction, two queries changed top result when the documents came from ONNX. nDCG@10 fell from 1.000 to 0.938 and the lowest cosine between matching document vectors was 0.647. Keep the current encoder for existing indexes. A separately identified candidate index and a larger domain evaluation are appropriate before a switch. TEI matched all fixture top results in both directions but had the slowest interactive p95. The TEI image digest was `sha256:65757d88b73e0a897d63716e4069116e90789b3dd7524dab420133f175e3718f`.

The Nemotron replay used the b12549 build, 16 physical cores, 48 synthetic queries and 48 documents per configuration. Each comparison kept the model, pooling, context and CPU mask fixed.

| Nemotron threads / slots | Query p95 | Documents/s | Peak RSS |
|---|---:|---:|---:|
| 16 / 8 | 986 ms | 4.19 | 5.25 GiB |
| 8 / 8 | 1892 ms | 1.86 | 5.26 GiB |
| 16 / 4 | 1306 ms | 3.49 | 5.26 GiB |

All three runs matched top results against the baseline. Keep 16 threads and eight slots. The live runtime exposes processing and deferred-request gauges on its loopback metrics endpoint.
