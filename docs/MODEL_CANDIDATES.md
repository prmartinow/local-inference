# Local Inference Model Candidates

Status: CPU-only candidate inventory for repo-analysis and related retrieval clients
Last checked: 2026-07-28

This is the canonical model candidate list for `local-inference`. It records
models that may be downloaded, benchmarked, or served by the shared model layer.
Adding a model here does not authorize downloading or serving it. The candidate
manifest and download units remain explicit operational controls.

## Selection

First evaluation pair:

- Embedding: [CodeRankEmbed](https://huggingface.co/nomic-ai/CodeRankEmbed), 137M
- Reranker: [Ettin-reranker-17M-v1](https://huggingface.co/cross-encoder/ettin-reranker-17m-v1), 16.8M

The first benchmark must compare these against lexical, symbol, Tree-sitter,
ctags, SCIP, graph, and existing dense baselines. Dense retrieval is a
candidate generator, not a replacement for structured code intelligence.

## Code Embedding Candidates

| Priority | Model | Lab | Release evidence | Size / input | License | Local-inference role |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | [CodeRankEmbed](https://huggingface.co/nomic-ai/CodeRankEmbed) | Nomic AI / CoRNStack | 2024-12-01 | 137M / 8,192 tokens | MIT | First CPU single-vector benchmark; model card reports CodeSearchNet MRR 77.9 and CoIR NDCG@10 60.1 |
| 2 | [SFR-Embedding-Code-400M_R](https://huggingface.co/Salesforce/SFR-Embedding-Code-400M_R) | Salesforce AI Research | 2024-11-19 | 400M / 8,192 tokens | CC-BY-NC-4.0, research-use release | Quality/cost comparison after CodeRankEmbed |
| 3 | [C2LLM-0.5B](https://huggingface.co/codefuse-ai/C2LLM-0.5B) | CodeFuse AI | 2025-12-24 paper; early 2026 model | 0.5B / verify effective limit | Apache-2.0 | Newer code-specific quality candidate; measure CPU throughput first |
| 4 | [Jina embeddings v2 base code](https://huggingface.co/jinaai/jina-embeddings-v2-base-code) | Jina AI | 2024-02-05 | 161M / 8,192 tokens | Apache-2.0 | Small multilingual code baseline |
| 5 | [CodeSage-small-v2](https://huggingface.co/codesage/codesage-small-v2) | AWS / Amazon Science | Approx 2024-12 for v2 | 130M / verify effective limit | Apache-2.0 | Stable clean-license baseline |
| 6 | [Jina code embeddings 0.5B](https://huggingface.co/jinaai/jina-code-embeddings-0.5b) | Jina AI | 2025-09-01 | 0.5B / 32,768 tokens | CC-BY-NC-4.0 | Modern noncommercial comparison; heavier CPU path |
| 7 | [LateOn-Code-edge](https://huggingface.co/lightonai/LateOn-Code-edge-pretrain) and [LateOn-Code](https://huggingface.co/lightonai/LateOn-Code-pretrain) | LightOn AI | 2026-02-12 | About 17M / 130M; late interaction | Verify final checkpoint | Separate multi-vector retrieval experiment, not a dense drop-in |
| 8 | [SweRankEmbed-Small](https://huggingface.co/Salesforce/SweRankEmbed-Small) | Salesforce | 2025-05-07 | 137M / 8,192 tokens | CC-BY-NC-4.0 | Issue or bug report to file/function localization |
| 9 | [potion-code-16M](https://huggingface.co/minishlab/potion-code-16M) | MinishLab | 2026; exact release date to verify | 16M / static 256-d vector | MIT; verify checkpoint terms | Speed-floor baseline |
| 10 | [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | Alibaba / Qwen | 2025-06-05 | 0.6B / 32K advertised | Apache-2.0 | Smaller Qwen sanity check only |
| 11 | [BGE-Code-v1](https://huggingface.co/BAAI/bge-code-v1) | BAAI | 2025-05-19 | 1.5B / verify effective limit | Apache-2.0 | Quality reference; not first CPU exhaustive model |
| Watch | F2LLM-v2 small sizes | CodeFuse AI | 2026 family, approx Mar-May | 80M / 160M / 330M / 0.6B | Verify checkpoint terms | General multilingual candidates; not clearly code-first |

## CPU Reranker Candidates

Reranking is a bounded second-stage operation. Evaluate the models over top-20
and top-50 candidates after lexical, dense, symbol, or graph retrieval. The
relevant task is code-search candidate ranking, not generic MS MARCO ranking.

| Priority | Model | Lab | Release evidence | Size / input | License | Local-inference role |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | [Ettin-reranker-17M-v1](https://huggingface.co/cross-encoder/ettin-reranker-17m-v1) | Hugging Face / JHU CLSP | 2026-05-19 | 16.8M / max 7,999 tokens on card | Apache-2.0 | First CPU reranker and default bounded comparison |
| 2 | [Ettin-reranker-32M-v1](https://huggingface.co/cross-encoder/ettin-reranker-32m-v1) | Hugging Face / JHU CLSP | 2026-05-19 | 32M / verify effective limit | Apache-2.0 | Quality/latency middle option |
| 3 | [Ettin-reranker-68M-v1](https://huggingface.co/cross-encoder/ettin-reranker-68m-v1) | Hugging Face / JHU CLSP | 2026-05-19 | 68M / verify effective limit | Apache-2.0 | Upper CPU mode for top-20 or offline runs |
| 4 | [Jina-reranker-v1-tiny-en](https://huggingface.co/jinaai/jina-reranker-v1-tiny-en) and [turbo-en](https://huggingface.co/jinaai/jina-reranker-v1-turbo-en) | Jina AI | 2024-04-18 | 33M / 37.8M; verify limit | Apache-2.0 | Small generic CPU baseline |
| 5 | [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) | Sentence Transformers / Microsoft ecosystem | Older | About 22M; generic passage ranking | Apache-2.0 | Cheap sanity baseline |
| 6 | Custom CodeBERT cross-encoder | Microsoft lineage plus local fine-tuning | 2020-02-19 backbone | About 125M | Check derived-model terms | Future code-aware reranker trained on local labels |
| 7 | [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | Alibaba / Qwen | 2025-06-05 | 0.6B / 32K advertised | Apache-2.0 | Slow top-20 or offline comparison only |
| 8 | [BGE-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | BAAI | 2024 family | 568M / 8K advertised | Apache-2.0 | Multilingual quality reference; CPU-borderline |
| Watch | [Jina-reranker-v2-base-multilingual](https://huggingface.co/jinaai/jina-reranker-v2-base-multilingual) | Jina AI | 2024-06-25 | 278M; verify limit | CC-BY-NC-4.0; GPU-oriented/deprecated | Noncommercial multilingual comparison only |

Do not use Qwen3-Reranker-8B, CodeRankLLM, SweRankLLM, or the 4B CoREB
reranker as CPU defaults. They are teacher or offline-quality-ceiling options.

## Evidence And Evaluation

- [CoIR](https://arxiv.org/abs/2407.02883): broad code information retrieval.
- [CoREB](https://arxiv.org/abs/2605.04615): code retrieval and reranking across text-to-code, code-to-code, and code-to-text.
- [CORE-Bench](https://arxiv.org/abs/2606.11864): agentic repository retrieval, issue-to-edit localization, and broader context.
- [CodeSearchNet](https://github.com/github/CodeSearchNet): older function-level baseline and relevance data.
- [Repository-level Code Search with Neural Retrieval Methods](https://arxiv.org/abs/2502.07067): staged lexical retrieval, neural reranking, and max-p aggregation.
- [cAST](https://arxiv.org/html/2506.15655v1) and [the 2026 chunking study](https://arxiv.org/abs/2605.04763): structural and sliding-window chunking evidence.

Required measurements:

- file and symbol Recall@20/50;
- chunk Recall@50/100, MRR, and nDCG@10;
- edited-file/function recall;
- p50/p95 query latency;
- embedding chunks per second and incremental re-embedding time;
- reranker pairs per second at top-20 and top-50;
- index size and embedding storage per million chunks.

Run lexical-only, dense-only, lexical+dense RRF, lexical+dense+symbols,
lexical+dense+symbols+graph, and the same configurations with no reranker,
Ettin-17M, and selected comparison rerankers. Repository-local labels are
authoritative; public benchmark scores only set evaluation order.

## Ownership And Operations

Model downloads, caches, model-loading code, CPU policy, health/metrics, and
inference routes belong here. Repo-analysis and other clients call the API.
Do not add these candidates to the operational download manifest until a
benchmark selects them. Slow embedding and reranking calls remain batch or
bounded API operations with no client, shell, or queue timeout while work is
active; use `/healthz`, `/metrics`, and progress state to determine health.
