"""RPC-local CPU serving for the three Hindsight model artifacts."""
import os
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field
import torch
import uvicorn
from hindsight_decision import DecisionModel
from hindsight_decision.server import app as decision_app
from sentence_transformers import CrossEncoder, SentenceTransformer

if __package__:
    from .memory_admission import MemoryAdmission
    from .memory_status import DECISION_MODEL, DECISION_REVISION, RERANK_MODEL
else:
    from memory_admission import MemoryAdmission
    from memory_status import DECISION_MODEL, DECISION_REVISION, RERANK_MODEL


MODELS = Path(os.getenv("LOCAL_INFERENCE_DATA_ROOT", "/mnt/data/local-inference")) / "models"
DECISION = MODELS / f'hs-decide-1-flash-{DECISION_REVISION[:12]}'
RERANKER = MODELS / 'hs-rerank-1-927f5be31280'
EMBEDDER = MODELS / 'hs-embed-1-3164caa4db95'
CONTEXT_LIMIT = 8192
THREADS = int(os.getenv('HINDSIGHT_CPU_THREADS', '8'))


class RerankBody(BaseModel):
    query: str
    texts: list[str] = Field(min_length=1, max_length=16)


class EmbedBody(BaseModel):
    input: str | list[str]
    model: str = 'hindsight-ai/hs-embed-1'


def create_server() -> FastAPI:
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    decider = DecisionModel.from_pretrained(str(DECISION), device='cpu', dtype='float32',
                                           max_request_tokens=CONTEXT_LIMIT)
    reranker = CrossEncoder(str(RERANKER), device='cpu', local_files_only=True)
    embedding = SentenceTransformer(str(EMBEDDER), device='cpu', local_files_only=True)
    admission = MemoryAdmission()
    service = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    service.add_middleware(admission.middleware)

    @service.get('/metrics')
    async def metrics():
        return admission.metrics()

    @service.get('/retrieval/info')
    async def retrieval_info():
        return {
            'model_id': RERANK_MODEL,
            'embedding_model': 'hindsight-ai/hs-embed-1',
            'decision_model': DECISION_MODEL,
            'decision_revision': DECISION_REVISION,
        }

    @service.post('/retrieval/rerank')
    def rerank(body: RerankBody):
        pairs = [(body.query, document) for document in body.texts]
        scores = reranker.predict(pairs, batch_size=8, show_progress_bar=False)
        rows = [{'index': index, 'score': float(score)} for index, score in enumerate(scores)]
        return sorted(rows, key=lambda item: item['score'], reverse=True)

    @service.post('/retrieval/v1/embeddings')
    def embed(body: EmbedBody):
        texts = [body.input] if isinstance(body.input, str) else body.input
        vectors = embedding.encode(texts, batch_size=8, normalize_embeddings=True, show_progress_bar=False)
        return {
            'object': 'list', 'model': 'hindsight-ai/hs-embed-1',
            'data': [{'object': 'embedding', 'index': i, 'embedding': vector.tolist()}
                     for i, vector in enumerate(vectors)],
            'usage': {'prompt_tokens': 0, 'total_tokens': 0},
        }

    service.mount('/', decision_app(decider, str(DECISION), DECISION_REVISION,
                                    os.environ['HINDSIGHT_API_DECISION_MODEL_API_KEY']))
    return service


if __name__ == '__main__':
    uvicorn.run(create_server(), host='127.0.0.1', port=int(os.getenv("LOCAL_INFERENCE_DECISION_PORT", "18206")), log_level='info', access_log=False)
