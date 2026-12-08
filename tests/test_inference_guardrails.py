import asyncio
import sys
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import anyio
import httpx
from fastapi import HTTPException, Request

from local_inference import inference


async def wait_for_waiters(guard, count):
    async with asyncio.timeout(3):
        while guard.snapshot()["waiting"] != count:
            await asyncio.sleep(.001)


class GuardrailTests(unittest.IsolatedAsyncioTestCase):
    async def test_zero_queue_admits_all_idle_slots_and_rejects_excess(self):
        guard = inference.Guardrail("test", 2, 0, None)
        first = await guard.acquire({})
        second = await guard.acquire({})
        with self.assertRaises(HTTPException) as error:
            await guard.acquire({})
        self.assertEqual(error.exception.status_code, 429)
        self.assertEqual(guard.snapshot()["active"], 2)
        self.assertEqual(guard.snapshot()["waiting"], 0)
        guard.release(first)
        guard.release(second)
        guard.release(await guard.acquire({}))

    async def test_cancelled_reservation_passes_capacity_to_next_waiter(self):
        guard = inference.Guardrail("test", 1, 2, None)
        first = await guard.acquire({})
        abandoned = asyncio.create_task(guard.acquire({}))
        last = asyncio.create_task(guard.acquire({"caller": "queued"}))
        await wait_for_waiters(guard, 2)
        guard.release(first)
        abandoned.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await abandoned
        admitted = await asyncio.wait_for(last, 2)
        self.assertEqual(guard.snapshot()["active_requests"][0]["caller"], "queued")
        guard.release(admitted)
        self.assertEqual(guard.snapshot()["active_requests"], [])

    async def test_wait_timeout_frees_queue_capacity(self):
        guard = inference.Guardrail("test", 1, 1, 0.01)
        first = await guard.acquire({})
        for _ in range(2):
            with self.assertRaises(HTTPException) as error:
                await guard.acquire({})
            self.assertEqual(error.exception.status_code, 503)
            self.assertEqual(guard.snapshot()["waiting"], 0)
        guard.release(first)


class EmbeddingAdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def test_rejected_embed_requests_do_not_load_a_model(self):
        guard = inference.Guardrail("embed", 1, 0, None)
        occupied = await guard.acquire({})
        requests = [
            (inference.embed, inference.EmbeddingRequest(inputs=["sample"])),
            (inference.openai_embeddings, inference.OpenAIEmbeddingRequest(input="sample")),
            (inference.warmup, inference.WarmupRequest(models=["text"])),
        ]
        with (
            patch.dict(inference.guardrails, embed=guard),
            patch.object(inference.registry, "get_sentence_transformer") as load,
        ):
            for handler, request in requests:
                with self.subTest(handler=handler.__name__):
                    with self.assertRaises(HTTPException) as error:
                        await handler(request, None)
                    self.assertEqual(error.exception.status_code, 429)
            load.assert_not_called()
        guard.release(occupied)

    async def test_health_shows_admitted_cold_load_before_publication(self):
        loading = threading.Event()
        finish = threading.Event()

        def load(*args, **kwargs):
            loading.set()
            if not finish.wait(5):
                raise RuntimeError("timed out waiting for health check")
            return SimpleNamespace(encode=lambda inputs, **kwargs: [[1.0] for _ in inputs])

        guard = inference.Guardrail("embed", 1, 0, None)
        with (
            TemporaryDirectory() as model_dir,
            patch.object(inference, "TEXT_MODEL_DIR", Path(model_dir)),
            patch.object(inference, "registry", inference.ModelRegistry()),
            patch.dict(inference.guardrails, embed=guard),
            patch.dict(sys.modules, sentence_transformers=SimpleNamespace(SentenceTransformer=load)),
        ):
            request = inference.OpenAIEmbeddingRequest(input="sample")
            result = asyncio.create_task(inference.openai_embeddings(request, None))
            try:
                self.assertTrue(await asyncio.to_thread(loading.wait, 3))
                health = await asyncio.wait_for(inference.healthz(), 3)
                self.assertEqual(health["loaded"], {})
                self.assertEqual(health["guardrails"]["embed"]["active"], 1)
            finally:
                finish.set()
            self.assertEqual((await result)["data"][0]["embedding"], [1.0])
            self.assertIn(inference.RESOLVED_TEXT_MODEL_NAME, inference.registry.loaded())


class DiagnosticsTests(unittest.IsolatedAsyncioTestCase):
    async def test_full_embedding_lane_leaves_web_threads_and_reranker_available(self):
        guard = inference.Guardrail("embed", 1, 1, None)
        finish = threading.Event()

        def encode(*args, **kwargs):
            if not finish.wait(10):
                raise RuntimeError("timed out waiting for diagnostics")
            return [[1.0]]

        limiter = anyio.to_thread.current_default_thread_limiter()
        previous_limit = limiter.total_tokens
        self.addCleanup(setattr, limiter, "total_tokens", previous_limit)
        limiter.total_tokens = 2
        transport = httpx.ASGITransport(app=inference.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            with (
                patch.dict(inference.guardrails, embed=guard),
                patch.object(inference.registry, "get_sentence_transformer", return_value=SimpleNamespace(encode=encode)),
                patch.object(inference.registry, "get_cross_encoder",
                             return_value=SimpleNamespace(predict=lambda pairs, **kw: [1.] * len(pairs))),
                patch.object(inference, "metrics", inference.InferenceMetrics()),
            ):
                jobs = [asyncio.create_task(client.post("/embed", json={"inputs": ["test"]})) for _ in range(2)]
                try:
                    async with asyncio.timeout(3):
                        while guard.snapshot()["waiting"] != 1:
                            await asyncio.sleep(0.001)
                        self.assertEqual(limiter.borrowed_tokens, 0)
                        health, metrics, rerank, excess = await asyncio.gather(
                            client.get("/healthz"), client.get("/metrics"),
                            client.post("/rerank", json={"query": "q", "documents": ["d"]}),
                            client.post("/embed", json={"inputs": ["busy"]}),
                        )
                    self.assertEqual(rerank.status_code, 200)
                    self.assertEqual(excess.status_code, 429)
                    self.assertEqual(health.status_code, 200)
                    self.assertEqual(health.json()["guardrails"]["embed"]["waiting"], 1)
                    self.assertEqual(metrics.status_code, 200)
                    self.assertIn('local_inference_guardrail_active{operation="embed"} 1', metrics.text)
                finally:
                    finish.set()
                    responses = await asyncio.gather(*jobs)
                self.assertEqual([res.status_code for res in responses], [200, 200])
                text = (await client.get("/metrics")).text
                self.assertIn('local_inference_execution_seconds_count{operation="embed",workload="interactive"} 2', text)
                self.assertIn('local_inference_admission_wait_seconds_count{operation="embed",workload="interactive"} 3', text)
                self.assertIn("local_inference_input_count_sum", text)

    async def test_queued_disconnect_and_cancelled_running_request_have_distinct_ownership(self):
        guard = inference.Guardrail("embed", 1, 1, None)
        started = threading.Event()
        finish = threading.Event()
        calls = []

        def encode(inputs, **kwargs):
            calls.extend(inputs)
            started.set()
            if not finish.wait(5):
                raise RuntimeError("test timed out")
            return [[1.]] * len(inputs)

        incoming = asyncio.Queue()
        request = Request({"type": "http", "path": "/embed", "headers": []}, incoming.get)
        body = inference.EmbeddingRequest(inputs=["abandoned"])
        with (
            patch.dict(inference.guardrails, embed=guard),
            patch.object(inference.registry, "get_sentence_transformer", return_value=SimpleNamespace(encode=encode)),
        ):
            active = asyncio.create_task(inference.embed(inference.EmbeddingRequest(inputs=["running"]), None))
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 2))
                queued = asyncio.create_task(inference.embed(body, request))
                await wait_for_waiters(guard, 1)
                await incoming.put({"type": "http.disconnect"})
                with self.assertRaises(HTTPException) as error:
                    await asyncio.wait_for(queued, 2)
                self.assertEqual(error.exception.status_code, 499)
                self.assertEqual(guard.snapshot()["waiting"], 0)
                active.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await active
                self.assertEqual(guard.snapshot()["active"], 1)
                next_job = asyncio.create_task(inference.embed(inference.EmbeddingRequest(inputs=["next"]), None))
                await wait_for_waiters(guard, 1)
                self.assertEqual(calls, ["running"])
            finally:
                finish.set()
            await asyncio.wait_for(next_job, 2)
            self.assertEqual(calls, ["running", "next"])
            self.assertEqual(guard.snapshot()["active"], 0)

    async def test_model_failure_releases_capacity_and_input_count_is_not_minibatch_size(self):
        metrics = inference.InferenceMetrics()
        guard = inference.Guardrail("embed", 1, 0, None)
        with (
            patch.object(inference, "metrics", metrics), patch.dict(inference.guardrails, embed=guard),
            patch.object(inference.registry, "get_sentence_transformer", side_effect=ValueError("broken model")),
        ):
            with self.assertRaisesRegex(ValueError, "broken model"):
                await inference.embed(inference.EmbeddingRequest(inputs=["a", "b"], batch_size=16), None)
        self.assertEqual(guard.snapshot()["active"], 0)
        sums = {m["name"]: m["sum"] for m in metrics.snapshot()["observations"]}
        self.assertEqual(sums["local_inference_input_count"], 2)
        self.assertEqual(sums["local_inference_batch_size"], 16)


if __name__ == "__main__":
    unittest.main()
