import asyncio
import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import anyio
import httpx
from fastapi import HTTPException

from local_inference import inference


class GuardrailTests(unittest.TestCase):
    def test_zero_queue_admits_all_idle_slots_and_rejects_excess(self):
        guard = inference.Guardrail("test", 2, 0, None)
        with guard.slot(), guard.slot():
            with self.assertRaises(HTTPException) as error, guard.slot():
                self.fail("over-capacity work was admitted")
            self.assertEqual(error.exception.status_code, 429)
            self.assertEqual(guard.snapshot()["active"], 2)
            self.assertEqual(guard.snapshot()["waiting"], 0)
        with guard.slot():
            self.assertEqual(guard.snapshot()["active"], 1)

    def test_queued_work_proceeds_after_active_request_fails(self):
        guard = inference.Guardrail("test", 1, 1, 5)

        def wait_for_slot():
            with guard.slot({"caller": "queued"}):
                return guard.snapshot()

        with ThreadPoolExecutor(max_workers=1) as pool:
            with self.assertRaisesRegex(RuntimeError, "worker failed"), guard.slot():
                waiter = pool.submit(wait_for_slot)
                deadline = time.monotonic() + 3
                while not guard.snapshot()["waiting"] and time.monotonic() < deadline:
                    time.sleep(0.001)
                self.assertEqual(guard.snapshot()["waiting"], 1)
                with self.assertRaises(HTTPException) as error, guard.slot():
                    self.fail("over-capacity work was admitted")
                self.assertEqual(error.exception.status_code, 429)
                raise RuntimeError("worker failed")
            admitted = waiter.result(timeout=3)
        self.assertEqual(admitted["waiting"], 0)
        self.assertEqual(admitted["active"], 1)
        self.assertEqual(admitted["active_requests"][0]["caller"], "queued")
        self.assertEqual(guard.snapshot()["active_requests"], [])

    def test_wait_timeout_frees_queue_capacity(self):
        guard = inference.Guardrail("test", 1, 1, 0.01)
        with guard.slot():
            for _ in range(2):
                with self.assertRaises(HTTPException) as error, guard.slot():
                    self.fail("over-capacity work was admitted")
                self.assertEqual(error.exception.status_code, 503)
                self.assertEqual(guard.snapshot()["waiting"], 0)


class EmbeddingAdmissionTests(unittest.TestCase):
    def test_rejected_embed_requests_do_not_load_a_model(self):
        guard = inference.Guardrail("embed", 1, 0, None)
        requests = [
            (inference.embed, inference.EmbeddingRequest(inputs=["sample"])),
            (inference.openai_embeddings, inference.OpenAIEmbeddingRequest(input="sample")),
            (inference.warmup, inference.WarmupRequest(models=["text"])),
        ]
        with (
            patch.dict(inference.guardrails, embed=guard),
            patch.object(inference.registry, "get_sentence_transformer") as load,
            guard.slot(),
        ):
            for handler, request in requests:
                with self.subTest(handler=handler.__name__):
                    with self.assertRaises(HTTPException) as error:
                        handler(request, None)
                    self.assertEqual(error.exception.status_code, 429)
            load.assert_not_called()

    def test_health_shows_admitted_cold_load_before_publication(self):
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
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            request = inference.OpenAIEmbeddingRequest(input="sample")
            result = pool.submit(inference.openai_embeddings, request, None)
            try:
                self.assertTrue(loading.wait(3))
                health = pool.submit(inference.health_snapshot).result(timeout=3)
                self.assertEqual(health["loaded"], {})
                self.assertEqual(health["guardrails"]["embed"]["active"], 1)
            finally:
                finish.set()
            self.assertEqual(result.result(timeout=3)["data"][0]["embedding"], [1.0])
            self.assertIn(inference.RESOLVED_TEXT_MODEL_NAME, inference.registry.loaded())


class DiagnosticsTests(unittest.IsolatedAsyncioTestCase):
    async def test_health_and_metrics_respond_while_inference_workers_are_occupied(self):
        guard = inference.Guardrail("embed", 1, 1, None)
        finish = threading.Event()

        def encode(*args, **kwargs):
            if not finish.wait(10):
                raise RuntimeError("timed out waiting for diagnostics")
            return [[1.0]]

        # Two requests fill the framework pool: one encoding and one in the queue.
        limiter = anyio.to_thread.current_default_thread_limiter()
        previous_limit = limiter.total_tokens
        self.addCleanup(setattr, limiter, "total_tokens", previous_limit)
        limiter.total_tokens = 2
        transport = httpx.ASGITransport(app=inference.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            with (
                patch.dict(inference.guardrails, embed=guard),
                patch.object(inference.registry, "get_sentence_transformer", return_value=SimpleNamespace(encode=encode)),
            ):
                jobs = [asyncio.create_task(client.post("/embed", json={"inputs": ["test"]})) for _ in range(2)]
                try:
                    async with asyncio.timeout(3):
                        while guard.snapshot()["waiting"] != 1:
                            await asyncio.sleep(0.001)
                        self.assertEqual(limiter.borrowed_tokens, 2)
                        health, metrics = await asyncio.gather(client.get("/healthz"), client.get("/metrics"))
                    self.assertEqual(health.status_code, 200)
                    self.assertEqual(health.json()["guardrails"]["embed"]["waiting"], 1)
                    self.assertEqual(metrics.status_code, 200)
                    self.assertIn('local_inference_guardrail_active{operation="embed"} 1', metrics.text)
                finally:
                    finish.set()
                    responses = await asyncio.gather(*jobs)
                self.assertEqual([res.status_code for res in responses], [200, 200])


if __name__ == "__main__":
    unittest.main()
