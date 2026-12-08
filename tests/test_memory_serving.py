import asyncio
import ssl
import subprocess
import sys
import tempfile
import httpx
from fastapi import HTTPException
import unittest
from pathlib import Path
from unittest.mock import patch

from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from local_inference import memory_relay, memory_status, nemotron_embeddings
from local_inference.memory_admission import MemoryAdmission


def make_test_tls_contexts(folder):
    # This disposable self-signed loopback identity is trusted by both test peers only.
    crt, key = str(folder / "test.crt"), str(folder / "test.key")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "ec",
                    "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes", "-days", "1",
                    "-subj", "/CN=localhost", "-addext", "subjectAltName=IP:127.0.0.1",
                    "-keyout", key, "-out", crt], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    server = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    server.load_cert_chain(crt, key)
    server.load_verify_locations(crt)
    server.verify_mode = ssl.CERT_REQUIRED
    client = ssl.create_default_context(cafile=crt)
    client.load_cert_chain(crt, key)
    return server, client


class MemoryReadinessTests(unittest.IsolatedAsyncioTestCase):
    async def test_adapter_readiness_checks_the_native_model_identity(self):
        native = {"id": nemotron_embeddings.MODEL, "meta": {"n_embd": 2048}}

        async def handler(request):
            body = {"status": "ok"} if request.url.path == "/health" else {"data": [native]}
            return httpx.Response(200, json=body)

        async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as probes:
            with patch.object(nemotron_embeddings.app.state, "probes", probes, create=True):
                self.assertEqual((await nemotron_embeddings.health())["dimensions"], 1536)
                native["id"] = "unexpected"
                with self.assertRaises(HTTPException) as fail:
                    await nemotron_embeddings.health()
                self.assertEqual(fail.exception.status_code, 503)

    async def test_real_guest_tls_probes_and_independent_capabilities_under_load(self):
        started = asyncio.Queue()
        release = asyncio.Event()
        info = {"model_id": memory_status.RERANK_MODEL,
                "decision_model": memory_status.DECISION_MODEL, "decision_revision": memory_status.DECISION_REVISION}
        embedding_ok = True
        retrieval_ok = True
        observed_keys = []

        async def backend(request):
            if request.path == "/health":
                return web.json_response({"status": "ok", "model": memory_status.EMBED_MODEL, "dimensions": 1536},
                                         status=200 if embedding_ok else 503)
            if request.path == "/retrieval/info":
                return web.json_response(info, status=200 if retrieval_ok else 503)
            observed_keys.append((request.path, request.headers.get("Authorization")))
            await started.put(True)
            await release.wait()
            return web.json_response({"ok": True})

        api = web.Application()
        api.router.add_route("*", "/{path:.*}", backend)
        async with TestServer(api) as upstream:
            base = str(upstream.make_url("")).rstrip("/")
            folder = self.enterContext(tempfile.TemporaryDirectory())
            server_tls, guest_tls = make_test_tls_contexts(Path(folder))
            self.enterContext(patch.dict(memory_relay.ROUTES, {k: base for k in memory_relay.ROUTES}))
            relay = TestServer(memory_relay.create_app(allowed_guest="127.0.0.1", model_key="test-key"),
                               scheme="https")
            await relay.start_server(ssl=server_tls)
            self.addAsyncCleanup(relay.close)
            guest_app = memory_relay.create_app(guest_upstream=str(relay.make_url("")).rstrip("/"),
                                                guest_tls=guest_tls)
            async with TestServer(guest_app) as guest, ClientSession() as client:
                guest_base = str(guest.make_url("")).rstrip("/")
                async def post(path):
                    async with client.post(guest.make_url(path), json={"input": "test"},
                                           headers={"Authorization": "Bearer guest-secret"}) as response:
                        await response.read()
                        return response.status

                async def state():
                    return await asyncio.to_thread(memory_status.capability_status, guest_base, guest_base)

                work = [asyncio.create_task(post(path)) for path in
                        ["/v1/systemone", "/retrieval/rerank", "/v1/embeddings", "/v1/embeddings"]]
                try:
                    for _ in work:
                        await asyncio.wait_for(started.get(), 3)
                    self.assertEqual(await post("/v1/embeddings"), 429)
                    self.assertTrue(all((await state()).values()))
                    retrieval_ok = False
                    self.assertEqual(await state(), {"embeddings": True, "rerank": False, "decision": False})
                    retrieval_ok = True
                    embedding_ok = False
                    info["decision_revision"] = "previous"
                    self.assertEqual(await state(), {"embeddings": False, "rerank": True, "decision": False})
                    async with client.get(guest.make_url("/v1/models")) as response:
                        self.assertEqual(response.status, 404)
                finally:
                    release.set()
                    self.assertEqual(await asyncio.gather(*work), [200] * 4)
                for path, key in observed_keys:
                    self.assertEqual(key, "Bearer test-key" if path == "/v1/systemone" else None)


class MemoryAdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def test_disconnects_during_wait_and_native_execution(self):
        admission = MemoryAdmission()
        release = asyncio.Event()
        entries = asyncio.Queue()
        async def run(scope, receive, send):
            self.assertEqual((await receive())["type"], "http.request")
            await entries.put(scope["path"])
            await release.wait()
            await send({"type": "http.response.start", "status": 200})
            await send({"type": "http.response.body", "body": b"ok"})

        async def ignore(message):
            pass

        async def launch(path):
            messages = asyncio.Queue()
            await messages.put({"type": "http.request", "body": b"one", "more_body": False})
            task = asyncio.create_task(admission.middleware(run)(
                {"type": "http", "method": "POST", "path": path}, messages.get, ignore))
            return task, messages

        first, first_inbox = await launch("/v1/systemone")
        self.assertEqual(await entries.get(), "/v1/systemone")
        second, second_inbox = await launch("/retrieval/rerank")
        await second_inbox.put({"type": "http.disconnect"})
        await asyncio.wait_for(second, 1)
        self.assertEqual(admission.routes["rerank"]["disconnected_total"], 1)
        await first_inbox.put({"type": "http.disconnect"})
        first.cancel()
        third, _ = await launch("/retrieval/rerank")
        await asyncio.sleep(.02)
        self.assertTrue(entries.empty())
        self.assertEqual(admission.routes["decision"]["active"], 1)
        release.set()
        with self.assertRaises(asyncio.CancelledError):
            await first
        self.assertEqual(await asyncio.wait_for(entries.get(), 1), "/retrieval/rerank")
        await third
        self.assertEqual(admission.routes["decision"]["disconnected_total"], 1)
        self.assertEqual(admission.routes["rerank"]["execution_seconds_count"], 1)
        self.assertEqual(admission.routes["rerank"]["waiting"], 0)


if __name__ == "__main__":
    unittest.main()
