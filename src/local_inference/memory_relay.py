"""Private host relay and guest adapter for the Hindsight model transports."""
import asyncio
from ipaddress import ip_address
import logging
import os
from pathlib import Path
import ssl
from time import monotonic
from urllib.parse import urlsplit

from aiohttp import ClientError, ClientSession, ClientTimeout, TCPConnector, web


EMBEDDINGS = "http://127.0.0.1:" + os.getenv("LOCAL_INFERENCE_EMBEDDINGS_PORT", "18207")
RETRIEVAL = "http://127.0.0.1:" + os.getenv("LOCAL_INFERENCE_DECISION_PORT", "18206")
ROUTES = {
    ("GET", "/health"): EMBEDDINGS,
    ("GET", "/retrieval/info"): RETRIEVAL,
    ("POST", "/v1/embeddings"): EMBEDDINGS,
    ("POST", "/retrieval/rerank"): RETRIEVAL,
    ("POST", "/v1/systemone"): RETRIEVAL,
}


def create_app(*, allowed_guest=None, model_key=None, guest_upstream=None, guest_tls=None):
    """The guest passes only its client certificate. Only the host holds the model key."""
    guest = guest_upstream is not None
    if guest:
        url = urlsplit(guest_upstream)
        if (url.scheme != "https" or not url.hostname or url.username or url.password
                or url.path not in ("", "/") or url.query or url.fragment or not guest_tls):
            raise ValueError("Guest relay requires an HTTPS origin and a verified TLS context")
    elif not allowed_guest or not model_key:
        raise ValueError("Host relay requires an allowed guest and a model key")
    elif not ip_address(allowed_guest).is_private or ip_address(allowed_guest).is_unspecified:
        raise ValueError("Guest address must be a specific private address")

    app = web.Application(client_max_size=8 * 1024 * 1024)
    inference_slots = asyncio.Semaphore(4)
    probe_slots = asyncio.Semaphore(4)
    sessions = {}

    async def clients(app):
        inference_timeout = ClientTimeout(total=130, connect=6) if guest else ClientTimeout(total=125, connect=5)
        async with (
            ClientSession(timeout=inference_timeout, trust_env=False) as inference,
            ClientSession(timeout=ClientTimeout(total=4 if guest else 3), trust_env=False,
                          connector=TCPConnector(limit=4)) as probes,
        ):
            sessions.update(inference=inference, probes=probes)
            yield

    @web.middleware
    async def measure(request, handler):
        # Only fixed-route identifiers and bounded status values enter the journal.
        if (request.method, request.path) not in ROUTES or request.method != "POST":
            return await handler(request)
        started = monotonic()
        status = 500
        try:
            response = await handler(request)
            status = response.status
            return response
        except web.HTTPException as exc:
            status = exc.status
            raise
        except asyncio.CancelledError:
            status = 499
            raise
        finally:
            transport = request.transport
            departed = transport is None or transport.is_closing()
            logging.getLogger(__name__).info("lane=%s status=%s seconds=%.6f client_disconnected=%s",
                                            request.path, status, monotonic() - started, departed)

    async def forward(request):
        if not guest and request.remote != allowed_guest:
            raise web.HTTPForbidden()
        base = ROUTES.get((request.method, request.path))
        if not base:
            raise web.HTTPNotFound()
        if request.query_string:
            raise web.HTTPBadRequest()
        probe = request.method == "GET"
        if not probe and request.content_type != "application/json":
            raise web.HTTPUnsupportedMediaType()
        slots = probe_slots if probe else inference_slots
        if slots.locked():
            raise web.HTTPTooManyRequests()
        async with slots:
            headers = {"Content-Type": "application/json"}
            if not guest and request.path == "/v1/systemone":
                headers["Authorization"] = "Bearer " + model_key
            session = sessions["probes" if probe else "inference"]
            upstream = guest_upstream.rstrip("/") if guest else base
            try:
                async with session.request(
                    request.method, upstream + request.path,
                    data=None if probe else await request.read(), headers=headers,
                    ssl=guest_tls if guest else True, allow_redirects=False,
                ) as result:
                    return web.Response(status=result.status, body=await result.read(), content_type="application/json")
            except (ClientError, TimeoutError):
                raise web.HTTPServiceUnavailable() from None

    app.middlewares.append(measure)
    app.cleanup_ctx.append(clients)
    app.router.add_route("*", "/{tail:.*}", forward)
    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    guest_upstream = os.getenv("LOCAL_INFERENCE_GUEST_UPSTREAM")
    if guest_upstream:
        certs = Path(os.getenv("LOCAL_INFERENCE_GUEST_TLS", "/tls"))
        tls = ssl.create_default_context(cafile=certs / "ca.crt")
        tls.load_cert_chain(certs / "client.crt", certs / "client.key")
        app = create_app(guest_upstream=guest_upstream, guest_tls=tls)
        # Guest listens only on the private, unpublished container network.
        web.run_app(app, host=os.getenv("LOCAL_INFERENCE_GUEST_BIND", "0.0.0.0"),
                    port=int(os.getenv("LOCAL_INFERENCE_GUEST_PORT", "8000")), access_log=None)
    else:
        bind = os.environ["LOCAL_INFERENCE_RELAY_BIND"]
        if not ip_address(bind).is_private or ip_address(bind).is_unspecified:
            raise SystemExit("Relay bind must be a specific private address")
        certs = Path(os.environ["BAOMU_MODEL_TLS"])
        tls = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        tls.load_verify_locations(cafile=certs / "ca.crt")
        tls.load_cert_chain(certs / "server.crt", certs / "server.key")
        tls.verify_mode = ssl.CERT_REQUIRED
        tls.minimum_version = ssl.TLSVersion.TLSv1_2
        app = create_app(allowed_guest=os.environ["LOCAL_INFERENCE_RELAY_GUEST"],
                         model_key=Path(os.environ["MODEL_KEY_FILE"]).read_text().strip())
        web.run_app(app, host=bind, port=int(os.getenv("LOCAL_INFERENCE_RELAY_PORT", "18591")), ssl_context=tls, access_log=None)
