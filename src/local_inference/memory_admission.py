"""One resident CPU lane shared by the Hindsight inference routes."""
import asyncio
from collections import Counter
import time

from starlette.responses import Response


ROUTES = {
    "/v1/systemone": "decision",
    "/retrieval/rerank": "rerank",
    "/retrieval/v1/embeddings": "compat_embedding",
}


class MemoryAdmission:
    """Hold ownership until the ASGI handler (including native execution) finishes."""

    def __init__(self):
        self.lock = asyncio.Lock()
        self.routes = {name: Counter() for name in ROUTES.values()}

    def metrics(self):
        lines = []
        for name, stats in self.routes.items():
            for key in ("active", "waiting", "requests_total", "rejections_total", "disconnected_total",
                        "queue_seconds_sum", "queue_seconds_count", "execution_seconds_sum", "execution_seconds_count"):
                lines.append(f'local_inference_memory_{key}{{operation="{name}"}} {stats[key]}')
        return Response("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")

    def middleware(self, app):
        async def serve(scope, receive, send):
            operation = ROUTES.get(scope.get("path"))
            if scope["type"] != "http" or scope["method"] != "POST" or operation is None:
                return await app(scope, receive, send)
            stats = self.routes[operation]
            stats["requests_total"] += 1
            first = await receive()
            if first["type"] == "http.disconnect":
                stats["disconnected_total"] += 1
                return

            first_seen = False
            watcher = None
            if not first.get("more_body"):
                # After the complete body, ASGI receive only yields a disconnect.
                watcher = asyncio.create_task(receive())

            async def receive_body():
                nonlocal first_seen, watcher
                if not first_seen:
                    first_seen = True
                    return first
                if watcher:
                    return await asyncio.shield(watcher)
                message = await receive()
                if message["type"] == "http.request" and not message.get("more_body"):
                    watcher = asyncio.create_task(receive())
                return message

            response_complete = False
            left_before_response = False

            async def send_response(message):
                nonlocal response_complete, left_before_response
                if message["type"] == "http.response.body" and not message.get("more_body"):
                    left_before_response = bool(watcher and watcher.done())
                    response_complete = True
                if message["type"] == "http.response.start" and message["status"] >= 400:
                    stats["rejections_total"] += 1
                await send(message)

            acquire = asyncio.create_task(self.lock.acquire())
            queued_at = time.monotonic()
            stats["waiting"] += 1
            active = False
            abandoned = False
            try:
                if watcher is not None:
                    await asyncio.wait((watcher, acquire), return_when=asyncio.FIRST_COMPLETED)
                    if watcher.done():
                        return
                await acquire
                stats["waiting"] -= 1
                started = time.monotonic()
                stats["queue_seconds_sum"] += started - queued_at
                stats["queue_seconds_count"] += 1
                active = True
                stats["active"] += 1
                work = asyncio.create_task(app(scope, receive_body, send_response))
                while not work.done():
                    try:
                        await asyncio.shield(work)
                    except asyncio.CancelledError:
                        # Uvicorn may cancel the request. The native work retains the CPU slot.
                        abandoned = True
                work.result()
                if abandoned:
                    raise asyncio.CancelledError
            except asyncio.CancelledError:
                abandoned = True
                raise
            finally:
                if active:
                    stats["active"] -= 1
                    stats["execution_seconds_sum"] += time.monotonic() - started
                    stats["execution_seconds_count"] += 1
                else:
                    stats["waiting"] -= 1
                if abandoned or left_before_response or (not response_complete and watcher and watcher.done()):
                    stats["disconnected_total"] += 1
                if watcher:
                    watcher.cancel()
                if acquire.done() and not acquire.cancelled() and acquire.result():
                    self.lock.release()
                else:
                    acquire.cancel()
                await asyncio.gather(*([watcher] if watcher else []), acquire, return_exceptions=True)

        return serve
