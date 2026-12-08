"""Check the real client routes with two independent, read-only requests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from http.client import HTTPException
from urllib.request import build_opener, ProxyHandler


DECISION_REVISION = "75ac8fbc27d29b4a10a0dedc84ccfce9e71cc7f7"
RERANK_MODEL = "hindsight-ai/hs-rerank-1"
EMBED_MODEL = "nemotron-3.5-embed-1b-q8_0"
DECISION_MODEL = "hs-decide-1-flash"


def read_status(url):
    try:
        # The probes target either RPC loopback or a private adapter on the guest.
        with build_opener(ProxyHandler({})).open(url, timeout=5) as response:
            document = json.loads(response.read(65537))
            return document if isinstance(document, dict) else {}
    except (OSError, HTTPException, ValueError):
        return {}


def retrieval_state(info, revision):
    return {
        "rerank": info.get("model_id") == RERANK_MODEL,
        "decision": info.get("decision_model") == DECISION_MODEL and info.get("decision_revision") == revision,
    }


def capability_status(embeddings_url, retrieval_url, revision=DECISION_REVISION):
    with ThreadPoolExecutor(max_workers=2) as pool:
        embed = pool.submit(read_status, embeddings_url.rstrip("/") + "/health")
        retrieve = pool.submit(read_status, retrieval_url.rstrip("/") + "/retrieval/info")
        health = embed.result()
        info = retrieve.result()
    return {
        "embeddings": (health.get("status"), health.get("model"), health.get("dimensions")) ==
                      ("ok", EMBED_MODEL, 1536),
        **retrieval_state(info, revision),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guest-base", help="Probe both paths through this guest adapter origin")
    parser.add_argument("--decision-revision", default=DECISION_REVISION)
    args = parser.parse_args()
    state = capability_status(args.guest_base or "http://127.0.0.1:18207",
                              args.guest_base or "http://127.0.0.1:18206", args.decision_revision)
    print(json.dumps(state, sort_keys=True))
    raise SystemExit(0 if all(state.values()) else 1)
