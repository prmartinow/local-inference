#!/usr/bin/env python3
"""Exercise the local embedding, rerank and typed decision contracts with synthetic text."""
import argparse
from hashlib import sha256
import json
from math import isclose, sqrt
from pathlib import Path
from urllib.request import build_opener, ProxyHandler, Request


def probe(embedding_url, retrieval_url, *, decision_key=None):
    opener = build_opener(ProxyHandler({}))

    def post(url, payload, bearer=None):
        headers = {"Content-Type": "application/json"}
        if bearer:
            headers["Authorization"] = "Bearer " + bearer
        request = Request(url, data=json.dumps(payload).encode(), headers=headers)
        with opener.open(request, timeout=115) as response:
            return json.load(response)

    vec = post(embedding_url + "/v1/embeddings", {
        "model": "nemotron-3.5-embed-1b-q8_0", "input": "query: Was passt zu Linsen?", "dimensions": 1536,
    })["data"][0]["embedding"]
    ranks = post(retrieval_url + "/retrieval/rerank", {
        "query": "How should we cook lentil soup?",
        "texts": ["Clean the fridge drawer with warm water.", "Simmer lentils with carrots and vegetable broth."],
    })
    decision = post(retrieval_url + "/v1/systemone", {
        "model": "hs-decide-1-flash",
        "state": {"query": "When is the team offsite?",
                  "documents": {"D00": "The offsite was rescheduled from April 10 to April 17.",
                                "D01": "The offsite is on April 10, according to the earlier announcement."}},
        "questions": {"latest": {"type": "choice", "instructions": "Which document gives the current offsite date?",
                                 "criteria": {"D00": None, "D01": None}}},
    }, decision_key)
    if (len(vec) != 1536 or not isclose(sqrt(sum(x*x for x in vec)), 1.0, abs_tol=1e-5)
            or ranks[0]["index"] != 1 or decision["answers"]["latest"]["choice"] != "D00"):
        raise ValueError("The synthetic memory inference contract failed")
    return {"embedding_dimensions": len(vec), "unit_norm": True, "rerank": "matched", "decision": "matched",
            "vector_sha256": sha256(json.dumps(vec).encode()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guest-base", help="Probe through the private guest adapter")
    parser.add_argument("--decision-key-file", type=Path, help="Local model credential for RPC loopback only")
    args = parser.parse_args()
    if args.guest_base and args.decision_key_file:
        parser.error("The guest adapter handles model authentication")
    if not args.guest_base and not args.decision_key_file:
        parser.error("A loopback decision probe requires --decision-key-file")
    result = probe(args.guest_base or "http://127.0.0.1:18207", args.guest_base or "http://127.0.0.1:18206",
                   decision_key=args.decision_key_file.read_text().strip() if args.decision_key_file else None)
    print(json.dumps(result, sort_keys=True))
