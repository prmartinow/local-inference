import base64
import importlib.util
from unittest.mock import patch

import httpx
import numpy as np
from local_inference import nemotron_embeddings as adapter
from pathlib import Path
import unittest

script = Path(__file__).resolve().parents[1] / "scripts/check-memory-space.py"
spec = importlib.util.spec_from_file_location("check_memory_space", script)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


class MemoryIndexTests(unittest.TestCase):
    def test_both_persistent_columns_need_exact_model_marker_even_at_same_width(self):
        rows = [dict(relname=t, vector_type="vector(1536)", model_id=check.STORED_MODEL) for t in check.TABLES]
        check.validate_catalog(rows)
        with self.assertRaises(ValueError):
            check.validate_catalog(rows[:1])
        for bad in (None, "openai:different:1536"):
            changed = [{**rows[0], "model_id": bad}, rows[1]]
            with self.assertRaises(ValueError):
                check.validate_catalog(changed)

    def test_both_distinct_client_prefixes_are_required(self):
        settings = {"HINDSIGHT_API_EMBEDDINGS_" + k: v for k, v in check.CLIENT_SETTINGS.items()}
        check.validate_client(settings)
        key = "HINDSIGHT_API_EMBEDDINGS_PASSAGE_PREFIX"
        settings[key] = "query: "
        with self.assertRaisesRegex(ValueError, key):
            check.validate_client(settings)

class ProjectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_wire_rows_are_reordered_truncated_normalized_and_escaped(self):
        requests = []
        def native(request):
            import json
            requests.append(json.loads(request.content)["input"])
            a, b = [0.] * 2048, [0.] * 2048
            a[0], a[1], a[-1] = 3., 4., 12.
            b[1535], b[1536] = 8., 9.
            return httpx.Response(200, json={
                "data": [{"index": 1, "embedding": b}, {"index": 0, "embedding": a}], "usage": {},
            })

        async with httpx.AsyncClient(base_url="http://native", transport=httpx.MockTransport(native)) as client:
            with patch.object(adapter.app.state, "llama", client, create=True):
                inputs = ["query: [term]", "passage: <term>"]
                float_rows = (await adapter.embeddings(adapter.EmbeddingsRequest(model=adapter.MODEL, input=inputs)))["data"]
                encoded = (await adapter.embeddings(adapter.EmbeddingsRequest(model=adapter.MODEL, input=inputs,
                                                                              encoding_format="base64")))["data"]
        self.assertEqual(requests[0], ["query: [\u200cterm]", "passage: <\u200cterm>"])
        self.assertEqual([row["index"] for row in float_rows], [0, 1])
        first, second = [row["embedding"] for row in float_rows]
        self.assertEqual([len(first), len(second)], [1536, 1536])
        np.testing.assert_allclose(first[:2], [.6,.8])
        self.assertEqual(sum(first[2:]), 0.)
        self.assertEqual(second[-1], 1.)
        for raw, wire in zip(float_rows, encoded):
            np.testing.assert_array_equal(raw["embedding"], np.frombuffer(base64.b64decode(wire["embedding"]), dtype="<f4"))
