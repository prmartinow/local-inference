import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from local_inference import inference
from local_inference.model_identity import artifact_info, embedding_contract


class EmbeddingIdentityTests(unittest.TestCase):
    def test_exact_qwen_never_follows_text_alias_to_bge(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            bge = root / "models/bge-m3"
            bge.mkdir(parents=True)
            with (patch.object(inference, "DATA_ROOT", root),
                  patch.object(inference, "TEXT_MODEL_DIR", bge),
                  patch.object(inference, "RESOLVED_TEXT_MODEL_NAME", "bge-m3")):
                self.assertEqual(inference._embedding_target("text")[1], bge)
                with self.assertRaises(HTTPException) as error:
                    inference._embedding_target("Qwen/Qwen3-Embedding-8B")
                self.assertEqual(error.exception.status_code, 503)
                qwen = root / "models/Qwen3-Embedding-8B"
                qwen.mkdir()
                self.assertEqual(inference._embedding_target("Qwen/Qwen3-Embedding-8B")[1], qwen)

    def test_contract_uses_artifact_bytes_and_separate_query_and_document_prompt(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "pytorch_model.bin").write_bytes(b"weights")
            (directory / "tokenizer.json").write_text("{}")
            def contract(prompt=None):
                artifact = {**artifact_info(directory), "model": "model",
                            "prompt_policy": {"default": None, "prompts": {}}}
                return embedding_contract(artifact, 2, True, prompt, None)
            first = contract()
            self.assertEqual(first["id"], contract("search query")["id"])
            self.assertNotEqual(first["input_prompt_hash"], contract("search query")["input_prompt_hash"])
            (directory / "pytorch_model.bin").write_bytes(b"changed")
            self.assertNotEqual(first["id"], contract()["id"])
            (directory / "tokenizer.json").write_text('{"different": true}')
            self.assertNotEqual(first["tokenizer"], contract()["tokenizer"])

    def test_explicit_visual_id_records_its_own_artifact_even_with_another_default(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            qwen = root / "models/Qwen3-VL-Embedding-8B"
            qwen.mkdir(parents=True)
            (qwen / "model.safetensors").write_bytes(b"synthetic")
            with (patch.object(inference, "DATA_ROOT", root),
                  patch.object(inference, "VL_MODEL_DIR", root / "custom-visual"),
                  patch.object(inference, "RESOLVED_VL_MODEL_NAME", "custom-visual")):
                key, path, name = inference._embedding_target("Qwen/Qwen3-VL-Embedding-8B")
                self.assertEqual((path, name), (qwen, "Qwen/Qwen3-VL-Embedding-8B"))
                registry = inference.ModelRegistry()
                with patch("sentence_transformers.SentenceTransformer", return_value=object()) as loader:
                    model = registry.get_sentence_transformer(key, path, name)
                    self.assertIs(registry.get_sentence_transformer(key, path, name), model)
                loader.assert_called_once()
                self.assertEqual(registry.embedding_artifact(qwen)["model"], name)
                self.assertEqual(set(registry.loaded()), {name})

    def test_release_id_is_reported_without_loading_models(self):
        with patch.dict(os.environ, LOCAL_INFERENCE_RELEASE="release-123"):
            self.assertEqual(inference.health_snapshot()["release"], "release-123")
