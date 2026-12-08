import asyncio
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import httpx
import torch
from fastapi import HTTPException
from llama_cpp.llama_chat_format import MTMDChatHandler
from PIL import Image

from local_inference import inference


class ChatModelTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.default = root / "configured-text"
        self.vision = root / "Qwen3-VL-4B-Instruct-GGUF"
        self.eight = root / "Qwen3-VL-8B-Instruct"
        for path in (self.default, self.vision):
            path.mkdir()
            (path / "weights.gguf").touch()
        (self.vision / "mmproj-test.gguf").touch()
        self.image = root / "image.png"
        self.image.write_bytes(b"fixture")
        self.enterContext(patch.multiple(
            inference, VL_GENERATIVE_MODEL_DIR=self.default,
            RESOLVED_VL_GENERATIVE_MODEL_NAME=self.default.name,
            VL_GENERATIVE_4B_MODEL_DIR=self.vision, VL_GENERATIVE_8B_MODEL_DIR=self.eight,
            registry=inference.ModelRegistry(), metrics=inference.InferenceMetrics(),
        ))
        self.enterContext(patch.dict(os.environ, LOCAL_INFERENCE_GGUF_THREADS="128"))
        self.llama = self.enterContext(patch("llama_cpp.Llama", autospec=True))
        self.completion = {"choices": [{"message": {"content": "ok"}}]}
        self.llama.return_value.create_chat_completion.return_value = self.completion
        self.messages = [{"role": "user", "content": "hello"}]

    def chat(self, model=None, messages=None, **options):
        request = inference.ChatCompletionRequest(
            model=model, messages=messages if messages is not None else self.messages, **options
        )
        return asyncio.run(inference.openai_chat_completions(request, None))

    def test_configured_and_explicit_models_have_distinct_weights_and_labels(self):
        self.assertEqual(self.chat()["model"], self.default.name)
        self.assertEqual(self.chat("vl")["model"], self.default.name)
        self.assertEqual(self.chat(self.default.name)["model"], self.default.name)
        self.assertEqual(self.llama.call_count, 1)
        self.assertEqual(self.llama.call_args.kwargs["model_path"], str(self.default / "weights.gguf"))
        asyncio.run(inference.warmup(inference.WarmupRequest(models=["Qwen/Qwen3-VL-4B-Instruct"]), None))
        self.assertEqual(self.chat("4b")["model"], self.vision.name)
        self.assertEqual(self.llama.call_count, 2)
        kwargs = self.llama.call_args.kwargs
        self.assertEqual(kwargs["model_path"], str(self.vision / "weights.gguf"))
        self.assertGreaterEqual(kwargs["n_threads"], 1)
        self.assertLessEqual(kwargs["n_threads"], 16)
        self.assertEqual(kwargs["n_threads"], kwargs["n_threads_batch"])
        self.assertNotIn("mmproj", kwargs)
        self.assertEqual(set(inference.registry.loaded()), {self.default.name, self.vision.name})
        counts = {c["labels"]["model"]: c["value"] for c in inference.metrics.snapshot()["counters"]
                  if c["name"] == "local_inference_requests_total"}
        self.assertEqual(counts, {self.default.name: 3, self.vision.name: 2})

    def test_explicit_alias_reuses_configured_weight_file(self):
        weight = self.vision / "weights.gguf"
        with patch.multiple(inference, VL_GENERATIVE_MODEL_DIR=weight, RESOLVED_VL_GENERATIVE_MODEL_NAME=weight.stem):
            self.assertEqual(self.chat()["model"], weight.stem)
            self.assertEqual(self.chat("4b")["model"], weight.stem)
            self.llama.assert_called_once()
            self.assertEqual(set(inference.registry.loaded()), {weight.stem})

    def test_retirement_blocks_chat_and_warmup_including_aliases_and_default(self):
        retired = {self.default.resolve(), self.vision.resolve()}
        with patch.object(inference, "DISABLED_CHAT_MODEL_DIRS", retired):
            for name in (None, "chat", self.default.name, "4b", "Qwen/Qwen3-VL-4B-Instruct"):
                with self.subTest(model=name):
                    with self.assertRaises(HTTPException) as chat_error:
                        self.chat(name)
                    self.assertEqual(chat_error.exception.status_code, 400)
                    with self.assertRaises(HTTPException) as warmup_error:
                        asyncio.run(inference.warmup(inference.WarmupRequest(models=[name or "default"]), None))
                    self.assertEqual(warmup_error.exception.status_code, 400)
            health = inference.health_snapshot()
            self.assertEqual(health["disabled_chat_model_dirs"], sorted([self.default.name, self.vision.name]))
            self.assertIsNone(health["model_paths"]["vl_generative"])
            self.assertEqual(inference.chat_model_target("8b")[0], self.eight)
            self.llama.assert_not_called()
        with patch.multiple(inference, VL_GENERATIVE_MODEL_DIR=None, RESOLVED_VL_GENERATIVE_MODEL_NAME=None):
            self.assertIsNone(inference.chat_model_target(None))
            self.assertEqual(inference.chat_model_target("8b")[0], self.eight)

    def test_explicit_empty_default_overrides_legacy_env(self):
        env = {**os.environ, "VL_GENERATIVE_MODEL_DIR": "", "QWEN_VL_GENERATIVE_MODEL_DIR": str(self.vision)}
        subprocess.run(
            [sys.executable, "-c", "from local_inference import inference as i; "
             "assert i.VL_GENERATIVE_MODEL_DIR is None and i.chat_model_target(None) is None"],
            env=env, check=True,
        )

    def test_retired_directory_owns_gguf_symlinks_into_shared_cache(self):
        link = self.vision / "from-cache.gguf"
        link.symlink_to(self.default / "weights.gguf")
        with patch.multiple(inference, DISABLED_CHAT_MODEL_DIRS={self.vision}, VL_GENERATIVE_MODEL_DIR=link):
            self.assertIsNone(inference.chat_model_target(None))

    def test_nonpositive_generation_limit_is_rejected_before_loading_weights(self):
        async def submit_requests():
            transport = httpx.ASGITransport(app=inference.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                for limit in (0, -1):
                    with self.subTest(limit=limit):
                        response = await client.post("/v1/chat/completions",
                                                     json={"messages": self.messages, "max_tokens": limit})
                        self.assertEqual(response.status_code, 422)
        asyncio.run(submit_requests())
        self.llama.assert_not_called()
        self.chat(max_tokens=inference.CHAT_MAX_NEW_TOKENS + 1)
        self.assertEqual(self.llama.return_value.create_chat_completion.call_args.kwargs["max_tokens"],
                         inference.CHAT_MAX_NEW_TOKENS)

    def test_explicit_missing_weight_never_substitutes_default(self):
        with self.assertRaises(HTTPException) as error:
            self.chat("Qwen/Qwen3-VL-8B-Instruct")
        self.assertEqual(error.exception.status_code, 503)
        self.assertIn(self.eight.name, error.exception.detail)
        with self.assertRaises(HTTPException) as error:
            self.chat("unknown-model")
        self.assertEqual(error.exception.status_code, 400)
        self.llama.assert_not_called()

    def test_explicit_transformers_checkpoint_and_single_image_input(self):
        self.eight.mkdir()
        Image.new("RGB", (4, 4), "blue").save(self.image)
        transformers = MagicMock()
        model = transformers.AutoModelForImageTextToText.from_pretrained.return_value
        processor = transformers.AutoProcessor.from_pretrained.return_value
        model.generate.return_value = torch.tensor([[10, 11, 12]])
        processor.return_value.to.return_value = {"input_ids": torch.tensor([[10, 11]])}
        processor.decode.return_value = "blue"
        messages = [*self.messages, {"role": "user", "content": "color?"}]
        with patch.dict(sys.modules, transformers=transformers), patch.object(inference, "DEVICE", "cpu"):
            result = self.chat("Qwen/Qwen3-VL-8B-Instruct", messages=messages,
                               image_path=str(self.image), temperature=0)
        load_args = transformers.AutoModelForImageTextToText.from_pretrained.call_args.kwargs
        self.assertIsNone(load_args.get("device_map"))
        self.assertFalse(model.generate.call_args.kwargs["do_sample"])
        self.assertNotIn("temperature", model.generate.call_args.kwargs)
        self.assertEqual(result["model"], self.eight.name)
        self.assertEqual(result["choices"][0]["message"]["content"], "blue")
        self.assertEqual(transformers.AutoProcessor.from_pretrained.call_args.args, (str(self.eight),))
        templated = processor.apply_chat_template.call_args.args[0]
        self.assertEqual(templated[0], messages[0])
        self.assertIs(templated[1]["content"][0]["image"], processor.call_args.kwargs["images"])
        self.llama.assert_not_called()

    def test_only_local_image_uses_projector_and_only_on_last_user_turn(self):
        messages = [*self.messages, {"role": "assistant", "content": "hi"},
                    {"role": "user", "content": [{"type": "text", "text": "describe"}]}]
        with patch.object(MTMDChatHandler, "__call__", autospec=True, return_value=self.completion) as vision:
            self.chat("4b", messages=messages)
            vision.assert_not_called()
            self.llama.return_value.create_chat_completion.assert_called_once_with(
                messages=messages, temperature=0.0, max_tokens=inference.CHAT_MAX_NEW_TOKENS
            )
            self.chat("4b", messages=messages, image_path=str(self.image))
            handler = vision.call_args.args[0]
            self.assertFalse(handler.use_gpu)
            self.assertIsNone(handler.mtmd_ctx)
            self.assertEqual(handler.clip_model_path, str(self.vision / "mmproj-test.gguf"))
            artifact = inference.registry.loaded()[self.vision.name]["artifact"]
            self.assertEqual(artifact["projector"]["path"], handler.clip_model_path)
            self.assertRegex(artifact["projector"]["revision"], "^sha256:[0-9a-f]{64}$")
            vision_messages = vision.call_args.kwargs["messages"]
            self.assertEqual(vision_messages[:2], messages[:2])
            self.assertEqual(vision_messages[2]["content"][1:], messages[2]["content"])
            urls = handler.get_image_urls(vision_messages)
            self.assertEqual(len(urls), 1)
            self.assertTrue(urls[0].startswith("data:"))
            self.assertEqual(handler.load_image(urls[0]), self.image.read_bytes())
            self.chat("4b", image_path=str(self.image))
            self.assertIs(vision.call_args.args[0], handler)
            self.chat("4b")
            self.assertEqual(vision.call_count, 2)

    def test_media_references_and_text_only_checkpoint_have_clear_errors(self):
        messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "unused"}}]}]
        with self.assertRaises(HTTPException) as error:
            self.chat("4b", messages=messages, image_path=str(self.image))
        self.assertEqual(error.exception.status_code, 400)
        self.llama.assert_not_called()
        with self.assertRaises(HTTPException) as error:
            self.chat(image_path=str(self.image))
        self.assertEqual(error.exception.status_code, 400)
        self.assertIn("mmproj", error.exception.detail)
        self.llama.return_value.create_chat_completion.assert_not_called()
