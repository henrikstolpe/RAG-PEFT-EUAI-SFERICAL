import io
import json
import os
import sys
import unittest
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import patch

import rag


class VllmLlmTests(unittest.TestCase):
    def test_generate_sends_openai_compatible_request(self):
        response = io.BytesIO(json.dumps({
            "choices": [{"message": {"content": "  GLM answer  "}}],
        }).encode("utf-8"))
        with patch.dict(os.environ, {"VLLM_API_KEY": "test-key"}, clear=False), \
                patch("urllib.request.urlopen", return_value=response) as urlopen:
            answer = rag.VllmLlm().generate("Question?")

        request = urlopen.call_args.args[0]
        self.assertEqual(answer, "GLM answer")
        self.assertEqual(request.full_url, f"{rag.VLLM_DEFAULT_BASE_URL}/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        payload = json.loads(request.data)
        self.assertEqual(payload["model"], rag.VLLM_MODEL_ID)
        self.assertEqual(payload["messages"], [{"role": "user", "content": "Question?"}])
        self.assertEqual(payload["max_tokens"], rag.ANSWER_LENGTH)

    def test_requires_api_key(self):
        with patch.dict(os.environ, {"VLLM_API_KEY": ""}, clear=False):
            with self.assertRaisesRegex(RuntimeError, "VLLM_API_KEY"):
                rag.VllmLlm()

    def test_make_llm_selects_vllm_when_flag_is_set(self):
        with patch.dict(os.environ, {"VLLM_API_KEY": "test-key"}, clear=False), \
                patch("rag.Llm") as local_llm:
            llm = rag.make_llm(Namespace(vllm=True))

        self.assertIsInstance(llm, rag.VllmLlm)
        local_llm.assert_not_called()

    def test_make_llm_defaults_to_previous_model(self):
        common = SimpleNamespace(DEFAULT_MODEL="previous-default")
        with patch.dict(sys.modules, {"common": common}), patch("rag.Llm") as local_llm:
            rag.make_llm(Namespace())

        local_llm.assert_called_once_with("previous-default")


if __name__ == "__main__":
    unittest.main()
