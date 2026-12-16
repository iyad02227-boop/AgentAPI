#!/usr/bin/env python3
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from storage import mask_key, slugify_name, hash_password, verify_password, DEFAULT_PROVIDERS
from providers import (
    format_claude_model_id,
    parse_claude_model_id,
    anthropic_to_openai_payload,
    openai_to_anthropic_response,
    classify_error,
    get_ollama_root,
)


class TestGatewayCore(unittest.TestCase):
    def test_default_providers_include_ollama(self):
        self.assertIn("ollama", DEFAULT_PROVIDERS)
        self.assertEqual(DEFAULT_PROVIDERS["ollama"]["base_url"], "http://127.0.0.1:11434/v1")

    def test_password_hashing(self):
        pw_hash, salt = hash_password("secret-pass")
        self.assertTrue(verify_password("secret-pass", pw_hash, salt))
        self.assertFalse(verify_password("wrong-pass", pw_hash, salt))

    def test_mask_and_slug(self):
        self.assertEqual(slugify_name("Iyad Dev!"), "iyad-dev")
        self.assertEqual(mask_key("sk-or-v1-1234567890abcdef"), "sk-or-v1-•••cdef")

    def test_claude_model_id_roundtrip(self):
        known = set(DEFAULT_PROVIDERS.keys())
        formatted = format_claude_model_id("ollama", "qwen2.5-coder:3b")
        self.assertEqual(formatted, "ollama/qwen2.5-coder:3b")
        pid, mid = parse_claude_model_id(formatted, known)
        self.assertEqual(pid, "ollama")
        self.assertEqual(mid, "qwen2.5-coder:3b")

    def test_anthropic_to_openai_translation(self):
        raw = {
            "system": "Be concise.",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
            "max_tokens": 128,
            "stream": False,
        }
        oai = anthropic_to_openai_payload(raw, "qwen2.5-coder:3b", provider_id="ollama")
        self.assertEqual(oai["model"], "qwen2.5-coder:3b")
        self.assertEqual(oai["messages"][0], {"role": "system", "content": "Be concise."})
        self.assertEqual(oai["messages"][1], {"role": "user", "content": "Hi"})

    def test_openai_to_anthropic_response(self):
        oai_resp = {
            "id": "chatcmpl-1",
            "choices": [{"message": {"content": "Hello!"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        }
        res = openai_to_anthropic_response(oai_resp, "llama3.2")
        self.assertEqual(res["type"], "message")
        self.assertEqual(res["content"][0]["text"], "Hello!")
        self.assertEqual(res["usage"]["output_tokens"], 2)

    def test_error_classification(self):
        self.assertEqual(classify_error(403, "error code: 1010"), "model_busy")
        self.assertEqual(classify_error(401, "invalid api key"), "invalid_key")
        self.assertEqual(classify_error(429, "rate limit"), "temp_rate_limit")

    def test_ollama_root(self):
        self.assertEqual(get_ollama_root("http://127.0.0.1:11434/v1"), "http://127.0.0.1:11434")
        self.assertEqual(get_ollama_root("http://localhost:11434/api/"), "http://localhost:11434")


if __name__ == "__main__":
    unittest.main()
