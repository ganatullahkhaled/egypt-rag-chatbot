"""Lightweight smoke tests — no torch / model downloads required.

Run with either:
    python -m pytest tests/
    python -m unittest discover tests
"""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Settings
from src.embeddings import embedding_kwargs
from src.rag_pipeline import build_context, build_prompt, clean_answer, is_real_question
from src.verify import verify_and_fix_answer


class FakeDoc:
    def __init__(self, text, metadata=None):
        self.page_content = text
        self.metadata = metadata or {}


class TestConfig(unittest.TestCase):
    def test_defaults(self):
        s = Settings()
        self.assertEqual(s.embedding_model, "intfloat/multilingual-e5-base")
        self.assertEqual(s.collection_name, "egypt_knowledge")
        self.assertEqual(s.max_new_tokens, 400)
        self.assertEqual(s.groq_api_key, "")

    def test_env_override(self):
        with mock.patch.dict(
            os.environ,
            {"MODEL_PATH": "somewhere/model", "MAX_NEW_TOKENS": "128"},
            clear=False,
        ):
            s = Settings.from_env(dotenv_path=Path("does-not-exist.env"))
        self.assertEqual(s.model_path, "somewhere/model")
        self.assertEqual(s.max_new_tokens, 128)


class TestCleanAnswer(unittest.TestCase):
    def test_strips_cjk_and_collapses_whitespace(self):
        self.assertEqual(clean_answer("مرحبا 世界\n\n  بالعالم"), "مرحبا بالعالم")

    def test_punctuation_spacing(self):
        self.assertEqual(clean_answer("أهلا ، كيف حالك ؟"), "أهلا، كيف حالك؟")


class TestPromptBuilding(unittest.TestCase):
    def test_context_and_prompt(self):
        chunks = [
            (FakeDoc("نص أول", {"category": "history", "source": "a"}), 0.12),
            (FakeDoc("نص ثان"), 0.34),
        ]
        context, sources = build_context(chunks)
        self.assertIn("[المصدر 1]", context)
        self.assertEqual(sources[0]["category"], "history")
        self.assertEqual(sources[1]["category"], "unknown")
        prompt = build_prompt(context, "ما هي الصناعات؟")
        self.assertIn("ما هي الصناعات؟", prompt)
        self.assertIn(context, prompt)


class TestEmbeddingPrefixes(unittest.TestCase):
    def test_e5_prefixes(self):
        kw = embedding_kwargs(Settings())
        self.assertEqual(kw["encode_kwargs"]["prompt"], "passage: ")
        self.assertEqual(kw["query_encode_kwargs"]["prompt"], "query: ")


class TestShortInput(unittest.TestCase):
    def test_rejects_single_letter(self):
        self.assertFalse(is_real_question("ز"))
        self.assertFalse(is_real_question("؟؟"))
        self.assertTrue(is_real_question("من هي نفرتيتي"))


class TestVerifyFallback(unittest.TestCase):
    def test_no_api_key_returns_original(self):
        s = Settings(groq_api_key="")
        self.assertEqual(
            verify_and_fix_answer("سؤال", "سياق", "إجابة", settings=s),
            "إجابة",
        )


if __name__ == "__main__":
    unittest.main()
