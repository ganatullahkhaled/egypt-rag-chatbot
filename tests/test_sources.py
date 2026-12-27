"""Tests for the knowledge-base source list and text cleaning.

Lightweight: no network, no torch, no model downloads.
"""

import json
import sys
import unittest
from pathlib import Path
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_vectordb as build  # noqa: E402


class TestSourcesJson(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources = build.load_sources()

    def test_counts_match_original_build(self):
        self.assertEqual(len(self.sources), 41)
        included = [s for s in self.sources if s["status"] == "included"]
        self.assertEqual(len(included), 41)

    def test_categories(self):
        included = [s for s in self.sources if s["status"] == "included"]
        counts = {}
        for s in included:
            counts[s["category"]] = counts.get(s["category"], 0) + 1
        self.assertEqual(
            counts,
            {
                "daily_life": 7,
                "religion": 6,
                "science_and_medicine": 6,
                "art_and_architecture": 6,
                "agriculture": 5,
                "industries": 4,
                "general": 4,
                "government_and_military": 3,
            },
        )

    def test_urls_valid_and_unique(self):
        urls = [s["url"] for s in self.sources]
        self.assertEqual(len(urls), len(set(urls)))
        for url in urls:
            parsed = urlparse(url)
            self.assertIn(parsed.scheme, ("http", "https"))
            self.assertTrue(parsed.netloc)

    def test_no_scraped_text_in_sources_file(self):
        raw = (REPO_ROOT / "data" / "sources.json").read_text(encoding="utf-8")
        data = json.loads(raw)
        for entry in data["sources"]:
            self.assertNotIn("content", entry)
            self.assertNotIn("text", entry)


class TestCleaning(unittest.TestCase):
    def test_clean_arabic_text(self):
        cleaned = build.clean_arabic_text("الحضارة   المصرية [1] القديمة @#$")
        self.assertNotIn("[1]", cleaned)
        self.assertNotIn("@", cleaned)
        self.assertIn("الحضارة المصرية", cleaned)

    def test_deep_clean_drops_navigation_lines(self):
        text = (
            "الرئيسية\n"
            "اتصل بنا\n"
            "كانت الحضارة المصرية القديمة حضارة عظيمة قامت على ضفاف النيل\n"
        )
        cleaned = build.deep_clean_text(text)
        self.assertNotIn("الرئيسية", cleaned)
        self.assertIn("ضفاف النيل", cleaned)

    def test_prepare_documents_drops_short(self):
        long_doc = {
            "category": "general",
            "url": "https://example.com/a",
            "filename": "general_01.txt",
            "content": " ".join(
                ["كانت الحضارة المصرية القديمة حضارة عظيمة على ضفاف النيل"] * 30
            ),
        }
        short_doc = {
            "category": "agriculture",
            "url": "https://example.com/b",
            "filename": "agriculture_05.txt",
            "content": " ".join(["الزراعة في مصر القديمة كانت مهمة"] * 5),
        }
        prepared = build.prepare_documents([long_doc, short_doc])
        self.assertEqual(len(prepared), 1)
        self.assertEqual(prepared[0]["filename"], "general_01.txt")
        self.assertGreaterEqual(prepared[0]["word_count"], 150)


if __name__ == "__main__":
    unittest.main()


class _Chunk:
    def __init__(self, text, source):
        self.page_content = text
        self.metadata = {"source": source}


class TestDedupeChunks(unittest.TestCase):
    def test_identical_chunk_same_source_dropped(self):
        chunks = [
            _Chunk("نص واحد", "https://example.com/a"),
            _Chunk("نص واحد", "https://example.com/a"),
            _Chunk("نص واحد", "https://example.com/b"),
            _Chunk("نص آخر", "https://example.com/a"),
        ]
        self.assertEqual(len(build.dedupe_chunks(chunks)), 3)
