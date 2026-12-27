"""Build the ChromaDB vector store for the Egypt RAG chatbot.

This reproduces the original knowledge-base build:

* 41 Arabic web pages (see ``data/SOURCES.md`` / ``data/sources.json``)
  across eight categories — daily_life, religion, agriculture,
  industries, science_and_medicine, art_and_architecture,
  government_and_military, general — are scraped with requests +
  BeautifulSoup.
* Pages that fail or return almost no text are skipped; documents
  shorter than 150 words after cleaning are dropped. The original
  build produced 428 unique chunks (~157k words).
* Text is cleaned (navigation/short-line noise removed, Arabic text
  normalised), split into 1,000-character chunks with 150 characters
  of overlap (the original build used 2,500/500), embedded with
  ``intfloat/multilingual-e5-base`` (normalised), and persisted to a
  Chroma collection named ``egypt_knowledge``. Chunk metadata keeps
  ``source`` (origin URL), ``category`` and ``filename`` for
  attribution.

The scraped corpus text is NOT part of this repository and must not
be redistributed (see ``data/SOURCES.md``). Rebuilding scrapes the
live pages, so results may differ from the original build as pages
change. Respect each site's terms and robots.txt; requests are sent
with a 2-second delay by default.

Usage:
    # List the sources that would be scraped (no network, no models)
    python scripts/build_vectordb.py --dry-run

    # Scrape data/sources.json and build ./vectordb
    python scripts/build_vectordb.py --from-urls --output vectordb

    # Build from a local all_documents.json instead
    # (list of {"category", "url", "filename", "content"} objects)
    python scripts/build_vectordb.py --from-json all_documents.json --output vectordb
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Settings  # noqa: E402
from src.embeddings import make_embeddings  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCES = REPO_ROOT / "data" / "sources.json"

USER_AGENT = (
    "Mozilla/5.0 (compatible; egypt-rag-chatbot/1.0; "
    "+https://github.com/ganatullahkhaled/egypt-rag-chatbot)"
)
MIN_WORDS = 150
MIN_CHARS = 200  # scrapes shorter than this count as failures
SEPARATORS = ["\n\n", "\n", ".", "،", " ", ""]


# ----------------------------------------------------------------------
# Sources
# ----------------------------------------------------------------------
def load_sources(path: Path = DEFAULT_SOURCES) -> list[dict]:
    """Load the structured source list (category + url + status)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    sources = data["sources"] if isinstance(data, dict) else data
    # Assign the original per-category filenames (position among all
    # attempted URLs in that category, e.g. daily_life_06.txt).
    counters: dict[str, int] = {}
    for entry in sources:
        category = entry["category"]
        counters[category] = counters.get(category, 0) + 1
        entry.setdefault("filename", f"{category}_{counters[category]:02d}.txt")
    return sources


# ----------------------------------------------------------------------
# Text cleaning (adapted from the original build notebook)
# ----------------------------------------------------------------------
def clean_arabic_text(text: str) -> str:
    """Normalise whitespace and keep Arabic/English/digits/punctuation."""
    text = re.sub(r"\n\s*\n", "\n\n", text)
    text = re.sub(r" +", " ", text)
    text = re.sub(r"\[\d+\]", "", text)  # reference markers like [1]
    text = re.sub(r"[^\u0600-\u06FF\s\.\,\!\?a-zA-Z0-9\-]", " ", text)
    return text.strip()


_SENTENCE_MARKERS = (
    "كان", "كانت", "هو", "هي", "في", "على", "من", "إلى",
    "التي", "الذي", "حيث", "عند", "بعد", "قبل", "لقد", "قد",
)


def deep_clean_text(text: str) -> str:
    """Drop navigation-style short lines that carry no sentence."""
    kept = []
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        words = line.split()
        if len(words) < 4:
            continue
        if len(words) >= 8 or any(marker in line for marker in _SENTENCE_MARKERS):
            kept.append(line)
    return "\n".join(kept)


def clean_document(text: str) -> str:
    return deep_clean_text(clean_arabic_text(text))


# ----------------------------------------------------------------------
# Scraping
# ----------------------------------------------------------------------
def scrape_url(url: str, timeout: float = 15.0) -> str:
    """Fetch one page and return its cleaned main text ('' on failure)."""
    import requests
    from bs4 import BeautifulSoup

    try:
        response = requests.get(
            url, headers={"User-Agent": USER_AGENT}, timeout=timeout
        )
        response.raise_for_status()
        response.encoding = "utf-8"
    except Exception as exc:  # network error, HTTP error, timeout...
        print(f"  ! request failed: {exc}")
        return ""

    soup = BeautifulSoup(response.content, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    for tag in soup.select(".reflist, .references, .mw-references-wrap, .navbox, #toc"):
        tag.decompose()

    main = (
        soup.find("article")
        or soup.find("main")
        or soup.find("div", class_=re.compile("content|article|post"))
        or soup.body
    )
    if main is None:
        return ""
    paragraphs = [
        p.get_text().strip()
        for p in main.find_all(["p", "h1", "h2", "h3", "li"])
    ]
    text = "\n".join(p for p in paragraphs if len(p) > 20)
    return clean_arabic_text(text)


def scrape_sources(
    sources: list[dict], delay: float = 2.0, timeout: float = 15.0
) -> list[dict]:
    """Scrape every source URL; skip failures and near-empty pages."""
    documents = []
    for entry in sources:
        url, category = entry["url"], entry["category"]
        print(f"[{category}] {url}")
        content = scrape_url(url, timeout=timeout)
        if len(content) < MIN_CHARS:
            print(f"  x failed or too short ({len(content)} chars), skipped")
        else:
            documents.append(
                {
                    "category": category,
                    "url": url,
                    "filename": entry["filename"],
                    "content": content,
                }
            )
            print(f"  ok {entry['filename']} ({len(content.split())} words)")
        if delay > 0:
            time.sleep(delay)  # be polite to the source sites
    return documents


# ----------------------------------------------------------------------
# Document preparation
# ----------------------------------------------------------------------
def prepare_documents(raw_docs: list[dict], min_words: int = MIN_WORDS) -> list[dict]:
    """Deep-clean documents and drop those below the word minimum."""
    prepared = []
    for doc in raw_docs:
        content = deep_clean_text(doc.get("content") or doc.get("text") or "")
        word_count = len(content.split())
        if word_count < min_words:
            print(
                f"  x dropping {doc.get('filename', '?')} "
                f"({word_count} words < {min_words})"
            )
            continue
        prepared.append(
            {
                "category": doc.get("category", "general"),
                "url": doc.get("url") or doc.get("source", ""),
                "filename": doc.get("filename", "document.txt"),
                "content": content,
                "char_count": len(content),
                "word_count": word_count,
            }
        )
    return prepared


def load_from_json(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise SystemExit(f"{path} must contain a JSON list of documents")
    return data


# ----------------------------------------------------------------------
# Chunking + embedding
# ----------------------------------------------------------------------
def chunk_documents(docs: list[dict], chunk_size: int, chunk_overlap: int) -> list:
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    langchain_docs = [
        Document(
            page_content=doc["content"],
            metadata={
                "source": doc["url"],
                "category": doc["category"],
                "filename": doc["filename"],
            },
        )
        for doc in docs
    ]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=SEPARATORS,
    )
    return dedupe_chunks(splitter.split_documents(langchain_docs))


def dedupe_chunks(chunks: list) -> list:
    """Drop chunks whose text repeats for the same source.

    Guards against double ingestion: re-running a build over an
    existing store (or scraping the same page twice) must not store
    the same chunk more than once.
    """
    seen = set()
    unique = []
    for chunk in chunks:
        key = (chunk.metadata.get("source", ""), chunk.page_content)
        if key in seen:
            continue
        seen.add(key)
        unique.append(chunk)
    if len(unique) < len(chunks):
        print(f"Deduplicated chunks: {len(chunks)} -> {len(unique)}")
    return unique


def build_vectordb(chunks: list, output: Path, settings: Settings) -> None:
    from langchain_chroma import Chroma

    embeddings = make_embeddings(settings)
    # from_documents appends, so drop any previous build first.
    Chroma(
        persist_directory=str(output),
        collection_name=settings.collection_name,
    ).delete_collection()
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(output),
        collection_name=settings.collection_name,
    )


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the egypt_knowledge ChromaDB vector store."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--from-urls",
        action="store_true",
        help="scrape the URLs in data/sources.json (default)",
    )
    mode.add_argument(
        "--from-json",
        type=Path,
        metavar="PATH",
        help="build from a local all_documents.json instead of scraping",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="list sources and exit (no network, no model downloads)",
    )
    parser.add_argument("--sources", type=Path, default=DEFAULT_SOURCES)
    parser.add_argument("--output", type=Path, default=Path("vectordb"))
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--chunk-overlap", type=int, default=150)
    parser.add_argument("--min-words", type=int, default=MIN_WORDS)
    parser.add_argument(
        "--delay", type=float, default=2.0,
        help="seconds to wait between scrape requests (default 2)",
    )
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument(
        "--save-json",
        type=Path,
        metavar="PATH",
        help="also save the cleaned corpus locally (gitignored; do not commit)",
    )
    args = parser.parse_args(argv)

    sources = load_sources(args.sources)

    if args.dry_run:
        print(f"{len(sources)} source URLs in {args.sources}:")
        for entry in sources:
            print(
                f"  [{entry['category']}] {entry['filename']}  "
                f"({entry.get('status', 'unknown')})  {entry['url']}"
            )
        included = sum(1 for s in sources if s.get("status") == "included")
        print(
            f"Knowledge base: {included} included documents. "
            "Dry run only — nothing scraped or built."
        )
        return 0

    if args.from_json:
        raw_docs = load_from_json(args.from_json)
        print(f"Loaded {len(raw_docs)} documents from {args.from_json}")
    else:
        raw_docs = scrape_sources(sources, delay=args.delay, timeout=args.timeout)
        print(f"Scraped {len(raw_docs)}/{len(sources)} pages successfully")

    docs = prepare_documents(raw_docs, min_words=args.min_words)
    if not docs:
        raise SystemExit("No documents left after cleaning/filtering; aborting.")
    total_words = sum(d["word_count"] for d in docs)
    print(f"Kept {len(docs)} documents, {total_words:,} words after cleaning")

    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(
            json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Cleaned corpus saved locally to {args.save_json} (do not commit)")

    chunks = chunk_documents(docs, args.chunk_size, args.chunk_overlap)
    print(
        f"Split into {len(chunks)} chunks "
        f"(size={args.chunk_size}, overlap={args.chunk_overlap})"
    )

    settings = Settings.from_env()
    build_vectordb(chunks, args.output, settings)
    print(
        f"Vector database written to {args.output} "
        f"(collection: {settings.collection_name})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
