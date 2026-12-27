"""Retrieval-augmented generation pipeline for the Egypt chatbot.

Flow (preserved from the original notebook):
    question -> ChromaDB similarity search -> context + prompt
             -> fine-tuned Arabic LLM -> clean -> optional Groq check
"""

from __future__ import annotations

import logging
import re
import textwrap
from typing import Any

from .config import Settings
from .embeddings import make_embeddings
from .llm import ArabicLLM
from .verify import verify_and_fix_answer

logger = logging.getLogger(__name__)


def clean_answer(answer: str) -> str:
    """Strip stray CJK characters and normalise whitespace/punctuation."""
    answer = re.sub(r"[\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff]+", "", answer)
    answer = re.sub(r"\n\s*\n+", " ", answer)
    answer = answer.replace("\n", " ")
    answer = re.sub(r"\s+", " ", answer)
    answer = re.sub(r"\s+([،.؛:!؟])", r"\1", answer)
    return answer.strip()


def print_formatted_answer(answer: str, width: int = 80) -> None:
    print(
        textwrap.fill(
            answer, width=width, break_long_words=False, break_on_hyphens=False
        )
    )


TOO_SHORT_REPLY = "من فضلك اكتب سؤالاً كاملاً."


def is_real_question(question: str) -> bool:
    """A single letter or bare punctuation makes the model echo its prompt."""
    return sum(ch.isalpha() for ch in question) >= 3


def build_context(retrieved_chunks: list[tuple[Any, float]]) -> tuple[str, list[dict]]:
    """Turn retrieved (document, score) pairs into prompt context + sources."""
    context_parts: list[str] = []
    sources_info: list[dict] = []
    for i, (doc, score) in enumerate(retrieved_chunks, 1):
        context_parts.append(f"[المصدر {i}]:\n{doc.page_content}")
        sources_info.append(
            {
                "number": i,
                "category": doc.metadata.get("category", "unknown"),
                "url": doc.metadata.get("source", "unknown"),
                "score": score,
            }
        )
    return "\n\n".join(context_parts), sources_info


def build_prompt(context: str, question: str) -> str:
    return (
        "أنت خبير في الحضارة المصرية القديمة. "
        "استخدم المعلومات المقدمة فقط للإجابة على السؤال.\n\n"
        f"المعلومات المتاحة:\n{context}\n\n"
        f"السؤال: {question}\n\n"
        "أجب بالعربية الفصحى في فقرة واحدة متماسكة. "
        "إذا لم تجد الإجابة في المعلومات المقدمة، قل ذلك بوضوح."
    )


class EgyptRAGChatbot:
    """Text (and optionally voice) Q&A over the Egyptian heritage corpus."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm: ArabicLLM | None = None,
        vectordb: Any = None,
        verify: bool = True,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.llm = llm or ArabicLLM(self.settings)
        self._vectordb = vectordb
        self.verify = verify

    @property
    def vectordb(self) -> Any:
        """Load embeddings + ChromaDB lazily on first use."""
        if self._vectordb is None:
            from langchain_chroma import Chroma

            s = self.settings
            logger.info("Loading embedding model %s", s.embedding_model)
            embeddings = make_embeddings(s)
            logger.info("Loading vector database from %s", s.vectordb_path)
            self._vectordb = Chroma(
                persist_directory=s.vectordb_path,
                embedding_function=embeddings,
                collection_name=s.collection_name,
            )
        return self._vectordb

    def ask(
        self, question: str, k: int = 3, show_sources: bool = False
    ) -> str:
        """Answer one Arabic question, grounded in the retrieved context."""
        if not is_real_question(question):
            if show_sources:
                print(TOO_SHORT_REPLY)
            return TOO_SHORT_REPLY

        retrieved = self.vectordb.similarity_search_with_score(question, k=k)
        context, sources_info = build_context(retrieved)
        prompt = build_prompt(context, question)

        answer = clean_answer(self.llm.generate_answer(prompt))
        if self.verify:
            answer = verify_and_fix_answer(
                question, context, answer, settings=self.settings
            )

        if show_sources:
            print_formatted_answer(answer)
            for src in sources_info:
                print(f"\n[{src['number']}] Category: {src['category']}")
                print(f"    URL: {src['url']}")
                print(f"    Similarity Score: {src['score']:.4f}")
        return answer

    # -- voice helpers -------------------------------------------------
    def ask_from_audio_file(
        self, audio_path: str, transcriber: Any, k: int = 3
    ) -> str | None:
        """Transcribe an audio file, then answer the transcribed question."""
        question = transcriber.transcribe_audio(audio_path)
        logger.info("Transcribed question: %s", question)
        if not question:
            logger.warning("No clear speech recognised; please try again")
            return None
        return self.ask(question, k=k)

    def ask_by_voice(
        self, transcriber: Any, duration: int = 6, k: int = 3
    ) -> str | None:
        """Record from the microphone, transcribe, then answer."""
        from .speech import record_audio

        audio_path = record_audio(duration=duration)
        return self.ask_from_audio_file(audio_path, transcriber, k=k)
