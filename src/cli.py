"""Command-line entry point for the Egypt RAG chatbot.

Examples:
    python -m src.cli --question "ما هي أهم الصناعات عند المصريين القدماء؟"
    python -m src.cli --audio question.wav
    python -m src.cli --interactive
"""

from __future__ import annotations

import argparse
import logging
import sys

from .config import Settings
from .rag_pipeline import EgyptRAGChatbot, print_formatted_answer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Egypt RAG Chatbot (Arabic Q&A)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--question", help="Ask one text question and exit")
    group.add_argument("--audio", help="Transcribe an audio file, answer, and exit")
    group.add_argument(
        "--interactive", action="store_true", help="Interactive text chat loop"
    )
    parser.add_argument("--k", type=int, default=3, help="Retrieved chunks (default 3)")
    parser.add_argument(
        "--show-sources", action="store_true", help="Print retrieved sources"
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Disable the optional Groq hallucination check",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = Settings.from_env()

    missing = settings.missing_paths()
    # Whisper adapter is only required for audio input.
    if not args.audio:
        missing = [m for m in missing if not m.startswith("WHISPER_ADAPTER_PATH")]
    if missing:
        print(
            "Missing local model/data folders (download them first, "
            "see README 'Model downloads'):",
            file=sys.stderr,
        )
        for item in missing:
            print(f"  - {item}", file=sys.stderr)
        return 2

    chatbot = EgyptRAGChatbot(settings, verify=not args.no_verify)

    if args.audio:
        from .speech import WhisperTranscriber

        answer = chatbot.ask_from_audio_file(
            args.audio, WhisperTranscriber(settings), k=args.k
        )
        if answer:
            print_formatted_answer(answer)
        return 0

    if args.question:
        answer = chatbot.ask(
            args.question, k=args.k, show_sources=args.show_sources
        )
        if not args.show_sources:
            print_formatted_answer(answer)
        return 0

    # Default / --interactive: simple REPL (Ctrl+C or 'exit' to quit).
    print("Egypt RAG Chatbot - type your question in Arabic, or exit to quit")
    while True:
        try:
            question = input("\nYour question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            return 0
        answer = chatbot.ask(
            question, k=args.k, show_sources=args.show_sources
        )
        if not args.show_sources:
            print_formatted_answer(answer)


if __name__ == "__main__":
    raise SystemExit(main())
