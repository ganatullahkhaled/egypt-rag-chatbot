"""Embedding model shared by the build script and the chatbot."""

from __future__ import annotations

from typing import Any

from .config import Settings


def embedding_kwargs(settings: Settings) -> dict:
    """E5 models expect "query: " / "passage: " before every input."""
    encode: dict = {"normalize_embeddings": True}
    query: dict = {"normalize_embeddings": True}
    if "e5" in settings.embedding_model.lower():
        encode["prompt"] = "passage: "
        query["prompt"] = "query: "
    return {
        "model_name": settings.embedding_model,
        "model_kwargs": {"device": settings.device},
        "encode_kwargs": encode,
        "query_encode_kwargs": query,
    }


def make_embeddings(settings: Settings) -> Any:
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(**embedding_kwargs(settings))
