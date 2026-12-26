"""Environment-based configuration for the Egypt RAG chatbot.

All paths and secrets come from environment variables (optionally loaded
from a local ``.env`` file that must never be committed). Nothing here
points at a personal machine or a hosted-notebook filesystem.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv(path: Path | None = None) -> None:
    """Load ``KEY=value`` pairs from a local .env file, if present.

    Existing environment variables always win. This intentionally avoids
    an extra dependency for such a small job.
    """
    env_path = path or Path(".env")
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Runtime settings, populated from the environment."""

    # Local model / data locations (downloaded separately, never committed)
    model_path: str = "models/merged-model"
    vectordb_path: str = "vectordb"
    whisper_base_model: str = "openai/whisper-small"
    whisper_adapter_path: str = "models/whisper-adapter"

    # Embeddings / vector store
    embedding_model: str = "intfloat/multilingual-e5-base"
    collection_name: str = "egypt_knowledge"
    device: str = "cpu"

    # Generation (defaults preserved from the original notebook)
    max_new_tokens: int = 400
    temperature: float = 0.3
    top_p: float = 0.9
    repetition_penalty: float = 1.1

    # Optional Groq hallucination-check step (env-only secret)
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    groq_api_url: str = "https://api.groq.com/openai/v1/chat/completions"

    # Only enable if a model genuinely ships custom code you trust.
    trust_remote_code: bool = False

    @classmethod
    def from_env(cls, dotenv_path: Path | None = None) -> "Settings":
        _load_dotenv(dotenv_path)
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        return cls(
            model_path=os.getenv("MODEL_PATH", cls.model_path),
            vectordb_path=os.getenv("VECTORDB_PATH", cls.vectordb_path),
            whisper_base_model=os.getenv(
                "WHISPER_BASE_MODEL", cls.whisper_base_model
            ),
            whisper_adapter_path=os.getenv(
                "WHISPER_ADAPTER_PATH", cls.whisper_adapter_path
            ),
            embedding_model=os.getenv("EMBEDDING_MODEL", cls.embedding_model),
            collection_name=os.getenv("COLLECTION_NAME", cls.collection_name),
            device=os.getenv("DEVICE", cls.device),
            max_new_tokens=int(os.getenv("MAX_NEW_TOKENS", cls.max_new_tokens)),
            temperature=float(os.getenv("TEMPERATURE", cls.temperature)),
            top_p=float(os.getenv("TOP_P", cls.top_p)),
            repetition_penalty=float(
                os.getenv("REPETITION_PENALTY", cls.repetition_penalty)
            ),
            groq_api_key=os.getenv("GROQ_API_KEY", ""),
            groq_model=os.getenv("GROQ_MODEL", cls.groq_model),
            groq_api_url=os.getenv("GROQ_API_URL", cls.groq_api_url),
            trust_remote_code=_env_bool("TRUST_REMOTE_CODE", False),
        )

    def missing_paths(self) -> list[str]:
        """Return configured local paths that do not exist yet."""
        missing = []
        for label, value in (
            ("MODEL_PATH", self.model_path),
            ("VECTORDB_PATH", self.vectordb_path),
            ("WHISPER_ADAPTER_PATH", self.whisper_adapter_path),
        ):
            if not Path(value).exists():
                missing.append(f"{label}={value}")
        return missing
