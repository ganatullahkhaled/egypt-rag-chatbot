# Egypt RAG Chatbot — CPU inference image.
# Model weights are NOT baked into the image (they are several GB);
# mount them at runtime (see docker-compose.yml / README).
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    MODEL_PATH=/app/models/merged-model \
    VECTORDB_PATH=/app/vectordb \
    WHISPER_ADAPTER_PATH=/app/models/whisper-adapter \
    DEVICE=cpu

# System libraries: PortAudio + libsndfile + ffmpeg for voice input.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libportaudio2 libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only PyTorch first (matches the development setup and keeps the
# image far smaller than the CUDA build), then the rest.
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt

COPY src/ src/
COPY scripts/ scripts/
# Source list only (URLs/attribution) — scraped corpus text is never included
COPY data/sources.json data/SOURCES.md data/

RUN useradd --create-home appuser \
    && mkdir -p /app/models /app/vectordb /app/.cache/huggingface \
    && chown -R appuser:appuser /app
USER appuser

# Default: interactive text chat. Override, e.g.:
#   docker compose run --rm chatbot --question "..."
#   docker compose run --rm chatbot --audio /app/question.wav
ENTRYPOINT ["python", "-m", "src.cli"]
CMD ["--interactive"]
