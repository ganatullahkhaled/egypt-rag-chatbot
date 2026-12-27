# Egypt RAG Chatbot

A retrieval-augmented generation (RAG) chatbot that answers questions in
Arabic about ancient Egyptian heritage, artifacts, and traditional crafts.
It combines a LoRA fine-tuned Arabic LLM, a ChromaDB knowledge base,
multilingual embeddings, fine-tuned Whisper voice input, and an optional
Groq-based hallucination check. Everything runs locally on CPU.

> **Status:** research / portfolio project. Model weights and the built
> vector database are not stored in this repository (see
> [Model downloads](#model-downloads)).

## Features

- **Grounded Arabic Q&A** — answers are generated from retrieved source
  chunks, with the sources and similarity scores available for inspection.
- **LoRA fine-tuned Arabic LLM** — a merged fine-tuned model served
  locally with Hugging Face Transformers on CPU.
- **Semantic retrieval** — `intfloat/multilingual-e5-base` embeddings
  indexed in ChromaDB (collection: `egypt_knowledge`) via LangChain.
- **Voice input** — ask by microphone or audio file using a fine-tuned
  `openai/whisper-small` model with a LoRA adapter, transcribed to Arabic.
- **Hallucination check (optional)** — the generated answer is verified
  against the retrieved context through the Groq API and corrected if it
  contains unsupported claims; any failure falls back to the original
  answer. Disabled automatically when no API key is configured.

## Architecture

```text
                 ┌────────────────────────────┐
  voice ───────► │ Whisper-small + LoRA       │ ──► Arabic question text
                 └────────────────────────────┘                │
  text ────────────────────────────────────────────────────────┤
                                                               ▼
                 ┌────────────────────────────┐   ┌────────────────────────┐
                 │ multilingual-e5-base       │──►│ ChromaDB               │
                 │ embeddings                 │   │ (egypt_knowledge)      │
                 └────────────────────────────┘   └───────────┬────────────┘
                                                              │ top-k chunks
                                                              ▼
                 ┌────────────────────────────┐   ┌────────────────────────┐
                 │ LoRA fine-tuned Arabic LLM │◄──│ prompt = context +     │
                 │ (local, CPU)               │   │ question               │
                 └───────────┬────────────────┘   └────────────────────────┘
                             │ draft answer
                             ▼
                 ┌────────────────────────────┐
                 │ Groq verification          │ ──► final Arabic answer
                 │ (optional, API key needed) │     + sources
                 └────────────────────────────┘
```

## Tech stack

| Area | Technology |
| --- | --- |
| Language | Python |
| LLM serving | PyTorch, Hugging Face Transformers, PEFT (LoRA) |
| Embeddings | `intfloat/multilingual-e5-base`, sentence-transformers |
| Vector store / RAG | ChromaDB, LangChain |
| Speech-to-text | Whisper-small (fine-tuned, LoRA), librosa, sounddevice |
| Answer verification | Groq API (optional) |
| Deployment | Docker / Docker Compose (CPU image, models mounted as volumes) |
| Ingestion | requests, BeautifulSoup, lxml |

## Knowledge base & data sources

The knowledge base was built from **41 Arabic web documents**
across **eight categories** — daily life (7), religion (6),
science and medicine (6), art and architecture (6), agriculture (5),
industries (4), general history (4), and government and military (3) —
split into **428 unique chunks** (2,500 characters, 500 overlap;
~157k words across the unique chunks) and embedded with
`intfloat/multilingual-e5-base` into ChromaDB.

Source domains: `ar.wikipedia.org` (23), `www.marefa.org` (4),
`hurghadalovers.com` (3), `mused.com` (2), `mawdoo3.com` (2),
`planting.mawdoo3.com` (2), and one each from
`www.independentarabia.com`, `jazeeljo.com`, `www.skynewsarabia.com`,
`arabicpost.net`, and `www.tboacademy.com`. The full source list is in
[`data/SOURCES.md`](data/SOURCES.md)
(machine-readable: [`data/sources.json`](data/sources.json)).

**The scraped corpus text is not redistributed in this repository** —
only the source URLs, for attribution and reproducibility. Arabic
Wikipedia content is CC BY-SA; the other sites' terms are not
verified here, so respect each site's terms/`robots.txt` if you
rebuild, and keep scraped text local unless you have permission to
share it. Chunk metadata (`source`, `category`, `filename`) keeps
every answer traceable to its origin page.

Rebuild the vector store locally:

```bash
# Scrape the documented source URLs and build ./vectordb
python scripts/build_vectordb.py --from-urls --output vectordb

# Or build from a local all_documents.json you already have
python scripts/build_vectordb.py --from-json path/to/all_documents.json --output vectordb

# List sources without any network access
python scripts/build_vectordb.py --dry-run
```

The build script deduplicates identical chunks before embedding and now
uses 1,000-character chunks (150 overlap) by default, so rebuilt stores
have more, smaller chunks than the original 428.

Pages change over time, so a rebuild may not reproduce the exact
original corpus.

## Repository structure

```text
egypt-rag-chatbot/
├── README.md
├── requirements.txt
├── Dockerfile            # CPU image (models mounted, not baked in)
├── docker-compose.yml    # one-command local deployment
├── .env.example          # configuration template (copy to .env)
├── src/
│   ├── cli.py            # command-line entry point
│   ├── config.py         # environment-based settings
│   ├── llm.py            # fine-tuned Arabic LLM loading + generation
│   ├── rag_pipeline.py   # retrieval, prompting, ask() / voice helpers
│   ├── speech.py         # Whisper transcription + microphone recording
│   └── verify.py         # optional Groq hallucination check
├── data/
│   ├── SOURCES.md        # knowledge-base source URLs + licensing notes
│   └── sources.json      # machine-readable source list (URLs only)
├── scripts/
│   └── build_vectordb.py # scrape/clean/chunk/embed -> ChromaDB
├── notebooks/
│   ├── demo.ipynb        # minimal demo using the src package
│   └── run_on_colab.ipynb # one-click Colab run (clone + models + chat)
└── tests/
    └── test_smoke.py     # lightweight tests, no model downloads needed
```

## Groq API key (hallucination check)

The Groq API key is used **only for the hallucination check**: after the
local model drafts an answer, Groq compares it with the retrieved sources
and corrects unsupported claims. The answer itself is generated by the
fine-tuned model, and retrieval and voice input do not use the key.

The key is optional. Without it the chatbot still works, but answers are
not checked. The check reduces hallucinations; it cannot guarantee there
are none. When enabled, the question, retrieved context and draft answer
are sent to Groq.

1. Sign in at [console.groq.com/keys](https://console.groq.com/keys) and
   create an API key.
2. Add it where you run the chatbot:
   - **Local / Docker:** `cp .env.example .env`, then set
     `GROQ_API_KEY=your-key` in `.env`.
   - **Google Colab:** open Secrets (key icon), add `GROQ_API_KEY`, turn on
     *Notebook access*, then run the notebook cells in order.

Never commit your key or paste it into code or a notebook. `.env` is
already listed in `.gitignore`.

## Quickstart

### Option A: Google Colab (no local install)

Open [`notebooks/run_on_colab.ipynb`](notebooks/run_on_colab.ipynb) in
Google Colab, select a T4 GPU runtime, and run the cells in order. The
notebook clones this repository, downloads the models from Hugging Face,
builds the knowledge base from the documented source URLs, and starts an
interactive chat. No accounts or Drive access are needed.

### Option B: Local (Python)

```bash
git clone https://github.com/ganatullahkhaled/egypt-rag-chatbot.git
cd egypt-rag-chatbot
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Download the models from Hugging Face
hf download GanatullahKhaled/egypt-rag-arabic-llm --local-dir models/merged-model
hf download GanatullahKhaled/egypt-whisper-arabic-lora --local-dir models/whisper-adapter

# Build the knowledge base from the documented source URLs
python scripts/build_vectordb.py --from-urls --output vectordb

cp .env.example .env             # optional: add GROQ_API_KEY for verification

# Ask a question, or start the interactive chat
python -m src.cli --question "ما هي أهم الصناعات عند المصريين القدماء؟" --show-sources
python -m src.cli --interactive
```

### Option C: Docker

Download the models and build the vector database as in Option B, then:

```bash
docker compose build
docker compose run --rm chatbot --question "ما هي أهم الصناعات عند المصريين القدماء؟"
docker compose run --rm chatbot              # interactive chat
```

CPU answers can take 1-3 minutes; a GPU (`DEVICE=cuda`) is much faster.

## Setup

Requirements: Python 3.10+, enough RAM/disk for the local models, and
PortAudio if you want microphone input
(Linux: `sudo apt-get install libportaudio2`, macOS: `brew install portaudio`).

```bash
git clone https://github.com/ganatullahkhaled/egypt-rag-chatbot.git
cd egypt-rag-chatbot
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# CPU-only PyTorch (recommended, matches development setup)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

cp .env.example .env             # then edit paths / API key
```

### Docker (recommended)

The image contains the code and CPU dependencies only; model weights
stay on your machine and are mounted (models read-only; `vectordb/`
writable, because Chroma writes to it), so the image stays
rebuildable and the multi-GB models never enter the build context.

```bash
# 1. Place models in ./models/merged-model and ./models/whisper-adapter,
#    and the Chroma store in ./vectordb (see Model downloads below).
# 2. Optional: cp .env.example .env  (set GROQ_API_KEY if wanted)
docker compose build
docker compose run --rm chatbot --question "ما هي أهم الصناعات عند المصريين القدماء؟"
docker compose run --rm chatbot              # interactive chat
docker compose run --rm chatbot --help       # all CLI options
```

## Model downloads

The model weights are too large for a Git repository and are **not**
included here. Download them separately and point `.env` at the folders:

| Artifact | Expected local path | Download |
| --- | --- | --- |
| Fine-tuned Arabic LLM (merged) | `models/merged-model/` | [GanatullahKhaled/egypt-rag-arabic-llm](https://huggingface.co/GanatullahKhaled/egypt-rag-arabic-llm) |
| LLM LoRA adapter (alternative to merged) | `models/lora-adapter/` | [GanatullahKhaled/egypt-rag-arabic-llm-lora](https://huggingface.co/GanatullahKhaled/egypt-rag-arabic-llm-lora) |
| Fine-tuned Whisper adapter | `models/whisper-adapter/` | [GanatullahKhaled/egypt-whisper-arabic-lora](https://huggingface.co/GanatullahKhaled/egypt-whisper-arabic-lora) |
| Built ChromaDB vector store | `vectordb/` | Rebuild from sources (below); not redistributed |

The base models (`openai/whisper-small`,
`intfloat/multilingual-e5-base`) are downloaded automatically from
Hugging Face on first run.

To rebuild the vector store from the documented web sources instead,
see [Knowledge base & data sources](#knowledge-base--data-sources):

```bash
python scripts/build_vectordb.py --from-urls --output vectordb
```

## Configuration

All settings come from environment variables (see `.env.example`):

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODEL_PATH` | `models/merged-model` | Fine-tuned LLM folder |
| `VECTORDB_PATH` | `vectordb` | ChromaDB persist directory |
| `WHISPER_BASE_MODEL` | `openai/whisper-small` | Base Whisper model |
| `WHISPER_ADAPTER_PATH` | `models/whisper-adapter` | Fine-tuned Whisper adapter |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-base` | Embedding model |
| `COLLECTION_NAME` | `egypt_knowledge` | Chroma collection name |
| `DEVICE` | `cpu` | Inference device |
| `MAX_NEW_TOKENS` | `400` | Generation length limit |
| `TEMPERATURE` / `TOP_P` | `0` / `0.9` | `0` = no sampling; `TOP_P` applies only when sampling |
| `GROQ_API_KEY` | *(empty)* | Enables the verification step |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Verification model |

Never commit a real `.env` or API key.

## Usage

Text question:

```python
from src.config import Settings
from src.rag_pipeline import EgyptRAGChatbot

chatbot = EgyptRAGChatbot(Settings.from_env())
answer = chatbot.ask(
    "ما هي أهم الصناعات التي عرفها المصريون القدماء؟",
    show_sources=True,
)
print(answer)
```

Voice question (microphone or audio file):

```python
from src.speech import WhisperTranscriber

transcriber = WhisperTranscriber(Settings.from_env())
answer = chatbot.ask_by_voice(transcriber, duration=6)
# or: chatbot.ask_from_audio_file("question.wav", transcriber)
```

Or open `notebooks/demo.ipynb`. Note that CPU inference is slow:
expect roughly 1–3 minutes per answer on typical hardware.

## Evaluation

**Whisper adapter:** LoRA on `openai/whisper-small` (`r=32`, `alpha=64`,
dropout `0.05`, target modules `q_proj`, `k_proj`, `v_proj`, `out_proj`).
It was trained on 2,829 generated Arabic sentences about ancient Egypt
(kings and dynasties, monuments, daily life, religion, artifacts)
converted to speech with Google TTS at 16 kHz, augmented with speed
changes and background noise to 7,872 samples, and split by sentence
into train / validation / test sets.

Results on 150 synthetic test sentences:

| Model | Scoring | WER | CER | Exact matches |
| --- | --- | --- | --- | --- |
| `whisper-small` | raw | 31.66% | 7.77% | 4/150 |
| `whisper-small` | normalized | 27.53% | 6.48% | 12/150 |
| Fine-tuned (LoRA) | raw | 12.08% | 4.04% | 77/150 |
| Fine-tuned (LoRA) | normalized | 11.33% | 3.75% | 79/150 |

Normalized scoring ignores diacritics, punctuation and alef/hamza-on-alef
variants.

To reproduce, run
[`notebooks/evaluate_whisper.ipynb`](notebooks/evaluate_whisper.ipynb) on a
GPU. It scores the adapter and plain `whisper-small` on the 150 test sentences
in [`data/whisper_test_sentences.csv`](data/whisper_test_sentences.csv).

These sentences come from the development training notebook. The audio is
synthetic (gTTS) and the sentences share templates with the training data, so
the scores do not represent performance on real speakers.

On a separate held-out set of 296 original (non-augmented) synthetic test
sentences, the fine-tuned model scored WER 11.09%, CER 3.11%, with exact
matches on 157/296 sentences (53.0%); most remaining errors were historical
proper nouns.

**Arabic LLM:** [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (Apache 2.0) fine-tuned
with QLoRA (4-bit NF4, double quantization, bf16 compute): LoRA `r=16`,
`lora_alpha=32`, `lora_dropout=0.05`, target modules `q_proj`, `k_proj`,
`v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.

Training data: 1,053 Arabic question-answer pairs about ancient Egypt in
instruction format (949 train / 104 validation), covering the same eight
categories as the knowledge base. Training ran for 3 epochs (177 steps,
effective batch size 16, learning rate 2e-4 with a cosine schedule,
max sequence length 1024) on an NVIDIA T4. Training loss fell from 2.41
to 1.32 (final train loss 1.664; validation loss 1.647 at step 100).

Still to be evaluated: retrieval quality, answer groundedness with and without
verification, and end-to-end latency on CPU.

## Limitations

- CPU-only inference is slow (minutes per answer).
- Answer quality is bounded by the knowledge base; questions outside
  the corpus should be declined by the prompt, but this is not
  guaranteed.
- The optional verification step depends on an external API (Groq)
  and sends the question, retrieved context, and draft answer to it.
- Voice input needs a local microphone and PortAudio.
