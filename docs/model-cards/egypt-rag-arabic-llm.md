---
language:
  - ar
base_model: Qwen/Qwen2.5-1.5B-Instruct
license: other
library_name: transformers
pipeline_tag: text-generation
tags:
  - arabic
  - lora
  - fine-tuned
  - rag
  - ancient-egypt
---

# Egypt RAG Arabic LLM (merged)

Merged LoRA fine-tuned Arabic language model used as the generator in the
[Egypt RAG Chatbot](https://github.com/ganatullahkhaled/egypt-rag-chatbot),
a retrieval-augmented chatbot that answers Arabic questions about ancient
Egyptian heritage, artifacts, and traditional crafts.

The model is intended to answer from retrieved context supplied in the
prompt (ChromaDB + `intfloat/multilingual-e5-base` embeddings), not from
its own memorized knowledge. It runs locally on CPU with Hugging Face
Transformers (float32).

## Usage

See the GitHub repository for the full pipeline (retrieval, prompting,
optional Groq hallucination check, Whisper voice input, Docker setup).
Download this model into `models/merged-model/` or point `MODEL_PATH`
at a local copy.

## Limitations

- CPU inference is slow (minutes per answer).
- Answer quality depends on the retrieved knowledge base; questions
  outside the corpus may still produce unsupported answers.
- Retrieval quality and answer groundedness are not yet formally evaluated.

## Training

Base model: [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct),
fine-tuned with QLoRA (4-bit NF4, double quantization, bf16 compute).
LoRA configuration: `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, target modules `q_proj`,
`k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.

Training data: 1,053 Arabic question-answer pairs across eight heritage
categories (949 train / 104 validation), 3 epochs, effective batch size 16,
learning rate 2e-4 with a cosine schedule, on an NVIDIA T4. Final train loss
1.664; validation loss 1.647.

The chatbot's knowledge base is built from 41 Arabic source documents in
8 categories (428 unique chunks), embedded with
`intfloat/multilingual-e5-base` into ChromaDB. See the GitHub repository
for the documented source list.

## License

These weights are a fine-tune of Qwen2.5-1.5B-Instruct, which is released
under Apache 2.0; its terms continue to apply.
