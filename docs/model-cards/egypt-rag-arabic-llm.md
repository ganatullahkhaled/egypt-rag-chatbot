---
language:
  - ar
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
Egyptian heritage, artifacts, and traditional crafts. Developed in
collaboration with Cairo University's Faculty of Archaeology.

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
- Not evaluated with published metrics yet.

## License

The chatbot code is MIT-licensed. These weights are a fine-tune of a base
model and remain subject to that base model's terms; check the base model
license before redistribution or commercial use.
