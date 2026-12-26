---
language:
  - ar
license: other
library_name: peft
base_model: openai/whisper-small
pipeline_tag: automatic-speech-recognition
tags:
  - arabic
  - whisper
  - lora
  - speech-recognition
  - ancient-egypt
---

# Egypt Whisper Arabic — LoRA adapter

Fine-tuned LoRA adapter on `openai/whisper-small` for Arabic voice input
in the [Egypt RAG Chatbot](https://github.com/ganatullahkhaled/egypt-rag-chatbot).
It transcribes spoken Arabic questions about ancient Egyptian heritage,
which are then answered by the RAG pipeline.

## Usage

Load `openai/whisper-small` as the base model and attach this adapter
with PEFT, as implemented in `src/speech.py` of the GitHub repository.
Transcription forces Arabic decoding.

## LoRA configuration

`r=32`, `lora_alpha=64`, `lora_dropout=0.05`, target modules `q_proj`,
`k_proj`, `v_proj`, `out_proj`. Requires `peft>=0.19.1`.

## Limitations

- No published word-error-rate evaluation yet.
- Tuned for the chatbot's question-answering setting; performance on
  other Arabic speech domains is unverified.

## License

Whisper base model terms apply to the
underlying model.
