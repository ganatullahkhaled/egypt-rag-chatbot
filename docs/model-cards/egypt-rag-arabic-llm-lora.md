---
language:
  - ar
base_model: Qwen/Qwen2.5-1.5B-Instruct
license: other
library_name: peft
tags:
  - arabic
  - lora
  - adapter
  - rag
  - ancient-egypt
---

# Egypt RAG Arabic LLM — LoRA adapter

LoRA adapter for the Arabic generator of the
[Egypt RAG Chatbot](https://github.com/ganatullahkhaled/egypt-rag-chatbot).
This is the adapter only (~70 MB); for a ready-to-load model use the
merged version:
[GanatullahKhaled/egypt-rag-arabic-llm](https://huggingface.co/GanatullahKhaled/egypt-rag-arabic-llm).

Developed in collaboration with Cairo University's Faculty of Archaeology.
Intended for grounded Arabic Q&A over retrieved context about ancient
Egyptian heritage and crafts.

## Training

Base model: [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).
LoRA configuration: `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, target modules `q_proj`,
`k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.

## License

This adapter remains subject to the terms of its base model,
Qwen2.5-1.5B-Instruct (Apache 2.0).
