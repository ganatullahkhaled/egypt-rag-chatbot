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

## Training

Training data: 2,829 generated Arabic sentences about ancient Egyptian
heritage, converted to speech with Google TTS (16 kHz mono), augmented with
speed changes and background noise to 7,872 samples. Sentence-level split:
5,508 train / 1,180 validation / 296 test (original, non-augmented).

## Evaluation

150 test sentences, synthetic speech (gTTS). The sentences share templates
with the training data.

| Model | Scoring | WER | CER | Exact matches |
| --- | --- | --- | --- | --- |
| `whisper-small` | raw | 31.66% | 7.77% | 4/150 |
| `whisper-small` | normalized | 27.53% | 6.48% | 12/150 |
| Fine-tuned (LoRA) | raw | 12.08% | 4.04% | 77/150 |
| Fine-tuned (LoRA) | normalized | 11.33% | 3.75% | 79/150 |

Normalized scoring ignores diacritics, punctuation and alef/hamza-on-alef
variants.

On a separate held-out set of 296 original synthetic sentences, the
fine-tuned model scored WER 11.09%, CER 3.11%, with 157/296 exact matches.
Most remaining errors are historical proper nouns.

## Limitations

- Evaluated on synthetic (gTTS) speech only, not on real speakers.
- Tuned for the chatbot's question-answering setting; performance on
  other Arabic speech domains is unverified.

## License

Whisper base model terms apply to the
underlying model.
