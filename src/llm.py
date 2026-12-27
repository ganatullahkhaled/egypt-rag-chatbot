"""Loading and generation for the LoRA fine-tuned Arabic LLM.

Heavy dependencies (torch / transformers) are imported lazily inside
methods so that importing this module stays cheap and works in
environments where they are not installed (e.g. smoke tests).
"""

from __future__ import annotations

import logging
from typing import Any

from .config import Settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "أنت مساعد متخصص في الحضارة المصرية القديمة. "
    "أجب بدقة ووضوح باللغة العربية بناءً على المعلومات المقدمة فقط."
)


class ArabicLLM:
    """A locally hosted, fine-tuned Arabic causal LM running on CPU."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self._tokenizer: Any = None
        self._model: Any = None

    def load(self) -> None:
        """Load tokenizer and model (idempotent)."""
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        s = self.settings
        logger.info("Loading tokenizer from %s", s.model_path)
        self._tokenizer = AutoTokenizer.from_pretrained(
            s.model_path, trust_remote_code=s.trust_remote_code
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        logger.info("Loading model on %s (this can take a couple of minutes)", s.device)
        self._model = AutoModelForCausalLM.from_pretrained(
            s.model_path,
            device_map=s.device,
            torch_dtype=torch.float32,
            trust_remote_code=s.trust_remote_code,
            low_cpu_mem_usage=True,
        )
        self._model.eval()
        logger.info("Model loaded")

    def generate_answer(self, prompt: str) -> str:
        """Generate an Arabic answer for ``prompt`` (original notebook logic)."""
        import torch

        self.load()
        s = self.settings
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        try:
            text = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:  # tokenizer without a chat template
            text = f"{SYSTEM_PROMPT}\n\n{prompt}"

        inputs = self._tokenizer(text, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=s.max_new_tokens,
                **(
                    {"do_sample": True, "temperature": s.temperature, "top_p": s.top_p}
                    if s.temperature > 0
                    else {"do_sample": False}
                ),
                repetition_penalty=s.repetition_penalty,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )
        input_len = inputs["input_ids"].shape[1]
        generated = outputs[0][input_len:]
        response = self._tokenizer.decode(generated, skip_special_tokens=True)
        return response.strip()
