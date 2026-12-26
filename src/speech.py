"""Voice input: fine-tuned Whisper (base model + LoRA adapter).

Heavy dependencies are imported lazily so this module can be imported
without torch / transformers / audio libraries installed.
"""

from __future__ import annotations

import logging
from typing import Any

from .config import Settings

logger = logging.getLogger(__name__)


class WhisperTranscriber:
    """Arabic speech-to-text using Whisper-small with a LoRA adapter."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self._processor: Any = None
        self._model: Any = None
        self._forced_decoder_ids: Any = None

    def load(self) -> None:
        """Load processor, base model, and LoRA adapter (idempotent)."""
        if self._model is not None:
            return
        import torch
        from peft import PeftModel
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        s = self.settings
        logger.info("Loading Whisper processor from %s", s.whisper_adapter_path)
        self._processor = WhisperProcessor.from_pretrained(s.whisper_adapter_path)

        logger.info("Loading base Whisper model %s on %s", s.whisper_base_model, s.device)
        base = WhisperForConditionalGeneration.from_pretrained(
            s.whisper_base_model,
            device_map=s.device,
            torch_dtype=torch.float32,
        )
        self._model = PeftModel.from_pretrained(base, s.whisper_adapter_path)
        self._model.eval()
        self._forced_decoder_ids = self._processor.get_decoder_prompt_ids(
            language="arabic", task="transcribe"
        )
        logger.info("Whisper model ready")

    def transcribe_audio(self, audio_path: str) -> str:
        """Transcribe an audio file (wav/mp3/...) to Arabic text."""
        import librosa
        import torch

        self.load()
        audio, _sr = librosa.load(audio_path, sr=16000)
        input_features = self._processor.feature_extractor(
            audio, sampling_rate=16000, return_tensors="pt"
        ).input_features.to(self._model.device)
        with torch.no_grad():
            predicted_ids = self._model.generate(
                input_features,
                forced_decoder_ids=self._forced_decoder_ids,
            )
        text = self._processor.batch_decode(
            predicted_ids, skip_special_tokens=True
        )[0]
        return text.strip()


def record_audio(
    filename: str = "question.wav", duration: int = 6, samplerate: int = 16000
) -> str:
    """Record ``duration`` seconds from the microphone into ``filename``.

    Requires a local machine with a microphone and PortAudio
    (Linux: ``sudo apt-get install libportaudio2``; macOS: ``brew install portaudio``).
    """
    import sounddevice as sd
    import soundfile as sf

    logger.info("Recording for %s seconds...", duration)
    recording = sd.rec(
        int(duration * samplerate), samplerate=samplerate, channels=1, dtype="float32"
    )
    sd.wait()
    sf.write(filename, recording, samplerate)
    logger.info("Saved recording to %s", filename)
    return filename
