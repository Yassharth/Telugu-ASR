"""ASR protocol and factory."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from telugu_asr.audio.io import Audio
from telugu_asr.config import ASRConfig


@runtime_checkable
class ASRModel(Protocol):
    """Transcribe 16 kHz mono float32 chunks to Telugu text (one string per chunk)."""

    decoder: str

    def transcribe(self, chunks: list[Audio], sample_rate: int = 16000) -> list[str]: ...


def build_asr(cfg: ASRConfig) -> ASRModel:
    if cfg.backend == "hf_multilingual":
        from telugu_asr.asr.indicconformer import HFIndicConformer

        return HFIndicConformer(cfg)
    if cfg.backend == "nemo_telugu":
        from telugu_asr.asr.indicconformer import NeMoIndicConformer

        return NeMoIndicConformer(cfg)
    raise ValueError(f"unknown ASR backend: {cfg.backend}")
