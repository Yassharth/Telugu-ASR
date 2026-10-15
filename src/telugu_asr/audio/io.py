"""Load any audio file as 16 kHz mono float32 in [-1, 1]."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt

Audio = npt.NDArray[np.float32]


class AudioError(ValueError):
    """Raised for unreadable, empty or silent input."""


def to_mono(wav: npt.NDArray[np.floating]) -> Audio:
    """(samples,) or (samples, channels) -> (samples,)."""
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    elif arr.ndim != 1:
        raise AudioError(f"expected 1-D or 2-D audio, got shape {arr.shape}")
    return arr


def resample(wav: Audio, orig_sr: int, target_sr: int) -> Audio:
    if orig_sr == target_sr:
        return wav
    try:
        import torch
        import torchaudio.functional as AF
    except ImportError:  # pragma: no cover - exercised only without torchaudio
        # Linear interpolation fallback: acceptable for tests, not for training data.
        n_out = round(len(wav) * target_sr / orig_sr)
        x_old = np.linspace(0.0, 1.0, num=len(wav), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
        return np.interp(x_new, x_old, wav).astype(np.float32)
    t = torch.from_numpy(wav).unsqueeze(0)
    return AF.resample(t, orig_sr, target_sr).squeeze(0).numpy().astype(np.float32)


def load_audio(path: str | Path, target_sr: int = 16000) -> Audio:
    """Read, downmix, resample, validate. 8 kHz telephony audio is upsampled (bandwidth is not
    recovered; evaluate 8 kHz input separately)."""
    p = Path(path)
    if not p.is_file():
        raise AudioError(f"audio file not found: {p}")
    try:
        import soundfile as sf
    except ImportError as e:  # pragma: no cover
        raise ImportError("install extras: pip install 'telugu-asr[models]'") from e
    try:
        data, sr = sf.read(str(p), dtype="float32", always_2d=False)
    except Exception as e:  # soundfile raises RuntimeError/LibsndfileError
        raise AudioError(f"cannot decode {p}: {e}") from e
    wav = resample(to_mono(data), int(sr), target_sr)
    validate(wav, target_sr)
    return wav


def validate(wav: Audio, sr: int, min_s: float = 0.1) -> None:
    if wav.size == 0:
        raise AudioError("empty audio")
    if not np.isfinite(wav).all():
        raise AudioError("audio contains NaN/Inf")
    if wav.size / sr < min_s:
        raise AudioError(f"audio shorter than {min_s}s")
    peak = float(np.abs(wav).max())
    if peak == 0.0:
        raise AudioError("audio is digital silence")
