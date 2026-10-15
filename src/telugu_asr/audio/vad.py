"""Voice activity detection and segment splitting.

``energy_vad`` is dependency-free and deterministic (good for tests and very small devices) but
weak in non-stationary noise. ``silero_vad`` is the recommended runtime option for noisy input.
Neither has been evaluated on Telugu field audio in this project yet.
"""

from __future__ import annotations

import numpy as np

from telugu_asr.audio.io import Audio
from telugu_asr.types import Segment


def frame_energy_db(wav: Audio, sr: int, frame_ms: float = 25.0, hop_ms: float = 10.0) -> np.ndarray:
    frame = max(1, int(sr * frame_ms / 1000))
    hop = max(1, int(sr * hop_ms / 1000))
    if len(wav) < frame:
        wav = np.pad(wav, (0, frame - len(wav)))
    n = 1 + (len(wav) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    frames = wav[idx]
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    return 20.0 * np.log10(rms + 1e-12)


def energy_vad(
    wav: Audio,
    sr: int,
    threshold_db: float = -40.0,
    min_speech_s: float = 0.3,
    min_silence_s: float = 0.3,
    pad_s: float = 0.1,
    hop_ms: float = 10.0,
) -> list[Segment]:
    """Threshold is relative to the file's peak frame energy, so it is gain-invariant."""
    db = frame_energy_db(wav, sr, hop_ms=hop_ms)
    if db.size == 0:
        return []
    active = db > (db.max() + threshold_db)
    hop_s = hop_ms / 1000.0
    segs: list[Segment] = []
    start: int | None = None
    for i, a in enumerate(active):
        if a and start is None:
            start = i
        elif not a and start is not None:
            segs.append(Segment(start * hop_s, i * hop_s))
            start = None
    if start is not None:
        segs.append(Segment(start * hop_s, len(active) * hop_s))
    return _postprocess(segs, len(wav) / sr, min_speech_s, min_silence_s, pad_s)


def _postprocess(
    segs: list[Segment], total_s: float, min_speech_s: float, min_silence_s: float, pad_s: float
) -> list[Segment]:
    merged: list[Segment] = []
    for s in segs:
        if merged and s.start - merged[-1].end < min_silence_s:
            merged[-1] = Segment(merged[-1].start, s.end)
        else:
            merged.append(s)
    out = [
        Segment(max(0.0, s.start - pad_s), min(total_s, s.end + pad_s)) for s in merged if s.duration >= min_speech_s
    ]
    return out


def silero_vad(wav: Audio, sr: int) -> list[Segment]:  # pragma: no cover - optional dependency
    try:
        import torch
        from silero_vad import get_speech_timestamps, load_silero_vad
    except ImportError as e:
        raise ImportError("install extras: pip install 'telugu-asr[edge]'") from e
    model = load_silero_vad()
    ts = get_speech_timestamps(torch.from_numpy(wav), model, sampling_rate=sr, return_seconds=True)
    return [Segment(float(t["start"]), float(t["end"])) for t in ts]


def split_long(segs: list[Segment], max_s: float) -> list[Segment]:
    """Cut segments longer than max_s into equal pieces (ASR memory bound on edge devices)."""
    out: list[Segment] = []
    for s in segs:
        if s.duration <= max_s:
            out.append(s)
            continue
        n = int(np.ceil(s.duration / max_s))
        step = s.duration / n
        out.extend(Segment(s.start + k * step, s.start + (k + 1) * step) for k in range(n))
    return out


def detect_segments(wav: Audio, sr: int, method: str, threshold_db: float, min_s: float, max_s: float) -> list[Segment]:
    total = len(wav) / sr
    if method == "none":
        segs = [Segment(0.0, total)]
    elif method == "energy":
        segs = energy_vad(wav, sr, threshold_db=threshold_db, min_speech_s=min_s)
    elif method == "silero":
        segs = silero_vad(wav, sr)
    else:
        raise ValueError(f"unknown VAD method: {method}")
    return split_long(segs, max_s)


def slice_audio(wav: Audio, sr: int, seg: Segment) -> Audio:
    return wav[int(seg.start * sr) : int(seg.end * sr)]
