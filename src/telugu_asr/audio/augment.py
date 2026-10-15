"""Training-time noise and reverberation augmentation.

RESPIN "noisy" means transcript mismatch, not acoustic noise (<1% of clean files are below 4 dB
SNR), and Vaani was recorded in quiet rooms, so acoustic robustness has to be synthesized.
"""

from __future__ import annotations

import numpy as np

from telugu_asr.audio.io import Audio


def mix_at_snr(speech: Audio, noise: Audio, snr_db: float, rng: np.random.Generator) -> Audio:
    """Add ``noise`` to ``speech`` at the requested SNR (dB). Noise is looped/cropped to length."""
    if speech.size == 0:
        return speech
    if noise.size == 0:
        raise ValueError("empty noise clip")
    if noise.size < speech.size:
        reps = int(np.ceil(speech.size / noise.size))
        noise = np.tile(noise, reps)
    start = int(rng.integers(0, noise.size - speech.size + 1))
    noise = noise[start : start + speech.size]
    p_s = float(np.mean(speech.astype(np.float64) ** 2)) + 1e-12
    p_n = float(np.mean(noise.astype(np.float64) ** 2)) + 1e-12
    scale = np.sqrt(p_s / (p_n * 10.0 ** (snr_db / 10.0)))
    out = speech + scale * noise
    peak = float(np.abs(out).max())
    if peak > 1.0:
        out = out / peak  # avoid clipping; preserves SNR
    return out.astype(np.float32)


def apply_rir(speech: Audio, rir: Audio) -> Audio:
    """Convolve with a room impulse response, keep original length and RMS."""
    if rir.size == 0:
        return speech
    rir = rir / (np.sqrt(np.sum(rir.astype(np.float64) ** 2)) + 1e-12)
    wet = np.convolve(speech, rir)[: speech.size]
    rms_in = np.sqrt(np.mean(speech.astype(np.float64) ** 2)) + 1e-12
    rms_out = np.sqrt(np.mean(wet**2)) + 1e-12
    return (wet * (rms_in / rms_out)).astype(np.float32)


def augment(
    speech: Audio,
    noises: list[Audio],
    rirs: list[Audio],
    snr_choices: list[float],
    p_noise: float,
    p_rir: float,
    rng: np.random.Generator,
) -> tuple[Audio, dict[str, float | str]]:
    """Return augmented audio and a record of what was applied (log it in the manifest)."""
    meta: dict[str, float | str] = {}
    out = speech
    if rirs and rng.random() < p_rir:
        k = int(rng.integers(len(rirs)))
        out = apply_rir(out, rirs[k])
        meta["rir"] = k
    if noises and rng.random() < p_noise:
        k = int(rng.integers(len(noises)))
        snr = float(rng.choice(snr_choices))
        out = mix_at_snr(out, noises[k], snr, rng)
        meta["noise"] = k
        meta["snr_db"] = snr
    return out, meta
