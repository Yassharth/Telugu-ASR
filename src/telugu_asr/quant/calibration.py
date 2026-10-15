"""Dialect-stratified calibration-set selection for static PTQ / QAT.

Calibration data matters: on LibriSpeech, calibrating with random data instead of matched data
raised W8A8 test-other WER by 2.47 points (arXiv:2103.16827). If calibration audio is drawn
mostly from one dialect, quantization ranges are fitted to that dialect, which is exactly the
disparity WP3 tries to measure. Equal per-dialect allocation removes that confound.
"""

from __future__ import annotations

import random
from collections import defaultdict

from telugu_asr.data.manifest import Utterance


def stratified_calibration_set(
    utts: list[Utterance],
    n_total: int,
    key: str = "dialect",
    seed: int = 13,
    max_per_speaker: int = 5,
) -> list[Utterance]:
    """Equal count per group, capped per speaker so no single voice dominates a group."""
    groups: dict[str, list[Utterance]] = defaultdict(list)
    for u in utts:
        groups[str(getattr(u, key) or "unknown")].append(u)
    if not groups:
        return []
    rng = random.Random(seed)
    per_group = max(1, n_total // len(groups))
    chosen: list[Utterance] = []
    for g in sorted(groups):
        pool = groups[g][:]
        rng.shuffle(pool)
        per_spk: dict[str, int] = defaultdict(int)
        picked: list[Utterance] = []
        for u in pool:
            if per_spk[u.speaker] >= max_per_speaker:
                continue
            picked.append(u)
            per_spk[u.speaker] += 1
            if len(picked) >= per_group:
                break
        chosen.extend(picked)
    return chosen
