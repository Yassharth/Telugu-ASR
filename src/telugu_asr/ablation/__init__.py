"""ASR fine-tuning ablation: eval slice, nested data rungs, compute-matched arms, paired contrasts."""

from __future__ import annotations

# Arm name -> (rung name, step multiplier). The grid is fixed here so every track runs the same arms.
GRID: dict[str, tuple[str | None, int]] = {
    "zs": (None, 0),  # zero-shot: no training
    "r4": ("4h", 1),
    "r16": ("16h", 1),
    "r64": ("64h", 1),
    "r64_long": ("64h", 4),  # the one arm that spends compute on training length (x long_multiplier)
    "full": ("full", 1),  # confirmatory: the whole clean pool at the same step budget
    "full_long": ("full", 4),  # added 2026-11-30 after V4: the full pool at r64_long's steps (rule V6)
    # added 2026-12-01 for Track M: the rest of a 4x S ladder (rules M7-M9), so data scaling is also read at 4x S
    "r4_long": ("4h", 4),
    "r16_long": ("16h", 4),
}
TRACK_ARMS: dict[str, list[str]] = {
    # The pre-registered grid, then the 4x S ladder added 2026-12-01 after V4/V6 found Whisper step-limited at S.
    "M": ["zs", "r4", "r16", "r64", "r64_long", "full", "full_long", "r16_long", "r4_long"],
    # full: held out of the fit, checks V3 directly. r64_long: 4x steps on 64 h, separates data- from step-limited (V4)
    # full_long: 64 h vs full once both train 4x S, the question V4 left open (V6)
    "V": ["zs", "r4", "r16", "r64", "r64_long", "full", "full_long"],
}
