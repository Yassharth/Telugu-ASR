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
}
TRACK_ARMS: dict[str, list[str]] = {
    "M": ["zs", "r4", "r16", "r64", "r64_long", "full"],
    # full: held out of the fit, checks V3 directly. r64_long: 4x steps on 64 h, separates data- from step-limited (V4)
    "V": ["zs", "r4", "r16", "r64", "r64_long", "full"],
}
