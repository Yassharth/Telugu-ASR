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
    # added 2026-12-02 for Track M, after its grid finished (rules M10-M17): a learning-rate sweep at 4 h and 16 h,
    # at S and 4x S, and two more seeds of 64 h and full at S
    "r4_lr3e-5": ("4h", 1),
    "r16_lr3e-5": ("16h", 1),
    "r4_lr1e-5": ("4h", 1),
    "r16_lr1e-5": ("16h", 1),
    "r4_long_lr3e-5": ("4h", 4),
    "r16_long_lr3e-5": ("16h", 4),
    "r4_long_lr1e-5": ("4h", 4),
    "r16_long_lr1e-5": ("16h", 4),
    "r64_s2": ("64h", 1),
    "full_s2": ("full", 1),
    "r64_s3": ("64h", 1),
    "full_s3": ("full", 1),
    # added 2026-12-02 after the sweep found lr 1e-5 far better than 1e-4 at 4 h and 16 h (rules M18-M26): the rest
    # of the ladder at lr 1e-5, at S and 4x S
    "r64_lr1e-5": ("64h", 1),
    "full_lr1e-5": ("full", 1),
    "r64_long_lr1e-5": ("64h", 4),
    "full_long_lr1e-5": ("full", 4),
}
# The data ladder proper (one arm per rung and step budget). Only these arms enter the scaling fits.
LADDER_ARMS = frozenset({"zs", "r4", "r16", "r64", "full", "r4_long", "r16_long", "r64_long", "full_long"})
# Per-arm overrides of the track's default learning rate and seed. Arms not listed use the defaults.
ARM_HPARAMS: dict[str, dict[str, float | int]] = {
    "r4_lr3e-5": {"lr": 3e-5},
    "r16_lr3e-5": {"lr": 3e-5},
    "r4_lr1e-5": {"lr": 1e-5},
    "r16_lr1e-5": {"lr": 1e-5},
    "r4_long_lr3e-5": {"lr": 3e-5},
    "r16_long_lr3e-5": {"lr": 3e-5},
    "r4_long_lr1e-5": {"lr": 1e-5},
    "r16_long_lr1e-5": {"lr": 1e-5},
    "r64_s2": {"seed": 14},
    "full_s2": {"seed": 14},
    "r64_s3": {"seed": 15},
    "full_s3": {"seed": 15},
    "r64_lr1e-5": {"lr": 1e-5},
    "full_lr1e-5": {"lr": 1e-5},
    "r64_long_lr1e-5": {"lr": 1e-5},
    "full_long_lr1e-5": {"lr": 1e-5},
}
LR_SWEEP_ARMS = [a for a, h in ARM_HPARAMS.items() if "lr" in h]
SEED_ARMS = [a for a, h in ARM_HPARAMS.items() if "seed" in h]
TRACK_ARMS: dict[str, list[str]] = {
    # The pre-registered grid, then the 4x S ladder added 2026-12-01 after V4/V6 found Whisper step-limited at S,
    # then the LR sweep and extra seeds added 2026-12-02.
    "M": [
        "zs",
        "r4",
        "r16",
        "r64",
        "r64_long",
        "full",
        "full_long",
        "r16_long",
        "r4_long",
        *LR_SWEEP_ARMS,
        *SEED_ARMS,
    ],
    # full: held out of the fit, checks V3 directly. r64_long: 4x steps on 64 h, separates data- from step-limited (V4)
    # full_long: 64 h vs full once both train 4x S, the question V4 left open (V6)
    "V": ["zs", "r4", "r16", "r64", "r64_long", "full", "full_long"],
}
