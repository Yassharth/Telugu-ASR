"""Data-scaling curves: WER(h) = a + c * (h + h0) ** -b.

``a`` is the irreducible floor, ``h0`` the labelled-hours equivalent the starting checkpoint already
has (0 for a model with no in-domain knowledge). ``b`` is found by a 1-D grid search; ``a`` and ``c``
are then ordinary least squares, which is stable with the 3-4 points a ladder gives.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

B_GRID = np.linspace(0.05, 1.5, 1451)


@dataclass(slots=True, frozen=True)
class PowerLaw:
    a: float
    c: float
    b: float
    h0: float = 0.0
    sse: float = 0.0
    pinned: bool = False  # True when the free least-squares floor went below floor_min and was pinned there

    def wer(self, hours: float | np.ndarray) -> np.ndarray:
        return np.asarray(self.a + self.c * (np.asarray(hours, dtype=float) + self.h0) ** -self.b)

    def h_equivalent(self, wer: float) -> float:
        """Labelled hours at which the curve reaches ``wer`` (inf if ``wer`` is at or below the floor)."""
        if wer <= self.a or self.c <= 0:
            return float("inf")
        return float(((wer - self.a) / self.c) ** (-1.0 / self.b) - self.h0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fit_power_law(
    hours: Sequence[float] | np.ndarray,
    wer: Sequence[float] | np.ndarray,
    h0: float = 0.0,
    b: float | None = None,
    floor_min: float = 0.0,
) -> PowerLaw:
    """Least-squares fit; ``b`` fixed if given, otherwise grid-searched. Floor kept >= ``floor_min``."""
    h = np.asarray(hours, dtype=float) + h0
    y = np.asarray(wer, dtype=float)
    if len(h) < 2:
        raise ValueError("need at least two points")
    best: PowerLaw | None = None
    for bb in [b] if b is not None else B_GRID:
        x = h**-bb
        coef, *_ = np.linalg.lstsq(np.c_[np.ones_like(x), x], y, rcond=None)
        a, c = float(coef[0]), float(coef[1])
        pinned = a < floor_min
        if pinned:  # refit c with the floor pinned
            a = floor_min
            c = float(np.dot(x, y - a) / max(np.dot(x, x), 1e-12))
        sse = float(((a + c * x - y) ** 2).sum())
        if best is None or sse < best.sse:
            best = PowerLaw(a, c, float(bb), h0, sse, bool(pinned))
    assert best is not None
    return best


@dataclass(slots=True)
class Prior:
    law: PowerLaw
    zero_shot_wer: float
    h_equiv: float

    def predicted_wer(self, added_hours: float) -> float:
        return float(self.law.wer(self.h_equiv + added_hours))

    def gain(self, from_hours: float, to_hours: float) -> float:
        """Predicted WER drop (positive points) going from ``from_hours`` to ``to_hours`` added data."""
        return self.predicted_wer(from_hours) - self.predicted_wer(to_hours)

    def summary(self, rung_hours: Sequence[float], full_hours: float) -> dict[str, Any]:
        top = max(rung_hours)
        available = self.zero_shot_wer - self.predicted_wer(full_hours)
        return {
            "law": self.law.to_dict(),
            "zero_shot_wer": self.zero_shot_wer,
            "h_equiv": self.h_equiv,
            "predicted": {str(h): self.predicted_wer(h) for h in [0.0, *rung_hours, full_hours]},
            "gain_64h": self.zero_shot_wer - self.predicted_wer(top),
            "available": available,
            "gain_full_over_64h": self.gain(top, full_hours),
            "share_captured_at_top_rung": (self.zero_shot_wer - self.predicted_wer(top)) / available
            if available > 0
            else float("nan"),
        }


def prior_from_ladder(
    ladder_hours: Sequence[float], ladder_wer: Sequence[float], zero_shot_wer: float, b: float | None = None
) -> Prior:
    """Fit the published ladder (``b`` fixed if given), then place the zero-shot checkpoint on it as an h-equivalent."""
    law = fit_power_law(ladder_hours, ladder_wer, b=b)
    return Prior(law, zero_shot_wer, law.h_equivalent(zero_shot_wer))


def rederive_prior(
    ladder_hours: Sequence[float],
    ladder_wer: Sequence[float],
    zero_shot_wer: float,
    rung_hours: Sequence[float],
    full_hours: float,
    stated_b: float,
) -> dict[str, Any]:
    """The prior's predictions at the pool size actually used, under the stated exponent and the refit one.

    The plan stated its full-run numbers at 98 h; the clean pool is larger, so the 64 h -> full prediction the
    full arm is compared with has to be recomputed at the real size. Pre-registered stated values are untouched.
    """
    return {
        "full_hours": float(full_hours),
        "stated_b": prior_from_ladder(ladder_hours, ladder_wer, zero_shot_wer, b=stated_b).summary(
            rung_hours, full_hours
        ),
        "refit": prior_from_ladder(ladder_hours, ladder_wer, zero_shot_wer).summary(rung_hours, full_hours),
    }
