"""Shared data types passed between pipeline stages."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Segment:
    """A speech region (seconds, relative to the input file)."""

    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass(slots=True)
class DialectPrediction:
    label: str
    confidence: float
    probs: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class SegmentResult:
    segment: Segment
    telugu: str
    translation: str = ""


@dataclass(slots=True)
class PipelineResult:
    """Everything the pipeline produced for one input, including non-fatal warnings."""

    telugu: str
    translation: str
    target_lang: str
    segments: list[SegmentResult] = field(default_factory=list)
    dialect: DialectPrediction | None = None
    warnings: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
