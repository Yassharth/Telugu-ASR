"""Script-level code-switch segmentation (Telugu vs Latin vs other).

Script is a proxy for language, not a language ID: English words written in Telugu script
(the common ASR output for code-switched speech) are labelled ``te``. That limitation is why
the CoSTA-style English-span metric in ``eval.metrics`` needs Latin-script references.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from telugu_asr.text.normalize import is_telugu_char

Script = Literal["te", "latin", "other"]


@dataclass(slots=True, frozen=True)
class Span:
    text: str
    script: Script
    start: int  # character offsets in the input string
    end: int


def _char_script(ch: str) -> Script | None:
    if is_telugu_char(ch):
        return "te"
    if ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
        return "latin"
    if ch.isalpha():
        return "other"
    return None  # digits, punctuation, whitespace attach to the surrounding span


def segment_scripts(text: str) -> list[Span]:
    """Split into maximal same-script spans. Neutral chars join the current span."""
    spans: list[Span] = []
    if not text:
        return spans
    cur_script: Script | None = None
    start = 0
    for i, ch in enumerate(text):
        s = _char_script(ch)
        if s is None or s == cur_script:
            continue
        if cur_script is not None:
            spans.append(Span(text[start:i], cur_script, start, i))
            start = i
        cur_script = s
    spans.append(Span(text[start:], cur_script or "other", start, len(text)))
    # Trim whitespace inside spans while keeping offsets consistent.
    out: list[Span] = []
    for sp in spans:
        lead = len(sp.text) - len(sp.text.lstrip())
        trail = len(sp.text) - len(sp.text.rstrip())
        txt = sp.text.strip()
        if txt:
            out.append(Span(txt, sp.script, sp.start + lead, sp.end - trail))
    return out


def latin_words(text: str) -> list[str]:
    """Latin-script tokens, lowercased; used for English-span preservation scoring."""
    words: list[str] = []
    for sp in segment_scripts(text):
        if sp.script == "latin":
            words.extend(w.strip(".,!?;:'\"()").lower() for w in sp.text.split())
    return [w for w in words if w]


def code_mix_index(text: str) -> float:
    """Word-level CMI (Das & Gambäck style): 100 * (1 - max_lang_words / lang_words). 0 = monolingual."""
    counts: dict[str, int] = {"te": 0, "latin": 0, "other": 0}
    for sp in segment_scripts(text):
        counts[sp.script] += len(sp.text.split())
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return 100.0 * (1.0 - max(counts.values()) / total)
