"""Telugu Unicode normalization.

Two profiles, deliberately separate:

* ``normalize_for_mt``  - meaning-preserving cleanup before translation. Keeps punctuation,
  Latin spans, ZWJ/ZWNJ (they can change conjunct rendering) and structural tokens.
* ``normalize_for_scoring`` - aggressive folding used only for WER/CER so that encoding noise
  (digit scripts, zero-width joiners, punctuation, spacing) is not counted as recognition error.

Never feed scoring-normalized text to the MT model.
"""

from __future__ import annotations

import re
import unicodedata

TELUGU_BLOCK = (0x0C00, 0x0C7F)

ZWJ = "‍"
ZWNJ = "‌"
ZERO_WIDTH = {ZWJ, ZWNJ, "​", "﻿", "⁠"}

# Telugu digits U+0C66..U+0C6F -> ASCII 0..9
_TELUGU_DIGITS = {chr(0x0C66 + i): str(i) for i in range(10)}

# Danda / double danda appear in some Telugu text; map to sentence-final period for MT.
_DANDA = {"।": ".", "॥": "."}

_WS_RE = re.compile(r"\s+", flags=re.UNICODE)
# Punctuation stripped for scoring only. Keep it conservative and explicit.
_SCORING_PUNCT_RE = re.compile(r"[\.\,\?\!\;\:\"\'\(\)\[\]\{\}\-–—‘’“”।॥…]")


def is_telugu_char(ch: str) -> bool:
    cp = ord(ch)
    return TELUGU_BLOCK[0] <= cp <= TELUGU_BLOCK[1]


def collapse_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def normalize_for_mt(text: str, strip_zero_width: bool = False) -> str:
    """NFC, digit/danda mapping, whitespace collapse. Safe on empty strings and any UTF-8 input."""
    if not text:
        return ""
    # NFC composes e.g. U+0C46 + U+0C56 -> U+0C48 (ai), so visually identical inputs compare equal.
    out = unicodedata.normalize("NFC", text)
    out = "".join(_TELUGU_DIGITS.get(c, _DANDA.get(c, c)) for c in out)
    # BOM / zero-width space are never meaningful; ZWJ/ZWNJ only stripped on request.
    out = out.replace("﻿", "").replace("​", "").replace("⁠", "")
    if strip_zero_width:
        out = out.replace(ZWJ, "").replace(ZWNJ, "")
    return collapse_ws(out)


def normalize_for_scoring(text: str, lowercase_latin: bool = True) -> str:
    """Fold everything that should not count as a recognition error."""
    if not text:
        return ""
    out = normalize_for_mt(text, strip_zero_width=True)
    out = _SCORING_PUNCT_RE.sub(" ", out)
    if lowercase_latin:
        out = out.lower()  # no-op for Telugu; folds English code-switched spans
    return collapse_ws(out)
