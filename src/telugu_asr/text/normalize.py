"""Telugu Unicode normalization.

Two profiles, deliberately separate:

* ``normalize_for_mt``  - meaning-preserving cleanup before translation. Keeps punctuation,
  Latin spans, ZWJ/ZWNJ (they can change conjunct rendering) and structural tokens.
* ``normalize_for_scoring`` - aggressive folding used only for WER/CER so that encoding noise
  (digit scripts, zero-width joiners, punctuation, spacing) is not counted as recognition error.

Never feed scoring-normalized text to the MT model.

Optional MT-only canonicalisation (``canonicalize_for_mt``, off by default, measured in E8):
place-matched nasal + virama -> anusvara, and re-attaching bound suffixes that ASR emitted as
separate words (వరి లో -> వరిలో). The transcript the pipeline reports is never canonicalised.

Note: IndicProcessor's IndicNLP normaliser strips ZWJ/ZWNJ before IndicTrans2 sees the text, so
keeping them here preserves the transcript, not a model input feature.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

from telugu_asr.text.orthography import canonicalize_nasals, ends_with_telugu_letter

TELUGU_BLOCK = (0x0C00, 0x0C7F)

ZWJ = "‍"
ZWNJ = "‌"
ZERO_WIDTH = {ZWJ, ZWNJ, "​", "﻿", "⁠"}

# Telugu digits U+0C66..U+0C6F -> ASCII 0..9
_TELUGU_DIGITS = {chr(0x0C66 + i): str(i) for i in range(10)}
# Devanagari digits U+0966..U+096F -> ASCII 0..9, for the Hindi replication of the ablation
_DIGITS = {**_TELUGU_DIGITS, **{chr(0x0966 + i): str(i) for i in range(10)}}

# Danda / double danda appear in some Telugu text; map to sentence-final period for MT. The
# trailing space matters: IndicProcessor's URL pattern treats "word.word" as a URL and leaves it
# untranslated, so "వరి।ఇది" must become "వరి. ఇది", not "వరి.ఇది".
_DANDA = {"।": ". ", "॥": ". "}

# Postpositions/suffixes that standard orthography always writes attached to the preceding word.
# Free-standing postpositions that are often written separately (నుంచి, నుండి, మీద, పై, యొక్క,
# వరకు) are deliberately absent.
BOUND_SUFFIXES: tuple[str, ...] = (
    "లో",
    "లోని",
    "లోకి",
    "లోనే",
    "లోనూ",
    "కు",
    "కి",
    "కే",
    "ను",
    "ని",
    "తో",
    "తోనే",
    "లు",
    "లను",
    "లకు",
    "లకి",
    "లతో",
    "లలో",
    "గా",
)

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
    out = "".join(_DIGITS.get(c, _DANDA.get(c, c)) for c in out)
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


def rejoin_detached_suffixes(text: str, suffixes: Iterable[str] = BOUND_SUFFIXES) -> str:
    """Re-attach a bound suffix that ASR emitted as its own word: ``వరి లో`` -> ``వరిలో``.

    Only joins onto a preceding Telugu word that does not end in a virama (joining ``ఆఫీస్ కి``
    would create a conjunct the speaker did not say), never onto Latin, digits, structural tokens
    or sentinels, and at most once per word.
    """
    if not text:
        return ""
    bound = set(suffixes)
    out: list[str] = []
    joined_last = False
    for tok in text.split(" "):
        if out and not joined_last and tok in bound and ends_with_telugu_letter(out[-1]):
            out[-1] += tok
            joined_last = True
        else:
            out.append(tok)
            joined_last = False
    return " ".join(out)


def canonicalize_for_mt(text: str, nasals: bool = False, rejoin_suffixes: bool = False) -> str:
    """MT-input canonicalisation applied after ``normalize_for_mt``; both steps are opt-in."""
    if not text:
        return ""
    out = canonicalize_nasals(text) if nasals else text
    return rejoin_detached_suffixes(out) if rejoin_suffixes else out
