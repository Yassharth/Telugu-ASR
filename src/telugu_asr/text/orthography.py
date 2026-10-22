"""Telugu orthographic constants and spelling-variant rules shared by MT normalisation and PS-WER.

One definition, two uses: ``eval.pswer`` forgives these variants when scoring, and
``text.normalize.canonicalize_for_mt`` can rewrite them before translation so the MT encoder sees
one spelling per word. IndicNLP's normaliser (inside IndicProcessor) runs with
``nasals_mode='do_nothing'``, so IndicTrans2 itself never canonicalises nasals.

``to_devanagari`` reproduces the script unification IndicProcessor applies before IndicTrans2's
tokenizer (IndicNLP ``UnicodeIndicTransliterator``: code-point offset mapping for offsets
0x00-0x6F of the block). Tokenizer statistics and vocabulary work must run on that text.
"""

from __future__ import annotations

import re

ANUSVARA = "ం"  # ం
ARASUNNA = "ఁ"  # ఁ
VIRAMA = "్"  # ్
NUKTA = "఼"
RRA = "ఱ"  # ఱ archaic
RA = "ర"  # ర
DA = "డ"  # డ
U_SIGN = "ు"  # ు
AA_SIGN = "ా"  # ా

TELUGU_FIRST = 0x0C00
TELUGU_LAST = 0x0C7F
DEVANAGARI_FIRST = 0x0900
# IndicNLP maps only the "coordinated" part of each block (offsets 0x00-0x6F); Telugu fractions
# and signs above 0x0C6F stay in Telugu script.
_COORDINATED_END = 0x6F

# Homorganic nasal + virama before a stop of the same place -> anusvara (సమ్బంధం == సంబంధం).
# Place-matched only: geminates (న్న) and nasal + sonorant (న్య) are left alone, and so are
# mismatched places (న్ + క), which are not spelling variants of one pronunciation.
PLACE_CLASSES: tuple[tuple[str, str], ...] = (
    ("ఙ", "క-ఘ"),  # ఙ + velars క-ఘ
    ("ఞ", "చ-ఝ"),  # ఞ + palatals చ-ఝ
    ("ణ", "ట-ఢ"),  # ణ + retroflex ట-ఢ
    ("న", "త-ధ"),  # న + dentals త-ధ
    ("మ", "ప-భ"),  # మ + labials ప-భ
)
HOMORGANIC_RE = re.compile("|".join(f"{nasal}{VIRAMA}(?=[{stops}])" for nasal, stops in PLACE_CLASSES))

_TO_DEVANAGARI = {
    cp: DEVANAGARI_FIRST + (cp - TELUGU_FIRST) for cp in range(TELUGU_FIRST, TELUGU_FIRST + _COORDINATED_END + 1)
}


def canonicalize_nasals(text: str) -> str:
    """Rewrite place-matched nasal + virama clusters as anusvara. Vowel length is never touched."""
    return HOMORGANIC_RE.sub(ANUSVARA, text) if text else ""


def is_telugu(ch: str) -> bool:
    return TELUGU_FIRST <= ord(ch) <= TELUGU_LAST


def ends_with_telugu_letter(word: str) -> bool:
    """Last code point is Telugu and is not a virama (a virama-final word would form a new conjunct)."""
    return bool(word) and is_telugu(word[-1]) and word[-1] != VIRAMA


def to_devanagari(text: str) -> str:
    """Telugu -> Devanagari by code-point offset, as IndicProcessor does before tokenization.

    Non-Telugu characters (Latin, digits, punctuation, sentinels) pass through unchanged.
    """
    return text.translate(_TO_DEVANAGARI) if text else ""
