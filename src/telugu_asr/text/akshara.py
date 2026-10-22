"""Orthographic syllables (aksharas) for Brahmic scripts: never split a Telugu grapheme cluster.

An akshara is the unit a reader perceives as one written syllable: a consonant with any conjoined
consonants (via virama), an optional nukta, an optional dependent vowel sign and trailing nasal /
visarga marks (స్త్రీ, క్షి, పం), or an independent vowel with its marks (ఓం). Python's ``re`` has
no grapheme-cluster support and the ``regex`` module's ``\\X`` depends on its Unicode version for
Indic conjuncts, so the rules are spelled out here and are identical for every Indic block
(Devanagari ... Malayalam share the ISCII-aligned layout). That matters because IndicTrans2's
encoder sees Telugu transliterated to Devanagari: the same function segments both.

Conventions: virama + ZWJ continues the cluster (a requested conjunct/half form); virama + ZWNJ
ends it (an explicit, visually separate half form). A word-final virama stays with its consonant
(కాన్ -> కా | న్).
"""

from __future__ import annotations

import unicodedata

ZWJ = "‍"
ZWNJ = "‌"
SPM_SPACE = "▁"  # SentencePiece word-boundary marker

_INDIC_FIRST = 0x0900  # Devanagari
_INDIC_END = 0x0D80  # end of Malayalam
_BLOCK = 0x80


def _category(ch: str) -> str:
    """C consonant, I independent vowel/letter, S vowel sign, D nasal/visarga mark, V virama,
    N nukta, M other combining mark, O anything else."""
    cp = ord(ch)
    gc = unicodedata.category(ch)
    if _INDIC_FIRST <= cp < _INDIC_END:
        off = (cp - _INDIC_FIRST) % _BLOCK
        if off == 0x4D:
            return "V"
        if off == 0x3C:
            return "N"
        if gc in ("Mn", "Mc"):
            return "D" if off <= 0x04 else "S"
        if gc == "Lo":
            return "C" if (0x15 <= off <= 0x39 or 0x58 <= off <= 0x5F) else "I"
        return "O"
    return "M" if gc in ("Mn", "Mc", "Me") else "O"


def aksharas(text: str) -> list[str]:
    """Split ``text`` into aksharas; non-Indic characters (Latin, digits, spaces) are one unit each."""
    out: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        start = i
        cat = _category(text[i])
        i += 1
        if cat == "C":
            while True:
                if i < n and _category(text[i]) == "N":
                    i += 1
                if i < n and _category(text[i]) == "V":
                    i += 1
                    if i < n and text[i] == ZWNJ:
                        i += 1
                        break
                    if i < n and text[i] == ZWJ:
                        i += 1
                    if i < n and _category(text[i]) == "C":
                        i += 1
                        continue
                    break
                while i < n and _category(text[i]) == "S":
                    i += 1
                break
            while i < n and _category(text[i]) == "D":
                i += 1
        elif cat == "I":
            while i < n and _category(text[i]) in ("S", "D"):
                i += 1
        elif cat in ("S", "D", "N", "V"):  # orphan mark (malformed input): keep following marks with it
            while i < n and _category(text[i]) in ("S", "D", "N"):
                i += 1
        else:
            while i < n and _category(text[i]) == "M":
                i += 1
        out.append(text[start:i])
    return out


def count_aksharas(text: str) -> int:
    return len(aksharas(text))


def truncate_aksharas(text: str, max_aksharas: int) -> str:
    """Prefix of at most ``max_aksharas`` units, never ending inside a conjunct or vowel sign."""
    if max_aksharas <= 0:
        return ""
    units = aksharas(text)
    return text if len(units) <= max_aksharas else "".join(units[:max_aksharas])


def is_single_akshara(piece: str) -> bool:
    """True for a SentencePiece piece that is exactly one akshara (the ``▁`` marker is ignored)."""
    body = piece.replace(SPM_SPACE, "")
    return bool(body) and count_aksharas(body) == 1


def akshara_offsets(text: str) -> set[int]:
    """Character offsets at which an akshara starts or the text ends (0 and len(text) included)."""
    offsets = {0}
    pos = 0
    for unit in aksharas(text):
        pos += len(unit)
        offsets.add(pos)
    return offsets


def mid_akshara_boundaries(word_pieces: list[str]) -> tuple[int, int]:
    """(internal piece boundaries, of which fall inside an akshara) for the pieces of ONE word.

    A boundary inside an akshara separates a consonant from its vowel sign, virama, nukta or
    conjunct partner (e.g. ``स्`` | ``त्री``), the over-segmentation grapheme-aware tokenizers avoid.
    The leading ``▁`` of the first piece is ignored.
    """
    bodies = [p.replace(SPM_SPACE, "") for p in word_pieces]
    bodies = [b for b in bodies if b]
    if len(bodies) < 2:
        return 0, 0
    word = "".join(bodies)
    valid = akshara_offsets(word)
    internal = 0
    inside = 0
    pos = 0
    for body in bodies[:-1]:
        pos += len(body)
        internal += 1
        inside += pos not in valid
    return internal, inside
