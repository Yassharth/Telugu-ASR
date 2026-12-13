"""Portable text processing for the edge translation pipeline (docs/TRANSLATION.md#the-edge-mt-build).

What IndicProcessor 1.1.1 + IndicTransTokenizer do for a **Telugu source** and an **English or Hindi target**,
without indic-nlp-library, sacremoses or transformers. Only the standard library and ``regex`` (the original's
patterns rely on its Unicode ``\\w``/``\\b``, which count combining marks as word characters; Java's
``UNICODE_CHARACTER_CLASS`` uses the same definition, which is what the Kotlin port relies on).

Every quirk of the original is reproduced on purpose, because the model was trained on its output:

* six punctuation patterns use NO-BREAK SPACE, written ``\\xa0`` here;
* the digit table has no Telugu zero (U+0C66), which therefore reaches the model as Devanagari zero;
* the Telugu normaliser's colon -> visarga rule is written ``r"([\\\\u0c00-\\\\u0c7f]):"`` in indic-nlp, which
  matches ASCII ``0``-``\\`` and ``u c f`` before a colon (never Telugu) and inserts a literal ``\\1``;
* the tokeniser's punctuation class is built from ``string.punctuation`` and loses the backslash;
* the Indic detokeniser only advances past a number sequence that does not start at the previous end.

One deliberate difference: placeholders are numbered by first appearance. The original numbers them in Python
``set`` order, which changes with the hash seed and the Python version (rule T1's clarification).

Checked against the reference by ``tools/mt_parity.py prep`` (rule T1) and ``post`` (rule T2).
"""

from __future__ import annotations

import string
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import regex as re

from .unicode_tables import CJK, ISALPHA, ISSC  # relative: the device bundle carries edge/ as its own package

SRC_TAG = "tel_Telu"
TGT_TAGS: dict[str, str] = {"en": "eng_Latn", "hi": "hin_Deva"}
SPECIAL_IDS = frozenset({0, 1, 2, 3})  # <s> <pad> </s> <unk>: skipped when decoding
EOS_ID = 2
UNK_ID = 3

# ---------------------------------------------------------------------------------------------- source side
_PUNC_REPLACEMENTS: list[tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]]] = [
    (re.compile(r"\r"), ""),
    (re.compile(r"\(\s*"), "("),
    (re.compile(r"\s*\)"), ")"),
    (re.compile(r"\s:\s?"), ":"),
    (re.compile(r"\s;\s?"), ";"),
    (re.compile(r"[`´‘‚’]"), "'"),
    (re.compile(r"[„“”«»]"), '"'),
    (re.compile(r"[–—]"), "-"),
    (re.compile(r"\.\.\."), "..."),
    (re.compile(r"\xa0%"), "%"),
    (re.compile(r"nº\xa0"), "nº "),
    (re.compile(r"\xa0ºC"), " ºC"),
    (re.compile(r"\xa0[?!;]"), lambda m: m.group(0).strip()),
    (re.compile(r",\xa0"), ", "),
]
_MULTISPACE = re.compile(r"[ ]{2,}")
_END_BRACKET_SPACE_PUNC = re.compile(r"\) ([\.!:?;,])")
_DIGIT_SPACE_PERCENT = re.compile(r"(\d) %")
_DOUBLE_QUOT_PUNC = re.compile(r"\"([,\.]+)")
_DIGIT_NBSP_DIGIT = re.compile(r"(\d)\xa0(\d)")

_URL = re.compile(r"\b(?<![\w/.])(?:(?:https?|ftp)://)?(?:(?:[\w-]+\.)+(?!\.))(?:[\w/\-?#&=%.]+)+(?!\.\w+)\b")
_NUMERAL = re.compile(
    r"(~?\d+\.?\d*\s?%?\s?-?\s?~?\d+\.?\d*\s?%|~?\d+%|\d+[-\/.,:']\d+[-\/.,:'+]\d+(?:\.\d+)?|\d+[-\/.:'+]\d+(?:\.\d+)?)"
)
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}")
_OTHER = re.compile(r"[A-Za-z0-9]*[#|@]\w+")
_WS = re.compile(r"\s+")

# Indic digits -> ASCII, as in processor.pyx (which has no U+0C66).
_DIGIT_TABLE: dict[int, str] = {}
for _zero in (0x09E6, 0x0AE6, 0x0CE6, 0x0966, 0x0660, 0xABF0, 0x0B66, 0x0A66, 0x1C50, 0x06F0):
    for _d in range(10):
        _DIGIT_TABLE[_zero + _d] = str(_d)
for _d in range(1, 10):
    _DIGIT_TABLE[0x0C66 + _d] = str(_d)

_INDIC_FAILURE_CASES: tuple[str, ...] = (
    "آی ڈی ", "ꯑꯥꯏꯗꯤ", "आईडी", "आई . डी . ", "आई . डी .", "आई. डी. ", "आई. डी.", "आय. डी. ", "आय. डी.",
    "आय . डी . ", "आय . डी .आइ . डी . ", "आइ . डी .", "आइ. डी. ", "आइ. डी.", "ऐटि", "آئی ڈی ", "ᱟᱭᱰᱤ ᱾",
    "आयडी", "ऐडि", "आइडि", "ᱟᱭᱰᱤ",
)  # fmt: skip

# The Telugu normaliser's visarga rule as indic-nlp actually compiles it (see the module docstring).
_TE_VISARGA_QUIRK = re.compile(r"([0-\\ucf]):")
# trivial_tokenize's class: string.punctuation without the backslash, plus Indic punctuation.
_TOKENIZE_PUNCT = frozenset(set(string.punctuation) - {"\\"}) | frozenset(
    "\u0964\u0965\uaaf1\uaaf0\uabeb\uabec\uabed\uabee\uabef\u1c7e\u1c7f"
)
_NUM_SEQ = re.compile(r"([0-9]+ [,.:/] )+[0-9]+")


@dataclass(slots=True)
class Prepared:
    """Model input text (with language tags) and the placeholder map its translation needs back."""

    text: str
    placeholders: dict[str, str] = field(default_factory=dict)


def punc_norm(text: str) -> str:
    for pattern, repl in _PUNC_REPLACEMENTS:
        text = pattern.sub(repl, text)
    text = _MULTISPACE.sub(" ", text)
    text = _END_BRACKET_SPACE_PUNC.sub(r")\1", text)
    text = _DIGIT_SPACE_PERCENT.sub(r"\1%", text)
    text = _DOUBLE_QUOT_PUNC.sub(r'\1"', text)
    text = _DIGIT_NBSP_DIGIT.sub(r"\1.\2", text)
    return text.strip()


def _placeholder_keys(n: int) -> list[str]:
    keys = [
        f"<ID{n}>", f"< ID{n} >", f"[ID{n}]", f"[ ID{n} ]", f"[ID {n}]", f"<ID{n}]", f"< ID{n}]", f"<ID{n} ]",
        f"<id{n}>", f"< id{n} >", f"[id{n}]", f"[ id{n} ]", f"[id {n}]", f"<id{n}]", f"< id{n}]", f"<id{n} ]",
    ]  # fmt: skip
    for c in _INDIC_FAILURE_CASES:
        keys += [
            f"<{c}{n}>", f"< {c}{n} >", f"< {c} {n} >", f"<{c} {n}]", f"< {c} {n} ]", f"[{c}{n}]", f"[{c} {n}]",
            f"[ {c}{n} ]", f"[ {c} {n} ]", f"{c} {n}", f"{c}{n}",
        ]  # fmt: skip
    return keys


def wrap_placeholders(text: str) -> tuple[str, dict[str, str]]:
    """E-mails, URLs, long numerals and @/# handles -> ``<IDn>``, numbered by first appearance."""
    serial = 1
    table: dict[str, str] = {}
    for pattern in (_EMAIL, _URL, _NUMERAL, _OTHER):
        for match in dict.fromkeys(pattern.findall(text)):
            if pattern is _URL and len(match.replace(".", "")) < 4:
                continue
            if pattern is _NUMERAL and len(match.replace(" ", "").replace(".", "").replace(":", "")) < 4:
                continue
            for key in _placeholder_keys(serial):
                table[key] = match
            text = text.replace(match, f"<ID{serial}>")
            serial += 1
    text = _WS.sub(" ", text).replace(">/", ">").replace("]/", "]")
    return text, table


def normalize_telugu(text: str) -> str:
    """indic-nlp's TeluguNormalizer with IndicProcessor's (default) settings."""
    for ch in ("\ufeff", "\ufffe", "\u2060", "\u00ad"):
        text = text.replace(ch, "")
    text = text.replace("\u200b", " ").replace("\u00a0", " ")
    text = text.replace("\u200c", "").replace("\u200d", "")
    text = text.replace("\ufeff", "")
    for a, b in (
        ("„", '"'), ("“", '"'), ("”", '"'), ("–", "-"), ("—", " - "), ("´", "'"), ("‘", "'"), ("‚", "'"),
        ("’", "'"), ("''", '"'), ("´´", '"'), ("…", "..."),
    ):  # fmt: skip
        text = text.replace(a, b)
    text = text.replace("\u0c64", "\u0964").replace("\u0c65", "\u0965")
    text = text.replace("\u0c46\u0c56", "\u0c48")
    return _TE_VISARGA_QUIRK.sub(lambda m: "\\1\u0c03", text)


def trivial_tokenize(text: str) -> list[str]:
    s = "".join(f" {c} " if c in _TOKENIZE_PUNCT else c for c in text.replace("\t", " "))
    s = re.sub(r"[ ]+", " ", s).strip(" ")
    parts: list[str] = []
    prev = 0
    for m in _NUM_SEQ.finditer(s):
        if m.start() > prev:
            parts.append(s[prev : m.start()])
        parts.append(s[m.start() : m.end()].replace(" ", ""))
        prev = m.end()
    parts.append(s[prev:])
    return "".join(parts).split(" ")


def transliterate(text: str, src_base: int, tgt_base: int) -> str:
    """indic-nlp's UnicodeIndicTransliterator: same offset in the first 0x70 code points; dandas kept."""
    out = []
    for c in text:
        off = ord(c) - src_base
        out.append(chr(tgt_base + off) if 0 <= off <= 0x6F and c not in "\u0964\u0965" else c)
    return "".join(out)


TELUGU, DEVANAGARI = 0x0C00, 0x0900


def preprocess(text: str, tgt: str) -> Prepared:
    """Telugu text -> ``"tel_Telu <tgt tag> <Devanagari-transliterated tokens>"`` + placeholder map."""
    s = punc_norm(text).translate(_DIGIT_TABLE)
    s, table = wrap_placeholders(s)
    tokens = trivial_tokenize(normalize_telugu(s.strip()))
    xl = transliterate(" ".join(tokens), TELUGU, DEVANAGARI).replace(" ् ", "्")
    return Prepared(f"{SRC_TAG} {TGT_TAGS[tgt]} {xl.strip()}", table)


def encode(prepared_text: str, sp: object, src_vocab: Mapping[str, int], max_len: int = 256) -> list[int]:
    """IndicTransTokenizer: two tags, SentencePiece pieces mapped through dict.SRC.json, then ``</s>``.

    ``sp`` is anything with ``encode(text, out_type=str)`` (the ``sentencepiece`` package, or the Kotlin port).
    Truncated to ``max_len`` like the reference call (``truncation=True, max_length=256``), keeping ``</s>``.
    """
    src_tag, tgt_tag, body = prepared_text.split(" ", 2)
    pieces = [src_tag, tgt_tag, *sp.encode(body, out_type=str)]  # type: ignore[attr-defined]
    ids = [src_vocab.get(p, UNK_ID) for p in pieces]
    return [*ids[: max_len - 1], EOS_ID]


# ---------------------------------------------------------------------------------------------- target side
def decode(ids: Sequence[int], tgt_pieces: Mapping[int, str]) -> str:
    """IndicTransTokenizer.batch_decode(skip_special_tokens=True, clean_up_tokenization_spaces=True)."""
    text = "".join(tgt_pieces.get(i, "<unk>") for i in ids if i not in SPECIAL_IDS).replace("▁", " ").strip()
    for a, b in (
        (" .", "."), (" ?", "?"), (" !", "!"), (" ,", ","), (" ' ", "'"), (" n't", "n't"), (" 'm", "'m"),
        (" 's", "'s"), (" 've", "'ve"), (" 're", "'re"),
    ):  # fmt: skip
        text = text.replace(a, b)
    return text


def _in(c: str, table: Sequence[tuple[int, int]]) -> bool:
    cp = ord(c)
    lo, hi = 0, len(table) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        a, b = table[mid]
        if cp < a:
            hi = mid - 1
        elif cp > b:
            lo = mid + 1
        else:
            return True
    return False


_UNESCAPE = (
    ("&bar;", "|"), ("&#124;", "|"), ("&lt;", "<"), ("&gt;", ">"), ("&bra;", "["), ("&ket;", "]"),
    ("&quot;", '"'), ("&apos;", "'"), ("&#91;", "["), ("&#93;", "]"), ("&amp;", "&"),
)  # fmt: skip
_CURRENCY_EXTRA = frozenset("([{¿¡")
_IS_PUNCT = frozenset(",.?!:;\\%}])")
_OPEN_QUOTE = frozenset("'\"„“`")


def moses_detokenize_en(tokens: Sequence[str]) -> str:
    """sacremoses 0.2.0 ``MosesDetokenizer(lang="en").detokenize(tokens)``."""
    text = f" {' '.join(tokens)} ".replace(" @-@ ", "-")
    for a, b in _UNESCAPE:
        text = text.replace(a, b)
    quote_counts: dict[str, int] = {"'": 0, '"': 0, "``": 0, "`": 0, "''": 0}
    prepend = " "
    out = ""
    toks = text.split()
    for i, tok in enumerate(toks):
        if _in(tok[0], CJK):
            out += tok if i > 0 and _in(toks[i - 1][-1], CJK) else prepend + tok
            prepend = " "
        elif all(_in(c, ISSC) or c in _CURRENCY_EXTRA for c in tok):
            out += prepend + tok
            prepend = ""
        elif all(c in _IS_PUNCT for c in tok):
            out += tok
            prepend = " "
        elif i > 0 and tok[0] == "'" and len(tok) > 1 and _in(tok[1], ISALPHA):
            out += tok
            prepend = " "
        elif all(c in _OPEN_QUOTE for c in tok):
            quo = '"' if all(c in "„“”" for c in tok) else tok
            quote_counts[quo] = quote_counts.get(quo, 0)
            if quote_counts[quo] % 2 == 0:
                if tok == "'" and i > 0 and toks[i - 1].endswith("s"):
                    out += tok
                    prepend = " "
                else:
                    out += prepend + tok
                    prepend = ""
                    quote_counts[quo] += 1
            else:
                out += tok
                prepend = " "
                quote_counts[quo] += 1
        else:
            out += prepend + tok
            prepend = " "
    return re.sub(r" {2,}", " ", out).strip()


_LEFT_ATTACH = re.compile(r"[ ]([!%)\]},.:;>?\u0964\u0965])")
_RIGHT_ATTACH = re.compile(r"([#$(\[{<@])[ ]")
_LR_ATTACH = re.compile(r"[ ]([-/\\])[ ]")


def indic_detokenize(text: str) -> str:
    """indic-nlp ``trivial_detokenize_indic``, including its number-sequence loop quirk."""
    parts: list[str] = []
    prev = 0
    for m in _NUM_SEQ.finditer(text):
        if m.start() > prev:
            parts.append(text[prev : m.start()])
            parts.append(text[m.start() : m.end()].replace(" ", ""))
            prev = m.end()
    parts.append(text[prev:])
    s = "".join(parts)
    s = _LR_ATTACH.sub(r"\1", s)
    s = _LEFT_ATTACH.sub(r"\1", s)
    s = _RIGHT_ATTACH.sub(r"\1", s)
    for punc in "'\"`":
        cnt = 0
        buf: list[str] = []
        for c in s:
            if c == punc:
                buf.append("@RA" if cnt % 2 == 0 else "@LA")
                cnt += 1
            else:
                buf.append(c)
        s = "".join(buf).replace("@RA ", punc).replace(" @LA", punc).replace("@RA", punc).replace("@LA", punc)
    return s


def postprocess(text: str, tgt: str, placeholders: Mapping[str, str]) -> str:
    """Decoded model output -> final text: placeholders back, then Moses (English) or Indic (Hindi) detokenising."""
    for k, v in placeholders.items():
        text = text.replace(k, v)
    if tgt == "en":
        return moses_detokenize_en(text.split(" "))
    return indic_detokenize(transliterate(text, DEVANAGARI, DEVANAGARI))
