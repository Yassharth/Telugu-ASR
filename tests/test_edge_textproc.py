"""Portable edge text processing (telugu_asr.edge.textproc).

The full exactness check is tools/mt_parity.py (rules T1/T2, against the compiled IndicTransToolkit). These
tests pin the inherited quirks one by one, and compare against the pure-Python IndicProcessor port when its
dependencies are installed.
"""

from __future__ import annotations

import pytest

from telugu_asr.edge import textproc as tp


def test_preprocess_tags_and_script() -> None:
    p = tp.preprocess("వరి పంట", "en")
    assert p.text.startswith("tel_Telu eng_Latn ")
    body = p.text.split(" ", 2)[2]
    assert all(not (0x0C00 <= ord(c) <= 0x0C7F) for c in body)  # Telugu became Devanagari
    assert tp.preprocess("వరి పంట", "hi").text.startswith("tel_Telu hin_Deva ")


def test_nbsp_patterns_only_touch_nbsp() -> None:
    assert tp.punc_norm("24 1759") == "24 1759"  # plain space: untouched
    assert tp.punc_norm("24\xa01759") == "24.1759"  # NO-BREAK SPACE between digits becomes a dot


def test_telugu_zero_is_not_in_the_digit_table() -> None:
    body = tp.preprocess("౧౦", "en").text.split(" ", 2)[2]
    assert body == "1०"  # Telugu one -> ASCII; Telugu zero -> Devanagari zero via transliteration


def test_visarga_quirk() -> None:
    assert tp.normalize_telugu("10: ఇది") == "1\\1ః ఇది"
    assert tp.normalize_telugu("abc: x") == "ab\\1ః x"
    assert tp.normalize_telugu("వరి: ఇది") == "వరి: ఇది"  # never fires after Telugu
    assert tp.normalize_telugu("z:") == "z:"


def test_tokenizer_drops_backslash_from_its_class() -> None:
    assert tp.trivial_tokenize("a\\b") == ["a\\b"]
    assert tp.trivial_tokenize("a]b,c") == ["a", "]", "b", ",", "c"]
    assert tp.trivial_tokenize("1 , 000") == ["1,000"]


def test_placeholders_numbered_by_first_appearance() -> None:
    text, table = tp.wrap_placeholders("from 12-34-56 to 99-88-77")
    assert text == "from <ID1> to <ID2>"
    assert table["<ID1>"] == "12-34-56" and table["< ID2 >"] == "99-88-77"


def test_decode_skips_specials_and_cleans_up() -> None:
    pieces = {4: "▁Hello", 5: "▁,", 6: "▁world", 7: "▁."}
    assert tp.decode([2, 4, 5, 6, 7, 2, 1], pieces) == "Hello, world."


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        ("Hello , world .", "Hello, world."),
        ('He said " yes " .', 'He said "yes".'),
        ("The Jones ' house", "The Jones' house"),
        ("It costs $ 5 .", "It costs $5."),
        ("don 't", "don't"),
        ("a &amp; b", "a & b"),
    ],
)
def test_moses_detokenize_en(tokens: str, expected: str) -> None:
    assert tp.moses_detokenize_en(tokens.split(" ")) == expected


def test_indic_detokenize_quirk_and_quotes() -> None:
    assert tp.indic_detokenize("यह ठीक है ।") == "यह ठीक है।"
    assert tp.indic_detokenize("' नमस्ते '") == "'नमस्ते'"
    # a number sequence at the very start is skipped by the original's loop
    assert tp.indic_detokenize("1 , 000 रुपये") == "1, 000 रुपये"


SAMPLES = [
    "సెప్టెంబరు 24 1759 న ఐర్లాండ్ లోని డబ్లిన్ లో 9,000 సంవత్సరాల లీజు.",
    "ఈ ప్రక్రియ తరువాత, HJR-3 2015 లేదా 2016 లో సమీక్షించబడుతుంది.",
    "వెబ్‌సైట్ www.example.com లేదా mail@example.org చూడండి (వివరాలు) — 50 % తగ్గింపు…",
    "“అతను” ‘ఇలా’ అన్నాడు: ౧౨౩ రూపాయలు; వరి.ఇది",
]


@pytest.mark.parametrize("text", SAMPLES)
@pytest.mark.parametrize("tgt", ["en", "hi"])
def test_matches_indicprocessor_port(text: str, tgt: str) -> None:
    pytest.importorskip("indicnlp")
    pytest.importorskip("sacremoses")
    from telugu_asr.mt.indicproc import IndicProcessor

    ip = IndicProcessor(inference=True)
    ref = ip.preprocess_batch([text], src_lang="tel_Telu", tgt_lang=tp.TGT_TAGS[tgt])[0]
    mine = tp.preprocess(text, tgt)
    assert mine.text == ref
    # The placeholder map round-trips through postprocessing the same way.
    body = mine.text.split(" ", 2)[2]
    out_ref = ip.postprocess_batch([body], lang=tp.TGT_TAGS[tgt])[0]
    assert tp.postprocess(body, tgt, mine.placeholders) == out_ref
