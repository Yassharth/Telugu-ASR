"""E1 tokenizer diagnostics on hand-built segmentations (no model, no SentencePiece)."""

from __future__ import annotations

import pytest

from telugu_asr.eval.tokstats import (
    is_indic_word,
    split_suffix,
    stem_signature,
    to_markdown,
    tokenizer_stats,
    words_from_pieces,
)
from telugu_asr.text.glossary import DEFAULT_SUFFIXES
from telugu_asr.text.orthography import to_devanagari

SUFFIXES = tuple(sorted({to_devanagari(s) for s in DEFAULT_SUFFIXES}, key=len, reverse=True))

# Devanagari-transliterated Telugu, as IndicProcessor hands it to the tokenizer.
VARI = to_devanagari("వరి")  # वरि
VARILO = to_devanagari("వరిలో")  # वरिलो
VARIKI = to_devanagari("వరికి")  # वरिकि


def test_words_from_pieces_groups_on_space_marker() -> None:
    assert words_from_pieces(["▁वरि", "लो", "▁XPH", "0X", "▁", "क"]) == [["▁वरि", "लो"], ["▁XPH", "0X"], ["▁", "क"]]
    assert words_from_pieces(["लो"]) == [["लो"]]  # no leading marker: still one word
    assert words_from_pieces([]) == []


def test_is_indic_word() -> None:
    assert is_indic_word(VARI) and is_indic_word("వరి") and not is_indic_word("XPH0X") and not is_indic_word("2,500")


def test_split_suffix_needs_akshara_boundary_and_stem_length() -> None:
    assert split_suffix(VARILO, SUFFIXES) == (VARI, to_devanagari("లో"))
    polallo = to_devanagari("పొలాల్లో")
    assert split_suffix(polallo, SUFFIXES) == (to_devanagari("పొలా"), to_devanagari("ల్లో"))  # not -లో mid-conjunct
    assert split_suffix(to_devanagari("లో"), SUFFIXES) is None  # suffix alone is not a stem + suffix
    assert split_suffix(to_devanagari("కిలో"), SUFFIXES) is None  # 1-akshara stem
    assert split_suffix(VARILO, ()) is None


def test_stem_signature_marks_crossing_pieces() -> None:
    assert stem_signature(("▁वरि", "लो"), len(VARI)) == (("▁वरि",), True)
    sig, aligned = stem_signature(("▁व", "रिलो"), len(VARI))
    assert not aligned and sig == ("▁व", "रिलो", "<cross>")


def _seg(table: dict[str, list[str]]):  # type: ignore[no-untyped-def]
    def tokenize(text: str) -> list[str]:
        out: list[str] = []
        for w in text.split():
            out += table.get(w, ["▁" + w])
        return out

    return tokenize


def test_tokenizer_stats_counts_and_rates() -> None:
    table = {
        VARI: ["▁वरि"],
        VARILO: ["▁वरि", "लो"],  # boundary exactly at stem|suffix
        VARIKI: ["▁व", "रिकि"],  # piece crosses the stem|suffix boundary
        "स्त्री": ["▁स्", "त्री"],  # boundary inside a conjunct
    }
    texts = {"D1": [f"{VARI} {VARILO}"], "D3": [f"{VARIKI} XPH0X", "स्त्री", ""]}
    rep = tokenizer_stats(texts, _seg(table), is_unknown=lambda p: p == "रिकि", suffixes=SUFFIXES, reference_group="D1")
    d1, d3, overall = rep["groups"]["D1"], rep["groups"]["D3"], rep["overall"]
    assert d1["indic_words"] == 2 and d1["fertility"] == pytest.approx(1.5)
    assert d1["suffix_alignment"] == 1.0 and d1["stem_inconsistency"] == 0.0  # वरि, वरिलो agree
    assert d3["indic_words"] == 2 and d3["words"] == 3  # XPH0X is not an Indic word
    assert d3["fertility"] == pytest.approx(2.0) and d3["fertility_all"] == pytest.approx(5 / 3)
    assert d3["ge4_rate"] == 0.0 and d3["mid_akshara_rate"] == pytest.approx(1 / 2)  # स् | त्री
    assert d3["suffix_alignment"] == 0.0  # व | रिकि: no boundary after वरि
    assert d3["unk_rate"] == pytest.approx(1 / 5)
    # Across groups the stem वरि appears as वरि, वरिलो (aligned) and वरिकि (split differently).
    assert overall["stems_multi_form"] == 1 and overall["stem_inconsistency"] == 1.0
    assert rep["fertility_rel"]["D3"] == pytest.approx(2.0 / 1.5) and rep["max_fertility_rel"] == pytest.approx(
        2.0 / 1.5
    )
    assert overall["sentences"] == 3  # the empty line is skipped
    md = to_markdown(rep)
    assert "| D1 |" in md and "| ALL |" in md and "Fertility relative to D1" in md


def test_tokenizer_stats_without_reference_group() -> None:
    rep = tokenizer_stats({"in22": [VARI]}, _seg({}), reference_group="D1")
    assert rep["reference_group"] is None and "fertility_rel" not in rep
    empty = tokenizer_stats({"x": []}, _seg({}))
    assert empty["overall"]["fertility"] == 0.0 and empty["overall"]["stem_inconsistency"] == 0.0
