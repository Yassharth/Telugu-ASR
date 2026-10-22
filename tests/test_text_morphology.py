"""Agglutination-aware text layer: aksharas, nasal canonicalisation, suffix rejoin, glossary modes."""

from __future__ import annotations

import pytest

from telugu_asr.text.akshara import (
    akshara_offsets,
    aksharas,
    count_aksharas,
    is_single_akshara,
    mid_akshara_boundaries,
    truncate_aksharas,
)
from telugu_asr.text.glossary import Glossary, GlossaryEntry, english_plural, stem_variants
from telugu_asr.text.normalize import canonicalize_for_mt, normalize_for_mt, rejoin_detached_suffixes
from telugu_asr.text.orthography import canonicalize_nasals, ends_with_telugu_letter, to_devanagari
from telugu_asr.text.placeholders import restore

ZWJ, ZWNJ = "‍", "‌"


# --- aksharas ------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "units"),
    [
        ("స్త్రీ", ["స్త్రీ"]),  # three-consonant conjunct + vowel sign is one akshara
        ("క్షిపణి", ["క్షి", "ప", "ణి"]),
        ("పంట", ["పం", "ట"]),  # anusvara stays with its syllable
        ("ఓం", ["ఓం"]),  # independent vowel + anusvara
        ("కాన్", ["కా", "న్"]),  # word-final virama stays with its consonant
        ("स्त्री", ["स्त्री"]),  # same rules in Devanagari (IndicTrans2's encoder script)
        ("bank లో", ["b", "a", "n", "k", " ", "లో"]),
        ("", []),
    ],
)
def test_aksharas(text: str, units: list[str]) -> None:
    assert aksharas(text) == units
    assert "".join(aksharas(text)) == text  # lossless


def test_joiners_follow_the_cluster_rules() -> None:
    assert aksharas("క్" + ZWJ + "ష") == ["క్" + ZWJ + "ష"]  # ZWJ requests a conjunct: one unit
    assert aksharas("క్" + ZWNJ + "ష") == ["క్" + ZWNJ, "ష"]  # ZWNJ ends it explicitly


def test_truncation_never_splits_a_cluster() -> None:
    word = "స్త్రీలకు"
    assert truncate_aksharas(word, 1) == "స్త్రీ"
    assert truncate_aksharas(word, 0) == ""
    assert truncate_aksharas(word, 99) == word
    assert count_aksharas(word) == 3


def test_piece_helpers() -> None:
    assert is_single_akshara("▁క్షి") and not is_single_akshara("▁పంట") and not is_single_akshara("▁")
    assert akshara_offsets("పంట") == {0, 2, 3}
    assert mid_akshara_boundaries(["▁పం", "ట"]) == (1, 0)
    assert mid_akshara_boundaries(["▁స్", "త్రీ"]) == (1, 1)  # conjunct split after the virama
    assert mid_akshara_boundaries(["▁క", "ి", "లో"]) == (2, 1)  # vowel sign torn from its consonant
    assert mid_akshara_boundaries(["▁వరి"]) == (0, 0)


# --- orthography ---------------------------------------------------------------------------
def test_nasal_canonicalisation_is_place_matched_only() -> None:
    assert canonicalize_nasals("సమ్బంధం") == "సంబంధం"
    assert canonicalize_nasals("పన్ను") == "పన్ను"  # geminate: not a variant
    assert canonicalize_nasals("అన్య") == "అన్య"  # nasal + sonorant
    assert canonicalize_nasals("న్క") == "న్క"  # place mismatch
    assert canonicalize_nasals("") == ""


def test_to_devanagari_matches_indic_processor_offsets() -> None:
    assert to_devanagari("తెలుగు") == "तॆलुगु"  # short e maps to U+0946, as in IndicNLP
    assert to_devanagari("XPH0X వరిలో 2,500") == "XPH0X वरिलो 2,500"
    assert to_devanagari("") == ""


def test_ends_with_telugu_letter() -> None:
    assert ends_with_telugu_letter("వరి") and not ends_with_telugu_letter("ఆఫీస్")
    assert not ends_with_telugu_letter("XPH0X") and not ends_with_telugu_letter("")


# --- MT-input canonicalisation (E8) --------------------------------------------------------
def test_danda_is_followed_by_a_space() -> None:
    # "వరి.ఇది" would look like a URL to IndicProcessor and be copied untranslated.
    assert normalize_for_mt("వరి।ఇది") == "వరి. ఇది"


def test_rejoin_detached_suffixes() -> None:
    assert rejoin_detached_suffixes("వరి లో పురుగులు") == "వరిలో పురుగులు"
    assert rejoin_detached_suffixes("ఇంటి కి వెళ్ళాను") == "ఇంటికి వెళ్ళాను"
    assert rejoin_detached_suffixes("ఆఫీస్ కి") == "ఆఫీస్ కి"  # virama-final: would create a conjunct
    assert rejoin_detached_suffixes("bank లో") == "bank లో"
    assert rejoin_detached_suffixes("XPH0X లో") == "XPH0X లో"  # never glue onto a sentinel
    assert rejoin_detached_suffixes("వరి లో లో") == "వరిలో లో"  # at most one suffix per word
    assert rejoin_detached_suffixes("") == ""


def test_canonicalize_for_mt_is_opt_in() -> None:
    text = "సమ్బంధం లో"
    assert canonicalize_for_mt(text) == text
    assert canonicalize_for_mt(text, nasals=True) == "సంబంధం లో"
    assert canonicalize_for_mt(text, nasals=True, rejoin_suffixes=True) == "సంబంధంలో"
    assert canonicalize_for_mt("", True, True) == ""


# --- glossary: suffix modes (E2) -----------------------------------------------------------
def _gloss(mode: str = "attach", **kw: bool) -> Glossary:
    return Glossary(
        [
            GlossaryEntry("వరి", {"en": "paddy", "hi": "धान"}),
            GlossaryEntry("పొలం", {"en": "field"}),
            GlossaryEntry("స్నేహితుడు", {"en": "friend"}),
            GlossaryEntry("ఇల్లు", {"en": "house"}, variants=("ఇంటి", "ఇంట్", "ఇళ్ళ")),
            GlossaryEntry("రైతు", {"en": "farmer"}),
            GlossaryEntry("సంబంధం", {"en": "relation"}),
            GlossaryEntry("పంట బీమా", {"en": "crop insurance"}),
        ],
        suffix_mode=mode,  # type: ignore[arg-type]
        **kw,
    )


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("attach", "XPH0Xలో పురుగులు"), ("separate", "XPH0X లో పురుగులు"), ("swallow", "XPH0X పురుగులు")],
)
def test_suffix_modes(mode: str, expected: str) -> None:
    prot, hits = _gloss(mode).apply("వరిలో పురుగులు", "en")
    assert prot.text == expected
    assert hits[0].suffix == "లో" and hits[0].mode == mode
    assert prot.placeholders[0].original == ("వరిలో" if mode == "swallow" else "వరి")
    assert restore(prot.text, prot).text.startswith("paddy")


def test_separate_mode_without_suffix_emits_only_the_sentinel() -> None:
    prot, _ = _gloss("separate").apply("వరి పంట", "en")
    assert prot.text == "XPH0X పంట"


def test_invalid_mode_rejected() -> None:
    with pytest.raises(ValueError, match="suffix_mode"):
        _gloss("glue")


@pytest.mark.parametrize(
    ("surface", "suffix"),
    [
        ("పొలాల్లో", "ల్లో"),  # plural stem పొలా- + -ల్లో
        ("పొలాలు", "లు"),
        ("పొలానికి", "కి"),  # dative oblique పొలాని-
        ("పొలాన్ని", ""),  # accusative, bare
        ("పొలములో", "లో"),  # formal -ము
        ("పొలంలో", "లో"),
        ("స్నేహితునికి", "కి"),
        ("స్నేహితుడితో", "తో"),
        ("స్నేహితులు", "లు"),
        ("ఇంట్లో", "లో"),  # explicit variant ఇంట్ (sandhi: ఇంటి + లో)
        ("ఇంటికి", "కి"),
        ("సమ్బంధంలో", "లో"),  # nasal spelling variant of the entry
    ],
)
def test_stem_variants_and_sandhi(surface: str, suffix: str) -> None:
    prot, hits = _gloss().apply(surface, "en")
    assert len(hits) == 1, surface
    assert hits[0].suffix == suffix
    assert prot.text == "XPH0X" + suffix


def test_variant_suffix_restrictions() -> None:
    # పొలాన్ని is a complete accusative form; పొలాని only takes dative endings.
    assert _gloss().apply("పొలాన్నిలో", "en")[1] == []
    assert _gloss().apply("పొలానిలో", "en")[1] == []


def test_generated_variants_can_be_disabled() -> None:
    assert _gloss(auto_variants=False).apply("పొలాల్లో", "en")[1] == []
    assert stem_variants("వరి") == []


def test_punctuation_around_terms_is_kept() -> None:
    prot, hits = _gloss().apply('"వరిలో," (రైతు) పంట బీమా.', "en")
    assert len(hits) == 3
    assert prot.text == '"XPH0Xలో," (XPH1X) XPH2X.'
    prot, hits = _gloss().apply("పంట, బీమా", "en")  # punctuation inside a multi-word term: no match
    assert hits == []


def test_plural_inflection_is_opt_in() -> None:
    prot, hits = _gloss(inflect_plural=True).apply("రైతులు వచ్చారు", "en")
    assert hits[0].plural
    assert restore(prot.text, prot).text.startswith("farmers")
    prot, _ = _gloss().apply("రైతులు వచ్చారు", "en")
    assert "farmers" not in restore(prot.text, prot).text
    prot, _ = _gloss(inflect_plural=True).apply("రైతులు", "hi")  # only English targets are inflected
    assert restore(prot.text, prot).text == "రైతులు"  # no Hindi target given -> source stem + suffix


@pytest.mark.parametrize(
    ("en", "plural"), [("paddy", "paddies"), ("box", "boxes"), ("crop insurance", "crop insurances"), ("day", "days")]
)
def test_english_plural(en: str, plural: str) -> None:
    assert english_plural(en) == plural


def test_from_tsv_variants_column_and_from_config(tmp_path) -> None:  # type: ignore[no-untyped-def]
    p = tmp_path / "g.tsv"
    p.write_text("ఇల్లు\thouse\tघर\tterm\tఇంటి|ఇంట్\n", encoding="utf-8")
    g = Glossary.from_tsv(p, suffix_mode="separate")
    assert g.entries[0].variants == ("ఇంటి", "ఇంట్")
    assert g.apply("ఇంట్లో", "en")[0].text == "XPH0X లో"

    class Opts:
        glossary_path = str(p)
        glossary_suffix_mode = "swallow"
        glossary_auto_variants = True
        glossary_inflect_plural = False

    assert Glossary.from_config(Opts()).suffix_mode == "swallow"
    Opts.glossary_path = None  # type: ignore[assignment]
    with pytest.raises(ValueError, match="glossary path"):
        Glossary.from_config(Opts())


def test_zero_width_joiners_do_not_block_matches() -> None:
    g = Glossary([GlossaryEntry("ట్రాక్టర్", {"en": "tractor"})], suffix_mode="separate")
    prot, hits = g.apply("ట్రాక్టర్" + ZWNJ + "తో దున్నాము", "en")
    assert len(hits) == 1 and hits[0].suffix == "తో"
    assert prot.text == "XPH0X తో దున్నాము"
