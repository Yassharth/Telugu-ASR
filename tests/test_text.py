from __future__ import annotations

import pytest

from telugu_asr.text.chunking import chunk_text
from telugu_asr.text.codeswitch import code_mix_index, latin_words, segment_scripts
from telugu_asr.text.glossary import Glossary, GlossaryEntry
from telugu_asr.text.normalize import normalize_for_mt, normalize_for_scoring
from telugu_asr.text.placeholders import protect, restore


# --- normalization -------------------------------------------------------------------------
def test_empty_inputs() -> None:
    assert normalize_for_mt("") == ""
    assert normalize_for_scoring("   ") == ""


def test_nfc_composes_ai_vowel_sign() -> None:
    decomposed = "కై"  # ka + e-sign + ai-length mark
    assert normalize_for_mt(decomposed) == "కై"


def test_telugu_digits_and_danda() -> None:
    assert normalize_for_mt("౧౨౩ రూపాయలు।") == "123 రూపాయలు."


def test_zero_width_policy() -> None:
    s = "క‍ష"
    assert "‍" in normalize_for_mt(s)
    assert "‍" not in normalize_for_mt(s, strip_zero_width=True)
    assert "‍" not in normalize_for_scoring(s)


def test_scoring_folds_punct_and_latin_case() -> None:
    assert normalize_for_scoring("నేను Office కి వెళ్ళాను, సరే!") == "నేను office కి వెళ్ళాను సరే"


# --- code-switch -------------------------------------------------------------------------
def test_segment_scripts_offsets_roundtrip() -> None:
    text = "నేను meeting కి వెళ్ళాను"
    spans = segment_scripts(text)
    assert [s.script for s in spans] == ["te", "latin", "te"]
    for sp in spans:
        assert text[sp.start : sp.end] == sp.text


def test_latin_words_and_cmi() -> None:
    assert latin_words("నేను Meeting, Office కి") == ["meeting", "office"]
    assert code_mix_index("నేను వెళ్ళాను") == 0.0
    assert code_mix_index("నేను meeting కి") == pytest.approx(100 * (1 - 2 / 3))


# --- placeholders ------------------------------------------------------------------------
def test_protect_restore_ui_vars_and_markup() -> None:
    src = "<b>{user_name}</b> గారు, %s రూపాయలు https://x.in/a?b=1 చూడండి {{count}}"
    prot = protect(src)
    assert "{user_name}" not in prot.text and "<b>" not in prot.text and "https://" not in prot.text
    originals = [p.original for p in prot.placeholders]
    assert originals == ["<b>", "{user_name}", "</b>", "%s", "https://x.in/a?b=1", "{{count}}"]
    # Simulate an MT system that keeps sentinels but adds spaces/case noise.
    mt = prot.text.replace("XPH1X", "x ph 1 x")
    rep = restore(mt, prot)
    assert rep.ok
    for o in originals:
        assert o in rep.text


def test_restore_appends_dropped_and_flags() -> None:
    prot = protect("హలో {name}")
    rep = restore("Hello", prot)
    assert not rep.ok and rep.missing[0].original == "{name}"
    assert rep.text.endswith("{name}")  # never silently lost


def test_restore_unknown_and_duplicate() -> None:
    prot = protect("{a}")
    rep = restore("XPH0X XPH0X XPH7X", prot)
    assert rep.duplicated and rep.unknown_indices == [7]
    assert "XPH7X" not in rep.text


def test_protect_no_matches_identity_and_utf8() -> None:
    s = "ఇది సాధారణ వాక్యం 😀"
    prot = protect(s)
    assert prot.text == s and not prot.placeholders
    assert restore(s, prot).text == s


# --- glossary ----------------------------------------------------------------------------
def _gloss() -> Glossary:
    return Glossary(
        [
            GlossaryEntry("వరి", {"en": "paddy", "hi": "धान"}),
            GlossaryEntry("పంట బీమా", {"en": "crop insurance", "hi": ""}),
            GlossaryEntry("రైతు బంధు", {"en": "Rythu Bandhu"}, kind="entity"),
            GlossaryEntry("UPI", {}, kind="keep"),
        ]
    )


def test_glossary_suffix_and_multiword() -> None:
    prot, hits = _gloss().apply("వరిలో పంట బీమా గురించి UPI ద్వారా", "en")
    assert [h.entry.source for h in hits] == ["వరి", "పంట బీమా", "UPI"]
    assert hits[0].suffix == "లో"
    assert prot.text.startswith("XPH0Xలో XPH1X గురించి XPH2X")
    out = restore(prot.text, prot).text
    assert out.startswith("paddyలో crop insurance గురించి UPI")


def test_glossary_fallback_to_source_when_target_missing() -> None:
    prot, _ = _gloss().apply("పంట బీమా", "hi")
    assert restore(prot.text, prot).text == "పంట బీమా"


def test_glossary_no_partial_word_match() -> None:
    _, hits = _gloss().apply("వరిగడ్డి", "en")  # "వరి" + non-suffix remainder -> no match
    assert hits == []


def test_glossary_from_tsv(tmp_path) -> None:  # type: ignore[no-untyped-def]
    p = tmp_path / "g.tsv"
    p.write_text("# c\nవరి\tpaddy\tधान\tterm\nX\ty\tz\tbogus\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown kind"):
        Glossary.from_tsv(p)


# --- chunking ----------------------------------------------------------------------------
def test_chunking_respects_limit_and_empty() -> None:
    assert chunk_text("", 10) == []
    text = "ఒకటి రెండు మూడు. నాలుగు ఐదు ఆరు ఏడు ఎనిమిది తొమ్మిది పది పదకొండు"
    chunks = chunk_text(text, max_tokens=4)
    assert all(len(c.split()) <= 4 for c in chunks)
    assert " ".join(chunks).split() == text.split()


def test_chunking_keeps_sentinels_whole() -> None:
    chunks = chunk_text("a b XPH0Xలో c d e", max_tokens=2)
    assert any("XPH0Xలో" in c for c in chunks)
    assert all("XPH0" not in c or "XPH0Xలో" in c for c in chunks)
