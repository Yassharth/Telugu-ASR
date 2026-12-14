"""The edge punctuation tokenizer and decoding (src/telugu_asr/edge/punct.py) on a toy vocabulary."""

from telugu_asr.edge.punct import (
    Tokenizer,
    final_spacing_cleanup,
    post_process_cleaned_text,
    reconstruct,
    telugu_only,
)

BYTES = [f"<0x{b:02X}>" for b in range(256)]
VOCAB = ["<pad>", "<eos>", "<bos>", "<unk>", *BYTES, "న", "ే", "ు", "▁", "నే", "ను", "నేను", "▁న", "ఈ", "▁ఈ"]
MERGES = [["న", "ే"], ["న", "ు"], ["నే", "ను"], ["▁", "న"], ["▁", "ఈ"]]
SPEC = {"vocab": VOCAB, "merges": MERGES}


def toks(t: Tokenizer, text: str) -> list[str]:
    return [t.tokens[i] for i in t.encode(text)]


def test_bpe_merges_lowest_rank_first() -> None:
    t = Tokenizer(SPEC)
    assert toks(t, "నేను") == ["నేను"]
    assert toks(t, "నేను ఈ") == ["నేను", "▁ఈ"]  # the space becomes ▁ and joins the next word


def test_byte_fallback_for_missing_characters() -> None:
    t = Tokenizer(SPEC)
    # U+0C66 (Telugu digit zero) is not in the toy vocabulary: its three UTF-8 bytes
    assert toks(t, "౦") == ["<0xE0>", "<0xB1>", "<0xA6>"]


def test_reconstruct_appends_marks_and_decodes_byte_runs() -> None:
    t = Tokenizer(SPEC)
    ids = t.encode("నేను ఈ")
    assert reconstruct(VOCAB, ids, ["O", "."]) == "నేను ఈ."
    ids = t.encode("ఈ౦")
    assert reconstruct(VOCAB, ids, ["O", "O", "O", ","]) == "ఈ౦,"


def test_cleanup_matches_the_package() -> None:
    assert post_process_cleaned_text('ఈ "నేను') == "ఈ నేను"  # an unbalanced quote is removed
    assert final_spacing_cleanup("నేను  ఈ ,") == "నేను ఈ,"


def test_telugu_only() -> None:
    assert telugu_only("నేను ఈ")
    assert not telugu_only("నేను bush")
