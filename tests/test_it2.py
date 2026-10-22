"""IndicTrans2 source encoding and SentencePiece sampling (tiny real SentencePiece model)."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("sentencepiece")

from telugu_asr.mt.it2 import (
    SamplingConfig,
    SourceEncoder,
    iter_text_lines,
    preprocess_sources,
    preprocess_targets,
    split_tags,
    spm_model_type,
    target_ids,
)
from telugu_asr.text.orthography import to_devanagari

LINE = "tel_Telu eng_Latn " + to_devanagari("రైతు పొలాల్లో పని చేస్తున్నాడు")


def test_split_tags() -> None:
    assert split_tags("tel_Telu eng_Latn वरि") == ("tel_Telu", "eng_Latn", "वरि")
    assert split_tags("tel_Telu hin_Deva") == ("tel_Telu", "hin_Deva", "")
    with pytest.raises(ValueError, match="language tags"):
        split_tags("वरि लो")


def test_ids_without_sampling_equal_the_tokenizer(fake_tokenizer: Any) -> None:
    enc = SourceEncoder(fake_tokenizer)
    assert enc.ids(LINE) == fake_tokenizer(LINE)["input_ids"]
    pieces = enc.pieces(LINE)
    assert (
        pieces[:2] == ["tel_Telu", "eng_Latn"]
        and "".join(pieces[2:]).replace("▁", " ").strip() == LINE.split(" ", 2)[2]
    )


def test_truncation_keeps_tags_and_eos(fake_tokenizer: Any) -> None:
    enc = SourceEncoder(fake_tokenizer, max_length=6)
    ids = enc.ids(LINE)
    vocab = fake_tokenizer.src_encoder
    assert len(ids) == 6 and ids[:2] == [vocab["tel_Telu"], vocab["eng_Latn"]] and ids[-1] == 2
    assert ids == fake_tokenizer(LINE, max_length=6)["input_ids"]
    with pytest.raises(ValueError):
        SourceEncoder(fake_tokenizer, max_length=3)


def test_empty_text_has_only_tags(fake_tokenizer: Any) -> None:
    enc = SourceEncoder(fake_tokenizer)
    assert enc.text_pieces("   ") == []
    assert enc.ids("tel_Telu eng_Latn ") == [
        fake_tokenizer.src_encoder["tel_Telu"],
        fake_tokenizer.src_encoder["eng_Latn"],
        2,
    ]


@pytest.mark.parametrize("spm_fixture", ["tiny_spm", "tiny_spm_bpe"])
def test_sampling_varies_segmentation_not_text(spm_fixture: str, request: pytest.FixtureRequest) -> None:
    from conftest import FakeIT2Tokenizer

    tok = FakeIT2Tokenizer(request.getfixturevalue(spm_fixture))
    enc = SourceEncoder(tok, sampling=SamplingConfig(alpha=0.5 if spm_fixture == "tiny_spm_bpe" else 0.1), seed=3)
    text = LINE.split(" ", 2)[2]
    best = enc.text_pieces(text)
    samples = {tuple(enc.text_pieces(text, sample=True)) for _ in range(40)}
    assert len(samples) > 1, "sampling never changed the segmentation"
    for s in samples:
        assert "".join(s).replace("▁", " ").strip() == text  # same string, different pieces
    assert enc.text_pieces(text, sample=False) == best  # sampling only when asked


def test_sampling_probability_zero_is_deterministic(fake_tokenizer: Any) -> None:
    enc = SourceEncoder(fake_tokenizer, sampling=SamplingConfig(alpha=0.1, p=0.0))
    text = LINE.split(" ", 2)[2]
    assert all(enc.text_pieces(text, sample=True) == enc.text_pieces(text) for _ in range(10))
    with pytest.raises(ValueError):
        SamplingConfig(p=1.5)


def test_spm_model_type(tiny_spm: Any, tiny_spm_bpe: Any) -> None:
    t1, t2 = spm_model_type(tiny_spm), spm_model_type(tiny_spm_bpe)
    if "unknown" in (t1, t2):
        pytest.skip("protobuf not installed")
    assert (t1, t2) == ("unigram", "bpe")


def test_unknown_pieces(fake_tokenizer: Any) -> None:
    enc = SourceEncoder(fake_tokenizer)
    assert enc.is_unknown("<unk>") and enc.is_unknown("definitely-not-a-piece") and not enc.is_unknown("tel_Telu")


def test_preprocess_helpers_keep_empty_lines_empty(fake_processor: Any, fake_tokenizer: Any) -> None:
    src = preprocess_sources(fake_processor, ["వరి", "", "  "], "tel_Telu", "eng_Latn")
    assert src == ["tel_Telu eng_Latn वरि", "", ""]
    tgt = preprocess_targets(fake_processor, ["paddy", ""], "eng_Latn", "tel_Telu")
    assert tgt == ["paddy", ""]
    ids = target_ids(fake_tokenizer, ["paddy field"], max_length=16)
    assert ids[0][-1] == 2 and target_ids(fake_tokenizer, []) == []


def test_target_ids_fall_back_to_mode_switching(fake_tokenizer: Any) -> None:
    class NoTextTarget:
        def __init__(self, inner: Any) -> None:
            self.inner = inner
            self.mode = "input"

        def _switch_to_target_mode(self) -> None:
            self.mode = "target"

        def _switch_to_input_mode(self) -> None:
            self.mode = "input"

        def __call__(self, text: Any, **kw: Any) -> dict[str, Any]:
            if "text_target" in kw:
                raise TypeError("unexpected keyword")
            assert self.mode == "target"
            return self.inner(text_target=text, **kw)

    tok = NoTextTarget(fake_tokenizer)
    assert target_ids(tok, ["paddy"]) == target_ids(fake_tokenizer, ["paddy"])
    assert tok.mode == "input"


def test_iter_text_lines(tmp_path) -> None:  # type: ignore[no-untyped-def]
    (tmp_path / "a.txt").write_text("ఒకటి\n\nరెండు\n", encoding="utf-8")
    (tmp_path / "b.jsonl").write_text('{"text": "మూడు"}\n{"other": 1}\n', encoding="utf-8")
    assert list(iter_text_lines([str(tmp_path / "a.txt"), str(tmp_path / "b.jsonl")])) == ["ఒకటి", "రెండు", "మూడు"]
