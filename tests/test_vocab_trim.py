"""E4 vocabulary trimming: plan, embedding slicing (tied and untied), tokenizer retargeting."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from telugu_asr.mt.it2 import save_pretrained_untied  # noqa: E402
from telugu_asr.mt.vocab_trim import (  # noqa: E402
    apply_trim,
    coverage,
    is_ascii_piece,
    plan_trim,
    retarget_tokenizer,
    verification_report,
)

VOCAB = {
    "<s>": 0,
    "<pad>": 1,
    "</s>": 2,
    "<unk>": 3,
    "tel_Telu": 4,
    "eng_Latn": 5,
    "▁वरि": 6,
    "लो": 7,
    "▁पत्ति": 8,
    "▁XPH": 9,
    "0X": 10,
    "▁हिंदी": 11,
    "▁ক": 12,
}


def test_plan_keeps_specials_tags_observed_and_ascii() -> None:
    plan = plan_trim(VOCAB, {"▁वरि": 5, "लो": 1, "▁unseen": 3})
    assert set(plan.vocab) == {"<s>", "<pad>", "</s>", "<unk>", "tel_Telu", "eng_Latn", "▁वरि", "लो", "▁XPH", "0X"}
    assert [plan.vocab[t] for t in ("<s>", "<pad>", "</s>", "<unk>")] == [0, 1, 2, 3]
    assert plan.old_ids == sorted(plan.old_ids) and plan.size == 10
    assert plan.stats["observed_in_vocab_rate"] == pytest.approx(6 / 9)  # "▁unseen" is not in the vocabulary
    assert plan.stats["ascii_added"] == 2
    strict = plan_trim(VOCAB, {"▁वरि": 5, "लो": 1}, min_count=2, keep_ascii=False)
    assert "लो" not in strict.vocab and "▁XPH" not in strict.vocab and strict.size == 7


def test_plan_rejects_bad_vocabularies() -> None:
    with pytest.raises(ValueError, match="special tokens"):
        plan_trim({"<s>": 0}, {})
    moved = {**VOCAB, "<unk>": 30}
    with pytest.raises(ValueError, match="would move"):
        plan_trim(moved, {})


def test_coverage_and_ascii() -> None:
    plan = plan_trim(VOCAB, {"▁वरि": 1})
    assert coverage(plan, ["▁वरि", "▁पत्ति", "▁XPH"]) == {
        "tokens": 3.0,
        "covered": 2.0,
        "coverage": pytest.approx(2 / 3),
    }
    assert is_ascii_piece("▁XPH") and not is_ascii_piece("▁") and not is_ascii_piece("▁वरि")


class _Stack(nn.Module):
    def __init__(self, vocab: int, dim: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, dim, padding_idx=1)


class FakeIT2(nn.Module):
    """Module layout of IndicTransForConditionalGeneration (separate encoder/decoder tables)."""

    def __init__(self, src_vocab: int, tgt_vocab: int, dim: int = 8, tied: bool = True) -> None:
        super().__init__()
        self.config = SimpleNamespace(encoder_vocab_size=src_vocab, decoder_vocab_size=tgt_vocab)
        self.model = nn.Module()
        self.model.encoder = _Stack(src_vocab, dim)
        self.model.decoder = _Stack(tgt_vocab, dim)
        self.lm_head = nn.Linear(dim, tgt_vocab, bias=False)
        if tied:
            self.lm_head.weight = self.model.decoder.embed_tokens.weight
        self.saved_tied: bool | None = None

    def get_encoder(self) -> nn.Module:
        return self.model.encoder

    def get_decoder(self) -> nn.Module:
        return self.model.decoder

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new: nn.Module) -> None:
        self.lm_head = new

    def save_pretrained(self, out: Any) -> None:
        self.saved_tied = self.lm_head.weight is self.model.decoder.embed_tokens.weight


@pytest.mark.parametrize("tied", [True, False])
def test_apply_trim_slices_rows(tied: bool) -> None:
    torch.manual_seed(0)
    model = FakeIT2(len(VOCAB), len(VOCAB), tied=tied)
    old_src = model.get_encoder().embed_tokens.weight.detach().clone()
    old_head = model.lm_head.weight.detach().clone()
    src = plan_trim(VOCAB, {"▁वरि": 1}, keep_ascii=False)
    tgt = plan_trim(VOCAB, {"▁पत्ति": 1}, keep_ascii=False)
    counts = apply_trim(model, src, tgt)
    enc = model.get_encoder().embed_tokens
    assert enc.num_embeddings == src.size == model.config.encoder_vocab_size and enc.padding_idx == 1
    assert torch.equal(enc.weight[src.vocab["▁वरि"]], old_src[VOCAB["▁वरि"]])
    assert model.config.decoder_vocab_size == tgt.size == model.lm_head.out_features
    assert torch.equal(model.lm_head.weight[tgt.vocab["▁पत्ति"]], old_head[VOCAB["▁पत्ति"]])
    assert (model.lm_head.weight is model.get_decoder().embed_tokens.weight) == tied
    assert counts["params_after"] < counts["params_before"]


def test_apply_trim_rejects_mismatched_plan() -> None:
    model = FakeIT2(20, 20)
    with pytest.raises(ValueError, match="different vocabulary size"):
        apply_trim(model, plan_trim(VOCAB, {}))


def test_save_untied_then_retie() -> None:
    model = FakeIT2(len(VOCAB), len(VOCAB), tied=True)
    save_pretrained_untied(model, "unused")
    assert model.saved_tied is False  # both tensors written
    assert model.lm_head.weight is model.get_decoder().embed_tokens.weight  # tie restored


def test_retarget_tokenizer(fake_tokenizer: Any) -> None:
    plan = plan_trim(fake_tokenizer.src_encoder, {"▁": 1}, keep_ascii=False)
    retarget_tokenizer(fake_tokenizer, plan, plan)
    assert fake_tokenizer.src_encoder == plan.vocab and fake_tokenizer.tgt_decoder[0] == "<s>"


def test_verification_report() -> None:
    rep = verification_report(["1", "2"], ["a", "b"], ["a", "c"], {"size_mb_base": 4.0})
    assert rep["identical"] == 1 and rep["identical_rate"] == 0.5 and rep["diffs"][0]["id"] == "2"
    assert rep["size_mb_base"] == 4.0
    with pytest.raises(ValueError):
        verification_report(["1"], [], [])


class ScaledEmbedding(nn.Embedding):
    """Like transformers' scaled word embeddings: the scale lives on the module."""

    def __init__(self, n: int, dim: int, padding_idx: int, embed_scale: float) -> None:
        super().__init__(n, dim, padding_idx=padding_idx)
        self.embed_scale = embed_scale

    def forward(self, ids: Any) -> Any:
        return super().forward(ids) * self.embed_scale


def test_trim_keeps_embedding_subclass_and_attributes() -> None:
    model = FakeIT2(len(VOCAB), len(VOCAB))
    old = ScaledEmbedding(len(VOCAB), 8, 1, embed_scale=4.0)
    model.model.encoder.embed_tokens = old
    plan = plan_trim(VOCAB, {"▁वरि": 1}, keep_ascii=False)
    apply_trim(model, plan)
    new = model.get_encoder().embed_tokens
    assert isinstance(new, ScaledEmbedding) and new.embed_scale == 4.0 and new.num_embeddings == plan.size
    i_old, i_new = torch.tensor([VOCAB["▁वरि"]]), torch.tensor([plan.vocab["▁वरि"]])
    assert torch.equal(new(i_new), old(i_old))
    assert old.weight.shape[0] == len(VOCAB)  # the original module is left intact
