"""Shared fakes for the MT tooling tests: a tiny real SentencePiece model behind an object with the
same interface as IndicTrans2's remote ``IndicTransTokenizer`` (no downloads)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from telugu_asr.mt.it2 import LANGUAGE_TAGS, SPECIAL_TOKENS
from telugu_asr.text.orthography import to_devanagari

ROOT = Path(__file__).resolve().parents[1]


def corpus_lines() -> list[str]:
    """Telugu probe sentences (transliterated as IndicProcessor would) + English references."""
    lines: list[str] = []
    for name in ("morph_te.jsonl", "glossary_te.jsonl"):
        for row in (ROOT / "probes" / name).read_text(encoding="utf-8").splitlines():
            r = json.loads(row)
            lines.append(to_devanagari(r["src"]))
            if r.get("ref"):
                lines.append(r["ref"])
    return [*lines, "XPH0X XPH1X XPH12X < ID1 > 2,500 10:30 bank office"]


class FakeIT2Tokenizer:
    """Mirror of tokenization_indictrans.IndicTransTokenizer on top of one SentencePiece model."""

    def __init__(self, spm: Any) -> None:
        self.src_spm = spm
        self.tgt_spm = spm
        vocab = {t: i for i, t in enumerate(SPECIAL_TOKENS)}
        for tag in sorted(LANGUAGE_TAGS):
            vocab[tag] = len(vocab)
        for i in range(spm.get_piece_size()):
            piece = spm.id_to_piece(i)
            if piece not in vocab and not (spm.is_control(i) or spm.is_unknown(i)):
                vocab[piece] = len(vocab)
        self.src_encoder = vocab
        self.tgt_encoder = dict(vocab)
        self.src_decoder = {v: k for k, v in vocab.items()}
        self.tgt_decoder = dict(self.src_decoder)
        self.unk_token_id, self.pad_token_id, self.eos_token_id, self.bos_token_id = 3, 1, 2, 0
        self.saved_to: list[Path] = []
        self._mode = "input"

    def _switch_to_input_mode(self) -> None:
        self._mode = "input"

    def _switch_to_target_mode(self) -> None:
        self._mode = "target"

    def _encode(self, text: str, target: bool, max_length: int) -> list[int]:
        if target:
            toks = list(self.tgt_spm.encode(text, out_type=str))
            vocab = self.tgt_encoder
        else:
            src, tgt, body = text.split(" ", 2)
            assert src in LANGUAGE_TAGS and tgt in LANGUAGE_TAGS
            toks = [src, tgt, *self.src_spm.encode(body, out_type=str)]
            vocab = self.src_encoder
        ids = [vocab.get(t, self.unk_token_id) for t in toks][: max_length - 1]
        return [*ids, self.eos_token_id]

    def __call__(
        self,
        text: Any = None,
        text_target: Any = None,
        truncation: bool = True,
        max_length: int = 256,
        padding: Any = False,
        **kw: Any,
    ) -> dict[str, Any]:
        target = text_target is not None or self._mode == "target"
        data = text_target if text_target is not None else text
        if isinstance(data, str):
            return {"input_ids": self._encode(data, target, max_length)}
        return {"input_ids": [self._encode(t, target, max_length) for t in data]}

    def save_pretrained(self, out: Any) -> None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "dict.SRC.json").write_text(json.dumps(self.src_encoder), encoding="utf-8")
        (out / "dict.TGT.json").write_text(json.dumps(self.tgt_encoder), encoding="utf-8")
        self.saved_to.append(out)


class FakeProcessor:
    """IndicProcessor stand-in: tags + Telugu -> Devanagari for sources, identity for targets."""

    def preprocess_batch(
        self, batch: list[str], src_lang: str, tgt_lang: str | None = None, is_target: bool = False, **kw: Any
    ) -> list[str]:
        if is_target:
            return [to_devanagari(s) for s in batch]
        return [f"{src_lang} {tgt_lang} {to_devanagari(s)}" for s in batch]


def _train_spm(tmp: Path, model_type: str) -> Any:
    spm = pytest.importorskip("sentencepiece")
    text = tmp / "corpus.txt"
    text.write_text("\n".join(corpus_lines() * 3) + "\n", encoding="utf-8")
    prefix = tmp / f"tiny_{model_type}"
    spm.SentencePieceTrainer.train(
        input=str(text),
        model_prefix=str(prefix),
        vocab_size=400,
        model_type=model_type,
        character_coverage=1.0,
        hard_vocab_limit=False,
        bos_id=-1,
        eos_id=-1,
        minloglevel=2,
    )
    return spm.SentencePieceProcessor(model_file=str(prefix) + ".model")


@pytest.fixture(scope="session")
def tiny_spm(tmp_path_factory: pytest.TempPathFactory) -> Any:
    return _train_spm(tmp_path_factory.mktemp("spm_unigram"), "unigram")


@pytest.fixture(scope="session")
def tiny_spm_bpe(tmp_path_factory: pytest.TempPathFactory) -> Any:
    return _train_spm(tmp_path_factory.mktemp("spm_bpe"), "bpe")


@pytest.fixture()
def fake_tokenizer(tiny_spm: Any) -> FakeIT2Tokenizer:
    return FakeIT2Tokenizer(tiny_spm)


@pytest.fixture()
def fake_processor() -> FakeProcessor:
    return FakeProcessor()
