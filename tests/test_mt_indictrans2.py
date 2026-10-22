"""IndicTrans2 wrapper with fake processor/tokenizer/model (no downloads, no torch).

The fake processor reproduces IndicTransToolkit's placeholder FIFO: inference-mode
``preprocess_batch`` pushes one map per sentence, ``postprocess_batch`` pops in order and clears.
"""

from __future__ import annotations

import contextlib
import re
from queue import Queue
from typing import Any

import pytest

from telugu_asr.config import MTConfig
from telugu_asr.mt.base import SafeTranslator
from telugu_asr.mt.indictrans2 import IndicTrans2Translator

_NUM = re.compile(r"\d+[,.:]\d+")


class FakeProcessor:
    def __init__(self, inference: bool) -> None:
        self.inference = inference
        self.queue: Queue[dict[str, str]] = Queue()

    def preprocess_batch(self, batch: list[str], src_lang: str, tgt_lang: str | None = None) -> list[str]:
        out = []
        for sent in batch:
            mapping: dict[str, str] = {}
            if self.inference:
                for n, m in enumerate(dict.fromkeys(_NUM.findall(sent)), start=1):
                    mapping[f"<ID{n}>"] = m
                    sent = sent.replace(m, f"<ID{n}>")
                self.queue.put(mapping)
            out.append(f"{src_lang} {tgt_lang} {sent}")
        return out

    def postprocess_batch(self, sents: list[str], lang: str = "hin_Deva") -> list[str]:
        out = []
        for s in sents:
            if self.queue.empty():
                raise RuntimeError("Queue.get() would block forever")
            for k, v in self.queue.get().items():
                s = s.replace(k, v)
            out.append(s)
        self.queue.queue.clear()
        return out


class FakeEnc(dict):  # type: ignore[type-arg]
    def to(self, device: str) -> FakeEnc:
        return self


class FakeTokenizer:
    def __call__(self, batch: Any, **kw: Any) -> Any:
        if isinstance(batch, str):
            return {"input_ids": list(range(len(batch.split()) + 1))}
        return FakeEnc(input_ids=list(batch))

    def batch_decode(self, gen: list[str], **kw: Any) -> list[str]:
        return [" ".join(s.split()[2:]) for s in gen]  # drop the two language tags


class FakeModel:
    def __init__(self) -> None:
        self.fail_next = False

    def generate(self, input_ids: list[str], **kw: Any) -> list[str]:
        if self.fail_next:
            self.fail_next = False
            raise MemoryError("simulated OOM")
        return input_ids  # echo: the placeholder must survive to postprocessing


class FakeTorch:
    @staticmethod
    def inference_mode() -> contextlib.AbstractContextManager[None]:
        return contextlib.nullcontext()


def _translator() -> IndicTrans2Translator:
    t = object.__new__(IndicTrans2Translator)
    t.cfg = MTConfig()
    t.model_id = "fake"
    t.src_lang, t.tgt_lang = "tel_Telu", "eng_Latn"
    t._torch = FakeTorch()
    t.tokenizer = FakeTokenizer()
    t.model = FakeModel()
    t.processor = FakeProcessor(inference=True)
    t._count_processor = FakeProcessor(inference=False)
    return t


def test_counting_does_not_misalign_placeholder_maps() -> None:
    # SafeTranslator counts tokens several times before translating; with a shared inference
    # processor those counts queued stale maps and "2,500" came back as a literal <ID1>.
    res = SafeTranslator(_translator(), "en").translate("ధర 2,500 రూపాయలు. సమయం 10:30 కి వస్తారు")
    assert "2,500" in res.text and "10:30" in res.text
    assert "<ID" not in res.text


def test_failed_batch_leaves_no_stale_maps() -> None:
    t = _translator()
    t.model.fail_next = True
    with pytest.raises(MemoryError):
        t.translate_batch(["ధర 1,000 రూపాయలు"])
    assert t.translate_batch(["ధర 2,500 రూపాయలు"]) == ["ధర 2,500 రూపాయలు"]


def test_empty_sentences_skip_the_model() -> None:
    t = _translator()
    assert t.translate_batch(["", "   ", "వరి 1,200"]) == ["", "", "వరి 1,200"]
    assert t.translate_batch([]) == []
