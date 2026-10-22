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


def test_repair_sinusoidal_positions() -> None:
    torch = pytest.importorskip("torch")
    from torch import nn

    from telugu_asr.mt.indictrans2 import repair_sinusoidal_positions

    class Sinusoidal(nn.Module):  # same interface as IndicTransSinusoidalPositionalEmbedding
        def __init__(self, n: int, dim: int, padding_idx: int) -> None:
            super().__init__()
            self.embedding_dim, self.padding_idx = dim, padding_idx
            self.register_buffer("weights", self.get_embedding(n, dim, padding_idx), persistent=False)

        @staticmethod
        def get_embedding(n: int, dim: int, padding_idx: int | None = None) -> Any:
            half = dim // 2
            freq = torch.exp(torch.arange(half, dtype=torch.float) * -(torch.log(torch.tensor(10000.0)) / (half - 1)))
            emb = torch.arange(n, dtype=torch.float).unsqueeze(1) * freq.unsqueeze(0)
            emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
            if padding_idx is not None:
                emb[padding_idx, :] = 0
            return emb

    model = nn.Module()
    model.enc = Sinusoidal(10, 8, 1)
    model.dec = Sinusoidal(10, 8, 1)
    good = model.enc.weights.clone()
    assert repair_sinusoidal_positions(model) == 0
    model.enc.weights = torch.full_like(good, float("nan"))  # what meta-device loading can leave behind
    assert repair_sinusoidal_positions(model) == 1
    assert torch.equal(model.enc.weights, good) and "weights" not in model.state_dict().keys()
