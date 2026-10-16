"""Pipeline orchestration with fake ASR/MT, plus torch-only modules (dialect head, INT8)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from telugu_asr.config import PipelineConfig  # noqa: E402
from telugu_asr.dialect.model import DialectHead, DialectHeadConfig  # noqa: E402
from telugu_asr.mt.base import SafeTranslator  # noqa: E402
from telugu_asr.pipeline import TeluguSpeechTranslator  # noqa: E402
from telugu_asr.quant.dynamic import (  # noqa: E402
    count_parameters,
    model_size_mb,
    quantize_linear_int8,
)
from telugu_asr.text.glossary import Glossary, GlossaryEntry  # noqa: E402

SR = 16000


class FakeASR:
    decoder = "ctc"

    def __init__(self, outputs: list[str]) -> None:
        self.outputs = outputs

    def transcribe(self, chunks: list[np.ndarray], sample_rate: int = 16000) -> list[str]:
        return self.outputs[: len(chunks)]


class EchoMT:
    """Copies sentinels, upper-cases Latin, prefixes 'EN:'. Lets us test restoration."""

    def __init__(self, drop_sentinels: bool = False) -> None:
        self.drop = drop_sentinels
        self.calls: list[list[str]] = []

    def translate_batch(self, sentences: list[str]) -> list[str]:
        self.calls.append(sentences)
        outs = []
        for s in sentences:
            words = [w for w in s.split() if not (self.drop and w.startswith("XPH"))]
            outs.append("EN: " + " ".join(words))
        return outs

    def count_tokens(self, text: str) -> int:
        return len(text.split())


def _speech() -> np.ndarray:
    t = np.arange(SR) / SR
    tone = (0.5 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    return np.concatenate([np.zeros(SR // 2, np.float32), tone, np.zeros(SR // 2, np.float32)])


def test_pipeline_happy_path_with_glossary() -> None:
    cfg = PipelineConfig()
    gl = Glossary([GlossaryEntry("వరి", {"en": "paddy"})])
    mt = EchoMT()
    pipe = TeluguSpeechTranslator(cfg, FakeASR(["వరిలో నీరు {x}"]), SafeTranslator(mt, "en", 256, gl))
    res = pipe.run(_speech())
    assert res.telugu == "వరిలో నీరు {x}"
    assert "paddy" in res.translation and "{x}" in res.translation
    assert "XPH" not in res.translation
    assert any("dialect head not loaded" in w for w in res.warnings)
    assert {"vad", "asr", "mt"} <= set(res.timings_ms)


def test_pipeline_rejects_silence_and_empty_text_skips_mt() -> None:
    cfg = PipelineConfig()
    mt = EchoMT()
    pipe = TeluguSpeechTranslator(cfg, FakeASR([""]), SafeTranslator(mt, "en"))
    assert pipe.run(np.zeros(SR, np.float32)).warnings[0].startswith("input rejected")
    res = pipe.run(_speech())
    assert res.translation == "" and mt.calls == []
    assert any("empty output" in w for w in res.warnings)


def test_safe_translator_reports_dropped_placeholders() -> None:
    res = SafeTranslator(EchoMT(drop_sentinels=True), "en").translate("హలో <b>{name}</b>")
    assert res.warnings and "dropped" in res.warnings[0]
    assert res.text.endswith("<b> {name} </b>")


def test_dialect_head_shapes_and_mask() -> None:
    model = DialectHead(DialectHeadConfig(n_classes=4)).eval()
    wav = torch.randn(2, SR * 2)
    feats = model.features(wav)
    mask = torch.ones(2, feats.shape[-1], dtype=torch.bool)
    mask[1, feats.shape[-1] // 2 :] = False
    logits, emb = model(feats, mask)
    assert logits.shape == (2, 4) and emb.shape == (2, 192)
    assert model.num_parameters() < 1_000_000  # edge budget for the DID head


def test_dynamic_int8_shrinks_linear_model() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(512, 512), torch.nn.ReLU(), torch.nn.Linear(512, 8))
    q = quantize_linear_int8(model)
    assert model_size_mb(q) < 0.4 * model_size_mb(model)
    assert count_parameters(model) == 512 * 512 + 512 + 512 * 8 + 8
    x = torch.randn(4, 512)
    assert torch.allclose(model(x), q(x), atol=0.1)
    partial = quantize_linear_int8(model, exclude=["2"])
    assert isinstance(partial[2], torch.nn.Linear)


def test_decode_per_dialect_pilot_writes_subset_manifest(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    sf = pytest.importorskip("soundfile")
    import json

    import telugu_asr.asr.base as asr_base
    from telugu_asr.cli import main
    from telugu_asr.data.manifest import Utterance, read_manifest, write_manifest

    tone = (0.3 * np.sin(2 * np.pi * 200 * np.arange(SR) / SR)).astype(np.float32)
    utts = []
    for i in range(12):
        p = tmp_path / f"{i}.wav"
        sf.write(str(p), tone, SR)
        utts.append(Utterance(f"u{i}", str(p), "వరి", 1.0, f"s{i}", f"D{i % 3 + 1}"))
    write_manifest(utts, tmp_path / "m.jsonl")
    monkeypatch.setattr(asr_base, "build_asr", lambda cfg: FakeASR(["వరి"] * 64))
    out = tmp_path / "run" / "hyps.jsonl"
    assert main(["decode", "--manifest", str(tmp_path / "m.jsonl"), "--out", str(out), "--per-dialect", "2"]) == 0
    sub = read_manifest(out.with_name("manifest.jsonl"))
    assert len(sub) == 6 and sorted({u.dialect for u in sub}) == ["D1", "D2", "D3"]
    hyps = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert {h["id"] for h in hyps} == {u.id for u in sub}
