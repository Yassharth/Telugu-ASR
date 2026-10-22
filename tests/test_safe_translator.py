"""SafeTranslator.translate_many batching and the benchmark helper (no models)."""

from __future__ import annotations

import pytest

from telugu_asr.mt.base import SafeTranslator
from telugu_asr.mt.bench import bench, peak_rss_mb
from telugu_asr.text.glossary import Glossary, GlossaryEntry


class EchoMT:
    """Keeps sentinels, prefixes 'EN:' and records every batch."""

    def __init__(self, drop: str | None = None) -> None:
        self.calls: list[list[str]] = []
        self.drop = drop

    def translate_batch(self, sentences: list[str]) -> list[str]:
        self.calls.append(list(sentences))
        return ["EN: " + " ".join(w for w in s.split() if w != self.drop) for s in sentences]

    def count_tokens(self, text: str) -> int:
        return len(text.split())


def test_translate_many_uses_one_batch_and_keeps_alignment() -> None:
    mt = EchoMT()
    safe = SafeTranslator(mt, "en", max_tokens=3)
    res = safe.translate_many(["ఒకటి రెండు మూడు నాలుగు", "", "{name} గారు", "   "])
    assert len(mt.calls) == 1 and mt.calls[0] == ["ఒకటి రెండు మూడు", "నాలుగు", "XPH0X గారు"]
    assert [r.text for r in res] == ["EN: ఒకటి రెండు మూడు EN: నాలుగు", "", "EN: {name} గారు", ""]
    assert res[2].raw == "EN: XPH0X గారు" and res[2].sentinels_ok
    assert safe.translate_many([]) == []


def test_translate_matches_translate_many() -> None:
    safe = SafeTranslator(
        EchoMT(), "en", glossary=Glossary([GlossaryEntry("వరి", {"en": "paddy"})], suffix_mode="separate")
    )
    one = safe.translate("వరిలో పురుగులు")
    many = safe.translate_many(["వరిలో పురుగులు"])[0]
    assert one.text == many.text == "EN: paddy లో పురుగులు" and one.glossary_hits == 1


def test_dropped_sentinel_is_reported() -> None:
    safe = SafeTranslator(EchoMT(drop="XPH0X"), "en", glossary=Glossary([GlossaryEntry("వరి", {"en": "paddy"})]))
    res = safe.translate("వరి పంట")
    assert not res.sentinels_ok and res.text.endswith("paddy") and any("dropped" in w for w in res.warnings)


def test_bench_reports_latency() -> None:
    res = bench(lambda b: [s.upper() for s in b], ["a", "b", "c", "", "d"], batch_size=2, warmup=1)
    assert res.n_sentences == 4 and res.batch_size == 2
    assert res.p50_ms >= 0 and res.p90_ms >= res.p50_ms and res.sentences_per_s > 0
    assert "platform" in res.to_dict()
    with pytest.raises(ValueError):
        bench(lambda b: b, ["", " "])
    with pytest.raises(RuntimeError):
        bench(lambda b: b[:-1], ["a", "b"], batch_size=2, warmup=0)
    rss = peak_rss_mb()
    assert rss is None or rss > 0
