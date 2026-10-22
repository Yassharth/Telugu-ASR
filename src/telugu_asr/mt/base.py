"""MT protocol plus the model-agnostic wrapper that handles protection, chunking and edge cases."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from telugu_asr.text.akshara import truncate_aksharas
from telugu_asr.text.chunking import TokenCounter, chunk_text, whitespace_token_count
from telugu_asr.text.glossary import Glossary
from telugu_asr.text.placeholders import Protected, protect, restore

log = logging.getLogger(__name__)


@runtime_checkable
class Translator(Protocol):
    """Raw sentence-level translator. Must return exactly one output per input."""

    def translate_batch(self, sentences: list[str]) -> list[str]: ...

    def count_tokens(self, text: str) -> int: ...


@dataclass(slots=True)
class SafeTranslation:
    text: str
    warnings: list[str] = field(default_factory=list)
    glossary_hits: int = 0


class SafeTranslator:
    """Wraps any ``Translator`` with:

    * empty / whitespace input -> empty output, no model call
    * structural-token + glossary protection with verified restoration
    * sentence chunking under the model's source token limit
    * output-count check (a mismatched batch raises instead of misaligning translations)
    """

    def __init__(self, inner: Translator, target: str, max_tokens: int = 256, glossary: Glossary | None = None) -> None:
        self.inner = inner
        self.target = target
        self.max_tokens = max_tokens
        self.glossary = glossary

    def _counter(self) -> TokenCounter:
        try:
            self.inner.count_tokens("ఇది")
            return self.inner.count_tokens
        except Exception:  # tokenizer unavailable -> conservative fallback
            return whitespace_token_count

    def translate(self, text: str) -> SafeTranslation:
        if text is None or not text.strip():
            return SafeTranslation("")
        prot: Protected = protect(text)
        hits = 0
        if self.glossary is not None:
            prot, glossary_hits = self.glossary.apply(prot.text, self.target, prot)
            hits = len(glossary_hits)
        count = self._counter()
        chunks = chunk_text(prot.text, self.max_tokens, count)
        warnings: list[str] = []
        for c in chunks:
            if count(c) > self.max_tokens:
                preview = truncate_aksharas(c, 40)  # never cut a Telugu cluster in half
                warnings.append(f"chunk exceeds {self.max_tokens} tokens and may be truncated: {preview}...")
        outputs = self.inner.translate_batch(chunks) if chunks else []
        if len(outputs) != len(chunks):
            raise RuntimeError(f"translator returned {len(outputs)} outputs for {len(chunks)} inputs")
        report = restore(" ".join(o.strip() for o in outputs), prot)
        if report.missing:
            warnings.append(
                "MT dropped protected spans (appended at end): " + ", ".join(p.original for p in report.missing)
            )
        if report.duplicated:
            warnings.append("MT duplicated protected spans: " + ", ".join(p.original for p in report.duplicated))
        if report.unknown_indices:
            warnings.append(f"MT emitted unknown sentinels {report.unknown_indices}; removed")
        for w in warnings:
            log.warning(w)
        return SafeTranslation(report.text, warnings, hits)
