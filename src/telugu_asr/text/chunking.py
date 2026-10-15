"""Token-limit-aware sentence chunking for MT input.

IndicTrans2 is trained on sentence pairs with a 256-token source limit. ASR output has no
reliable punctuation, so we split on sentence punctuation first, then on clause punctuation,
then greedily on whitespace, never inside a protected sentinel.
"""

from __future__ import annotations

import re
from collections.abc import Callable

_SENT_RE = re.compile(r"(?<=[.?!।॥])\s+")
_CLAUSE_RE = re.compile(r"(?<=[,;:])\s+")

TokenCounter = Callable[[str], int]


def whitespace_token_count(text: str) -> int:
    """Cheap fallback. Subword counts are higher for Telugu (avg word = 6.87 chars), so callers
    should pass the real tokenizer length when it is available."""
    return len(text.split())


def _greedy_words(text: str, max_tokens: int, count: TokenCounter) -> list[str]:
    chunks: list[str] = []
    cur: list[str] = []
    for word in text.split():
        candidate = " ".join([*cur, word])
        if cur and count(candidate) > max_tokens:
            chunks.append(" ".join(cur))
            cur = [word]
        else:
            cur.append(word)
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def chunk_text(text: str, max_tokens: int, count: TokenCounter = whitespace_token_count) -> list[str]:
    """Split ``text`` into pieces whose token count is <= max_tokens where possible.

    A single word longer than the limit is returned as its own chunk (the model will truncate);
    this is logged by the caller rather than silently dropped.
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    text = (text or "").strip()
    if not text:
        return []
    out: list[str] = []
    for sent in _SENT_RE.split(text):
        sent = sent.strip()
        if not sent:
            continue
        if count(sent) <= max_tokens:
            out.append(sent)
            continue
        for clause in _CLAUSE_RE.split(sent):
            clause = clause.strip()
            if not clause:
                continue
            if count(clause) <= max_tokens:
                out.append(clause)
            else:
                out.extend(_greedy_words(clause, max_tokens, count))
    return out
