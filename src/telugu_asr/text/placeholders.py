"""Protect structural tokens through MT and restore them afterwards.

Protected by default: UI variables (``{var}``, ``{{var}}``, ``%s``, ``%(name)s``), markup tags
(``<b>``, ``</b>``, ``<br/>``), URLs and e-mail addresses. Glossary hits are protected through the
same mechanism with a *different* restore value (the target-language term).

Sentinel format: an all-caps Latin token ``XPH<n>X``. IndicTrans2 is trained on Telugu text with
embedded Latin spans and tends to copy such tokens verbatim; this is an assumption to measure,
not a guarantee, so ``restore`` reports every sentinel the model dropped or duplicated and never
silently loses protected content.

Note: IndicTransToolkit's IndicProcessor uses its own ``<ID{n}>`` placeholders for URLs/numbers;
our sentinel format is chosen not to collide with it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

SENTINEL_FMT = "XPH{n}X"
# Tolerant of spaces the model or detokenizer may insert, and of case changes.
_SENTINEL_RE = re.compile(r"X\s*P\s*H\s*(\d+)\s*X", flags=re.IGNORECASE)

DEFAULT_PATTERNS: tuple[str, ...] = (
    r"\{\{\s*[A-Za-z_][\w.]*\s*\}\}",  # {{var}}
    r"\{[A-Za-z_][\w.]*(?:![rsa])?(?::[^{}]*)?\}|\{\d*\}",  # {var}, {var:fmt}, {0}, {}
    r"%\([A-Za-z_]\w*\)[sdifr]",  # %(name)s
    r"%[sdif]",  # %s %d
    r"</?[A-Za-z][\w:-]*(?:\s+[^<>]*?)?/?>",  # <tag attr="x">, </tag>, <br/>
    r"https?://[^\s<>\"']+",  # URLs
    r"[\w.+-]+@[\w-]+\.[\w.-]+",  # e-mail
)
_DEFAULT_RE = re.compile("|".join(f"(?:{p})" for p in DEFAULT_PATTERNS))


@dataclass(slots=True)
class Placeholder:
    index: int
    original: str
    restore: str  # what to put back (== original for markup; target term for glossary hits)
    kind: str = "struct"

    @property
    def sentinel(self) -> str:
        return SENTINEL_FMT.format(n=self.index)


@dataclass(slots=True)
class Protected:
    text: str
    placeholders: list[Placeholder] = field(default_factory=list)

    def add(self, original: str, restore: str | None = None, kind: str = "struct") -> str:
        ph = Placeholder(len(self.placeholders), original, original if restore is None else restore, kind)
        self.placeholders.append(ph)
        return ph.sentinel


@dataclass(slots=True)
class RestoreReport:
    text: str
    missing: list[Placeholder] = field(default_factory=list)
    duplicated: list[Placeholder] = field(default_factory=list)
    unknown_indices: list[int] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.missing or self.duplicated or self.unknown_indices)


def protect(text: str, pattern: re.Pattern[str] = _DEFAULT_RE, base: Protected | None = None) -> Protected:
    """Replace structural tokens with sentinels. Idempotent on text without matches."""
    prot = base if base is not None else Protected(text="")
    if not text:
        prot.text = ""
        return prot

    def _sub(m: re.Match[str]) -> str:
        return prot.add(m.group(0))

    prot.text = pattern.sub(_sub, text)
    return prot


def restore(translated: str, prot: Protected, append_missing: bool = True) -> RestoreReport:
    """Put protected content back. Missing sentinels are appended (never dropped) and reported."""
    by_index = {ph.index: ph for ph in prot.placeholders}
    seen: dict[int, int] = {}
    unknown: list[int] = []

    def _sub(m: re.Match[str]) -> str:
        idx = int(m.group(1))
        ph = by_index.get(idx)
        if ph is None:
            unknown.append(idx)
            return ""  # hallucinated sentinel: drop it
        seen[idx] = seen.get(idx, 0) + 1
        return ph.restore

    out = _SENTINEL_RE.sub(_sub, translated or "")
    missing = [ph for ph in prot.placeholders if ph.index not in seen]
    duplicated = [by_index[i] for i, c in seen.items() if c > 1]
    if missing and append_missing:
        out = (out.rstrip() + " " + " ".join(ph.restore for ph in missing)).strip()
    out = re.sub(r"\s{2,}", " ", out).strip()
    return RestoreReport(out, missing, duplicated, unknown)
