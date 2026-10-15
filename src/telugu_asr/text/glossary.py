"""Domain glossary: the extension point for specialised dictionaries (project requirement #6).

A glossary hit in the Telugu ASR output is swapped for a sentinel before MT and restored as the
target-language term afterwards, so the translation uses the domain term regardless of what the
MT model would have chosen.

Agglutination: Telugu attaches case markers and plural suffixes to the stem (వరి + లో -> వరిలో).
Matching therefore allows a known suffix after the last token of a term and keeps that suffix
attached to the sentinel (``XPH0Xలో``). Stem-changing sandhi (e.g. -డు/-ల alternations) is NOT
handled; whether IndicTrans2 translates ``<sentinel>+suffix`` correctly is an open measurement.

File format (TSV, UTF-8, ``#`` comments): ``source_te  target_en  target_hi  kind``
kind: ``term`` (use target), ``keep`` (copy source verbatim), ``entity`` (use target if given).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from telugu_asr.text.normalize import normalize_for_mt
from telugu_asr.text.placeholders import Protected

# Common Telugu inflectional endings, longest first. Extend per domain; this is not exhaustive.
DEFAULT_SUFFIXES: tuple[str, ...] = tuple(
    sorted(
        {
            "లలో",
            "లకు",
            "లను",
            "లతో",
            "లకి",
            "ల్లో",
            "లో",
            "కు",
            "కి",
            "ను",
            "ని",
            "తో",
            "లు",
            "ల",
            "పై",
            "గా",
            "యొక్క",
            "మీద",
            "నుంచి",
            "నుండి",
        },
        key=len,
        reverse=True,
    )
)


@dataclass(slots=True, frozen=True)
class GlossaryEntry:
    source: str
    targets: dict[str, str]
    kind: str = "term"

    def restore_value(self, target: str) -> str:
        if self.kind == "keep":
            return self.source
        value = self.targets.get(target, "")
        return value or self.source  # fall back to source rather than emitting nothing


@dataclass(slots=True)
class GlossaryHit:
    entry: GlossaryEntry
    surface: str
    suffix: str


@dataclass  # no slots: __post_init__ builds a lookup index
class Glossary:
    entries: list[GlossaryEntry] = field(default_factory=list)
    suffixes: tuple[str, ...] = DEFAULT_SUFFIXES

    def __post_init__(self) -> None:
        self._index: dict[tuple[str, ...], GlossaryEntry] = {}
        self._max_len = 0
        for e in self.entries:
            key = tuple(normalize_for_mt(e.source).split())
            if key:
                self._index[key] = e
                self._max_len = max(self._max_len, len(key))

    @classmethod
    def from_tsv(cls, path: str | Path) -> Glossary:
        entries: list[GlossaryEntry] = []
        with Path(path).open(encoding="utf-8", newline="") as fh:
            for lineno, row in enumerate(csv.reader(fh, delimiter="\t"), start=1):
                if not row or row[0].lstrip().startswith("#"):
                    continue
                if len(row) < 2:
                    raise ValueError(f"{path}:{lineno}: expected >=2 tab-separated columns")
                src = row[0].strip()
                en = row[1].strip() if len(row) > 1 else ""
                hi = row[2].strip() if len(row) > 2 else ""
                kind = (row[3].strip() if len(row) > 3 else "term") or "term"
                if kind not in {"term", "keep", "entity"}:
                    raise ValueError(f"{path}:{lineno}: unknown kind {kind!r}")
                if src:
                    entries.append(GlossaryEntry(src, {"en": en, "hi": hi}, kind))
        return cls(entries)

    def hotwords(self) -> list[str]:
        """Source terms for ASR contextual biasing / word boosting."""
        return sorted({e.source for e in self.entries})

    def _match_last(self, token: str, term_last: str) -> str | None:
        """Return the suffix if ``token`` == term_last + known suffix (or exact), else None."""
        if token == term_last:
            return ""
        if token.startswith(term_last):
            rest = token[len(term_last) :]
            if rest in self.suffixes:
                return rest
        return None

    def apply(self, text: str, target: str, prot: Protected | None = None) -> tuple[Protected, list[GlossaryHit]]:
        """Replace glossary terms with sentinels (longest match first). Returns protected text + hits."""
        prot = prot if prot is not None else Protected(text="")
        hits: list[GlossaryHit] = []
        tokens = text.split(" ") if text else []
        out: list[str] = []
        i = 0
        while i < len(tokens):
            matched = False
            for n in range(min(self._max_len, len(tokens) - i), 0, -1):
                window = tokens[i : i + n]
                for key, entry in self._candidates(n):
                    if tuple(window[:-1]) != key[:-1]:
                        continue
                    suffix = self._match_last(window[-1], key[-1])
                    if suffix is None:
                        continue
                    surface = " ".join(window)
                    sentinel = prot.add(
                        surface[: len(surface) - len(suffix)] if suffix else surface,
                        entry.restore_value(target),
                        kind=f"glossary:{entry.kind}",
                    )
                    out.append(sentinel + suffix)
                    hits.append(GlossaryHit(entry, surface, suffix))
                    i += n
                    matched = True
                    break
                if matched:
                    break
            if not matched:
                out.append(tokens[i])
                i += 1
        prot.text = " ".join(out)
        return prot, hits

    def _candidates(self, n: int) -> list[tuple[tuple[str, ...], GlossaryEntry]]:
        return [(k, e) for k, e in self._index.items() if len(k) == n]
