"""Domain glossary: the extension point for specialised dictionaries (project requirement #6).

A glossary hit in the Telugu ASR output is swapped for a sentinel before MT and restored as the
target-language term afterwards, so the translation uses the domain term regardless of what the
MT model would have chosen.

Agglutination: Telugu attaches case markers and plural suffixes to the stem (వరి + లో -> వరిలో).
A term matches when the last word is ``stem + known suffix`` (or the bare stem). What happens to
the suffix is the ``suffix_mode`` research variable (experiment E2):

* ``attach``   - ``XPH0Xలో``: suffix stays glued to the sentinel (the original behaviour, default)
* ``separate`` - ``XPH0X లో``: suffix stays visible to the encoder as its own word
* ``swallow``  - ``XPH0X``: the sentinel covers stem + suffix; case information is lost (ablation)

``attach`` and ``separate`` both keep the case marker visible; they differ in whether the encoder
sees it word-internally (as in training text) or as a free word. E2 decides between them with
pre-registered criteria (``configs/mt_experiments.yaml``); the default does not change before that.

Stem alternations before suffixes (sandhi / oblique stems) are matched through stem variants:
explicit ones from the TSV's fifth column, plus a few regular classes generated automatically
(``auto_variants``, see ``stem_variants``). Irregular obliques (ఇల్లు -> ఇంటి) need explicit
variants. Matching is insensitive to anusvara vs homorganic nasal spelling (సంబంధం == సమ్బంధం),
to ZWJ/ZWNJ (ట్రాక్టర్‌తో == ట్రాక్టర్తో) and to punctuation stuck to the first/last word of a term
(``"వరిలో,"``); punctuation is kept.

File format (TSV, UTF-8, ``#`` comments): ``source_te  target_en  target_hi  kind  [variants]``
kind: ``term`` (use target), ``keep`` (copy source verbatim), ``entity`` (use target if given).
variants: optional ``|``-separated stems for the last word, e.g. ``ఇంటి|ఇళ్ళ`` for ``ఇల్లు``.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, cast

from telugu_asr.text.normalize import normalize_for_mt
from telugu_asr.text.orthography import AA_SIGN, ANUSVARA, DA, U_SIGN, canonicalize_nasals, is_telugu
from telugu_asr.text.placeholders import Protected

SuffixMode = Literal["attach", "separate", "swallow"]
SUFFIX_MODES: tuple[str, ...] = ("attach", "separate", "swallow")


class GlossaryOptions(Protocol):
    """The ``text`` section of the pipeline config (structural, so ``text`` never imports config)."""

    glossary_path: str | None
    glossary_suffix_mode: str
    glossary_auto_variants: bool
    glossary_inflect_plural: bool


# Common Telugu inflectional endings, longest first. Extend per domain; this is not exhaustive.
DEFAULT_SUFFIXES: tuple[str, ...] = tuple(
    sorted(
        {
            "లలో",
            "లకు",
            "లను",
            "లతో",
            "లకి",
            "లకే",
            "లలోని",
            "లలోకి",
            "ల్లో",
            "లో",
            "లోని",
            "లోకి",
            "లోనే",
            "లోనూ",
            "కు",
            "కి",
            "కే",
            "ను",
            "ని",
            "తో",
            "తోనే",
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

# Suffixes that mark plural number (used by ``GlossaryHit.plural`` and the optional English
# pluraliser). "లో" starts with ల but is the locative, not a plural.
PLURAL_SUFFIXES: frozenset[str] = frozenset({"లు", "ల", "లలో", "లకు", "లకి", "లను", "లతో", "లకే", "లలోని", "లలోకి", "ల్లో"})
_DATIVE: frozenset[str] = frozenset({"కి", "కు", "కే"})
_OBLIQUE_MASC: frozenset[str] = frozenset({"", "కి", "కు", "కే", "తో", "తోనే", "ని"})

Allowed = frozenset[str] | None  # None = any known suffix (or none)

# Punctuation that may be stuck to the first / last word of a term. Kept in the output.
_LEAD_PUNCT = "\"'“‘([{«"
_TRAIL_PUNCT = "\"'”’)]}».,;:!?…"


def _is_consonant(ch: str) -> bool:
    return "క" <= ch <= "హ" or "ౘ" <= ch <= "౟"


def stem_variants(word: str) -> list[tuple[str, Allowed]]:
    """Regular oblique / plural stems of a Telugu noun and the suffixes each may take.

    Rules (each needs native-speaker review before a reported result depends on it):

    * -ం neuter nouns (పొలం, విత్తనం; consonant + inherent a + anusvara):
      formal -ము (పొలము, పొలములో); plural stem -ా + ల-suffixes (పొలాలు, పొలాల్లో);
      dative oblique -ాని + కి/కు (పొలానికి); accusative -ాన్ని (పొలాన్ని).
    * -డు masculine nouns (స్నేహితుడు): obliques -ని / -డి (స్నేహితునికి, స్నేహితుడితో) and
      plural stem without -డు (స్నేహితులు).
    """
    out: list[tuple[str, Allowed]] = []
    if len(word) >= 3 and word.endswith(ANUSVARA) and _is_consonant(word[-2]):
        stem = word[:-1]
        out += [
            (stem + "ము", None),
            (stem + AA_SIGN, PLURAL_SUFFIXES),
            (stem + AA_SIGN + "ని", _DATIVE),
            (stem + AA_SIGN + "న్ని", frozenset({""})),
        ]
    if len(word) >= 4 and word.endswith(DA + U_SIGN):
        stem = word[:-2]
        out += [(stem + "ని", _OBLIQUE_MASC), (stem + "డి", _OBLIQUE_MASC), (stem, PLURAL_SUFFIXES)]
    return out


_PLURAL_ES = ("s", "x", "z", "ch", "sh")


def english_plural(phrase: str) -> str:
    """Pluralise the last word of an English term with regular rules (opt-in; irregulars ignored)."""
    words = phrase.split(" ")
    if not words or not words[-1]:
        return phrase
    w = words[-1]
    if w.lower().endswith(_PLURAL_ES):
        w += "es"
    elif len(w) > 1 and w[-1].lower() == "y" and w[-2].lower() not in "aeiou":
        w = w[:-1] + "ies"
    else:
        w += "s"
    return " ".join([*words[:-1], w])


@dataclass(slots=True, frozen=True)
class GlossaryEntry:
    source: str
    targets: dict[str, str]
    kind: str = "term"
    variants: tuple[str, ...] = ()  # explicit stems for the last word (irregular obliques)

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
    mode: str = "attach"

    @property
    def plural(self) -> bool:
        return self.suffix in PLURAL_SUFFIXES


@dataclass(slots=True, frozen=True)
class _Candidate:
    words: tuple[str, ...]  # canonical prefix words + canonical last-word stem
    allowed: Allowed
    entry: GlossaryEntry
    explicit: bool  # base form or TSV variant (wins over generated variants)


_ZERO_WIDTH = str.maketrans("", "", "\u200c\u200d")


def _key(token: str) -> str:
    """Matching key: nasal spelling canonicalised, ZWJ/ZWNJ removed (ట్రాక్టర్‌తో == ట్రాక్టర్తో)."""
    return canonicalize_nasals(token).translate(_ZERO_WIDTH)


def _canon(text: str) -> str:
    return _key(normalize_for_mt(text))


def _split_lead(token: str) -> tuple[str, str]:
    core = token.lstrip(_LEAD_PUNCT)
    return token[: len(token) - len(core)], core


def _split_trail(token: str) -> tuple[str, str]:
    core = token.rstrip(_TRAIL_PUNCT)
    return core, token[len(core) :]


@dataclass  # no slots: __post_init__ builds a lookup index
class Glossary:
    entries: list[GlossaryEntry] = field(default_factory=list)
    suffixes: tuple[str, ...] = DEFAULT_SUFFIXES
    suffix_mode: SuffixMode = "attach"
    auto_variants: bool = True
    inflect_plural: bool = False  # English targets only: farmer + -లు -> "farmers"

    def __post_init__(self) -> None:
        if self.suffix_mode not in SUFFIX_MODES:
            raise ValueError(f"suffix_mode must be one of {SUFFIX_MODES}, got {self.suffix_mode!r}")
        self.suffixes = tuple(sorted(set(self.suffixes), key=len, reverse=True))
        self._suffix_set = frozenset(self.suffixes)
        # (n_words, prefix words, first char of last stem) -> candidates
        self._index: dict[tuple[int, tuple[str, ...], str], list[_Candidate]] = defaultdict(list)
        self._max_len = 0
        seen: set[tuple[str, ...]] = set()
        for e in self.entries:
            words = tuple(_canon(e.source).split())
            if not words:
                continue
            stems: list[tuple[str, Allowed, bool]] = [(words[-1], None, True)]
            stems += [(_canon(v), None, True) for v in e.variants if _canon(v)]
            if self.auto_variants and is_telugu(words[-1][-1]):
                stems += [(_canon(s), allowed, False) for s, allowed in stem_variants(words[-1])]
            for stem, allowed, explicit in stems:
                key = (*words[:-1], stem)
                if key in seen and not explicit:
                    continue  # generated variants never override an existing form
                bucket = self._index[(len(key), key[:-1], stem[:1])]
                bucket[:] = [c for c in bucket if c.words != key]  # a later explicit form replaces earlier ones
                bucket.append(_Candidate(key, allowed, e, explicit))
                seen.add(key)
                self._max_len = max(self._max_len, len(key))
        for bucket in self._index.values():  # longest stem first: పొలాని+కి beats పొలా+(నికి)
            bucket.sort(key=lambda c: len(c.words[-1]), reverse=True)

    @classmethod
    def from_config(cls, opts: GlossaryOptions, path: str | Path | None = None) -> Glossary:
        """Build from ``cfg.text``; ``path`` overrides ``glossary_path`` (e.g. probe glossaries)."""
        src = path or opts.glossary_path
        if not src:
            raise ValueError("no glossary path: set text.glossary_path or pass path")
        return cls.from_tsv(
            src,
            cast(SuffixMode, opts.glossary_suffix_mode),
            opts.glossary_auto_variants,
            opts.glossary_inflect_plural,
        )

    @classmethod
    def from_tsv(
        cls,
        path: str | Path,
        suffix_mode: SuffixMode = "attach",
        auto_variants: bool = True,
        inflect_plural: bool = False,
    ) -> Glossary:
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
                variants = tuple(v.strip() for v in row[4].split("|") if v.strip()) if len(row) > 4 else ()
                if src:
                    entries.append(GlossaryEntry(src, {"en": en, "hi": hi}, kind, variants))
        return cls(entries, suffix_mode=suffix_mode, auto_variants=auto_variants, inflect_plural=inflect_plural)

    def hotwords(self) -> list[str]:
        """Source terms for ASR contextual biasing / word boosting."""
        return sorted({e.source for e in self.entries})

    def _match_last(self, token: str, cand: _Candidate) -> str | None:
        """Suffix if ``token`` is the candidate's stem + an allowed suffix (or the bare stem), else None."""
        canon = _key(token)
        stem = cand.words[-1]
        if not canon.startswith(stem):
            return None
        rest = canon[len(stem) :]
        if rest and rest not in self._suffix_set:
            return None
        if cand.allowed is not None and rest not in cand.allowed:
            return None
        return rest

    def _restore_value(self, hit: GlossaryHit, target: str) -> str:
        value = hit.entry.restore_value(target)
        if self.inflect_plural and target == "en" and hit.entry.kind == "term" and hit.plural:
            return english_plural(value)
        return value

    def _match_window(self, window: list[str]) -> tuple[str, str, str, str, _Candidate] | None:
        """(lead punct, matched core surface, suffix, trail punct, candidate) for a token window."""
        lead, first = _split_lead(window[0])
        cores = [first, *window[1:]]
        last, trail = _split_trail(cores[-1])
        cores[-1] = last
        if not all(cores):
            return None
        prefix = tuple(_key(w) for w in cores[:-1])
        key_last = _key(last)
        for cand in self._index.get((len(cores), prefix, key_last[:1]), ()):
            suffix = self._match_last(last, cand)
            if suffix is not None:
                return lead, " ".join(cores), suffix, trail, cand
        return None

    def apply(self, text: str, target: str, prot: Protected | None = None) -> tuple[Protected, list[GlossaryHit]]:
        """Replace glossary terms with sentinels (longest match first). Returns protected text + hits."""
        prot = prot if prot is not None else Protected(text="")
        hits: list[GlossaryHit] = []
        tokens = text.split(" ") if text else []
        out: list[str] = []
        i = 0
        while i < len(tokens):
            match = None
            width = 1
            for width in range(min(self._max_len, len(tokens) - i), 0, -1):
                match = self._match_window(tokens[i : i + width])
                if match is not None:
                    break
            if match is None:
                out.append(tokens[i])
                i += 1
                continue
            lead, surface, suffix, trail, cand = match
            hit = GlossaryHit(cand.entry, surface, suffix, self.suffix_mode)
            # The suffix was found on the nasal-canonical form; emit it in that spelling (the same
            # morpheme). The stem surface is only used to report a dropped span.
            stem_surface = surface[: -len(suffix)] if suffix and surface.endswith(suffix) else surface
            covered = surface if self.suffix_mode == "swallow" else stem_surface
            sentinel = prot.add(covered, self._restore_value(hit, target), kind=f"glossary:{cand.entry.kind}")
            if self.suffix_mode == "attach":
                out.append(lead + sentinel + suffix + trail)
            elif self.suffix_mode == "separate" and suffix:
                out.extend([lead + sentinel, suffix + trail])
            else:
                out.append(lead + sentinel + trail)
            hits.append(hit)
            i += width
        prot.text = " ".join(out)
        return prot, hits
