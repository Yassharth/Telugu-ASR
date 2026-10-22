"""Tokenizer diagnostics for agglutinative input (experiment E1).

Measures what the MT encoder actually receives, per group (RESPIN dialect D1-D4, or benchmark).
Feed it *processed* text: IndicTrans2's IndicProcessor transliterates Telugu to Devanagari before
SentencePiece, so statistics on Telugu script would describe a tokenizer the model never runs.
The suffix list must be in the same script (``text.orthography.to_devanagari``).

Per group (rates are shares, 0-1):

* ``fertility``            pieces per Indic word (Latin, digits, punctuation and sentinels excluded)
* ``fertility_all``        pieces per word over every word
* ``fertility_p90``        90th percentile of pieces per Indic word
* ``ge4_rate``             Indic words split into >= 4 pieces
* ``single_akshara_rate``  pieces that are exactly one akshara (orthographic syllable)
* ``bare_space_rate``      pieces that are a lone ``▁`` (a word start the vocabulary cannot merge)
* ``mid_akshara_rate``     internal piece boundaries that fall inside an akshara (vowel sign,
                           virama or conjunct partner split from its consonant)
* ``unk_rate``             pieces outside the model vocabulary (needs ``is_unknown``)
* ``suffix_alignment``     suffixed words with a piece boundary exactly at stem|suffix
* ``stem_inconsistency``   stems seen in >= 2 surface forms whose stem pieces differ across forms
                           (e.g. वरि | लो but व | रिलो): the same morpheme reaching the encoder as
                           different units

Suffix detection is a known-suffix list (longest match, stem >= ``stem_min_aksharas`` aksharas,
split on an akshara boundary). It is a proxy, not a morphological analyser: stems that happen to end
in a suffix string are mis-split, and unlisted suffixes are invisible.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from telugu_asr.text.akshara import SPM_SPACE, akshara_offsets, count_aksharas, is_single_akshara

Tokenize = Callable[[str], list[str]]

_INDIC_FIRST, _INDIC_END = 0x0900, 0x0D80


def is_indic_word(word: str) -> bool:
    return any(_INDIC_FIRST <= ord(c) < _INDIC_END for c in word)


def words_from_pieces(pieces: list[str]) -> list[list[str]]:
    """Group SentencePiece pieces into words: a piece starting with ``▁`` opens a new word."""
    words: list[list[str]] = []
    for p in pieces:
        if not p:
            continue
        if p.startswith(SPM_SPACE) or not words:
            words.append([p])
        else:
            words[-1].append(p)
    return words


def split_suffix(surface: str, suffixes: tuple[str, ...], stem_min_aksharas: int = 2) -> tuple[str, str] | None:
    """(stem, suffix) for the longest listed suffix that leaves a long-enough stem on an akshara
    boundary, else None. ``suffixes`` must be sorted longest first."""
    if not suffixes:
        return None
    valid = akshara_offsets(surface)
    for suf in suffixes:
        if len(suf) < len(surface) and surface.endswith(suf):
            cut = len(surface) - len(suf)
            if cut in valid and count_aksharas(surface[:cut]) >= stem_min_aksharas:
                return surface[:cut], suf
    return None


def stem_signature(word_pieces: tuple[str, ...], stem_len: int) -> tuple[tuple[str, ...], bool]:
    """(pieces covering the stem, aligned?). A piece that crosses the stem|suffix boundary is kept
    and marked with a trailing ``"<cross>"`` so a crossing split never equals an aligned one."""
    sig: list[str] = []
    pos = 0
    for p in word_pieces:
        if pos >= stem_len:
            break
        sig.append(p)
        pos += len(p.replace(SPM_SPACE, ""))
    aligned = pos == stem_len
    if not aligned:
        sig.append("<cross>")
    return tuple(sig), aligned


@dataclass(slots=True)
class _Acc:
    sentences: int = 0
    words: int = 0
    pieces: int = 0
    indic_words: int = 0
    indic_pieces: int = 0
    ge4: int = 0
    single_akshara: int = 0
    bare_space: int = 0
    internal: int = 0
    mid_akshara: int = 0
    unk: int = 0
    suffixed: int = 0
    aligned: int = 0
    per_word: Counter[int] = field(default_factory=Counter)
    segmentation: dict[str, tuple[str, ...]] = field(default_factory=dict)  # Indic word -> pieces
    stem_forms: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))

    def add_sentence(
        self,
        pieces: list[str],
        is_unknown: Callable[[str], bool] | None,
        suffixes: tuple[str, ...],
        stem_min_aksharas: int,
    ) -> None:
        self.sentences += 1
        for wp in words_from_pieces(pieces):
            self.words += 1
            self.pieces += len(wp)
            surface = "".join(wp).replace(SPM_SPACE, "")
            if is_unknown is not None:
                self.unk += sum(1 for p in wp if is_unknown(p))
            if not is_indic_word(surface):
                continue
            self.indic_words += 1
            self.indic_pieces += len(wp)
            self.per_word[len(wp)] += 1
            self.ge4 += len(wp) >= 4
            for p in wp:
                if p == SPM_SPACE:
                    self.bare_space += 1
                elif is_single_akshara(p):
                    self.single_akshara += 1
            bodies = [b for b in (p.replace(SPM_SPACE, "") for p in wp) if b]
            if len(bodies) > 1:
                valid = akshara_offsets(surface)
                pos = 0
                for b in bodies[:-1]:
                    pos += len(b)
                    self.internal += 1
                    self.mid_akshara += pos not in valid
            self.segmentation.setdefault(surface, tuple(wp))
            split = split_suffix(surface, suffixes, stem_min_aksharas)
            if split is not None:
                stem, _ = split
                self.suffixed += 1
                self.aligned += stem_signature(tuple(wp), len(stem))[1]
                self.stem_forms[stem].add(surface)

    def merge(self, other: _Acc) -> None:
        for name in (
            "sentences",
            "words",
            "pieces",
            "indic_words",
            "indic_pieces",
            "ge4",
            "single_akshara",
            "bare_space",
            "internal",
            "mid_akshara",
            "unk",
            "suffixed",
            "aligned",
        ):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        self.per_word.update(other.per_word)
        for w, seg in other.segmentation.items():
            self.segmentation.setdefault(w, seg)
        for stem, forms in other.stem_forms.items():
            self.stem_forms[stem] |= forms

    def stem_consistency(self) -> tuple[int, int]:
        """(stems seen in >= 2 forms incl. the bare stem when it occurs, of which inconsistent)."""
        multi = inconsistent = 0
        for stem, forms in self.stem_forms.items():
            all_forms = set(forms)
            if stem in self.segmentation:
                all_forms.add(stem)
            if len(all_forms) < 2:
                continue
            multi += 1
            sigs = {stem_signature(self.segmentation[f], len(stem))[0] for f in all_forms}
            inconsistent += len(sigs) > 1
        return multi, inconsistent

    def summary(self) -> dict[str, Any]:
        def rate(a: int, b: int) -> float:
            return a / b if b else 0.0

        multi, inconsistent = self.stem_consistency()
        return {
            "sentences": self.sentences,
            "words": self.words,
            "indic_words": self.indic_words,
            "indic_types": len(self.segmentation),
            "pieces": self.pieces,
            "fertility": rate(self.indic_pieces, self.indic_words),
            "fertility_all": rate(self.pieces, self.words),
            "fertility_p90": _percentile(self.per_word, 0.9),
            "ge4_rate": rate(self.ge4, self.indic_words),
            "single_akshara_rate": rate(self.single_akshara, self.indic_pieces),
            "bare_space_rate": rate(self.bare_space, self.indic_pieces),
            "mid_akshara_rate": rate(self.mid_akshara, self.internal),
            "unk_rate": rate(self.unk, self.pieces),
            "suffixed_words": self.suffixed,
            "suffix_alignment": rate(self.aligned, self.suffixed),
            "stems_multi_form": multi,
            "stem_inconsistency": rate(inconsistent, multi),
        }


def _percentile(hist: Counter[int], q: float) -> float:
    total = sum(hist.values())
    if not total:
        return 0.0
    target = q * total
    run = 0
    for k in sorted(hist):
        run += hist[k]
        if run >= target:
            return float(k)
    return float(max(hist))  # pragma: no cover


def tokenizer_stats(
    texts_by_group: Mapping[str, Iterable[str]],
    tokenize: Tokenize,
    is_unknown: Callable[[str], bool] | None = None,
    suffixes: Iterable[str] = (),
    stem_min_aksharas: int = 2,
    reference_group: str | None = None,
) -> dict[str, Any]:
    """E1 report: per-group and overall metrics plus fertility relative to ``reference_group``.

    ``tokenize`` maps one processed sentence (no language tags) to SentencePiece pieces.
    """
    sufs = tuple(sorted({s for s in suffixes if s}, key=len, reverse=True))
    accs: dict[str, _Acc] = {}
    for group, texts in texts_by_group.items():
        acc = _Acc()
        for text in texts:
            if text and text.strip():
                acc.add_sentence(tokenize(text), is_unknown, sufs, stem_min_aksharas)
        accs[str(group)] = acc
    overall = _Acc()
    for acc in accs.values():
        overall.merge(acc)
    groups = {g: a.summary() for g, a in sorted(accs.items())}
    report: dict[str, Any] = {"groups": groups, "overall": overall.summary(), "suffixes": len(sufs)}
    ref = reference_group if reference_group in groups else None
    report["reference_group"] = ref
    if ref is not None and groups[ref]["fertility"] > 0:
        base = groups[ref]["fertility"]
        rel = {g: s["fertility"] / base for g, s in groups.items()}
        report["fertility_rel"] = rel
        report["max_fertility_rel"] = max(rel.values())
    return report


def to_markdown(report: dict[str, Any], title: str = "Tokenizer diagnostics (E1)") -> str:
    cols = [
        ("fertility", "pieces/word", "{:.2f}"),
        ("fertility_p90", "p90", "{:.0f}"),
        ("ge4_rate", "≥4 pieces", "{:.1%}"),
        ("single_akshara_rate", "1-akshara pieces", "{:.1%}"),
        ("bare_space_rate", "lone ▁", "{:.1%}"),
        ("mid_akshara_rate", "mid-akshara cuts", "{:.1%}"),
        ("unk_rate", "unk", "{:.2%}"),
        ("suffix_alignment", "suffix aligned", "{:.1%}"),
        ("stem_inconsistency", "stem inconsistent", "{:.1%}"),
    ]
    meta = report.get("meta", {})
    lines = [f"# {title}\n"]
    for k, v in meta.items():
        lines.append(f"- {k}: `{v}`")
    if meta:
        lines.append("")
    lines.append("| group | words | " + " | ".join(c[1] for c in cols) + " |")
    lines.append("|---|---|" + "---|" * len(cols))
    rows = [*report["groups"].items(), ("ALL", report["overall"])]
    for g, s in rows:
        vals = " | ".join(fmt.format(s[key]) for key, _, fmt in cols)
        lines.append(f"| {g} | {s['indic_words']:,} | {vals} |")
    if "fertility_rel" in report:
        rel = ", ".join(f"{g} {v:.3f}" for g, v in report["fertility_rel"].items())
        lines.append(f"\nFertility relative to {report['reference_group']}: {rel}.")
    lines.append(
        "\nRates are shares of Indic words, pieces or internal boundaries (see `eval/tokstats.py`). "
        "Suffix metrics use a known-suffix list, a proxy rather than a morphological analysis."
    )
    return "\n".join(lines) + "\n"
