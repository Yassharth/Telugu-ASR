"""PS-WER v0: phonetically-tolerant WER for Telugu (WP4 prototype).

Motivation: standard WER counts benign orthographic variants (anusvara vs homorganic nasal,
arasunna, archaic ఱ) as full errors, which can masquerade as dialect disparity.

v0 scope (deliberately narrow, every rule listed here):
1. Lexicon mode: if a word -> phone-string lexicon is given (RESPIN ships a dialect-aware lexicon
   with 48 phones), two words with identical phone strings match at cost 0.
2. Grapheme folding fallback (rules below) - two words with identical folded keys match at cost 0.
3. Optional ``soft`` substitution: cost = normalized edit distance between phonetic keys.
   OFF by default: in fine-tuned Telugu Whisper, 72% of WER came from character-level slips
   inside known words (arXiv:2606.09535). Those are real errors; soft costs would hide them.

Vowel length is phonemic in Telugu and is NOT folded. The "semantic" half of the external PS-WER
proposal is not implemented. Validate every rule with the ~100-example human rating study before
reporting PS-WER in a paper.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from telugu_asr.eval.metrics import EditCounts, align_counts
from telugu_asr.text.normalize import normalize_for_scoring
from telugu_asr.text.orthography import ANUSVARA, ARASUNNA, NUKTA, RA, RRA
from telugu_asr.text.orthography import HOMORGANIC_RE as _HOMORGANIC_RE  # shared with MT canonicalisation

__all__ = ["PSWER", "FoldRules", "fold_word", "load_lexicon"]


@dataclass(slots=True)
class FoldRules:
    anusvara: bool = True
    arasunna: bool = True
    archaic_ra: bool = True
    nukta: bool = True


def fold_word(word: str, rules: FoldRules = FoldRules()) -> str:  # noqa: B008 - frozen defaults
    w = word
    if rules.anusvara:
        w = _HOMORGANIC_RE.sub(ANUSVARA, w)
    if rules.arasunna:
        w = w.replace(ARASUNNA, "")
    if rules.archaic_ra:
        w = w.replace(RRA, RA)
    if rules.nukta:
        w = w.replace(NUKTA, "")
    return w


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a or not b:
        return max(len(a), len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@dataclass(slots=True)
class PSWER:
    rules: FoldRules = field(default_factory=FoldRules)
    lexicon: dict[str, str] = field(default_factory=dict)
    soft: bool = False

    @classmethod
    def from_config(cls, cfg: dict[str, object]) -> PSWER:
        rules = FoldRules(
            anusvara=bool(cfg.get("fold_anusvara", True)),
            arasunna=bool(cfg.get("fold_arasunna", True)),
            archaic_ra=bool(cfg.get("fold_archaic_ra", True)),
        )
        lex_path = cfg.get("lexicon_path")
        lexicon = load_lexicon(str(lex_path)) if lex_path else {}
        return cls(rules, lexicon, bool(cfg.get("soft_substitution", False)))

    def key(self, word: str) -> str:
        if word in self.lexicon:
            return "/" + self.lexicon[word]  # prefix keeps phone keys distinct from grapheme keys
        return fold_word(word, self.rules)

    def sub_cost(self, a: str, b: str) -> float:
        if a == b:
            return 0.0
        ka, kb = self.key(a), self.key(b)
        if ka == kb:
            return 0.0
        if not self.soft:
            return 1.0
        return min(1.0, _levenshtein(ka, kb) / max(len(ka), len(kb), 1))

    def counts(self, ref: str, hyp: str) -> EditCounts:
        return align_counts(normalize_for_scoring(ref).split(), normalize_for_scoring(hyp).split(), self.sub_cost)


def load_lexicon(path: str | Path) -> dict[str, str]:
    """TSV/space-separated ``word<TAB>p h o n e s``. First pronunciation wins."""
    lex: dict[str, str] = {}
    with Path(path).open(encoding="utf-8") as fh:
        for row in csv.reader(fh, delimiter="\t"):
            if not row or row[0].startswith("#"):
                continue
            if len(row) == 1:
                word, _, phones = row[0].partition(" ")
            else:
                word, phones = row[0], row[1]
            word = normalize_for_scoring(word)
            if word and word not in lex:
                lex[word] = " ".join(phones.split())
    return lex
