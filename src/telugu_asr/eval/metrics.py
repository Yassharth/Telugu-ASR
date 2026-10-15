"""Error counting that aggregates correctly.

WER is reported corpus-level (sum of edits / sum of reference words), never as a mean of
per-utterance WERs, which over-weights short utterances. Counts are kept per utterance so the
bootstrap in ``fairness`` can resample them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from telugu_asr.text.codeswitch import latin_words
from telugu_asr.text.normalize import normalize_for_scoring


@dataclass(slots=True, frozen=True)
class EditCounts:
    sub: float
    dele: float
    ins: float
    ref_len: int

    @property
    def errors(self) -> float:
        return self.sub + self.dele + self.ins

    def __add__(self, other: EditCounts) -> EditCounts:
        return EditCounts(
            self.sub + other.sub, self.dele + other.dele, self.ins + other.ins, self.ref_len + other.ref_len
        )

    @property
    def rate(self) -> float:
        """Error rate in %. Empty reference with insertions -> inf is avoided: returns 100*ins."""
        if self.ref_len == 0:
            return 100.0 * self.errors if self.errors else 0.0
        return 100.0 * self.errors / self.ref_len


ZERO = EditCounts(0.0, 0.0, 0.0, 0)

SubCost = Callable[[str, str], float]


def _unit_cost(a: str, b: str) -> float:
    return 0.0 if a == b else 1.0


def align_counts(ref: Sequence[str], hyp: Sequence[str], sub_cost: SubCost = _unit_cost) -> EditCounts:
    """Weighted Levenshtein with backtrace; ins/del cost 1, substitution cost in [0, 1]."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return EditCounts(0.0, 0.0, float(m), 0)
    if m == 0:
        return EditCounts(0.0, float(n), 0.0, n)
    # dp[i][j] = (cost, sub, del, ins)
    prev = [(float(j), 0.0, 0.0, float(j)) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [(float(i), 0.0, float(i), 0.0)] + [(0.0, 0.0, 0.0, 0.0)] * m
        r = ref[i - 1]
        for j in range(1, m + 1):
            c = sub_cost(r, hyp[j - 1])
            d_sub = prev[j - 1]
            d_del = prev[j]
            d_ins = cur[j - 1]
            options = (
                (d_sub[0] + c, d_sub[1] + c, d_sub[2], d_sub[3]),
                (d_del[0] + 1.0, d_del[1], d_del[2] + 1.0, d_del[3]),
                (d_ins[0] + 1.0, d_ins[1], d_ins[2], d_ins[3] + 1.0),
            )
            cur[j] = min(options, key=lambda t: t[0])
        prev = cur
    _, s, d, ins = prev[m]
    return EditCounts(s, d, ins, n)


def word_counts(ref: str, hyp: str) -> EditCounts:
    return align_counts(normalize_for_scoring(ref).split(), normalize_for_scoring(hyp).split())


def char_counts(ref: str, hyp: str, keep_space: bool = True) -> EditCounts:
    r = normalize_for_scoring(ref)
    h = normalize_for_scoring(hyp)
    if not keep_space:
        r, h = r.replace(" ", ""), h.replace(" ", "")
    return align_counts(list(r), list(h))


def wer_nospace_counts(ref: str, hyp: str) -> EditCounts:
    """CER without spaces: insensitive to agglutinative word-boundary choices (వరిలో vs వరి లో)."""
    return char_counts(ref, hyp, keep_space=False)


def corpus_rate(counts: Sequence[EditCounts]) -> float:
    total = ZERO
    for c in counts:
        total = total + c
    return total.rate


def english_span_exact_match(ref: str, hyp: str) -> tuple[int, int]:
    """CoSTA-style: (# reference Latin-script words reproduced in hyp, # reference Latin words).

    Multiset match, case-insensitive. Only meaningful when references keep English in Latin script.
    """
    ref_words = latin_words(ref)
    if not ref_words:
        return 0, 0
    pool: dict[str, int] = {}
    for w in latin_words(hyp):
        pool[w] = pool.get(w, 0) + 1
    hit = 0
    for w in ref_words:
        if pool.get(w, 0) > 0:
            pool[w] -= 1
            hit += 1
    return hit, len(ref_words)


def chrf_pp(hyps: list[str], refs: list[str]) -> float:
    """Corpus chrF++ (sacrebleu, word_order=2) - the metric IndicTrans2 reports."""
    from sacrebleu.metrics import CHRF

    if not hyps:
        return 0.0
    return float(CHRF(word_order=2).corpus_score(hyps, [refs]).score)


def bleu(hyps: list[str], refs: list[str]) -> float:
    from sacrebleu.metrics import BLEU

    if not hyps:
        return 0.0
    return float(BLEU().corpus_score(hyps, [refs]).score)
