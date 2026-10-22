"""Dataset audit: hours / speakers / sentences per split and dialect, and train-test leakage.

Leakage matters for RESPIN: the Telugu benchmark subset has 95,280 utterances but only 19,056
unique sentences, each read by many speakers. Splits are speaker-disjoint, but sentence
disjointness is not documented, so in-domain WER can be inflated by memorised sentences.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

from telugu_asr.data.manifest import Utterance
from telugu_asr.text.normalize import normalize_for_scoring


def _key(u: Utterance) -> str:
    return f"{u.split or 'NA'}/{u.dialect or 'unknown'}"


def summarize(utts: Sequence[Utterance]) -> dict[str, dict[str, float | int]]:
    """Per ``split/dialect`` group (``NA`` = split not recorded) plus an ``ALL`` row."""
    groups: dict[str, list[Utterance]] = defaultdict(list)
    for u in utts:
        groups[_key(u)].append(u)
    out: dict[str, dict[str, float | int]] = {}
    for name, us in [*sorted(groups.items()), ("ALL", list(utts))]:
        if not us:
            continue
        out[name] = {
            "utts": len(us),
            "hours": round(sum(u.duration for u in us) / 3600.0, 4),
            "speakers": len({u.speaker for u in us if u.speaker}),
            "unique_sentences": len({normalize_for_scoring(u.text) for u in us}),
            "zero_duration": sum(1 for u in us if u.duration <= 0),
        }
    return out


@dataclass(slots=True)
class LeakageReport:
    speaker_overlap: list[str] = field(default_factory=list)
    sentence_overlap_count: int = 0  # eval utterances whose (normalised) text also occurs in train
    sentence_overlap_rate: float = 0.0  # ... as a fraction of eval utterances
    eval_utts: int = 0
    eval_unique_sentences: int = 0
    overlap_unique_sentences: int = 0
    examples: list[str] = field(default_factory=list)


def leakage(train: Sequence[Utterance], evals: Sequence[Utterance], max_examples: int = 10) -> LeakageReport:
    """Speaker overlap (should be empty) and sentence overlap (RESPIN: unknown until measured)."""
    train_spk = {u.speaker for u in train if u.speaker}
    eval_spk = {u.speaker for u in evals if u.speaker}
    train_sents = {normalize_for_scoring(u.text) for u in train}
    eval_norm = [normalize_for_scoring(u.text) for u in evals]
    hits = [s for s in eval_norm if s and s in train_sents]
    overlap_unique = sorted({s for s in hits})
    return LeakageReport(
        speaker_overlap=sorted(train_spk & eval_spk),
        sentence_overlap_count=len(hits),
        sentence_overlap_rate=(len(hits) / len(evals)) if evals else 0.0,
        eval_utts=len(evals),
        eval_unique_sentences=len(set(eval_norm)),
        overlap_unique_sentences=len(overlap_unique),
        examples=overlap_unique[:max_examples],
    )
