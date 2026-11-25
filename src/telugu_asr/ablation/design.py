"""Eval slice, nested data rungs, and the cluster design-effect arithmetic behind them.

Slice: at most ``per_speaker`` clips from every test speaker. Precision of a per-dialect WER is
capped by the ~40 speakers per dialect, not by the clip count, so 3 clips per speaker gets most of
the precision of the full test set at a fraction of the decode cost (see ``half_width_ratio``).

Rungs: nested subsets (4 h is inside 16 h is inside 64 h is inside the full pool) built from one
seeded ordering, dialect-interleaved and speaker-round-robin within dialect, so a small rung still
covers many speakers and every rung has the same dialect mix.
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from telugu_asr.data.manifest import Utterance


def read_ids(paths: Iterable[str | Path]) -> set[str]:
    """Ids listed in JSONL files (e.g. check-audio rejects). Missing files are skipped."""
    out: set[str] = set()
    for p in paths:
        path = Path(p)
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    out.add(str(json.loads(line)["id"]))
    return out


def build_slice(
    utts: Sequence[Utterance], per_speaker: int = 3, seed: int = 13, exclude: set[str] | None = None
) -> list[Utterance]:
    """Up to ``per_speaker`` clips per speaker, seeded; output sorted by id for stable files."""
    exclude = exclude or set()
    by_spk: dict[str, list[Utterance]] = defaultdict(list)
    for u in utts:
        if u.id not in exclude:
            by_spk[u.speaker or u.id].append(u)
    rng = random.Random(seed)
    chosen: list[Utterance] = []
    for spk in sorted(by_spk):
        pool = sorted(by_spk[spk], key=lambda u: u.id)
        rng.shuffle(pool)
        chosen.extend(pool[:per_speaker])
    return sorted(chosen, key=lambda u: u.id)


def rung_order(utts: Sequence[Utterance], seed: int = 13) -> list[Utterance]:
    """One seeded ordering of the pool: dialects interleaved, speakers round-robin within dialect.

    Every prefix of the result is approximately dialect-balanced and spreads over as many speakers
    as possible, so prefixes make nested rungs.
    """
    rng = random.Random(seed)
    by_dialect: dict[str, dict[str, list[Utterance]]] = defaultdict(lambda: defaultdict(list))
    for u in utts:
        by_dialect[u.dialect or "unknown"][u.speaker or u.id].append(u)
    streams: dict[str, list[Utterance]] = {}
    for d, spks in by_dialect.items():
        queues = []
        for spk in sorted(spks):
            q = sorted(spks[spk], key=lambda u: u.id)
            rng.shuffle(q)
            queues.append(q)
        rng.shuffle(queues)
        stream: list[Utterance] = []
        depth = 0
        while True:  # round-robin: one clip from every speaker, then the next clip from every speaker
            layer = [q[depth] for q in queues if depth < len(q)]
            if not layer:
                break
            stream.extend(layer)
            depth += 1
        streams[d] = stream
    order: list[Utterance] = []
    dialects = sorted(streams)
    pos = dict.fromkeys(dialects, 0)
    while any(pos[d] < len(streams[d]) for d in dialects):
        for d in dialects:
            if pos[d] < len(streams[d]):
                order.append(streams[d][pos[d]])
                pos[d] += 1
    return order


def take_hours(order: Sequence[Utterance], hours: float) -> list[Utterance]:
    """Shortest prefix of ``order`` whose total duration reaches ``hours``."""
    target = hours * 3600.0
    total = 0.0
    out: list[Utterance] = []
    for u in order:
        if total >= target:
            break
        out.append(u)
        total += u.duration
    return out


def hours_of(utts: Iterable[Utterance]) -> float:
    return sum(u.duration for u in utts) / 3600.0


@dataclass(slots=True, frozen=True)
class RungInfo:
    name: str
    hours: float
    n_utts: int
    n_speakers: int
    per_dialect_hours: dict[str, float]


def rung_info(name: str, utts: Sequence[Utterance]) -> RungInfo:
    per: dict[str, float] = defaultdict(float)
    for u in utts:
        per[u.dialect or "unknown"] += u.duration / 3600.0
    return RungInfo(
        name,
        hours_of(utts),
        len(utts),
        len({u.speaker for u in utts}),
        {k: round(v, 3) for k, v in sorted(per.items())},
    )


def design_effect(m: float, rho: float) -> float:
    """Kish design effect for m correlated clips per speaker with intra-speaker correlation rho."""
    return 1.0 + (m - 1.0) * rho


def half_width_ratio(m_small: float, m_large: float, rho: float) -> float:
    """Half-width with m_small clips/speaker divided by the half-width with m_large (same speakers).

    Var(mean) is proportional to (1 + (m - 1) rho) / m, so the ratio is the square root of that.
    """
    return math.sqrt((design_effect(m_small, rho) / m_small) / (design_effect(m_large, rho) / m_large))
