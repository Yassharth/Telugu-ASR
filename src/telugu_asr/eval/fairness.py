"""Per-dialect error rates with speaker-cluster bootstrap CIs, disparity, and paired comparisons.

Why cluster bootstrap: utterances from one speaker are correlated (voice, mic, reading style).
Resampling utterances independently understates uncertainty; RESPIN Telugu test has only 160
speakers (~40 per dialect), so speaker-level resampling is the honest unit.

Disparity = max group rate - min group rate (absolute points), plus the max/min ratio. This is
the WP3 outcome: does INT8 / RNNT-vs-CTC change disparity, not just the average?
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from telugu_asr.eval.metrics import EditCounts


@dataclass(slots=True, frozen=True)
class ScoredUtt:
    id: str
    group: str
    speaker: str
    counts: EditCounts


@dataclass(slots=True)
class GroupResult:
    group: str
    rate: float
    ci_low: float
    ci_high: float
    n_utts: int
    n_speakers: int
    ref_len: int


@dataclass(slots=True)
class FairnessReport:
    overall: GroupResult
    groups: list[GroupResult]
    disparity: float
    disparity_ci: tuple[float, float]
    ratio: float


def _arrays(utts: Sequence[ScoredUtt]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Per-speaker summed (errors, ref_len) so a bootstrap draw is a vector op."""
    err: dict[str, float] = defaultdict(float)
    ref: dict[str, float] = defaultdict(float)
    for u in utts:
        spk = u.speaker or f"__utt__{u.id}"  # missing speaker -> utterance is its own cluster
        err[spk] += u.counts.errors
        ref[spk] += u.counts.ref_len
    spks = sorted(err)
    return np.array([err[s] for s in spks]), np.array([ref[s] for s in spks]), spks


def _rate(e: np.ndarray, r: np.ndarray) -> np.ndarray:
    return 100.0 * e / np.maximum(r, 1.0)


def _boot_rates(utts: Sequence[ScoredUtt], n: int, rng: np.random.Generator) -> np.ndarray:
    e, r, _ = _arrays(utts)
    if len(e) == 0:
        return np.zeros(n)
    idx = rng.integers(0, len(e), size=(n, len(e)))
    return _rate(e[idx].sum(axis=1), r[idx].sum(axis=1))


def _group_result(name: str, utts: Sequence[ScoredUtt], boots: np.ndarray, ci: float) -> GroupResult:
    e, r, spks = _arrays(utts)
    alpha = (1.0 - ci) / 2.0
    point = float(_rate(np.array([e.sum()]), np.array([r.sum()]))[0]) if len(e) else 0.0
    lo, hi = np.quantile(boots, [alpha, 1 - alpha]).tolist() if len(boots) else (point, point)
    return GroupResult(name, point, float(lo), float(hi), len(utts), len(spks), int(r.sum()))


def fairness_report(
    utts: Sequence[ScoredUtt], n_resamples: int = 1000, ci: float = 0.95, seed: int = 13
) -> FairnessReport:
    if not utts:
        raise ValueError("no scored utterances")
    rng = np.random.default_rng(seed)
    by_group: dict[str, list[ScoredUtt]] = defaultdict(list)
    for u in utts:
        by_group[u.group].append(u)
    group_boots = {g: _boot_rates(us, n_resamples, rng) for g, us in sorted(by_group.items())}
    groups = [_group_result(g, by_group[g], b, ci) for g, b in group_boots.items()]
    overall = _group_result("ALL", utts, _boot_rates(utts, n_resamples, rng), ci)
    rates = np.array([g.rate for g in groups])
    stack = np.stack(list(group_boots.values()))  # (G, n)
    disp_boot = stack.max(axis=0) - stack.min(axis=0)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(disp_boot, [alpha, 1 - alpha]).tolist()
    ratio = float(rates.max() / rates.min()) if rates.min() > 0 else float("inf")
    return FairnessReport(overall, groups, float(rates.max() - rates.min()), (float(lo), float(hi)), ratio)


@dataclass(slots=True)
class PairedResult:
    group: str
    rate_a: float
    rate_b: float
    delta: float  # b - a, in points (positive = B worse for error-rate metrics)
    ci_low: float
    ci_high: float
    p_b_not_worse: float  # bootstrap fraction of draws with delta <= 0


def paired_comparison(
    a: Sequence[ScoredUtt], b: Sequence[ScoredUtt], n_resamples: int = 1000, ci: float = 0.95, seed: int = 13
) -> list[PairedResult]:
    """Same utterances scored by two systems (e.g. FP32 vs INT8). Speakers resampled jointly."""
    b_by_id = {u.id: u for u in b}
    missing = [u.id for u in a if u.id not in b_by_id]
    if missing:
        raise ValueError(f"{len(missing)} utterances missing from system B, e.g. {missing[:3]}")
    rng = np.random.default_rng(seed)
    groups: dict[str, list[ScoredUtt]] = defaultdict(list)
    for u in a:
        groups[u.group].append(u)
    groups["ALL"] = list(a)
    alpha = (1.0 - ci) / 2.0
    out: list[PairedResult] = []
    for g, ua in sorted(groups.items()):
        ub = [b_by_id[u.id] for u in ua]
        ea, ra, spk_a = _arrays(ua)
        eb, rb, spk_b = _arrays(ub)
        if spk_a != spk_b:
            raise ValueError("speaker sets differ between systems")
        idx = rng.integers(0, len(ea), size=(n_resamples, len(ea)))
        da = _rate(ea[idx].sum(1), ra[idx].sum(1))
        db = _rate(eb[idx].sum(1), rb[idx].sum(1))
        delta = db - da
        pa = float(_rate(np.array([ea.sum()]), np.array([ra.sum()]))[0])
        pb = float(_rate(np.array([eb.sum()]), np.array([rb.sum()]))[0])
        lo, hi = np.quantile(delta, [alpha, 1 - alpha]).tolist()
        out.append(PairedResult(g, pa, pb, pb - pa, float(lo), float(hi), float(np.mean(delta <= 0))))
    return out
