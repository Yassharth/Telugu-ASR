"""Morphology and glossary probes for Telugu-source MT (experiments E2 and E6).

A probe item is one Telugu sentence plus feature checks on the English (or Hindi) output, e.g.
locative -లో must surface as "in", a pro-drop verb ending -ాను as "I", past tense as "went".
Checks are regular expressions (case-insensitive): ``expect`` must match, ``forbid`` must not.
An item passes only if every check passes; per-feature accuracy is reported as well, and per
feature group (the part before ``:``, e.g. all ``case:*`` checks pooled as ``case``).

File format: JSONL, one item per line::

    {"id": "case-loc-badi", "category": "case", "src": "పిల్లలు బడిలో ఉన్నారు",
     "checks": [{"feature": "case:locative", "expect": "\\\\b(in|at)\\\\b"}],
     "ref": "The children are in school.", "pair": "case-badi", "dialect": null,
     "terms": [], "review": "pending"}

``pair`` groups minimal pairs (items differing in one morpheme); pair accuracy counts a pair as
correct only when all its items pass. ``ref`` enables chrF++ (E2's second criterion). ``terms``
lists glossary target terms expected in the output (E2). Items marked ``review: pending`` were
written without native-speaker review: report them as a draft probe set.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from telugu_asr.eval.metrics import chrf_pp


@dataclass(slots=True, frozen=True)
class Check:
    feature: str
    expect: str | None = None
    forbid: str | None = None

    def passes(self, hyp: str) -> bool:
        if self.expect is not None and not re.search(self.expect, hyp, flags=re.IGNORECASE):
            return False
        return not (self.forbid is not None and re.search(self.forbid, hyp, flags=re.IGNORECASE))


@dataclass(slots=True, frozen=True)
class ProbeItem:
    id: str
    category: str
    src: str
    checks: tuple[Check, ...] = ()
    ref: str | None = None
    pair: str | None = None
    dialect: str | None = None
    terms: tuple[str, ...] = ()
    review: str = "pending"


def _item_from_row(row: dict[str, Any], where: str) -> ProbeItem:
    for key in ("id", "category", "src"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"{where}: '{key}' must be a non-empty string")
    checks: list[Check] = []
    for c in row.get("checks") or []:
        chk = Check(str(c["feature"]), c.get("expect"), c.get("forbid"))
        for pattern in (chk.expect, chk.forbid):
            if pattern is not None:
                try:
                    re.compile(pattern)
                except re.error as e:
                    raise ValueError(f"{where}: bad regex {pattern!r} ({e})") from e
        if chk.expect is None and chk.forbid is None:
            raise ValueError(f"{where}: check {chk.feature!r} has neither expect nor forbid")
        checks.append(chk)
    terms = tuple(str(t) for t in row.get("terms") or ())
    if not checks and not terms:
        raise ValueError(f"{where}: item has no checks and no terms")
    return ProbeItem(
        id=row["id"],
        category=row["category"],
        src=row["src"],
        checks=tuple(checks),
        ref=row.get("ref") or None,
        pair=row.get("pair") or None,
        dialect=row.get("dialect") or None,
        terms=terms,
        review=str(row.get("review") or "pending"),
    )


def load_probes(path: str | Path) -> list[ProbeItem]:
    """Read and validate a probe file. Duplicate ids and invalid regexes raise."""
    items: list[ProbeItem] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            where = f"{path}:{lineno}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{where}: invalid JSON ({e.msg})") from e
            item = _item_from_row(row, where)
            if item.id in seen:
                raise ValueError(f"{where}: duplicate probe id {item.id!r}")
            seen.add(item.id)
            items.append(item)
    if not items:
        raise ValueError(f"{path}: no probe items")
    return items


@dataclass(slots=True)
class ItemResult:
    id: str
    category: str
    passed: bool
    failed_features: list[str] = field(default_factory=list)
    terms_ok: bool = True
    sentinels_ok: bool | None = None


def score_item(item: ProbeItem, hyp: str, sentinels_ok: bool | None = None) -> ItemResult:
    failed = [c.feature for c in item.checks if not c.passes(hyp)]
    low = hyp.lower()
    terms_ok = all(t.lower() in low for t in item.terms)
    passed = not failed and terms_ok
    return ItemResult(item.id, item.category, passed, failed, terms_ok, sentinels_ok)


def _acc(hits: int, total: int) -> float:
    return 100.0 * hits / total if total else 0.0


def score_probes(
    items: Sequence[ProbeItem],
    hyps: Mapping[str, str],
    sentinels_ok: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Accuracy (%) overall, per category, per feature, per dialect and per minimal pair.

    Items without a hypothesis count as failures (never skipped). ``sentinels_ok`` (id -> no
    sentinel dropped/duplicated) adds a sentinel-survival rate for glossary runs.
    """
    results = [score_item(it, hyps.get(it.id, ""), (sentinels_ok or {}).get(it.id)) for it in items]
    by_cat: dict[str, list[bool]] = defaultdict(list)
    by_dialect: dict[str, list[bool]] = defaultdict(list)
    by_feature: dict[str, list[bool]] = defaultdict(list)
    by_pair: dict[str, list[bool]] = defaultdict(list)
    by_feature_group: dict[str, list[bool]] = defaultdict(list)
    for it, r in zip(items, results, strict=True):
        by_cat[it.category].append(r.passed)
        by_dialect[it.dialect or "standard"].append(r.passed)
        if it.pair:
            by_pair[it.pair].append(r.passed)
        hyp = hyps.get(it.id, "")
        for c in it.checks:
            ok = c.passes(hyp)
            by_feature[c.feature].append(ok)
            by_feature_group[c.feature.split(":", 1)[0]].append(ok)
    with_terms = [r for it, r in zip(items, results, strict=True) if it.terms]
    report: dict[str, Any] = {
        "n_items": len(items),
        "missing_hypotheses": sum(1 for it in items if it.id not in hyps),
        "accuracy": _acc(sum(r.passed for r in results), len(results)),
        "categories": {k: {"accuracy": _acc(sum(v), len(v)), "n": len(v)} for k, v in sorted(by_cat.items())},
        "features": {k: {"accuracy": _acc(sum(v), len(v)), "n": len(v)} for k, v in sorted(by_feature.items())},
        "feature_groups": {
            k: {"accuracy": _acc(sum(v), len(v)), "n": len(v)} for k, v in sorted(by_feature_group.items())
        },
        "dialects": {k: {"accuracy": _acc(sum(v), len(v)), "n": len(v)} for k, v in sorted(by_dialect.items())},
        "pairs": {"n": len(by_pair), "accuracy": _acc(sum(all(v) for v in by_pair.values()), len(by_pair))},
        "term_accuracy": _acc(sum(r.terms_ok for r in with_terms), len(with_terms)),
        "review_pending": sum(1 for it in items if it.review == "pending"),
        "items": [
            {"id": r.id, "passed": r.passed, "failed": r.failed_features, "terms_ok": r.terms_ok} for r in results
        ],
    }
    if sentinels_ok is not None:
        known = [sentinels_ok[it.id] for it in items if it.id in sentinels_ok]
        report["sentinel_survival"] = _acc(sum(known), len(known))
    refs = [(hyps.get(it.id, ""), it.ref) for it in items if it.ref]
    if refs:
        report["chrf"] = chrf_pp([h for h, _ in refs], [r for _, r in refs if r is not None])
        report["chrf_n"] = len(refs)
    return report


def compare(base: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    """Accuracy deltas (other - base, points) per category plus the largest category drop."""
    cats = sorted(set(base["categories"]) & set(other["categories"]))
    deltas = {c: other["categories"][c]["accuracy"] - base["categories"][c]["accuracy"] for c in cats}
    out: dict[str, Any] = {
        "accuracy_delta": other["accuracy"] - base["accuracy"],
        "category_deltas": deltas,
        "max_category_drop": max((-d for d in deltas.values()), default=0.0),
    }
    if "chrf" in base and "chrf" in other:
        out["chrf_delta"] = other["chrf"] - base["chrf"]
    return out


def to_markdown(report: dict[str, Any], title: str) -> str:
    lines = [f"# {title}\n", f"Items: {report['n_items']} (missing hypotheses: {report['missing_hypotheses']}). "]
    if report.get("review_pending"):
        lines.append(f"**Draft probe set:** {report['review_pending']} items await native-speaker review.\n")
    lines.append(f"Overall accuracy: **{report['accuracy']:.1f}%**; minimal pairs: {report['pairs']['accuracy']:.1f}%")
    if "chrf" in report:
        lines.append(f" · chrF++ vs refs: {report['chrf']:.2f} (n={report['chrf_n']})")
    if "sentinel_survival" in report:
        lines.append(f" · sentinel survival: {report['sentinel_survival']:.1f}%")
    lines.append("\n\n| category | n | accuracy % |\n|---|---|---|")
    for k, v in report["categories"].items():
        lines.append(f"| {k} | {v['n']} | {v['accuracy']:.1f} |")
    lines.append("\n| feature | n | accuracy % |\n|---|---|---|")
    for k, v in report["features"].items():
        lines.append(f"| {k} | {v['n']} | {v['accuracy']:.1f} |")
    if len(report["dialects"]) > 1:
        lines.append("\n| dialect form | n | accuracy % |\n|---|---|---|")
        for k, v in report["dialects"].items():
            lines.append(f"| {k} | {v['n']} | {v['accuracy']:.1f} |")
    return "\n".join(lines) + "\n"
