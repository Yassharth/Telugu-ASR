"""Translation evaluation for the MT experiments (E3, E4, E5, E8).

chrF++ (sacrebleu, ``word_order=2``; IndicTrans2's reported metric) is primary, BLEU secondary.
Both are corpus metrics, so this module keeps sacrebleu's per-sentence *sufficient statistics*
and sums them inside every bootstrap draw: each resample is an exact corpus score, not a mean of
sentence scores.

* CIs: cluster bootstrap, cluster = speaker when the test set has speakers (RESPIN), else the
  sentence. Groups (dialects) are disjoint sets of clusters and are resampled independently.
* Gap: max - min group chrF++ with its own bootstrap CI (the "no loss across dialects" quantity).
* Paired comparison: the same clusters drawn for both systems; reports delta = B - A per group,
  its CI, P(B >= A) and the change in gap.
* Source code-switch preservation: Latin-script source words reproduced in the output (the
  CoSTA-style English-span measure applied to MT input).

Test-set format: JSONL ``{"id", "src", "ref", "dialect"|"group", "speaker"}`` or TSV
``src<TAB>ref[<TAB>group]`` (ids = line numbers).
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from telugu_asr.eval.metrics import english_span_exact_match

METRICS: tuple[str, ...] = ("chrf", "bleu")


@dataclass(slots=True, frozen=True)
class MTItem:
    id: str
    src: str
    ref: str
    group: str = "all"
    speaker: str = ""


def read_test_set(path: str | Path, group_key: str = "dialect") -> list[MTItem]:
    """Read a JSONL or TSV test set. Duplicate ids raise; empty references are allowed (scored)."""
    p = Path(path)
    items: list[MTItem] = []
    if p.suffix == ".jsonl":
        with p.open(encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "src" not in row or "ref" not in row:
                    raise ValueError(f"{p}:{lineno}: test-set rows need 'src' and 'ref'")
                group = row.get(group_key) or row.get("group") or "all"
                items.append(
                    MTItem(
                        str(row.get("id", lineno)),
                        str(row["src"]),
                        str(row["ref"]),
                        str(group),
                        str(row.get("speaker") or ""),
                    )
                )
    else:
        with p.open(encoding="utf-8", newline="") as fh:
            for lineno, row in enumerate(csv.reader(fh, delimiter="\t"), start=1):
                if not row or row[0].startswith("#"):
                    continue
                if len(row) < 2:
                    raise ValueError(f"{p}:{lineno}: expected src<TAB>ref[<TAB>group]")
                items.append(MTItem(str(lineno), row[0], row[1], row[2] if len(row) > 2 and row[2] else "all"))
    ids = [it.id for it in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{p}: duplicate ids in test set")
    if not items:
        raise ValueError(f"{p}: empty test set")
    return items


def read_translations(path: str | Path) -> dict[str, str]:
    """``{"id", "hyp"}`` JSONL -> {id: hyp}. Duplicate ids raise."""
    out: dict[str, str] = {}
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            uid = str(row["id"])
            if uid in out:
                raise ValueError(f"{path}:{lineno}: duplicate id {uid!r}")
            out[uid] = str(row.get("hyp") or "")
    return out


def write_translations(
    path: str | Path, hyps: Mapping[str, str], extra: Mapping[str, dict[str, Any]] | None = None
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        for uid, hyp in hyps.items():
            row: dict[str, Any] = {"id": uid, "hyp": hyp}
            if extra and uid in extra:
                row.update(extra[uid])
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _metric(name: str) -> Any:
    from sacrebleu.metrics import BLEU, CHRF

    if name == "chrf":
        return CHRF(word_order=2)
    if name == "bleu":
        return BLEU()
    raise ValueError(f"unknown metric {name!r}")


def sentence_stats(name: str, hyps: Sequence[str], refs: Sequence[str]) -> np.ndarray:
    """Per-sentence sacrebleu sufficient statistics, shape (n, k)."""
    metric = _metric(name)
    return np.asarray(metric._extract_corpus_statistics(list(hyps), [list(refs)]), dtype=np.int64)


class _Scorer:
    """Bootstrap engine over per-cluster summed statistics."""

    def __init__(self, name: str, stats: np.ndarray, clusters: Sequence[str]) -> None:
        self.name = name
        self.metric = _metric(name)
        order = sorted(set(clusters))
        index = {c: i for i, c in enumerate(order)}
        self.cluster_stats = np.zeros((len(order), stats.shape[1]), dtype=np.int64)
        for row, c in zip(stats, clusters, strict=True):
            self.cluster_stats[index[c]] += row

    def score(self, idx: np.ndarray | None = None) -> float:
        summed = self.cluster_stats.sum(0) if idx is None else self.cluster_stats[idx].sum(0)
        return float(self.metric._compute_score_from_stats([int(x) for x in summed]).score)

    def boot(self, draws: np.ndarray) -> np.ndarray:
        return np.array([self.score(d) for d in draws])

    def draws(self, n: int, rng: np.random.Generator) -> np.ndarray:
        k = len(self.cluster_stats)
        return rng.integers(0, k, size=(n, k)) if k else np.zeros((n, 0), dtype=np.int64)


def _ci(values: np.ndarray, ci: float) -> tuple[float, float]:
    if len(values) == 0:
        return 0.0, 0.0
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(values, [alpha, 1.0 - alpha]).tolist()
    return float(lo), float(hi)


def _clusters(items: Sequence[MTItem]) -> list[str]:
    return [it.speaker or f"__utt__{it.id}" for it in items]


def evaluate(
    items: Sequence[MTItem],
    hyps: Mapping[str, str],
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 13,
    metrics: Sequence[str] = METRICS,
) -> dict[str, Any]:
    """Corpus scores with bootstrap CIs, overall and per group, plus the per-group chrF++ gap."""
    if not items:
        raise ValueError("no test items")
    rng = np.random.default_rng(seed)
    hyp_list = [hyps.get(it.id, "") for it in items]
    refs = [it.ref for it in items]
    groups: dict[str, list[int]] = defaultdict(list)
    for i, it in enumerate(items):
        groups[it.group].append(i)
    clusters = _clusters(items)
    report: dict[str, Any] = {
        "n": len(items),
        "missing_hypotheses": sum(1 for it in items if it.id not in hyps),
        "n_boot": n_boot,
        "ci": ci,
        "cluster": "speaker" if any(it.speaker for it in items) else "sentence",
        "overall": {},
        "groups": {g: {"n": len(ix)} for g, ix in sorted(groups.items())},
    }
    for name in metrics:
        stats = sentence_stats(name, hyp_list, refs)
        sc = _Scorer(name, stats, clusters)
        lo, hi = _ci(sc.boot(sc.draws(n_boot, rng)), ci)
        report["overall"][name] = {"score": sc.score(), "ci_low": lo, "ci_high": hi}
        group_boots: dict[str, np.ndarray] = {}
        for g, ix in sorted(groups.items()):
            gsc = _Scorer(name, stats[ix], [clusters[i] for i in ix])
            boots = gsc.boot(gsc.draws(n_boot, rng))
            group_boots[g] = boots
            glo, ghi = _ci(boots, ci)
            report["groups"][g][name] = {"score": gsc.score(), "ci_low": glo, "ci_high": ghi}
        if name == "chrf" and len(groups) > 1:
            points = [report["groups"][g]["chrf"]["score"] for g in group_boots]
            stack = np.stack(list(group_boots.values()))
            glo, ghi = _ci(stack.max(0) - stack.min(0), ci)
            report["gap"] = {"chrf": max(points) - min(points), "ci_low": glo, "ci_high": ghi}
    hit = total = 0
    for it, h in zip(items, hyp_list, strict=True):
        a, b = english_span_exact_match(it.src, h)
        hit, total = hit + a, total + b
    if total:
        report["src_latin_preserved"] = {"hit": hit, "total": total, "rate": 100.0 * hit / total}
    return report


def paired(
    items: Sequence[MTItem],
    hyps_a: Mapping[str, str],
    hyps_b: Mapping[str, str],
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 13,
    metric: str = "chrf",
) -> dict[str, Any]:
    """System B vs A on the same items: delta = B - A (points; higher chrF++ is better)."""
    rng = np.random.default_rng(seed)
    refs = [it.ref for it in items]
    sa = sentence_stats(metric, [hyps_a.get(it.id, "") for it in items], refs)
    sb = sentence_stats(metric, [hyps_b.get(it.id, "") for it in items], refs)
    clusters = _clusters(items)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, it in enumerate(items):
        groups[it.group].append(i)
    out: dict[str, Any] = {"metric": metric, "n": len(items), "groups": {}}
    gap_a: dict[str, np.ndarray] = {}
    gap_b: dict[str, np.ndarray] = {}
    for g, ix in [("ALL", list(range(len(items)))), *sorted(groups.items())]:
        ca = _Scorer(metric, sa[ix], [clusters[i] for i in ix])
        cb = _Scorer(metric, sb[ix], [clusters[i] for i in ix])
        draws = ca.draws(n_boot, rng)
        ba, bb = ca.boot(draws), cb.boot(draws)
        delta = bb - ba
        lo, hi = _ci(delta, ci)
        out["groups"][g] = {
            "a": ca.score(),
            "b": cb.score(),
            "delta": cb.score() - ca.score(),
            "ci_low": lo,
            "ci_high": hi,
            "p_b_not_worse": float(np.mean(delta >= 0)),
        }
        if g != "ALL":
            gap_a[g], gap_b[g] = ba, bb
    out["delta"] = out["groups"]["ALL"]["delta"]
    if len(gap_a) > 1:
        sa_stack, sb_stack = np.stack(list(gap_a.values())), np.stack(list(gap_b.values()))
        ga = sa_stack.max(0) - sa_stack.min(0)
        gb = sb_stack.max(0) - sb_stack.min(0)
        pa = [out["groups"][g]["a"] for g in gap_a]
        pb = [out["groups"][g]["b"] for g in gap_b]
        lo, hi = _ci(gb - ga, ci)
        out["gap"] = {
            "a": max(pa) - min(pa),
            "b": max(pb) - min(pb),
            "delta": (max(pb) - min(pb)) - (max(pa) - min(pa)),
            "ci_low": lo,
            "ci_high": hi,
        }
        out["min_group_delta"] = min(out["groups"][g]["delta"] for g in gap_a)
    return out


def to_markdown(report: dict[str, Any], title: str = "MT evaluation") -> str:
    lines = [f"# {title}\n", f"Items: {report['n']} (missing translations: {report['missing_hypotheses']}); "]
    lines.append(f"CIs: {report['ci']:.0%} {report['cluster']}-cluster bootstrap, {report['n_boot']} draws.\n")
    names = [m for m in METRICS if m in report["overall"]]
    lines.append("| group | n | " + " | ".join(f"{m} (CI)" for m in names) + " |")
    lines.append("|---|---|" + "---|" * len(names))
    for g, v in [*report["groups"].items(), ("ALL", {**report["overall"], "n": report["n"]})]:
        cells = " | ".join(f"{v[m]['score']:.2f} ({v[m]['ci_low']:.2f}–{v[m]['ci_high']:.2f})" for m in names)
        lines.append(f"| {g} | {v['n']} | {cells} |")
    if "gap" in report:
        gp = report["gap"]
        lines.append(f"\nGroup gap (max−min chrF++): **{gp['chrf']:.2f}** (CI {gp['ci_low']:.2f}–{gp['ci_high']:.2f}).")
    if "src_latin_preserved" in report:
        s = report["src_latin_preserved"]
        lines.append(f"\nLatin-script source words kept in output: {s['hit']}/{s['total']} ({s['rate']:.1f}%).")
    return "\n".join(lines) + "\n"


def paired_to_markdown(rep: dict[str, Any], a: str, b: str) -> str:
    lines = [f"# Paired comparison ({rep['metric']}): B = `{b}` vs A = `{a}`\n"]
    lines.append("| group | A | B | Δ (B−A) | CI | P(B ≥ A) |\n|---|---|---|---|---|---|")
    for g, v in rep["groups"].items():
        lines.append(
            f"| {g} | {v['a']:.2f} | {v['b']:.2f} | {v['delta']:+.2f} | "
            f"{v['ci_low']:+.2f}–{v['ci_high']:+.2f} | {v['p_b_not_worse']:.3f} |"
        )
    if "gap" in rep:
        gp = rep["gap"]
        lines.append(
            f"\nGap: A {gp['a']:.2f} → B {gp['b']:.2f} "
            f"(Δ {gp['delta']:+.2f}, CI {gp['ci_low']:+.2f}–{gp['ci_high']:+.2f})."
        )
    return "\n".join(lines) + "\n"
