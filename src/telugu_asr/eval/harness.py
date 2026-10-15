"""Score a hypothesis file against a manifest and write a per-dialect report (JSON + Markdown)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from telugu_asr.data.manifest import Utterance, read_hypotheses, read_manifest
from telugu_asr.eval.fairness import ScoredUtt, fairness_report, paired_comparison
from telugu_asr.eval.metrics import EditCounts, char_counts, wer_nospace_counts, word_counts
from telugu_asr.eval.pswer import PSWER


def _scorers(cfg: dict[str, Any]) -> dict[str, Any]:
    ps = PSWER.from_config(cfg.get("pswer", {}) or {})
    table = {
        "wer": word_counts,
        "cer": char_counts,
        "wer_nospace": wer_nospace_counts,  # reported as CER-without-spaces
        "pswer": ps.counts,
    }
    wanted = cfg.get("metrics", list(table))
    unknown = set(wanted) - set(table)
    if unknown:
        raise ValueError(f"unknown metrics {sorted(unknown)}")
    return {m: table[m] for m in wanted}


def score(
    utts: list[Utterance], hyps: dict[str, str], metric_fn: Any, group_by: str
) -> tuple[list[ScoredUtt], list[str]]:
    scored: list[ScoredUtt] = []
    missing: list[str] = []
    for u in utts:
        if u.id not in hyps:
            missing.append(u.id)
            hyp = ""  # missing hypothesis = all deletions; never silently skipped
        else:
            hyp = hyps[u.id]
        counts: EditCounts = metric_fn(u.text, hyp)
        scored.append(ScoredUtt(u.id, str(getattr(u, group_by) or "unknown"), u.speaker, counts))
    return scored, missing


def run(cfg: dict[str, Any]) -> dict[str, Any]:
    utts = read_manifest(cfg["manifest"])
    hyps = read_hypotheses(cfg["hypotheses"])
    group_by = cfg.get("group_by", "dialect")
    boot = cfg.get("bootstrap", {}) or {}
    n, ci, seed = int(boot.get("n_resamples", 1000)), float(boot.get("ci", 0.95)), int(boot.get("seed", 13))
    compare = read_hypotheses(cfg["compare_to"]) if cfg.get("compare_to") else None

    report: dict[str, Any] = {
        "manifest": cfg["manifest"],
        "hypotheses": cfg["hypotheses"],
        "group_by": group_by,
        "metrics": {},
    }
    extra_ids = sorted(set(hyps) - {u.id for u in utts})
    for name, fn in _scorers(cfg).items():
        scored, missing = score(utts, hyps, fn, group_by)
        entry: dict[str, Any] = {
            "fairness": asdict(fairness_report(scored, n, ci, seed)),
            "missing_hypotheses": len(missing),
        }
        if compare is not None:
            scored_b, _ = score(utts, compare, fn, group_by)
            entry["paired_vs"] = cfg["compare_to"]
            entry["paired"] = [asdict(p) for p in paired_comparison(scored, scored_b, n, ci, seed)]
        report["metrics"][name] = entry
    report["hypotheses_without_reference"] = len(extra_ids)

    out = Path(cfg.get("output_dir", "runs/report"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "report.md").write_text(to_markdown(report), encoding="utf-8")
    return report


def to_markdown(report: dict[str, Any]) -> str:
    lines = [f"# Evaluation report\n\nManifest: `{report['manifest']}`  \nHypotheses: `{report['hypotheses']}`\n"]
    for name, entry in report["metrics"].items():
        f = entry["fairness"]
        lines.append(f"## {name.upper()} by {report['group_by']}\n")
        lines.append("| group | rate % | 95% CI | utts | speakers | ref units |")
        lines.append("|---|---|---|---|---|---|")
        for g in [*f["groups"], f["overall"]]:
            lines.append(
                f"| {g['group']} | {g['rate']:.2f} | {g['ci_low']:.2f}–{g['ci_high']:.2f} | "
                f"{g['n_utts']} | {g['n_speakers']} | {g['ref_len']} |"
            )
        lo, hi = f["disparity_ci"]
        lines.append(
            f"\nDisparity (max−min): **{f['disparity']:.2f}** points (CI {lo:.2f}–{hi:.2f}); "
            f"ratio {f['ratio']:.2f}. Missing hypotheses: {entry['missing_hypotheses']}.\n"
        )
        if "paired" in entry:
            lines.append(f"Paired vs `{entry['paired_vs']}` (Δ = B − A, points):\n")
            lines.append("| group | A | B | Δ | 95% CI | P(B not worse) |")
            lines.append("|---|---|---|---|---|---|")
            for p in entry["paired"]:
                lines.append(
                    f"| {p['group']} | {p['rate_a']:.2f} | {p['rate_b']:.2f} | {p['delta']:+.2f} | "
                    f"{p['ci_low']:+.2f}–{p['ci_high']:+.2f} | {p['p_b_not_worse']:.3f} |"
                )
            lines.append("")
    return "\n".join(lines) + "\n"
