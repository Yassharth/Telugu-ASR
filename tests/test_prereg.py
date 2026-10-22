"""Pre-registration checker, and consistency of configs/mt_experiments.yaml with real report shapes."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from telugu_asr.eval.mt_eval import MTItem, evaluate, paired
from telugu_asr.eval.prereg import MissingValue, check_prereg, evaluate_expression, resolve_ref, to_markdown
from telugu_asr.eval.probes import compare, load_probes, score_probes
from telugu_asr.eval.tokstats import tokenizer_stats
from telugu_asr.mt.bench import bench
from telugu_asr.mt.vocab_trim import verification_report

ROOT = Path(__file__).resolve().parents[1]


def _put(root: Path, rel: str, data: Any) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data), encoding="utf-8")


def test_resolve_ref(tmp_path: Path) -> None:
    _put(tmp_path, "r/a.json", {"x": {"y": [1, {"z": 2.5}]}, "flag": True, "s": "t"})
    assert resolve_ref("r/a.json:x.y.1.z", tmp_path) == 2.5
    assert resolve_ref("r/a.json:x.y.0", tmp_path) == 1.0
    with pytest.raises(MissingValue):
        resolve_ref("r/a.json:x.nope", tmp_path)
    with pytest.raises(MissingValue):
        resolve_ref("r/missing.json:x", tmp_path)
    with pytest.raises(ValueError, match="not a number"):
        resolve_ref("r/a.json:flag", tmp_path)
    with pytest.raises(ValueError, match=r"file\.json:key"):
        resolve_ref("r/a.txt", tmp_path)


def test_expressions_are_arithmetic_only(tmp_path: Path) -> None:
    _put(tmp_path, "a.json", {"p50_ms": 300.0, "acc": 70})
    _put(tmp_path, "b.json", {"p50_ms": 150.0, "acc": 55})
    assert evaluate_expression("${a.json:p50_ms} / ${b.json:p50_ms}", tmp_path) == 2.0
    assert evaluate_expression("${a.json:acc} - ${b.json:acc}", tmp_path) == 15.0
    assert evaluate_expression("-(1 + 2) * 3", tmp_path) == -9.0
    assert evaluate_expression(4, tmp_path) == 4.0
    for bad in ("__import__('os').getcwd()", "open('x')", "[1, 2]", "1 if 1 else 2", "a.b"):
        with pytest.raises(ValueError):
            evaluate_expression(bad, tmp_path)


def test_verdicts(tmp_path: Path) -> None:
    _put(tmp_path, "r.json", {"good": 2.0, "bad": -1.0})
    prereg = {
        "version": 9,
        "registered": "2026-01-01",
        "experiments": {
            "A": {"criteria": [{"id": "c", "value": "${r.json:good}", "op": ">=", "threshold": 1}]},
            "B": {"criteria": [{"id": "c", "value": "${r.json:bad}", "op": ">=", "threshold": 0}]},
            "C": {"criteria": [{"id": "c", "value": "${nope.json:x}", "op": ">=", "threshold": 0}]},
            "D": {"report": [{"id": "r", "value": "${r.json:good}"}]},
            "E": {"status": "not-started"},
            "F": {"criteria": [{"id": "c", "value": "${r.json:good}", "op": "~", "threshold": 0}]},
            "G": {"triggers": [{"id": "t", "value": "${r.json:good}", "op": ">", "threshold": 1}]},
        },
    }
    res = check_prereg(prereg, tmp_path)
    assert res["verdicts"] == {
        "A": "accepted",
        "B": "rejected",
        "C": "incomplete",
        "D": "reported",
        "E": "not-started",
        "F": "incomplete",
        "G": "incomplete",
    }
    status = {(r["experiment"], r["kind"]): r["status"] for r in res["rows"]}
    assert status[("F", "criterion")] == "ERROR" and status[("G", "trigger")] == "PASS"
    assert "| A | **accepted** |" in to_markdown(res)


# --- the committed pre-registration resolves against real report shapes ---------------------
def _refs(prereg: dict[str, Any]) -> set[str]:
    text = json.dumps(prereg)
    return {m.split(".json:")[0] + ".json" for m in re.findall(r"\$\{([^}]+)\}", text)}


def _fake_reports() -> dict[str, Any]:
    """One report of each kind, produced by the same functions the CLI uses."""
    items = [
        MTItem(str(i), "s", r, g, s)
        for i, (r, g, s) in enumerate(
            [("a b c", "D1", "x"), ("d e f", "D1", "y"), ("g h i", "D3", "z"), ("j k l", "D3", "w")]
        )
    ]
    hyps_a = {"0": "a b c", "1": "d e", "2": "g h i", "3": "j"}
    hyps_b = {"0": "a b c", "1": "d e f", "2": "g h", "3": "j k l"}
    glossary = load_probes(ROOT / "probes" / "glossary_te.jsonl")
    morph = load_probes(ROOT / "probes" / "morph_te.jsonl")
    g_hyps = {it.id: it.ref or "" for it in glossary}
    probe = score_probes(glossary, g_hyps, {it.id: True for it in glossary})
    probe_none = score_probes(glossary, g_hyps)
    morph_rep = score_probes(morph, {it.id: "I went to the school" for it in morph})
    tok = tokenizer_stats(
        {"D1": ["वरि वरिलो"], "D3": ["वरिकि"]}, lambda t: ["▁" + w for w in t.split()], reference_group="D1"
    )
    return {
        "tokstats": tok,
        "probe": probe,
        "probe_none": probe_none,
        "morph": morph_rep,
        "compare": compare(morph_rep, morph_rep),
        "report": evaluate(items, hyps_b, n_boot=20),
        "paired": paired(items, hyps_a, hyps_b, n_boot=20),
        "bench": bench(lambda b: b, ["x", "y"], warmup=0).to_dict(),
        "verify": verification_report(
            ["1"], ["a"], ["a"], {"size_mb_base": 2.0, "size_mb_trimmed": 1.0, "params_base": 10, "params_trimmed": 5}
        ),
    }


def _kind(rel: str) -> str:
    name = Path(rel).name
    if name == "tokstats.json":
        return "tokstats"
    if name.endswith(".compare.json"):
        return "compare"
    if name in ("paired.json", "report.json"):
        return name[:-5]
    if name.startswith("bench"):
        return "bench"
    if name.startswith("verify"):
        return "verify"
    if rel.startswith("runs/E2/"):
        return "probe_none" if name == "none.json" else "probe"
    if name == "probe.json":
        return "morph"
    raise AssertionError(f"no report kind for {rel}")


def test_committed_prereg_resolves_against_real_report_shapes(tmp_path: Path) -> None:
    prereg = yaml.safe_load((ROOT / "configs" / "mt_experiments.yaml").read_text(encoding="utf-8"))
    empty = check_prereg(prereg, tmp_path / "empty")
    assert {r["status"] for r in empty["rows"]} == {"MISSING"}
    assert empty["verdicts"]["E7"] == "not-started"
    reports = _fake_reports()
    for rel in _refs(prereg):
        _put(tmp_path, rel, reports[_kind(rel)])
    res = check_prereg(prereg, tmp_path)
    bad = [
        (r["experiment"], r["id"], r["status"], r["detail"]) for r in res["rows"] if r["status"] in ("MISSING", "ERROR")
    ]
    assert bad == []
    assert set(res["verdicts"]) == {"E1", "E2", "E2b", "E3", "E4", "E5", "E6", "E7", "E8"}
