"""Pre-registered success criteria for the MT experiments, checked against result files.

``configs/mt_experiments.yaml`` is written *before* any run. Each criterion compares a value with a
threshold; values are arithmetic expressions over numbers read from result JSON files::

    value: "${runs/E3/asr_paired.json:delta}"
    value: "${runs/E5/bench_base.json:p50_ms} / ${runs/E5/bench_student.json:p50_ms}"

A reference is ``${<file>.json:<dotted.key.path>}`` (list indices allowed). Only + - * / and
parentheses are evaluated (``ast`` whitelist, no ``eval``). A missing file or key gives MISSING,
never a silent pass. Verdict per experiment: ``accepted`` (every criterion PASS), ``rejected`` (any
FAIL), ``incomplete`` (otherwise). ``triggers`` are evaluated the same way but only report whether
a follow-up experiment should start.
"""

from __future__ import annotations

import ast
import json
import operator
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_REF_RE = re.compile(r"\$\{([^}]+)\}")
_OPS: dict[str, Any] = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
}
_BIN: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


class MissingValue(Exception):
    """A referenced result file or key does not exist (yet)."""


def resolve_ref(ref: str, root: Path) -> float:
    """``path/to/file.json:a.b.0.c`` -> float. Raises MissingValue if absent."""
    marker = ref.rfind(".json:")
    if marker < 0:
        raise ValueError(f"reference must look like file.json:key.path, got {ref!r}")
    file_part, key_part = ref[: marker + 5], ref[marker + 6 :]
    path = (root / file_part).resolve() if not Path(file_part).is_absolute() else Path(file_part)
    if not path.is_file():
        raise MissingValue(f"{file_part} not found")
    node: Any = json.loads(path.read_text(encoding="utf-8"))
    for key in key_part.split(".") if key_part else []:
        if isinstance(node, dict) and key in node:
            node = node[key]
        elif isinstance(node, list) and key.lstrip("-").isdigit() and -len(node) <= int(key) < len(node):
            node = node[int(key)]
        else:
            raise MissingValue(f"{file_part}: key {key_part!r} not found")
    if isinstance(node, bool) or not isinstance(node, (int, float)):
        raise ValueError(f"{ref} is not a number: {node!r}")
    return float(node)


def _eval_node(node: ast.AST, env: dict[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _eval_node(node.operand, env)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        return float(_BIN[type(node.op)](_eval_node(node.left, env), _eval_node(node.right, env)))
    raise ValueError(f"unsupported expression element: {ast.dump(node)}")


def evaluate_expression(expr: str | float | int, root: Path) -> float:
    if isinstance(expr, (int, float)) and not isinstance(expr, bool):
        return float(expr)
    env: dict[str, float] = {}

    def sub(m: re.Match[str]) -> str:
        name = f"_v{len(env)}"
        env[name] = resolve_ref(m.group(1).strip(), root)
        return name

    text = _REF_RE.sub(sub, str(expr))
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"cannot parse expression {expr!r}") from e
    return _eval_node(tree, env)


@dataclass(slots=True)
class CriterionResult:
    experiment: str
    id: str
    description: str
    status: str  # PASS | FAIL | MISSING | ERROR | INFO
    value: float | None
    op: str
    threshold: float | None
    detail: str = ""
    kind: str = "criterion"  # criterion | trigger | report


def _check(exp: str, spec: dict[str, Any], root: Path, kind: str) -> CriterionResult:
    cid = str(spec.get("id", "?"))
    desc = str(spec.get("description", ""))
    op = str(spec.get("op", ">="))
    thr = spec.get("threshold")
    try:
        value = evaluate_expression(spec["value"], root)
    except MissingValue as e:
        return CriterionResult(exp, cid, desc, "MISSING", None, op, thr, str(e), kind)
    except (ValueError, KeyError, ZeroDivisionError) as e:
        return CriterionResult(exp, cid, desc, "ERROR", None, op, thr, str(e), kind)
    if kind == "report":
        return CriterionResult(exp, cid, desc, "INFO", value, op, thr, "", kind)
    if op not in _OPS or thr is None:
        return CriterionResult(exp, cid, desc, "ERROR", value, op, thr, f"bad op/threshold {op!r} {thr!r}", kind)
    ok = bool(_OPS[op](value, float(thr)))
    return CriterionResult(exp, cid, desc, "PASS" if ok else "FAIL", value, op, float(thr), "", kind)


def check_prereg(prereg: dict[str, Any], root: str | Path = ".") -> dict[str, Any]:
    """Evaluate every criterion, trigger and report metric. Returns verdicts + rows."""
    base = Path(root)
    rows: list[CriterionResult] = []
    verdicts: dict[str, str] = {}
    for exp, spec in (prereg.get("experiments") or {}).items():
        crit = [_check(exp, c, base, "criterion") for c in spec.get("criteria") or []]
        trig = [_check(exp, c, base, "trigger") for c in spec.get("triggers") or []]
        info = [_check(exp, c, base, "report") for c in spec.get("report") or []]
        rows += crit + trig + info
        if not crit and not info and spec.get("status"):
            verdicts[exp] = str(spec["status"])  # e.g. "not-started" for a conditional experiment
        elif not crit:
            verdicts[exp] = "reported" if any(r.status == "INFO" for r in info) else "incomplete"
        elif any(r.status == "FAIL" for r in crit):
            verdicts[exp] = "rejected"
        elif all(r.status == "PASS" for r in crit):
            verdicts[exp] = "accepted"
        else:
            verdicts[exp] = "incomplete"
    return {
        "version": prereg.get("version"),
        "registered": prereg.get("registered"),
        "verdicts": verdicts,
        "rows": [asdict(r) for r in rows],
    }


def to_markdown(result: dict[str, Any]) -> str:
    lines = [
        f"# Pre-registered criteria (version {result['version']}, registered {result['registered']})\n",
        "| experiment | verdict |\n|---|---|",
    ]
    lines += [f"| {e} | **{v}** |" for e, v in result["verdicts"].items()]
    lines.append("\n| exp | id | kind | value | test | status | note |\n|---|---|---|---|---|---|---|")
    for r in result["rows"]:
        val = "—" if r["value"] is None else f"{r['value']:.4g}"
        test = "" if r["kind"] == "report" else f"{r['op']} {r['threshold']}"
        lines.append(
            f"| {r['experiment']} | {r['id']} | {r['kind']} | {val} | {test} | {r['status']} | {r['detail']} |"
        )
    return "\n".join(lines) + "\n"
