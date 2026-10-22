"""Generate the code graph and the model graph from the repository itself.

    python tools/build_graphs.py            # writes docs/graphs/{code_graph,model_graph}.json,
                                            # docs/graphs/index.html and docs/GRAPHS.md

Code graph (static, from ``ast``; nothing is imported or executed):
  * module nodes with LOC, classes, functions, external dependencies
  * import edges, split into top-level and lazy (inside a function body)
  * function-level call edges resolved from imports and same-module definitions, plus a short,
    explicit list of protocol-dispatch edges that static analysis cannot see
  * test -> module edges

Model graph:
  * DialectHead traced with ``torch.fx`` + ``ShapeProp`` (real shapes, params, MACs, FP32 vs
    dynamic-INT8 serialized size)
  * the cascade's other models (IndicConformer, IndicTrans2) as a system graph whose every
    field carries a provenance tag, because their weights are gated / not downloaded here
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
PKG = "telugu_asr"
OUT = ROOT / "docs" / "graphs"

# Optional extras in pyproject.toml. A module importing one of these at top level cannot be
# imported on a code-only install; see tests/test_architecture.py.
HEAVY = {
    "torch",
    "torchaudio",
    "transformers",
    "nemo",
    "IndicTransToolkit",
    "silero_vad",
    "soundfile",
    "onnx",
    "onnxruntime",
    "sentencepiece",
    "peft",
    "psutil",
}

# Calls made through a Protocol-typed attribute. Static analysis cannot resolve them, so they
# are declared here and drawn as "dispatch" edges.
DISPATCH: list[tuple[str, str, str]] = [
    (
        "telugu_asr.cli:_cmd_translate",
        "telugu_asr.pipeline:TeluguSpeechTranslator.run_file",
        "pipe.run_file",
    ),
    (
        "telugu_asr.mt.base:SafeTranslator._prepare",
        "telugu_asr.text.glossary:Glossary.apply",
        "self.glossary.apply",
    ),
    (
        "telugu_asr.dialect.model:DialectClassifier.predict",
        "telugu_asr.dialect.model:DialectHead.features",
        "self.model.features",
    ),
    (
        "telugu_asr.dialect.model:DialectClassifier.predict",
        "telugu_asr.dialect.model:DialectHead.forward",
        "self.model(...)",
    ),
    (
        "telugu_asr.pipeline:TeluguSpeechTranslator.run",
        "telugu_asr.asr.indicconformer:HFIndicConformer.transcribe",
        "self.asr.transcribe",
    ),
    (
        "telugu_asr.pipeline:TeluguSpeechTranslator.run",
        "telugu_asr.asr.indicconformer:NeMoIndicConformer.transcribe",
        "self.asr.transcribe",
    ),
    (
        "telugu_asr.pipeline:TeluguSpeechTranslator.run",
        "telugu_asr.dialect.model:DialectClassifier.predict",
        "self.dialect.predict",
    ),
    (
        "telugu_asr.pipeline:TeluguSpeechTranslator.run",
        "telugu_asr.mt.base:SafeTranslator.translate",
        "self.translator.translate",
    ),
    (
        "telugu_asr.mt.base:SafeTranslator.translate_many",
        "telugu_asr.mt.indictrans2:IndicTrans2Translator.translate_batch",
        "self.inner.translate_batch",
    ),
    (
        "telugu_asr.mt.base:SafeTranslator._counter",
        "telugu_asr.mt.indictrans2:IndicTrans2Translator.count_tokens",
        "self.inner.count_tokens",
    ),
]


# ----------------------------------------------------------------------------------------------
# Code graph
# ----------------------------------------------------------------------------------------------
@dataclass
class Symbol:
    qualname: str
    kind: str  # class | function | method
    line: int
    doc: str = ""


@dataclass
class Module:
    name: str
    path: str
    package: str
    loc: int
    doc: str = ""
    symbols: list[Symbol] = field(default_factory=list)
    imports_top: set[str] = field(default_factory=set)
    imports_lazy: set[str] = field(default_factory=set)
    external_top: set[str] = field(default_factory=set)
    external_lazy: set[str] = field(default_factory=set)
    layer: int = 0
    order: int = 0


def _module_name(path: Path, base: Path) -> str:
    parts = list(path.relative_to(base).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _first_line(doc: str | None) -> str:
    return (doc or "").strip().split("\n", 1)[0].strip()


def _package_of(name: str) -> str:
    parts = name.split(".")
    if parts[0] == "tests":
        return "tests"
    return parts[1] if len(parts) > 2 else "core"


def _is_lazy(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    cur = parents.get(node)
    while cur is not None:
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return True
        cur = parents.get(cur)
    return False


def _resolve_internal(target: str, known: set[str]) -> str | None:
    """Longest known module prefix of a dotted import target."""
    parts = target.split(".")
    for i in range(len(parts), 0, -1):
        cand = ".".join(parts[:i])
        if cand in known:
            return cand
    return None


def _stdlib(name: str) -> bool:
    return name in sys.stdlib_module_names or name == "__future__"


class _CallCollector(ast.NodeVisitor):
    """Collect resolvable calls inside one function body."""

    def __init__(self, aliases: dict[str, str], local: set[str], cls: str | None, methods: set[str]) -> None:
        self.aliases = aliases  # local name -> "module:qualname" or "module"
        self.local = local  # top-level names defined in this module
        self.cls = cls
        self.methods = methods
        self.calls: list[tuple[str, int]] = []

    def visit_Call(self, node: ast.Call) -> None:
        f = node.func
        target: str | None = None
        if isinstance(f, ast.Name):
            target = self.aliases.get(f.id) or (f"@local:{f.id}" if f.id in self.local else None)
        elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
            base = f.value.id
            if base in ("self", "cls") and self.cls and f.attr in self.methods:
                target = f"@local:{self.cls}.{f.attr}"
            elif base in self.aliases:
                target = f"{self.aliases[base]}.{f.attr}"
            elif base in self.local:
                target = f"@local:{base}.{f.attr}"
        if target:
            self.calls.append((target, node.lineno))
        self.generic_visit(node)


def build_code_graph() -> dict[str, Any]:
    files = sorted((SRC / PKG).rglob("*.py")) + sorted((ROOT / "tests").glob("test_*.py"))
    trees: dict[str, tuple[Path, ast.Module, str]] = {}
    for p in files:
        base = SRC if p.is_relative_to(SRC) else ROOT
        text = p.read_text(encoding="utf-8")
        trees[_module_name(p, base)] = (p, ast.parse(text), text)
    known = set(trees)

    modules: dict[str, Module] = {}
    symbol_index: set[str] = set()
    raw_calls: list[tuple[str, str, int, str]] = []  # (caller, target, line, module)

    for name, (path, tree, text) in trees.items():
        parents: dict[ast.AST, ast.AST] = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                parents[child] = node
        mod = Module(
            name=name,
            path=str(path.relative_to(ROOT)),
            package=_package_of(name),
            loc=sum(1 for line in text.splitlines() if line.strip() and not line.strip().startswith("#")),
            doc=_first_line(ast.get_docstring(tree)),
        )
        aliases: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    top = a.name.split(".")[0]
                    lazy = _is_lazy(node, parents)
                    if top == PKG:
                        tgt = _resolve_internal(a.name, known)
                        if tgt and tgt != name:
                            (mod.imports_lazy if lazy else mod.imports_top).add(tgt)
                            aliases[a.asname or a.name] = tgt
                    elif not _stdlib(top):
                        (mod.external_lazy if lazy else mod.external_top).add(top)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                top = node.module.split(".")[0]
                lazy = _is_lazy(node, parents)
                if top == PKG:
                    for a in node.names:
                        full = f"{node.module}.{a.name}"
                        if full in known:  # imported a submodule
                            tgt = full
                            aliases[a.asname or a.name] = tgt
                        else:
                            tgt = _resolve_internal(node.module, known) or node.module
                            aliases[a.asname or a.name] = f"{tgt}:{a.name}"
                        if tgt != name:
                            (mod.imports_lazy if lazy else mod.imports_top).add(tgt)
                elif not _stdlib(top):
                    (mod.external_lazy if lazy else mod.external_top).add(top)
        mod.imports_lazy -= mod.imports_top
        mod.external_lazy -= mod.external_top

        local: set[str] = set()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                local.add(node.name)
                mod.symbols.append(Symbol(node.name, "function", node.lineno, _first_line(ast.get_docstring(node))))
                symbol_index.add(f"{name}:{node.name}")
            elif isinstance(node, ast.ClassDef):
                local.add(node.name)
                mod.symbols.append(Symbol(node.name, "class", node.lineno, _first_line(ast.get_docstring(node))))
                symbol_index.add(f"{name}:{node.name}")
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        q = f"{node.name}.{item.name}"
                        mod.symbols.append(Symbol(q, "method", item.lineno, _first_line(ast.get_docstring(item))))
                        symbol_index.add(f"{name}:{q}")

        def scan(
            fn: ast.AST,
            qual: str,
            cls: str | None,
            methods: set[str],
            *,
            _name: str = name,
            _aliases: dict[str, str] = aliases,
            _local: set[str] = local,
        ) -> None:
            col = _CallCollector(_aliases, _local, cls, methods)
            col.visit(fn)
            for tgt, line in col.calls:
                raw_calls.append((f"{_name}:{qual}", tgt, line, _name))

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                scan(node, node.name, None, set())
            elif isinstance(node, ast.ClassDef):
                methods = {i.name for i in node.body if isinstance(i, (ast.FunctionDef, ast.AsyncFunctionDef))}
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        scan(item, f"{node.name}.{item.name}", node.name, methods)
        modules[name] = mod

    # Resolve call targets to known symbols. "Class(...)" resolves to the class; a class symbol
    # with an __init__ also gets the __init__ edge implicitly via the class node.
    calls: set[tuple[str, str, str]] = set()
    for caller, tgt, _line, modname in raw_calls:
        if tgt.startswith("@local:"):
            full = f"{modname}:{tgt[7:]}"
        else:
            full = tgt
        if ":" not in full:  # module.attr call, e.g. telugu_asr.x.func via module alias
            m, _, attr = full.rpartition(".")
            full = f"{m}:{attr}"
        if f"{full}.__init__" in symbol_index:  # constructor call -> __init__
            full = f"{full}.__init__"
        if full in symbol_index and full != caller:
            calls.add((caller, full, "call"))
    for a, b, via in DISPATCH:
        if a in symbol_index and b in symbol_index:
            calls.add((a, b, f"dispatch:{via}"))

    # Drop empty package __init__ modules from the drawn graph (re-export only).
    def drawn(m: Module) -> bool:
        return not (m.path.endswith("__init__.py") and not m.symbols)

    nodes = [m for m in modules.values() if drawn(m) or m.name == PKG]
    nodes = [m for m in nodes if drawn(m)]
    names = {m.name for m in nodes}
    pkg_init_redirect = {
        m.name: m.name + ".base" for m in modules.values() if m.path.endswith("__init__.py") and m.symbols
    }
    edges: list[dict[str, Any]] = []
    for m in nodes:
        for kind, targets in (("top", m.imports_top), ("lazy", m.imports_lazy)):
            for t in sorted(targets):
                t2 = t if t in names else pkg_init_redirect.get(t)
                if t2 in names and t2 != m.name:
                    edges.append({"source": m.name, "target": t2, "kind": kind})

    _layout(nodes, edges)

    fn_edges = [
        {"source": a, "target": b, "kind": k.split(":")[0], "via": k.partition(":")[2]} for a, b, k in sorted(calls)
    ]
    inference_path = _bfs(
        "telugu_asr.cli:_cmd_translate", [(e["source"], e["target"]) for e in fn_edges if "tests" not in e["source"]]
    )
    cycles = _find_cycles({m.name for m in nodes}, [(e["source"], e["target"]) for e in edges])

    out_nodes = []
    for m in nodes:
        d = asdict(m)
        for k in ("imports_top", "imports_lazy", "external_top", "external_lazy"):
            d[k] = sorted(d[k])
        d["heavy_top"] = sorted(set(d["external_top"]) & HEAVY)
        out_nodes.append(d)
    src_nodes = [m for m in nodes if m.package != "tests"]
    return {
        "nodes": out_nodes,
        "edges": edges,
        "functions": sorted(symbol_index),
        "calls": fn_edges,
        "inference_path": inference_path,
        "cycles": cycles,
        "stats": {
            "modules": len(src_nodes),
            "tests": len(nodes) - len(src_nodes),
            "loc": sum(m.loc for m in src_nodes),
            "symbols": sum(len(m.symbols) for m in src_nodes),
            "import_edges": sum(1 for e in edges if not e["source"].startswith("tests")),
            "lazy_edges": sum(1 for e in edges if e["kind"] == "lazy" and not e["source"].startswith("tests")),
            "call_edges": sum(1 for e in fn_edges if not e["source"].startswith("tests")),
            "dispatch_edges": sum(1 for e in fn_edges if e["kind"] == "dispatch"),
        },
    }


def _layout(nodes: list[Module], edges: list[dict[str, Any]]) -> None:
    """Longest-path layering (foundations = 0) + barycenter ordering. Writes layer/order attrs."""
    deps: dict[str, set[str]] = defaultdict(set)
    nbrs: dict[str, set[str]] = defaultdict(set)
    for e in edges:
        deps[e["source"]].add(e["target"])
        nbrs[e["source"]].add(e["target"])
        nbrs[e["target"]].add(e["source"])
    memo: dict[str, int] = {}

    def depth(n: str, stack: frozenset[str] = frozenset()) -> int:
        if n in memo:
            return memo[n]
        if n in stack:
            return 0
        d = 0 if not deps[n] else 1 + max(depth(t, stack | {n}) for t in deps[n])
        memo[n] = d
        return d

    src = [m for m in nodes if m.package != "tests"]
    for m in src:
        m.layer = depth(m.name)
    top = max((m.layer for m in src), default=0)
    for m in nodes:
        if m.package == "tests":
            m.layer = top + 1
    layers: dict[int, list[Module]] = defaultdict(list)
    for m in nodes:
        layers[m.layer].append(m)
    pkg_rank = {
        p: i for i, p in enumerate(["core", "audio", "asr", "dialect", "text", "mt", "data", "eval", "quant", "tests"])
    }
    for lst in layers.values():
        lst.sort(key=lambda m: (pkg_rank.get(m.package, 99), m.name))
    pos = {m.name: i for lst in layers.values() for i, m in enumerate(lst)}
    for sweep in range(8):
        order = sorted(layers) if sweep % 2 == 0 else sorted(layers, reverse=True)
        for li in order:
            lst = layers[li]

            def bary(m: Module) -> float:
                ns = [pos[n] for n in nbrs[m.name] if n in pos]
                return sum(ns) / len(ns) if ns else pos[m.name]

            lst.sort(key=lambda m: (bary(m), pkg_rank.get(m.package, 99)))
            for i, m in enumerate(lst):
                pos[m.name] = i
    for m in nodes:
        m.order = pos[m.name]


def _bfs(start: str, edges: list[tuple[str, str]]) -> list[dict[str, Any]]:
    adj: dict[str, list[str]] = defaultdict(list)
    for a, b in edges:
        adj[a].append(b)
    seen = {start: 0}
    parent: dict[str, str | None] = {start: None}
    q = [start]
    while q:
        cur = q.pop(0)
        for nxt in sorted(adj[cur]):
            if nxt not in seen:
                seen[nxt] = seen[cur] + 1
                parent[nxt] = cur
                q.append(nxt)
    return [{"fn": f, "depth": d, "from": parent[f]} for f, d in sorted(seen.items(), key=lambda kv: (kv[1], kv[0]))]


def _find_cycles(names: set[str], edges: list[tuple[str, str]]) -> list[list[str]]:
    adj: dict[str, list[str]] = defaultdict(list)
    for a, b in edges:
        adj[a].append(b)
    cycles: list[list[str]] = []
    color: dict[str, int] = {}

    def dfs(n: str, path: list[str]) -> None:
        color[n] = 1
        for m in adj[n]:
            if color.get(m) == 1:
                cycles.append([*path[path.index(m) :], m])
            elif m not in color:
                dfs(m, [*path, m])
        color[n] = 2

    for n in sorted(names):
        if n not in color:
            dfs(n, [n])
    return cycles


# ----------------------------------------------------------------------------------------------
# Model graph
# ----------------------------------------------------------------------------------------------
def _module_desc(mod: Any) -> str:
    import torch.nn as nn

    if isinstance(mod, nn.Conv1d):
        return f"Conv1d({mod.in_channels}→{mod.out_channels}, k={mod.kernel_size[0]}, d={mod.dilation[0]})"
    if isinstance(mod, nn.Linear):
        return f"Linear({mod.in_features}→{mod.out_features})"
    if isinstance(mod, nn.BatchNorm1d):
        return f"BatchNorm1d({mod.num_features})"
    if isinstance(mod, nn.Dropout):
        return f"Dropout(p={mod.p})"
    return type(mod).__name__


def _macs(mod: Any, out_shape: list[int]) -> int:
    import torch.nn as nn

    if isinstance(mod, nn.Conv1d) and len(out_shape) == 3:
        b, cout, t = out_shape
        return b * cout * (mod.in_channels // mod.groups) * mod.kernel_size[0] * t
    if isinstance(mod, nn.Linear):
        lead = 1
        for s in out_shape[:-1]:
            lead *= s
        return lead * mod.in_features * mod.out_features
    return 0


def build_model_graph() -> dict[str, Any]:
    import torch
    from torch.fx import symbolic_trace
    from torch.fx.passes.shape_prop import ShapeProp

    sys.path.insert(0, str(SRC))
    from telugu_asr.dialect.model import DialectHead, DialectHeadConfig
    from telugu_asr.quant.dynamic import count_parameters, model_size_mb, quantize_linear_int8

    torch.manual_seed(0)
    cfg = DialectHeadConfig()
    model = DialectHead(cfg).eval()
    seconds = 3.0
    wav = torch.randn(1, int(seconds * cfg.sample_rate)) * 0.1
    feats = model.features(wav)  # builds the MelSpectrogram frontend
    mel = model.frontend
    mask = torch.ones(1, feats.shape[-1], dtype=torch.bool)

    trace_model = DialectHead(cfg).eval()
    trace_model.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("frontend.")})
    gm = symbolic_trace(trace_model)
    ShapeProp(gm).propagate(feats, mask)

    submods = dict(gm.named_modules())
    fx_nodes: list[dict[str, Any]] = []
    depth: dict[str, int] = {}
    for n in gm.graph.nodes:
        meta = n.meta.get("tensor_meta")
        shape = list(meta.shape) if meta is not None and hasattr(meta, "shape") else None
        ins = [a.name for a in n.all_input_nodes]
        depth[n.name] = 0 if not ins else 1 + max(depth[i] for i in ins)
        rec: dict[str, Any] = {
            "name": n.name,
            "op": n.op,
            "inputs": ins,
            "shape": shape,
            "layer": depth[n.name],
        }
        if n.op == "call_module":
            mod = submods[n.target]
            rec["target"] = n.target
            rec["desc"] = _module_desc(mod)
            rec["params"] = sum(p.numel() for p in mod.parameters(recurse=False))
            rec["macs"] = _macs(mod, shape or [])
        elif n.op in ("call_function", "call_method"):
            rec["target"] = getattr(n.target, "__name__", str(n.target))
            rec["desc"] = rec["target"]
            rec["params"] = 0
            rec["macs"] = 0
        else:
            rec["target"] = str(n.target)
            rec["desc"] = n.op
            rec["params"] = 0
            rec["macs"] = 0
        group = rec["target"].split(".")[0] if n.op == "call_module" else None
        if n.op == "call_module" and rec["target"].startswith("blocks."):
            group = ".".join(rec["target"].split(".")[:2])
        rec["group"] = group
        fx_nodes.append(rec)
    # Inline-traced AttentiveStatsPool ops get the "pool" group from their neighbours.
    for rec in fx_nodes:
        if rec["group"] is None and rec["op"] in ("call_function", "call_method"):
            rec["group"] = "pool"
    # Order nodes within each depth layer.
    by_layer: dict[int, int] = defaultdict(int)
    for rec in fx_nodes:
        rec["order"] = by_layer[rec["layer"]]
        by_layer[rec["layer"]] += 1

    groups: dict[str, dict[str, int]] = {}
    for name, mod in trace_model.named_children():
        if name == "frontend":
            continue
        if name == "blocks":
            for i, blk in enumerate(mod):
                groups[f"blocks.{i}"] = {"params": count_parameters(blk)}
        else:
            groups[name] = {"params": count_parameters(mod)}
    for g in groups:
        groups[g]["macs"] = sum(r["macs"] for r in fx_nodes if r["group"] == g)

    fp32_mb = model_size_mb(trace_model)
    int8_mb = model_size_mb(quantize_linear_int8(trace_model))
    n_linear = sum(1 for m in trace_model.modules() if isinstance(m, torch.nn.Linear))
    n_conv = sum(1 for m in trace_model.modules() if isinstance(m, torch.nn.Conv1d))
    lin_params = sum(p.numel() for m in trace_model.modules() if isinstance(m, torch.nn.Linear) for p in m.parameters())
    conv_params = sum(
        p.numel() for m in trace_model.modules() if isinstance(m, torch.nn.Conv1d) for p in m.parameters()
    )

    dialect = {
        "input": {"wav": list(wav.shape), "seconds": seconds, "sample_rate": cfg.sample_rate},
        "frontend": {
            "desc": f"MelSpectrogram(n_fft={mel.n_fft}, hop={mel.hop_length}, n_mels={mel.n_mels}) → log → CMN",
            "out_shape": list(feats.shape),
            "params": 0,
        },
        "config": asdict(cfg),
        "fx_nodes": fx_nodes,
        "groups": groups,
        "total_params": count_parameters(trace_model),
        "total_macs": sum(r["macs"] for r in fx_nodes),
        "size_fp32_mb": round(fp32_mb, 3),
        "size_dynamic_int8_mb": round(int8_mb, 3),
        "linear_layers": n_linear,
        "conv_layers": n_conv,
        "linear_params": lin_params,
        "conv_params": conv_params,
        "torch_version": torch.__version__,
    }
    return {"dialect_head": dialect, "system": SYSTEM_GRAPH}


# Every field below says where it came from:
#   code    - read from this repository (configs/, src/)
#   traced  - measured by this script (torch.fx / ShapeProp)
#   card    - Hugging Face model card (fetched 2026-10-16)
#   doc     - project knowledge-base audit (key in brackets)
#   missing - not retrieved; do not fill in from memory
SYSTEM_GRAPH: dict[str, Any] = {
    "lanes": ["Audio", "Recognition", "Dialect", "Text guard", "Translation", "Output"],
    "nodes": [
        {
            "id": "wav",
            "lane": 0,
            "col": 0,
            "label": "Waveform",
            "kind": "dsp",
            "facts": [["float32 (T,), 16 kHz mono, any input SR resampled", "code"]],
            "module": "telugu_asr.audio.io",
        },
        {
            "id": "vad",
            "lane": 0,
            "col": 1,
            "label": "VAD + split",
            "kind": "dsp",
            "facts": [
                ["energy (−40 dB rel. peak) or Silero", "code"],
                ["segments ≤ 20 s, ≥ 0.3 s", "code"],
            ],
            "module": "telugu_asr.audio.vad",
        },
        {
            "id": "enc",
            "lane": 1,
            "col": 2,
            "label": "IndicConformer encoder",
            "kind": "neural",
            "facts": [
                ["Conformer, hybrid CTC + RNNT, 22 languages", "card"],
                ["600M parameters (multilingual)", "card"],
                ["layers, d_model, heads, subsampling: not stated on card", "missing"],
                ["Telugu-only checkpoint size: not verified", "missing"],
                ["no Telugu WER on card; Hindi 13.2 on Vaani [asr-architecture-audit]", "doc"],
            ],
            "module": "telugu_asr.asr.indicconformer",
        },
        {
            "id": "ctc",
            "lane": 1,
            "col": 3,
            "label": "CTC head",
            "kind": "neural",
            "facts": [["selected by asr.decoder: ctc", "code"], ["vocabulary size: not stated", "missing"]],
            "module": "telugu_asr.asr.indicconformer",
        },
        {
            "id": "rnnt",
            "lane": 1,
            "col": 4,
            "label": "RNNT head",
            "kind": "neural",
            "facts": [["selected by asr.decoder: rnnt", "code"], ["prediction/joint sizes: not stated", "missing"]],
            "module": "telugu_asr.asr.indicconformer",
        },
        {
            "id": "mel",
            "lane": 2,
            "col": 1,
            "label": "Log-mel frontend",
            "kind": "dsp",
            "facts": [["80 mels, 25 ms / 10 ms, per-utterance mean norm", "traced"]],
            "module": "telugu_asr.dialect.model",
        },
        {
            "id": "did",
            "lane": 2,
            "col": 2,
            "label": "DialectHead",
            "kind": "neural",
            "facts": [["see layer graph below (traced)", "traced"], ["untrained: no checkpoint yet", "code"]],
            "module": "telugu_asr.dialect.model",
            "traced": True,
        },
        {
            "id": "norm",
            "lane": 3,
            "col": 5,
            "label": "Normalize",
            "kind": "text",
            "facts": [
                ["NFC, Telugu digits → ASCII, danda → '. ', ZWJ kept", "code"],
                ["optional MT-only canonicalisation: nasal + virama → anusvara, rejoin suffixes (E8)", "code"],
            ],
            "module": "telugu_asr.text.normalize",
        },
        {
            "id": "protect",
            "lane": 3,
            "col": 6,
            "label": "Protect + glossary",
            "kind": "text",
            "facts": [
                ["{var}, %s, tags, URLs → XPH<n>X", "code"],
                ["glossary suffix mode attach | separate | swallow (E2); stem variants; ZWJ/ZWNJ-blind", "code"],
            ],
            "module": "telugu_asr.text.placeholders",
        },
        {
            "id": "chunk",
            "lane": 3,
            "col": 7,
            "label": "Chunk",
            "kind": "text",
            "facts": [["≤ 256 source tokens per chunk", "code"]],
            "module": "telugu_asr.text.chunking",
        },
        {
            "id": "ip",
            "lane": 4,
            "col": 7,
            "label": "IndicProcessor",
            "kind": "text",
            "facts": [
                ["tel_Telu → eng_Latn / hin_Deva tags + script normalisation", "code"],
                ["Telugu transliterated to Devanagari before SentencePiece (IndicTransToolkit 1.1.1)", "code"],
            ],
            "module": "telugu_asr.mt.indictrans2",
        },
        {
            "id": "it2",
            "lane": 4,
            "col": 8,
            "label": "IndicTrans2-Dist",
            "kind": "neural",
            "facts": [
                ["Transformer encoder–decoder (no architectural novelty) [translation-model-audit]", "doc"],
                ["te→en: indic-en-dist-200M, 211.78M params, 37.5% in embeddings [agglutination-mt-research]", "doc"],
                ["Dist: 18 + 18 layers, d = 512, FFN 2048, 8 heads; vocab 122,706 src / 32,296 tgt", "doc"],
                ["te→hi: indic-indic-dist-320M, 320.86M (config) vs ~350M (IT2 paper), unreconciled", "doc"],
                ["IT2-Dist te→en IN22-Gen 63.0 chrF++ (teacher 64.8) [agglutination-mt-research]", "doc"],
                ["teacher 1.1B: 18 + 18 layers, d = 1024, FFN 8192 [translation-model-audit]", "doc"],
                ["community INT8 ONNX 257 MB, RAM < 300 MB [translation-model-audit]", "doc"],
            ],
            "module": "telugu_asr.mt.indictrans2",
        },
        {
            "id": "beam",
            "lane": 4,
            "col": 9,
            "label": "Beam search",
            "kind": "text",
            "facts": [["num_beams 5, max_new_tokens 256, optional dynamic INT8", "code"]],
            "module": "telugu_asr.mt.indictrans2",
        },
        {
            "id": "restore",
            "lane": 5,
            "col": 9,
            "label": "Restore",
            "kind": "text",
            "facts": [["missing sentinels appended + warned, never dropped", "code"]],
            "module": "telugu_asr.text.placeholders",
        },
        {
            "id": "out",
            "lane": 5,
            "col": 10,
            "label": "PipelineResult",
            "kind": "io",
            "facts": [["telugu, translation, dialect, warnings, timings_ms", "code"]],
            "module": "telugu_asr.types",
        },
    ],
    "edges": [
        ["wav", "vad", "float32 (T,)"],
        ["vad", "enc", "(1, ≤320k)"],
        ["enc", "ctc", "frames"],
        ["enc", "rnnt", "frames"],
        ["ctc", "norm", "str / chunk"],
        ["rnnt", "norm", "str / chunk"],
        ["wav", "mel", "(1, T)"],
        ["mel", "did", "(1, 80, F)"],
        ["did", "out", "(label, conf)"],
        ["norm", "protect", "str"],
        ["protect", "chunk", "str + table"],
        ["chunk", "ip", "list[str]"],
        ["ip", "it2", "(B, ≤256)"],
        ["it2", "beam", "logits"],
        ["beam", "restore", "list[str]"],
        ["restore", "out", "str"],
    ],
}


# ----------------------------------------------------------------------------------------------
# Writers
# ----------------------------------------------------------------------------------------------
def _short(name: str) -> str:
    return name.replace(f"{PKG}.", "")


def mermaid_code(code: dict[str, Any]) -> str:
    lines = ["flowchart LR"]
    by_pkg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for n in code["nodes"]:
        if n["package"] != "tests":
            by_pkg[n["package"]].append(n)
    ids = {n["name"]: f"m{i}" for i, n in enumerate(code["nodes"])}
    for pkg, ns in sorted(by_pkg.items()):
        lines.append(f"  subgraph {pkg}")
        for n in ns:
            lines.append(f'    {ids[n["name"]]}["{_short(n["name"])}<br/>{n["loc"]} loc"]')
        lines.append("  end")
    for e in code["edges"]:
        if e["source"].startswith("tests"):
            continue
        arrow = "-.->" if e["kind"] == "lazy" else "-->"
        lines.append(f"  {ids[e['source']]} {arrow} {ids[e['target']]}")
    return "\n".join(lines)


def mermaid_dialect(model: dict[str, Any]) -> str:
    d = model["dialect_head"]
    lines = ["flowchart TB", f'  wav["wav {tuple(d["input"]["wav"])}"]', f'  fe["{d["frontend"]["desc"]}"]']
    lines.append("  wav --> fe")
    for n in d["fx_nodes"]:
        label = n["desc"] if n["op"] != "placeholder" else n["name"]
        shape = "" if n["shape"] is None else f"<br/>{tuple(n['shape'])}"
        lines.append(f'  {n["name"]}["{label}{shape}"]')
    lines.append("  fe --> feats")
    for n in d["fx_nodes"]:
        for i in n["inputs"]:
            lines.append(f"  {i} --> {n['name']}")
    return "\n".join(lines)


def write_markdown(code: dict[str, Any], model: dict[str, Any], meta: dict[str, Any]) -> str:
    s = code["stats"]
    d = model["dialect_head"]
    lazy_heavy = sorted(
        {(n["name"], x) for n in code["nodes"] for x in n["external_lazy"] if x in HEAVY}, key=lambda t: t[0]
    )
    path = "\n".join(
        f"{'  ' * p['depth']}- `{p['fn'].replace(PKG + '.', '')}`" for p in code["inference_path"] if p["depth"] <= 5
    )
    rows = "\n".join(
        f"| `{g}` | {v['params']:,} | {v['macs']:,} |" for g, v in d["groups"].items() if v["params"] or v["macs"]
    )
    return f"""# Code and model graphs

Generated by `python tools/build_graphs.py` at commit `{meta["commit"]}` ({meta["generated"]}).
Interactive viewer: `docs/graphs/index.html`. Raw data: `docs/graphs/*.json`.

## Code graph

{s["modules"]} modules, {s["loc"]:,} non-blank lines, {s["symbols"]} classes/functions/methods,
{s["import_edges"]} internal import edges ({s["lazy_edges"]} lazy), {s["call_edges"]} resolved call edges
({s["dispatch_edges"]} protocol dispatch). Import cycles: {len(code["cycles"])}.
Dashed arrows are imports made inside a function body.

```mermaid
{mermaid_code(code)}
```

Heavy optional dependencies imported lazily (so the text/eval stack runs on a code-only install):
{", ".join(f"`{_short(m)}` → {x}" for m, x in lazy_heavy)}.

### Inference call path (`telugu-asr translate`, depth ≤ 5)

{path}

## Model graph

### DialectHead (traced with torch.fx, input {d["input"]["seconds"]:.0f} s)

Total parameters **{d["total_params"]:,}**, MACs per {d["input"]["seconds"]:.0f} s clip **{d["total_macs"]:,}**
(Conv1d and Linear only). Serialized size FP32 {d["size_fp32_mb"]} MB, after dynamic INT8
{d["size_dynamic_int8_mb"]} MB: dynamic quantization only touches the {d["linear_layers"]} Linear layers
({d["linear_params"]:,} params); the {d["conv_layers"]} Conv1d layers ({d["conv_params"]:,} params) stay FP32.

| group | params | MACs |
|---|---|---|
{rows}

```mermaid
{mermaid_dialect(model)}
```

### Cascade

IndicConformer and IndicTrans2 are not traced here (gated / not downloaded). Their facts carry a
provenance tag in `model_graph.json`; fields marked `missing` were not retrievable.
"""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        commit = "unknown"
    meta = {"commit": commit, "generated": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")}
    code = build_code_graph()
    code["meta"] = meta
    model = build_model_graph()
    model["meta"] = meta
    (OUT / "code_graph.json").write_text(json.dumps(code, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "model_graph.json").write_text(json.dumps(model, ensure_ascii=False, indent=1), encoding="utf-8")
    (ROOT / "docs" / "GRAPHS.md").write_text(write_markdown(code, model, meta), encoding="utf-8")
    template = (ROOT / "tools" / "graph_viewer.html").read_text(encoding="utf-8")
    payload = json.dumps({"code": code, "model": model}, ensure_ascii=False).replace("</", "<\\/")
    (OUT / "index.html").write_text(template.replace("/*__GRAPH_DATA__*/null", payload), encoding="utf-8")
    s = code["stats"]
    print(
        f"code: {s['modules']} modules, {s['import_edges']} import edges, {s['call_edges']} call edges, "
        f"cycles={len(code['cycles'])}"
    )
    d = model["dialect_head"]
    print(
        f"model: DialectHead {d['total_params']:,} params, {d['total_macs']:,} MACs, "
        f"{d['size_fp32_mb']} MB fp32 -> {d['size_dynamic_int8_mb']} MB dyn-int8"
    )


if __name__ == "__main__":
    main()
