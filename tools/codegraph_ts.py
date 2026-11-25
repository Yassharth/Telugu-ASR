"""Tree-sitter code graph for this repository: AST -> NetworkX -> JSON / GraphML / Cypher / Mermaid.

    pip install tree-sitter tree-sitter-python networkx
    python tools/codegraph_ts.py                       # writes docs/graphs/ts/*
    python tools/codegraph_ts.py --out /tmp/graphs     # elsewhere

Nothing is imported or executed; every node and edge comes from the parse tree.

Nodes
  module, class, function, method, command (a ``telugu-asr <cmd>`` subcommand), external (third-party
  top-level package). Each carries file, line span, non-blank LOC, first docstring line, signature,
  decorators and McCabe complexity (1 + decision points, nested defs excluded).

Edges
  contains      module -> class/function, class -> method
  imports       module -> module / external        (attr ``lazy``: import inside a function body)
  inherits      class -> class                     (internal bases; external bases kept on the node)
  implements    class -> Protocol class            (structural: has every protocol method)
  calls         function -> function               (attr ``via``: direct | self | typed | classref |
                                                    protocol)
  dispatches    protocol method -> implementing method (what a ``protocol`` call can reach at runtime)
  instantiates  function -> class                  (constructor call)
  uses_type     function -> class                  (parameter / return annotations)
  invokes       command -> function                (``set_defaults(fn=...)``)

Call resolution, in order: function-local imports and variables (parameter annotations,
``x = C(...)``, ``x: T = ...``, ``x = f(...)`` with an annotated return), module definitions,
module imports (following package ``__init__`` re-exports), ``self.attr`` types collected from
class annotations and ``__init__`` assignments, then the internal MRO. Unresolved calls (builtins,
third-party methods, untyped receivers) are counted, not guessed.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import networkx as nx
import tree_sitter_python as tsp
from tree_sitter import Language, Node, Parser

ROOT = Path(__file__).resolve().parents[1]
PKG = "telugu_asr"
PARSER = Parser(Language(tsp.language()))

DECISIONS = {
    "if_statement",
    "elif_clause",
    "for_statement",
    "while_statement",
    "except_clause",
    "conditional_expression",
    "boolean_operator",
    "if_clause",  # comprehension filter
    "case_clause",
    "for_in_clause",
}
SCOPES = {"function_definition", "class_definition", "lambda"}
BUILTIN_TYPES = {"str", "int", "float", "bool", "bytes", "None", "list", "dict", "tuple", "set", "Any", "object"}


# --------------------------------------------------------------------------------------- model
@dataclass
class GNode:
    id: str
    kind: str
    name: str
    module: str = ""
    package: str = ""
    layer: str = "src"  # src | tests | tools | cli | external
    file: str = ""
    line: int = 0
    end_line: int = 0
    loc: int = 0
    doc: str = ""
    signature: str = ""
    decorators: list[str] = field(default_factory=list)
    bases: list[str] = field(default_factory=list)
    attrs: list[str] = field(default_factory=list)  # "name: Type"
    complexity: int = 0
    is_protocol: bool = False
    is_dataclass: bool = False
    returns: str = ""


@dataclass
class GEdge:
    src: str
    dst: str
    kind: str
    lazy: bool = False
    via: str = ""
    line: int = 0


@dataclass
class CallSite:
    """One call inside a function body, with its enclosing control-flow blocks (for sequence diagrams)."""

    expr: Node
    line: int
    blocks: tuple[tuple[str, str], ...]  # ((kind, label), ...) outermost first


@dataclass
class FuncInfo:
    node: GNode
    ts: Node
    cls: str | None  # class qualname for methods
    params: dict[str, str]  # name -> annotation text
    local_imports: dict[str, str]
    calls: list[CallSite] = field(default_factory=list)
    refs: list[Node] = field(default_factory=list)  # functions used as values (callbacks, defaults, keys)


@dataclass
class ModInfo:
    name: str
    path: Path
    layer: str
    tree: Any
    src: bytes
    imports: dict[str, str] = field(default_factory=dict)  # local alias -> qualified target
    defs: dict[str, str] = field(default_factory=dict)  # local name -> node id


# --------------------------------------------------------------------------------------- utils
def text(n: Node | None) -> str:
    return "" if n is None else n.text.decode("utf-8")


def is_value_ref(x: Node) -> bool:
    """Identifier/attribute used as a value (not called, not a binding target, not an attribute part)."""
    p = x.parent
    if p is None:
        return False
    if p.type == "call" and p.child_by_field_name("function") == x:
        return False
    if p.type == "attribute":
        return False  # part of a longer dotted expression (handled at the top attribute)
    if p.type in ("keyword_argument",) and p.child_by_field_name("name") == x:
        return False
    if p.type in ("assignment", "augmented_assignment") and p.child_by_field_name("left") == x:
        return False
    if p.type in ("parameters", "default_parameter", "typed_parameter", "typed_default_parameter", "lambda_parameters"):
        return p.type in ("default_parameter", "typed_default_parameter") and p.child_by_field_name("value") == x
    if p.type in ("for_statement", "for_in_clause") and p.child_by_field_name("left") == x:
        return False
    if p.type in ("type", "generic_type", "import_from_statement", "aliased_import", "dotted_name", "global_statement"):
        return False
    return True


def nonblank(src: bytes, a: int, b: int) -> int:
    lines = src.decode("utf-8").splitlines()[a : b + 1]
    return sum(1 for ln in lines if ln.strip() and not ln.strip().startswith("#"))


def docstring(body: Node | None) -> str:
    if body is None:
        return ""
    for ch in body.named_children:
        if ch.type == "expression_statement" and ch.named_children and ch.named_children[0].type == "string":
            raw = text(ch.named_children[0]).strip("rbuRBU")
            raw = raw.strip("\"'").strip()
            return raw.splitlines()[0].strip() if raw else ""
        if ch.type != "comment":
            break
    return ""


def complexity(fn: Node) -> int:
    count = 1
    stack = list(fn.child_by_field_name("body").named_children) if fn.child_by_field_name("body") else []
    while stack:
        n = stack.pop()
        if n.type in ("function_definition", "class_definition"):
            continue
        if n.type in DECISIONS:
            count += 1
        stack.extend(n.named_children)
    return count


def decorators_of(n: Node) -> list[str]:
    p = n.parent
    if p is not None and p.type == "decorated_definition":
        return [text(d).lstrip("@").split("(")[0] for d in p.named_children if d.type == "decorator"]
    return []


def def_line_span(n: Node) -> tuple[int, int]:
    p = n.parent if n.parent is not None and n.parent.type == "decorated_definition" else n
    return p.start_point[0], p.end_point[0]


def ann_names(ann: str) -> list[str]:
    """Candidate class names inside an annotation: ``Glossary | None`` -> [Glossary]."""
    ann = ann.strip().strip("\"'")
    m = re.fullmatch(r"(?:Optional|typing\.Optional)\[(.*)\]", ann)
    if m:
        ann = m.group(1)
    out = []
    for part in ann.split("|"):
        part = part.strip()
        if not part or part in BUILTIN_TYPES:
            continue
        if "[" in part:  # list[X] / dict[...] -> no single receiver type
            continue
        out.append(part)
    return out


def module_name(path: Path) -> tuple[str, str]:
    rel = path.relative_to(ROOT)
    parts = list(rel.with_suffix("").parts)
    if parts[0] == "src":
        parts = parts[1:]
        layer = "src"
    else:
        layer = parts[0]  # tests | tools
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts), layer


def package_of(mod: str) -> str:
    parts = mod.split(".")
    if parts[0] != PKG:
        return parts[0]
    if len(parts) == 1:
        return "core"
    if parts[1] in ("cli", "cli_mt", "cli_ablation"):
        return "cli"
    if parts[1] == "pipeline":
        return "pipeline"
    return parts[1] if len(parts) > 2 or (ROOT / "src" / PKG / parts[1]).is_dir() else "core"


# --------------------------------------------------------------------------------------- graph builder
class Builder:
    def __init__(self) -> None:
        self.mods: dict[str, ModInfo] = {}
        self.nodes: dict[str, GNode] = {}
        self.edges: list[GEdge] = []
        self.funcs: dict[str, FuncInfo] = {}
        self.class_attrs: dict[str, dict[str, str]] = defaultdict(dict)  # class id -> attr -> annotation
        self.class_methods: dict[str, dict[str, str]] = defaultdict(dict)  # class id -> method -> id
        self.class_bases: dict[str, list[str]] = defaultdict(list)  # class id -> resolved internal base ids
        self.unresolved: Counter[str] = Counter()
        self.ext_used: dict[str, set[str]] = defaultdict(set)
        self.commands: dict[str, str] = {}
        self._module_refs: dict[str, list[Node]] = {}
        self._env_cache: dict[str, dict[str, str]] = {}

    # ---- pass 0: discover files
    def load(self, dirs: list[Path]) -> None:
        for d in dirs:
            for path in sorted(d.rglob("*.py")):
                if "__pycache__" in path.parts or path.resolve() == Path(__file__).resolve():
                    continue  # skip caches and this generator itself
                name, layer = module_name(path)
                src = path.read_bytes()
                self.mods[name] = ModInfo(name, path, layer, PARSER.parse(src), src)

    # ---- pass 1: definitions and imports
    def collect(self) -> None:
        for m in self.mods.values():
            root = m.tree.root_node
            mid = m.name
            self.nodes[mid] = GNode(
                id=mid,
                kind="module",
                name=mid.split(".")[-1] if "." in mid else mid,
                module=mid,
                package=package_of(mid),
                layer=m.layer,
                file=str(m.path.relative_to(ROOT)),
                line=1,
                end_line=root.end_point[0] + 1,
                loc=nonblank(m.src, 0, root.end_point[0]),
                doc=docstring(root),
            )
            for ch in root.named_children:
                self._top(m, ch)
            m_refs: list[Node] = []
            for ch in root.named_children:
                if ch.type == "expression_statement":
                    stack = [ch]
                    while stack:
                        x = stack.pop()
                        if x.type in ("identifier",) and is_value_ref(x):
                            m_refs.append(x)
                        stack.extend(x.named_children)
            self._module_refs[mid] = m_refs

    def _resolve_relative(self, m: ModInfo, rel: str) -> str:
        dots = len(rel) - len(rel.lstrip("."))
        rest = rel.lstrip(".")
        base = m.name.split(".")
        is_pkg = m.path.name == "__init__.py"
        base = base if is_pkg else base[:-1]
        if dots > 1:
            base = base[: len(base) - (dots - 1)]
        return ".".join([*base, rest] if rest else base)

    def _imports_from(self, m: ModInfo, n: Node) -> dict[str, str]:
        out: dict[str, str] = {}
        if n.type == "import_statement":
            for ch in n.named_children:
                if ch.type == "dotted_name":
                    out[text(ch).split(".")[0]] = text(ch).split(".")[0]
                    out["__full__:" + text(ch)] = text(ch)
                elif ch.type == "aliased_import":
                    out[text(ch.child_by_field_name("alias"))] = text(ch.child_by_field_name("name"))
        elif n.type == "import_from_statement":
            modn = n.child_by_field_name("module_name")
            mod = text(modn)
            if mod.startswith("."):
                mod = self._resolve_relative(m, mod)
            for ch in n.named_children:
                if ch is modn:
                    continue
                if ch.type == "dotted_name":
                    out[text(ch)] = f"{mod}.{text(ch)}"
                elif ch.type == "aliased_import":
                    out[text(ch.child_by_field_name("alias"))] = f"{mod}.{text(ch.child_by_field_name('name'))}"
                elif ch.type == "wildcard_import":
                    out["*" + mod] = mod
        if m.layer != "src":  # tests/tools import siblings by bare name (pytest rootdir / sys.path)
            for k, v in out.items():
                head = v.split(".")[0]
                if head not in self.mods and f"{m.layer}.{head}" in self.mods:
                    out[k] = f"{m.layer}.{v}"
        return out

    def _top(self, m: ModInfo, ch: Node) -> None:
        inner = ch
        if ch.type == "decorated_definition":
            inner = ch.child_by_field_name("definition")
        if inner.type in ("import_statement", "import_from_statement"):
            imp = self._imports_from(m, inner)
            m.imports.update({k: v for k, v in imp.items() if not k.startswith("__full__")})
            self._record_import_edges(m, imp, lazy=False, line=inner.start_point[0] + 1)
        elif inner.type == "class_definition":
            self._class(m, inner)
        elif inner.type == "function_definition":
            self._function(m, inner, None)
        elif inner.type == "if_statement":  # TYPE_CHECKING / guarded imports
            for sub in inner.named_children:
                if sub.type == "block":
                    for s in sub.named_children:
                        self._top(m, s)

    def _record_import_edges(self, m: ModInfo, imp: dict[str, str], lazy: bool, line: int) -> None:
        for k, target in imp.items():
            if k.startswith("__full__"):
                continue
            top = target.split(".")[0]
            if top in (PKG, "tests", "tools"):
                tmod = target
                while tmod and tmod not in self.mods:
                    tmod = tmod.rsplit(".", 1)[0] if "." in tmod else ""
                if tmod and tmod != m.name:
                    self.edges.append(GEdge(m.name, tmod, "imports", lazy=lazy, line=line))
            elif top not in ("__future__",) and top not in STDLIB:
                self.ext_used[top].add(m.name)
                self.edges.append(GEdge(m.name, "ext:" + top, "imports", lazy=lazy, line=line))

    def _class(self, m: ModInfo, n: Node) -> None:
        name = text(n.child_by_field_name("name"))
        cid = f"{m.name}.{name}"
        a, b = def_line_span(n)
        sup = n.child_by_field_name("superclasses")
        bases = [text(x) for x in sup.named_children if x.type != "keyword_argument"] if sup else []
        decos = decorators_of(n)
        body = n.child_by_field_name("body")
        node = GNode(
            id=cid,
            kind="class",
            name=name,
            module=m.name,
            package=package_of(m.name),
            layer=m.layer,
            file=str(m.path.relative_to(ROOT)),
            line=a + 1,
            end_line=b + 1,
            loc=nonblank(m.src, a, b),
            doc=docstring(body),
            decorators=decos,
            bases=bases,
            is_protocol=any(x.split("[")[0].endswith("Protocol") for x in bases),
            is_dataclass=any(d.endswith("dataclass") for d in decos),
        )
        self.nodes[cid] = node
        m.defs[name] = cid
        self.edges.append(GEdge(m.name, cid, "contains"))
        for ch in body.named_children if body else []:
            inner = ch.child_by_field_name("definition") if ch.type == "decorated_definition" else ch
            if inner.type == "function_definition":
                self._function(m, inner, cid)
            elif inner.type == "expression_statement" and inner.named_children:
                st = inner.named_children[0]
                if st.type == "assignment" and st.child_by_field_name("type") is not None:
                    left = text(st.child_by_field_name("left"))
                    ann = text(st.child_by_field_name("type"))
                    self.class_attrs[cid][left] = ann
                    node.attrs.append(f"{left}: {ann}")

    def _function(self, m: ModInfo, n: Node, cls: str | None) -> None:
        name = text(n.child_by_field_name("name"))
        fid = f"{cls}.{name}" if cls else f"{m.name}.{name}"
        a, b = def_line_span(n)
        params_node = n.child_by_field_name("parameters")
        params: dict[str, str] = {}
        for p in params_node.named_children if params_node else []:
            if p.type in ("typed_parameter", "typed_default_parameter"):
                pname = text(p.child_by_field_name("name") or p.named_children[0])
                params[pname.lstrip("*")] = text(p.child_by_field_name("type"))
            elif p.type in ("identifier",):
                params[text(p)] = ""
            elif p.type == "default_parameter":
                params[text(p.child_by_field_name("name"))] = ""
        ret = text(n.child_by_field_name("return_type"))
        sig = f"{name}{text(params_node)}" + (f" -> {ret}" if ret else "")
        node = GNode(
            id=fid,
            kind="method" if cls else "function",
            name=name,
            module=m.name,
            package=package_of(m.name),
            layer=m.layer,
            file=str(m.path.relative_to(ROOT)),
            line=a + 1,
            end_line=b + 1,
            loc=nonblank(m.src, a, b),
            doc=docstring(n.child_by_field_name("body")),
            signature=re.sub(r"\s+", " ", sig),
            decorators=decorators_of(n),
            complexity=complexity(n),
            returns=ret,
        )
        self.nodes[fid] = node
        if cls:
            self.class_methods[cls][name] = fid
            self.edges.append(GEdge(cls, fid, "contains"))
        else:
            m.defs[name] = fid
            self.edges.append(GEdge(m.name, fid, "contains"))
        info = FuncInfo(node, n, cls, params, {})
        self.funcs[fid] = info
        for p in params_node.named_children if params_node else []:
            if p.type in ("default_parameter", "typed_default_parameter"):
                self._scan_expr(info, p.child_by_field_name("value"), ())
        self._scan_body(m, info, n.child_by_field_name("body"), ())
        if cls and name == "__init__":
            self._init_attrs(info)

    def _scan_body(self, m: ModInfo, info: FuncInfo, n: Node | None, blocks: tuple[tuple[str, str], ...]) -> None:
        """Collect call sites (with control-flow context) and function-local imports."""
        if n is None:
            return
        for ch in n.named_children:
            t = ch.type
            if t in ("function_definition", "class_definition"):
                # nested defs: their calls are attributed to the enclosing function
                self._scan_body(m, info, ch.child_by_field_name("body"), blocks)
                continue
            if t in ("import_statement", "import_from_statement"):
                imp = self._imports_from(m, ch)
                info.local_imports.update({k: v for k, v in imp.items() if not k.startswith("__full__")})
                self._record_import_edges(m, imp, lazy=True, line=ch.start_point[0] + 1)
                continue
            if t == "if_statement":
                cond = text(ch.child_by_field_name("condition"))
                self._scan_expr(info, ch.child_by_field_name("condition"), blocks)
                self._scan_body(m, info, ch.child_by_field_name("consequence"), (*blocks, ("opt", cond)))
                for alt in ch.children_by_field_name("alternative"):
                    if alt.type == "elif_clause":
                        c2 = text(alt.child_by_field_name("condition"))
                        self._scan_body(m, info, alt.child_by_field_name("consequence"), (*blocks, ("opt", c2)))
                    else:
                        self._scan_body(
                            m, info, alt.child_by_field_name("body") or alt, (*blocks, ("opt", f"not ({cond})"))
                        )
                continue
            if t in ("for_statement", "while_statement"):
                head = (
                    text(ch.child_by_field_name("left")) + " in " + text(ch.child_by_field_name("right"))
                    if t == "for_statement"
                    else text(ch.child_by_field_name("condition"))
                )
                self._scan_expr(info, ch.child_by_field_name("right") or ch.child_by_field_name("condition"), blocks)
                self._scan_body(m, info, ch.child_by_field_name("body"), (*blocks, ("loop", head)))
                continue
            if t == "try_statement":
                self._scan_body(m, info, ch.child_by_field_name("body"), (*blocks, ("try", "try")))
                for h in ch.named_children:
                    if h.type == "except_clause":
                        label = (
                            text(h.named_children[0])
                            if h.named_children and h.named_children[0].type != "block"
                            else "except"
                        )
                        blk = next((c for c in h.named_children if c.type == "block"), None)
                        self._scan_body(m, info, blk, (*blocks, ("except", label)))
                    elif h.type == "finally_clause":
                        self._scan_body(m, info, h.named_children[-1], blocks)
                continue
            if t in ("with_statement",):
                self._scan_expr(info, ch.named_children[0], blocks)
                self._scan_body(m, info, ch.child_by_field_name("body"), blocks)
                continue
            if t == "block":
                self._scan_body(m, info, ch, blocks)
                continue
            self._scan_expr(info, ch, blocks)

    def _scan_expr(self, info: FuncInfo, n: Node | None, blocks: tuple[tuple[str, str], ...]) -> None:
        if n is None:
            return
        stack = [n]
        found: list[Node] = []
        while stack:
            x = stack.pop()
            if x.type in ("function_definition", "class_definition"):
                continue
            if x.type == "call":
                found.append(x)
            elif x.type in ("identifier", "attribute") and is_value_ref(x):
                info.refs.append(x)
                if x.type == "attribute":
                    continue
            stack.extend(x.named_children)
        # inner calls (arguments) finish first: order by end position
        for c in sorted(found, key=lambda c: c.end_byte):
            info.calls.append(CallSite(c, c.start_point[0] + 1, blocks))

    def _init_attrs(self, info: FuncInfo) -> None:
        cls = info.cls
        assert cls is not None
        stack = [info.ts.child_by_field_name("body")]
        while stack:
            x = stack.pop()
            if x is None:
                continue
            if x.type == "assignment":
                left = x.child_by_field_name("left")
                right = x.child_by_field_name("right")
                ann = text(x.child_by_field_name("type"))
                if left is not None and left.type == "attribute" and text(left.child_by_field_name("object")) == "self":
                    attr = text(left.child_by_field_name("attribute"))
                    if ann:
                        self.class_attrs[cls][attr] = ann
                    elif right is not None and right.type == "identifier" and info.params.get(text(right)):
                        self.class_attrs[cls].setdefault(attr, info.params[text(right)])
                    elif right is not None and right.type == "call":
                        self.class_attrs[cls].setdefault(
                            attr, "__call__:" + text(right.child_by_field_name("function"))
                        )
            stack.extend(x.named_children)

    # ---- pass 2: resolution
    def resolve_symbol(self, q: str, depth: int = 0) -> str | None:
        """Qualified name -> node id, following package re-exports."""
        if depth > 6 or not q:
            return None
        if q in self.nodes and self.nodes[q].kind != "external":
            return q
        if "." not in q:
            return None
        mod, name = q.rsplit(".", 1)
        mi = self.mods.get(mod)
        if mi is not None:
            if name in mi.defs:
                return mi.defs[name]
            if name in mi.imports:
                return self.resolve_symbol(mi.imports[name], depth + 1)
        # Class.method
        cid = self.resolve_symbol(mod, depth + 1)
        if cid and self.nodes[cid].kind == "class":
            return self.lookup_method(cid, name)
        return None

    def name_in_scope(self, m: ModInfo, info: FuncInfo | None, name: str) -> str | None:
        if info is not None and name in info.local_imports:
            return self.resolve_symbol(info.local_imports[name]) or info.local_imports[name]
        if name in m.defs:
            return m.defs[name]
        if name in m.imports:
            return self.resolve_symbol(m.imports[name]) or m.imports[name]
        return None

    def ann_to_class(self, m: ModInfo, info: FuncInfo | None, ann: str) -> str | None:
        if ann.startswith("__call__:"):
            target = self.expr_target_name(m, info, ann.split(":", 1)[1])
            if target and target in self.nodes:
                n = self.nodes[target]
                if n.kind == "class":
                    return target
                if n.returns:
                    owner_mod = self.mods.get(n.module, m)
                    return self.ann_to_class(owner_mod, self.funcs.get(target), n.returns)
            return None
        for cand in ann_names(ann):
            if cand in ("Self",) and info and info.cls:
                return info.cls
            head, *rest = cand.split(".")
            base = self.name_in_scope(m, info, head)
            if base is None and info is not None and info.cls and head == self.nodes[info.cls].name:
                base = info.cls
            if base is None:
                continue
            q = base if not rest else self.resolve_symbol(base + "." + ".".join(rest))
            if q and q in self.nodes and self.nodes[q].kind == "class":
                return q
        return None

    def expr_target_name(self, m: ModInfo, info: FuncInfo | None, dotted: str) -> str | None:
        head, *rest = dotted.split(".")
        base = self.name_in_scope(m, info, head)
        if base is None:
            return None
        return base if not rest else self.resolve_symbol(base + "." + ".".join(rest))

    def lookup_method(self, cid: str, name: str, seen: set[str] | None = None) -> str | None:
        seen = seen or set()
        if cid in seen:
            return None
        seen.add(cid)
        if name in self.class_methods.get(cid, {}):
            return self.class_methods[cid][name]
        for b in self.class_bases.get(cid, []):
            r = self.lookup_method(b, name, seen)
            if r:
                return r
        return None

    def attr_type(self, cid: str, attr: str) -> str | None:
        ann = self.class_attrs.get(cid, {}).get(attr)
        if ann is None:
            for b in self.class_bases.get(cid, []):
                r = self.attr_type(b, attr)
                if r:
                    return r
            return None
        m = self.mods[self.nodes[cid].module]
        init = self.funcs.get(cid + ".__init__")
        return self.ann_to_class(m, init, ann)

    def local_types(self, m: ModInfo, info: FuncInfo) -> dict[str, str]:
        """Variable -> class, in source order: params, ``x: T``, ``x = C(...)`` / ``x = f(...)``,
        and ``for x in xs`` when ``xs`` is annotated ``list[T]`` / ``Sequence[T]`` / ``Iterable[T]``."""
        if info.node.id in self._env_cache:
            return self._env_cache[info.node.id]
        env: dict[str, str] = {}
        elem: dict[str, str] = {}
        for p, ann in info.params.items():
            if not ann:
                continue
            c = self.ann_to_class(m, info, ann)
            if c:
                env[p] = c
            e = self.elem_class(m, info, ann)
            if e:
                elem[p] = e
        if info.cls and "self" in info.params:
            env["self"] = info.cls
        if info.cls and "cls" in info.params:
            env["cls"] = info.cls
        nodes: list[Node] = []
        stack = [info.ts.child_by_field_name("body")]
        while stack:
            x = stack.pop()
            if x is None or x.type in ("function_definition", "class_definition", "lambda"):
                continue
            if x.type in ("assignment", "for_statement", "for_in_clause"):
                nodes.append(x)
            stack.extend(x.named_children)
        for x in sorted(nodes, key=lambda n: n.start_byte):
            left = x.child_by_field_name("left")
            right = x.child_by_field_name("right")
            if left is None or left.type != "identifier":
                continue
            name = text(left)
            if x.type == "assignment":
                ann = text(x.child_by_field_name("type"))
                c = None
                if ann:
                    c = self.ann_to_class(m, info, ann)
                    e = self.elem_class(m, info, ann)
                    if e:
                        elem[name] = e
                elif right is not None and right.type == "call":
                    c = self.call_return_class(m, info, right, env)
                    tgt, _ = self.resolve_call(m, info, right, env)
                    if tgt and self.nodes[tgt].returns:
                        e = self.elem_class(
                            self.mods[self.nodes[tgt].module], self.funcs.get(tgt), self.nodes[tgt].returns
                        )
                        if e:
                            elem[name] = e
                if c:
                    env[name] = c
            elif right is not None:  # for x in xs
                src = text(right)
                if src in elem:
                    env[name] = elem[src]
                elif right.type == "call":
                    tgt, _ = self.resolve_call(m, info, right, env)
                    if tgt and self.nodes[tgt].returns:
                        e = self.elem_class(
                            self.mods[self.nodes[tgt].module], self.funcs.get(tgt), self.nodes[tgt].returns
                        )
                        if e:
                            env[name] = e
        self._env_cache[info.node.id] = env
        return env

    def elem_class(self, m: ModInfo, info: FuncInfo | None, ann: str) -> str | None:
        mm = re.fullmatch(
            r"\s*(?:list|List|Sequence|Iterable|Iterator|set|tuple|frozenset)\[([^\[\],]+)(?:,\s*\.\.\.)?\]\s*(?:\|\s*None)?\s*",
            ann.strip("\"'"),
        )
        return self.ann_to_class(m, info, mm.group(1)) if mm else None

    def receiver_class(self, m: ModInfo, info: FuncInfo, obj: Node, env: dict[str, str]) -> tuple[str | None, str]:
        """Type of the receiver expression -> (class id or module id, how)."""
        if obj.type == "identifier":
            nm = text(obj)
            if nm in env:
                return env[nm], ("self" if nm in ("self", "cls") else "typed")
            t = self.name_in_scope(m, info, nm)
            if t and t in self.nodes:
                k = self.nodes[t].kind
                if k == "class":
                    return t, "classref"
                if k == "module":
                    return t, "direct"
            if t and t in self.mods:
                return t, "direct"
            return None, ""
        if obj.type == "attribute":
            inner, _how = self.receiver_class(m, info, obj.child_by_field_name("object"), env)
            attr = text(obj.child_by_field_name("attribute"))
            if inner and inner in self.nodes and self.nodes[inner].kind == "class":
                c = self.attr_type(inner, attr)
                return (c, "typed") if c else (None, "")
            if inner and (inner in self.mods):
                q = self.resolve_symbol(f"{inner}.{attr}")
                if q and q in self.nodes:
                    return q, "direct"
            return None, ""
        if obj.type == "call":
            return self.call_return_class(m, info, obj, env), "typed"
        return None, ""

    def call_return_class(self, m: ModInfo, info: FuncInfo, call: Node, env: dict[str, str]) -> str | None:
        target, _ = self.resolve_call(m, info, call, env)
        if target is None:
            return None
        n = self.nodes[target]
        if n.kind == "class":
            return target
        if n.returns:
            owner = self.mods[n.module]
            return self.ann_to_class(owner, self.funcs.get(target), n.returns)
        return None

    def resolve_call(self, m: ModInfo, info: FuncInfo, call: Node, env: dict[str, str]) -> tuple[str | None, str]:
        return self.resolve_expr(m, info, call.child_by_field_name("function"), env)

    def resolve_expr(self, m: ModInfo, info: FuncInfo, fn: Node | None, env: dict[str, str]) -> tuple[str | None, str]:
        if fn is None:
            return None, ""
        if fn.type == "identifier":
            t = self.name_in_scope(m, info, text(fn))
            if t and t in self.nodes:
                return t, "direct"
            return None, ""
        if fn.type == "attribute":
            obj = fn.child_by_field_name("object")
            meth = text(fn.child_by_field_name("attribute"))
            rc, how = self.receiver_class(m, info, obj, env)
            if rc is None:
                return None, ""
            rn = self.nodes.get(rc)
            if rn is not None and rn.kind == "class":
                t = self.lookup_method(rc, meth)
                if t is None:
                    return None, ""
                via = "protocol" if self.nodes[self.nodes[t].id.rsplit(".", 1)[0]].is_protocol else how
                return t, via
            if rc in self.mods:
                t = self.resolve_symbol(f"{rc}.{meth}")
                return (t, "direct") if t else (None, "")
            if rn is not None and rn.kind in ("function", "method"):
                return None, ""
        return None, ""

    def link(self) -> None:
        # internal bases
        for cid, n in list(self.nodes.items()):
            if n.kind != "class":
                continue
            m = self.mods[n.module]
            for b in n.bases:
                r = self.ann_to_class(m, None, b.split("[")[0])
                if r and r != cid:
                    self.class_bases[cid].append(r)
                    self.edges.append(GEdge(cid, r, "inherits"))
        # structural protocol implementation
        protos = {
            c: set(self.class_methods[c]) - {"__init__"}
            for c, n in self.nodes.items()
            if n.kind == "class" and n.is_protocol
        }
        nominal = {
            # Now a Protocol (detected above); kept so graphs of older checkouts still link it.
            "telugu_asr.pipeline.DialectPredictor": {"predict"},
        }
        for c, meths in nominal.items():
            if c in self.nodes:
                protos.setdefault(c, meths)
                self.nodes[c].is_protocol = True  # treat as structural type for dispatch
        for cid, n in self.nodes.items():
            if n.kind != "class" or n.layer != "src" or cid in protos:
                continue
            have = set(self.class_methods[cid])
            for p, req in protos.items():
                if req and req <= have:
                    self.edges.append(GEdge(cid, p, "implements"))
                    for meth in req:
                        self.edges.append(
                            GEdge(self.class_methods[p][meth], self.class_methods[cid][meth], "dispatches")
                        )
        # calls
        for fid, info in self.funcs.items():
            m = self.mods[info.node.module]
            env = self.local_types(m, info)
            seen: set[tuple[str, str]] = set()
            for cs in info.calls:
                t, via = self.resolve_call(m, info, cs.expr, env)
                if t is None:
                    fn = cs.expr.child_by_field_name("function")
                    self.unresolved[text(fn).split("(")[0][-40:]] += 1
                    continue
                kind = "instantiates" if self.nodes[t].kind == "class" else "calls"
                if (t, kind) in seen:
                    continue
                seen.add((t, kind))
                self.edges.append(GEdge(fid, t, kind, via=via, line=cs.line))
            for r in info.refs:
                t, via = self.resolve_expr(m, info, r, env)
                if t and self.nodes[t].kind in ("function", "method") and t != fid and (t, "references") not in seen:
                    seen.add((t, "references"))
                    self.edges.append(GEdge(fid, t, "references", via=via, line=r.start_point[0] + 1))
            # annotations -> uses_type
            for ann in [*info.params.values(), info.node.returns]:
                for cand in ann_names(ann) if ann else []:
                    c = self.ann_to_class(m, info, cand)
                    if c and (c, "uses_type") not in seen:
                        seen.add((c, "uses_type"))
                        self.edges.append(GEdge(fid, c, "uses_type"))
        # module-level references (dispatch tables, defaults)
        for mid, refs in self._module_refs.items():
            m = self.mods[mid]
            for r in refs:
                t = self.name_in_scope(m, None, text(r))
                if t and t in self.nodes and self.nodes[t].kind in ("function", "method"):
                    self.edges.append(GEdge(mid, t, "references", line=r.start_point[0] + 1))
        # externals
        for top, _users in self.ext_used.items():
            self.nodes["ext:" + top] = GNode(
                id="ext:" + top, kind="external", name=top, package="external", layer="external", loc=0
            )
        # CLI commands
        self._commands()
        # de-duplicate: one edge per (src, dst, kind); an import is lazy only if every occurrence is
        merged: dict[tuple[str, str, str], GEdge] = {}
        for e in self.edges:
            k = (e.src, e.dst, e.kind)
            if k in merged:
                merged[k].lazy = merged[k].lazy and e.lazy
            else:
                merged[k] = e
        self.edges = list(merged.values())

    def _commands(self) -> None:
        for _fid, info in self.funcs.items():
            if not info.node.module.startswith(f"{PKG}.cli"):
                continue
            var2cmd: dict[str, tuple[str, str]] = {}
            stack = [info.ts.child_by_field_name("body")]
            while stack:
                x = stack.pop()
                if x is None:
                    continue
                if x.type == "assignment":
                    right = x.child_by_field_name("right")
                    if (
                        right is not None
                        and right.type == "call"
                        and text(right.child_by_field_name("function")).endswith(".add_parser")
                    ):
                        args = right.child_by_field_name("arguments")
                        first = args.named_children[0] if args and args.named_children else None
                        helpk = (
                            next(
                                (
                                    k
                                    for k in args.named_children
                                    if k.type == "keyword_argument" and text(k.child_by_field_name("name")) == "help"
                                ),
                                None,
                            )
                            if args
                            else None
                        )
                        if first is not None and first.type == "string":
                            var2cmd[text(x.child_by_field_name("left"))] = (
                                text(first).strip("\"'"),
                                text(helpk.child_by_field_name("value")).strip("\"'") if helpk else "",
                            )
                stack.extend(x.named_children)
            m = self.mods[info.node.module]
            for cs in info.calls:
                fn = cs.expr.child_by_field_name("function")
                if fn is None or fn.type != "attribute" or text(fn.child_by_field_name("attribute")) != "set_defaults":
                    continue
                var = text(fn.child_by_field_name("object"))
                if var not in var2cmd:
                    continue
                for kw in cs.expr.child_by_field_name("arguments").named_children:
                    if kw.type == "keyword_argument" and text(kw.child_by_field_name("name")) == "fn":
                        target = self.name_in_scope(m, info, text(kw.child_by_field_name("value")))
                        cmd, helptext = var2cmd[var]
                        cid = "cmd:" + cmd
                        self.nodes[cid] = GNode(
                            id=cid,
                            kind="command",
                            name=cmd,
                            module=info.node.module,
                            package="cli",
                            layer="cli",
                            doc=helptext,
                            file=info.node.file,
                            line=cs.line,
                        )
                        if target:
                            self.edges.append(GEdge(cid, target, "invokes", line=cs.line))
                        self.commands[cmd] = target or ""


STDLIB = set(__import__("sys").stdlib_module_names)


# --------------------------------------------------------------------------------------- analysis
def pagerank(g: nx.DiGraph, alpha: float = 0.85, iters: int = 100, tol: float = 1e-10) -> dict[str, float]:
    """Power-iteration PageRank (no scipy dependency); dangling mass spread uniformly."""
    nodes = list(g.nodes)
    if not nodes:
        return {}
    n = len(nodes)
    rank = dict.fromkeys(nodes, 1.0 / n)
    out_deg = {u: g.out_degree(u) for u in nodes}
    for _ in range(iters):
        dangling = alpha * sum(rank[u] for u in nodes if out_deg[u] == 0) / n
        new = dict.fromkeys(nodes, (1.0 - alpha) / n + dangling)
        for u in nodes:
            if out_deg[u]:
                share = alpha * rank[u] / out_deg[u]
                for v in g.successors(u):
                    new[v] += share
        if sum(abs(new[u] - rank[u]) for u in nodes) < tol:
            return new
        rank = new
    return rank


def to_networkx(b: Builder) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    for n in b.nodes.values():
        g.add_node(
            n.id, **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in asdict(n).items() if k != "id"}
        )
    for e in b.edges:
        if e.src in b.nodes and e.dst in b.nodes:
            g.add_edge(e.src, e.dst, key=e.kind, kind=e.kind, lazy=e.lazy, via=e.via, line=e.line)
    return g


def metrics(b: Builder, g: nx.MultiDiGraph) -> dict[str, Any]:
    src_funcs = {n.id for n in b.nodes.values() if n.kind in ("function", "method") and n.layer == "src"}
    call = nx.DiGraph()
    call.add_nodes_from(src_funcs)
    for e in b.edges:
        if e.kind in ("calls", "dispatches", "references") and e.src in src_funcs and e.dst in src_funcs:
            call.add_edge(e.src, e.dst)
        elif e.kind == "invokes" and e.dst in src_funcs:
            call.add_edge(e.src, e.dst)
    pr = pagerank(call)
    # module graphs
    mod_top = nx.DiGraph()
    mod_all = nx.DiGraph()
    for e in b.edges:
        if (
            e.kind == "imports"
            and not e.dst.startswith("ext:")
            and b.nodes[e.src].layer == "src"
            and e.dst in b.nodes
            and b.nodes[e.dst].layer == "src"
        ):
            mod_all.add_edge(e.src, e.dst)
            if not e.lazy:
                mod_top.add_edge(e.src, e.dst)
    pkg = nx.DiGraph()
    for u, v in mod_all.edges:
        pu, pv = b.nodes[u].package, b.nodes[v].package
        if pu != pv:
            w = pkg.get_edge_data(pu, pv, {"weight": 0})["weight"]
            pkg.add_edge(pu, pv, weight=w + 1)
    # reachability from entry points (commands + public pipeline API)
    entries = {n for n in b.nodes if n.startswith("cmd:")}
    reach: set[str] = set()
    for s in entries:
        if s in call:
            reach |= nx.descendants(call, s) | {s}
    tested = defaultdict(set)
    for e in b.edges:
        if e.kind in ("calls", "instantiates") and b.nodes[e.src].layer == "tests" and b.nodes[e.dst].layer == "src":
            tested[e.dst].add(e.src)
    hooks = {"forward", "main"}  # framework-invoked (nn.Module.__call__, python -m)
    referenced = {e.dst for e in b.edges if e.kind in ("calls", "references", "dispatches", "invokes")}
    no_callers = sorted(
        f
        for f in src_funcs
        if f not in referenced
        and f not in tested
        and not b.nodes[f].name.startswith("__")
        and b.nodes[f].name not in hooks
        and not any(d in ("property", "cached_property") or d.endswith(".setter") for d in b.nodes[f].decorators)
    )
    top_pr = sorted(pr.items(), key=lambda kv: -kv[1])[:25]
    cx = sorted(((b.nodes[f].complexity, f) for f in src_funcs), reverse=True)[:20]
    return {
        "pagerank_top": [{"id": k, "score": round(v, 4)} for k, v in top_pr],
        "complexity_top": [{"id": f, "complexity": c, "loc": b.nodes[f].loc} for c, f in cx],
        "module_cycles_toplevel": [list(c) for c in nx.simple_cycles(mod_top)],
        "module_cycles_with_lazy": [list(c) for c in nx.simple_cycles(mod_all)][:20],
        "package_edges": [{"src": u, "dst": v, "weight": d["weight"]} for u, v, d in pkg.edges(data=True)],
        "package_layers": [sorted(layer) for layer in nx.topological_generations(pkg.reverse())]
        if nx.is_directed_acyclic_graph(pkg)
        else [],
        "reachable_from_cli": len(reach & src_funcs),
        "src_functions": len(src_funcs),
        "tested_directly": len([f for f in src_funcs if f in tested]),
        "no_internal_callers_or_tests": no_callers,
        "unresolved_calls_top": b.unresolved.most_common(30),
        "unresolved_calls_total": sum(b.unresolved.values()),
        "fan": {f: {"in": call.in_degree(f), "out": call.out_degree(f)} for f in src_funcs},
        "tested_by": {k: sorted(v) for k, v in tested.items()},
        "pagerank": {k: round(v, 5) for k, v in pr.items()},
    }


# --------------------------------------------------------------------------------------- exports
def _mm_type(t: str) -> str:
    """Annotation -> Mermaid-safe member type: ``str | None`` -> ``str?``, generics with ~ ~."""
    t = t.strip().strip("\"'")
    t = re.sub(r"Literal\[[^\]]*\]", "Literal", t)
    opt = bool(re.search(r"\|\s*None\b|\bNone\s*\|", t))
    t = re.sub(r"\s*\|\s*None\b|\bNone\s*\|\s*", "", t)
    t = t.replace("|", " or ").replace('"', "").replace("'", "")
    t = re.sub(r"[\[\]]", "~", t).replace("<", "").replace(">", "").replace("{", "").replace("}", "")
    return t + ("?" if opt else "")


def class_relations(b: Builder) -> list[tuple[str, str, str, str]]:
    """(src class, dst class, kind, label) for inherits / implements / composition (typed attributes)."""
    rel: list[tuple[str, str, str, str]] = []
    for e in b.edges:
        if e.kind in ("inherits", "implements") and b.nodes[e.src].kind == "class":
            rel.append((e.src, e.dst, e.kind, ""))
    for cid, attrs in b.class_attrs.items():
        if b.nodes[cid].layer != "src":
            continue
        for attr, ann in attrs.items():
            t = b.ann_to_class(b.mods[b.nodes[cid].module], b.funcs.get(cid + ".__init__"), ann)
            if t and t != cid:
                rel.append((cid, t, "has", attr))
    return rel


def mermaid_class(b: Builder, packages: set[str] | None = None, max_members: int = 12) -> str:
    """UML class diagram. With ``packages``, classes outside it that take part in a relation are stubs."""
    allc = {n.id: n for n in b.nodes.values() if n.kind == "class" and n.layer == "src"}
    core = {c for c, n in allc.items() if packages is None or n.package in packages}
    rels = [r for r in class_relations(b) if r[0] in allc and r[1] in allc and (r[0] in core or r[1] in core)]
    stubs = {x for r in rels for x in r[:2]} - core
    names = Counter(n.name for n in allc.values())

    def mid(c: str) -> str:
        n = allc[c]
        return n.name if names[n.name] == 1 else f"{n.package}_{n.name}"

    lines = ["classDiagram", "  direction LR"]
    by_pkg: dict[str, list[str]] = defaultdict(list)
    for c in core | stubs:
        by_pkg[allc[c].package].append(c)
    for pkg in sorted(by_pkg):
        lines.append(f"  namespace {pkg} {{")
        for c in sorted(by_pkg[pkg], key=lambda c: allc[c].name):
            n = allc[c]
            if c in stubs:
                lines.append(f"    class {mid(c)}")
                continue
            lines.append(f"    class {mid(c)} {{")
            if n.is_protocol:
                lines.append("      <<Protocol>>")
            elif n.is_dataclass:
                lines.append("      <<dataclass>>")
            elif any(x.endswith(("Error", "Exception")) for x in n.bases):
                lines.append("      <<exception>>")
            attrs = dict(a.split(": ", 1) for a in n.attrs)
            for k, v in b.class_attrs.get(c, {}).items():
                if not v.startswith("__call__"):
                    attrs.setdefault(k, v)
            members = 0
            for k, v in attrs.items():
                if members >= max_members:
                    lines.append(f"      +... {len(attrs) - members} more fields")
                    break
                lines.append(f"      +{_mm_type(v)} {k}")
                members += 1
            meths = list(b.class_methods.get(c, {}).items())
            for i, (meth, fid) in enumerate(meths):
                if i >= max_members:
                    lines.append(f"      +more_methods() {len(meths) - i}")
                    break
                f = b.nodes[fid]
                vis = "-" if meth.startswith("_") and not meth.startswith("__") else "+"
                static = "$" if "staticmethod" in f.decorators or "classmethod" in f.decorators else ""
                lines.append(f"      {vis}{meth}(){static} {_mm_type(f.returns) if f.returns else ''}".rstrip())
            lines.append("    }")
        lines.append("  }")
    seen = set()
    for a, c, kind, label in rels:
        key = (a, c, kind)
        if key in seen:
            continue
        seen.add(key)
        if kind == "inherits":
            lines.append(f"  {mid(c)} <|-- {mid(a)}")
        elif kind == "implements":
            lines.append(f"  {mid(c)} <|.. {mid(a)} : implements")
        else:
            lines.append(f"  {mid(a)} o-- {mid(c)} : {label}")
    return "\n".join(lines) + "\n"


def mermaid_sequence(b: Builder, entry: str, depth: int = 3, title: str = "") -> str:
    """Sequence diagram walked from the AST call sites of ``entry``, keeping if/for/try blocks."""
    parts: dict[str, str] = {}

    def participant(fid: str) -> str:
        n = b.nodes[fid]
        if n.kind == "command":
            key, label = "CLI", "telugu-asr"
        elif n.kind == "method":
            owner = fid.rsplit(".", 1)[0]
            key, label = b.nodes[owner].name, b.nodes[owner].name
        else:
            key, label = n.module.split(".")[-1], n.module.replace(f"{PKG}.", "")
        key = re.sub(r"\W", "_", key)
        parts.setdefault(key, label)
        return key

    out: list[str] = []
    visited: set[str] = set()

    def walk(fid: str, d: int, indent: str) -> None:
        info = b.funcs.get(fid)
        if info is None or fid in visited:
            return
        visited.add(fid)
        m = b.mods[info.node.module]
        env = b.local_types(m, info)
        me = participant(fid)
        open_blocks: list[tuple[str, str]] = []
        for cs in info.calls:
            t, via = b.resolve_call(m, info, cs.expr, env)
            if t is None:
                continue
            n = b.nodes[t]
            if n.layer != "src":
                continue
            # adjust block nesting
            want = list(cs.blocks)
            common = 0
            while common < len(open_blocks) and common < len(want) and open_blocks[common] == want[common]:
                common += 1
            for _ in range(len(open_blocks) - common):
                open_blocks.pop()
                out.append(indent + "  " * len(open_blocks) + "end")
            for blk in want[common:]:
                kind, label = blk
                label = re.sub(r"[;#]", " ", label)[:60]
                mk = {"opt": "opt", "loop": "loop", "try": "opt", "except": "break"}[kind]
                text_ = {"try": "try", "except": f"on {label}"}.get(kind, label)
                out.append(indent + "  " * len(open_blocks) + f"{mk} {text_}")
                open_blocks.append(blk)
            ind = indent + "  " * len(open_blocks)
            if n.kind == "class" and (n.is_dataclass or any(x.endswith(("Error", "Exception")) for x in n.bases)):
                verb = "raise" if any(x.endswith(("Error", "Exception")) for x in n.bases) else "build"
                out.append(f"{ind}Note over {me}: {verb} {n.name}")
                continue
            if n.kind == "class":
                tgt = participant(t + ".__init__") if t + ".__init__" in b.nodes else re.sub(r"\W", "_", n.name)
                parts.setdefault(tgt, n.name)
                out.append(f"{ind}{me}->>+{tgt}: new {n.name}()")
                out.append(f"{ind}{tgt}-->>-{me}: {n.name}")
                continue
            tgt = participant(t)
            arrow = "-)" if via == "protocol" else "->>"
            label = n.name + "()" + (" «protocol»" if via == "protocol" else "")
            if tgt == me:
                out.append(f"{ind}{me}->>{me}: {label}")
                if d > 1:
                    walk(t, d - 1, ind)
                continue
            out.append(f"{ind}{me}{arrow}+{tgt}: {label}")
            if d > 1:
                walk(t, d - 1, ind + "  ")
                if via == "protocol":
                    impls = [e.dst for e in b.edges if e.kind == "dispatches" and e.src == t]
                    if impls:
                        names = " | ".join(b.nodes[im].id.rsplit(".", 2)[-2] for im in impls)
                        out.append(f"{ind}  Note over {tgt}: runtime dispatch to {names}")
            ret = n.returns or "None"
            out.append(f"{ind}{tgt}-->>-{me}: {re.sub(r'[;#]', ' ', ret)[:40]}")
        while open_blocks:
            open_blocks.pop()
            out.append(indent + "  " * len(open_blocks) + "end")

    start = entry
    head: list[str] = []
    if entry.startswith("cmd:"):
        tgt = next((e.dst for e in b.edges if e.kind == "invokes" and e.src == entry), None)
        cli = participant(entry)
        head.append("  actor User")
        head_call = f"  User->>{cli}: telugu-asr {b.nodes[entry].name}"
        start = tgt or entry
        me = participant(start)
        out.append(head_call)
        out.append(f"  {cli}->>+{me}: {b.nodes[start].name}()")
        walk(start, depth, "  ")
        out.append(f"  {me}-->>-{cli}: exit code")
    else:
        walk(start, depth, "  ")
    lines = ["sequenceDiagram", "  autonumber"]
    if title:
        lines.insert(1, f"  title {title}")
    lines += head
    lines += [f"  participant {k} as {v}" for k, v in parts.items()]
    return "\n".join(lines + out) + "\n"


def cypher(b: Builder) -> str:
    """CYPHERL for Memgraph: one query per line (no comment lines), index first, nodes, then relationships.

    Import: Memgraph Lab -> Import -> CYPHERL file, or ``mgconsole < codegraph.cypherl``. Every node also
    carries the ``:Code`` label so relationship MATCHes use the ``:Code(id)`` index.
    """
    out = [
        "MATCH (n:Code) DETACH DELETE n;",
        "CREATE INDEX ON :Code(id);",
    ]
    for n in b.nodes.values():
        props = {k: v for k, v in asdict(n).items() if v not in ("", [], 0, False) or k == "id"}
        props = {k: (json.dumps(v) if isinstance(v, list) else v) for k, v in props.items()}
        body = ", ".join(f"{k}: {json.dumps(v)}" for k, v in props.items())
        out.append(f"CREATE (:Code:{n.kind.capitalize()} {{{body}}});")
    for e in b.edges:
        if e.src not in b.nodes or e.dst not in b.nodes:
            continue
        rel = f"{{lazy: {str(e.lazy).lower()}, via: {json.dumps(e.via)}, line: {e.line}}}"
        out.append(
            f"MATCH (a:Code {{id: {json.dumps(e.src)}}}), (b:Code {{id: {json.dumps(e.dst)}}}) "
            f"CREATE (a)-[:{e.kind.upper()} {rel}]->(b);"
        )
    return "\n".join(out) + "\n"


def git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(ROOT / "docs" / "graphs" / "ts"))
    ap.add_argument("--no-tests", action="store_true")
    args = ap.parse_args()
    dirs = [ROOT / "src" / PKG, ROOT / "tools"] + ([] if args.no_tests else [ROOT / "tests"])
    b = Builder()
    b.load(dirs)
    b.collect()
    b.link()
    g = to_networkx(b)
    met = metrics(b, g)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seqs = {
        "translate": ("cmd:translate", 3, "telugu-asr translate audio.wav"),
        "safe_translator": (f"{PKG}.mt.base.SafeTranslator.translate_many", 3, "SafeTranslator.translate_many"),
        "eval": ("cmd:eval", 3, "telugu-asr eval (per-dialect fairness report)"),
        "decode": ("cmd:decode", 2, "telugu-asr decode"),
        "mt_eval": ("cmd:mt-eval", 2, "telugu-asr mt-eval"),
        "mt_train": ("cmd:mt-train", 2, "telugu-asr mt-train (E3/E5)"),
    }
    seq_out = {k: mermaid_sequence(b, e, d, t) for k, (e, d, t) in seqs.items() if e in b.nodes}
    kinds = Counter(n.kind for n in b.nodes.values())
    ekinds = Counter(e.kind for e in b.edges)
    data = {
        "meta": {
            "generator": "tools/codegraph_ts.py (tree-sitter-python + networkx)",
            "commit": git("rev-parse", "--short", "HEAD"),
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "generated": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            "node_kinds": dict(kinds),
            "edge_kinds": dict(ekinds),
            "commands": b.commands,
        },
        "nodes": [asdict(n) for n in b.nodes.values()],
        "edges": [asdict(e) for e in b.edges if e.src in b.nodes and e.dst in b.nodes],
        "metrics": met,
        "mermaid": {
            "class_all": mermaid_class(b),
            "class_by_package": {
                p: mermaid_class(b, {p})
                for p in sorted({n.package for n in b.nodes.values() if n.kind == "class" and n.layer == "src"})
            },
            "sequence": seq_out,
        },
    }
    (out / "codegraph.json").write_text(json.dumps(data, ensure_ascii=False, indent=1))
    nx.write_graphml(g, out / "codegraph.graphml")
    (out / "codegraph.cypherl").write_text(cypher(b))
    (out / "class_diagram.mmd").write_text(data["mermaid"]["class_all"])
    for k, v in seq_out.items():
        (out / f"sequence_{k}.mmd").write_text(v)
    print(
        json.dumps(
            {"nodes": dict(kinds), "edges": dict(ekinds), "unresolved": met["unresolved_calls_total"], "out": str(out)},
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
