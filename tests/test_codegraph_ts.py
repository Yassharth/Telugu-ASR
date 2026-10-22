"""Tree-sitter code graph (tools/codegraph_ts.py) on this repository. Skipped without the ``graphs`` extra."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("tree_sitter_python")
pytest.importorskip("networkx")

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def graph():
    spec = importlib.util.spec_from_file_location("codegraph_ts", ROOT / "tools" / "codegraph_ts.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["codegraph_ts"] = mod
    spec.loader.exec_module(mod)
    b = mod.Builder()
    b.load([ROOT / "src" / "telugu_asr"])
    b.collect()
    b.link()
    return mod, b


def edges(b, kind):
    return {(e.src, e.dst) for e in b.edges if e.kind == kind}


def test_protocol_calls_and_dispatch(graph):
    _, b = graph
    calls = {(e.src, e.dst): e.via for e in b.edges if e.kind == "calls"}
    run = "telugu_asr.pipeline.TeluguSpeechTranslator.run"
    assert calls[(run, "telugu_asr.asr.base.ASRModel.transcribe")] == "protocol"
    assert calls[(run, "telugu_asr.mt.base.SafeTranslator.translate")] in ("typed", "self")
    disp = edges(b, "dispatches")
    protocol = "telugu_asr.mt.base.Translator.translate_batch"
    assert (protocol, "telugu_asr.mt.indictrans2.IndicTrans2Translator.translate_batch") in disp
    impl = edges(b, "implements")
    assert ("telugu_asr.dialect.model.DialectClassifier", "telugu_asr.pipeline.DialectPredictor") in impl


def test_cli_commands_resolve_to_handlers(graph):
    _, b = graph
    assert b.commands["translate"] == "telugu_asr.cli._cmd_translate"
    assert b.commands["mt-eval"] == "telugu_asr.cli_mt._cmd_mt_eval"
    assert all(b.commands.values())


def test_lazy_imports_and_no_cycles(graph):
    mod, b = graph
    lazy = {(e.src, e.dst) for e in b.edges if e.kind == "imports" and e.lazy}
    assert ("telugu_asr.mt.indictrans2", "ext:transformers") in lazy
    g = mod.to_networkx(b)
    met = mod.metrics(b, g)
    assert met["module_cycles_toplevel"] == []
    assert met["package_layers"][-1] == ["cli"]


def test_mermaid_sequence_keeps_control_flow(graph):
    mod, b = graph
    seq = mod.mermaid_sequence(b, "cmd:translate", 3)
    assert seq.startswith("sequenceDiagram")
    assert "transcribe() «protocol»" in seq
    assert "loop sr_ in seg_results" in seq
    lines = [ln.strip() for ln in seq.splitlines()]
    opened = sum(1 for ln in lines if ln.split(" ")[0] in ("opt", "loop", "break"))
    closed = sum(1 for ln in lines if ln == "end")
    assert opened == closed > 0
