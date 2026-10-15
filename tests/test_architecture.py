"""Architecture guards derived from the code graph (static analysis, no imports executed)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location("build_graphs", ROOT / "tools" / "build_graphs.py")
assert _spec and _spec.loader
build_graphs = importlib.util.module_from_spec(_spec)
sys.modules["build_graphs"] = build_graphs
_spec.loader.exec_module(build_graphs)

# Modules allowed to import heavy optional dependencies at module level. Everything else must
# import them inside a function so the text / data / eval stack works on a code-only install.
HEAVY_TOP_ALLOWED = {
    "telugu_asr.dialect.model",
    "telugu_asr.dialect.train",
    "telugu_asr.quant.dynamic",
}

# Layering: these foundation packages must not depend on orchestration or model wrappers.
FORBIDDEN = {
    "text": {"telugu_asr.pipeline", "telugu_asr.cli", "telugu_asr.mt", "telugu_asr.asr", "telugu_asr.eval"},
    "eval": {"telugu_asr.pipeline", "telugu_asr.cli", "telugu_asr.asr", "telugu_asr.mt", "telugu_asr.dialect"},
    "audio": {"telugu_asr.pipeline", "telugu_asr.cli", "telugu_asr.text", "telugu_asr.mt", "telugu_asr.eval"},
    "data": {"telugu_asr.pipeline", "telugu_asr.cli", "telugu_asr.asr", "telugu_asr.mt"},
}

GRAPH = build_graphs.build_code_graph()


def test_no_import_cycles() -> None:
    assert GRAPH["cycles"] == []


def test_heavy_dependencies_are_lazy() -> None:
    offenders = {
        n["name"]: n["heavy_top"]
        for n in GRAPH["nodes"]
        if n["package"] != "tests" and n["heavy_top"] and n["name"] not in HEAVY_TOP_ALLOWED
    }
    assert offenders == {}, f"move these imports inside functions: {offenders}"


def test_layering() -> None:
    bad = []
    for e in GRAPH["edges"]:
        pkg = build_graphs._package_of(e["source"])
        for prefix in FORBIDDEN.get(pkg, ()):
            if e["target"] == prefix or e["target"].startswith(prefix + "."):
                bad.append((e["source"], e["target"]))
    assert bad == []


def test_inference_path_reaches_both_models() -> None:
    fns = {p["fn"] for p in GRAPH["inference_path"]}
    assert "telugu_asr.pipeline:TeluguSpeechTranslator.run" in fns
    assert "telugu_asr.mt.indictrans2:IndicTrans2Translator.translate_batch" in fns
    assert "telugu_asr.text.placeholders:restore" in fns
