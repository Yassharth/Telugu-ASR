"""Probe scoring (E2/E6) and the committed probe sets."""

from __future__ import annotations

import importlib.util
import json
import sys
import unicodedata
from pathlib import Path

import pytest

from telugu_asr.eval.probes import Check, compare, load_probes, score_probes, to_markdown
from telugu_asr.text.glossary import Glossary

ROOT = Path(__file__).resolve().parents[1]


def _write(tmp_path: Path, rows: list[dict]) -> Path:  # type: ignore[type-arg]
    p = tmp_path / "p.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return p


ROWS = [
    {
        "id": "a",
        "category": "case",
        "src": "అతను బడిలో ఉన్నాడు",
        "pair": "p1",
        "checks": [{"feature": "case:locative", "expect": r"\b(in|at)\b"}, {"feature": "lex:noun", "expect": "school"}],
    },
    {
        "id": "b",
        "category": "case",
        "src": "అతను బడికి వెళ్ళాడు",
        "pair": "p1",
        "checks": [{"feature": "case:dative", "expect": r"\bto\b"}],
    },
    {
        "id": "c",
        "category": "verb:past",
        "src": "ఊరికి వెళ్ళాను",
        "dialect": "D3",
        "checks": [{"feature": "tense:past", "expect": r"\bwent\b", "forbid": r"\bwill\b"}],
    },
    {
        "id": "d",
        "category": "glossary",
        "src": "వరిలో",
        "terms": ["paddy"],
        "ref": "In the paddy.",
        "checks": [{"feature": "case:locative", "expect": r"\bin\b"}],
    },
]


def test_check_expect_and_forbid() -> None:
    c = Check("tense:past", r"\bwent\b", r"\bwill\b")
    assert c.passes("I went") and not c.passes("I will go") and not c.passes("I WILL went")
    assert Check("x", forbid=r"\?").passes("You came.")


def test_load_probes_validates(tmp_path: Path) -> None:
    items = load_probes(_write(tmp_path, ROWS))
    assert [i.id for i in items] == ["a", "b", "c", "d"] and items[3].terms == ("paddy",)
    for bad, msg in [
        ([ROWS[0], ROWS[0]], "duplicate"),
        ([{**ROWS[0], "checks": [{"feature": "x", "expect": "("}]}], "bad regex"),
        ([{"id": "z", "category": "c", "src": "s", "checks": []}], "no checks"),
        ([{"id": "z", "category": "c", "src": " ", "checks": [{"feature": "f", "expect": "x"}]}], "src"),
        ([{**ROWS[0], "checks": [{"feature": "x"}]}], "neither"),
    ]:
        with pytest.raises(ValueError, match=msg):
            load_probes(_write(tmp_path, bad))


def test_score_probes(tmp_path: Path) -> None:
    items = load_probes(_write(tmp_path, ROWS))
    hyps = {"a": "He is at school.", "b": "He went to school.", "d": "Pests in the paddy."}  # c missing
    rep = score_probes(items, hyps, sentinels_ok={"d": True})
    assert rep["missing_hypotheses"] == 1 and rep["accuracy"] == pytest.approx(75.0)
    assert rep["categories"]["case"]["accuracy"] == 100.0 and rep["categories"]["verb:past"]["accuracy"] == 0.0
    assert rep["features"]["case:locative"] == {"accuracy": 100.0, "n": 2}
    assert rep["feature_groups"]["case"] == {"accuracy": 100.0, "n": 3}
    assert rep["pairs"] == {"n": 1, "accuracy": 100.0}
    assert rep["dialects"]["D3"]["accuracy"] == 0.0 and rep["dialects"]["standard"]["n"] == 3
    assert rep["term_accuracy"] == 100.0 and rep["sentinel_survival"] == 100.0
    assert rep["chrf_n"] == 1 and rep["chrf"] > 0
    assert rep["review_pending"] == 4
    md = to_markdown(rep, "t")
    assert "Draft probe set" in md and "| case | 2 |" in md and "| D3 |" in md


def test_terms_must_appear(tmp_path: Path) -> None:
    items = load_probes(_write(tmp_path, ROWS[3:]))
    rep = score_probes(items, {"d": "Pests in the rice crop."})
    assert rep["term_accuracy"] == 0.0 and rep["accuracy"] == 0.0


def test_compare_reports_largest_category_drop(tmp_path: Path) -> None:
    items = load_probes(_write(tmp_path, ROWS[:3]))
    base = score_probes(items, {"a": "at school", "b": "to school", "c": "I went"})
    worse = score_probes(items, {"a": "at school", "b": "school", "c": "I went"})
    cmp = compare(base, worse)
    assert cmp["category_deltas"]["case"] == pytest.approx(-50.0)
    assert cmp["max_category_drop"] == pytest.approx(50.0) and cmp["accuracy_delta"] < 0


# --- committed probe files ------------------------------------------------------------------
def _generator():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("make_probes", ROOT / "tools" / "make_probes.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["make_probes"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_committed_probe_files_match_generator() -> None:
    gen = _generator()
    for name, rows in (("morph_te.jsonl", gen.build_morph()), ("glossary_te.jsonl", gen.build_glossary())):
        expected = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        assert (ROOT / "probes" / name).read_text(encoding="utf-8") == expected, f"regenerate {name}"
    assert (ROOT / "glossaries" / "probe_terms.tsv").read_text(encoding="utf-8") == gen.GLOSSARY_TSV


def test_probe_sets_are_well_formed() -> None:
    morph = load_probes(ROOT / "probes" / "morph_te.jsonl")
    assert len(morph) >= 250
    cats = {i.category for i in morph}
    assert {"case", "number", "verb:past", "verb:nonpast", "verb:progressive", "negation", "clitic", "sandhi"} <= cats
    assert {"codemix", "dialect"} <= cats
    assert {i.dialect for i in morph if i.dialect} == {"D1", "D2", "D3", "D4"}
    for it in morph:
        assert unicodedata.normalize("NFC", it.src) == it.src
        assert it.review == "pending"
    # Minimal pairs really are pairs.
    pairs: dict[str, int] = {}
    for it in morph:
        if it.pair:
            pairs[it.pair] = pairs.get(it.pair, 0) + 1
    assert all(n >= 2 for n in pairs.values())


@pytest.mark.parametrize("mode", ["attach", "separate", "swallow"])
def test_glossary_probes_hit_every_listed_term(mode: str) -> None:
    gl = Glossary.from_tsv(ROOT / "glossaries" / "probe_terms.tsv", suffix_mode=mode)  # type: ignore[arg-type]
    for it in load_probes(ROOT / "probes" / "glossary_te.jsonl"):
        assert it.ref and it.terms
        prot, hits = gl.apply(it.src, "en")
        assert set(it.terms) <= {h.entry.targets["en"] for h in hits}, it.id
        assert "XPH" in prot.text
