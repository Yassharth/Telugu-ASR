"""Corpus chrF++/BLEU with cluster-bootstrap CIs, group gap and paired comparison."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sacrebleu.metrics import BLEU, CHRF

from telugu_asr.eval.mt_eval import (
    MTItem,
    evaluate,
    paired,
    paired_to_markdown,
    read_test_set,
    read_translations,
    to_markdown,
    write_translations,
)

REFS = [
    "The farmer went to the field.",
    "Water stagnated in the paddy field.",
    "I bought seeds from the market.",
    "She did not come yesterday.",
    "We sowed the seeds in June.",
    "The price of cotton fell.",
]
GOOD = [
    "The farmer went to the field.",
    "Water stood in the paddy field.",
    "I bought seeds from the market.",
    "She did not come yesterday.",
    "We sowed seeds in June.",
    "Cotton prices fell.",
]
BAD = ["farmer field", "water paddy", "seeds market", "she come", "seeds June", "cotton"]


def _items() -> list[MTItem]:
    groups = ["D1", "D1", "D1", "D3", "D3", "D3"]
    speakers = ["s1", "s1", "s2", "s3", "s4", "s4"]
    return [MTItem(str(i), f"src {i}", r, g, s) for i, (r, g, s) in enumerate(zip(REFS, groups, speakers, strict=True))]


def test_read_test_set_jsonl_and_tsv(tmp_path: Path) -> None:
    j = tmp_path / "t.jsonl"
    j.write_text(
        '{"id": "a", "src": "వరి", "ref": "paddy", "dialect": "D2", "speaker": "x"}\n'
        '{"id": "b", "src": "s", "ref": "r"}\n',
        encoding="utf-8",
    )
    items = read_test_set(j)
    assert items[0] == MTItem("a", "వరి", "paddy", "D2", "x") and items[1].group == "all"
    t = tmp_path / "t.tsv"
    t.write_text("# comment\nవరి\tpaddy\tD1\nపత్తి\tcotton\n", encoding="utf-8")
    assert [(i.id, i.group) for i in read_test_set(t)] == [("2", "D1"), ("3", "all")]
    (tmp_path / "dup.jsonl").write_text('{"id": 1, "src": "a", "ref": "b"}\n{"id": 1, "src": "a", "ref": "b"}\n')
    with pytest.raises(ValueError, match="duplicate"):
        read_test_set(tmp_path / "dup.jsonl")
    (tmp_path / "bad.jsonl").write_text('{"id": 1, "src": "a"}\n')
    with pytest.raises(ValueError, match="'src' and 'ref'"):
        read_test_set(tmp_path / "bad.jsonl")


def test_translation_files_roundtrip(tmp_path: Path) -> None:
    write_translations(tmp_path / "h.jsonl", {"a": "x", "b": ""}, {"a": {"raw": "XPH0X"}})
    assert read_translations(tmp_path / "h.jsonl") == {"a": "x", "b": ""}
    assert json.loads((tmp_path / "h.jsonl").read_text().splitlines()[0])["raw"] == "XPH0X"


def test_evaluate_matches_sacrebleu_and_reports_groups() -> None:
    items = _items()
    hyps = {it.id: h for it, h in zip(items, GOOD, strict=True)}
    rep = evaluate(items, hyps, n_boot=200, seed=1)
    chrf = CHRF(word_order=2).corpus_score(GOOD, [REFS]).score
    bleu = BLEU().corpus_score(GOOD, [REFS]).score
    o = rep["overall"]
    assert o["chrf"]["score"] == pytest.approx(chrf) and o["bleu"]["score"] == pytest.approx(bleu)
    assert o["chrf"]["ci_low"] <= o["chrf"]["score"] <= o["chrf"]["ci_high"]
    d1 = CHRF(word_order=2).corpus_score(GOOD[:3], [REFS[:3]]).score
    assert rep["groups"]["D1"]["chrf"]["score"] == pytest.approx(d1) and rep["groups"]["D1"]["n"] == 3
    assert rep["gap"]["chrf"] == pytest.approx(
        abs(rep["groups"]["D1"]["chrf"]["score"] - rep["groups"]["D3"]["chrf"]["score"])
    )
    assert rep["cluster"] == "speaker" and rep["missing_hypotheses"] == 0
    assert "| D3 | 3 |" in to_markdown(rep)


def test_missing_hypotheses_score_as_empty() -> None:
    items = _items()
    rep = evaluate(items, {"0": GOOD[0]}, n_boot=50)
    assert rep["missing_hypotheses"] == 5 and rep["overall"]["chrf"]["score"] < 30


def test_source_latin_words_preserved() -> None:
    items = [
        MTItem("1", "నేను bank కి వెళ్ళాను", "I went to the bank."),
        MTItem("2", "meeting లో ఉన్నాను", "I am in a meeting."),
    ]
    rep = evaluate(items, {"1": "I went to the bank.", "2": "I am in a conference."}, n_boot=20)
    assert rep["src_latin_preserved"] == {"hit": 1, "total": 2, "rate": 50.0}


def test_paired_comparison() -> None:
    items = _items()
    good = {it.id: h for it, h in zip(items, GOOD, strict=True)}
    bad = {it.id: h for it, h in zip(items, BAD, strict=True)}
    same = paired(items, good, good, n_boot=200)
    assert same["delta"] == 0.0 and same["groups"]["ALL"]["p_b_not_worse"] == 1.0
    assert same["gap"]["delta"] == 0.0
    worse = paired(items, good, bad, n_boot=200)
    g = worse["groups"]["ALL"]
    assert g["delta"] < 0 and g["ci_high"] < 0 and g["p_b_not_worse"] == 0.0
    assert worse["min_group_delta"] < 0 and set(worse["groups"]) == {"ALL", "D1", "D3"}
    assert "Δ (B−A)" in paired_to_markdown(worse, "a", "b")


def test_empty_test_set_rejected() -> None:
    with pytest.raises(ValueError):
        evaluate([], {})
