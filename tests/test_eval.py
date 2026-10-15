from __future__ import annotations

import json

import pytest

from telugu_asr.eval.fairness import ScoredUtt, fairness_report, paired_comparison
from telugu_asr.eval.harness import run
from telugu_asr.eval.metrics import (
    EditCounts,
    align_counts,
    char_counts,
    corpus_rate,
    english_span_exact_match,
    wer_nospace_counts,
    word_counts,
)
from telugu_asr.eval.pswer import PSWER, fold_word


def test_align_basic() -> None:
    c = align_counts("a b c d".split(), "a x c".split())
    assert (c.sub, c.dele, c.ins, c.ref_len) == (1, 1, 0, 4)
    assert c.rate == pytest.approx(50.0)


def test_empty_edge_cases() -> None:
    assert word_counts("", "").rate == 0.0
    assert word_counts("", "అదనపు").ins == 1
    assert word_counts("నేను వచ్చాను", "").dele == 2


def test_corpus_rate_is_not_mean_of_rates() -> None:
    counts = [EditCounts(1, 0, 0, 1), EditCounts(0, 0, 0, 9)]
    assert corpus_rate(counts) == pytest.approx(10.0)  # mean of rates would be 50


def test_cer_and_nospace() -> None:
    assert char_counts("వరిలో", "వరిలో").errors == 0
    assert word_counts("వరిలో", "వరి లో").errors == 2
    assert wer_nospace_counts("వరిలో", "వరి లో").errors == 0


def test_english_span_em() -> None:
    assert english_span_exact_match("నేను Office కి", "నేను office కి") == (1, 1)
    assert english_span_exact_match("నేను Office కి", "నేను ఆఫీస్ కి") == (0, 1)
    assert english_span_exact_match("నేను వచ్చాను", "x") == (0, 0)


def test_fold_anusvara_homorganic() -> None:
    assert fold_word("సమ్బంధం") == fold_word("సంబంధం")
    assert fold_word("అన్న") == "అన్న"  # geminate nasal is not an anusvara variant
    assert fold_word("గుఱ్ఱం") == fold_word("గుర్రం")


def test_pswer_hard_vs_soft() -> None:
    hard = PSWER()
    assert hard.counts("సంబంధం ఉంది", "సమ్బంధం ఉంది").errors == 0
    assert hard.counts("పాలు", "పలు").errors == 1  # vowel length is phonemic: not folded
    soft = PSWER(soft=True)
    assert 0 < soft.counts("పాలు", "పలు").errors < 1


def test_pswer_lexicon_mode() -> None:
    ps = PSWER(lexicon={"కాఫీ": "k aa ph ii", "కాఫి": "k aa ph ii"})
    assert ps.counts("కాఫీ", "కాఫి").errors == 0


def _utts(rates: dict[str, list[tuple[str, int]]]) -> list[ScoredUtt]:
    out: list[ScoredUtt] = []
    k = 0
    for group, rows in rates.items():
        for spk, errs in rows:
            out.append(ScoredUtt(f"u{k}", group, spk, EditCounts(float(errs), 0.0, 0.0, 10)))
            k += 1
    return out


def test_fairness_disparity_and_ci() -> None:
    utts = _utts({"D1": [("s1", 1), ("s2", 1), ("s3", 1)], "D2": [("s4", 3), ("s5", 3), ("s6", 4)]})
    rep = fairness_report(utts, n_resamples=200, seed=1)
    rates = {g.group: g.rate for g in rep.groups}
    assert rates["D1"] == pytest.approx(10.0)
    assert rates["D2"] == pytest.approx(100 / 3)
    assert rep.disparity == pytest.approx(100 / 3 - 10)
    d2 = next(g for g in rep.groups if g.group == "D2")
    assert d2.ci_low <= d2.rate <= d2.ci_high
    assert d2.n_speakers == 3


def test_paired_comparison_detects_regression() -> None:
    a = _utts({"D1": [("s1", 1), ("s2", 1)], "D2": [("s3", 1), ("s4", 1)]})
    b = [
        ScoredUtt(u.id, u.group, u.speaker, EditCounts(u.counts.errors + (2 if u.group == "D2" else 0), 0, 0, 10))
        for u in a
    ]
    res = {r.group: r for r in paired_comparison(a, b, n_resamples=200, seed=1)}
    assert res["D1"].delta == pytest.approx(0.0)
    assert res["D2"].delta == pytest.approx(20.0)
    assert res["D2"].p_b_not_worse == 0.0


def test_harness_end_to_end(tmp_path) -> None:  # type: ignore[no-untyped-def]
    man = tmp_path / "m.jsonl"
    hyp = tmp_path / "h.jsonl"
    rows = [
        {"id": "a", "audio_filepath": "a.wav", "text": "నేను బడికి వెళ్ళాను", "speaker": "s1", "dialect": "D1"},
        {"id": "b", "audio_filepath": "b.wav", "text": "సంబంధం ఉంది", "speaker": "s2", "dialect": "D3"},
        {"id": "c", "audio_filepath": "c.wav", "text": "వరిలో నీరు", "speaker": "s3", "dialect": "D3"},
    ]
    man.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    hyp.write_text(
        "\n".join(
            json.dumps(h, ensure_ascii=False)
            for h in [
                {"id": "a", "hyp": "నేను బడికి వెళ్ళాను"},
                {"id": "b", "hyp": "సమ్బంధం ఉంది"},
            ]
        ),
        encoding="utf-8",
    )
    rep = run(
        {
            "manifest": str(man),
            "hypotheses": str(hyp),
            "output_dir": str(tmp_path / "out"),
            "metrics": ["wer", "pswer"],
            "bootstrap": {"n_resamples": 50},
        }
    )
    assert rep["metrics"]["wer"]["missing_hypotheses"] == 1
    wer_groups = {g["group"]: g["rate"] for g in rep["metrics"]["wer"]["fairness"]["groups"]}
    ps_groups = {g["group"]: g["rate"] for g in rep["metrics"]["pswer"]["fairness"]["groups"]}
    assert wer_groups["D1"] == 0.0
    assert ps_groups["D3"] < wer_groups["D3"]  # benign anusvara variant forgiven by PS-WER only
    assert (tmp_path / "out" / "report.md").read_text(encoding="utf-8").startswith("# Evaluation report")
