"""MT experiment commands end to end with fakes (no downloads, no IndicTrans2 weights)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import pytest

from telugu_asr.cli import build_parser, main

ROOT = Path(__file__).resolve().parents[1]


def _jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def test_every_mt_command_is_registered() -> None:
    names = build_parser()._subparsers._group_actions[0].choices  # type: ignore[union-attr]
    for cmd in (
        "tokstats",
        "probe",
        "mt-eval",
        "trim-vocab",
        "trim-verify",
        "make-student",
        "distill-data",
        "asr-pairs",
        "mt-train",
        "merge-lora",
        "soup",
        "mt-bench",
        "mt-testset",
        "prereg",
    ):
        assert cmd in names


def test_probe_scores_existing_translations(tmp_path: Path) -> None:
    rows = [json.loads(x) for x in (ROOT / "probes" / "morph_te.jsonl").read_text(encoding="utf-8").splitlines()]
    hyps = _jsonl(tmp_path / "h.jsonl", [{"id": r["id"], "hyp": "I went to the school"} for r in rows])
    base = tmp_path / "base"
    assert (
        main(
            [
                "probe",
                "--probes",
                str(ROOT / "probes" / "morph_te.jsonl"),
                "--hypotheses",
                str(hyps),
                "--out-dir",
                str(base),
            ]
        )
        == 0
    )
    rep = json.loads((base / "probe.json").read_text())
    assert rep["n_items"] == len(rows) and 0 < rep["accuracy"] < 100
    out = tmp_path / "again"
    assert (
        main(
            [
                "probe",
                "--probes",
                str(ROOT / "probes" / "morph_te.jsonl"),
                "--hypotheses",
                str(hyps),
                "--compare-to",
                str(base / "probe.json"),
                "--out-dir",
                str(out),
            ]
        )
        == 0
    )
    assert json.loads((out / "probe.compare.json").read_text())["max_category_drop"] == 0.0


def test_mt_eval_with_hypotheses_and_paired(tmp_path: Path) -> None:
    ts = _jsonl(
        tmp_path / "t.jsonl",
        [
            {"id": "1", "src": "వరి", "ref": "paddy field", "dialect": "D1", "speaker": "a"},
            {"id": "2", "src": "పత్తి", "ref": "cotton crop", "dialect": "D3", "speaker": "b"},
        ],
    )
    a = _jsonl(tmp_path / "a.jsonl", [{"id": "1", "hyp": "paddy"}, {"id": "2", "hyp": "cotton"}])
    b = _jsonl(tmp_path / "b.jsonl", [{"id": "1", "hyp": "paddy field"}, {"id": "2", "hyp": "cotton crop"}])
    out = tmp_path / "eval"
    assert (
        main(
            [
                "mt-eval",
                "--test-set",
                str(ts),
                "--hypotheses",
                str(b),
                "--compare-to",
                str(a),
                "--n-boot",
                "50",
                "--out-dir",
                str(out),
            ]
        )
        == 0
    )
    rep = json.loads((out / "report.json").read_text())
    assert rep["overall"]["chrf"]["score"] == pytest.approx(100.0) and set(rep["groups"]) == {"D1", "D3"}
    assert json.loads((out / "paired.json").read_text())["delta"] > 0
    assert (out / "paired.md").exists() and (out / "report.md").exists()


def test_mt_testset_converter(tmp_path: Path) -> None:
    (tmp_path / "te.txt").write_text("వరి\nపత్తి\n", encoding="utf-8")
    (tmp_path / "en.txt").write_text("paddy\ncotton\n", encoding="utf-8")
    out = tmp_path / "ts.jsonl"
    assert (
        main(
            [
                "mt-testset",
                "--src",
                str(tmp_path / "te.txt"),
                "--ref",
                str(tmp_path / "en.txt"),
                "--group",
                "in22conv",
                "--id-prefix",
                "c",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert rows[1] == {"id": "c2", "src": "పత్తి", "ref": "cotton", "group": "in22conv"}
    (tmp_path / "short.txt").write_text("x\n", encoding="utf-8")
    assert (
        main(["mt-testset", "--src", str(tmp_path / "te.txt"), "--ref", str(tmp_path / "short.txt"), "--out", str(out)])
        == 1
    )


def test_asr_pairs(tmp_path: Path) -> None:
    man = _jsonl(
        tmp_path / "m.jsonl",
        [
            {"id": "u1", "audio_filepath": "a.wav", "text": "వరిలో పురుగులు", "speaker": "s1", "dialect": "D3"},
            {"id": "u2", "audio_filepath": "b.wav", "text": "పత్తి", "speaker": "s2", "dialect": "D1"},
        ],
    )
    hyps = _jsonl(tmp_path / "h.jsonl", [{"id": "u1", "hyp": "వరి లో పురుగులు"}, {"id": "u2", "hyp": ""}])
    tr = _jsonl(tmp_path / "t.jsonl", [{"id": "u1", "ref": "Pests in the paddy."}, {"id": "u2", "ref": "Cotton."}])
    out = tmp_path / "pairs.jsonl"
    assert (
        main(
            [
                "asr-pairs",
                "--manifest",
                str(man),
                "--hypotheses",
                str(hyps),
                "--translations",
                str(tr),
                "--include-clean",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["u1", "u1:clean"]  # u2 has an empty ASR hypothesis
    assert rows[0]["src"] == "వరి లో పురుగులు" and rows[0]["dialect"] == "D3" and rows[1]["src"] == "వరిలో పురుగులు"


def test_prereg_on_empty_results(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "prereg.md"
    assert (
        main(
            [
                "prereg",
                "--config",
                str(ROOT / "configs" / "mt_experiments.yaml"),
                "--root",
                str(tmp_path),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert "not-started" in out.read_text() and json.loads(out.with_suffix(".json").read_text())["version"] == 1
    assert "MISSING" in capsys.readouterr().out


# --- commands that load IndicTrans2, with the loaders replaced by fakes -------------------------
def test_tokstats_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_tokenizer: Any, fake_processor: Any
) -> None:
    import telugu_asr.mt.it2 as it2

    monkeypatch.setattr(it2, "load_tokenizer", lambda model_id: fake_tokenizer)
    monkeypatch.setattr(it2, "load_processor", lambda inference=False: fake_processor)
    man = _jsonl(
        tmp_path / "m.jsonl",
        [
            {"id": "1", "audio_filepath": "x", "text": "రైతు పొలాల్లో పని చేస్తున్నాడు", "dialect": "D1"},
            {"id": "2", "audio_filepath": "x", "text": "రైతు పొలంలో పని చేసిండు", "dialect": "D3"},
        ],
    )
    out = tmp_path / "E1"
    assert main(["tokstats", "--input", str(man), "--out-dir", str(out)]) == 0
    rep = json.loads((out / "tokstats.json").read_text())
    assert set(rep["groups"]) == {"D1", "D3"} and rep["reference_group"] == "D1"
    assert rep["meta"]["spm_type"] in ("unigram", "unknown") and rep["overall"]["fertility"] > 1


def test_trim_vocab_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_tokenizer: Any, fake_processor: Any
) -> None:
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from test_vocab_trim import FakeIT2

    import telugu_asr.mt.it2 as it2

    vocab = len(fake_tokenizer.src_encoder)
    monkeypatch.setattr(it2, "load_tokenizer", lambda model_id: fake_tokenizer)
    monkeypatch.setattr(it2, "load_processor", lambda inference=False: fake_processor)
    monkeypatch.setattr(it2, "ensure_remote_code", lambda src, out: ([], []))

    class Loader:
        made: ClassVar[list[Any]] = []

        @classmethod
        def from_pretrained(cls, model_id: str, **kw: Any) -> Any:
            m = FakeIT2(vocab, vocab, tied=True)
            cls.made.append(m)
            return m

    monkeypatch.setattr(transformers, "AutoModelForSeq2SeqLM", Loader)
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("రైతు పొలాల్లో పని చేస్తున్నాడు\nవరిలో పురుగులు కనిపించాయి\n", encoding="utf-8")
    out = tmp_path / "trimmed"
    assert main(["trim-vocab", "--corpus", str(corpus), "--heldout", str(corpus), "--out-dir", str(out)]) == 0
    rep = json.loads((out / "trim_report.json").read_text())
    assert rep["src"]["kept"] < rep["src"]["original_size"] == vocab
    assert rep["heldout_src_coverage"]["coverage"] == 1.0
    assert Loader.made[-1].config.encoder_vocab_size == rep["src"]["kept"]
    assert (out / "dict.SRC.json").exists() and (out / "trim_manifest.json").exists()


def test_make_student_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_tokenizer: Any) -> None:
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from test_student import _tiny_m2m

    import telugu_asr.mt.it2 as it2

    monkeypatch.setattr(it2, "load_tokenizer", lambda model_id: fake_tokenizer)
    monkeypatch.setattr(it2, "ensure_remote_code", lambda src, out: ([], []))

    class Loader:
        @classmethod
        def from_pretrained(cls, model_id: str, **kw: Any) -> Any:
            return _tiny_m2m(dec_layers=4)

    monkeypatch.setattr(transformers, "AutoModelForSeq2SeqLM", Loader)
    out = tmp_path / "student"
    assert main(["make-student", "--decoder-layers", "2", "--out-dir", str(out)]) == 0
    rec = json.loads((out / "student.json").read_text())
    assert rec["decoder_kept"] == [0, 3] and rec["decoder_from"] == 4
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["decoder_layers"] == 2
    reloaded = transformers.M2M100ForConditionalGeneration.from_pretrained(out)
    assert len(reloaded.get_decoder().layers) == 2
