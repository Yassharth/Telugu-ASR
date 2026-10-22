"""E3/E5 trainer on a tiny M2M100 with the IndicTrans2-style fake tokenizer (CPU, seconds)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from telugu_asr.mt.train import TrainConfig, inverse_sqrt, read_pairs

ROOT = Path(__file__).resolve().parents[1]


def test_train_config_validation() -> None:
    with pytest.raises(ValueError, match="replay_ratio"):
        TrainConfig(replay_ratio=1.0)
    with pytest.raises(ValueError, match="method"):
        TrainConfig(method="qlora")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown training options"):
        TrainConfig.from_dict({"learning_rate": 1e-3})
    assert TrainConfig.from_dict({"lr": 1e-3, "method": "full"}).lr == 1e-3


def test_read_pairs(tmp_path: Path) -> None:
    (tmp_path / "a.jsonl").write_text(
        '{"id": "x", "src": "వరి", "ref": "paddy"}\n{"src": "s", "tgt": "t"}\n', encoding="utf-8"
    )
    assert read_pairs(tmp_path / "a.jsonl") == [("x", "వరి", "paddy"), ("a:2", "s", "t")]
    (tmp_path / "b.tsv").write_text("వరి\tpaddy\n# c\nపత్తి\tcotton\n", encoding="utf-8")
    assert read_pairs(tmp_path / "b.tsv", limit=1) == [("b:1", "వరి", "paddy")]
    (tmp_path / "c.jsonl").write_text('{"src": "s"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="'ref'"):
        read_pairs(tmp_path / "c.jsonl")


def test_inverse_sqrt_schedule() -> None:
    assert inverse_sqrt(50, 100) == pytest.approx(0.5)
    assert inverse_sqrt(100, 100) == pytest.approx(1.0)
    assert inverse_sqrt(400, 100) == pytest.approx(0.5)
    assert inverse_sqrt(0, 0) == pytest.approx(1.0)


def _need_torch() -> Any:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("sentencepiece")
    return torch


def _model(vocab: int) -> Any:
    torch = _need_torch()
    from transformers import M2M100Config, M2M100ForConditionalGeneration

    torch.manual_seed(0)
    cfg = M2M100Config(
        vocab_size=vocab,
        d_model=32,
        encoder_layers=2,
        decoder_layers=2,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        max_position_embeddings=128,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
        decoder_start_token_id=2,
        dropout=0.0,
    )
    return M2M100ForConditionalGeneration(cfg)


def _data(tmp_path: Path) -> tuple[Path, Path]:
    rows = [json.loads(x) for x in (ROOT / "probes" / "glossary_te.jsonl").read_text(encoding="utf-8").splitlines()]
    train = tmp_path / "train.jsonl"
    train.write_text(
        "".join(json.dumps({"id": r["id"], "src": r["src"], "ref": r["ref"]}, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    dev = tmp_path / "dev.jsonl"
    dev.write_text(
        "".join(json.dumps({"src": r["src"], "ref": r["ref"]}, ensure_ascii=False) + "\n" for r in rows[:8]),
        encoding="utf-8",
    )
    return train, dev


def test_collate_pads_source_left_and_labels_right(fake_tokenizer: Any) -> None:
    _need_torch()
    from telugu_asr.mt.it2 import SourceEncoder
    from telugu_asr.mt.train import collate

    enc = SourceEncoder(fake_tokenizer)
    batch = collate(
        [("tel_Telu eng_Latn वरि", [5, 2]), ("tel_Telu eng_Latn वरि लो पत्ति", [5, 6, 7, 2])], enc, 1, False, "cpu"
    )
    ids, mask, labels = batch["input_ids"], batch["attention_mask"], batch["labels"]
    assert ids.shape == mask.shape and ids[0, 0].item() == 1 and mask[0, 0].item() == 0 and mask[1].all()
    assert labels[0].tolist() == [5, 2, -100, -100]


def test_full_training_lowers_dev_loss(tmp_path: Path, fake_tokenizer: Any, fake_processor: Any) -> None:
    from telugu_asr.mt.it2 import SourceEncoder
    from telugu_asr.mt.train import Components, TrainConfig, dev_loss, encode_pairs, train

    train_f, dev_f = _data(tmp_path)
    comps = Components(_model(len(fake_tokenizer.src_encoder)), fake_tokenizer, fake_processor)
    cfg = TrainConfig(
        model_id=str(tmp_path / "local-model"),  # local path: no hub lookups when copying remote code
        out_dir=str(tmp_path / "run"),
        train=[str(train_f)],
        dev=str(dev_f),
        method="full",
        lr=3e-3,
        warmup_steps=5,
        max_steps=40,
        batch_size=8,
        grad_accum=1,
        eval_every=10,
        patience=10,
        label_smoothing=0.0,
        sampling_alpha=0.1,
        device="cpu",
    )
    dev_ex = encode_pairs(read_pairs(dev_f), comps, cfg)
    before = dev_loss(comps.model, dev_ex, SourceEncoder(fake_tokenizer), 1, 8, "cpu")
    summary = train(cfg, comps)
    assert summary["best_dev_loss"] < before
    assert summary["train_examples"] == 24 and summary["dev_examples"] == 8
    assert summary["trainable_params"] == summary["total_params"]
    run = tmp_path / "run"
    assert (run / "best" / "train_config.json").exists() and (run / "last").is_dir()
    log = [json.loads(x) for x in (run / "train_log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in log] == [10, 20, 30, 40]
    assert json.loads((run / "train_summary.json").read_text())["sampling"]["alpha"] == 0.1


def test_lora_training_and_replay(tmp_path: Path, fake_tokenizer: Any, fake_processor: Any) -> None:
    pytest.importorskip("peft")
    from telugu_asr.mt.train import Components, TrainConfig, train

    train_f, dev_f = _data(tmp_path)
    comps = Components(_model(len(fake_tokenizer.src_encoder)), fake_tokenizer, fake_processor)
    cfg = TrainConfig(
        out_dir=str(tmp_path / "lora"),
        train=[str(train_f)],
        dev=str(dev_f),
        replay=str(dev_f),
        replay_ratio=0.5,
        method="lora",
        lora_r=4,
        lora_alpha=8,
        max_steps=3,
        batch_size=4,
        grad_accum=1,
        eval_every=3,
        warmup_steps=1,
        device="cpu",
    )
    summary = train(cfg, comps)
    assert summary["replay_per_batch"] == 2 and summary["replay_examples"] == 8
    assert summary["trainable_params"] < summary["total_params"]
    assert (tmp_path / "lora" / "last" / "adapter_config.json").exists()


def test_training_requires_data(tmp_path: Path, fake_tokenizer: Any, fake_processor: Any) -> None:
    _need_torch()
    from telugu_asr.mt.train import Components, train

    with pytest.raises(ValueError, match="no training files"):
        train(TrainConfig(out_dir=str(tmp_path)), Components(None, fake_tokenizer, fake_processor))


def test_soup_state_dicts() -> None:
    torch = _need_torch()
    from telugu_asr.mt.train import soup_state_dicts

    a = {"w": torch.zeros(2), "n": torch.tensor([3])}
    b = {"w": torch.ones(2), "n": torch.tensor([3])}
    out = soup_state_dicts(a, b, 0.25)
    assert torch.allclose(out["w"], torch.full((2,), 0.25)) and out["n"].item() == 3
    with pytest.raises(ValueError, match="different parameter names"):
        soup_state_dicts(a, {"w": torch.ones(2)}, 0.5)
    with pytest.raises(ValueError, match="shape"):
        soup_state_dicts(a, {"w": torch.ones(3), "n": torch.tensor([3])}, 0.5)
    with pytest.raises(ValueError, match="weight"):
        soup_state_dicts(a, b, 1.5)
