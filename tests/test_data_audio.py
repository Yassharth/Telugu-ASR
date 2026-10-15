from __future__ import annotations

import numpy as np
import pytest

from telugu_asr.audio.augment import apply_rir, mix_at_snr
from telugu_asr.audio.io import AudioError, to_mono, validate
from telugu_asr.audio.vad import energy_vad, split_long
from telugu_asr.config import load_pipeline_config
from telugu_asr.data.audit import leakage, summarize
from telugu_asr.data.manifest import Utterance, read_manifest, write_manifest
from telugu_asr.data.respin import respin_to_utterances
from telugu_asr.quant.calibration import stratified_calibration_set
from telugu_asr.types import Segment

SR = 16000


def _tone(seconds: float, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_validate_rejects_bad_audio() -> None:
    with pytest.raises(AudioError):
        validate(np.zeros(0, dtype=np.float32), SR)
    with pytest.raises(AudioError):
        validate(np.zeros(SR, dtype=np.float32), SR)
    with pytest.raises(AudioError):
        validate(np.array([np.nan] * SR, dtype=np.float32), SR)


def test_to_mono() -> None:
    assert to_mono(np.ones((10, 2))).shape == (10,)


def test_energy_vad_finds_two_regions() -> None:
    wav = np.concatenate([np.zeros(SR), _tone(1.0), np.zeros(SR), _tone(1.0), np.zeros(SR)]).astype(np.float32)
    segs = energy_vad(wav, SR)
    assert len(segs) == 2
    assert segs[0].start == pytest.approx(0.9, abs=0.05)
    assert segs[1].end == pytest.approx(4.1, abs=0.05)


def test_split_long() -> None:
    out = split_long([Segment(0.0, 45.0)], max_s=20.0)
    assert len(out) == 3 and all(s.duration <= 20.0 for s in out)


def test_mix_at_snr_hits_target() -> None:
    rng = np.random.default_rng(0)
    speech = _tone(1.0, 0.1)
    noise = rng.standard_normal(SR // 3).astype(np.float32)
    mixed = mix_at_snr(speech, noise, 10.0, rng)
    n = mixed - speech
    snr = 10 * np.log10(np.mean(speech**2) / np.mean(n**2))
    assert snr == pytest.approx(10.0, abs=0.2)


def test_rir_preserves_length_and_rms() -> None:
    speech = _tone(0.5, 0.2)
    out = apply_rir(speech, np.array([1.0, 0.0, 0.5, 0.25], dtype=np.float32))
    assert out.shape == speech.shape
    assert np.sqrt(np.mean(out**2)) == pytest.approx(np.sqrt(np.mean(speech**2)), rel=1e-3)


def test_manifest_roundtrip_utf8(tmp_path) -> None:  # type: ignore[no-untyped-def]
    utts = [Utterance("u1", "/a.wav", "తెలుగు వాక్యం", 1.5, "s1", "D3", "telangana")]
    p = tmp_path / "m.jsonl"
    write_manifest(utts, p)
    assert "తెలుగు" in p.read_text(encoding="utf-8")
    assert read_manifest(p) == utts


def test_respin_adapter_and_audit(tmp_path) -> None:  # type: ignore[no-untyped-def]
    for split, rows in {
        "train": [("D1_spk1_u1", "D1_spk1", "వరి పంట"), ("D3_spk2_u1", "D3_spk2", "పత్తి పంట")],
        "test": [("D1_spk9_u1", "D1_spk9", "వరి పంట"), ("Dx_spk8_u1", "Dx_spk8", "కొత్త వాక్యం")],
    }.items():
        d = tmp_path / split
        d.mkdir()
        (d / "wav.scp").write_text("".join(f"{u} wav/{u}.wav\n" for u, _, _ in rows), encoding="utf-8")
        (d / "text").write_text("".join(f"{u} {t}\n" for u, _, t in rows), encoding="utf-8")
        (d / "utt2spk").write_text("".join(f"{u} {s}\n" for u, s, _ in rows), encoding="utf-8")
        (d / "utt2dur").write_text("".join(f"{u} 3600\n" for u, _, _ in rows), encoding="utf-8")
    m = {"D1": "coastal_andhra", "D3": "telangana"}
    train, p_train = respin_to_utterances(tmp_path, "train", dialect3_map=m)
    test, p_test = respin_to_utterances(tmp_path, "test", dialect3_map=m)
    assert not p_train and len(p_test) == 1 and "no dialect" in p_test[0]
    assert train[1].dialect == "D3" and train[1].dialect3 == "telangana"
    stats = summarize(train)
    assert stats["train/D1"]["hours"] == 1.0
    leak = leakage(train, test)
    assert leak.speaker_overlap == []
    assert leak.sentence_overlap_count == 1 and leak.sentence_overlap_rate == 0.5


def test_stratified_calibration_balances_dialects() -> None:
    utts = [Utterance(f"a{i}", "x", "t", speaker=f"s{i % 3}", dialect="D1") for i in range(30)]
    utts += [Utterance(f"b{i}", "x", "t", speaker=f"t{i}", dialect="D2") for i in range(4)]
    chosen = stratified_calibration_set(utts, n_total=8, max_per_speaker=1)
    by = {d: sum(u.dialect == d for u in chosen) for d in ("D1", "D2")}
    assert by == {"D1": 3, "D2": 4}  # D1 capped by 3 speakers x 1


def test_pipeline_yaml_loads() -> None:
    cfg = load_pipeline_config("configs/pipeline.yaml")
    assert cfg.asr.decoder in {"ctc", "rnnt"}
    assert cfg.mt.model_ids["en"].endswith("dist-200M")


def test_config_rejects_unknown_key(tmp_path) -> None:  # type: ignore[no-untyped-def]
    p = tmp_path / "c.yaml"
    p.write_text("asr:\n  decodr: ctc\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown keys"):
        load_pipeline_config(p)
