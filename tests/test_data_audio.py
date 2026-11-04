from __future__ import annotations

import json

import numpy as np
import pytest

from telugu_asr.audio.augment import apply_rir, mix_at_snr
from telugu_asr.audio.io import AudioError, to_mono, validate
from telugu_asr.audio.vad import energy_vad, split_long
from telugu_asr.config import load_pipeline_config
from telugu_asr.data.audit import leakage, summarize
from telugu_asr.data.manifest import Utterance, read_manifest, write_manifest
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


def _wav(path) -> None:  # type: ignore[no-untyped-def]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"RIFF")  # existence is all prepare checks


def test_respin_native_meta_json(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import json

    from telugu_asr.data.respin import discover, load_source

    d = tmp_path / "RESPIN" / "IISc_RESPIN_train_te_small"
    meta = {
        "a_b_c_d_e_1": {"wav_path": "wavs/1.wav", "text": "వరి పంట", "dialect": "D3", "lid": "te", "duration": 3600},
        "a_b_c_d_e_2": {"wav_path": "wavs/2.wav", "text": "", "dialect": "D3", "lid": "te", "duration": 1},
        "x_y_z_w_v_3": {"wav_path": "wavs/3.wav", "text": "పత్తి", "dialect": "d1", "lid": "te", "duration": 2},
        "x_y_z_w_v_4": {"wav_path": "wavs/missing.wav", "text": "పత్తి", "dialect": "D1", "lid": "te"},
        "k_k_k_k_k_5": {"wav_path": "wavs/5.wav", "text": "ಕನ್ನಡ", "dialect": "D1", "lid": "kn", "duration": 2},
    }
    for i in (1, 2, 3, 5):
        _wav(d / "wavs" / f"{i}.wav")
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta_train_te_small.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "RESPIN" / "IISc_RESPIN_train_kn_small").mkdir()
    (tmp_path / "RESPIN" / "IISc_RESPIN_train_kn_small" / "meta_train_kn_small.json").write_text("{}")

    srcs = discover(tmp_path / "RESPIN", "te")
    assert [(s.kind, s.split, s.lang, s.variant) for s in srcs] == [("meta_json", "train", "te", "small")]
    utts, rep = load_source(srcs[0], "te", {"D1": "coastal_andhra", "D3": "telangana"})
    assert [u.id for u in utts] == ["a_b_c_d_e_1", "x_y_z_w_v_3"]
    assert utts[0].speaker == "a_b_c_d_e" and utts[0].dialect == "D3" and utts[0].dialect3 == "telangana"
    assert utts[1].dialect == "D1"  # case-normalised
    assert utts[0].audio_filepath == str(d / "wavs" / "1.wav")
    assert rep.missing_audio == 1 and rep.other_language == 1
    assert any("empty transcript" in p for p in rep.problems)


def test_respin_kaldi_tab_separated_with_utt2dialect_and_remap(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from telugu_asr.data.respin import discover, load_source

    audio = tmp_path / "audio"
    _wav(audio / "1.wav")
    _wav(audio / "2.wav")
    d = tmp_path / "kaldi" / "test_te"
    d.mkdir(parents=True)
    (d / "wav.scp").write_text("u_1\t/data/Database/RESPIN/Telugu/1.wav\nu_2\t/data/Database/RESPIN/Telugu/2.wav\n")
    (d / "text").write_text("u_1\tవరి పంట\nu_2\tపత్తి పంట \n", encoding="utf-8")
    (d / "utt2dialect").write_text("u_1\tD2\nu_2\tD4\n")
    (d / "utt2dur").write_text("u_1\t1.5\nu_2\t2.0\n")
    srcs = discover(tmp_path / "kaldi", "te")
    assert [(s.kind, s.split, s.lang) for s in srcs] == [("kaldi", "test", "te")]
    utts, rep = load_source(srcs[0], "te", wav_prefix_map={"/data/Database/RESPIN/Telugu/": str(audio) + "/"})
    assert rep.problems == []
    assert [(u.id, u.dialect, u.text, u.duration) for u in utts] == [
        ("u_1", "D2", "వరి పంట", 1.5),
        ("u_2", "D4", "పత్తి పంట", 2.0),
    ]


def test_respin_asru2023_utt2lang_dialects(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from telugu_asr.data.respin import discover, load_source

    d = tmp_path / "corpus" / "te" / "dev"
    d.mkdir(parents=True)
    (d / "wav.scp").write_text("s1_9_1 w/1.wav\n")
    (d / "text").write_text("s1_9_1 వరి\n", encoding="utf-8")
    (d / "utt2spk").write_text("s1_9_1 s1\n")
    (d / "utt2lang").write_text("s1_9_1\tD3\n")
    srcs = discover(tmp_path / "corpus", "te")
    assert [(s.split, s.lang) for s in srcs] == [("dev", "te")]
    utts, _ = load_source(srcs[0], "te", check_audio=False)
    assert utts[0].dialect == "D3" and utts[0].speaker == "s1"


def test_prepare_respin_cli_writes_split_manifests(tmp_path, capsys) -> None:  # type: ignore[no-untyped-def]
    import json

    from telugu_asr.cli import main

    root = tmp_path / "Desktop" / "RESPIN"
    for split, variant in (("train", "small"), ("train", "clean"), ("test", None)):
        name = f"meta_{split}_te" + (f"_{variant}" if variant else "") + ".json"
        d = root / f"IISc_RESPIN_{split}_te" if variant is None else root / f"IISc_RESPIN_{split}_te_{variant}"
        d.mkdir(parents=True, exist_ok=True)
        meta = {
            f"{split}_s_s_s_s_{i}": {
                "wav_path": f"{i}.wav",
                "text": "వరి",
                "dialect": f"D{i}",
                "lid": "te",
                "duration": 1.0,
            }
            for i in (1, 2)
        }
        (d / name).write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    cfg = tmp_path / "data.yaml"
    cfg.write_text(f"respin:\n  root: {root}\n  out_dir: {tmp_path / 'm'}\n")
    assert main(["prepare-respin", "--config", str(cfg), "--list"]) == 0
    assert "train_small" in capsys.readouterr().out
    assert main(["prepare-respin", "--config", str(cfg), "--no-check-audio"]) == 0
    out = tmp_path / "m"
    assert sorted(p.name for p in out.glob("*.jsonl")) == [
        "respin_te_test.jsonl",
        "respin_te_train.jsonl",
        "respin_te_train_clean.jsonl",
        "respin_te_train_small.jsonl",
    ]
    assert len(read_manifest(out / "respin_te_train.jsonl")) == 2  # union de-duplicated by id
    assert main(["prepare-respin", "--config", str(cfg), "--root", str(tmp_path / "nope")]) == 1


def test_audit_leakage() -> None:
    train = [Utterance("a", "x", "వరి పంట", 3600, "s1", "D1"), Utterance("b", "x", "పత్తి పంట", 3600, "s2", "D3")]
    test = [Utterance("c", "x", "వరి పంట", 1, "s9", "D1"), Utterance("d", "x", "కొత్త", 1, "s8", "D3")]
    assert summarize(train)["NA/D1"]["hours"] == 1.0
    leak = leakage(train, test)
    assert leak.speaker_overlap == [] and leak.sentence_overlap_count == 1 and leak.sentence_overlap_rate == 0.5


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


def test_check_audio_rejects_silent_and_corrupt_files(tmp_path, capsys) -> None:  # type: ignore[no-untyped-def]
    sf = pytest.importorskip("soundfile")
    from telugu_asr.cli import main

    sf.write(tmp_path / "ok.wav", _tone(1.0), SR)
    sf.write(tmp_path / "silent.wav", np.zeros(SR, dtype=np.float32), SR)
    (tmp_path / "corrupt.wav").write_bytes(b"RIFF not really a wav")
    utts = [Utterance(n, str(tmp_path / f"{n}.wav"), "t", 1.0, "s1", "D1") for n in ("ok", "silent", "corrupt")]
    utts.append(Utterance("missing", str(tmp_path / "missing.wav"), "t", 1.0, "s1", "D1"))
    write_manifest(utts, tmp_path / "m.jsonl")

    rc = main(
        [
            "check-audio",
            "--manifest", str(tmp_path / "m.jsonl"),
            "--out", str(tmp_path / "bad.jsonl"),
            "--write-clean", str(tmp_path / "clean.jsonl"),
            "--workers", "2",
        ]
    )  # fmt: skip

    assert rc == 0
    bad = {r["id"]: r["error"] for r in map(json.loads, (tmp_path / "bad.jsonl").read_text("utf-8").splitlines())}
    assert set(bad) == {"silent", "corrupt", "missing"}
    assert "digital silence" in bad["silent"] and "not found" in bad["missing"]
    assert [u.id for u in read_manifest(tmp_path / "clean.jsonl")] == ["ok"]
    assert "4 utterances checked, 3 rejected" in capsys.readouterr().out


def test_config_rejects_unknown_key(tmp_path) -> None:  # type: ignore[no-untyped-def]
    p = tmp_path / "c.yaml"
    p.write_text("asr:\n  decodr: ctc\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown keys"):
        load_pipeline_config(p)
