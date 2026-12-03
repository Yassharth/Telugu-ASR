"""Run, quantize and measure the CTC-only ONNX model written by tools/export_ctc.py. No NeMo, no torch.

Needs numpy, soundfile and onnxruntime; `quantize` also needs onnx, and `--engine sherpa` needs sherpa-onnx. These
are the edge dependencies, kept out of the project venv (see docs/EDGE.md):

    python tools/ctc_onnx.py quantize   DIR                       # DIR/model.int8.onnx (MatMul weights to int8)
    python tools/ctc_onnx.py transcribe DIR a.wav b.wav [--int8]
    python tools/ctc_onnx.py decode     DIR --manifest M --out hyps.jsonl [--int8] [--engine ort|sherpa]

DIR holds model.onnx, tokens.txt and features.npz. Features are computed here exactly as NeMo's preprocessor does
(pre-emphasis, reflect-padded STFT with the stored window, power spectrum, the stored mel filterbank, log, per-feature
normalisation), so the ONNX graph sees the same input it was trained on. `decode` writes {"id", "hyp"} rows that
`telugu-asr` scores like any other arm, and prints the real-time factor.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np


class Features:
    """NeMo AudioToMelSpectrogramPreprocessor (eval mode: no dither) in numpy, from the exported features.npz."""

    def __init__(self, path: Path) -> None:
        z = np.load(path)
        self.n_fft, self.hop, self.win = int(z["n_fft"]), int(z["hop"]), int(z["win"])
        self.preemph, self.log_guard = float(z["preemph"]), float(z["log_guard"])
        self.mag_power, self.std_floor = float(z["mag_power"]), float(z["std_floor"])
        self.normalize, self.sample_rate = str(z["normalize"]), int(z["sample_rate"])
        self.fb = z["fb"].astype(np.float32)  # (n_mels, n_fft // 2 + 1)
        w = np.zeros(self.n_fft, np.float32)  # torch.stft centres a shorter window inside n_fft
        lo = (self.n_fft - self.win) // 2
        w[lo : lo + self.win] = z["window"]
        self.window = w

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        x = audio.astype(np.float32)
        if self.preemph:
            x = np.concatenate([x[:1], x[1:] - self.preemph * x[:-1]])
        pad = self.n_fft // 2
        x = np.pad(x, (pad, pad), mode="reflect")  # torch.stft(center=True) pads by reflection
        n = 1 + (len(x) - self.n_fft) // self.hop
        frames = x[np.arange(self.n_fft)[None, :] + self.hop * np.arange(n)[:, None]] * self.window
        spec = np.fft.rfft(frames, n=self.n_fft, axis=1)
        power = spec.real**2 + spec.imag**2
        if self.mag_power != 2.0:
            power = np.sqrt(power) ** self.mag_power
        feats = np.log(power @ self.fb.T + self.log_guard).T  # (n_mels, frames)
        if self.normalize == "per_feature":
            mean = feats.mean(axis=1, keepdims=True)
            std = feats.std(axis=1, ddof=1, keepdims=True) + self.std_floor
            feats = (feats - mean) / std
        return feats.astype(np.float32)


def _tokens(path: Path) -> list[str]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        piece, idx = line.rsplit(" ", 1)
        assert int(idx) == len(out), f"{path}: ids must run 0..n-1"
        out.append(piece)
    return out


def _greedy(logp: np.ndarray, tokens: list[str]) -> str:
    blank = len(tokens) - 1
    ids, prev = [], -1
    for i in logp.argmax(-1).tolist():
        if i != prev and i != blank:
            ids.append(i)
        prev = i
    return "".join(tokens[i] for i in ids).replace("▁", " ").strip()


def _audio(path: str, sample_rate: int) -> np.ndarray:
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != sample_rate:
        raise SystemExit(f"{path}: {sr} Hz; resample to {sample_rate} Hz first")
    return audio.mean(axis=1)


class OrtCTC:
    def __init__(self, model_dir: Path, int8: bool, threads: int) -> None:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        name = "model.int8.onnx" if int8 else "model.onnx"
        self.sess = ort.InferenceSession(str(model_dir / name), so, providers=["CPUExecutionProvider"])
        self.inputs = [i.name for i in self.sess.get_inputs()]
        self.feats = Features(model_dir / "features.npz")
        self.tokens = _tokens(model_dir / "tokens.txt")
        self.sample_rate = self.feats.sample_rate

    def __call__(self, audio: np.ndarray) -> str:
        f = self.feats(audio)[None]
        feed = {self.inputs[0]: f, self.inputs[1]: np.array([f.shape[2]], dtype=np.int64)}
        logp = self.sess.run(None, feed)[0][0]
        return _greedy(logp, self.tokens)

    def long(self, audio: np.ndarray, chunk_s: float = 30.0) -> str:
        """Audio of any length, in fixed chunks: attention cost grows with the square of the length, and RESPIN
        clips (the training data) are under 30 s. A word that straddles a chunk edge can be split."""
        n = int(chunk_s * self.sample_rate)
        parts = [
            self(audio[i : i + n]) for i in range(0, len(audio), n) if len(audio[i : i + n]) >= self.sample_rate // 5
        ]
        return " ".join(p for p in parts if p)


class SherpaCTC:
    def __init__(self, model_dir: Path, int8: bool, threads: int) -> None:
        import sherpa_onnx

        name = "model.int8.onnx" if int8 else "model.onnx"
        self.sample_rate = int(np.load(model_dir / "features.npz")["sample_rate"])
        self.rec = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=str(model_dir / name),
            tokens=str(model_dir / "tokens.txt"),
            num_threads=threads,
            sample_rate=self.sample_rate,
            feature_dim=80,
            decoding_method="greedy_search",
        )

    def __call__(self, audio: np.ndarray) -> str:
        s = self.rec.create_stream()
        s.accept_waveform(self.sample_rate, audio)
        self.rec.decode_stream(s)
        return str(s.result.text).strip()


def _engine(args: argparse.Namespace) -> Any:
    cls = SherpaCTC if args.engine == "sherpa" else OrtCTC
    return cls(Path(args.model_dir), args.int8, args.threads)


def cmd_quantize(args: argparse.Namespace) -> int:
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    d = Path(args.model_dir)
    src, dst = d / "model.onnx", d / "model.int8.onnx"
    quantize_dynamic(
        model_input=str(src), model_output=str(dst), op_types_to_quantize=["MatMul"], weight_type=QuantType.QInt8
    )
    meta = {p.key: p.value for p in onnx.load(str(src), load_external_data=False).metadata_props}
    m = onnx.load(str(dst))
    del m.metadata_props[:]
    for k, v in {**meta, "quantization": "dynamic int8 (MatMul weights)"}.items():
        p = m.metadata_props.add()
        p.key, p.value = k, v
    onnx.save(m, str(dst))
    print(f"{dst}: {dst.stat().st_size / 1e6:.0f} MB (from {src.stat().st_size / 1e6:.0f} MB)")
    return 0


def cmd_transcribe(args: argparse.Namespace) -> int:
    eng = _engine(args)
    for p in args.wav:
        audio = _audio(p, eng.sample_rate)
        print(f"{p}\t{eng.long(audio) if hasattr(eng, 'long') else eng(audio)}")
    return 0


def cmd_decode(args: argparse.Namespace) -> int:
    eng = _engine(args)
    mapping = [(a, b) for a, b in (m.split("=", 1) for m in args.path_map)]
    rows = [json.loads(x) for x in Path(args.manifest).read_text(encoding="utf-8").splitlines() if x.strip()]
    if args.limit:
        rows = rows[: args.limit]
    secs = audio_s = 0.0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    with part.open("w", encoding="utf-8") as fh:
        for r in rows:
            p = r["audio_filepath"]
            for old, new in mapping:
                if p.startswith(old):
                    p = new + p[len(old) :]
                    break
            audio = _audio(p, eng.sample_rate)
            t = time.perf_counter()
            hyp = eng(audio)
            secs += time.perf_counter() - t
            audio_s += len(audio) / eng.sample_rate
            fh.write(json.dumps({"id": r["id"], "hyp": hyp}, ensure_ascii=False) + "\n")
    part.replace(out)
    print(
        json.dumps(
            {
                "clips": len(rows),
                "audio_s": round(audio_s, 1),
                "compute_s": round(secs, 1),
                "rtf": round(secs / max(audio_s, 1e-9), 4),
                "engine": args.engine,
                "int8": args.int8,
                "threads": args.threads,
                "out": str(out),
            }
        )
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="CTC-only ONNX model: quantize, transcribe, decode a manifest")
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("quantize")
    q.add_argument("model_dir")
    q.set_defaults(fn=cmd_quantize)
    for name, fn in (("transcribe", cmd_transcribe), ("decode", cmd_decode)):
        s = sub.add_parser(name)
        s.add_argument("model_dir")
        s.add_argument("--int8", action="store_true", help="use model.int8.onnx")
        s.add_argument("--engine", choices=["ort", "sherpa"], default="ort")
        s.add_argument("--threads", type=int, default=4)
        s.set_defaults(fn=fn)
        if name == "transcribe":
            s.add_argument("wav", nargs="+")
        else:
            s.add_argument("--manifest", required=True)
            s.add_argument("--out", required=True)
            s.add_argument("--limit", type=int)
            s.add_argument("--path-map", action="append", default=[], help="OLD=NEW audio path prefix")
    args = ap.parse_args()
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
