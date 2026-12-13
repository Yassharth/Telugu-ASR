"""The edge speech-translation pipeline: Silero VAD -> IndicConformer CTC -> IndicTrans2 te->en and te->hi.

Everything runs on ONNX Runtime: VAD and ASR through sherpa-onnx, MT through ``edge.mt``. A bundle folder holds
``pipeline.json`` (written by tools/build_bundle.py), which fixes the files (with sha256s), the VAD settings, the
ASR model and, per direction, the MT precision and decoding chosen by the pre-registered rules. Dependencies:
numpy, onnxruntime, sherpa-onnx, sentencepiece, soundfile, regex (+ psutil on Windows for peak memory).

    python -m telugu_asr.edge.pipeline translate --bundle DIR a.wav b.wav
    python -m telugu_asr.edge.pipeline eval      --bundle DIR --manifest M.jsonl --out hyps.jsonl [--path-map OLD=NEW]
    python -m telugu_asr.edge.pipeline bench     --bundle DIR --manifest M.jsonl --threads 4 --out bench.json

``eval`` treats each manifest clip as one segment (FLEURS clips are single sentences; docs/TRANSLATION.md), so it
measures ASR + MT. ``translate`` and ``bench`` run the VAD as a live stream would: ``bench`` reports per-stage
compute, the real-time factor of VAD + ASR + both MT directions, latency from the end of a segment to both
translations, and peak resident memory (rules T8, T9).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .mt import Translator

SAMPLE_RATE = 16000


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def peak_rss_mb() -> float:
    """Peak resident memory of this process so far."""
    if sys.platform.startswith("linux"):
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # KiB on Linux
    if sys.platform == "darwin":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    import psutil

    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss) / (1024.0 * 1024.0)


def read_audio(path: str) -> np.ndarray:
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != SAMPLE_RATE:
        raise SystemExit(f"{path}: {sr} Hz; the pipeline takes {SAMPLE_RATE} Hz mono")
    return audio.mean(axis=1)


@dataclass
class Segment:
    start_s: float
    end_s: float
    te: str = ""
    out: dict[str, str] = field(default_factory=dict)
    ms: dict[str, float] = field(default_factory=dict)


class EdgePipeline:
    def __init__(self, bundle: str | Path, threads: int | None = None, verify: bool = False) -> None:
        import sherpa_onnx

        self.root = Path(bundle)
        self.cfg: dict[str, Any] = json.loads((self.root / "pipeline.json").read_text(encoding="utf-8"))
        if verify:
            bad = [p for p, h in self.cfg["files"].items() if sha256(self.root / p) != h]
            if bad:
                raise SystemExit(f"files differ from pipeline.json: {bad}")
        self.threads = threads or int(self.cfg.get("threads", 4))
        v = self.cfg["vad"]
        vc = sherpa_onnx.VadModelConfig()
        vc.silero_vad.model = str(self.root / v["model"])
        vc.silero_vad.threshold = float(v["threshold"])
        vc.silero_vad.min_silence_duration = float(v["min_silence_s"])
        vc.silero_vad.min_speech_duration = float(v["min_speech_s"])
        vc.silero_vad.max_speech_duration = float(v["max_speech_s"])
        vc.silero_vad.window_size = int(v["window"])
        vc.sample_rate = SAMPLE_RATE
        vc.num_threads = 1
        self._vad_cfg = vc
        self._vad_window = int(v["window"])
        a = self.cfg["asr"]
        self.asr_model = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=str(self.root / a["dir"] / a["model"]), tokens=str(self.root / a["dir"] / "tokens.txt"),
            num_threads=self.threads, sample_rate=SAMPLE_RATE, feature_dim=80, decoding_method="greedy_search",
        )  # fmt: skip
        self.mt = {
            tgt: Translator(self.root / m["dir"], m["precision"], self.threads) for tgt, m in self.cfg["mt"].items()
        }
        self.beams = {tgt: int(m["beams"]) for tgt, m in self.cfg["mt"].items()}

    # -------------------------------------------------------------------------------------------- stages
    def vad_segments(self, audio: np.ndarray) -> Iterator[tuple[int, np.ndarray]]:
        """Feed audio window by window, as a live stream would; yield (start sample, samples) per segment."""
        import sherpa_onnx

        vad = sherpa_onnx.VoiceActivityDetector(self._vad_cfg, buffer_size_in_seconds=60)
        w = self._vad_window
        for i in range(0, len(audio), w):
            vad.accept_waveform(audio[i : i + w])
            while not vad.empty():
                yield vad.front.start, np.asarray(vad.front.samples, dtype=np.float32)
                vad.pop()
        vad.flush()
        while not vad.empty():
            yield vad.front.start, np.asarray(vad.front.samples, dtype=np.float32)
            vad.pop()

    def asr(self, audio: np.ndarray) -> str:
        s = self.asr_model.create_stream()
        s.accept_waveform(SAMPLE_RATE, audio)
        self.asr_model.decode_stream(s)
        return str(s.result.text).strip()

    def translate(self, te: str) -> tuple[dict[str, str], dict[str, float]]:
        out, ms = {}, {}
        for tgt, tr in self.mt.items():
            t0 = time.perf_counter()
            out[tgt] = tr.translate(te, beams=self.beams[tgt])
            ms[f"mt_{tgt}"] = 1000 * (time.perf_counter() - t0)
        return out, ms

    def segment(self, start: int, samples: np.ndarray) -> Segment:
        seg = Segment(start / SAMPLE_RATE, (start + len(samples)) / SAMPLE_RATE)
        t0 = time.perf_counter()
        seg.te = self.asr(samples)
        seg.ms["asr"] = 1000 * (time.perf_counter() - t0)
        seg.out, ms = self.translate(seg.te)
        seg.ms.update(ms)
        return seg

    def process(self, audio: np.ndarray) -> tuple[list[Segment], float]:
        """VAD, then ASR + MT per segment. Returns the segments and the VAD compute time (ms)."""
        segs, vad_ms, t = [], 0.0, time.perf_counter()
        for start, samples in self.vad_segments(audio):
            vad_ms += 1000 * (time.perf_counter() - t)
            segs.append(self.segment(start, samples))
            t = time.perf_counter()
        vad_ms += 1000 * (time.perf_counter() - t)
        return segs, vad_ms


# ------------------------------------------------------------------------------------------------ commands
def _rows(manifest: str, path_map: list[str], limit: int | None) -> list[dict[str, Any]]:
    mapping = [tuple(m.split("=", 1)) for m in path_map]
    rows = [json.loads(x) for x in Path(manifest).read_text(encoding="utf-8").splitlines() if x.strip()]
    for r in rows:
        p = r["audio_filepath"]
        for old, new in mapping:
            if p.startswith(old):
                p = new + p[len(old) :]
                break
        r["audio_filepath"] = p.replace("\\", "/") if mapping else p
    return rows[:limit] if limit else rows


def cmd_translate(args: argparse.Namespace) -> int:
    pipe = EdgePipeline(args.bundle, args.threads, verify=args.verify)
    for path in args.wav:
        segs, _ = pipe.process(read_audio(path))
        for s in segs:
            print(f"{path} [{s.start_s:6.2f}-{s.end_s:6.2f}]\n  te: {s.te}")
            for tgt, text in s.out.items():
                print(f"  {tgt}: {text}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    pipe = EdgePipeline(args.bundle, args.threads, verify=args.verify)
    rows = _rows(args.manifest, args.path_map, args.limit)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            seg = pipe.segment(0, read_audio(r["audio_filepath"]))  # one clip = one segment
            row = {"id": r["id"], "asr": seg.te, **{f"hyp_{t}": h for t, h in seg.out.items()}, "ms": seg.ms}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    meta = {"bundle": str(args.bundle), "manifest": args.manifest, "n": len(rows), "threads": pipe.threads,
            "seconds": round(time.perf_counter() - t0, 1), "pipeline": pipe.cfg.get("name"),
            "versions": _versions()}  # fmt: skip
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} clips -> {out} ({meta['seconds']} s)")
    return 0


def _pct(xs: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(xs), q)) if xs else 0.0


def cmd_bench(args: argparse.Namespace) -> int:
    t_load = time.perf_counter()
    pipe = EdgePipeline(args.bundle, args.threads, verify=args.verify)
    load_s = time.perf_counter() - t_load
    rows = _rows(args.manifest, args.path_map, args.limit)
    audio_s = 0.0
    stage = {"vad": 0.0, "asr": 0.0, **{f"mt_{t}": 0.0 for t in pipe.mt}}
    latency: list[float] = []
    n_seg = 0
    for r in rows:
        audio = read_audio(r["audio_filepath"])
        audio_s += len(audio) / SAMPLE_RATE
        segs, vad_ms = pipe.process(audio)
        stage["vad"] += vad_ms / 1000
        for s in segs:
            n_seg += 1
            for k, v in s.ms.items():
                stage[k] += v / 1000
            latency.append(sum(s.ms.values()))  # end of segment -> both translations ready
    total = sum(stage.values())
    report = {
        "device": args.device or platform.node(),
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "python": platform.python_version(),
        "versions": _versions(),
        "bundle": pipe.cfg.get("name"),
        "threads": pipe.threads,
        "clips": len(rows),
        "segments": n_seg,
        "audio_s": round(audio_s, 2),
        "load_s": round(load_s, 2),
        "compute_s": {k: round(v, 3) for k, v in stage.items()},
        "rtf": {**{k: v / audio_s for k, v in stage.items()}, "total": total / audio_s},
        "latency_ms": {"p50": _pct(latency, 50), "p90": _pct(latency, 90), "max": max(latency, default=0.0)},
        "peak_rss_mb": round(peak_rss_mb(), 1),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("device", "rtf", "latency_ms", "peak_rss_mb")}, indent=2))
    return 0


def _versions() -> dict[str, str]:
    import importlib.metadata as md

    out = {}
    for d in ("onnxruntime", "sherpa-onnx", "sentencepiece", "numpy", "regex"):
        try:
            out[d] = md.version(d)
        except md.PackageNotFoundError:
            out[d] = "missing"
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("translate", cmd_translate), ("eval", cmd_eval), ("bench", cmd_bench)):
        p = sub.add_parser(name)
        p.add_argument("--bundle", required=True)
        p.add_argument("--threads", type=int)
        p.add_argument("--verify", action="store_true", help="check every file against pipeline.json first")
        if name == "translate":
            p.add_argument("wav", nargs="+")
        else:
            p.add_argument("--manifest", required=True)
            p.add_argument("--path-map", action="append", default=[], help="OLD=NEW audio path prefix")
            p.add_argument("--limit", type=int)
        if name == "eval":
            p.add_argument("--out", required=True)
        if name == "bench":
            p.add_argument("--out", required=True)
            p.add_argument("--device", help="name for the report (default: host name)")
        p.set_defaults(fn=fn)
    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
