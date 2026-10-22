"""End-to-end cascade: audio -> VAD -> IndicConformer -> normalize -> glossary/protect -> IndicTrans2.

Components are injected so tests can run with fakes and so ASR/MT/dialect implementations can be
swapped (e.g. FP32 vs INT8) without touching orchestration.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from telugu_asr.asr.base import ASRModel
from telugu_asr.audio.io import Audio, AudioError, load_audio, validate
from telugu_asr.audio.vad import detect_segments, slice_audio
from telugu_asr.config import PipelineConfig
from telugu_asr.mt.base import SafeTranslator
from telugu_asr.text.normalize import canonicalize_for_mt, normalize_for_mt
from telugu_asr.types import DialectPrediction, PipelineResult, SegmentResult

log = logging.getLogger(__name__)


class DialectPredictor:
    """Structural type for anything with ``predict(wav) -> (label, confidence, probs)``."""

    def predict(self, wav: Audio) -> tuple[str, float, dict[str, float]]:  # pragma: no cover
        raise NotImplementedError


class TeluguSpeechTranslator:
    def __init__(
        self,
        cfg: PipelineConfig,
        asr: ASRModel,
        translator: SafeTranslator | None,
        dialect: DialectPredictor | None = None,
    ) -> None:
        self.cfg = cfg
        self.asr = asr
        self.translator = translator
        self.dialect = dialect

    @classmethod
    def from_config(cls, cfg: PipelineConfig) -> TeluguSpeechTranslator:
        """Build real models. Heavy imports happen here, not at module import."""
        from telugu_asr.asr.base import build_asr
        from telugu_asr.mt.indictrans2 import IndicTrans2Translator
        from telugu_asr.text.glossary import Glossary

        asr = build_asr(cfg.asr)
        glossary = Glossary.from_config(cfg.text) if cfg.text.glossary_path else None
        translator = SafeTranslator(IndicTrans2Translator(cfg.mt), cfg.mt.target, cfg.mt.max_input_tokens, glossary)
        dialect: DialectPredictor | None = None
        if cfg.dialect.enabled and cfg.dialect.checkpoint:
            from telugu_asr.dialect.model import DialectClassifier

            dialect = DialectClassifier(cfg.dialect.checkpoint, cfg.dialect.labels, cfg.asr.device)
        return cls(cfg, asr, translator, dialect)

    def run_file(self, path: str | Path) -> PipelineResult:
        return self.run(load_audio(path, self.cfg.audio.sample_rate))

    def run(self, wav: Audio) -> PipelineResult:
        sr = self.cfg.audio.sample_rate
        warnings: list[str] = []
        timings: dict[str, float] = {}
        target = self.cfg.mt.target
        try:
            validate(wav, sr)
        except AudioError as e:
            return PipelineResult("", "", target, warnings=[f"input rejected: {e}"])

        t0 = time.perf_counter()
        a = self.cfg.audio
        segs = detect_segments(wav, sr, a.vad, a.energy_threshold_db, a.min_segment_s, a.max_segment_s)
        timings["vad"] = 1e3 * (time.perf_counter() - t0)
        if not segs:
            return PipelineResult("", "", target, warnings=["no speech detected"], timings_ms=timings)

        t0 = time.perf_counter()
        chunks = [slice_audio(wav, sr, s) for s in segs]
        raw = self.asr.transcribe(chunks, sr)
        timings["asr"] = 1e3 * (time.perf_counter() - t0)
        if len(raw) != len(chunks):
            raise RuntimeError(f"ASR returned {len(raw)} transcripts for {len(chunks)} segments")
        telugu = [normalize_for_mt(t, self.cfg.text.strip_zero_width) if self.cfg.text.normalize else t for t in raw]

        dialect: DialectPrediction | None = None
        if self.cfg.dialect.enabled:
            if self.dialect is None:
                warnings.append("dialect head not loaded (dialect.checkpoint is null); dialect skipped")
            else:
                t0 = time.perf_counter()
                label, conf, probs = self.dialect.predict(wav)
                timings["dialect"] = 1e3 * (time.perf_counter() - t0)
                if conf >= self.cfg.dialect.min_confidence:
                    dialect = DialectPrediction(label, conf, probs)
                else:
                    warnings.append(f"dialect confidence {conf:.2f} below threshold; not reported")

        seg_results = [SegmentResult(s, t) for s, t in zip(segs, telugu, strict=True)]
        translation = ""
        if self.translator is not None:
            t0 = time.perf_counter()
            tc = self.cfg.text
            for sr_ in seg_results:
                mt_input = canonicalize_for_mt(sr_.telugu, tc.canonicalize_nasals, tc.rejoin_suffixes)
                res = self.translator.translate(mt_input)
                sr_.translation = res.text
                warnings.extend(res.warnings)
            translation = " ".join(s.translation for s in seg_results if s.translation)
            timings["mt"] = 1e3 * (time.perf_counter() - t0)

        full_te = " ".join(t for t in telugu if t)
        if not full_te:
            warnings.append("ASR produced empty output for all segments")
        return PipelineResult(full_te, translation, target, seg_results, dialect, warnings, timings)
