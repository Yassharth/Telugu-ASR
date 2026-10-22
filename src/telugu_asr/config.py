"""Typed configuration loaded from YAML (configs/pipeline.yaml)."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar, get_type_hints

import yaml

T = TypeVar("T")


@dataclass(slots=True)
class AudioConfig:
    sample_rate: int = 16000
    max_segment_s: float = 20.0
    min_segment_s: float = 0.3
    vad: Literal["energy", "silero", "none"] = "energy"
    energy_threshold_db: float = -40.0


@dataclass(slots=True)
class ASRConfig:
    backend: Literal["hf_multilingual", "nemo_telugu"] = "hf_multilingual"
    model_id: str = "ai4bharat/indic-conformer-600m-multilingual"
    nemo_path: str | None = None
    language: str = "te"
    decoder: Literal["ctc", "rnnt"] = "ctc"
    device: str = "cpu"


@dataclass(slots=True)
class DialectConfig:
    enabled: bool = True
    checkpoint: str | None = None
    labels: list[str] = field(default_factory=lambda: ["D1", "D2", "D3", "D4"])
    min_confidence: float = 0.0


@dataclass(slots=True)
class TextConfig:
    normalize: bool = True
    strip_zero_width: bool = False
    glossary_path: str | None = None
    # MT-input canonicalisation (experiment E8). Applied to the MT copy only; the reported
    # transcript keeps the ASR spelling.
    canonicalize_nasals: bool = False  # place-matched nasal + virama -> anusvara (సమ్బంధం -> సంబంధం)
    rejoin_suffixes: bool = False  # "వరి లో" -> "వరిలో" when ASR splits off a bound suffix
    # Glossary (experiment E2): what happens to the case/plural suffix after a matched term.
    glossary_suffix_mode: Literal["attach", "separate", "swallow"] = "attach"
    glossary_auto_variants: bool = True  # regular oblique/plural stems (పొలం -> పొలాల్లో, పొలానికి)
    glossary_inflect_plural: bool = False  # English targets: farmer + -లు -> "farmers"


@dataclass(slots=True)
class MTConfig:
    target: Literal["en", "hi"] = "en"
    model_ids: dict[str, str] = field(
        default_factory=lambda: {
            "en": "ai4bharat/indictrans2-indic-en-dist-200M",
            "hi": "ai4bharat/indictrans2-indic-indic-dist-320M",
        }
    )
    src_lang: str = "tel_Telu"
    tgt_langs: dict[str, str] = field(default_factory=lambda: {"en": "eng_Latn", "hi": "hin_Deva"})
    num_beams: int = 5
    max_input_tokens: int = 256
    max_new_tokens: int = 256
    batch_size: int = 8
    device: str = "cpu"
    quantize_int8: bool = False


@dataclass(slots=True)
class PipelineConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    dialect: DialectConfig = field(default_factory=DialectConfig)
    text: TextConfig = field(default_factory=TextConfig)
    mt: MTConfig = field(default_factory=MTConfig)


def _build(cls: type[T], data: dict[str, Any] | None) -> T:
    """Recursively build a dataclass, rejecting unknown keys so YAML typos fail loudly."""
    data = data or {}
    hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        hint = hints[name]
        if is_dataclass(hint) and isinstance(value, dict):
            kwargs[name] = _build(hint, value)  # type: ignore[arg-type]
        else:
            kwargs[name] = value
    return cls(**kwargs)


def load_pipeline_config(path: str | Path | None) -> PipelineConfig:
    if path is None:
        return PipelineConfig()
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return _build(PipelineConfig, raw)


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}
