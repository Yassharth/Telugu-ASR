"""RESPIN-S1.0 adapter: native release (``meta_*.json``) and Kaldi data dirs -> ``Utterance`` lists.

Native release layout (one folder per split/variant, anywhere under ``root``)::

    IISc_RESPIN_train_te_small/meta_train_te_small.json   # utt_id -> {wav_path, text, dialect, lid, duration}
    IISc_RESPIN_test_te/meta_test_te.json

``wav_path`` is relative to the folder holding the meta file. Kaldi dirs (``wav.scp`` + ``text``, as
written by ``respin_baselines/data_prep.py`` or the MADASR/ASRU-2023 releases) are also read; their
dialect comes from ``utt2dialect`` or, in the ASRU-2023 layout, from ``utt2lang`` holding D1-D4.

Speaker IDs default to the first five ``_``-separated fields of the utterance ID, as in RESPIN's own
``data_prep.py``. Nothing is silently dropped: every skipped utterance is counted or logged.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from telugu_asr.data.manifest import Utterance
from telugu_asr.text.normalize import collapse_ws

SPLITS: tuple[str, ...] = ("train", "dev", "test")
_SPLIT_ALIASES = {"train": "train", "dev": "dev", "valid": "dev", "validation": "dev", "test": "test"}
_META_RE = re.compile(r"^meta_(?P<split>train|dev|test)_(?P<lang>[a-z]{2,3})(?:_(?P<variant>[^.]+))?\.json$")
_DIALECT_RE = re.compile(r"^d?([1-9])$", flags=re.IGNORECASE)
_LANG_CODE_RE = re.compile(r"^[a-z]{2,3}$")
_TOKEN_SPLIT_RE = re.compile(r"[_\-.\s]+")
_MAX_DEPTH = 5  # how deep under root to look for meta files / Kaldi dirs (audio folders are not walked)


@dataclass(slots=True, frozen=True)
class Source:
    kind: str  # "meta_json" | "kaldi"
    path: Path  # meta JSON file, or Kaldi data dir
    split: str
    lang: str
    variant: str | None = None

    @property
    def tag(self) -> str:
        return f"{self.split}_{self.variant}" if self.variant else self.split


@dataclass(slots=True)
class LoadReport:
    problems: list[str] = field(default_factory=list)
    missing_audio: int = 0
    other_language: int = 0


def _glob_depth(root: Path, name_pattern: str) -> list[Path]:
    found: list[Path] = []
    for depth in range(_MAX_DEPTH):
        found.extend(root.glob("/".join(["*"] * depth + [name_pattern])))
    return found


def _sort_key(s: Source) -> tuple[int, str, str]:
    return (SPLITS.index(s.split), s.variant or "", str(s.path))


def _discover_meta(root: Path, lang: str) -> list[Source]:
    out: list[Source] = []
    for p in _glob_depth(root, "meta_*.json"):
        m = _META_RE.match(p.name)
        if m and m["lang"] == lang and p.is_file():
            out.append(Source("meta_json", p, m["split"], lang, m["variant"] or None))
    return sorted(out, key=_sort_key)


def _discover_kaldi(root: Path, lang: str) -> list[Source]:
    out: list[Source] = []
    for scp in _glob_depth(root, "wav.scp"):
        d = scp.parent
        if not (d / "text").is_file():
            continue
        rel = d.relative_to(root).parts if d != root else ()
        tokens = [t.lower() for t in _TOKEN_SPLIT_RE.split(d.name) if t]
        split = next((_SPLIT_ALIASES[t] for t in tokens if t in _SPLIT_ALIASES), None)
        if split is None:  # e.g. corpus/dev/te: split named by a parent folder
            split = next((_SPLIT_ALIASES[p.lower()] for p in reversed(rel) if p.lower() in _SPLIT_ALIASES), None)
        lang_here = lang in tokens or any(p.lower() == lang for p in rel)
        if split is None or not lang_here:
            continue
        rest = [t for t in tokens if t not in _SPLIT_ALIASES and t != lang]
        out.append(Source("kaldi", d, split, lang, "_".join(rest) or None))
    return sorted(out, key=_sort_key)


def discover(root: str | Path, lang: str = "te", fmt: str = "auto") -> list[Source]:
    """Find RESPIN splits for ``lang`` under ``root``.

    ``auto`` prefers the native meta-JSON release and falls back to Kaldi dirs only when no meta
    file is found, so one corpus is never loaded twice through both layouts.
    """
    if fmt not in {"auto", "meta_json", "kaldi"}:
        raise ValueError(f"format must be auto | meta_json | kaldi, got {fmt!r}")
    base = Path(root).expanduser()
    if not base.is_dir():
        return []
    metas = _discover_meta(base, lang) if fmt in {"auto", "meta_json"} else []
    if fmt == "meta_json" or metas:
        return metas
    return _discover_kaldi(base, lang)


def normalize_dialect(value: Any) -> str | None:
    """'D3', 'd3', '3' -> 'D3'; anything else -> None."""
    if value is None:
        return None
    m = _DIALECT_RE.match(str(value).strip())
    return f"D{m.group(1)}" if m else None


def speaker_from_id(uid: str) -> str:
    parts = uid.split("_")
    return "_".join(parts[:5]) if len(parts) > 5 else uid


def _clean_text(text: Any) -> str:
    return collapse_ws(unicodedata.normalize("NFC", str(text or "")))


def _to_float(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if f == f and f >= 0 else None  # rejects NaN and negatives


def _apply_prefix_map(path: str, prefix_map: dict[str, str] | None) -> str:
    for old, new in sorted((prefix_map or {}).items(), key=lambda kv: -len(kv[0])):
        if old and path.startswith(old):
            return os.path.expanduser(new) + path[len(old) :]
    return path


def _resolve_audio(entry: str, base: Path, prefix_map: dict[str, str] | None) -> Path:
    p = Path(os.path.expanduser(_apply_prefix_map(entry.strip(), prefix_map)))
    return p if p.is_absolute() else base / p


def _summary_problems(rep: LoadReport, no_duration: int, no_dialect: int) -> None:
    if no_duration:
        rep.problems.append(f"{no_duration} utterances without a duration (set to 0.0)")
    if no_dialect:
        rep.problems.append(f"{no_dialect} utterances without a D1-D4 dialect label")


def _meta_records(data: Any, path: Path) -> Iterable[tuple[str, Any]]:
    if isinstance(data, dict):
        return ((str(k), v) for k, v in data.items())
    if isinstance(data, list):  # tolerate a list of records with an id field
        return ((str(r.get("utt_id") or r.get("id") or "") if isinstance(r, dict) else "", r) for r in data)
    raise ValueError(f"{path}: expected a JSON object (utt_id -> record)")


def _load_meta(
    src: Source, lang: str, dialect3_map: dict[str, str], prefix_map: dict[str, str] | None, check_audio: bool
) -> tuple[list[Utterance], LoadReport]:
    rep = LoadReport()
    utts: list[Utterance] = []
    no_duration = no_dialect = 0
    data = json.loads(src.path.read_text(encoding="utf-8"))
    for uid, rec in _meta_records(data, src.path):
        if not uid or not isinstance(rec, dict):
            rep.problems.append(f"{uid or '<no id>'}: malformed record")
            continue
        lid = rec.get("lid") or rec.get("lang")
        if lid and str(lid).strip().lower() != lang:
            rep.other_language += 1
            continue
        text = _clean_text(rec.get("text"))
        if not text:
            rep.problems.append(f"{uid}: empty transcript")
            continue
        wav = rec.get("wav_path") or rec.get("audio_filepath") or rec.get("wav")
        if not wav:
            rep.problems.append(f"{uid}: no wav_path")
            continue
        audio = _resolve_audio(str(wav), src.path.parent, prefix_map)
        if check_audio and not audio.exists():
            rep.missing_audio += 1
            rep.problems.append(f"{uid}: missing audio {audio}")
            continue
        duration = _to_float(rec.get("duration"))
        if duration is None:
            no_duration += 1
        dialect = normalize_dialect(rec.get("dialect"))
        if dialect is None:
            no_dialect += 1
        speaker = str(rec.get("speaker") or rec.get("spk_id") or rec.get("speaker_id") or "") or speaker_from_id(uid)
        utts.append(
            Utterance(
                uid, str(audio), text, duration or 0.0, speaker, dialect, dialect3_map.get(dialect or ""), src.split
            )
        )
    _summary_problems(rep, no_duration, no_dialect)
    return utts, rep


def _read_kaldi_map(path: Path) -> dict[str, str]:
    """Kaldi ``key value...`` file (tab or space separated) -> {key: value}; missing file -> {}."""
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split(maxsplit=1)
            if parts:
                out[parts[0]] = parts[1].strip() if len(parts) > 1 else ""
    return out


def _load_kaldi(
    src: Source, lang: str, dialect3_map: dict[str, str], prefix_map: dict[str, str] | None, check_audio: bool
) -> tuple[list[Utterance], LoadReport]:
    rep = LoadReport()
    d = src.path
    wav = _read_kaldi_map(d / "wav.scp")
    texts = _read_kaldi_map(d / "text")
    spk = _read_kaldi_map(d / "utt2spk")
    dur = _read_kaldi_map(d / "utt2dur")
    dial = _read_kaldi_map(d / "utt2dialect")
    langs = _read_kaldi_map(d / "utt2lang")
    utts: list[Utterance] = []
    no_duration = no_dialect = 0
    for uid, raw_text in texts.items():
        lang_value = langs.get(uid, "").strip()
        dialect = normalize_dialect(dial.get(uid)) or normalize_dialect(lang_value)
        if lang_value and dialect is None and _LANG_CODE_RE.match(lang_value.lower()) and lang_value.lower() != lang:
            rep.other_language += 1
            continue
        text = _clean_text(raw_text)
        if not text:
            rep.problems.append(f"{uid}: empty transcript")
            continue
        entry = wav.get(uid)
        if entry is None:
            rep.problems.append(f"{uid}: in text but not in wav.scp")
            continue
        if entry.rstrip().endswith("|"):
            rep.problems.append(f"{uid}: piped wav.scp entries are not supported ({entry[:60]})")
            continue
        audio = _resolve_audio(entry, d, prefix_map)
        if check_audio and not audio.exists():
            rep.missing_audio += 1
            rep.problems.append(f"{uid}: missing audio {audio}")
            continue
        duration = _to_float(dur.get(uid))
        if duration is None:
            no_duration += 1
        if dialect is None:
            no_dialect += 1
        speaker = spk.get(uid) or speaker_from_id(uid)
        utts.append(
            Utterance(
                uid, str(audio), text, duration or 0.0, speaker, dialect, dialect3_map.get(dialect or ""), src.split
            )
        )
    _summary_problems(rep, no_duration, no_dialect)
    return utts, rep


def load_source(
    src: Source,
    lang: str = "te",
    dialect3_map: dict[str, str] | None = None,
    wav_prefix_map: dict[str, str] | None = None,
    check_audio: bool = True,
) -> tuple[list[Utterance], LoadReport]:
    """Read one split. Returns utterances in file order plus a report of everything skipped."""
    d3 = {str(k).upper(): str(v) for k, v in (dialect3_map or {}).items()}
    if src.kind == "meta_json":
        return _load_meta(src, lang, d3, wav_prefix_map, check_audio)
    if src.kind == "kaldi":
        return _load_kaldi(src, lang, d3, wav_prefix_map, check_audio)
    raise ValueError(f"unknown source kind {src.kind!r}")


def merge_by_split(loaded: Sequence[tuple[Source, list[Utterance]]]) -> dict[str, list[Utterance]]:
    """Union of all variants per split, de-duplicated by utterance id (first occurrence wins)."""
    merged: dict[str, list[Utterance]] = {}
    seen: dict[str, set[str]] = {}
    for src, utts in loaded:
        bucket = merged.setdefault(src.split, [])
        ids = seen.setdefault(src.split, set())
        for u in utts:
            if u.id not in ids:
                ids.add(u.id)
                bucket.append(u)
    return merged
