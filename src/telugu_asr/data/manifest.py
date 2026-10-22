"""JSONL manifests (one utterance per line) and hypothesis files.

Core keys follow NeMo (``audio_filepath``, ``text``, ``duration``) so manifests can be fed to the
NeMo fork unchanged; ``id``, ``speaker``, ``dialect``, ``dialect3`` and ``split`` carry the metadata
the per-dialect evaluation needs. Files are UTF-8 with Telugu written as-is (``ensure_ascii=False``).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

REQUIRED_KEYS: tuple[str, ...] = ("id", "audio_filepath", "text")


@dataclass(slots=True)
class Utterance:
    id: str
    audio_filepath: str
    text: str
    duration: float = 0.0
    speaker: str = ""
    dialect: str | None = None  # RESPIN code D1-D4
    dialect3: str | None = None  # optional 3-way regional grouping (configs/data.yaml)
    split: str | None = None  # train | dev | test

    def to_json(self) -> dict[str, Any]:
        """Required keys always; optional keys only when set, so rows stay NeMo-compatible."""
        row: dict[str, Any] = {"id": self.id, "audio_filepath": self.audio_filepath, "text": self.text}
        row["duration"] = float(self.duration)
        if self.speaker:
            row["speaker"] = self.speaker
        for key in ("dialect", "dialect3", "split"):
            value = getattr(self, key)
            if value is not None:
                row[key] = value
        return row

    @classmethod
    def from_json(cls, row: dict[str, Any]) -> Utterance:
        missing = [k for k in REQUIRED_KEYS if k not in row]
        if missing:
            raise ValueError(f"manifest row is missing {missing}")
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in row.items() if k in known}  # extra keys (e.g. NeMo 'lang') are ignored
        kwargs["id"] = str(kwargs["id"])
        kwargs["audio_filepath"] = str(kwargs["audio_filepath"])
        kwargs["text"] = str(kwargs["text"])
        kwargs["duration"] = float(kwargs.get("duration") or 0.0)
        kwargs["speaker"] = str(kwargs.get("speaker") or "")
        return cls(**kwargs)


def write_manifest(utts: Iterable[Utterance], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        for u in utts:
            fh.write(json.dumps(u.to_json(), ensure_ascii=False) + "\n")


def _jsonl_rows(path: str | Path) -> Iterable[tuple[int, dict[str, Any]]]:
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({e.msg})") from e
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{lineno}: expected a JSON object per line")
            yield lineno, row


def read_manifest(path: str | Path) -> list[Utterance]:
    """Read a manifest. Duplicate ids raise: scoring would otherwise silently double-count."""
    utts: list[Utterance] = []
    seen: set[str] = set()
    for lineno, row in _jsonl_rows(path):
        try:
            u = Utterance.from_json(row)
        except ValueError as e:
            raise ValueError(f"{path}:{lineno}: {e}") from e
        if u.id in seen:
            raise ValueError(f"{path}:{lineno}: duplicate utterance id {u.id!r}")
        seen.add(u.id)
        utts.append(u)
    return utts


def read_hypotheses(path: str | Path) -> dict[str, str]:
    """``{"id": ..., "hyp": ...}`` per line -> {id: hyp}. Rows with an ``error`` key keep ``hyp`` ("")."""
    hyps: dict[str, str] = {}
    for lineno, row in _jsonl_rows(path):
        if "id" not in row:
            raise ValueError(f"{path}:{lineno}: hypothesis row has no 'id'")
        uid = str(row["id"])
        if uid in hyps:
            raise ValueError(f"{path}:{lineno}: duplicate hypothesis id {uid!r}")
        hyps[uid] = str(row.get("hyp") or "")
    return hyps
