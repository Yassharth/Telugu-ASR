"""Assemble the edge speech-translation bundle (docs/TRANSLATION.md#the-edge-mt-build).

    python tools/build_bundle.py --out models/edge/translate-te --beams-en 1 --beams-hi 1 --draft
    python tools/build_bundle.py --out models/edge/translate-te --beams-en 5 --beams-hi 1 \
        --freeze configs/translate-te.pipeline.json

Large files are hard-linked from their release folders when on the same volume (no second copy on disk), else
copied. The runner code is copied from src/telugu_asr/edge/. ``pipeline.json`` records every file's sha256, the VAD
settings, the ASR model and, per direction, the MT precision and decoding, with the rules that chose them. A draft
bundle (``--draft``) is for the dev-set choices; ``--freeze`` also writes the committed copy of pipeline.json, after
which FLEURS test may be decoded (once).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
EDGE = REPO / "models" / "edge"
RUNNER_FILES = ("__init__.py", "textproc.py", "unicode_tables.py", "mt.py", "pipeline.py")
# The edge environment the runner was tested with (WSL ~/edge-env; the Raspberry Pi installs the same).
REQUIREMENTS = """\
numpy>=1.24
onnxruntime==1.23.2
sherpa-onnx==2.0.4
sentencepiece==0.2.3
soundfile>=0.12
regex>=2024.1
psutil>=5.9; sys_platform == "win32"
"""
SHIM = '''"""Edge speech translation: Telugu speech -> English and Hindi text. See ../README.md."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edge.pipeline import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
'''


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def place(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if dst.stat().st_size == src.stat().st_size and os.path.samefile(src, dst):
            return "linked"
        dst.unlink()
    try:
        os.link(src, dst)
        return "linked"
    except OSError:
        shutil.copyfile(src, dst)
        return "copied"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(EDGE / "translate-te"))
    ap.add_argument("--name", default="translate-te-v1")
    ap.add_argument("--asr", default=str(EDGE / "indicconformer-te-ctc-zs"), help="CTC release folder (rule T6)")
    ap.add_argument("--asr-model", default="model.int8.onnx")
    ap.add_argument("--mt-en", default=str(EDGE / "indictrans2-dist-te-en"))
    ap.add_argument("--mt-hi", default=str(EDGE / "indictrans2-dist-te-hi"))
    ap.add_argument("--precision-en", choices=["fp32", "int8"], default="int8", help="rule T4")
    ap.add_argument("--precision-hi", choices=["fp32", "int8"], default="int8", help="rule T4")
    ap.add_argument("--beams-en", type=int, required=True, help="rule T5-en: 5 if accepted, else 1")
    ap.add_argument("--beams-hi", type=int, required=True, help="rule T5-hi: 5 if accepted, else 1")
    ap.add_argument("--vad", default=str(EDGE / "vad" / "silero_vad.onnx"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--draft", action="store_true", help="dev-set choices still open")
    ap.add_argument("--freeze", help="also write the committed copy of pipeline.json here")
    args = ap.parse_args()
    if args.draft == bool(args.freeze):
        raise SystemExit("give exactly one of --draft and --freeze")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    asr, mt_dirs = Path(args.asr), {"en": Path(args.mt_en), "hi": Path(args.mt_hi)}
    plan: list[tuple[Path, str]] = [(Path(args.vad), "vad/silero_vad.onnx")]
    plan += [(asr / f, f"asr/{f}") for f in (args.asr_model, "tokens.txt", "export.json")]
    precision = {"en": args.precision_en, "hi": args.precision_hi}
    for tgt, d in mt_dirs.items():
        suffix = ".int8" if precision[tgt] == "int8" else ""
        files = [f"encoder{suffix}.onnx", f"decoder{suffix}.onnx", "model.SRC", "dict.SRC.json", "dict.TGT.json"]
        plan += [(d / f, f"mt-{tgt}/{f}") for f in [*files, "mt.json", "LICENSE"]]
    how = {rel: place(src, out / rel) for src, rel in plan}

    runner = out / "runner"
    (runner / "edge").mkdir(parents=True, exist_ok=True)
    for f in RUNNER_FILES:
        shutil.copyfile(REPO / "src" / "telugu_asr" / "edge" / f, runner / "edge" / f)
    (runner / "edge_translate.py").write_text(SHIM, encoding="utf-8", newline="\n")
    (runner / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8", newline="\n")

    asr_meta = json.loads((asr / "export.json").read_text(encoding="utf-8"))
    cfg: dict[str, Any] = {
        "name": args.name,
        "frozen": not args.draft,
        "built": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sample_rate": 16000,
        "threads": args.threads,
        # min_silence 1.0 s, chosen on FLEURS dev (single-sentence clips cut into >1 segment: 92/311 at sherpa-onnx's
        # 0.5 s default, 24 at 0.8 s, 12 at 1.0 s); a sentence cut in two translates worse.
        "vad": {"model": "vad/silero_vad.onnx", "threshold": 0.5, "min_silence_s": 1.0, "min_speech_s": 0.25,
                "max_speech_s": 20.0, "window": 512},
        "asr": {"dir": "asr", "model": args.asr_model, "release": asr_meta["name"], "engine": "sherpa-onnx",
                "chosen_by": "T6"},
        "mt": {tgt: {"dir": f"mt-{tgt}", "precision": precision[tgt], "beams": b, "max_new_tokens": 256,
                     "model": json.loads((mt_dirs[tgt] / "mt.json").read_text(encoding="utf-8"))["model"],
                     "chosen_by": {"precision": "T4", "beams": f"T5-{tgt}"}}
               for tgt, b in (("en", args.beams_en), ("hi", args.beams_hi))},
        "files": {},
    }  # fmt: skip
    rels = [rel for _, rel in plan] + [f"runner/edge/{f}" for f in RUNNER_FILES]
    rels += ["runner/edge_translate.py", "runner/requirements.txt"]
    cfg["files"] = {rel: sha256(out / rel) for rel in sorted(rels)}
    text = json.dumps(cfg, indent=2, ensure_ascii=False) + "\n"
    (out / "pipeline.json").write_text(text, encoding="utf-8", newline="\n")
    if args.freeze:
        Path(args.freeze).parent.mkdir(parents=True, exist_ok=True)
        Path(args.freeze).write_text(text, encoding="utf-8", newline="\n")
    size = sum((out / rel).stat().st_size for rel in rels)
    linked = sum(v == "linked" for v in how.values())
    print(f"{args.name}: {len(rels)} files, {size / 1e6:.0f} MB ({linked} hard-linked) -> {out}")
    print(f"  asr {asr_meta['name']} | en {precision['en']} beams {args.beams_en} | hi {precision['hi']} beams "
          f"{args.beams_hi} | {'draft' if args.draft else 'FROZEN'}")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
