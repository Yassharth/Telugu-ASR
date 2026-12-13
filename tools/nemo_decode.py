"""Decode any manifest with a NeMo IndicConformer checkpoint, fp32 (NeMo env in WSL; GPU when available).

The translation stage's ``asr-full`` system (docs/TRANSLATION.md#systems-compared): the off-the-shelf hybrid
checkpoint decoded with RNNT, as published. Same decoding calls as tools/nemo_finetune.py, without its jobs.

    ~/nemo-env/bin/python tools/nemo_decode.py --nemo ~/models/indicconformer_stt_te_hybrid_rnnt_large.nemo \
        --lang te --decoder rnnt --manifest data/translation/fleurs_te_dev.jsonl \
        --out runs/translation/dev/asr_rnnt-full.jsonl --path-map "D:/=/mnt/d/"
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any


def _text(h: Any) -> str:
    if isinstance(h, (list, tuple)):
        h = h[0] if h else ""
    return str(getattr(h, "text", h)).strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nemo", required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--decoder", choices=["rnnt", "ctc"], default="rnnt")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--path-map", action="append", default=[], help="OLD=NEW audio path prefix")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    import nemo.collections.asr as nemo_asr
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = nemo_asr.models.ASRModel.restore_from(args.nemo, map_location=device).eval()
    if hasattr(model, "cur_decoder"):  # AI4Bharat fork
        model.cur_decoder = args.decoder
    mapping = [tuple(m.split("=", 1)) for m in args.path_map]
    rows = [json.loads(x) for x in Path(args.manifest).read_text(encoding="utf-8").splitlines() if x.strip()]
    paths = []
    for r in rows:
        p = r["audio_filepath"]
        for old, new in mapping:
            if p.startswith(old):
                p = new + p[len(old) :]
                break
        paths.append(p.replace("\\", "/"))
    t0 = time.time()
    with torch.inference_mode():
        try:
            hyps = model.transcribe(paths, batch_size=args.batch_size, language_id=args.lang)
        except TypeError:
            hyps = model.transcribe(paths, batch_size=args.batch_size)
    if isinstance(hyps, tuple):
        hyps = hyps[0]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for r, h in zip(rows, hyps, strict=True):
            fh.write(json.dumps({"id": r["id"], "hyp": _text(h)}, ensure_ascii=False) + "\n")
    meta = {"nemo": args.nemo, "lang": args.lang, "decoder": args.decoder, "precision": "fp32", "device": str(device),
            "manifest": args.manifest, "n": len(rows), "wall_s": round(time.time() - t0, 1)}  # fmt: skip
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
