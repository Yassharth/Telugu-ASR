"""Whisper-small speech translation baseline, te -> en (docs/TRANSLATION.md#systems-compared; report-only).

One model of similar size to the cascade's parts, ``task="translate"``, greedy, as registered. Project venv, GPU.

    python tools/whisper_translate.py --manifest data/translation/fleurs_te_dev.jsonl \
        --out runs/translation/dev/whisper_en.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

MODEL = "openai/whisper-small"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    import soundfile as sf
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = WhisperProcessor.from_pretrained(args.model)
    model = WhisperForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.float32).to(device).eval()
    rows = [json.loads(x) for x in Path(args.manifest).read_text(encoding="utf-8").splitlines() if x.strip()]
    over_30s = sum(1 for r in rows if float(r.get("duration", 0)) > 30.0)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for i in range(0, len(rows), args.batch_size):
            batch = rows[i : i + args.batch_size]
            audio = [sf.read(r["audio_filepath"], dtype="float32")[0] for r in batch]
            feats = proc(audio, sampling_rate=16000, return_tensors="pt").input_features.to(device)
            with torch.inference_mode():
                ids = model.generate(feats, task="translate", language="te", do_sample=False, num_beams=1)
            for r, text in zip(batch, proc.batch_decode(ids, skip_special_tokens=True), strict=True):
                fh.write(json.dumps({"id": r["id"], "hyp": text.strip()}, ensure_ascii=False) + "\n")
    import transformers

    meta = {"model": args.model, "task": "translate", "language": "te", "decoding": "greedy", "device": device,
            "manifest": args.manifest, "n": len(rows), "clips_over_30s_truncated": over_30s,
            "seconds": round(time.perf_counter() - t0, 1), "transformers": transformers.__version__}  # fmt: skip
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
