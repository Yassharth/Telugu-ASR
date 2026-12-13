"""The MT reference (docs/TRANSLATION.md#systems-compared): IndicTrans2-Dist as published, run unmodified.

Runs in the WSL MT environment (``~/itt-env``: **transformers 4.46.3**, the compiled IndicTransToolkit 1.1.1,
torch 2.6 with CUDA). The published remote code imports ``transformers.onnx`` (removed in transformers 5) and
uses tuple key/value caches (4.57's generate passes a Cache object it cannot index), so 4.46.3 is the newest
release it runs on unmodified. No project imports, so nothing has to be installed there. Every output gets a
``.meta.json`` with the settings and package versions. Models load read-only from the Windows Hugging Face cache
snapshots (pinned revisions), so nothing is downloaded twice.

    # source ids for rule T1 (official IndicProcessor + IndicTransTokenizer)
    python tools/mt_reference.py ids --out runs/translation/parity/ref_ids.json
    # translate an MT test set (beam 5 = the MT reference; --beams 1 = greedy, for rule T3)
    python tools/mt_reference.py translate --tgt en --test-set data/translation/fleurs_te_dev_en.jsonl \
        --field src_plain --out runs/translation/dev/gold-plain_en.jsonl

``translate`` writes ``{"id", "hyp", "src_text", "out_ids"}`` per row: ``src_text`` is the preprocessed model
input, ``out_ids`` the generated ids (without the decoder start token), so the portable decode/postprocess can be
checked on exactly these outputs (rule T2).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
HF_HUB = Path(os.environ.get("MT_HF_HUB", "/mnt/d/Yash/caches/huggingface/hub"))
MODELS = {
    "en": ("ai4bharat/indictrans2-indic-en-dist-200M", "d66a2122ad6d28184f3dc3797b652bd80ae3f65f", "eng_Latn"),
    "hi": ("ai4bharat/indictrans2-indic-indic-dist-320M", "ffb7582b6d43791f1fb26b2153fc065f2e9ea575", "hin_Deva"),
}
SRC_LANG = "tel_Telu"
_PLACEHOLDER = re.compile(r"(<\s?ID)(\d+)(\s?>)")


def snapshot(tgt: str) -> Path:
    rid, rev, _ = MODELS[tgt]
    d = HF_HUB / f"models--{rid.replace('/', '--')}" / "snapshots" / rev
    if not (d / "config.json").exists():
        raise SystemExit(f"{d} not found: download {rid}@{rev} on Windows first (or set MT_HF_HUB)")
    return d


def renumber_placeholders(text: str) -> str:
    order: dict[str, int] = {}
    return _PLACEHOLDER.sub(lambda m: f"{m.group(1)}{order.setdefault(m.group(2), len(order) + 1)}{m.group(3)}", text)


def load_tokenizer(tgt: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(snapshot(tgt)), trust_remote_code=True)


def load_model(tgt: str, device: str) -> Any:
    import torch
    from transformers import AutoModelForSeq2SeqLM

    model = AutoModelForSeq2SeqLM.from_pretrained(str(snapshot(tgt)), trust_remote_code=True, torch_dtype=torch.float32)
    if getattr(model.config, "_attn_implementation", "eager") != "eager":
        print(f"note: attention implementation {model.config._attn_implementation}", file=sys.stderr)
    return model.to(device).eval()


def processor(inference: bool = True) -> Any:
    from IndicTransToolkit.processor import IndicProcessor

    return IndicProcessor(inference=inference)


def cmd_ids(args: argparse.Namespace) -> int:
    corpus = [ln for ln in Path(args.corpus).read_text(encoding="utf-8").splitlines() if ln.strip()]
    out: dict[str, Any] = {"corpus": str(args.corpus), "n": len(corpus), "hashseed": os.environ.get("PYTHONHASHSEED"),
                           "versions": versions()}  # fmt: skip
    for tgt, (_, _, tag) in MODELS.items():
        tok = load_tokenizer(tgt)
        ip = processor(inference=True)
        texts = ip.preprocess_batch(corpus, src_lang=SRC_LANG, tgt_lang=tag)
        ip.postprocess_batch([""] * len(texts), lang=tag)  # drain queued placeholder maps
        rows = []
        for t in texts:
            row: dict[str, Any] = {"text": t, "ids": tok(t, truncation=True, max_length=256)["input_ids"]}
            canon = renumber_placeholders(t)
            if canon != t:
                row["canon_text"] = canon
                row["canon_ids"] = tok(canon, truncation=True, max_length=256)["input_ids"]
            rows.append(row)
        out[tgt] = rows
        print(f"{tgt}: {len(rows)} sentences")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


def cmd_translate(args: argparse.Namespace) -> int:
    import torch

    tag = MODELS[args.tgt][2]
    rows = [json.loads(ln) for ln in Path(args.test_set).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit:
        rows = rows[: args.limit]
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    tok, model = load_tokenizer(args.tgt), load_model(args.tgt, device)
    ip = processor(inference=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            src = [str(r[args.field]) for r in batch]
            keep = [i for i, s in enumerate(src) if s.strip()]
            hyps = [""] * len(batch)
            texts = [""] * len(batch)
            out_ids: list[list[int]] = [[] for _ in batch]
            if keep:
                pre = ip.preprocess_batch([src[i] for i in keep], src_lang=SRC_LANG, tgt_lang=tag)
                enc = tok(pre, truncation=True, max_length=256, padding="longest", return_tensors="pt").to(device)
                with torch.inference_mode():
                    # configs/translation.yaml models.mt_reference: max_new_tokens 256.
                    gen = model.generate(
                        **enc, use_cache=True, min_length=0, max_new_tokens=256, num_beams=args.beams,
                        num_return_sequences=1, do_sample=False,
                    )  # fmt: skip
                dec = tok.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=True)
                post = ip.postprocess_batch(dec, lang=tag)
                for j, i in enumerate(keep):
                    hyps[i], texts[i] = post[j], pre[j]
                    ids = gen[j].tolist()[1:]  # drop the decoder start token
                    out_ids[i] = [x for x in ids if x != tok.pad_token_id]
            for r, h, t, o in zip(batch, hyps, texts, out_ids, strict=True):
                fh.write(json.dumps({"id": r["id"], "hyp": h, "src_text": t, "out_ids": o}, ensure_ascii=False) + "\n")
    secs = time.perf_counter() - t0
    meta = {"model": MODELS[args.tgt][0], "revision": MODELS[args.tgt][1], "test_set": args.test_set,
            "field": args.field, "beams": args.beams, "batch_size": args.batch_size, "max_new_tokens": 256,
            "device": device, "seconds": round(secs, 2), "n": len(rows), "versions": versions()}  # fmt: skip
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} sentences, beams={args.beams}, {device}, {secs:.1f} s -> {out_path}")
    return 0


def versions() -> dict[str, str]:
    import importlib.metadata as md

    return {d: md.version(d) for d in ("torch", "transformers", "IndicTransToolkit", "sentencepiece")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("ids", help="reference source ids of the parity corpus (rule T1)")
    i.add_argument("--corpus", default=str(REPO / "data" / "translation" / "parity_corpus.txt"))
    i.add_argument("--out", required=True)
    i.set_defaults(fn=cmd_ids)
    t = sub.add_parser("translate", help="translate an MT test set with the reference")
    t.add_argument("--tgt", choices=list(MODELS), required=True)
    t.add_argument("--test-set", required=True)
    t.add_argument("--field", default="src", help="source field: src (gold-punct), src_plain (gold-plain), hyp")
    t.add_argument("--beams", type=int, default=5)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--limit", type=int)
    t.add_argument("--cpu", action="store_true")
    t.add_argument("--out", required=True)
    t.set_defaults(fn=cmd_translate)
    args = ap.parse_args()
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
