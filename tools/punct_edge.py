"""Edge build of a Cadence-Fast checkpoint (docs/PUNCTUATION.md, version 2, rules V6-V8). WSL ``~/punct-env``::

    python tools/punct_edge.py build --checkpoint DIR|base --out EDGE_DIR
    python tools/punct_edge.py check --checkpoint DIR|base --model-dir EDGE_DIR --test-set T.jsonl --field F \
        --out-trim trim.json --out-quant quant.json

``build``:
1. **Trim.** Keep the special tokens, the 256 byte tokens and every token made only of Telugu-block characters and
   "▁"; the BPE merges whose two parts and result are all kept, in rank order. The embedding rows are copied for
   the kept ids; nothing else changes.
2. **Export.** ONNX (opset 17, TorchScript exporter), fp32, input ``input_ids`` [1, T] in the new ids, output
   ``logits`` [1, T, labels]; the graph builds the all-zero (bidirectional) attention mask itself.
3. **Quantise.** onnxruntime dynamic int8, weights of MatMul and Gemm (the transformer's linear layers),
   per channel. The trimmed embedding stays fp32 (2,000 rows).
Writes model.fp32.onnx, model.int8.onnx, punct.json (src/telugu_asr/edge/punct.py reads it) and build.json.

``check`` compares, text by text, the reference (PyTorch fp32, the full vocabulary, the package's decoding, CPU)
with the edge build:
* trim.json: the trimmed PyTorch model gives the same labels as the full one (``identical_frac``, rule V6), the edge
  tokenizer the same tokens, and the edge decoding the same text from the same labels;
* quant.json: the int8 (and fp32) ONNX path gives the reference's text (``identical_frac``) and labels.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))

from punct_reference import MODEL, Cadence, read_jsonl, snapshot_revision  # noqa: E402

from telugu_asr.edge.punct import (  # noqa: E402
    Punctuator,
    Tokenizer,
    final_spacing_cleanup,
    post_process_cleaned_text,
    reconstruct,
    telugu_only,
)

OPSET = 17


def is_kept(tok: str) -> bool:
    return tok != "" and all(ch == "▁" or "ఀ" <= ch <= "౿" for ch in tok)


def load_torch(checkpoint: str) -> Any:
    import torch
    from transformers import AutoModel

    src = MODEL if checkpoint == "base" else checkpoint
    return AutoModel.from_pretrained(
        src, trust_remote_code=True, dtype=torch.float32, attn_implementation="eager"
    ).eval()


def trim_spec(
    tok_json: dict[str, Any], specials: list[int], id2label: dict[int, str], bos: int
) -> tuple[dict, list[int]]:
    vocab: dict[str, int] = tok_json["model"]["vocab"]
    inv = {i: t for t, i in vocab.items()}
    byte = {f"<0x{b:02X}>" for b in range(256)}
    keep = sorted({*specials, *(i for t, i in vocab.items() if t in byte or is_kept(t))})
    kept_tokens = {inv[i] for i in keep}
    merges = []
    for m in tok_json["model"]["merges"]:
        a, b = m if isinstance(m, list) else m.split(" ", 1)
        if a in kept_tokens and b in kept_tokens and (a + b) in kept_tokens:
            merges.append([a, b])
    new = {old: k for k, old in enumerate(keep)}
    spec = {
        "vocab": [inv[i] for i in keep],
        "merges": merges,
        "labels": [id2label[i] for i in range(len(id2label))],
        "bos_id": new[bos],
        "special_ids": sorted(new[s] for s in specials),
        "max_tokens": 299,
    }
    return spec, keep


class Trimmed:  # built lazily so that torch is imported only here
    @staticmethod
    def make(model: Any, keep: list[int]) -> Any:
        import torch

        class _M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                emb = model.model.embed_tokens
                self.weight = torch.nn.Parameter(emb.weight.detach()[keep].clone(), requires_grad=False)
                self.scale = float(emb.embed_scale)
                self.body = model.model
                self.head = model.lm_head

            def forward(self, input_ids: Any) -> Any:
                x = torch.nn.functional.embedding(input_ids, self.weight) * torch.tensor(
                    self.scale, dtype=self.weight.dtype
                )
                t = input_ids.shape[1]
                zero = torch.zeros((1, 1, t, t), dtype=torch.float32)
                h = self.body(inputs_embeds=x, attention_mask={"full_attention": zero, "sliding_attention": zero},
                              use_cache=False).last_hidden_state  # fmt: skip
                return self.head(h)

        return _M().eval()


def cmd_build(args: argparse.Namespace) -> int:
    import onnx
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoTokenizer

    src = MODEL if args.checkpoint == "base" else args.checkpoint
    hf_tok = AutoTokenizer.from_pretrained(src)
    tok_json = json.loads(hf_tok.backend_tokenizer.to_str())
    model = load_torch(args.checkpoint)
    specials = sorted({hf_tok.pad_token_id, hf_tok.eos_token_id, hf_tok.bos_token_id, hf_tok.unk_token_id})
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    spec, keep = trim_spec(tok_json, specials, id2label, hf_tok.bos_token_id)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "punct.json").write_text(json.dumps(spec, ensure_ascii=False) + "\n", encoding="utf-8")

    m = Trimmed.make(model, keep)
    example = torch.tensor([[spec["bos_id"], 10, 11, 12, 13]], dtype=torch.long)
    t0 = time.perf_counter()
    with torch.no_grad():
        torch.onnx.export(m, (example,), str(out / "model.fp32.onnx"), input_names=["input_ids"],
                          output_names=["logits"], dynamic_axes={"input_ids": {1: "T"}, "logits": {1: "T"}},
                          opset_version=OPSET, do_constant_folding=True, dynamo=False)  # fmt: skip
    onnx.checker.check_model(str(out / "model.fp32.onnx"))
    quantize_dynamic(str(out / "model.fp32.onnx"), str(out / "model.int8.onnx"), weight_type=QuantType.QInt8,
                     op_types_to_quantize=["MatMul", "Gemm"], per_channel=True)  # fmt: skip
    build = {
        "source": {"id": MODEL, "revision": snapshot_revision(), "checkpoint": args.checkpoint},
        "vocab": {"kept": len(keep), "of": len(tok_json["model"]["vocab"]), "merges": len(spec["merges"])},
        "export": {"opset": OPSET, "exporter": "torchscript", "attention": "bidirectional (zero mask in graph)"},
        "quantisation": {"scheme": "dynamic", "weight_type": "QInt8", "ops": ["MatMul", "Gemm"], "per_channel": True},
        "bytes": {p.name: p.stat().st_size for p in sorted(out.glob("*.onnx"))},
        "seconds": round(time.perf_counter() - t0, 1),
        "versions": {"torch": torch.__version__, "onnx": onnx.__version__},
    }
    (out / "build.json").write_text(json.dumps(build, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(build, indent=2))
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    import torch

    rows = read_jsonl(args.test_set)
    every = [str(r[args.field]) for r in rows]
    texts = [t for t in every if t.strip() and telugu_only(t)]  # the edge returns other text unchanged
    ref = Cadence("cpu", None if args.checkpoint == "base" else args.checkpoint)
    spec = json.loads((Path(args.model_dir) / "punct.json").read_text(encoding="utf-8"))
    keep_tokens = spec["vocab"]
    hf_vocab = ref.pm.tokenizer.get_vocab()
    keep = [hf_vocab[t] for t in keep_tokens]
    new_of = {old: k for k, old in enumerate(keep)}
    trimmed = Trimmed.make(ref.pm.model, keep)
    tok = Tokenizer(spec)
    edge = {p: Punctuator(args.model_dir, p, args.threads) for p in ("fp32", "int8")}
    n = {"tokens": 0, "labels_trim": 0, "decode": 0, "text_fp32": 0, "text_int8": 0, "labels_fp32": 0, "labels_int8": 0}
    tok_total, tok_agree = 0, {"fp32": 0, "int8": 0}
    diffs: list[dict[str, str]] = []
    t0 = time.perf_counter()
    for text in texts:
        ids, logits = ref.logits(text, "bidirectional")
        ref_labels = logits.argmax(-1).tolist()
        ref_text = ref.punctuate(text, "bidirectional")
        body = ids[1:]  # without BOS
        edge_ids = tok.encode(text)
        n["tokens"] += [keep_tokens[i] for i in edge_ids] == ref.pm.tokenizer.convert_ids_to_tokens(body)
        with torch.no_grad():
            tl = trimmed(torch.tensor([[new_of[i] for i in ids]])).argmax(-1)[0].tolist()
        n["labels_trim"] += tl == ref_labels
        marks = [spec["labels"][i] for i in ref_labels[1:]]
        n["decode"] += (
            final_spacing_cleanup(post_process_cleaned_text(reconstruct(keep_tokens, edge_ids, marks))) == ref_text
        )
        tok_total += len(body)
        for p, e in edge.items():
            el = e.label_ids(edge_ids)
            n[f"labels_{p}"] += el == ref_labels[1:]
            tok_agree[p] += sum(a == b for a, b in zip(el, ref_labels[1:], strict=False))
            et = e.punctuate(text)
            n[f"text_{p}"] += et == ref_text
            if p == "int8" and et != ref_text and len(diffs) < 10:
                diffs.append({"ref": ref_text, "int8": et})
    total = len(texts)
    trim = {"test_set": args.test_set, "field": args.field, "n": total, "skipped_not_telugu": len(every) - total,
            "identical_frac": n["labels_trim"] / total, "tokenizer_identical_frac": n["tokens"] / total,
            "decode_identical_frac": n["decode"] / total}  # fmt: skip
    quant = {"test_set": args.test_set, "field": args.field, "n": total, "identical_frac": n["text_int8"] / total,
             "labels_identical_frac": n["labels_int8"] / total, "token_label_agreement": tok_agree["int8"] / tok_total,
             "fp32": {"identical_frac": n["text_fp32"] / total, "labels_identical_frac": n["labels_fp32"] / total,
                      "token_label_agreement": tok_agree["fp32"] / tok_total},
             "seconds": round(time.perf_counter() - t0, 1), "examples": diffs}  # fmt: skip
    for path, obj in ((args.out_trim, trim), (args.out_quant, quant)):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in trim.items() if k.endswith("frac")}),
          json.dumps({k: v for k, v in quant.items() if k not in ("examples", "test_set", "field")}))  # fmt: skip
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--checkpoint", required=True, help="a tools/punct_train.py checkpoint directory, or 'base'")
    b.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("--checkpoint", required=True)
    c.add_argument("--model-dir", required=True)
    c.add_argument("--test-set", required=True)
    c.add_argument("--field", required=True)
    c.add_argument("--threads", type=int, default=4)
    c.add_argument("--out-trim", required=True)
    c.add_argument("--out-quant", required=True)
    args = ap.parse_args()
    return {"build": cmd_build, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
