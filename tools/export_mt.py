"""Export IndicTrans2-Dist (te->en, te->hi) to ONNX for the edge runner (docs/TRANSLATION.md#the-edge-mt-build).

Runs in the WSL MT environment (see tools/mt_reference.py). No project imports.

    python tools/export_mt.py --tgt en --out-dir "/mnt/d/Yash/Telugu-ASR model checkpoints/edge/indictrans2-dist-te-en"

Two graphs, built from thin wrappers around the PyTorch model's own modules (the transformers generation code is
not involved):

* ``encoder.onnx``: ``input_ids``, ``attention_mask`` [B, S] -> ``cross_kv`` [L, 2, B, H, S, D], the
  cross-attention keys and values of every decoder layer, computed once per sentence.
* ``decoder.onnx``: ``input_ids`` [B, 1], ``encoder_attention_mask`` [B, S], ``cross_kv``, ``past_kv``
  [L, 2, B, H, T, D] (T = 0 at the first step) -> ``logits`` [B, V] for that step, ``present_kv`` [L, 2, B, H, T+1, D].

The wrappers follow the eager forward op for op: the same position ids (fairseq ``make_positions``), additive
masks, pre-norm residual order and ``q * scaling`` before the product. ``--check`` compares, on parity-corpus
sentences, the decoder logits of the ONNX graphs, fed step by step, with one teacher-forced PyTorch forward on
PyTorch's own greedy output (reported as max |logit difference|; rule T3 itself is measured on the edge runner by
tools/mt_parity.py export). ``--int8`` adds ONNX Runtime dynamic int8 versions (MatMul with constant weights,
Gather), as pre-registered.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mt_reference import MODELS, SRC_LANG, load_tokenizer, processor, snapshot, versions

REPO = Path(__file__).resolve().parents[1]
OPSET = 17
COPY = ("model.SRC", "model.TGT", "dict.SRC.json", "dict.TGT.json", "LICENSE")
QUANT = {"op_types_to_quantize": ["MatMul", "Gather"], "weight_type": "QInt8", "per_channel": False,
         "reduce_range": False, "extra_options": {"MatMulConstBOnly": True}}  # fmt: skip


def _split(x: torch.Tensor, heads: int) -> torch.Tensor:
    """[B, T, H*D] -> [B, H, T, D]."""
    return x.view(x.shape[0], x.shape[1], heads, -1).transpose(1, 2)


def _additive(mask: torch.Tensor) -> torch.Tensor:
    """[B, S] 1/0 -> [B, 1, 1, S] 0/min, as transformers' _prepare_4d_attention_mask."""
    return (1.0 - mask[:, None, None, :].to(torch.float32)) * torch.finfo(torch.float32).min


def _attend(
    attn: nn.Module, h: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None
) -> torch.Tensor:
    q = _split(attn.q_proj(h) * attn.scaling, attn.num_heads)
    w = torch.matmul(q, k.transpose(-1, -2))
    if mask is not None:
        w = w + mask
    o = torch.matmul(torch.softmax(w, dim=-1), v).transpose(1, 2)
    return attn.out_proj(o.reshape(h.shape[0], h.shape[1], attn.embed_dim))


class Encoder(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.enc = model.model.encoder
        self.cross = nn.ModuleList([layer.encoder_attn for layer in model.model.decoder.layers])
        self.pad = model.config.pad_token_id

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        enc = self.enc
        m = input_ids.ne(self.pad).int()
        pos = (torch.cumsum(m, dim=1).type_as(m) * m).long() + self.pad
        x = enc.embed_tokens(input_ids) * enc.embed_scale
        x = x + enc.embed_positions.weights.index_select(0, pos.view(-1)).view(x.shape)
        x = enc.layernorm_embedding(x)
        mask = _additive(attention_mask)
        for layer in enc.layers:
            h = layer.self_attn_layer_norm(x)
            a = layer.self_attn
            x = x + _attend(a, h, _split(a.k_proj(h), a.num_heads), _split(a.v_proj(h), a.num_heads), mask)
            h = layer.final_layer_norm(x)
            x = x + layer.fc2(layer.activation_fn(layer.fc1(h)))
        x = enc.layer_norm(x)
        return torch.stack(
            [torch.stack([_split(c.k_proj(x), c.num_heads), _split(c.v_proj(x), c.num_heads)]) for c in self.cross]
        )


class Decoder(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.dec = model.model.decoder
        self.pad = model.config.pad_token_id
        # A transposed copy, so the projection exports as MatMul (quantisable) rather than Gemm. A parameter, not a
        # non-persistent buffer: the exporter writes those as Constant nodes, which the quantiser leaves in fp32.
        self.lm_head_t = nn.Parameter(model.lm_head.weight.detach().t().contiguous(), requires_grad=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
        cross_kv: torch.Tensor,
        past_kv: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dec = self.dec
        past_len = past_kv.shape[4]
        m = input_ids.ne(self.pad).long()
        pos = (m + past_len) * m + self.pad  # make_positions for one new token after past_len cached ones
        x = dec.embed_tokens(input_ids) * dec.embed_scale
        x = x + dec.embed_positions.weights.index_select(0, pos.view(-1)).view(x.shape)
        x = dec.layernorm_embedding(x)
        cmask = _additive(encoder_attention_mask)
        presents = []
        for i, layer in enumerate(dec.layers):
            h = layer.self_attn_layer_norm(x)
            a = layer.self_attn
            k = torch.cat([past_kv[i, 0], _split(a.k_proj(h), a.num_heads)], dim=2)
            v = torch.cat([past_kv[i, 1], _split(a.v_proj(h), a.num_heads)], dim=2)
            presents.append(torch.stack([k, v]))
            x = x + _attend(a, h, k, v, None)  # one query attends to every earlier position: no causal mask
            h = layer.encoder_attn_layer_norm(x)
            x = x + _attend(layer.encoder_attn, h, cross_kv[i, 0], cross_kv[i, 1], cmask)
            h = layer.final_layer_norm(x)
            x = x + layer.fc2(layer.activation_fn(layer.fc1(h)))
        x = dec.layer_norm(x)
        return torch.matmul(x[:, -1, :], self.lm_head_t), torch.stack(presents)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export(model: nn.Module, out: Path) -> dict[str, Any]:
    cfg = model.config
    L, H, D = cfg.decoder_layers, cfg.decoder_attention_heads, cfg.decoder_embed_dim // cfg.decoder_attention_heads
    ids = torch.tensor([[5, 6, 7, 8, 9, 2]], dtype=torch.long)
    am = torch.ones_like(ids)
    enc, dec = Encoder(model).eval(), Decoder(model).eval()
    with torch.no_grad():  # not inference_mode: the tracer cannot take inference tensors
        cross = enc(ids, am)
    torch.onnx.export(
        enc, (ids, am), str(out / "encoder.onnx"), opset_version=OPSET, do_constant_folding=True,
        input_names=["input_ids", "attention_mask"], output_names=["cross_kv"],
        dynamic_axes={"input_ids": {0: "batch", 1: "src_len"}, "attention_mask": {0: "batch", 1: "src_len"},
                      "cross_kv": {2: "batch", 4: "src_len"}},
    )  # fmt: skip
    step = torch.tensor([[11]], dtype=torch.long)
    past = torch.randn(L, 2, 1, H, 3, D)
    torch.onnx.export(
        dec, (step, am, cross, past), str(out / "decoder.onnx"), opset_version=OPSET, do_constant_folding=True,
        input_names=["input_ids", "encoder_attention_mask", "cross_kv", "past_kv"],
        output_names=["logits", "present_kv"],
        dynamic_axes={"input_ids": {0: "batch"}, "encoder_attention_mask": {0: "batch", 1: "src_len"},
                      "cross_kv": {2: "batch", 4: "src_len"}, "past_kv": {2: "batch", 4: "past_len"},
                      "logits": {0: "batch"}, "present_kv": {2: "batch", 4: "present_len"}},
    )  # fmt: skip
    return {
        "layers": L,
        "heads": H,
        "head_dim": D,
        "d_model": cfg.decoder_embed_dim,
        "vocab_tgt": cfg.decoder_vocab_size,
    }


def quantize(out: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    for name in ("encoder", "decoder"):
        quantize_dynamic(
            out / f"{name}.onnx", out / f"{name}.int8.onnx", op_types_to_quantize=QUANT["op_types_to_quantize"],
            weight_type=QuantType.QInt8, per_channel=False, reduce_range=False, extra_options=QUANT["extra_options"],
        )  # fmt: skip


def check(model: nn.Module, tgt: str, out: Path, n: int, int8: bool) -> dict[str, Any]:
    """ONNX step-by-step logits vs one teacher-forced PyTorch forward, on PyTorch's greedy output."""
    import onnxruntime as ort

    corpus = [ln for ln in (REPO / "data/translation/parity_corpus.txt").read_text(encoding="utf-8").splitlines() if ln]
    step = max(1, len(corpus) // n)
    sample = corpus[::step][:n]
    tok = load_tokenizer(tgt)
    texts = processor().preprocess_batch(sample, src_lang=SRC_LANG, tgt_lang=MODELS[tgt][2])
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    result: dict[str, Any] = {"sentences": len(sample)}
    for suffix in ["", ".int8"] if int8 else [""]:
        enc = ort.InferenceSession(str(out / f"encoder{suffix}.onnx"), so, providers=["CPUExecutionProvider"])
        dec = ort.InferenceSession(str(out / f"decoder{suffix}.onnx"), so, providers=["CPUExecutionProvider"])
        max_diff, steps, agree = 0.0, 0, 0
        for text in texts:
            src = tok(text, truncation=True, max_length=256, return_tensors="pt")
            with torch.inference_mode():
                gen = model.generate(**src, num_beams=1, do_sample=False, min_length=0, max_new_tokens=256)
                ref = model(**src, decoder_input_ids=gen[:, :-1]).logits[0].numpy()  # [T, V]
            ids, am = src["input_ids"].numpy(), src["attention_mask"].numpy()
            (cross,) = enc.run(None, {"input_ids": ids, "attention_mask": am})
            past = np.zeros((*cross.shape[:4], 0, cross.shape[5]), dtype=np.float32)
            for t in range(gen.shape[1] - 1):
                feed = {"input_ids": gen[:, t : t + 1].numpy(), "encoder_attention_mask": am, "cross_kv": cross,
                        "past_kv": past}  # fmt: skip
                logits, past = dec.run(None, feed)
                max_diff = max(max_diff, float(np.abs(logits[0] - ref[t]).max()))
                agree += int(logits[0].argmax() == ref[t].argmax())
                steps += 1
        key = "int8" if suffix else "fp32"
        result[key] = {"max_abs_logit_diff": max_diff, "steps": steps, "argmax_agree_frac": agree / steps}
        print(f"{tgt} {key}: max |logit diff| {max_diff:.3g} over {steps} steps, argmax agrees {agree}/{steps}")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tgt", choices=list(MODELS), required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--int8", action="store_true", help="also write encoder.int8.onnx / decoder.int8.onnx")
    ap.add_argument("--check", type=int, default=100, help="parity-corpus sentences for the logit check (0: skip)")
    ap.add_argument("--report", default=str(REPO / "runs/translation/parity/export_check_{tgt}.json"))
    args = ap.parse_args()

    from transformers import AutoModelForSeq2SeqLM

    torch.manual_seed(0)
    rid, rev, tag = MODELS[args.tgt]
    src = snapshot(args.tgt)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(str(src), trust_remote_code=True, torch_dtype=torch.float32).eval()
    assert model.config._attn_implementation == "eager", model.config._attn_implementation
    t0 = time.perf_counter()
    dims = export(model, out)
    if args.int8:
        quantize(out)
    for name in COPY:
        shutil.copyfile(src / name, out / name)
    meta = {
        "tgt": args.tgt, "tgt_tag": tag, "src_tag": SRC_LANG, "model": rid, "revision": rev, **dims,
        "pad_id": model.config.pad_token_id, "eos_id": model.config.eos_token_id,
        "decoder_start_id": model.config.decoder_start_token_id, "max_source_len": 256, "opset": OPSET,
        "quantization": {"tool": "onnxruntime.quantization.quantize_dynamic", **QUANT} if args.int8 else None,
        "exported_with": {**versions(), **{d: __import__(d).__version__ for d in ("onnx", "onnxruntime")}},
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in sorted(out.iterdir()) if p.is_file()
                  and p.name != "mt.json"},
    }  # fmt: skip
    (out / "mt.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"exported {args.tgt} in {time.perf_counter() - t0:.0f} s -> {out}")
    for name, f in meta["files"].items():
        print(f"  {name:22s} {f['bytes'] / 1e6:9.1f} MB")
    if args.check:
        report = check(model, args.tgt, out, args.check, args.int8)
        path = Path(args.report.format(tgt=args.tgt))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"tgt": args.tgt, "out_dir": str(out), **report}, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
