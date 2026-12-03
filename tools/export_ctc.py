"""Export a CTC-only model for edge devices from an AI4Bharat IndicConformer hybrid (RNNT + CTC) checkpoint.

Runs in the NeMo environment (WSL); a CPU is enough. From the repo root:

    ~/nemo-env/bin/python tools/export_ctc.py --nemo MODEL.nemo --lang te --out DIR \
        --check data/ablation/slice_dev.jsonl --check-n 8 --path-map "D:\\=/mnt/d/"

The checkpoint's CTC head scores every language's tokens (22 x 256, plus blank). At run time the fork keeps one
language's 257 outputs ("multisoftmax"). This export keeps only those rows of the head, so the result is an ordinary
CTC model: the Conformer encoder, one 512 -> 257 convolution, the language's own SentencePiece tokenizer, and blank
last. The RNNT decoder and joint are dropped. Output in DIR:

    model_ctc.nemo   upstream-NeMo EncDecCTCModelBPE (the AI4Bharat fork is not needed to load it)
    model.onnx       encoder + CTC head, float32. Input: log-mel features (B, 80, T) and lengths (B,).
                     Output: log-probs (B, T/4, 257). Carries sherpa-onnx metadata.
    tokens.txt       sherpa-onnx token list ("piece id" per line, <blk> last)
    features.npz     the preprocessor's window and mel filterbank, for NeMo-identical features without NeMo
    export.json      source checkpoint, file sha256s, and the parity check

Parity check (--check): on N clips, the exported CTC model's log-probs must match the hybrid model's own CTC
branch to float tolerance, and the greedy transcripts must be identical.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _text(h: Any) -> str:
    if isinstance(h, (list, tuple)):
        h = h[0] if h else ""
    return str(getattr(h, "text", h))


def _canon(text: str) -> str:
    """Transcript as compared by the parity check. The fork's multilingual detokenizer prefixes a space and writes the
    unknown token as its piece, "<unk>"; plain SentencePiece writes it as " ⁇ ". Same token ids, two renderings."""
    return re.sub(r"\s*(?:<unk>|⁇)\s*", "<unk>", text).strip()


def _texts(out: Any) -> list[str]:
    """transcribe() returns a list, or (best, all) for some decoders."""
    if isinstance(out, tuple):
        out = out[0]
    return [_text(h) for h in out]


def _tokenizer_files(nemo_path: str, lang_cfg: dict[str, Any], out: Path) -> Path:
    """Extract one language's SentencePiece files from the .nemo archive, under the names NeMo's BPE loader expects."""
    plain = {"model_path": "tokenizer.model", "vocab_path": "vocab.txt", "spe_tokenizer_vocab": "tokenizer.vocab"}
    wanted = {str(v).split("nemo:", 1)[1]: plain[k] for k, v in lang_cfg.items() if str(v).startswith("nemo:")}
    out.mkdir(parents=True, exist_ok=True)
    found = set()
    with tarfile.open(nemo_path, "r:*") as tf:
        for m in tf.getmembers():
            name = Path(m.name).name
            if name in wanted and m.isfile():
                src = tf.extractfile(m)
                assert src is not None
                (out / wanted[name]).write_bytes(src.read())
                found.add(wanted[name])
    missing = {"tokenizer.model", "vocab.txt"} - found
    if missing:
        raise SystemExit(f"tokenizer files missing from {nemo_path}: {sorted(missing)}")
    return out


def _rows(manifest: str, n: int, mapping: list[tuple[str, str]]) -> list[dict[str, Any]]:
    rows = []
    with open(manifest, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            p = r["audio_filepath"]
            for old, new in mapping:
                if p.startswith(old):
                    p = new + p[len(old) :]
                    break
            r["audio_filepath"] = p.replace("\\", "/")
            rows.append(r)
            if len(rows) >= n:
                break
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="CTC-only export of an IndicConformer hybrid checkpoint")
    ap.add_argument("--nemo", required=True, help="hybrid RNNT+CTC .nemo (zero-shot or fine-tuned)")
    ap.add_argument("--lang", required=True, help="language whose CTC outputs to keep, e.g. te or hi")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", help="model name written into the metadata (default: the output folder's name)")
    ap.add_argument("--check", help="manifest whose first --check-n clips are used for the parity check")
    ap.add_argument("--check-n", type=int, default=8)
    ap.add_argument("--path-map", action="append", default=[], help="OLD=NEW audio path prefix, e.g. 'D:\\=/mnt/d/'")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    import nemo.collections.asr as nemo_asr
    import numpy as np
    import onnx
    import torch
    from nemo.collections.asr.models import EncDecCTCModelBPE
    from omegaconf import OmegaConf

    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = args.name or out.name
    t0 = time.time()

    src = nemo_asr.models.ASRModel.restore_from(args.nemo, map_location=torch.device("cpu"))
    src.eval()
    tok = src.tokenizer
    if not hasattr(tok, "tokenizers_dict") or args.lang not in tok.tokenizers_dict:
        raise SystemExit(f"{args.nemo}: no {args.lang!r} tokenizer (has {sorted(getattr(tok, 'tokenizers_dict', {}))})")
    head = src.ctc_decoder.decoder_layers[0]
    n_tok = len(tok.tokenizers_dict[args.lang].vocab)
    offset = tok.token_id_offset[args.lang]
    keep = [i for i, m in enumerate(src.language_masks[args.lang]) if m]
    expected = [*range(offset, offset + n_tok), head.out_channels - 1]
    if keep != expected:
        raise SystemExit(f"{args.lang}: CTC rows are not one contiguous block plus blank ({len(keep)} rows)")

    # 1. The CTC-only model: same preprocessor and encoder, the language's tokenizer, a 257-way head.
    cfg = OmegaConf.to_container(src.cfg, resolve=True)
    tmp = Path(tempfile.mkdtemp())
    tokdir = _tokenizer_files(args.nemo, cfg["tokenizer"]["langs"][args.lang], tmp / "tokenizer")
    ctc_cfg = {
        "sample_rate": cfg["sample_rate"],
        "log_prediction": False,
        "ctc_reduction": "mean_batch",
        "skip_nan_grad": False,
        "tokenizer": {"dir": str(tokdir), "type": "bpe"},
        "preprocessor": cfg["preprocessor"],
        "spec_augment": cfg.get("spec_augment"),
        "encoder": cfg["encoder"],
        "decoder": {
            "_target_": "nemo.collections.asr.modules.ConvASRDecoder",
            "feat_in": int(cfg["aux_ctc"]["decoder"]["feat_in"]),
            "num_classes": -1,  # set from the tokenizer
            "vocabulary": [],
        },
        "decoding": {"strategy": "greedy"},
        "train_ds": None,
        # no data; transcribe() reads its loader defaults from here
        "validation_ds": {
            "manifest_filepath": None,
            "sample_rate": cfg["sample_rate"],
            "batch_size": 16,
            "shuffle": False,
            "use_start_end_token": False,
        },
        "test_ds": None,
    }
    ctc = EncDecCTCModelBPE(cfg=OmegaConf.create(ctc_cfg))
    ctc.preprocessor.load_state_dict(src.preprocessor.state_dict())
    ctc.encoder.load_state_dict(src.encoder.state_dict())
    new_head = ctc.decoder.decoder_layers[0]
    if new_head.out_channels != n_tok + 1:
        raise SystemExit(f"CTC head has {new_head.out_channels} outputs, expected {n_tok + 1}")
    with torch.no_grad():
        sel = torch.tensor(keep)
        new_head.weight.copy_(head.weight[sel])
        new_head.bias.copy_(head.bias[sel])
    ctc.eval()
    ctc.save_to(str(out / "model_ctc.nemo"))

    # 2. Parity: same log-probs and same transcripts as the hybrid model's own CTC branch.
    parity: dict[str, Any] = {}
    if args.check:
        import librosa

        mapping = [(a, b) for a, b in (m.split("=", 1) for m in args.path_map)]
        rows = _rows(args.check, args.check_n, mapping)
        diffs = []
        for r in rows:
            audio, _ = librosa.load(r["audio_filepath"], sr=int(cfg["sample_rate"]))
            sig = torch.tensor(audio, dtype=torch.float32)[None]
            ln = torch.tensor([sig.shape[1]])
            with torch.no_grad():
                enc, _ = src.forward(input_signal=sig, input_signal_length=ln)
                lp_src = src.ctc_decoder(encoder_output=enc, language_ids=[args.lang])
                lp_ctc, _, _ = ctc.forward(input_signal=sig, input_signal_length=ln)
            diffs.append(float((lp_src - lp_ctc).abs().max()))
        paths = [r["audio_filepath"] for r in rows]
        src.cur_decoder = "ctc"
        hyb = _texts(src.transcribe(paths, batch_size=4, language_id=args.lang))
        own = _texts(ctc.transcribe(paths, batch_size=4))
        # compared exactly, except for the leading space and the rendering of <unk> (see _canon)
        pairs = [{"id": r["id"], "hybrid_ctc": a, "ctc_only": b} for r, a, b in zip(rows, hyb, own, strict=True)]
        differ = [p for p in pairs if _canon(p["hybrid_ctc"]) != _canon(p["ctc_only"])]
        same = len(pairs) - len(differ)
        parity = {
            "manifest": args.check,
            "clips": len(rows),
            "max_abs_logprob_diff": max(diffs),
            "identical_transcripts": same,
            "examples": (differ + [p for p in pairs if p not in differ])[:3],
        }
        print(f"parity: max |dlogp| {max(diffs):.2e}, identical transcripts {same}/{len(rows)}")
        if differ or max(diffs) > 1e-3:
            for p in differ[:5]:
                print(f"  {p['id']}\n  hybrid  : {p['hybrid_ctc']!r}\n  ctc-only: {p['ctc_only']!r}")
            raise SystemExit("parity check failed: the CTC-only model does not reproduce the hybrid CTC branch")

    # 3. ONNX (encoder + CTC head) with sherpa-onnx metadata, and the token list.
    onnx_path = out / "model.onnx"
    ctc.export(str(onnx_path), onnx_opset_version=args.opset)
    m = onnx.load(str(onnx_path))
    meta = {
        "vocab_size": str(n_tok + 1),
        "normalize_type": str(cfg["preprocessor"].get("normalize", "per_feature")),
        "subsampling_factor": str(int(cfg["encoder"].get("subsampling_factor", 4))),
        "model_type": "EncDecCTCModelBPE",
        "version": "1",
        "model_author": "AI4Bharat IndicConformer (MIT); CTC-only export",
        "language": args.lang,
        "name": name,
        "comment": "CTC branch only; RNNT decoder and joint removed. Blank is the last token.",
    }
    del m.metadata_props[:]
    for k, v in meta.items():
        p = m.metadata_props.add()
        p.key, p.value = k, v
    onnx.save(m, str(onnx_path))
    vocab = list(ctc.decoder.vocabulary)
    with (out / "tokens.txt").open("w", encoding="utf-8") as fh:
        for i, piece in enumerate(vocab):
            fh.write(f"{piece} {i}\n")
        fh.write(f"<blk> {len(vocab)}\n")

    # 4. Feature recipe: the exact window and mel filterbank, so edge code reproduces NeMo's features.
    fz = ctc.preprocessor.featurizer
    pcfg = cfg["preprocessor"]
    np.savez(
        out / "features.npz",
        window=fz.window.detach().cpu().numpy().astype(np.float32),
        fb=fz.fb.detach().cpu().numpy()[0].astype(np.float32),
        n_fft=fz.n_fft,
        hop=fz.hop_length,
        win=fz.win_length,
        preemph=float(fz.preemph or 0.0),
        log_guard=float(fz.log_zero_guard_value_fn(torch.zeros(1))),
        mag_power=float(fz.mag_power),
        normalize=str(pcfg.get("normalize", "per_feature")),
        std_floor=1e-5,
        sample_rate=int(cfg["sample_rate"]),
    )

    files = {f: _sha256(out / f) for f in ("model_ctc.nemo", "model.onnx", "tokens.txt", "features.npz")}
    info = {
        "name": name,
        "source": str(args.nemo),
        "source_sha256": _sha256(Path(args.nemo)),
        "language": args.lang,
        "kept_rows": f"{offset}..{offset + n_tok - 1} + blank {head.out_channels - 1}",
        "params": int(sum(p.numel() for p in ctc.parameters())),
        "params_dropped": int(sum(p.numel() for p in src.parameters()) - sum(p.numel() for p in ctc.parameters())),
        "onnx_opset": args.opset,
        "metadata": meta,
        "files": {f: {"sha256": h, "bytes": (out / f).stat().st_size} for f, h in files.items()},
        "parity": parity,
        "wall_s": round(time.time() - t0, 1),
        "exported": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out / "export.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: info[k] for k in ("name", "params", "params_dropped", "wall_s")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
