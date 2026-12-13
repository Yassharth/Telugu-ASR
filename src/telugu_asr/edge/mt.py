"""IndicTrans2-Dist on ONNX Runtime: the edge MT (docs/TRANSLATION.md#the-edge-mt-build).

Reads a model folder written by ``tools/export_mt.py`` (``encoder[.int8].onnx``, ``decoder[.int8].onnx``,
``model.SRC``, ``dict.SRC.json``, ``dict.TGT.json``, ``mt.json``). Dependencies: numpy, onnxruntime,
sentencepiece, regex.

Decoding is greedy or beam search. The beam search follows transformers 4.46.3 (the MT reference's version) with
the IndicTrans2 generation settings: log-softmax scores, the top 2 x beams candidates per step, an end-of-sentence
candidate kept only if it ranks within the top ``beams``, length penalty 1.0 (score / generated length, the
end-of-sentence token counted), ``early_stopping=False``, and the live beams added to the finished ones at the end.

    python -m telugu_asr.edge.mt --model-dir models/edge/indictrans2-dist-te-en --precision int8 --beams 5 \
        --test-set data/translation/fleurs_te_dev_en.jsonl --field src_plain --out hyps.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import textproc


def _log_softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=-1, keepdims=True)
    z = x - m
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


class _Finished:
    """transformers' BeamHypotheses (length_penalty 1.0, early_stopping False) for one sentence."""

    def __init__(self, beams: int, length_penalty: float) -> None:
        self.beams, self.lp = beams, length_penalty
        self.hyps: list[tuple[float, list[int]]] = []
        self.worst = 1e9

    def add(self, tokens: list[int], sum_logprobs: float, generated_len: int) -> None:
        score = sum_logprobs / (generated_len**self.lp)
        if len(self.hyps) < self.beams or score > self.worst:
            self.hyps.append((score, tokens))
            if len(self.hyps) > self.beams:
                ranked = sorted((s, i) for i, (s, _) in enumerate(self.hyps))
                del self.hyps[ranked[0][1]]
                self.worst = ranked[1][0]
            else:
                self.worst = min(score, self.worst)

    def is_done(self, best_sum_logprobs: float, cur_len: int) -> bool:
        if len(self.hyps) < self.beams:
            return False
        return self.worst >= best_sum_logprobs / (cur_len - 1) ** self.lp

    def best(self) -> list[int]:
        return sorted(self.hyps, key=lambda h: h[0])[-1][1]  # ties: the later one, as sorted(...).pop()


class Translator:
    """One translation direction: Telugu text in, English or Hindi text out."""

    def __init__(
        self, model_dir: str | Path, precision: str = "int8", threads: int = 4, low_memory: bool = False
    ) -> None:
        import onnxruntime as ort
        import sentencepiece as spm

        d = Path(model_dir)
        self.meta: dict[str, Any] = json.loads((d / "mt.json").read_text(encoding="utf-8"))
        self.tgt: str = self.meta["tgt"]
        self.precision = precision
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        if low_memory:  # no weight copies in prepacked layouts, no growing arena: same arithmetic, less memory
            so.enable_cpu_mem_arena = False
            so.add_session_config_entry("session.disable_prepacking", "1")
        suffix = {"fp32": "", "int8": ".int8"}[precision]
        providers = ["CPUExecutionProvider"]
        self.encoder = ort.InferenceSession(str(d / f"encoder{suffix}.onnx"), so, providers=providers)
        self.decoder = ort.InferenceSession(str(d / f"decoder{suffix}.onnx"), so, providers=providers)
        self.sp = spm.SentencePieceProcessor(model_file=str(d / "model.SRC"))
        self.src_vocab: dict[str, int] = json.loads((d / "dict.SRC.json").read_text(encoding="utf-8"))
        self.tgt_pieces = {i: p for p, i in json.loads((d / "dict.TGT.json").read_text(encoding="utf-8")).items()}
        self.L, self.H, self.D = self.meta["layers"], self.meta["heads"], self.meta["head_dim"]
        self.eos, self.start = self.meta["eos_id"], self.meta["decoder_start_id"]
        self.timing: dict[str, float] = {}

    # -------------------------------------------------------------------------------------------- pieces
    def source_ids(self, text: str) -> tuple[list[int], dict[str, str]]:
        prep = textproc.preprocess(text, self.tgt)
        return textproc.encode(prep.text, self.sp, self.src_vocab), prep.placeholders

    def _encode(self, ids: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray([ids], dtype=np.int64)
        am = np.ones_like(x)
        (cross,) = self.encoder.run(None, {"input_ids": x, "attention_mask": am})
        return cross, am

    def _step(self, tokens: np.ndarray, am: np.ndarray, cross: np.ndarray, past: np.ndarray) -> tuple[np.ndarray, ...]:
        feed = {"input_ids": tokens, "encoder_attention_mask": am, "cross_kv": cross, "past_kv": past}
        logits, present = self.decoder.run(None, feed)
        return logits, present

    def generate(self, ids: Sequence[int], beams: int = 1, max_new_tokens: int = 256) -> list[int]:
        """Output ids without the decoder start token, ending with ``</s>`` unless the length limit was hit."""
        t0 = time.perf_counter()
        cross, am = self._encode(ids)
        t1 = time.perf_counter()
        out = self._greedy(cross, am, max_new_tokens) if beams == 1 else self._beam(cross, am, beams, max_new_tokens)
        t2 = time.perf_counter()
        self.timing = {"encoder_ms": 1000 * (t1 - t0), "decoder_ms": 1000 * (t2 - t1), "steps": len(out)}
        return out

    def _greedy(self, cross: np.ndarray, am: np.ndarray, max_new_tokens: int) -> list[int]:
        past = np.zeros((self.L, 2, 1, self.H, 0, self.D), dtype=np.float32)
        tok, out = self.start, []
        for _ in range(max_new_tokens):
            logits, past = self._step(np.asarray([[tok]], dtype=np.int64), am, cross, past)
            tok = int(logits[0].argmax())
            out.append(tok)
            if tok == self.eos:
                break
        return out

    def _beam(self, cross: np.ndarray, am: np.ndarray, beams: int, max_new_tokens: int) -> list[int]:
        cross = np.repeat(cross, beams, axis=2)
        am = np.repeat(am, beams, axis=0)
        past = np.zeros((self.L, 2, beams, self.H, 0, self.D), dtype=np.float32)
        scores = np.full(beams, -1e9, dtype=np.float32)
        scores[0] = 0.0
        seqs: list[list[int]] = [[] for _ in range(beams)]
        tokens = np.full((beams, 1), self.start, dtype=np.int64)
        finished = _Finished(beams, 1.0)
        cur_len, done = 1, False  # cur_len counts the decoder start token, as in transformers
        while True:
            logits, past = self._step(tokens, am, cross, past)
            cand = (_log_softmax(logits.astype(np.float32)) + scores[:, None]).reshape(-1)
            k = 2 * beams
            top = np.argpartition(-cand, k)[:k]
            top = top[np.argsort(-cand[top], kind="stable")]
            vocab = logits.shape[-1]
            nxt: list[tuple[float, int, int]] = []
            for rank, flat in enumerate(top.tolist()):
                b, t, s = flat // vocab, flat % vocab, float(cand[flat])
                if t == self.eos:
                    if rank < beams:
                        finished.add(list(seqs[b]), s, cur_len)  # generated length counts the </s>
                else:
                    nxt.append((s, b, t))
                if len(nxt) == beams:
                    break
            done = done or finished.is_done(float(cand[top[0]]), cur_len + 1)
            order = [b for _, b, _ in nxt]
            scores = np.asarray([s for s, _, _ in nxt], dtype=np.float32)
            seqs = [seqs[b] + [t] for _, b, t in nxt]
            tokens = np.asarray([[t] for _, _, t in nxt], dtype=np.int64)
            past = past[:, :, order]
            cur_len += 1
            if done or cur_len >= 1 + max_new_tokens:
                break
        if not done:
            for b in range(beams):
                finished.add(seqs[b], float(scores[b]), len(seqs[b]))
        best = finished.best()
        return [*best, self.eos] if len(best) < max_new_tokens else best

    def translate(self, text: str, beams: int = 1) -> str:
        if not text.strip():
            self.timing = {}
            return ""
        t0 = time.perf_counter()
        ids, placeholders = self.source_ids(text)
        t1 = time.perf_counter()
        out = self.generate(ids, beams=beams)
        t2 = time.perf_counter()
        hyp = textproc.postprocess(textproc.decode(out, self.tgt_pieces), self.tgt, placeholders)
        self.timing["text_ms"] = 1000 * ((t1 - t0) + (time.perf_counter() - t2))
        return hyp


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--precision", choices=["fp32", "int8"], default="int8")
    ap.add_argument("--beams", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--test-set", required=True, help="JSONL with id and the source field")
    ap.add_argument("--field", default="src")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tr = Translator(args.model_dir, args.precision, args.threads)
    rows = [json.loads(x) for x in Path(args.test_set).read_text(encoding="utf-8").splitlines() if x.strip()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            hyp = tr.translate(str(r[args.field]), beams=args.beams)
            fh.write(json.dumps({"id": r["id"], "hyp": hyp, **tr.timing}, ensure_ascii=False) + "\n")
    secs = time.perf_counter() - t0
    meta = {"model_dir": str(args.model_dir), "model": tr.meta["model"], "revision": tr.meta["revision"],
            "precision": args.precision, "beams": args.beams, "threads": args.threads, "test_set": args.test_set,
            "field": args.field, "n": len(rows), "seconds": round(secs, 2)}  # fmt: skip
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} sentences, {args.precision}, beams={args.beams}, {secs:.1f} s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
