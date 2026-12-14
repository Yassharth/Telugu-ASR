"""Punctuation restoration on the edge (docs/PUNCTUATION.md, version 2): the edge build of the fine-tuned
Cadence-Fast, written so that the Kotlin port can follow it line by line.

The model directory holds ``model.int8.onnx`` (or ``model.fp32.onnx``) and ``punct.json``: the trimmed vocabulary
(token strings by new id), the BPE merges kept by the trim (in rank order), the label strings, and the special ids.
Input is the ASR's Telugu text; output is the same text with punctuation, ready for the MT.

Exactness against the reference (tools/punct_reference.py, the package's decoding):

* Tokenizer: Gemma's BPE with byte fallback. The normalizer turns spaces into "▁" and nothing splits the text, so
  the whole input is one BPE word: start from its characters (a character missing from the vocabulary becomes its
  UTF-8 byte tokens), then merge the adjacent pair with the lowest rank, leftmost first, until none is left. Every
  token BPE can build from Telugu text is Telugu text, so the trimmed merges give the reference's tokens.
* Decoding: each token's text ("▁" as a space) is followed by its predicted mark, dropping a trailing space first;
  then the package's post_process_cleaned_text and _final_spacing_cleanup (ported below, MIT licence,
  cadence-punctuation 1.1.0). The package's script corrections and Latin capitalisation never apply to Telugu.

Two deliberate differences, neither of which occurs on FLEURS dev:

* A run of byte tokens is decoded together, as the character it encodes; the package decodes each byte alone and
  writes U+FFFD. Marks predicted inside the run follow the character.
* Input longer than MAX_TOKENS is punctuated in pieces split before a word; the package truncates and drops the
  rest of the text.

Text with any character outside the Telugu block and the space is returned unchanged (the ASR never writes one).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

MAX_TOKENS = 299  # the package's max_length 300, less the BOS token
_BYTE = re.compile(r"^<0x([0-9A-F]{2})>$")


def telugu_only(text: str) -> bool:
    return all(ch == " " or "ఀ" <= ch <= "౿" for ch in text)


class Tokenizer:
    """Gemma BPE with byte fallback over the trimmed vocabulary."""

    def __init__(self, spec: dict[str, Any]) -> None:
        self.tokens: list[str] = spec["vocab"]
        self.ids = {t: i for i, t in enumerate(self.tokens)}
        self.ranks = {(a, b): r for r, (a, b) in enumerate(spec["merges"])}
        self.byte_ids = {int(m.group(1), 16): i for i, t in enumerate(self.tokens) if (m := _BYTE.match(t))}

    def encode(self, text: str) -> list[int]:
        """Token ids of ``text`` (no BOS)."""
        syms: list[str] = []
        for ch in text.replace(" ", "▁"):
            if ch in self.ids:
                syms.append(ch)
            else:
                syms += [self.tokens[self.byte_ids[b]] for b in ch.encode("utf-8")]
        while len(syms) > 1:
            best, pos = None, -1
            for k in range(len(syms) - 1):
                r = self.ranks.get((syms[k], syms[k + 1]))
                if r is not None and (best is None or r < best):
                    best, pos = r, k
            if best is None:
                break
            syms[pos : pos + 2] = [syms[pos] + syms[pos + 1]]
        return [self.ids[s] for s in syms]


class Punctuator:
    def __init__(self, model_dir: str | Path, precision: str = "int8", threads: int = 4) -> None:
        import onnxruntime as ort

        d = Path(model_dir)
        self.spec = json.loads((d / "punct.json").read_text(encoding="utf-8"))
        self.tok = Tokenizer(self.spec)
        self.labels: list[str] = self.spec["labels"]
        self.bos: int = self.spec["bos_id"]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(d / f"model.{precision}.onnx"), opts, providers=["CPUExecutionProvider"])

    def label_ids(self, ids: list[int]) -> list[int]:
        """Argmax label per token for BOS + ids."""
        x = np.array([[self.bos, *ids]], dtype=np.int64)
        logits = self.sess.run(["logits"], {"input_ids": x})[0][0]
        return [int(v) for v in logits.argmax(-1)][1:]

    def pieces(self, ids: list[int]) -> list[list[int]]:
        """Split ids into runs of at most MAX_TOKENS, each ending before a token that starts a word."""
        out, start = [], 0
        while len(ids) - start > MAX_TOKENS:
            cut = max(
                (k for k in range(start + 1, start + MAX_TOKENS + 1) if self.tok.tokens[ids[k]].startswith("▁")),
                default=start + MAX_TOKENS,
            )
            out.append(ids[start:cut])
            start = cut
        out.append(ids[start:])
        return out

    def punctuate(self, text: str) -> str:
        if not text.strip() or not telugu_only(text):
            return text
        ids = self.tok.encode(text)
        parts = [reconstruct(self.tok.tokens, p, [self.labels[i] for i in self.label_ids(p)]) for p in self.pieces(ids)]
        return final_spacing_cleanup(post_process_cleaned_text("".join(parts)))  # tokens carry their spaces


def reconstruct(tokens: list[str], ids: list[int], marks: list[str]) -> str:
    """The package's _reconstruct_single_text for Telugu tokens; byte runs decoded together."""
    pieces: list[str] = []

    def add_mark(m: str) -> None:
        if m != "O":
            if pieces and pieces[-1].endswith(" "):
                pieces[-1] = pieces[-1].rstrip()
            pieces.append(m)

    k = 0
    while k < len(ids):
        if _BYTE.match(tokens[ids[k]]):
            j = k
            while j < len(ids) and _BYTE.match(tokens[ids[j]]):
                j += 1
            raw = bytes(int(_BYTE.match(tokens[i]).group(1), 16) for i in ids[k:j])  # type: ignore[union-attr]
            pieces.append(raw.decode("utf-8", errors="replace"))
            for m in marks[k:j]:
                add_mark(m)
            k = j
            continue
        pieces.append(tokens[ids[k]].replace("▁", " "))
        add_mark(marks[k])
        k += 1
    return "".join(pieces)


# ---- ported from cadence-punctuation 1.1.0 (utils.py), MIT licence ------------------------------------------
_RE_SPACE_PLUS = re.compile(r"\s+")
_RE_SPACE_BEFORE_PUNCT_GENERAL = re.compile(r'\s+([,.?!;:।۔؟،٬])(?!\s*")')
_RE_SPACE_BEFORE_PUNCT_END = re.compile(r"\s+([,.?!;:।۔؟،٬])$")
_CONTRACTIONS = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"]
_RE_CONTRACTIONS = {s: re.compile(rf"\s{re.escape(s)}") for s in _CONTRACTIONS}


def final_spacing_cleanup(text: str) -> str:
    t = _RE_SPACE_PLUS.sub(" ", text).strip()
    t = _RE_SPACE_BEFORE_PUNCT_GENERAL.sub(r"\1", t)
    t = _RE_SPACE_BEFORE_PUNCT_END.sub(r"\1", t)
    for s in _CONTRACTIONS:
        t = _RE_CONTRACTIONS[s].sub(s, t)
    return _RE_SPACE_PLUS.sub(" ", t).strip()


def post_process_cleaned_text(text: str) -> str:
    """Remove unbalanced brackets and quotes; space around quotes and opening brackets."""
    if not text:
        return ""
    remove: set[int] = set()
    parens: list[int] = []
    for i, ch in enumerate(text):
        if ch == "(":
            parens.append(i)
        elif ch == ")":
            if parens:
                parens.pop()
            else:
                remove.add(i)
    remove.update(parens)
    quotes: list[int] = []
    for i, ch in enumerate(text):
        if ch == '"':
            if quotes:
                quotes.pop()
            else:
                quotes.append(i)
    remove.update(quotes)
    t = "".join(ch for i, ch in enumerate(text) if i not in remove)
    if not t:
        return ""
    out: list[str] = []
    inside = False
    before_open = {".", "?", "!", "।", "۔", "؟", "...", ";", ":"}
    no_space_after_close = {".", ",", "?", "!", ";", ":", ")", "]", "}", "۔", "؟", "،", "٬", "।"}
    for i, ch in enumerate(t):
        if ch == '"':
            if not inside:
                if out and out[-1] in before_open:
                    if out[-1] != " ":
                        out.append(" ")
                elif out and out[-1].isalnum():
                    out.append(" ")
                out.append(ch)
                inside = True
            else:
                out.append(ch)
                inside = False
                if i + 1 < len(t):
                    nxt = t[i + 1]
                    if not nxt.isspace() and nxt not in no_space_after_close and nxt not in ["(", "[", "{", '"']:
                        out.append(" ")
        elif ch == "(":
            if out and out[-1] != " ":
                out.append(" ")
            out.append(ch)
        elif ch == " " and out and out[-1] == "(":
            pass
        else:
            out.append(ch)
    return "".join(out)


def main() -> int:
    """python -m telugu_asr.edge.punct --model-dir D --test-set T.jsonl --field asr --out O.jsonl"""
    import argparse
    import time

    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--precision", choices=["fp32", "int8"], default="int8")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--test-set", required=True)
    ap.add_argument("--field", default="asr")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    p = Punctuator(args.model_dir, args.precision, args.threads)
    rows = [json.loads(x) for x in Path(args.test_set).read_text(encoding="utf-8").splitlines() if x.strip()]
    t0 = time.perf_counter()
    out = [{"id": r["id"], "text": p.punctuate(str(r[args.field]))} for r in rows]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    print(f"{len(rows)} texts, {args.precision}, {time.perf_counter() - t0:.1f} s -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
