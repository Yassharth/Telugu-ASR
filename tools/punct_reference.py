"""Reference punctuation restoration for the punctuation follow-up (configs/punctuation.yaml, docs/PUNCTUATION.md).

ai4bharat/Cadence-Fast run the way its package (cadence-punctuation 1.1.0) runs it: the tokenizer call of
``_process_batch_with_indices``, argmax per token, ``_reconstruct_single_text``, ``post_process_cleaned_text`` and
``_final_spacing_cleanup``. One sentence at a time (no padding), fp32. The attention mode is set explicitly:

* ``bidirectional``: every layer gets an all-zero additive mask, what the model code intends (it overrides
  ``_update_causal_mask``, which transformers >= 4.53 no longer calls for Gemma 3);
* ``causal``: the plain 2-D mask, so transformers builds its causal masks: what the package does today.

Runs in WSL ``~/punct-env`` (torch 2.6.0, transformers 4.57.1) with ``PYTHONPATH=src``::

    python tools/punct_reference.py probe
    python tools/punct_reference.py attention --calib runs/punctuation/calib/train_sentences.jsonl \
        --out runs/punctuation/calib/attention.json                          # rule U0
    python tools/punct_reference.py restore --test-set T.jsonl --field src_plain --out O.jsonl  # mode from U0
    python tools/punct_reference.py stop --test-set T.jsonl --field asr --out O.jsonl            # the full stop

``restore`` and ``stop`` write ``{"id", "text"}``: ``text`` is the punctuated Telugu, ready for
``tools/mt_reference.py translate --field text`` or ``python -m telugu_asr.edge.mt --field text``.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from telugu_asr.text.normalize import normalize_for_mt  # noqa: E402

MODEL = "ai4bharat/Cadence-Fast"
MAX_LENGTH = 300  # the package default (PunctuationModel max_length)
MARKS = (".", ",", "?")  # U0 scores these
_PUNCT = re.compile(r"[\.\,\?\!\;\:\"\'\(\)\[\]\{\}\-–—‘’“”।॥…]")  # normalize.py's _SCORING_PUNCT_RE
_TOKEN = re.compile(r"[^\s\.\,\?\!\;\:\"\'\(\)\[\]\{\}\-–—‘’“”।॥…]+|[\.\,\?\!\;\:\"\'\(\)\[\]\{\}\-–—‘’“”।॥…]")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------ the full stop (no model)
def full_stop(text: str) -> str:
    """The `stop` option: append "." unless the text is empty or already ends in punctuation."""
    t = text.rstrip()
    if not t or _PUNCT.fullmatch(t[-1]):
        return t
    return t + "."


# ------------------------------------------------------------------ word-level labels for U0
def word_labels(text: str) -> tuple[list[str], list[str]]:
    """Words (punctuation removed, Latin lower-cased, as normalize_for_scoring) and, for each, the first of . , ?
    in the punctuation that follows it before the next word, else 'O'."""
    words: list[str] = []
    labels: list[str] = []
    for tok in _TOKEN.findall(normalize_for_mt(text, strip_zero_width=True)):
        if _PUNCT.fullmatch(tok):
            if words and labels[-1] == "O" and tok in MARKS:
                labels[-1] = tok
        else:
            words.append(tok.lower())
            labels.append("O")
    return words, labels


def label_counts(gold_text: str, pred_text: str) -> dict[str, dict[str, int]]:
    """Per-mark true positives, false positives and false negatives, after aligning the two word sequences."""
    gw, gl = word_labels(gold_text)
    pw, pl = word_labels(pred_text)
    counts = {m: {"tp": 0, "fp": 0, "fn": 0} for m in MARKS}
    matched_g: dict[int, int] = {}
    for blk in difflib.SequenceMatcher(a=gw, b=pw, autojunk=False).get_matching_blocks():
        for k in range(blk.size):
            matched_g[blk.a + k] = blk.b + k
    matched_p = set(matched_g.values())
    for i, g in enumerate(gl):
        p = pl[matched_g[i]] if i in matched_g else "O"
        if g != "O" and p == g:
            counts[g]["tp"] += 1
            continue
        if g != "O":
            counts[g]["fn"] += 1
        if p != "O":
            counts[p]["fp"] += 1
    for j, p in enumerate(pl):  # predicted words with no gold partner (a mark inside a word splits it)
        if j not in matched_p and p != "O":
            counts[p]["fp"] += 1
    return counts


def f1_summary(all_counts: list[dict[str, dict[str, int]]]) -> dict[str, Any]:
    tot = {m: {k: sum(c[m][k] for c in all_counts) for k in ("tp", "fp", "fn")} for m in MARKS}

    def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}

    micro = prf(*(sum(tot[m][k] for m in MARKS) for k in ("tp", "fp", "fn")))
    return {**micro, "per_mark": {m: {**tot[m], **prf(**tot[m])} for m in MARKS}}


# ------------------------------------------------------------------ the model
class Cadence:
    """The package's PunctuationModel, with the attention mode under our control."""

    def __init__(self, device: str, checkpoint: str | None = None) -> None:
        import torch
        from cadence.punctuation_model import PunctuationModel

        self.torch = torch
        self.pm = PunctuationModel(
            model="Cadence-Fast", cpu=device == "cpu", d_type="float32", attn_implementation="eager",
            sliding_window=False, max_length=MAX_LENGTH,
        )  # fmt: skip
        self.device = self.pm.device
        if checkpoint:  # a fine-tuned model (tools/punct_train.py): same tokenizer, labels and decoding
            from transformers import AutoModel

            self.pm.model = AutoModel.from_pretrained(
                checkpoint, trust_remote_code=True, dtype=torch.float32, attn_implementation="eager"
            ).to(self.device).eval()  # fmt: skip

    def logits(self, text: str, mode: str) -> tuple[list[int], Any]:
        torch = self.torch
        enc = self.pm.tokenizer([text], return_tensors="pt", padding="longest", truncation=True, max_length=MAX_LENGTH)
        ids = enc["input_ids"].to(self.device)
        if mode == "bidirectional":
            zero = torch.zeros((1, 1, ids.shape[1], ids.shape[1]), dtype=torch.float32, device=self.device)
            mask: Any = {"full_attention": zero, "sliding_attention": zero}
        elif mode == "causal":
            mask = enc["attention_mask"].to(self.device)
        else:
            raise ValueError(mode)
        with torch.no_grad():
            out = self.pm.model(input_ids=ids, attention_mask=mask)
        return ids[0].tolist(), out.logits[0].float().cpu()

    def punctuate(self, text: str, mode: str) -> str:
        from cadence.utils import _final_spacing_cleanup, post_process_cleaned_text

        if not text.strip():
            return text
        ids, logits = self.logits(text, mode)
        preds = logits.argmax(-1).tolist()
        raw = self.pm._reconstruct_single_text(ids, preds)
        return _final_spacing_cleanup(post_process_cleaned_text(raw))


def snapshot_revision() -> str:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MODEL, local_files_only=True)).name


def versions() -> dict[str, str]:
    import importlib.metadata as md

    return {p: md.version(p) for p in ("torch", "transformers", "tokenizers", "cadence-punctuation")}


# ------------------------------------------------------------------ commands
def cmd_probe(args: argparse.Namespace) -> int:
    """What the plain 2-D path does: does an earlier token's output change when a later token changes?"""
    m = Cadence(args.device)
    a = "నేను ఈ రోజు బజారుకు వెళ్ళాను అక్కడ చాలా మంది ఉన్నారు"
    b = "నేను ఈ రోజు బజారుకు వెళ్ళాను అక్కడ చాలా మంది లేరు"
    out: dict[str, Any] = {"revision": snapshot_revision(), "versions": versions()}
    for mode in ("causal", "bidirectional"):
        ia, la = m.logits(a, mode)
        ib, lb = m.logits(b, mode)
        first_diff = next(i for i, (x, y) in enumerate(zip(ia, ib, strict=False)) if x != y)
        prefix_change = float((la[:first_diff] - lb[:first_diff]).abs().max())
        out[mode] = {"first_differing_token": first_diff, "max_logit_change_before_it": prefix_change,
                     "sees_later_tokens": prefix_change > 1e-4, "text": m.punctuate(a, mode)}  # fmt: skip
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def cmd_attention(args: argparse.Namespace) -> int:
    rows = read_jsonl(args.calib)
    m = Cadence(args.device)
    res: dict[str, Any] = {"calib": args.calib, "n": len(rows), "model": MODEL, "revision": snapshot_revision(),
                           "versions": versions(), "marks": list(MARKS)}  # fmt: skip
    for mode in ("bidirectional", "causal"):
        t0 = time.perf_counter()
        counts = [label_counts(r["raw"], m.punctuate(r["plain"], mode)) for r in rows]
        res[mode] = {**f1_summary(counts), "seconds": round(time.perf_counter() - t0, 1)}
    res["chosen"] = max(("bidirectional", "causal"), key=lambda k: res[k]["f1"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"bidirectional F1 {res['bidirectional']['f1']:.4f} · causal F1 {res['causal']['f1']:.4f} -> {res['chosen']}")
    return 0


def cmd_restore(args: argparse.Namespace) -> int:
    mode = args.mode or json.loads(Path(args.attention).read_text(encoding="utf-8"))["chosen"]
    rows = read_jsonl(args.test_set)
    m = Cadence(args.device, args.checkpoint)
    t0 = time.perf_counter()
    out = [{"id": r["id"], "text": m.punctuate(str(r[args.field]), mode)} for r in rows]
    write_jsonl(args.out, out)
    meta = {"model": MODEL, "revision": snapshot_revision(), "checkpoint": args.checkpoint, "mode": mode,
            "dtype": "float32", "device": str(m.device), "test_set": args.test_set, "field": args.field,
            "n": len(rows), "seconds": round(time.perf_counter() - t0, 1), "versions": versions()}  # fmt: skip
    Path(args.out).with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} texts, {mode}, {meta['seconds']} s -> {args.out}")
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    rows = read_jsonl(args.test_set)
    write_jsonl(args.out, [{"id": r["id"], "text": full_stop(str(r[args.field]))} for r in rows])
    print(f"{len(rows)} texts -> {args.out}")
    return 0


def oracle(text: str) -> str | None:
    """The plain words (as gold-plain) with the human . , ? put back after the words that carry them; None if the
    words do not line up with normalize_for_scoring's."""
    from telugu_asr.text.normalize import normalize_for_scoring

    words, labels = word_labels(text)
    if words != normalize_for_scoring(text).split():
        return None
    return " ".join(w + ("" if lab == "O" else lab) for w, lab in zip(words, labels, strict=True))


def cmd_oracle(args: argparse.Namespace) -> int:
    """Report-only ceiling for three marks: the human . , ? on the plain words (the plain text where they do not
    line up, counted in the output)."""
    rows = read_jsonl(args.test_set)
    out, unaligned = [], 0
    for r in rows:
        o = oracle(str(r["src"]))
        unaligned += o is None
        out.append({"id": r["id"], "text": o if o is not None else str(r["src_plain"])})
    write_jsonl(args.out, out)
    print(f"{len(rows)} texts, {unaligned} left plain (words did not line up) -> {args.out}")
    return 0


def cmd_f1(args: argparse.Namespace) -> int:
    """Word-level punctuation F1 over . , ? (U0's measure) of restored texts against the test set's ``src``."""
    gold = {r["id"]: str(r["src"]) for r in read_jsonl(args.test_set)}
    res: dict[str, Any] = {"test_set": args.test_set, "marks": list(MARKS)}
    for spec in args.system:
        name, path = spec.split("=", 1)
        pred = {r["id"]: r["text"] for r in read_jsonl(path)}
        res[name] = f1_summary([label_counts(gold[i], pred[i]) for i in gold])
        print(f"{name}: micro-F1 {res[name]['f1']:.4f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe", help="does the plain mask path see later tokens?")
    a = sub.add_parser("attention", help="rule U0 on FLEURS train text")
    a.add_argument("--calib", required=True)
    a.add_argument("--out", required=True)
    r = sub.add_parser("restore", help="punctuate a JSONL field with the reference")
    r.add_argument("--test-set", required=True)
    r.add_argument("--field", required=True)
    r.add_argument("--mode", choices=["bidirectional", "causal"], help="default: U0's choice")
    r.add_argument("--attention", default=str(REPO / "runs" / "punctuation" / "calib" / "attention.json"))
    r.add_argument("--checkpoint", help="a fine-tuned checkpoint directory (tools/punct_train.py); default: the base")
    r.add_argument("--out", required=True)
    s = sub.add_parser("stop", help="the full-stop option")
    s.add_argument("--test-set", required=True)
    s.add_argument("--field", required=True)
    s.add_argument("--out", required=True)
    o = sub.add_parser("oracle", help="the human . , ? on the plain words (report only)")
    o.add_argument("--test-set", required=True)
    o.add_argument("--out", required=True)
    f = sub.add_parser("f1", help="word-level punctuation F1 of restored texts against the test set's src")
    f.add_argument("--test-set", required=True)
    f.add_argument("--system", action="append", required=True, help="NAME=restored.jsonl")
    f.add_argument("--out", required=True)
    for x in (p, a, r):
        x.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()
    cmds = {"probe": cmd_probe, "attention": cmd_attention, "restore": cmd_restore, "stop": cmd_stop,
            "oracle": cmd_oracle, "f1": cmd_f1}  # fmt: skip
    return cmds[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
