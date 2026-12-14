"""Fine-tune Cadence-Fast for Telugu punctuation before translation (configs/punctuation.yaml, version 2).

Two steps, both in WSL ``~/punct-env`` with ``PYTHONPATH=src``::

    python tools/punct_train.py prepare --source NAME=PATH[:COLUMN] ... --exclude FILE ... --out DIR
    python tools/punct_train.py train --data DIR --out CHECKPOINT

``prepare`` reads punctuated Telugu sentences (TSV column or plain text, one per line), drops any whose plain form
(normalize_for_scoring, as gold-plain and the ASR write it) matches an excluded sentence (FLEURS te in every split,
the evaluation set), de-duplicates, shuffles with seed 13 and holds out 2% (500-2,000 sentences) for checkpoint
selection. Each example is the plain words and, per word, the first of . , ? in the punctuation that follows it
(tools/punct_reference.word_labels, the same labels rule U0 scores).

``train`` fine-tunes with bidirectional attention (an explicit all-zero mask, padding masked), the word's label on
its last token and O elsewhere, the embeddings frozen, and keeps the checkpoint with the best held-out micro-F1
over . , ? on word-final tokens (rule V0).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))

from punct_reference import MARKS, MODEL, word_labels  # noqa: E402

from telugu_asr.text.normalize import normalize_for_scoring  # noqa: E402

SEED = 13
_TELUGU = re.compile(r"[ఀ-౿]")
_LETTER = re.compile(r"[^\W\d_]")

# configs/punctuation.yaml, version 2: the recipe, fixed before training.
RECIPE: dict[str, Any] = {
    "min_words": 3,
    "max_words": 80,
    "min_telugu_share": 0.5,
    "require_mark": True,  # drop sentences with no . , ? at all: headings and fragments, not unpunctuated speech
    "holdout_frac": 0.02,
    "holdout_min": 500,
    "holdout_max": 2000,
    "concat_prob": 0.3,  # join the next 1-2 sentences into one example: sentence breaks inside a segment
    "lr": 2e-5,
    "weight_decay": 0.01,
    "warmup_frac": 0.05,
    "epochs": 2,
    "batch_size": 32,
    "max_tokens": 128,
    "eval_every": 500,
    "freeze_embeddings": True,
}


# ------------------------------------------------------------------ data
def read_source(spec: str) -> tuple[str, list[str], int]:
    """NAME=PATH[:COLUMN]: a TSV column (0-based) or, without COLUMN, one sentence per line. For a TSV only rows
    with the header's number of fields are read (a text with a line break splits its row); returns the number of
    other rows too."""
    name, rest = spec.split("=", 1)
    path, col = rest, None
    m = re.fullmatch(r"(.+):(\d+)", rest)
    if m and not Path(rest).exists():
        path, col = m.group(1), int(m.group(2))
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if col is None:
        return name, [t.strip() for t in lines if t.strip()], 0
    width = len(lines[0].split("\t"))
    rows = [ln.split("\t") for ln in lines[1:]]
    good = [r[col].strip() for r in rows if len(r) == width]
    return name, [t for t in good if t], len(rows) - len(good)


def keep(text: str) -> bool:
    letters = _LETTER.findall(text)
    if not letters or len(_TELUGU.findall(text)) / len(letters) < RECIPE["min_telugu_share"]:
        return False
    n = len(normalize_for_scoring(text).split())
    return RECIPE["min_words"] <= n <= RECIPE["max_words"]


def example(text: str, source: str) -> dict[str, Any] | None:
    words, labels = word_labels(text)
    if words != normalize_for_scoring(text).split():
        return None  # cannot place the labels on the gold-plain words
    return {"text": text, "words": words, "labels": labels, "source": source}


def cmd_prepare(args: argparse.Namespace) -> int:
    excluded = set()
    for path in args.exclude:
        for ln in Path(path).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                excluded.add(normalize_for_scoring(ln))
    stats: dict[str, Any] = {"recipe": RECIPE, "excluded_sentences": len(excluded), "sources": {}}
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for spec in args.source:
        name, texts, malformed = read_source(spec)
        s = {
            "malformed_rows": malformed,
            "read": len(texts),
            "filtered": 0,
            "excluded": 0,
            "duplicate": 0,
            "unaligned": 0,
            "no_mark": 0,
            "kept": 0,
        }
        for t in texts:
            if not keep(t):
                s["filtered"] += 1
                continue
            plain = normalize_for_scoring(t)
            if plain in excluded:
                s["excluded"] += 1
                continue
            if plain in seen:
                s["duplicate"] += 1
                continue
            ex = example(t, name)
            if ex is None:
                s["unaligned"] += 1
                continue
            if RECIPE["require_mark"] and all(lab == "O" for lab in ex["labels"]):
                s["no_mark"] += 1
                continue
            seen.add(plain)
            rows.append(ex)
            s["kept"] += 1
        stats["sources"][name] = s
    random.Random(SEED).shuffle(rows)
    n_hold = min(RECIPE["holdout_max"], max(RECIPE["holdout_min"], round(RECIPE["holdout_frac"] * len(rows))))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split, part in (("holdout", rows[:n_hold]), ("train", rows[n_hold:])):
        with (out / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
            for r in part:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        labels = [lab for r in part for lab in r["labels"]]
        stats[split] = {"sentences": len(part), "words": len(labels), **{m: labels.count(m) for m in MARKS}}
    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("sources", "train", "holdout")}, indent=2, ensure_ascii=False))
    return 0


# ------------------------------------------------------------------ token labels
def encode(
    tokenizer: Any, words: list[str], labels: list[str], label2id: dict[str, int]
) -> tuple[list[int], list[int]]:
    """Token ids of " ".join(words) (with BOS, as the package tokenizes) and a label per token: each word's label on
    the token that ends where the word ends, O elsewhere."""
    text = " ".join(words)
    enc = tokenizer(text, add_special_tokens=True, return_offsets_mapping=True, truncation=False)
    ends: dict[int, str] = {}
    pos = 0
    for w, lab in zip(words, labels, strict=True):
        pos = text.index(w, pos) + len(w)
        ends[pos] = lab
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    tags = [label2id["O"]] * len(ids)
    for i, (a, b) in enumerate(offs):
        if b > a and b in ends:
            tags[i] = label2id[ends[b]]
    return ids, tags


def make_examples(rows: list[dict[str, Any]], rng: random.Random, concat: bool) -> list[tuple[list[str], list[str]]]:
    out = []
    i = 0
    while i < len(rows):
        k = 1
        if concat and rng.random() < RECIPE["concat_prob"]:
            k = rng.choice((2, 3))
        part = rows[i : i + k]
        out.append(([w for r in part for w in r["words"]], [lab for r in part for lab in r["labels"]]))
        i += k
    return out


# ------------------------------------------------------------------ training
def cmd_train(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(SEED)
    data = Path(args.data)
    train_rows = [json.loads(x) for x in (data / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    hold_rows = [json.loads(x) for x in (data / "holdout.jsonl").read_text(encoding="utf-8").splitlines()]
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL, trust_remote_code=True, torch_dtype=torch.float32,
                                      attn_implementation="eager").cuda()  # fmt: skip
    label2id = {k: int(v) for k, v in model.config.label2id.items()}
    mark_ids = {label2id[m] for m in MARKS}
    if RECIPE["freeze_embeddings"]:
        model.get_input_embeddings().weight.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=RECIPE["lr"], weight_decay=RECIPE["weight_decay"])

    rng = random.Random(SEED)
    hold = [encode(tok, w, lab, label2id) for w, lab in make_examples(hold_rows, rng, concat=False)]
    epochs = []  # every epoch's examples up front, so the schedule knows the exact step count
    for _ in range(RECIPE["epochs"]):
        exs = [encode(tok, w, lab, label2id) for w, lab in make_examples(train_rows, rng, concat=True)]
        exs = [(x[: RECIPE["max_tokens"]], y[: RECIPE["max_tokens"]]) for x, y in exs]
        rng.shuffle(exs)
        epochs.append(exs)
    total = sum(math.ceil(len(e) / RECIPE["batch_size"]) for e in epochs)
    if args.max_steps:
        total = min(total, args.max_steps)
    warm = max(1, int(RECIPE["warmup_frac"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (total - s) / max(1, total - warm))
    )

    def batch_tensors(batch: list[tuple[list[int], list[int]]]) -> tuple[Any, ...]:
        n = max(len(ids) for ids, _ in batch)
        ids = torch.full((len(batch), n), tok.pad_token_id, dtype=torch.long)
        tags = torch.full((len(batch), n), -100, dtype=torch.long)
        real = torch.zeros((len(batch), n), dtype=torch.bool)
        for i, (x, y) in enumerate(batch):
            ids[i, : len(x)] = torch.tensor(x)
            tags[i, : len(y)] = torch.tensor(y)
            real[i, : len(x)] = True
        # bidirectional: every query sees every real key; padded keys masked
        mask = torch.zeros((len(batch), 1, n, n), dtype=torch.float32)
        mask.masked_fill_(~real[:, None, None, :], torch.finfo(torch.float32).min)
        return ids.cuda(), tags.cuda(), {"full_attention": mask.cuda(), "sliding_attention": mask.cuda()}

    mark_t = torch.tensor(sorted(mark_ids)).cuda()

    def evaluate() -> dict[str, Any]:
        """Micro-F1 over . , ? on the held-out tokens, fp32 as deployed. A mark predicted on a token that is not
        the end of a word counts as a false positive."""
        model.eval()
        tp = fp = fn = 0
        with torch.no_grad():
            for s in range(0, len(hold), 64):
                ids, gold, mask = batch_tensors(hold[s : s + 64])
                pred = model(input_ids=ids, attention_mask=mask, use_cache=False).logits.argmax(-1)
                p_mark = torch.isin(pred, mark_t) & (gold != -100)
                g_mark = torch.isin(gold, mark_t)
                hit = p_mark & g_mark & (pred == gold)
                tp += int(hit.sum())
                fp += int((p_mark & ~hit).sum())
                fn += int((g_mark & ~hit).sum())
        model.train()
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log: dict[str, Any] = {"recipe": RECIPE, "base": MODEL, "data": str(data), "steps": total,
                           "train_examples": [len(e) for e in epochs], "max_steps": args.max_steps,
                           "evals": []}  # fmt: skip
    base = evaluate()
    log["evals"].append({"step": 0, **base})
    best = base["f1"]
    print(f"step 0: held-out F1 {base['f1']:.4f} (the base model); {total} steps")
    step, t0, loss = 0, time.perf_counter(), None

    def checkpoint(epoch: int) -> None:
        nonlocal best
        ev = evaluate()
        log["evals"].append({"step": step, "epoch": epoch, "loss": float(loss), **ev})
        print(f"step {step}: loss {float(loss):.4f}, held-out F1 {ev['f1']:.4f}", flush=True)
        if ev["f1"] > best:
            best = ev["f1"]
            save(model, tok, out)
            log["best"] = {"step": step, **ev}

    model.train()
    for epoch, exs in enumerate(epochs):
        for s in range(0, len(exs), RECIPE["batch_size"]):
            if step >= total:
                break
            ids, tags, mask = batch_tensors(exs[s : s + RECIPE["batch_size"]])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
            loss = torch.nn.functional.cross_entropy(logits.float().view(-1, logits.shape[-1]), tags.view(-1),
                                                     ignore_index=-100)  # fmt: skip
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % RECIPE["eval_every"] == 0 or step == total:
                checkpoint(epoch)
    log["seconds"] = round(time.perf_counter() - t0, 1)
    log["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
    if "best" not in log:
        log["best"] = {"step": 0, **base, "note": "no step beat the base model; nothing saved"}
    (out / "train_log.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print(f"best held-out F1 {log['best']['f1']:.4f} at step {log['best']['step']}, {log['seconds']} s -> {out}")
    return 0


def save(model: Any, tok: Any, out: Path) -> None:
    """A loadable checkpoint: weights, config, tokenizer and the model's own code (trust_remote_code)."""
    from huggingface_hub import snapshot_download

    model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    snap = Path(snapshot_download(MODEL, local_files_only=True))
    shutil.copy2(snap / "modeling_gemma3_punctuation.py", out / "modeling_gemma3_punctuation.py")


def cmd_freeze(args: argparse.Namespace) -> int:
    """Copy the selected checkpoint to its permanent place and write the committed manifest: every file's sha256,
    the base revision, the recipe, the data counts and the selection result."""
    import hashlib

    from huggingface_hub import snapshot_download

    src, dest = Path(args.ckpt), Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    files = {}
    for f in sorted(p for p in src.iterdir() if p.is_file()):
        shutil.copy2(f, dest / f.name)
        h = hashlib.sha256()
        with (dest / f.name).open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        files[f.name] = {"sha256": h.hexdigest(), "bytes": (dest / f.name).stat().st_size}
    log = json.loads((src / "train_log.json").read_text(encoding="utf-8"))
    stats = json.loads((Path(args.data) / "stats.json").read_text(encoding="utf-8"))
    manifest = {
        "name": "cadence-ft",
        "rules": "configs/punctuation.yaml (version 2)",
        "base": {"id": MODEL, "revision": Path(snapshot_download(MODEL, local_files_only=True)).name},
        "recipe": log["recipe"],
        "data": {
            "train": stats["train"],
            "holdout": stats["holdout"],
            "sources": stats["sources"],
            "excluded_sentences": stats["excluded_sentences"],
        },  # fmt: skip
        "selection": {
            "base": log["evals"][0],
            "best": log["best"],
            "steps": log["steps"],
            "seconds": log["seconds"],
        },  # fmt: skip
        "location": str(dest),
        "files": files,
    }
    Path(args.manifest).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(files)} files -> {dest}; manifest {args.manifest}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--source", action="append", required=True, help="NAME=PATH[:COLUMN]")
    p.add_argument("--exclude", action="append", default=[], help="file of sentences to keep out (one per line)")
    p.add_argument("--out", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--max-steps", type=int, default=0, help="stop early (smoke tests only)")
    f = sub.add_parser("freeze")
    f.add_argument("--ckpt", required=True, help="the train --out directory")
    f.add_argument("--data", required=True, help="the prepare --out directory")
    f.add_argument("--dest", required=True, help="permanent location of the checkpoint")
    f.add_argument("--manifest", required=True, help="committed JSON with every file's sha256")
    args = ap.parse_args()
    return {"prepare": cmd_prepare, "train": cmd_train, "freeze": cmd_freeze}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
