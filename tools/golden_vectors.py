"""Golden vectors for the Kotlin text processing and BPE (rule T1k; docs/TRANSLATION.md#devices-and-the-android-app).

    python tools/golden_vectors.py      # -> android/core/src/test/resources/golden/{prep,post}.jsonl.gz

``prep``: every parity-corpus sentence with both target tags: the input, the preprocessed model text, its
SentencePiece pieces, the source ids and the placeholder map, all from the Python edge code (``edge.textproc``),
which is itself checked against the official reference by rule T1.
``post``: the reference's own dev outputs (rule T2's data): source text, target, output ids and final text.

The Kotlin unit tests (plain JVM, no phone) must reproduce every vector; ``kotlin.json`` records the result.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from telugu_asr.edge import textproc  # noqa: E402

OUT = REPO / "android" / "core" / "src" / "test" / "resources" / "golden"
MODELS = REPO / "models" / "edge"


def main() -> int:
    import sentencepiece as spm

    OUT.mkdir(parents=True, exist_ok=True)
    corpus = [x for x in (REPO / "data/translation/parity_corpus.txt").read_text(encoding="utf-8").splitlines() if x]
    n_prep = n_post = 0
    with gzip.open(OUT / "prep.jsonl.gz", "wt", encoding="utf-8", newline="\n") as fh:
        for tgt in textproc.TGT_TAGS:
            d = MODELS / f"indictrans2-dist-te-{tgt}"
            sp = spm.SentencePieceProcessor(model_file=str(d / "model.SRC"))
            vocab = json.loads((d / "dict.SRC.json").read_text(encoding="utf-8"))
            for s in corpus:
                p = textproc.preprocess(s, tgt)
                body = p.text.split(" ", 2)[2]
                row = {"tgt": tgt, "input": s, "text": p.text, "pieces": sp.encode(body, out_type=str),
                       "ids": textproc.encode(p.text, sp, vocab), "placeholders": p.placeholders}  # fmt: skip
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_prep += 1
    with gzip.open(OUT / "post.jsonl.gz", "wt", encoding="utf-8", newline="\n") as fh:
        for tgt in textproc.TGT_TAGS:
            for run in ("gold-punct", "gold-plain"):
                path = REPO / "runs" / "translation" / "dev" / f"{run}_{tgt}.jsonl"
                meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
                src = {
                    r["id"]: str(r[meta["field"]])
                    for r in map(json.loads, Path(meta["test_set"]).read_text(encoding="utf-8").splitlines())
                }
                for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
                    if not src[r["id"]].strip():
                        continue
                    row = {"tgt": tgt, "input": src[r["id"]], "out_ids": r["out_ids"], "final": r["hyp"]}
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n_post += 1
    print(f"{n_prep} preprocessing and {n_post} postprocessing vectors -> {OUT}")
    for f in sorted(OUT.iterdir()):
        print(f"  {f.name}: {f.stat().st_size / 1e3:.0f} kB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
