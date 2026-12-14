"""IN22 test sets for the punctuation follow-up, version 2 (configs/punctuation.yaml, rules V0-V3).

IN22-Gen (1,024 sentences) and IN22-Conv (1,503) are n-way parallel: the Telugu sentence is the source, the English
and Hindi sentences are the references. Both are gated on the Hugging Face Hub (ai4bharat/IN22-Gen, IN22-Conv), so
the files are written outside git (runs/ is ignored)::

    python tools/in22_prepare.py --out runs/punctuation/in22 --exclude-out D:/Yash/data/punctuation/in22_te.txt

writes ``in22_te_{en,hi}.jsonl`` in the schema of the FLEURS test sets (``id``, ``src``, ``src_plain``, ``ref``,
``cluster``; ``cluster`` = ``id``, one row per sentence) plus ``benchmark`` (gen or conv), and the Telugu
sentences, one per line, for ``tools/punct_train.py prepare --exclude``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from telugu_asr.text.normalize import normalize_for_scoring  # noqa: E402

SETS = {"gen": "ai4bharat/IN22-Gen", "conv": "ai4bharat/IN22-Conv"}
REF = {"en": "eng_Latn", "hi": "hin_Deva"}
PARQUET = "data/train-00000-of-00001.parquet"


def load(repo: str) -> list[dict[str, str]]:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    df = pd.read_parquet(hf_hub_download(repo, PARQUET, repo_type="dataset"))
    return df[["tel_Telu", *REF.values()]].to_dict("records")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude-out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    for bench, repo in SETS.items():
        for i, r in enumerate(load(repo)):
            src = str(r["tel_Telu"]).strip()
            rid = f"in22{bench}_{i:04d}"
            rows.append({"id": rid, "benchmark": bench, "src": src, "src_plain": normalize_for_scoring(src),
                         **{t: str(r[c]).strip() for t, c in REF.items()}})  # fmt: skip
    empty = [r["id"] for r in rows if not r["src"] or not r["src_plain"] or not r["en"] or not r["hi"]]
    rows = [r for r in rows if r["id"] not in empty]
    for t in REF:
        with (out / f"in22_te_{t}.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                row = {"id": r["id"], "src": r["src"], "src_plain": r["src_plain"], "ref": r[t], "cluster": r["id"],
                       "benchmark": r["benchmark"]}  # fmt: skip
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    ex = Path(args.exclude_out)
    ex.parent.mkdir(parents=True, exist_ok=True)
    ex.write_text("\n".join(r["src"] for r in rows) + "\n", encoding="utf-8", newline="\n")
    n = {b: sum(r["benchmark"] == b for r in rows) for b in SETS}
    print(f"{len(rows)} sentences {n}, {len(empty)} dropped as empty {empty[:5]} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
