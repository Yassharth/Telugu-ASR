"""Summarise the translation stage on one split: every system's chrF++/BLEU, the decomposition, ASR WER.

    python tools/translation_report.py --split dev      # -> runs/translation/dev/summary.json (+ printed table)

Systems (docs/TRANSLATION.md#systems-compared), from runs/translation/<split>/:

    gold-punct  gold-punct_<t>.jsonl     MT ref on the punctuated transcript
    gold-plain  gold-plain_<t>.jsonl     MT ref on the transcript as a perfect ASR would write it
    asr-full    asr-full_<t>.jsonl       MT ref on the off-the-shelf RNNT transcript
    asr-edge    asr-edge_<t>.jsonl       MT ref on the edge ASR transcript
    edge        edge_<t>.jsonl           the shipped pipeline
    whisper     whisper_en.jsonl         Whisper-small translate (te->en only)

The decomposition is a chain of paired comparisons (same sentence draws for both sides), each step's delta = later
system - earlier system.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mt_score import CI, N_BOOT, SEED, load_items  # noqa: E402

from telugu_asr.eval.mt_eval import evaluate, paired, read_translations  # noqa: E402

SYSTEMS = ("gold-punct", "gold-plain", "asr-full", "asr-edge", "edge", "whisper")
CHAIN = (
    ("punctuation", "gold-punct", "gold-plain"),
    ("ASR errors (full-size RNNT)", "gold-plain", "asr-full"),
    ("edge ASR instead of full-size", "asr-full", "asr-edge"),
    ("edge MT instead of the reference MT", "asr-edge", "edge"),
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    args = ap.parse_args()
    d = REPO / "runs" / "translation" / args.split
    out: dict[str, Any] = {"split": args.split, "n_boot": N_BOOT, "ci": CI, "seed": SEED, "targets": {}}
    for tgt in ("en", "hi"):
        items = load_items(REPO / "data" / "translation" / f"fleurs_te_{args.split}_{tgt}.jsonl")
        hyps = {s: read_translations(d / f"{s}_{tgt}.jsonl") for s in SYSTEMS if (d / f"{s}_{tgt}.jsonl").exists()}
        res: dict[str, Any] = {"clips": len(items), "sentences": len({it.speaker for it in items}), "systems": {}}
        for s, h in hyps.items():
            missing = sum(1 for it in items if it.id not in h)
            if missing:
                raise SystemExit(f"{d / f'{s}_{tgt}.jsonl'}: {missing} test items have no hypothesis")
            rep = evaluate(items, h, N_BOOT, CI, SEED)
            res["systems"][s] = {m: rep["overall"][m] for m in ("chrf", "bleu")}
        res["decomposition"] = []
        for label, a, b in CHAIN:
            if a in hyps and b in hyps:
                p = paired(items, hyps[a], hyps[b], N_BOOT, CI, SEED)["groups"]["ALL"]
                res["decomposition"].append({"step": label, "from": a, "to": b, **p})
        out["targets"][tgt] = res
    wer = d / "asr_wer.json"
    if wer.exists():
        out["asr_wer"] = json.loads(wer.read_text(encoding="utf-8"))
    (d / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for tgt, res in out["targets"].items():
        print(f"\nte->{tgt} ({args.split}, {res['clips']} clips, {res['sentences']} sentences)")
        print("| system | chrF++ (95% CI) | BLEU |\n|---|---|---|")
        for s, v in res["systems"].items():
            c = v["chrf"]
            print(f"| {s} | {c['score']:.2f} ({c['ci_low']:.2f}-{c['ci_high']:.2f}) | {v['bleu']['score']:.2f} |")
        for st in res["decomposition"]:
            print(f"  {st['step']:38s} {st['delta']:+6.2f} ({st['ci_low']:+.2f} ... {st['ci_high']:+.2f})")
    print(f"\n-> {d / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
