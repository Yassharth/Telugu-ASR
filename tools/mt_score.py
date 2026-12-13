"""chrF++ / BLEU for the translation stage, with the pre-registered bootstrap (configs/translation.yaml).

FLEURS test sets (tools/fleurs_prepare.py) carry ``cluster`` = the FLORES sentence id: several speakers read each
sentence and share its reference, so draws resample sentences, not clips. 2,000 draws, 95%, seed 13.

    python tools/mt_score.py score  --test-set data/translation/fleurs_te_dev_en.jsonl --hyps H.jsonl --out S.json
    python tools/mt_score.py paired --test-set data/translation/fleurs_te_dev_en.jsonl --a A.jsonl --b B.jsonl \
        --out runs/translation/dev/paired_int8_en.json        # delta = B - A
    python tools/mt_score.py wer --manifest data/translation/fleurs_te_dev.jsonl --system release=R.jsonl \
        --system zeroshot=Z.jsonl --pair release,zeroshot --out runs/translation/dev/asr_wer.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from telugu_asr.eval.mt_eval import MTItem, evaluate, paired, read_translations  # noqa: E402

N_BOOT, CI, SEED = 2000, 0.95, 13


def load_items(path: str | Path) -> list[MTItem]:
    rows = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    return [MTItem(str(r["id"]), str(r["src"]), str(r["ref"]), "all", str(r["cluster"])) for r in rows]


def asr_wer(manifest: str | Path, systems: dict[str, str], pairs: list[tuple[str, str]]) -> dict[str, Any]:
    """Pooled WER/CER (normalize_for_scoring) per system on a FLEURS manifest, sentence-cluster bootstrap CIs, and
    paired differences a - b drawn on the same sentences."""
    import numpy as np

    from telugu_asr.eval.metrics import char_counts, word_counts

    rows = [json.loads(x) for x in Path(manifest).read_text(encoding="utf-8").splitlines() if x.strip()]
    clusters = sorted({r["sentence_id"] for r in rows})
    index = {c: i for i, c in enumerate(clusters)}
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(clusters), size=(N_BOOT, len(clusters)))
    out: dict[str, Any] = {"manifest": str(manifest), "clips": len(rows), "sentences": len(clusters), "n_boot": N_BOOT}
    per: dict[str, dict[str, np.ndarray]] = {}
    for name, path in systems.items():
        hyps = read_translations(path)
        missing = sum(1 for r in rows if r["id"] not in hyps)
        res: dict[str, Any] = {"file": path, "missing": missing}
        per[name] = {}
        for metric, fn in (("wer", word_counts), ("cer", char_counts)):
            err = np.zeros(len(clusters))
            ref = np.zeros(len(clusters))
            for r in rows:
                c = fn(r["text"], hyps.get(r["id"], ""))
                err[index[r["sentence_id"]]] += c.errors
                ref[index[r["sentence_id"]]] += c.ref_len
            boots = 100.0 * err[draws].sum(1) / ref[draws].sum(1)
            lo, hi = np.quantile(boots, [(1 - CI) / 2, 1 - (1 - CI) / 2]).tolist()
            res[metric] = 100.0 * err.sum() / ref.sum()
            res[f"{metric}_ci"] = [lo, hi]
            per[name][metric] = boots
        out[name] = res
    for a, b in pairs:
        d = per[a]["wer"] - per[b]["wer"]
        lo, hi = np.quantile(d, [(1 - CI) / 2, 1 - (1 - CI) / 2]).tolist()
        out[f"{a}_minus_{b}"] = {"wer": out[a]["wer"] - out[b]["wer"], "ci_low": lo, "ci_high": hi}
    return out


def _check(items: list[MTItem], hyps: dict[str, str], name: str) -> None:
    missing = [it.id for it in items if it.id not in hyps]
    if missing:
        raise SystemExit(f"{name}: no hypothesis for {len(missing)} test items (first: {missing[0]})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--test-set", required=True)
    s.add_argument("--hyps", required=True)
    s.add_argument("--out", required=True)
    p = sub.add_parser("paired")
    p.add_argument("--test-set", required=True)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--metric", default="chrf", choices=["chrf", "bleu"])
    p.add_argument("--out", required=True)
    c = sub.add_parser("consistency", help="RESPIN view: MT(edge ASR) vs MT(gold transcript), per dialect")
    c.add_argument("--manifest", required=True, help="RESPIN slice manifest (id, text, dialect, speaker)")
    c.add_argument("--pseudo-ref", required=True, help="MT reference of the gold transcripts ({id, hyp})")
    c.add_argument("--hyps", required=True, help="edge output ({id, <field>})")
    c.add_argument("--field", default="hyp")
    c.add_argument("--out", required=True)
    w = sub.add_parser("wer", help="ASR WER/CER on a FLEURS manifest (rule T6 and the report)")
    w.add_argument("--manifest", required=True)
    w.add_argument("--system", action="append", required=True, help="NAME=hyps.jsonl")
    w.add_argument("--pair", action="append", default=[], help="A,B: paired WER difference A - B")
    w.add_argument("--out", required=True)
    args = ap.parse_args()

    rep: dict[str, Any]
    if args.cmd == "consistency":
        rows = [json.loads(x) for x in Path(args.manifest).read_text(encoding="utf-8").splitlines() if x.strip()]
        pseudo = read_translations(args.pseudo_ref)
        edge = {}
        for x in Path(args.hyps).read_text(encoding="utf-8").splitlines():
            if x.strip():
                r = json.loads(x)
                edge[str(r["id"])] = str(r.get(args.field) or "")
        items = [MTItem(r["id"], r["text"], pseudo[r["id"]], r["dialect"], r["speaker"]) for r in rows]
        _check(items, edge, args.hyps)
        rep = {"manifest": args.manifest, "pseudo_ref": args.pseudo_ref, "hyps": args.hyps, "field": args.field,
               **evaluate(items, edge, N_BOOT, CI, SEED)}  # fmt: skip
        o = rep["overall"]["chrf"]
        groups = "  ".join(f"{g} {v['chrf']['score']:.1f}" for g, v in rep["groups"].items())
        print(f"consistency chrF++ {o['score']:.2f} [{o['ci_low']:.2f}, {o['ci_high']:.2f}]  {groups}")
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return 0
    if args.cmd == "wer":
        systems = dict(s.split("=", 1) for s in args.system)
        rep = asr_wer(args.manifest, systems, [tuple(p.split(",", 1)) for p in args.pair])  # type: ignore[misc]
        for name in systems:
            r = rep[name]
            print(f"{name:12s} WER {r['wer']:.2f} [{r['wer_ci'][0]:.2f}, {r['wer_ci'][1]:.2f}]  CER {r['cer']:.2f}"
                  f"  missing {r['missing']}")  # fmt: skip
        for p in args.pair:
            a, b = p.split(",", 1)
            d = rep[f"{a}_minus_{b}"]
            print(f"{a} - {b}: {d['wer']:+.2f} [{d['ci_low']:+.2f}, {d['ci_high']:+.2f}]")
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return 0
    items = load_items(args.test_set)
    if args.cmd == "score":
        hyps = read_translations(args.hyps)
        _check(items, hyps, args.hyps)
        rep = {"test_set": args.test_set, "hyps": args.hyps, **evaluate(items, hyps, N_BOOT, CI, SEED)}
        o = rep["overall"]
        print(f"chrF++ {o['chrf']['score']:.2f} [{o['chrf']['ci_low']:.2f}, {o['chrf']['ci_high']:.2f}]  "
              f"BLEU {o['bleu']['score']:.2f}  ({rep['n']} clips)")  # fmt: skip
    else:
        a, b = read_translations(args.a), read_translations(args.b)
        _check(items, a, args.a)
        _check(items, b, args.b)
        rep = {"test_set": args.test_set, "a_file": args.a, "b_file": args.b,
               **paired(items, a, b, N_BOOT, CI, SEED, args.metric)}  # fmt: skip
        g = rep["groups"]["ALL"]
        print(f"{args.metric}: a {g['a']:.2f}  b {g['b']:.2f}  delta {g['delta']:+.2f} "
              f"[{g['ci_low']:+.2f}, {g['ci_high']:+.2f}]  ({rep['n']} clips)")  # fmt: skip
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
