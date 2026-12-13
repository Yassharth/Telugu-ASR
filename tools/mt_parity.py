"""Exactness checks for the edge translation build (docs/TRANSLATION.md, rules T1-T3).

``dump`` / ``compare`` check the pure-Python IndicProcessor port (``telugu_asr.mt.indicproc``) against the
compiled IndicTransToolkit 1.1.1. ``dump --impl official`` needs no project code, so it runs in a WSL venv that
has the compiled package::

    # WSL (official package)                                      # Windows venv (the port)
    PYTHONHASHSEED=0 ~/itt-env/bin/python tools/mt_parity.py dump  PYTHONHASHSEED=0 python tools/mt_parity.py dump
        --impl official --out runs/translation/parity/dump_official.json   --impl port --out .../dump_port.json
    python tools/mt_parity.py compare runs/translation/parity/dump_official.json runs/translation/parity/dump_port.json

Each dump runs the parity corpus through four paths:

* ``te->eng`` / ``te->hin``: Telugu source preprocessing with each target tag; then the queued placeholder maps
  are drained through ``postprocess_batch(..., "tel_Telu")`` on the untagged text (a Devanagari -> Telugu round
  trip that exercises placeholder restoration, transliteration and Indic detokenisation).
* ``eng`` / ``hin``: target-side texts preprocessed as targets (Moses / Indic tokenisation, the form model
  outputs take) and postprocessed back.

Placeholder numbering follows Python set order in the original, so dumps are compared at a fixed
``PYTHONHASHSEED``; sentences with two or more matches of one pattern are counted separately.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]


def _processor(impl: str, inference: bool = True) -> Any:
    if impl == "official":
        from IndicTransToolkit.processor import IndicProcessor
    else:
        sys.path.insert(0, str(REPO / "src"))
        from telugu_asr.mt.indicproc import IndicProcessor
    return IndicProcessor(inference=inference)


def _lines(path: Path) -> list[str]:
    return [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _untag(s: str) -> str:
    return s.split(" ", 2)[2] if s.count(" ") >= 2 else ""


def cmd_dump(args: argparse.Namespace) -> int:
    import os

    corpus = Path(args.corpus_dir)
    te = _lines(corpus / "parity_corpus.txt")
    en = _lines(corpus / "parity_en.txt")
    hi = _lines(corpus / "parity_hi.txt")
    out: dict[str, Any] = {"impl": args.impl, "hashseed": os.environ.get("PYTHONHASHSEED"), "paths": {}}
    for name, tag in (("te->eng", "eng_Latn"), ("te->hin", "hin_Deva")):
        ip = _processor(args.impl)
        pre = ip.preprocess_batch(te, src_lang="tel_Telu", tgt_lang=tag)
        back = ip.postprocess_batch([_untag(p) for p in pre], lang="tel_Telu")
        out["paths"][name] = {"input": te, "pre": pre, "post": back}
    for name, lang, texts in (("eng", "eng_Latn", en), ("hin", "hin_Deva", hi)):
        ip = _processor(args.impl)
        tok = ip.preprocess_batch(texts, src_lang=lang, is_target=True)
        post = ip.postprocess_batch(tok, lang=lang)
        out["paths"][name] = {"input": texts, "pre": tok, "post": post}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{args.impl}: " + ", ".join(f"{k} {len(v['pre'])}" for k, v in out["paths"].items()) + f" -> {args.out}")
    return 0


def _multi_match(text: str) -> bool:
    """True if a placeholder pattern matches twice or more (numbering then depends on set order)."""
    sys.path.insert(0, str(REPO / "src"))
    from telugu_asr.mt.indicproc import IndicProcessor

    ip = IndicProcessor(inference=False)
    t = ip._punc_norm(text).translate(ip._digits_translation_table)
    pats = (ip._EMAIL_PATTERN, ip._URL_PATTERN, ip._NUMERAL_PATTERN, ip._OTHER_PATTERN)
    return sum(len(set(p.findall(t))) for p in pats) >= 2


_PLACEHOLDER = re.compile(r"(<\s?ID)(\d+)(\s?>)")


def renumber_placeholders(text: str) -> str:
    """Renumber ``<ID n>`` placeholders by first appearance.

    The official code numbers placeholders in Python ``set`` order, which changes with the hash seed and the
    Python version, so any numbering is a valid official output. Comparing after renumbering is the right
    notion of "the same input" for sentences with two or more placeholders.
    """
    order: dict[str, int] = {}

    def sub(m: re.Match[str]) -> str:
        n = order.setdefault(m.group(2), len(order) + 1)
        return f"{m.group(1)}{n}{m.group(3)}"

    return _PLACEHOLDER.sub(sub, text)


def cmd_compare(args: argparse.Namespace) -> int:
    a = json.loads(Path(args.a).read_text(encoding="utf-8"))
    b = json.loads(Path(args.b).read_text(encoding="utf-8"))
    report: dict[str, Any] = {"a": a["impl"], "b": b["impl"], "hashseed": [a["hashseed"], b["hashseed"]], "paths": {}}
    ok = True
    for name, pa in a["paths"].items():
        pb = b["paths"][name]
        if pa["input"] != pb["input"]:
            raise SystemExit(f"{name}: the two dumps read different inputs")
        n = len(pa["input"])
        strict = [i for i in range(n) if pa["pre"][i] != pb["pre"][i] or pa["post"][i] != pb["post"][i]]
        diffs = [
            i
            for i in strict
            if renumber_placeholders(pa["pre"][i]) != renumber_placeholders(pb["pre"][i])
            or pa["post"][i] != pb["post"][i]
        ]
        multi = sum(1 for i in range(n) if _multi_match(pa["input"][i]))
        report["paths"][name] = {
            "n": n,
            "identical": n - len(diffs),
            "identical_frac": (n - len(diffs)) / n if n else 1.0,
            "identical_strict": n - len(strict),
            "renumbered_only": len(strict) - len(diffs),
            "multi_match_sentences": multi,
            "examples": [
                {
                    "i": i,
                    "input": pa["input"][i],
                    "a_pre": pa["pre"][i],
                    "b_pre": pb["pre"][i],
                    "a_post": pa["post"][i],
                    "b_post": pb["post"][i],
                }
                for i in diffs[:5]
            ],
        }
        ok &= not diffs
        print(
            f"{name:8s} {n - len(diffs):5d}/{n} identical ({n - len(strict)} strictly, "
            f"{len(strict) - len(diffs)} differ only in placeholder numbering; "
            f"{multi} sentences have 2+ placeholder matches)"
        )
    report["all_identical"] = ok
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if ok else 1


MODELS = {
    "en": ("ai4bharat/indictrans2-indic-en-dist-200M", "d66a2122ad6d28184f3dc3797b652bd80ae3f65f"),
    "hi": ("ai4bharat/indictrans2-indic-indic-dist-320M", "ffb7582b6d43791f1fb26b2153fc065f2e9ea575"),
}


def model_dir(tgt: str) -> Path:
    from huggingface_hub import snapshot_download

    rid, rev = MODELS[tgt]
    return Path(snapshot_download(rid, revision=rev, allow_patterns=["*.json", "*.py", "model.SRC", "model.TGT"]))


def cmd_prep(args: argparse.Namespace) -> int:
    """Rule T1: portable preprocessing + encoding vs the official reference ids.

    The reference ids come from ``tools/mt_reference.py ids`` in the WSL MT environment: the compiled
    IndicTransToolkit 1.1.1 and the published IndicTransTokenizer, unmodified.
    """
    import sentencepiece as spm

    sys.path.insert(0, str(REPO / "src"))
    from telugu_asr.edge import textproc

    corpus = _lines(Path(args.corpus_dir) / "parity_corpus.txt")
    ref = json.loads(Path(args.ref).read_text(encoding="utf-8"))
    if ref["n"] != len(corpus):
        raise SystemExit(f"{args.ref} covers {ref['n']} sentences, the corpus has {len(corpus)}")
    report: dict[str, Any] = {"n": len(corpus), "corpus": "parity_corpus.txt", "reference": Path(args.ref).name}
    for tgt in textproc.TGT_TAGS:
        d = model_dir(tgt)
        sp = spm.SentencePieceProcessor(model_file=str(d / "model.SRC"))
        src_vocab = json.loads((d / "dict.SRC.json").read_text(encoding="utf-8"))
        strict = renumbered = 0
        examples = []
        for s, r in zip(corpus, ref[tgt], strict=True):
            mine = textproc.preprocess(s, tgt)
            my_ids = textproc.encode(mine.text, sp, src_vocab)
            if my_ids == r["ids"]:
                strict += 1
                continue
            if "canon_ids" in r and mine.text == r["canon_text"] and my_ids == r["canon_ids"]:
                renumbered += 1
                continue
            if len(examples) < 5:
                examples.append({"input": s, "ref_text": r["text"], "my_text": mine.text})
        n = len(corpus)
        report[tgt] = {
            "identical": strict + renumbered,
            "identical_frac": (strict + renumbered) / n,
            "identical_strict": strict,
            "renumbered_only": renumbered,
            "examples": examples,
        }
        print(
            f"{tgt}: {strict + renumbered}/{n} identical source ids ({strict} strictly, {renumbered} after renumbering)"
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if all(report[t]["identical_frac"] == 1.0 for t in textproc.TGT_TAGS) else 1


def _reference_numbering(mine_text: str, ref_text: str, table: dict[str, str]) -> dict[str, str] | None:
    """The placeholder map under the reference's numbering, when the two texts differ only in numbering.

    Placeholders are aligned by position; the map is rebuilt in the reference's serial order, the order the
    official code inserts its keys in.
    """
    sys.path.insert(0, str(REPO / "src"))
    from telugu_asr.edge import textproc

    if renumber_placeholders(mine_text) != renumber_placeholders(ref_text):
        return None
    mine_nums = [m.group(2) for m in _PLACEHOLDER.finditer(mine_text)]
    ref_nums = [m.group(2) for m in _PLACEHOLDER.finditer(ref_text)]
    value = {r: table[f"<ID{m}>"] for m, r in zip(mine_nums, ref_nums, strict=True)}
    out: dict[str, str] = {}
    for r in sorted(value, key=int):
        for key in textproc._placeholder_keys(int(r)):
            out[key] = value[r]
    return out


def cmd_post(args: argparse.Namespace) -> int:
    """Rule T2: portable decode + postprocess of the reference's own output ids vs the reference's final text."""
    sys.path.insert(0, str(REPO / "src"))
    from telugu_asr.edge import textproc

    report: dict[str, Any] = {"runs": {}}
    for tgt in textproc.TGT_TAGS:
        d = model_dir(tgt)
        pieces = {i: p for p, i in json.loads((d / "dict.TGT.json").read_text(encoding="utf-8")).items()}
        n = same = 0
        examples: list[dict[str, str]] = []
        for run in args.runs:
            path = Path(run.format(tgt=tgt))
            meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
            src = {
                r["id"]: str(r[meta["field"]])
                for r in (json.loads(x) for x in Path(meta["test_set"]).read_text(encoding="utf-8").splitlines() if x)
            }
            rn = rs = 0
            for row in (json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()):
                if not src[row["id"]].strip():
                    continue
                mine = textproc.preprocess(src[row["id"]], tgt)
                table = mine.placeholders
                if mine.text != row["src_text"]:
                    table = _reference_numbering(mine.text, row["src_text"], mine.placeholders) or table
                final = textproc.postprocess(textproc.decode(row["out_ids"], pieces), tgt, table)
                rn += 1
                if final == row["hyp"]:
                    rs += 1
                elif len(examples) < 5:
                    examples.append({"run": path.name, "id": row["id"], "ref": row["hyp"], "mine": final})
            report["runs"][path.name] = {"n": rn, "identical": rs}
            n, same = n + rn, same + rs
        report[tgt] = {"n": n, "identical": same, "identical_frac": same / n if n else 0.0, "examples": examples}
        print(f"{tgt}: {same}/{n} identical final translations")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    """Rule T3: the edge runner's ONNX fp32 greedy decode vs PyTorch greedy, from the same source ids.

    The source ids are the portable encoding of the reference's own preprocessed text (identical ids, rule T1), so
    only the export and the decoding loop are compared. The logit difference comes from tools/export_mt.py.
    """
    sys.path.insert(0, str(REPO / "src"))
    from telugu_asr.edge import textproc
    from telugu_asr.edge.mt import Translator

    report: dict[str, Any] = {}
    for tgt in textproc.TGT_TAGS:
        tr = Translator(Path(args.models).joinpath(f"indictrans2-dist-te-{tgt}"), "fp32", args.threads)
        path = Path(args.ref.format(tgt=tgt))
        n = same = 0
        examples = []
        for row in (json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()):
            if not row["out_ids"]:
                continue
            ids = textproc.encode(row["src_text"], tr.sp, tr.src_vocab)
            mine = tr.generate(ids, beams=1)
            n += 1
            if mine == row["out_ids"]:
                same += 1
            elif len(examples) < 5:
                k = next((i for i, (a, b) in enumerate(zip(mine, row["out_ids"], strict=False)) if a != b), None)
                examples.append({"id": row["id"], "first_diff_step": k, "ref": row["out_ids"], "mine": mine})
        check = json.loads(Path(args.check.format(tgt=tgt)).read_text(encoding="utf-8"))
        report[tgt] = {
            "n": n,
            "identical": same,
            "identical_frac": same / n,
            "max_abs_logit_diff": check["fp32"]["max_abs_logit_diff"],
            "logit_check": {k: check[k] for k in ("sentences", "fp32", "int8") if k in check},
            "reference": path.name,
            "examples": examples,
        }
        print(f"{tgt}: {same}/{n} identical greedy outputs; max |logit diff| {check['fp32']['max_abs_logit_diff']:.3g}")
        # Report-only: the beam search against the reference's beam 5 (transformers 4.46.3), same source ids.
        bpath = Path(args.beam_ref.format(tgt=tgt))
        bn = bsame = 0
        for row in (json.loads(x) for x in bpath.read_text(encoding="utf-8").splitlines() if x.strip()):
            if row["out_ids"]:
                bn += 1
                bsame += tr.generate(textproc.encode(row["src_text"], tr.sp, tr.src_vocab), beams=5) == row["out_ids"]
        report[tgt]["beam5"] = {"reference": bpath.name, "n": bn, "identical": bsame, "identical_frac": bsame / bn}
        print(f"{tgt}: beam 5 {bsame}/{bn} identical to the reference's beam 5")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export", help="rule T3: ONNX fp32 greedy (edge runner) vs PyTorch greedy")
    ex.add_argument("--models", default=str(REPO / "models" / "edge"))
    ex.add_argument("--ref", default=str(REPO / "runs/translation/dev/ref-greedy_gold-plain_{tgt}.jsonl"))
    ex.add_argument("--check", default=str(REPO / "runs/translation/parity/export_check_{tgt}.json"))
    ex.add_argument("--beam-ref", default=str(REPO / "runs/translation/dev/gold-plain_{tgt}.jsonl"))
    ex.add_argument("--threads", type=int, default=8)
    ex.add_argument("--out", default=str(REPO / "runs/translation/parity/export.json"))
    ex.set_defaults(fn=cmd_export)
    po = sub.add_parser("post", help="rule T2: portable decode/postprocess vs the reference's final text")
    po.add_argument(
        "--runs",
        nargs="+",
        default=[
            str(REPO / "runs" / "translation" / "dev" / "gold-punct_{tgt}.jsonl"),
            str(REPO / "runs" / "translation" / "dev" / "gold-plain_{tgt}.jsonl"),
        ],
        help="reference outputs (tools/mt_reference.py translate); {tgt} is filled in",
    )
    po.add_argument("--out", default=str(REPO / "runs" / "translation" / "parity" / "post.json"))
    po.set_defaults(fn=cmd_post)
    pp = sub.add_parser("prep", help="rule T1: portable source ids vs the reference")
    pp.add_argument("--corpus-dir", default=str(REPO / "data" / "translation"))
    pp.add_argument("--ref", default=str(REPO / "runs" / "translation" / "parity" / "ref_ids.json"))
    pp.add_argument("--out", default=str(REPO / "runs" / "translation" / "parity" / "prep.json"))
    pp.set_defaults(fn=cmd_prep)
    d = sub.add_parser("dump", help="run the parity corpus through one IndicProcessor implementation")
    d.add_argument("--impl", choices=["official", "port"], required=True)
    d.add_argument("--corpus-dir", default=str(REPO / "data" / "translation"))
    d.add_argument("--out", required=True)
    d.set_defaults(fn=cmd_dump)
    c = sub.add_parser("compare", help="compare two dumps")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--out")
    c.set_defaults(fn=cmd_compare)
    args = ap.parse_args()
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
