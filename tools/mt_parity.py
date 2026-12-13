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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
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
