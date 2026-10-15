"""Command-line entry point: ``telugu-asr <command> ...``.

Commands
  translate      audio file -> Telugu transcript + translation (+ dialect) as JSON
  prepare-respin RESPIN Kaldi dirs -> JSONL manifests (+ problems log)
  audit          per-split/per-dialect stats and train/test leakage check
  decode         batch ASR over a manifest -> hyps.jsonl (decoder / backend overrides for WP2)
  eval           score hyps.jsonl against a manifest -> per-dialect report with CIs
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, replace
from pathlib import Path

from telugu_asr.config import load_pipeline_config, load_yaml


def _cmd_translate(args: argparse.Namespace) -> int:
    from telugu_asr.pipeline import TeluguSpeechTranslator

    cfg = load_pipeline_config(args.config)
    if args.target:
        cfg.mt = replace(cfg.mt, target=args.target)
    if args.decoder:
        cfg.asr = replace(cfg.asr, decoder=args.decoder)
    pipe = TeluguSpeechTranslator.from_config(cfg)
    result = pipe.run_file(args.audio)
    sys.stdout.write(json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n")
    return 0


def _cmd_prepare_respin(args: argparse.Namespace) -> int:
    from telugu_asr.data.manifest import write_manifest
    from telugu_asr.data.respin import respin_to_utterances

    cfg = load_yaml(args.config)
    r = cfg["respin"]
    out_dir = Path(r.get("out_dir", "data/manifests"))
    for split in r.get("splits", ["train", "dev", "test"]):
        utts, problems = respin_to_utterances(
            r["root"], split, r.get("dialect_regex", r"(D[1-4])"), cfg.get("dialect3_map")
        )
        n = write_manifest(utts, out_dir / f"respin_te_{split}.jsonl")
        (out_dir / f"respin_te_{split}.problems.txt").write_text("\n".join(problems) + "\n", encoding="utf-8")
        print(f"{split}: {n} utterances, {len(problems)} problems")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    from telugu_asr.data.audit import leakage, summarize
    from telugu_asr.data.manifest import read_manifest

    train = read_manifest(args.train)
    evals = read_manifest(args.eval) if args.eval else []
    print(json.dumps(summarize(train + evals), ensure_ascii=False, indent=2))
    if evals:
        print(json.dumps(asdict(leakage(train, evals)), ensure_ascii=False, indent=2))
    return 0


def _cmd_decode(args: argparse.Namespace) -> int:
    from telugu_asr.asr.base import build_asr
    from telugu_asr.audio.io import AudioError, load_audio
    from telugu_asr.data.manifest import read_manifest
    from telugu_asr.text.normalize import normalize_for_mt

    cfg = load_pipeline_config(args.config)
    if args.decoder:
        cfg.asr = replace(cfg.asr, decoder=args.decoder)
    asr = build_asr(cfg.asr)
    utts = read_manifest(args.manifest)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    errors = 0
    with out.open("w", encoding="utf-8") as fh:
        for i in range(0, len(utts), args.batch_size):
            batch = utts[i : i + args.batch_size]
            wavs, ok = [], []
            for u in batch:
                try:
                    wavs.append(load_audio(u.audio_filepath, cfg.audio.sample_rate))
                    ok.append(u)
                except AudioError as e:
                    errors += 1
                    fh.write(json.dumps({"id": u.id, "hyp": "", "error": str(e)}, ensure_ascii=False) + "\n")
            for u, hyp in zip(ok, asr.transcribe(wavs, cfg.audio.sample_rate), strict=True):
                fh.write(json.dumps({"id": u.id, "hyp": normalize_for_mt(hyp)}, ensure_ascii=False) + "\n")
    print(f"wrote {out} ({len(utts)} utterances, {errors} audio errors, decoder={cfg.asr.decoder})")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from telugu_asr.eval.harness import run

    cfg = load_yaml(args.config)
    for key in ("manifest", "hypotheses", "output_dir", "compare_to", "group_by"):
        val = getattr(args, key, None)
        if val:
            cfg[key] = val
    report = run(cfg)
    for name, entry in report["metrics"].items():
        o = entry["fairness"]["overall"]
        print(
            f"{name}: {o['rate']:.2f} (CI {o['ci_low']:.2f}-{o['ci_high']:.2f}), "
            f"disparity {entry['fairness']['disparity']:.2f}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="telugu-asr")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("translate")
    t.add_argument("audio")
    t.add_argument("--config", default="configs/pipeline.yaml")
    t.add_argument("--target", choices=["en", "hi"])
    t.add_argument("--decoder", choices=["ctc", "rnnt"])
    t.set_defaults(fn=_cmd_translate)

    p = sub.add_parser("prepare-respin")
    p.add_argument("--config", default="configs/data.yaml")
    p.set_defaults(fn=_cmd_prepare_respin)

    a = sub.add_parser("audit")
    a.add_argument("--train", required=True)
    a.add_argument("--eval")
    a.set_defaults(fn=_cmd_audit)

    d = sub.add_parser("decode")
    d.add_argument("--manifest", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--config", default="configs/pipeline.yaml")
    d.add_argument("--decoder", choices=["ctc", "rnnt"])
    d.add_argument("--batch-size", type=int, default=16)
    d.set_defaults(fn=_cmd_decode)

    e = sub.add_parser("eval")
    e.add_argument("--config", default="configs/eval.yaml")
    e.add_argument("--manifest")
    e.add_argument("--hypotheses")
    e.add_argument("--output-dir", dest="output_dir")
    e.add_argument("--compare-to", dest="compare_to")
    e.add_argument("--group-by", dest="group_by")
    e.set_defaults(fn=_cmd_eval)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
