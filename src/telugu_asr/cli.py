"""Command-line entry point: ``telugu-asr <command> ...``.

Commands
  translate      audio file -> Telugu transcript + translation (+ dialect) as JSON
  prepare-respin RESPIN-S1.0 folder (meta JSON or Kaldi dirs) -> JSONL manifests (+ problems log)
  audit          per-split/per-dialect stats and train/test leakage check
  check-audio    decode every file in a manifest; list silent/unreadable clips (+ clean manifest)
  decode        batch ASR over a manifest -> hyps.jsonl (decoder / backend overrides for WP2)
  eval           score hyps.jsonl against a manifest -> per-dialect report with CIs

MT experiment commands (E1-E8: tokstats, probe, mt-eval, trim-vocab, trim-verify, make-student,
distill-data, asr-pairs, mt-train, merge-lora, soup, mt-bench, mt-testset, prereg) live in ``cli_mt``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, replace
from pathlib import Path

from telugu_asr import cli_ablation, cli_mt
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
    from collections import Counter

    from telugu_asr.data.manifest import write_manifest
    from telugu_asr.data.respin import discover, load_source, merge_by_split

    cfg = load_yaml(args.config)
    r = cfg["respin"]
    root = Path(args.root or r["root"]).expanduser()
    lang = r.get("language", "te")
    if not root.is_dir():
        print(f"RESPIN folder not found: {root}  (set respin.root in {args.config} or pass --root)", file=sys.stderr)
        return 1
    sources = discover(root, lang, r.get("format", "auto"))
    if not sources:
        print(
            f"No RESPIN {lang!r} splits found under {root}.\n"
            "Expected meta_<split>_<lang>_<variant>.json files (native release) or Kaldi folders "
            "containing wav.scp + text (e.g. test_te/). Check --root.",
            file=sys.stderr,
        )
        return 1
    print(f"Found {len(sources)} split(s) under {root}:")
    for s in sources:
        print(f"  {s.tag:<16} {s.kind:<9} {s.path}")
    if args.list:
        return 0

    out_dir = Path(args.out_dir or r.get("out_dir", "data/manifests")).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    check = r.get("check_audio_exists", True) and not args.no_check_audio
    loaded = []
    for s in sources:
        utts, rep = load_source(s, lang, cfg.get("dialect3_map"), r.get("wav_prefix_map"), check)
        loaded.append((s, utts))
        stem = f"respin_{lang}_{s.tag}"
        if s.variant:  # per-variant file; the plain per-split union is written below
            write_manifest(utts, out_dir / f"{stem}.jsonl")
        (out_dir / f"{stem}.problems.txt").write_text("\n".join(rep.problems) + "\n", encoding="utf-8")
        extra = f", {rep.other_language} other-language skipped" if rep.other_language else ""
        miss = f", {rep.missing_audio} missing audio" if rep.missing_audio else ""
        print(f"{s.tag}: {len(utts)} utterances, {len(rep.problems)} problems{miss}{extra} -> {stem}.problems.txt")
    for split, utts in sorted(merge_by_split(loaded).items()):
        path = out_dir / f"respin_{lang}_{split}.jsonl"
        write_manifest(utts, path)
        hours = sum(u.duration for u in utts) / 3600
        dial = Counter(u.dialect or "none" for u in utts)
        spk = len({u.speaker for u in utts})
        print(f"==> {path}: {len(utts)} utts, {hours:.2f} h, {spk} speakers, dialects {dict(sorted(dial.items()))}")
    if any(u.dialect is None for _, us in loaded for u in us):
        print("WARNING: some utterances have no dialect label; per-dialect results will show them as 'unknown'.")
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


def _cmd_check_audio(args: argparse.Namespace) -> int:
    """Decode every file and apply ``load_audio``'s checks; ``prepare-respin`` only checks existence."""
    from concurrent.futures import ThreadPoolExecutor

    from telugu_asr.audio.io import AudioError, load_audio
    from telugu_asr.data.manifest import read_manifest, write_manifest

    utts = read_manifest(args.manifest)

    def check(path: str) -> str | None:
        try:
            load_audio(path, args.sample_rate)
        except AudioError as e:
            return str(e)
        return None

    with ThreadPoolExecutor(max_workers=args.workers) as pool:  # libsndfile I/O releases the GIL
        errors = list(pool.map(check, (u.audio_filepath for u in utts)))
    bad = [(u, err) for u, err in zip(utts, errors, strict=True) if err is not None]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for u, err in bad:
            fh.write(json.dumps({"id": u.id, "audio_filepath": u.audio_filepath, "error": err}, ensure_ascii=False))
            fh.write("\n")
    print(f"{len(utts)} utterances checked, {len(bad)} rejected -> {out}")
    if args.write_clean:
        rejected = {u.id for u, _ in bad}
        write_manifest([u for u in utts if u.id not in rejected], args.write_clean)
        print(f"clean manifest: {args.write_clean} ({len(utts) - len(bad)} utterances)")
    return 0


def _cmd_decode(args: argparse.Namespace) -> int:
    from telugu_asr.asr.base import build_asr
    from telugu_asr.audio.io import AudioError, load_audio
    from telugu_asr.data.manifest import read_manifest, write_manifest
    from telugu_asr.quant.calibration import stratified_calibration_set
    from telugu_asr.text.normalize import normalize_for_mt

    cfg = load_pipeline_config(args.config)
    if args.decoder:
        cfg.asr = replace(cfg.asr, decoder=args.decoder)
    utts = read_manifest(args.manifest)
    if args.dialect:
        utts = [u for u in utts if u.dialect == args.dialect]
    if args.per_dialect:
        # Small, dialect-balanced pilot: K utterances per dialect, at most 2 per speaker.
        n_groups = len({u.dialect for u in utts}) or 1
        utts = stratified_calibration_set(utts, args.per_dialect * n_groups, max_per_speaker=2, seed=args.seed)
    if args.limit:
        utts = utts[: args.limit]
    if not utts:
        print("no utterances selected", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    subset = len(utts) != len(read_manifest(args.manifest))
    if subset:  # eval must score exactly the decoded utterances, not the full manifest
        write_manifest(utts, out.with_name("manifest.jsonl"))
    asr = build_asr(cfg.asr)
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
            print(f"  {min(i + args.batch_size, len(utts))}/{len(utts)}", file=sys.stderr, end="\r")
    print(f"wrote {out} ({len(utts)} utterances, {errors} audio errors, decoder={cfg.asr.decoder})")
    if subset:
        print(f"subset manifest: {out.with_name('manifest.jsonl')}  (pass it to `eval --manifest`)")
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
    p.add_argument("--root", help="folder holding the RESPIN download, e.g. ~/Desktop/RESPIN")
    p.add_argument("--out-dir", dest="out_dir")
    p.add_argument("--list", action="store_true", help="only show the splits that were found")
    p.add_argument("--no-check-audio", action="store_true", help="skip checking that each wav exists")
    p.set_defaults(fn=_cmd_prepare_respin)

    a = sub.add_parser("audit")
    a.add_argument("--train", required=True)
    a.add_argument("--eval")
    a.set_defaults(fn=_cmd_audit)

    c = sub.add_parser("check-audio", help="decode every file; report silent/unreadable/too-short audio")
    c.add_argument("--manifest", required=True)
    c.add_argument("--out", required=True, help="rejected utterances as JSONL (id, audio_filepath, error)")
    c.add_argument("--write-clean", dest="write_clean", help="also write the manifest without rejected rows")
    c.add_argument("--sample-rate", type=int, default=16000)
    c.add_argument("--workers", type=int, default=8)
    c.set_defaults(fn=_cmd_check_audio)

    d = sub.add_parser("decode")
    d.add_argument("--manifest", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--config", default="configs/pipeline.yaml")
    d.add_argument("--decoder", choices=["ctc", "rnnt"])
    d.add_argument("--batch-size", type=int, default=16)
    d.add_argument("--dialect", help="only this dialect, e.g. D3")
    d.add_argument("--per-dialect", type=int, help="pilot: K utterances per dialect (max 2 per speaker)")
    d.add_argument("--limit", type=int, help="first N utterances after filtering")
    d.add_argument("--seed", type=int, default=13)
    d.set_defaults(fn=_cmd_decode)

    e = sub.add_parser("eval")
    e.add_argument("--config", default="configs/eval.yaml")
    e.add_argument("--manifest")
    e.add_argument("--hypotheses")
    e.add_argument("--output-dir", dest="output_dir")
    e.add_argument("--compare-to", dest="compare_to")
    e.add_argument("--group-by", dest="group_by")
    e.set_defaults(fn=_cmd_eval)

    cli_mt.register(sub)
    cli_ablation.register(sub)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
