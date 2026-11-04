"""MT experiment commands (E1-E8), registered on the main ``telugu-asr`` parser.

tokstats      E1  tokenizer diagnostics per dialect / benchmark (processed, Devanagari text)
probe         E2/E6  morphology or glossary probes; glossary suffix modes side by side
mt-eval       chrF++/BLEU with speaker-cluster CIs, per-dialect gap, paired comparison
trim-vocab    E4  keep only the source (and target) pieces a Telugu corpus uses
trim-verify   E4  translations of the trimmed vs original model must be identical
make-student  E5  deep-encoder / shallow-decoder copy of a model
distill-data  E5/E3  teacher translations (sequence-level KD targets, ASR pseudo-references)
asr-pairs     E3  ASR hypotheses paired with translations of the gold transcripts
mt-train      E3/E5  LoRA or full training with SentencePiece sampling and replay
merge-lora    fold a LoRA adapter into the base model
soup          interpolate original and fine-tuned weights
mt-bench      CPU latency at batch 1 (or any batch size), optional INT8
mt-testset    parallel text files (IN22, FLORES exports) -> test-set JSONL
prereg        check results against configs/mt_experiments.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

from telugu_asr.config import PipelineConfig, load_pipeline_config, load_yaml


# ----------------------------------------------------------------------------------------------
# shared helpers
# ----------------------------------------------------------------------------------------------
def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_rows(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _texts_with_ids(path: str, field: str | None = None) -> list[tuple[str, str]]:
    """(id, text) from JSONL (``field`` or text/src) or plain text (id = line number)."""
    p = Path(path)
    out: list[tuple[str, str]] = []
    if p.suffix == ".jsonl":
        for i, row in enumerate(_read_rows(p), start=1):
            text = row.get(field) if field else (row.get("text") or row.get("src"))
            if text:
                out.append((str(row.get("id", i)), str(text)))
    else:
        with p.open(encoding="utf-8") as fh:
            for i, line in enumerate(fh, start=1):
                if line.strip():
                    out.append((str(i), line.rstrip("\n")))
    return out


def _cfg(args: argparse.Namespace) -> PipelineConfig:
    cfg = load_pipeline_config(getattr(args, "config", None))
    target = getattr(args, "target", None)
    if target:
        cfg.mt = replace(cfg.mt, target=target)
    for key in ("num_beams", "batch_size"):
        val = getattr(args, key, None)
        if val:
            cfg.mt = replace(cfg.mt, **{key: val})
    if getattr(args, "int8", False):
        cfg.mt = replace(cfg.mt, quantize_int8=True, device="cpu")
    return cfg


def _mt_inputs(texts: list[str], cfg: PipelineConfig, args: argparse.Namespace) -> list[str]:
    """Pipeline-equivalent MT input: normalize_for_mt, then the optional E8 canonicalisation."""
    from telugu_asr.text.normalize import canonicalize_for_mt, normalize_for_mt

    nasals = bool(getattr(args, "canonicalize_nasals", False) or cfg.text.canonicalize_nasals)
    rejoin = bool(getattr(args, "rejoin_suffixes", False) or cfg.text.rejoin_suffixes)
    out = []
    for t in texts:
        n = normalize_for_mt(t, cfg.text.strip_zero_width) if cfg.text.normalize else t
        out.append(canonicalize_for_mt(n, nasals, rejoin))
    return out


def _inner(cfg: PipelineConfig, model_id: str | None) -> Any:
    from telugu_asr.mt.indictrans2 import IndicTrans2Translator

    return IndicTrans2Translator(cfg.mt, model_id=model_id)


def _set_threads(n: int | None) -> None:
    if n:
        import torch

        torch.set_num_threads(n)


# ----------------------------------------------------------------------------------------------
# E1 tokenizer diagnostics
# ----------------------------------------------------------------------------------------------
def _cmd_tokstats(args: argparse.Namespace) -> int:
    from telugu_asr.eval.tokstats import to_markdown, tokenizer_stats
    from telugu_asr.mt.it2 import (
        SourceEncoder,
        load_processor,
        load_tokenizer,
        preprocess_sources,
        split_tags,
        spm_model_type,
    )
    from telugu_asr.text.glossary import DEFAULT_SUFFIXES
    from telugu_asr.text.normalize import normalize_for_mt
    from telugu_asr.text.orthography import to_devanagari

    groups: dict[str, list[str]] = {}
    for path in args.input:
        p = Path(path)
        if p.suffix == ".jsonl":
            for row in _read_rows(p):
                text = row.get("text") or row.get("src")
                if text:
                    g = str(row.get(args.group_by) or p.stem) if args.group_by else p.stem
                    groups.setdefault(g, []).append(str(text))
        else:
            groups.setdefault(p.stem, []).extend(t for _, t in _texts_with_ids(path))
    if args.limit:
        groups = {g: ts[: args.limit] for g, ts in groups.items()}
    if not groups:
        print("no input text", file=sys.stderr)
        return 1
    tokenizer = load_tokenizer(args.model_id)
    processor = load_processor(inference=False)
    encoder = SourceEncoder(tokenizer)
    processed: dict[str, list[str]] = {}
    for g, texts in groups.items():
        lines = preprocess_sources(processor, [normalize_for_mt(t) for t in texts], args.src_lang, args.tgt_lang)
        processed[g] = [split_tags(line)[2] for line in lines if line]
    report = tokenizer_stats(
        processed,
        encoder.text_pieces,
        is_unknown=encoder.is_unknown,
        suffixes=[to_devanagari(s) for s in DEFAULT_SUFFIXES],
        reference_group=args.reference_group,
    )
    report["meta"] = {
        "model_id": args.model_id,
        "spm_type": spm_model_type(encoder.spm),
        "source_vocab": len(encoder.vocab),
        "inputs": ", ".join(args.input),
        "script": "IndicProcessor output (Telugu transliterated to Devanagari)",
    }
    out = Path(args.out_dir)
    _write_json(out / "tokstats.json", report)
    (out / "tokstats.md").write_text(to_markdown(report), encoding="utf-8")
    o = report["overall"]
    print(
        f"{o['indic_words']:,} words: {o['fertility']:.2f} pieces/word, stem inconsistency "
        f"{o['stem_inconsistency']:.1%}, suffix alignment {o['suffix_alignment']:.1%} -> {out}/tokstats.md"
    )
    return 0


# ----------------------------------------------------------------------------------------------
# E2 / E6 probes
# ----------------------------------------------------------------------------------------------
def _cmd_probe(args: argparse.Namespace) -> int:
    from telugu_asr.eval.mt_eval import read_translations, write_translations
    from telugu_asr.eval.probes import compare, load_probes, score_probes, to_markdown

    items = load_probes(args.probes)
    out = Path(args.out_dir)
    # name -> (hyps, sentinel survival per id or None, extra fields per id)
    runs: dict[str, tuple[dict[str, str], dict[str, bool] | None, dict[str, dict[str, str]]]]
    if args.hypotheses:
        hyps = read_translations(args.hypotheses)
        runs = {"probe": (hyps, None, {})}
    else:
        from telugu_asr.mt.base import SafeTranslator
        from telugu_asr.text.glossary import SUFFIX_MODES, Glossary, SuffixMode

        cfg = _cfg(args)
        modes = [m.strip() for m in args.suffix_modes.split(",")] if args.glossary else ["none"]
        bad = [m for m in modes if m != "none" and m not in SUFFIX_MODES]
        if bad:
            print(f"unknown --suffix-modes {bad}; choose from none,{','.join(SUFFIX_MODES)}", file=sys.stderr)
            return 2
        inner = _inner(cfg, args.model_id)
        inputs = _mt_inputs([it.src for it in items], cfg, args)
        runs = {}
        for mode in modes:
            glossary = None
            if mode != "none":
                glossary = Glossary.from_tsv(
                    args.glossary,
                    cast(SuffixMode, mode),
                    cfg.text.glossary_auto_variants,
                    cfg.text.glossary_inflect_plural,
                )
            safe = SafeTranslator(inner, cfg.mt.target, cfg.mt.max_input_tokens, glossary)
            res = safe.translate_many(inputs)
            hyps = {it.id: r.text for it, r in zip(items, res, strict=True)}
            ok = {it.id: r.sentinels_ok for it, r in zip(items, res, strict=True)} if glossary else None
            extra = {
                it.id: {"src": it.src, "mt_input": x, "raw": r.raw} for it, x, r in zip(items, inputs, res, strict=True)
            }
            runs[mode if args.glossary else "probe"] = (hyps, ok, extra)
    reports: dict[str, dict[str, Any]] = {}
    for name, (hyps, ok, extra) in runs.items():
        rep = score_probes(items, hyps, ok)
        rep["probes"] = args.probes
        reports[name] = rep
        _write_json(out / f"{name}.json", rep)
        (out / f"{name}.md").write_text(to_markdown(rep, f"Probe results: {name}"), encoding="utf-8")
        if extra:
            write_translations(out / f"{name}.hyps.jsonl", hyps, extra)
        print(f"{name}: accuracy {rep['accuracy']:.1f}% over {rep['n_items']} items")
    if len(reports) > 1:
        summary: dict[str, Any] = {"modes": {}}
        for name, rep in reports.items():
            summary["modes"][name] = {
                "accuracy": rep["accuracy"],
                "case_accuracy": rep["feature_groups"].get("case", {}).get("accuracy"),
                "chrf": rep.get("chrf"),
                "sentinel_survival": rep.get("sentinel_survival"),
            }
        if "swallow" in reports:
            summary["vs_swallow"] = {m: compare(reports["swallow"], r) for m, r in reports.items() if m != "swallow"}
        if "attach" in reports and "separate" in reports:
            summary["separate_vs_attach"] = compare(reports["attach"], reports["separate"])
        _write_json(out / "summary.json", summary)
    if args.compare_to:
        base = json.loads(Path(args.compare_to).read_text(encoding="utf-8"))
        for name, rep in reports.items():
            _write_json(out / f"{name}.compare.json", compare(base, rep))
    return 0


# ----------------------------------------------------------------------------------------------
# MT evaluation
# ----------------------------------------------------------------------------------------------
def _cmd_mt_eval(args: argparse.Namespace) -> int:
    from telugu_asr.eval.mt_eval import (
        evaluate,
        paired,
        paired_to_markdown,
        read_test_set,
        read_translations,
        to_markdown,
        write_translations,
    )

    items = read_test_set(args.test_set, args.group_by)
    if args.limit:
        items = items[: args.limit]
    out = Path(args.out_dir)
    if args.hypotheses:
        hyps = read_translations(args.hypotheses)
    else:
        from telugu_asr.mt.base import SafeTranslator
        from telugu_asr.text.glossary import Glossary

        cfg = _cfg(args)
        glossary = Glossary.from_config(cfg.text, args.glossary) if (args.glossary or cfg.text.glossary_path) else None
        safe = SafeTranslator(_inner(cfg, args.model_id), cfg.mt.target, cfg.mt.max_input_tokens, glossary)
        inputs = _mt_inputs([it.src for it in items], cfg, args)
        res = safe.translate_many(inputs)
        hyps = {it.id: r.text for it, r in zip(items, res, strict=True)}
        write_translations(out / "hyps.jsonl", hyps)
    report = evaluate(items, hyps, n_boot=args.n_boot, seed=args.seed)
    report["test_set"] = args.test_set
    report["system"] = args.model_id or args.hypotheses or "config default"
    _write_json(out / "report.json", report)
    (out / "report.md").write_text(to_markdown(report, f"MT evaluation: {Path(args.test_set).name}"), encoding="utf-8")
    o = report["overall"]["chrf"]
    print(f"chrF++ {o['score']:.2f} (CI {o['ci_low']:.2f}-{o['ci_high']:.2f}) on {report['n']} items -> {out}")
    if args.compare_to:
        base = read_translations(args.compare_to)
        rep = paired(items, base, hyps, n_boot=args.n_boot, seed=args.seed)
        _write_json(out / "paired.json", rep)
        (out / "paired.md").write_text(paired_to_markdown(rep, args.compare_to, "this run"), encoding="utf-8")
        g = rep["groups"]["ALL"]
        print(f"paired vs {args.compare_to}: delta {g['delta']:+.2f} (CI {g['ci_low']:+.2f}-{g['ci_high']:+.2f})")
    return 0


# ----------------------------------------------------------------------------------------------
# E4 vocabulary trimming
# ----------------------------------------------------------------------------------------------
def _corpus_pieces(paths: list[str], encoder: Any, processor: Any, src_lang: str, tgt_lang: str) -> Any:
    from collections import Counter

    from telugu_asr.mt.it2 import preprocess_sources, split_tags
    from telugu_asr.text.normalize import normalize_for_mt

    counts: Counter[str] = Counter()
    batch: list[str] = []

    def flush() -> None:
        for line in preprocess_sources(processor, batch, src_lang, tgt_lang):
            if line:
                counts.update(encoder.text_pieces(split_tags(line)[2]))
        batch.clear()

    for path in paths:
        for _, text in _texts_with_ids(path):
            batch.append(normalize_for_mt(text))
            if len(batch) >= 512:
                flush()
    if batch:
        flush()
    return counts


def _target_pieces(paths: list[str], tokenizer: Any, processor: Any, tgt_lang: str, src_lang: str) -> Any:
    from collections import Counter

    from telugu_asr.mt.it2 import preprocess_targets

    counts: Counter[str] = Counter()
    texts = [t for p in paths for _, t in _texts_with_ids(p)]
    for i in range(0, len(texts), 512):
        for line in preprocess_targets(processor, texts[i : i + 512], tgt_lang, src_lang):
            if line:
                counts.update(tokenizer.tgt_spm.encode(line, out_type=str))
    return counts


def _cmd_trim_vocab(args: argparse.Namespace) -> int:
    from transformers import AutoModelForSeq2SeqLM

    from telugu_asr.mt.it2 import SourceEncoder, load_processor, load_tokenizer
    from telugu_asr.mt.vocab_trim import apply_trim, coverage, plan_trim, save_trimmed

    tokenizer = load_tokenizer(args.model_id)
    processor = load_processor(inference=False)
    encoder = SourceEncoder(tokenizer)
    counts = _corpus_pieces(args.corpus, encoder, processor, args.src_lang, args.tgt_lang)
    src_plan = plan_trim(tokenizer.src_encoder, counts, args.min_count, keep_ascii=not args.no_keep_ascii)
    tgt_plan = None
    if args.target_corpus:
        tcounts = _target_pieces(args.target_corpus, tokenizer, processor, args.tgt_lang, args.src_lang)
        tgt_plan = plan_trim(tokenizer.tgt_encoder, tcounts, args.min_count, keep_ascii=not args.no_keep_ascii)
    report: dict[str, Any] = {
        "model_id": args.model_id,
        "src": src_plan.stats,
        "tgt": tgt_plan.stats if tgt_plan else None,
    }
    if args.heldout:
        held = _corpus_pieces(args.heldout, encoder, processor, args.src_lang, args.tgt_lang)
        report["heldout_src_coverage"] = coverage(src_plan, held.elements())
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_id, trust_remote_code=True)
    report["params"] = apply_trim(model, src_plan, tgt_plan)
    out = save_trimmed(model, tokenizer, args.out_dir, args.model_id, src_plan, tgt_plan)
    _write_json(out / "trim_report.json", report)
    p = report["params"]
    print(
        f"source vocab {src_plan.stats['original_size']:,} -> {src_plan.size:,}; params "
        f"{p['params_before'] / 1e6:.1f}M -> {p['params_after'] / 1e6:.1f}M -> {out}"
    )
    if "heldout_src_coverage" in report:
        print(f"held-out piece coverage: {report['heldout_src_coverage']['coverage']:.4%}")
    return 0


def _cmd_trim_verify(args: argparse.Namespace) -> int:
    from telugu_asr.mt.vocab_trim import verification_report
    from telugu_asr.quant.dynamic import count_parameters, model_size_mb

    cfg = _cfg(args)
    rows = _texts_with_ids(args.input)
    if args.limit:
        rows = rows[: args.limit]
    inputs = _mt_inputs([t for _, t in rows], cfg, args)
    sizes: dict[str, float] = {}
    outputs: dict[str, list[str]] = {}
    for name, mid in (("base", args.base_model), ("trimmed", args.trimmed_model)):
        inner = _inner(cfg, mid)
        outputs[name] = inner.translate_batch(inputs)
        sizes[f"params_{name}"] = count_parameters(inner.model)
        sizes[f"size_mb_{name}"] = round(model_size_mb(inner.model), 1)
        del inner
    result = verification_report([i for i, _ in rows], outputs["base"], outputs["trimmed"], sizes)
    result.update({"input": args.input, "int8": cfg.mt.quantize_int8})
    _write_json(Path(args.out), result)
    print(f"identical translations: {result['identical']}/{result['n']} ({result['identical_rate']:.2%}) -> {args.out}")
    return 0 if result["identical"] == result["n"] else 2


# ----------------------------------------------------------------------------------------------
# E5 students and distillation data
# ----------------------------------------------------------------------------------------------
def _cmd_make_student(args: argparse.Namespace) -> int:
    from transformers import AutoModelForSeq2SeqLM

    from telugu_asr.mt.it2 import ensure_remote_code, load_tokenizer, save_pretrained_untied
    from telugu_asr.mt.student import make_student

    teacher = AutoModelForSeq2SeqLM.from_pretrained(args.model_id, trust_remote_code=True)
    student, record = make_student(teacher, args.decoder_layers, args.encoder_layers, args.strategy, inplace=True)
    out = Path(args.out_dir)
    save_pretrained_untied(student, out)
    load_tokenizer(args.model_id).save_pretrained(out)
    record["remote_code"] = ensure_remote_code(args.model_id, out)
    record["source_model"] = args.model_id
    _write_json(out / "student.json", record)
    print(
        f"student: decoder layers {record['decoder_from']} -> {len(record['decoder_kept'])} "
        f"(kept {record['decoder_kept']}), params {record['params_before'] / 1e6:.1f}M -> "
        f"{record['params_after'] / 1e6:.1f}M -> {out}. Train it before use (mt-train --set method=full)."
    )
    return 0


def _cmd_distill_data(args: argparse.Namespace) -> int:
    cfg = _cfg(args)
    rows = _texts_with_ids(args.input, args.field)
    if args.limit:
        rows = rows[: args.limit]
    inner = _inner(cfg, args.teacher_id)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    chunk = max(1, args.chunk)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for i in range(0, len(rows), chunk):
            part = rows[i : i + chunk]
            hyps = inner.translate_batch(_mt_inputs([t for _, t in part], cfg, args))
            for (uid, src), hyp in zip(part, hyps, strict=True):
                fh.write(
                    json.dumps({"id": uid, "src": src, "ref": hyp, "teacher": args.teacher_id}, ensure_ascii=False)
                    + "\n"
                )
            print(f"  {min(i + chunk, len(rows))}/{len(rows)}", file=sys.stderr, end="\r")
    print(f"wrote {len(rows)} teacher translations -> {out}")
    return 0


def _cmd_asr_pairs(args: argparse.Namespace) -> int:
    from telugu_asr.data.manifest import read_hypotheses, read_manifest

    utts = read_manifest(args.manifest)
    hyps = read_hypotheses(args.hypotheses)
    refs = {str(r["id"]): str(r.get("ref") or r.get("hyp") or "") for r in _read_rows(args.translations)}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = skipped = 0
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for u in utts:
            ref = refs.get(u.id)
            hyp = hyps.get(u.id, "")
            if not ref or not hyp.strip():
                skipped += 1
                continue
            meta = {"dialect": u.dialect, "speaker": u.speaker, "gold_src": u.text}
            fh.write(json.dumps({"id": u.id, "src": hyp, "ref": ref, **meta}, ensure_ascii=False) + "\n")
            n += 1
            if args.include_clean:
                fh.write(
                    json.dumps({"id": f"{u.id}:clean", "src": u.text, "ref": ref, **meta}, ensure_ascii=False) + "\n"
                )
    print(f"wrote {n} ASR pairs ({skipped} utterances without hypothesis or translation) -> {out}")
    return 0


# ----------------------------------------------------------------------------------------------
# training, merging, soups
# ----------------------------------------------------------------------------------------------
def _parse_sets(pairs: list[str]) -> dict[str, Any]:
    import yaml

    out: dict[str, Any] = {}
    for item in pairs or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        out[key.strip()] = yaml.safe_load(value)
    return out


def _cmd_mt_train(args: argparse.Namespace) -> int:
    from telugu_asr.mt.train import TrainConfig, train

    raw = load_yaml(args.config).get("train", {}) if args.config else {}
    raw.update(_parse_sets(args.set))
    cfg = TrainConfig.from_dict(raw)
    summary = train(cfg)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_merge_lora(args: argparse.Namespace) -> int:
    from telugu_asr.mt.it2 import ensure_remote_code
    from telugu_asr.mt.train import merge_lora

    out = merge_lora(args.base_model, args.adapter, args.out_dir)
    ensure_remote_code(args.base_model, out)
    print(f"merged adapter -> {out}")
    return 0


def _cmd_soup(args: argparse.Namespace) -> int:
    from telugu_asr.mt.it2 import ensure_remote_code
    from telugu_asr.mt.train import soup

    out = soup(args.base_model, args.tuned_model, args.weight, args.out_dir)
    ensure_remote_code(args.base_model, out)
    print(f"soup (weight {args.weight}) -> {out}")
    return 0


# ----------------------------------------------------------------------------------------------
# benchmark and pre-registration
# ----------------------------------------------------------------------------------------------
def _cmd_mt_bench(args: argparse.Namespace) -> int:
    from telugu_asr.mt.bench import bench
    from telugu_asr.quant.dynamic import count_parameters, model_size_mb

    _set_threads(args.threads)
    cfg = _cfg(args)
    rows = _texts_with_ids(args.input)[: args.limit] if args.limit else _texts_with_ids(args.input)
    inputs = _mt_inputs([t for _, t in rows], cfg, args)
    inner = _inner(cfg, args.model_id)
    res = bench(inner.translate_batch, inputs, batch_size=args.bench_batch_size, warmup=args.warmup).to_dict()
    res.update(
        {
            "model_id": args.model_id or cfg.mt.model_ids[cfg.mt.target],
            "int8": cfg.mt.quantize_int8,
            "num_beams": cfg.mt.num_beams,
            "params": count_parameters(inner.model),
            "size_mb": round(model_size_mb(inner.model), 1),
        }
    )
    _write_json(Path(args.out), res)
    print(
        f"{res['model_id']}: p50 {res['p50_ms']:.0f} ms / batch of {res['batch_size']}, "
        f"{res['sentences_per_s']:.2f} sent/s, peak RSS {res['peak_rss_mb']} MB -> {args.out}"
    )
    return 0


def _cmd_prereg(args: argparse.Namespace) -> int:
    from telugu_asr.eval.prereg import check_prereg, to_markdown

    result = check_prereg(load_yaml(args.config), args.root)
    md = to_markdown(result)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(md, encoding="utf-8")
        _write_json(Path(args.out).with_suffix(".json"), result)
    print(md)
    return 0


def _cmd_mt_testset(args: argparse.Namespace) -> int:
    """Parallel text files (one sentence per line, e.g. IN22 / FLORES exports) -> test-set JSONL."""
    src = Path(args.src).read_text(encoding="utf-8").splitlines()
    ref = Path(args.ref).read_text(encoding="utf-8").splitlines()
    if len(src) != len(ref):
        print(f"line counts differ: {args.src} has {len(src)}, {args.ref} has {len(ref)}", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for i, (s, r) in enumerate(zip(src, ref, strict=True), start=1):
            row: dict[str, Any] = {"id": f"{args.id_prefix}{i}", "src": s.strip(), "ref": r.strip()}
            if args.group:
                row["group"] = args.group
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(src)} pairs -> {out}")
    return 0


# ----------------------------------------------------------------------------------------------
# parser
# ----------------------------------------------------------------------------------------------
_IT2_EN = "ai4bharat/indictrans2-indic-en-dist-200M"


def _mt_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default="configs/pipeline.yaml")
    p.add_argument("--target", choices=["en", "hi"])
    p.add_argument("--model-id", dest="model_id", help="override mt.model_ids[target] (HF id or local dir)")
    p.add_argument("--num-beams", dest="num_beams", type=int)
    p.add_argument("--batch-size", dest="batch_size", type=int, help="MT batch size")
    p.add_argument("--int8", action="store_true", help="torch dynamic INT8 (CPU)")
    p.add_argument("--canonicalize-nasals", action="store_true", help="E8: nasal + virama -> anusvara")
    p.add_argument("--rejoin-suffixes", action="store_true", help="E8: re-attach detached bound suffixes")


def register(sub: Any) -> None:
    t = sub.add_parser("tokstats", help="E1 tokenizer diagnostics")
    t.add_argument("--input", action="append", required=True, help="manifest/test-set JSONL or text file")
    t.add_argument("--group-by", default="dialect", help="JSONL field to group by (empty: file name)")
    t.add_argument("--model-id", default=_IT2_EN)
    t.add_argument("--src-lang", default="tel_Telu")
    t.add_argument("--tgt-lang", default="eng_Latn")
    t.add_argument("--reference-group", default="D1")
    t.add_argument("--limit", type=int)
    t.add_argument("--out-dir", required=True)
    t.set_defaults(fn=_cmd_tokstats)

    p = sub.add_parser("probe", help="E2/E6 morphology or glossary probes")
    _mt_common(p)
    p.add_argument("--probes", required=True)
    p.add_argument("--glossary", help="glossary TSV (E2); enables --suffix-modes")
    p.add_argument("--suffix-modes", default="none,attach,separate,swallow")
    p.add_argument("--hypotheses", help="score existing translations ({id, hyp} JSONL) instead of running MT")
    p.add_argument("--compare-to", help="earlier probe JSON report: writes category deltas (E6 guard)")
    p.add_argument("--out-dir", required=True)
    p.set_defaults(fn=_cmd_probe)

    e = sub.add_parser("mt-eval", help="chrF++/BLEU with CIs, per-dialect gap, paired deltas")
    _mt_common(e)
    e.add_argument("--test-set", required=True, help="JSONL {id, src, ref, dialect, speaker} or TSV")
    e.add_argument("--group-by", default="dialect")
    e.add_argument("--glossary")
    e.add_argument("--hypotheses", help="score existing translations instead of running MT")
    e.add_argument("--compare-to", help="baseline translations JSONL: paired delta = this - baseline")
    e.add_argument("--n-boot", type=int, default=1000)
    e.add_argument("--seed", type=int, default=13)
    e.add_argument("--limit", type=int)
    e.add_argument("--out-dir", required=True)
    e.set_defaults(fn=_cmd_mt_eval)

    tv = sub.add_parser("trim-vocab", help="E4 vocabulary trimming")
    tv.add_argument("--model-id", default=_IT2_EN)
    tv.add_argument("--corpus", action="append", required=True, help="Telugu source text (txt or JSONL)")
    tv.add_argument("--target-corpus", action="append", help="target-language text (te->hi target trimming)")
    tv.add_argument("--heldout", action="append", help="held-out Telugu text for coverage")
    tv.add_argument("--min-count", type=int, default=1)
    tv.add_argument("--no-keep-ascii", action="store_true")
    tv.add_argument("--src-lang", default="tel_Telu")
    tv.add_argument("--tgt-lang", default="eng_Latn")
    tv.add_argument("--out-dir", required=True)
    tv.set_defaults(fn=_cmd_trim_vocab)

    vf = sub.add_parser("trim-verify", help="E4 identical-output check")
    _mt_common(vf)
    vf.add_argument("--base-model", default=_IT2_EN)
    vf.add_argument("--trimmed-model", required=True)
    vf.add_argument("--input", required=True)
    vf.add_argument("--limit", type=int)
    vf.add_argument("--out", required=True)
    vf.set_defaults(fn=_cmd_trim_verify)

    ms = sub.add_parser("make-student", help="E5 shallow-decoder student")
    ms.add_argument("--model-id", default=_IT2_EN)
    ms.add_argument("--decoder-layers", type=int, required=True)
    ms.add_argument("--encoder-layers", type=int)
    ms.add_argument("--strategy", choices=["spread", "bottom", "top"], default="spread")
    ms.add_argument("--out-dir", required=True)
    ms.set_defaults(fn=_cmd_make_student)

    dd = sub.add_parser("distill-data", help="teacher translations for KD / pseudo-references")
    _mt_common(dd)
    dd.add_argument("--teacher-id", default="ai4bharat/indictrans2-indic-en-1B")
    dd.add_argument("--input", required=True)
    dd.add_argument("--field", help="JSONL field holding the source text (default text/src)")
    dd.add_argument("--chunk", type=int, default=256)
    dd.add_argument("--limit", type=int)
    dd.add_argument("--out", required=True)
    dd.set_defaults(fn=_cmd_distill_data)

    ap = sub.add_parser("asr-pairs", help="ASR hypotheses + translations of gold transcripts")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--hypotheses", required=True)
    ap.add_argument("--translations", required=True, help="distill-data output for the gold transcripts")
    ap.add_argument("--include-clean", action="store_true", help="also emit gold-transcript pairs")
    ap.add_argument("--out", required=True)
    ap.set_defaults(fn=_cmd_asr_pairs)

    tr = sub.add_parser("mt-train", help="E3/E5 LoRA or full training")
    tr.add_argument("--config", default="configs/finetune.yaml")
    tr.add_argument("--set", action="append", default=[], help="override, e.g. --set method=full")
    tr.set_defaults(fn=_cmd_mt_train)

    ml = sub.add_parser("merge-lora", help="fold a LoRA adapter into the base weights")
    ml.add_argument("--base-model", default=_IT2_EN)
    ml.add_argument("--adapter", required=True)
    ml.add_argument("--out-dir", required=True)
    ml.set_defaults(fn=_cmd_merge_lora)

    so = sub.add_parser("soup", help="interpolate original and fine-tuned weights")
    so.add_argument("--base-model", default=_IT2_EN)
    so.add_argument("--tuned-model", required=True)
    so.add_argument("--weight", type=float, default=0.5, help="0 = original, 1 = fine-tuned")
    so.add_argument("--out-dir", required=True)
    so.set_defaults(fn=_cmd_soup)

    mb = sub.add_parser("mt-bench", help="CPU latency benchmark")
    _mt_common(mb)
    mb.add_argument("--input", required=True)
    mb.add_argument("--limit", type=int, default=200)
    mb.add_argument("--bench-batch-size", type=int, default=1)
    mb.add_argument("--warmup", type=int, default=3)
    mb.add_argument("--threads", type=int)
    mb.add_argument("--out", required=True)
    mb.set_defaults(fn=_cmd_mt_bench)

    ts = sub.add_parser("mt-testset", help="parallel text files -> test-set JSONL")
    ts.add_argument("--src", required=True, help="source sentences, one per line")
    ts.add_argument("--ref", required=True, help="reference translations, same line order")
    ts.add_argument("--group", help="group label for every row (e.g. the benchmark name)")
    ts.add_argument("--id-prefix", default="", help="prefix for line-number ids")
    ts.add_argument("--out", required=True)
    ts.set_defaults(fn=_cmd_mt_testset)

    pr = sub.add_parser("prereg", help="check results against pre-registered criteria")
    pr.add_argument("--config", default="configs/mt_experiments.yaml")
    pr.add_argument("--root", default=".")
    pr.add_argument("--out", help="write Markdown (+ .json) here")
    pr.set_defaults(fn=_cmd_prereg)
