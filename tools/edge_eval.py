"""Choose and score the CTC-only edge model (docs/EDGE.md). Runs in the project venv.

    python tools/edge_eval.py select  --config configs/ablation.yaml       # -> <root>/edge/selection.json
    python tools/edge_eval.py score   --manifest M hyps_a.jsonl hyps_b.jsonl [--json out.json]
    python tools/edge_eval.py compare --config configs/ablation.yaml --edge DIR --slice test|dev [--json out.json]

`select` applies the rule fixed in docs/EDGE.md before any CTC result existed: among the Track M arms (zero-shot
included) whose CTC head was decoded on the whole dev slice (hyps_dev_ctc.jsonl, from tools/nemo_finetune.py
--decoder ctc), ship the one with the lowest pooled dev WER; a tie goes to fewer training steps. The test slice is
decoded only for the chosen arm, after the choice. The sealed test set is never decoded.

`compare` puts the edge model next to the off-the-shelf model and the best fine-tuned model, under one paired
speaker bootstrap (stratified by dialect, the analysis's settings), and splits the gap into steps: fine-tuning,
dropping the RNNT decoder, ONNX export, int8 quantisation and the sherpa-onnx runtime. These are descriptive
comparisons, not pre-registered rules; which rows and contrasts are reported was fixed in docs/EDGE.md first.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import yaml

from telugu_asr.data.manifest import Utterance, read_hypotheses, read_manifest
from telugu_asr.eval.metrics import word_counts

RULE = (
    "lowest pooled CTC WER on the dev slice among Track M arms (zero-shot included) decoded on every dev clip; "
    "ties go to fewer training steps. Fixed in docs/EDGE.md on 2026-12-03 before any CTC dev decode."
)


def pooled_wer(utts: list[Utterance], hyps: dict[str, str]) -> float:
    e = n = 0
    for u in utts:
        c = word_counts(u.text, hyps.get(u.id, ""))
        e += c.errors
        n += c.ref_len
    return 100.0 * e / max(n, 1)


def cmd_select(args: argparse.Namespace) -> int:
    from telugu_asr.ablation import TRACK_ARMS

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    root = Path(cfg.get("root") or "runs/ablation")
    lang = str(cfg.get("language", "te"))
    utts = read_manifest(cfg["dev_slice"]["out"])
    ids = {u.id for u in utts}
    arms = cfg["tracks"]["M"].get("arms") or TRACK_ARMS["M"]
    rows: list[dict[str, Any]] = []
    for arm in arms:
        d = root / "M" / arm
        ctc, rnnt, meta_p = d / "hyps_dev_ctc.jsonl", d / "hyps_dev.jsonl", d / "meta.json"
        if not ctc.exists():
            continue
        hyps = read_hypotheses(ctc)
        if not ids <= set(hyps):
            print(f"{arm}: CTC decode covers {len(ids & set(hyps))}/{len(ids)} dev clips, skipped")
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
        rows.append(
            {
                "arm": arm,
                "ctc_dev_wer": round(pooled_wer(utts, hyps), 3),
                "rnnt_dev_wer": round(pooled_wer(utts, read_hypotheses(rnnt)), 3) if rnnt.exists() else None,
                "steps": int(meta.get("steps") or 0),
                "lr": meta.get("lr"),
                "hours": meta.get("hours"),
                "model_path": meta.get("model_path"),  # None for zero-shot: the base checkpoint
            }
        )
    if not rows:
        raise SystemExit(f"no arm under {root}/M has a complete hyps_dev_ctc.jsonl")
    rows.sort(key=lambda r: (r["ctc_dev_wer"], r["steps"], r["arm"]))
    win = rows[0]
    out = Path(args.out or root / "edge" / "selection.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    sel = {
        "language": lang,
        "rule": RULE,
        "dev_slice": cfg["dev_slice"]["out"],
        "dev_clips": len(utts),
        "winner": win["arm"],
        "winner_ctc_dev_wer": win["ctc_dev_wer"],
        "zero_shot_ctc_dev_wer": next((r["ctc_dev_wer"] for r in rows if r["arm"] == "zs"), None),
        "arms": rows,
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    out.write_text(json.dumps(sel, indent=2), encoding="utf-8")
    print(f"{'arm':18s} {'CTC dev':>8s} {'RNNT dev':>9s}")
    for r in rows:
        rn = f"{r['rnnt_dev_wer']:9.2f}" if r["rnnt_dev_wer"] is not None else f"{'-':>9s}"
        print(f"{r['arm']:18s} {r['ctc_dev_wer']:8.2f} {rn}")
    print(f"winner: {win['arm']} (CTC dev WER {win['ctc_dev_wer']:.2f}) -> {out}")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    utts = read_manifest(args.manifest)
    res = {}
    for p in args.hyps:
        hyps = read_hypotheses(p)
        missing = sum(u.id not in hyps for u in utts)
        res[Path(p).name] = {"wer": round(pooled_wer(utts, hyps), 3), "clips": len(utts), "missing": missing}
        print(f"{res[Path(p).name]['wer']:6.2f}  {p}" + (f"  ({missing} clips missing)" if missing else ""))
    if args.json:
        Path(args.json).write_text(json.dumps({"manifest": args.manifest, "scores": res}, indent=2), encoding="utf-8")
    return 0


def best_finetuned(root: Path, arms: list[str], dev_utts: list[Utterance]) -> str:
    """The fine-tuned arm (zero-shot excluded) with the lowest pooled RNNT dev WER; a tie goes to fewer steps."""
    ids = {u.id for u in dev_utts}
    rows = []
    for arm in arms:
        p, meta_p = root / "M" / arm / "hyps_dev.jsonl", root / "M" / arm / "meta.json"
        if arm == "zs" or not p.exists():
            continue
        hyps = read_hypotheses(p)
        if not ids <= set(hyps):
            continue
        steps = int(json.loads(meta_p.read_text(encoding="utf-8")).get("steps") or 0) if meta_p.exists() else 0
        rows.append((pooled_wer(dev_utts, hyps), steps, arm))
    if not rows:
        raise SystemExit(f"no fine-tuned arm under {root}/M has a complete hyps_dev.jsonl")
    return min(rows)[2]


# (key, label) in table order; contrasts are (from, to, label), reported as to - from (negative = "to" is better)
ROWS = [
    ("shelf_rnnt", "Off-the-shelf model, RNNT decoder (as published)"),
    ("shelf_ctc", "Off-the-shelf model, its CTC head"),
    ("ft_rnnt", "Best fine-tuned model, RNNT decoder"),
    ("arm_rnnt", "Shipped arm, RNNT decoder"),
    ("arm_ctc", "Shipped arm, CTC head (NeMo)"),
    ("onnx_fp32", "Edge ONNX fp32 (onnxruntime)"),
    ("onnx_int8", "Edge ONNX int8 (onnxruntime)"),
    ("edge", "Edge ONNX int8 (sherpa-onnx), the release"),
]
HEADLINE = [
    ("shelf_rnnt", "edge", "Edge release vs off-the-shelf model"),
    ("ft_rnnt", "edge", "Edge release vs best fine-tuned model"),
    ("shelf_rnnt", "ft_rnnt", "Best fine-tuned model vs off-the-shelf model"),
    ("shelf_ctc", "edge", "Edge release vs the off-the-shelf model's own CTC head"),
]
STEPS = [
    ("shelf_rnnt", "arm_rnnt", "fine-tuning (shipped arm)"),
    ("arm_rnnt", "arm_ctc", "RNNT decoder -> CTC head"),
    ("arm_ctc", "onnx_fp32", "NeMo -> ONNX export"),
    ("onnx_fp32", "onnx_int8", "fp32 -> int8 quantisation"),
    ("onnx_int8", "edge", "onnxruntime -> sherpa-onnx"),
]


def cmd_compare(args: argparse.Namespace) -> int:
    from telugu_asr.ablation import TRACK_ARMS
    from telugu_asr.ablation.analysis import JointBootstrap, _speaker_matrix

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    root = Path(cfg.get("root") or "runs/ablation")
    arms = cfg["tracks"]["M"].get("arms") or TRACK_ARMS["M"]
    edge = Path(args.edge)
    sel = json.loads((root / "edge" / "selection.json").read_text(encoding="utf-8"))
    win = sel["winner"]
    ft = best_finetuned(root, arms, read_manifest(cfg["dev_slice"]["out"]))
    manifest = cfg["slice"]["out"] if args.slice == "test" else cfg["dev_slice"]["out"]
    utts = read_manifest(manifest)
    stem = "hyps" if args.slice == "test" else "hyps_dev"
    files = {
        "shelf_rnnt": root / "M" / "zs" / f"{stem}.jsonl",
        "shelf_ctc": root / "M" / "zs" / f"{stem}_ctc.jsonl",
        "ft_rnnt": root / "M" / ft / f"{stem}.jsonl",
        "arm_rnnt": root / "M" / win / f"{stem}.jsonl",
        "arm_ctc": root / "M" / win / f"{stem}_ctc.jsonl",
        "onnx_fp32": edge / "eval" / f"{args.slice}_ort_fp32.jsonl",
        "onnx_int8": edge / "eval" / f"{args.slice}_ort_int8.jsonl",
        "edge": edge / "eval" / f"{args.slice}_sherpa_int8.jsonl",
    }
    missing = [k for k, p in files.items() if not p.exists()]
    if missing:
        raise SystemExit("missing hypotheses: " + ", ".join(f"{k} ({files[k]})" for k in missing))
    hyps = {k: read_hypotheses(p) for k, p in files.items()}
    names, groups, e, r, cov = _speaker_matrix(utts, hyps)
    boot = cfg.get("bootstrap") or {}
    jb = JointBootstrap(
        names, groups, e, r, int(boot.get("n_resamples", 2000)), float(boot.get("ci", 0.95)), int(boot.get("seed", 13))
    )
    levels = {k: {"label": lab, "file": str(files[k]), **jb.level(k), "missing": cov[k]["missing"]} for k, lab in ROWS}

    def con(a: str, b: str, lab: str) -> dict[str, Any]:
        c = jb.contrast(a, b)
        return {
            "label": lab,
            "from": a,
            "to": b,
            "delta": c["delta"],
            "ci": list(c["ci"]),
            "p_to_better": c["p_b_better"],
        }

    out = {
        "language": cfg.get("language", "te"),
        "slice": args.slice,
        "manifest": manifest,
        "clips": len(utts),
        "speakers": len(groups),
        "shipped_arm": win,
        "best_finetuned_arm": ft,
        "note": "descriptive comparisons, not pre-registered rules; rows and contrasts fixed in docs/EDGE.md",
        "levels": levels,
        "headline": [con(*h) for h in HEADLINE],
        "steps": [con(*s) for s in STEPS],
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    print(f"{out['language']} {args.slice} slice: {len(utts)} clips; shipped arm {win}, best fine-tuned arm {ft}")
    for k, lab in ROWS:
        lv = levels[k]
        print(f"  {lv['wer']:6.2f} ({lv['ci'][0]:.2f}-{lv['ci'][1]:.2f})  {lab}")
    for title, rows in (("headline", out["headline"]), ("steps", out["steps"])):
        print(f"  {title}:")
        for c in rows:
            print(f"    {c['delta']:+6.2f} ({c['ci'][0]:+.2f} .. {c['ci'][1]:+.2f})  {c['label']}")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Choose and score the CTC-only edge model")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--config", required=True)
    s.add_argument("--out")
    s.set_defaults(fn=cmd_select)
    c = sub.add_parser("score")
    c.add_argument("--manifest", required=True)
    c.add_argument("hyps", nargs="+")
    c.add_argument("--json")
    c.set_defaults(fn=cmd_score)
    m = sub.add_parser("compare")
    m.add_argument("--config", required=True)
    m.add_argument("--edge", required=True, help="the edge release directory (holds eval/<slice>_*.jsonl)")
    m.add_argument("--slice", choices=["test", "dev"], default="test")
    m.add_argument("--json")
    m.set_defaults(fn=cmd_compare)
    args = ap.parse_args()
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
