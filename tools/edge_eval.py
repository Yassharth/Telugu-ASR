"""Choose and score the CTC-only edge model (docs/EDGE.md). Runs in the project venv.

    python tools/edge_eval.py select --config configs/ablation.yaml       # -> <root>/edge/selection.json
    python tools/edge_eval.py score  --manifest M hyps_a.jsonl hyps_b.jsonl [--json out.json]

`select` applies the rule fixed in docs/EDGE.md before any CTC result existed: among the Track M arms (zero-shot
included) whose CTC head was decoded on the whole dev slice (hyps_dev_ctc.jsonl, from tools/nemo_finetune.py
--decoder ctc), ship the one with the lowest pooled dev WER; a tie goes to fewer training steps. The test slice is
decoded only for the chosen arm, after the choice. The sealed test set is never decoded.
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
    args = ap.parse_args()
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
