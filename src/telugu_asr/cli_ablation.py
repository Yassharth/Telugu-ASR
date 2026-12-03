"""``telugu-asr ablation ...``: build the slice and rungs, run Track V arms, analyse every track.

slice      build the 478-clip eval slice (<= 3 clips per test speaker)
rungs      build nested 4/16/64 h + full rungs from the clean train_small pool
plan       print the grid with each arm's status and the command that runs it
run-v      Track V (Whisper-small): train (unless zero-shot) and decode the slice, per arm
nemo-plan  Track M (IndicConformer, NeMo fork): write per-arm job files for tools/nemo_finetune.py
analyze    score all finished arms, judge the pre-registered rules -> runs/ablation/summary.{json,md}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from telugu_asr.config import load_yaml

ROOT = "runs/ablation"  # default output root; a config may set its own (`root:`), e.g. the Hindi replication


def _cfg(args: argparse.Namespace) -> dict[str, Any]:
    return load_yaml(args.config)


def _root(cfg: dict[str, Any]) -> str:
    return str(cfg.get("root") or ROOT)


SLICE_KEYS = {"test": "slice", "dev": "dev_slice"}


def _slice_cfg(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    key = SLICE_KEYS.get(name)
    if not key or key not in cfg:
        raise SystemExit(f"no slice {name!r} in the config (expected one of {sorted(SLICE_KEYS)})")
    return dict(cfg[key])


def _cmd_slice(args: argparse.Namespace) -> int:
    from telugu_asr.ablation.design import build_slice, read_ids, slice_hash
    from telugu_asr.data.manifest import read_manifest, write_manifest

    s = _slice_cfg(_cfg(args), args.which)
    per = s.get("per_speaker")
    utts = build_slice(
        read_manifest(s["source"]),
        None if per is None else int(per),
        int(s["seed"]),
        read_ids(s.get("exclude", [])),
        str(s.get("scheme", "per_speaker")),
    )
    digest = slice_hash(u.id for u in utts)
    pinned = s.get("sha256")
    if pinned and digest != pinned and not args.force:
        print(
            f"refusing to write {s['out']}: the draw hashes to {digest[:12]}, the config pins {pinned[:12]}. "
            "Arms were scored on the pinned slice; a new draw would move clips across the sealed set. "
            "Pass --force only for a deliberately new slice (and give it a new name).",
            file=sys.stderr,
        )
        return 1
    write_manifest(utts, s["out"])
    spk = {u.speaker for u in utts}
    side = {"slice": args.which, "n": len(utts), "n_speakers": len(spk), "sha256": digest, "scheme": s.get("scheme")}
    Path(str(s["out"]) + ".sha256.json").write_text(json.dumps(side, indent=2), encoding="utf-8")
    state = "matches the pinned hash" if pinned == digest else "not pinned yet: copy it into the config"
    print(f"{args.which} slice: {len(utts)} clips from {len(spk)} speakers -> {s['out']}  sha256 {digest} ({state})")
    return 0


def _cmd_rungs(args: argparse.Namespace) -> int:
    from dataclasses import asdict

    from telugu_asr.ablation.design import rung_info, rung_order, take_hours
    from telugu_asr.data.manifest import read_manifest, write_manifest

    cfg = _cfg(args)
    rc = cfg["rungs"]
    pool_path = rc["pool"] if Path(rc["pool"]).exists() else rc["fallback_pool"]
    if pool_path != rc["pool"]:
        print(f"warning: {rc['pool']} not found (run check-audio first); using {pool_path}", file=sys.stderr)
    pool = [u for u in read_manifest(pool_path) if u.duration <= float(rc["max_duration_s"])]
    test_spk = {u.speaker for u in read_manifest(cfg["slice"]["source"])}
    pool = [u for u in pool if u.speaker not in test_spk]
    tcfg = cfg["tracks"]["V"]
    if not args.no_token_filter:  # one rung set for both tracks: drop what Whisper cannot take, everywhere
        from telugu_asr.ablation.whisper import filter_for_whisper

        pool, dropped = filter_for_whisper(
            pool, tcfg["model_id"], tcfg["language"], float(rc["max_duration_s"]), int(tcfg.get("max_new_tokens", 440))
        )
        print(f"token filter: {dropped}")
    order = rung_order(pool, int(rc["seed"]))
    out_dir = Path(rc["out_dir"])
    infos = []
    rungs = {f"{int(h)}h": take_hours(order, float(h)) for h in rc["hours"]}
    if rc.get("include_full", True):
        rungs["full"] = list(order)
    for name, utts in rungs.items():
        write_manifest(utts, out_dir / f"rung_{name}.jsonl")
        info = rung_info(name, utts)
        infos.append(asdict(info))
        print(
            f"rung {name:>5}: {info.hours:7.2f} h  {info.n_utts:6d} clips  {info.n_speakers:5d} speakers  "
            f"{info.per_dialect_hours}"
        )
    meta = {"pool": pool_path, "pool_hours": sum(u.duration for u in pool) / 3600, "rungs": infos}
    (out_dir / "rungs.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return 0


def _arm_spec(cfg: dict[str, Any], arm: str) -> tuple[str | None, int]:
    from telugu_asr.ablation import GRID

    rung, mult = GRID[arm]
    steps = int(cfg["budget"]["steps"])
    if mult > 1:  # every long arm (r64_long, r4_long_lr3e-5, ...) trains long_multiplier x S
        mult = int(cfg["budget"]["long_multiplier"])
    if arm == "r64_long":
        rung = f"{int(cfg['budget']['long_rung'])}h"
    return rung, steps * mult


def _status(track: str, arm: str, root: str = ROOT) -> str:
    meta = Path(root) / track / arm / "meta.json"
    if not meta.exists():
        return "pending"
    return str(json.loads(meta.read_text(encoding="utf-8")).get("status", "?"))


def _cmd_plan(args: argparse.Namespace) -> int:
    from telugu_asr.ablation import TRACK_ARMS

    cfg = _cfg(args)
    root = _root(cfg)
    for track, arms in TRACK_ARMS.items():
        if track not in cfg["tracks"]:
            continue
        print(f"Track {track}: {cfg['tracks'][track]['title']}")
        for arm in arms:
            rung, steps = _arm_spec(cfg, arm)
            cmd = (
                f"telugu-asr ablation --config {args.config} run-v --arm {arm}"
                if track == "V"
                else f"NEMO_ROOT={root} bash tools/run_nemo_wsl.sh {arm}   (WSL; job {root}/M/{arm}/job.json)"
            )
            print(f"  {arm:9s} rung={rung or '-':5s} steps={steps:6d}  [{_status(track, arm, root):8s}]  {cmd}")
    return 0


def _cmd_run_v(args: argparse.Namespace) -> int:
    from telugu_asr.ablation import TRACK_ARMS
    from telugu_asr.ablation import whisper as wh
    from telugu_asr.ablation.design import hours_of, slice_hash
    from telugu_asr.data.manifest import read_manifest

    cfg = _cfg(args)
    root = _root(cfg)
    tcfg = cfg["tracks"]["V"]
    arms = TRACK_ARMS["V"] if args.arm == "all" else [args.arm]
    scfg = _slice_cfg(cfg, args.slice)
    slice_utts = read_manifest(scfg["out"])
    digest = slice_hash(u.id for u in slice_utts)
    if scfg.get("sha256") and digest != scfg["sha256"]:
        raise SystemExit(f"{scfg['out']} hashes to {digest[:12]}, the config pins {scfg['sha256'][:12]}; not decoding")
    for arm in arms:
        out = Path(root) / "V" / arm
        if args.slice != "test":  # extra slice: decode an existing arm only, never train for it
            if arm != "zs" and not (out / "model").exists():
                print(f"V/{arm}: no trained model yet, skipping the {args.slice} slice")
                continue
            done = (out / f"hyps_{args.slice}.jsonl").exists()
            if done and not args.force:
                print(f"V/{arm}: {args.slice} slice already decoded, skipping (pass --force to redo)")
                continue
            model_path = tcfg["model_id"] if arm == "zs" else str(out / "model")
            print(f"V/{arm}: decoding {len(slice_utts)} {args.slice}-slice clips with {model_path}")
            wh.decode(slice_utts, model_path, out, tcfg, None, args.slice, digest)
            continue
        if _status("V", arm, root) == "done" and not args.force:
            print(f"V/{arm}: done, skipping (pass --force to rerun)")
            continue
        rung, steps = _arm_spec(cfg, arm)
        meta: dict[str, Any] = {"track": "V", "arm": arm, "rung": rung, "steps": steps, "label": f"Whisper-small {arm}"}
        if rung is None:
            meta["hours"] = 0.0
            model_path = tcfg["model_id"]
        else:
            utts = read_manifest(Path(cfg["rungs"]["out_dir"]) / f"rung_{rung}.jsonl")
            meta.update({"hours": round(hours_of(utts), 3), "n_train": len(utts)})
            if steps and _status("V", arm, root) in ("trained",) and (out / "model").exists() and not args.force:
                print(f"V/{arm}: model exists, decoding only")
            else:
                print(f"V/{arm}: training {steps} steps on {meta['hours']} h ({len(utts)} clips)")
                meta["label"] = f"Whisper-small {arm} ({tcfg['language']})"
                wh.train(utts, out, tcfg, steps, int(cfg["rungs"]["seed"]), meta)
            model_path = str(out / "model")
        print(f"V/{arm}: decoding {len(slice_utts)} slice clips with {model_path}")
        wh.decode(slice_utts, model_path, out, tcfg, meta, "test", digest)
    return 0


def _cmd_nemo_plan(args: argparse.Namespace) -> int:
    from telugu_asr.ablation import ARM_HPARAMS, TRACK_ARMS

    cfg = _cfg(args)
    root = _root(cfg)
    tcfg = cfg["tracks"]["M"]
    arms = tcfg.get("arms") or TRACK_ARMS["M"]  # a config may run a subset of the grid (the Hindi replication)
    if args.arms:  # write only these job files; arms already trained keep theirs
        unknown = sorted(set(args.arms) - set(arms))
        if unknown:
            raise SystemExit(f"not in this config's Track M arms: {', '.join(unknown)}")
        arms = [a for a in arms if a in args.arms]
    for arm in arms:
        rung, steps = _arm_spec(cfg, arm)
        hp = ARM_HPARAMS.get(arm, {})
        job = {
            "track": "M",
            "arm": arm,
            "checkpoint": args.nemo_path or tcfg["checkpoint"],
            "steps": steps,
            # posix paths: the job is read by the NeMo runner on Linux
            "train_manifest": (Path(cfg["rungs"]["out_dir"]) / f"rung_{rung}.jsonl").as_posix() if rung else None,
            "eval_manifest": cfg["slice"]["out"],
            "dev_manifest": cfg["dev_slice"]["out"],
            "language_id": str(tcfg.get("language_id", "te")),
            "out_dir": f"{root}/M/{arm}",
            "seed": int(hp.get("seed", cfg["rungs"]["seed"])),
            "effective_batch": 16,
            "lr": float(hp.get("lr", args.lr)),
            "decoder": "rnnt",
        }
        p = Path(root) / "M" / arm / "job.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(job, indent=2), encoding="utf-8")
        print(f"wrote {p}")
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    from telugu_asr.ablation.analysis import analyze, to_markdown

    cfg = _cfg(args)
    s = analyze(cfg, _root(cfg))
    out = Path(_root(cfg))
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(to_markdown(s), encoding="utf-8")
    for r in s["rules"]:
        rep = ""
        if r.get("replicates") is not None:
            rep = f"  [predicted {r['predict']}: {'replicates' if r['replicates'] else 'does NOT replicate'}]"
        print(f"{r['id']:3s} {r['verdict']:13s} {r['title']}{rep}")
    print(f"-> {out / 'summary.json'}")
    return 0


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    from telugu_asr.ablation import TRACK_ARMS

    ab = sub.add_parser("ablation", help="ASR fine-tuning ablation (slice, rungs, arms, contrasts)")
    ab.add_argument("--config", default="configs/ablation.yaml")
    s = ab.add_subparsers(dest="ablation_cmd", required=True)
    sl = s.add_parser("slice")
    sl.add_argument("--which", choices=sorted(SLICE_KEYS), default="test")
    sl.add_argument("--force", action="store_true", help="write even if the draw differs from the pinned sha256")
    sl.set_defaults(fn=_cmd_slice)
    r = s.add_parser("rungs")
    r.add_argument("--no-token-filter", action="store_true", help="skip the Whisper label-length filter")
    r.set_defaults(fn=_cmd_rungs)
    s.add_parser("plan").set_defaults(fn=_cmd_plan)
    v = s.add_parser("run-v")
    v.add_argument("--arm", required=True, choices=[*TRACK_ARMS["V"], "all"])
    v.add_argument("--force", action="store_true")
    v.add_argument(
        "--slice", choices=sorted(SLICE_KEYS), default="test", help="dev: decode trained arms on the dev slice only"
    )
    v.set_defaults(fn=_cmd_run_v)
    n = s.add_parser("nemo-plan")
    n.add_argument("--nemo-path", help="local .nemo file (default: the HF checkpoint id)")
    n.add_argument("--lr", type=float, default=1e-4)
    n.add_argument("--arms", nargs="+", help="write job files for these arms only (default: every Track M arm)")
    n.set_defaults(fn=_cmd_nemo_plan)
    s.add_parser("analyze").set_defaults(fn=_cmd_analyze)
