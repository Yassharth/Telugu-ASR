"""Track M runner: fine-tune and decode the Telugu-only IndicConformer in AI4Bharat's NeMo fork.

Runs in the separate NeMo environment (WSL / Linux), not in this repo's venv. From the repo root:

    ~/nemo-env/bin/python tools/nemo_finetune.py runs/ablation/M/r4/job.json \
        --nemo ~/models/indicconformer_stt_te_hybrid_rnnt_large.nemo --path-map "D:\\=/mnt/d/"

Job files come from `telugu-asr ablation nemo-plan`. The output (hyps.jsonl, hyps_dev.jsonl, meta.json and
train_log.jsonl in the job's out_dir) has the same layout as Track V, so `telugu-asr ablation analyze` and the
dashboard read it unchanged. Same compute-matching rules: exactly `steps` optimizer steps at effective batch 16,
no validation-based selection.

The fork (github.com/AI4Bharat/NeMo, branch nemo-v2) is NeMo 1.23. It uses `pytorch_lightning`, switches the
hybrid decoder with `model.cur_decoder`, takes `language_id` in `transcribe`, and reads a `lang` field from each
manifest row, which this runner adds.

    --slice dev                decode an existing arm (or the zero-shot checkpoint) on the dev slice; never trains
    --steps N --out-dir DIR    smoke test: train N steps into DIR (keep it outside runs/ablation)
    --model-dir DIR            keep the trained model.nemo (~0.5 GB per arm) under DIR, e.g. on a roomier drive, as
                               DIR/<out_dir without its leading runs/>/model.nemo; the small outputs stay in out_dir
    --decoder ctc              decode only, with the hybrid's CTC head instead of the job's decoder; never trains.
                               Writes hyps_ctc.jsonl (test slice) or hyps_dev_ctc.jsonl, which the ablation analysis
                               does not read; used to pick the CTC-only edge model (docs/EDGE.md)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path
from typing import Any

SLICE_KEYS = {"test": "eval_manifest", "dev": "dev_manifest"}
DEFAULT_DEV = "data/ablation/slice_dev.jsonl"


def _posix(p: str) -> str:
    """Job files written on Windows carry backslashes; repo-relative paths work on both sides with '/'."""
    return p.replace("\\", "/")


def _remap(manifest: str, mapping: list[tuple[str, str]], lang: str, tmp: Path) -> str:
    """Rewrite audio paths (e.g. D:\\ -> /mnt/d/) and add the `lang` field, into a temporary NeMo manifest."""
    out = tmp / Path(manifest).name
    with open(_posix(manifest), encoding="utf-8") as src, out.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            p = row["audio_filepath"]
            for old, new in mapping:
                if p.startswith(old):
                    p = new + p[len(old) :]
                    break
            row["audio_filepath"] = p.replace("\\", "/")
            row.setdefault("lang", lang)
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
    return str(out)


def _model_path(out: Path, model_dir: str | None) -> Path:
    """Where the trained model lives: out/model.nemo, or the same layout under --model-dir minus the runs/ prefix."""
    if not model_dir:
        return out / "model.nemo"
    rel = out.relative_to("runs") if out.parts[:1] == ("runs",) else Path(out.name)
    return Path(model_dir) / rel / "model.nemo"


def _rows(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def _slice_sha(rows: list[dict[str, Any]]) -> str:
    """Same identity as telugu_asr.ablation.design.slice_hash: sha256 of the sorted ids, one per line."""
    return hashlib.sha256("\n".join(sorted(str(r["id"]) for r in rows)).encode("utf-8")).hexdigest()


def _text(h: Any) -> str:
    if isinstance(h, (list, tuple)):  # hybrid models may return (best, all) or nested lists
        h = h[0] if h else ""
    return str(getattr(h, "text", h))


def _lightning(model: Any) -> Any:
    """The Lightning package the model is built on: `pytorch_lightning` (NeMo 1.x) or `lightning.pytorch` (2.x)."""
    try:
        import pytorch_lightning as pl

        if isinstance(model, pl.LightningModule):
            return pl
    except ImportError:
        pass
    import lightning.pytorch as pl

    return pl


def _train_log(pl: Any, path: Path, total: int) -> Any:
    """Callback writing train_log.jsonl in Track V's format (step, loss, loss_ema, lr, elapsed_s, eta_s)."""

    class TrainLog(pl.Callback):  # type: ignore[misc, name-defined]
        def __init__(self) -> None:
            self.t0 = time.time()
            self.ema: float | None = None
            self.last = -1
            self.fh = path.open("w", encoding="utf-8")

        def on_train_batch_end(self, trainer: Any, pl_module: Any, outputs: Any, batch: Any, batch_idx: int) -> None:
            loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
            if loss is None:
                return
            val = float(loss.detach().float().item() if hasattr(loss, "detach") else loss)
            self.ema = val if self.ema is None else 0.98 * self.ema + 0.02 * val
            step = int(trainer.global_step)
            if step == self.last or (step % 25 and step != total):
                return
            self.last = step
            elapsed = time.time() - self.t0
            lr = float(trainer.optimizers[0].param_groups[0]["lr"]) if trainer.optimizers else None
            rec = {
                "step": step,
                "loss": val,
                "loss_ema": self.ema,
                "lr": lr,
                "elapsed_s": elapsed,
                "eta_s": elapsed / max(step, 1) * (total - step),
            }
            self.fh.write(json.dumps(rec) + "\n")
            self.fh.flush()

        def on_train_end(self, trainer: Any, pl_module: Any) -> None:
            self.fh.close()

    return TrainLog()


def main() -> int:
    ap = argparse.ArgumentParser(description="Track M: fine-tune and decode IndicConformer-te (AI4Bharat NeMo fork)")
    ap.add_argument("job")
    ap.add_argument("--nemo", help="local .nemo checkpoint: the zero-shot model and every arm's starting point")
    ap.add_argument("--path-map", action="append", default=[], help="OLD=NEW audio path prefix, e.g. 'D:\\=/mnt/d/'")
    ap.add_argument("--slice", choices=sorted(SLICE_KEYS), default="test", help="dev: decode only, never train")
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--decode-batch", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--precision", default="bf16-mixed")
    ap.add_argument("--steps", type=int, help="smoke test: train this many steps instead (needs --out-dir)")
    ap.add_argument("--out-dir", help="smoke test: write here instead of the job's out_dir")
    ap.add_argument("--model-dir", help="keep trained .nemo files under this directory instead of the out_dir")
    ap.add_argument("--force", action="store_true", help="rerun an arm whose meta says done")
    ap.add_argument("--decoder", choices=["rnnt", "ctc"], help="decode only, with this head instead of the job's")
    args = ap.parse_args()
    if (args.steps is None) != (args.out_dir is None):
        ap.error("--steps and --out-dir go together: a smoke test never writes into the arm's directory")
    if args.decoder and args.steps is not None:
        ap.error("--decoder decodes an existing arm; it does not combine with a smoke test")

    import nemo.collections.asr as nemo_asr
    import torch
    from omegaconf import open_dict

    job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    out = Path(_posix(args.out_dir or job["out_dir"]))
    out.mkdir(parents=True, exist_ok=True)
    steps = int(args.steps if args.steps is not None else job["steps"])
    lang = job.get("language_id", "te")
    decoder = args.decoder or job.get("decoder", "rnnt")
    alt = decoder != job.get("decoder", "rnnt")  # a second decoder's outputs sit beside the arm's, never replace them
    mapping = [(a, b) for a, b in (m.split("=", 1) for m in args.path_map)]
    tmp = Path(tempfile.mkdtemp())
    meta_path = out / "meta.json"
    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    trained = _model_path(out, args.model_dir)
    base = args.nemo or job["checkpoint"]
    # A monolingual checkpoint names its language (..._stt_te_..., ..._stt_hi_...): refuse to run one language's arm on
    # another language's checkpoint.
    named = [code for code in base.replace("/", "_").split("_") if code in {"te", "hi", "mr", "bn", "kn", "ta", "ml"}]
    if named and lang not in named:
        raise SystemExit(f"{job['arm']}: job language {lang!r} but checkpoint {base} is for {named[0]!r}")

    def save_meta() -> None:
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    def restore(ckpt: str) -> Any:
        if ckpt.endswith(".nemo"):
            return nemo_asr.models.ASRModel.restore_from(ckpt, map_location=torch.device("cuda"))
        return nemo_asr.models.ASRModel.from_pretrained(ckpt, map_location=torch.device("cuda"))

    if args.slice == "test" and not alt:
        if meta.get("status") == "done" and not args.force:
            print(f"{job['arm']}: done, skipping (pass --force to rerun)")
            return 0
        model = restore(base)
        meta.update(
            {
                "track": "M",
                "arm": job["arm"],
                "steps": steps,
                "status": "running",
                "label": f"IndicConformer-te {job['arm']}",
                "checkpoint": base,
                "decoder": decoder,
                "language_id": lang,
                "lr": float(job["lr"]),
                "effective_batch": int(job["effective_batch"]),
                "micro_batch": args.micro_batch,
                "precision": args.precision,
                "smoke": args.steps is not None,
                "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
        save_meta()
        if job["train_manifest"] and steps > 0:
            rows = _rows(_posix(job["train_manifest"]))
            meta["hours"] = round(sum(r["duration"] for r in rows) / 3600, 3)
            meta["n_train"] = len(rows)
            accum = max(1, int(job["effective_batch"]) // args.micro_batch)
            pl = _lightning(model)
            pl.seed_everything(int(job["seed"]))
            log_cb = _train_log(pl, out / "train_log.jsonl", steps)
            trainer = pl.Trainer(
                devices=1,
                accelerator="gpu",
                max_steps=steps,
                accumulate_grad_batches=accum,
                precision=args.precision,
                limit_val_batches=0,
                num_sanity_val_steps=0,
                enable_checkpointing=False,
                enable_progress_bar=False,
                logger=False,
                gradient_clip_val=1.0,
                callbacks=[log_cb],
            )
            model.set_trainer(trainer)
            if args.precision.startswith("bf16"):
                # numba has no bfloat16, and NeMo hands the bf16 joint straight to its numba RNNT kernels unless the
                # loss forces float32. Force it: the loss runs in fp32 via NeMo's own upcast path, the model in bf16.
                from nemo.collections.asr.losses.rnnt import RNNTLoss

                forced = 0
                for mod in model.modules():
                    if isinstance(mod, RNNTLoss):
                        mod._force_float32 = True
                        forced += 1
                meta["rnnt_loss_fp32"] = forced
            # The fork's per-language ("multisoftmax") decoders unpack a language id from every training batch.
            multisoftmax = "multisoftmax" in (model.cfg.get("decoder") or {})
            meta["multisoftmax"] = multisoftmax
            with open_dict(model.cfg):
                model.cfg.train_ds = {
                    **(model.cfg.get("train_ds") or {}),
                    "manifest_filepath": _remap(job["train_manifest"], mapping, lang, tmp),
                    "sample_rate": int(model.cfg.get("sample_rate", 16000)),
                    "batch_size": args.micro_batch,
                    "shuffle": True,
                    "is_tarred": False,
                    "tarred_audio_filepaths": None,
                    "is_concat": False,  # the checkpoint was trained on temperature-sampled concatenated manifests
                    "max_duration": 30.0,
                    "min_duration": 0.1,
                    "num_workers": args.num_workers,
                    "pin_memory": True,
                    "use_lhotse": False,
                    "return_language_id": multisoftmax,
                }
                model.cfg.optim.lr = float(job["lr"])
                model.cfg.optim.sched = {
                    "name": "CosineAnnealing",
                    "warmup_steps": min(250, max(1, steps // 10)),
                    "min_lr": 1e-6,
                    "max_steps": steps,
                }
            model.setup_training_data(model.cfg.train_ds)
            model.setup_optimization(model.cfg.optim)
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            trainer.fit(model)
            meta["train_wall_s"] = time.time() - t0
            meta["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
            meta["final_loss_ema"] = log_cb.ema
            trained.parent.mkdir(parents=True, exist_ok=True)
            model.save_to(str(trained))
            meta["model_path"] = str(trained)
            meta["status"] = "trained"
            save_meta()
        else:
            meta["hours"] = 0.0
    else:
        # The model is wherever this arm's training put it: --model-dir now, or out_dir for arms trained before it.
        found = next((p for p in (trained, out / "model.nemo") if p.exists()), None)
        if job["train_manifest"] and found is None:
            raise SystemExit(f"{job['arm']}: no trained model at {trained}; run the test slice (which trains) first")
        model = restore(str(found) if job["train_manifest"] else base)

    model.eval()
    if hasattr(model, "cur_decoder"):  # AI4Bharat fork: the hybrid model switches decoders this way
        model.cur_decoder = decoder
    elif hasattr(model, "change_decoding_strategy"):  # upstream NeMo
        try:
            model.change_decoding_strategy(decoder_type=decoder)
        except TypeError:
            pass
    manifest = job.get(SLICE_KEYS[args.slice]) or (DEFAULT_DEV if args.slice == "dev" else None)
    if manifest is None:
        raise SystemExit(f"job has no {SLICE_KEYS[args.slice]}")
    slice_rows = _rows(_remap(manifest, mapping, lang, tmp))
    paths = [r["audio_filepath"] for r in slice_rows]
    t0 = time.time()
    try:  # the fork's transcribe takes the language id; upstream rejects the keyword
        hyps = model.transcribe(paths, batch_size=args.decode_batch, language_id=lang)
    except TypeError:
        hyps = model.transcribe(paths, batch_size=args.decode_batch)
    if isinstance(hyps, tuple):
        hyps = hyps[0]
    stem = "hyps" if args.slice == "test" else f"hyps_{args.slice}"
    final = out / (f"{stem}_{decoder}.jsonl" if alt else f"{stem}.jsonl")
    part = final.with_name(final.name + ".part")
    with part.open("w", encoding="utf-8") as fh:
        for r, h in zip(slice_rows, hyps, strict=True):
            fh.write(json.dumps({"id": r["id"], "hyp": _text(h)}, ensure_ascii=False) + "\n")
    part.replace(final)
    wall = time.time() - t0
    finished = time.strftime("%Y-%m-%d %H:%M:%S")
    meta.setdefault("slices", {})[f"{args.slice}_{decoder}" if alt else args.slice] = {
        "file": final.name,
        "n": len(slice_rows),
        "sha256": _slice_sha(slice_rows),
        "decode_wall_s": wall,
        "finished": finished,
        "decoder": decoder,
    }
    if args.slice == "test" and not alt:
        meta.update({"status": "done", "decode_wall_s": wall, "decoded": len(slice_rows), "finished": finished})
    save_meta()
    print(f"{job['arm']}: {args.slice} slice decoded ({len(slice_rows)} clips, {wall:.0f} s) -> {final}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
