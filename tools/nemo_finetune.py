"""Track M runner: fine-tune and decode the Telugu-only IndicConformer in AI4Bharat's NeMo fork.

Runs in the separate NeMo environment (Linux / WSL / Colab), not in this repo's venv:

    python tools/nemo_finetune.py runs/ablation/M/r4/job.json \
        --nemo models/indicconformer_stt_te_hybrid_rnnt_large.nemo --path-map "D:\\data\\=/mnt/d/data/"

Job files come from `telugu-asr ablation nemo-plan`. The output (hyps.jsonl + meta.json + train_log.jsonl in the
job's out_dir) has the same layout as Track V, so `telugu-asr ablation analyze` and the dashboard read it unchanged.
Same compute-matching rules: exactly `steps` optimizer steps at effective batch 16, no validation-based selection.

NOT YET RUN. The checkpoint (access granted 2026-11-27) is at models/indicconformer_stt_te_hybrid_rnnt_large.nemo
(120M-parameter Conformer-L, hybrid CTC-RNNT, MIT). The fork is installed with
`git clone https://github.com/AI4Bharat/NeMo && cd NeMo && git checkout nemo-v2 && bash reinstall.sh`.
Check the zero-shot job (zs) first, then r4 end to end, before launching the rest.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any


def _remap(manifest: str, mapping: list[tuple[str, str]], tmp: Path) -> str:
    """Rewrite audio paths (e.g. Windows drive -> /mnt/d) into a temporary NeMo-readable manifest."""
    if not mapping:
        return manifest
    out = tmp / Path(manifest).name
    with open(manifest, encoding="utf-8") as src, out.open("w", encoding="utf-8") as dst:
        for line in src:
            row = json.loads(line)
            p = row["audio_filepath"]
            for old, new in mapping:
                if p.startswith(old):
                    p = new + p[len(old) :]
            row["audio_filepath"] = p.replace("\\", "/")
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
    return str(out)


def _text(h: Any) -> str:
    if isinstance(h, (list, tuple)):  # hybrid models may return (best, all) or nested lists
        h = h[0]
    return str(getattr(h, "text", h))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("--nemo", help="local .nemo checkpoint (overrides the job's checkpoint)")
    ap.add_argument("--path-map", action="append", default=[], help="OLD=NEW audio path prefix rewrite")
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--precision", default="bf16-mixed")
    args = ap.parse_args()

    import lightning.pytorch as pl  # NeMo 2.x; use `import pytorch_lightning as pl` on NeMo 1.x
    import nemo.collections.asr as nemo_asr
    from omegaconf import open_dict

    job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    out = Path(job["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    mapping = [tuple(m.split("=", 1)) for m in args.path_map]
    tmp = Path(tempfile.mkdtemp())
    ckpt = args.nemo or job["checkpoint"]
    model = (
        nemo_asr.models.ASRModel.restore_from(ckpt)
        if ckpt.endswith(".nemo")
        else nemo_asr.models.ASRModel.from_pretrained(ckpt)
    )
    meta: dict[str, Any] = {
        "track": "M",
        "arm": job["arm"],
        "steps": job["steps"],
        "status": "running",
        "label": f"IndicConformer-te {job['arm']}",
        "checkpoint": ckpt,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if job["train_manifest"] and job["steps"] > 0:
        rows = [json.loads(x) for x in open(job["train_manifest"], encoding="utf-8")]
        meta["hours"] = round(sum(r["duration"] for r in rows) / 3600, 3)
        accum = max(1, int(job["effective_batch"]) // args.micro_batch)
        with open_dict(model.cfg):
            ds = model.cfg.train_ds
            ds.manifest_filepath = _remap(job["train_manifest"], mapping, tmp)
            ds.batch_size = args.micro_batch
            ds.shuffle = True
            ds.is_tarred = False
            ds.max_duration = 30.0
            model.cfg.optim.lr = float(job["lr"])
            model.cfg.optim.sched = {
                "name": "CosineAnnealing",
                "warmup_steps": 250,
                "min_lr": 1e-6,
                "max_steps": int(job["steps"]),
            }
        model.setup_training_data(model.cfg.train_ds)
        model.setup_optimization(model.cfg.optim)
        pl.seed_everything(int(job["seed"]))
        trainer = pl.Trainer(
            devices=1,
            accelerator="gpu",
            max_steps=int(job["steps"]),
            accumulate_grad_batches=accum,
            precision=args.precision,
            limit_val_batches=0,
            num_sanity_val_steps=0,
            enable_checkpointing=False,
            logger=False,
            gradient_clip_val=1.0,
            log_every_n_steps=25,
        )
        model.set_trainer(trainer)
        t0 = time.time()
        trainer.fit(model)
        meta["train_wall_s"] = time.time() - t0
        model.save_to(str(out / "model.nemo"))
    else:
        meta["hours"] = 0.0

    model.eval()
    decoder = job.get("decoder", "rnnt")
    if hasattr(model, "cur_decoder"):  # AI4Bharat fork (model card): the hybrid model switches decoders this way
        model.cur_decoder = decoder
    elif hasattr(model, "change_decoding_strategy"):  # upstream NeMo
        try:
            model.change_decoding_strategy(decoder_type=decoder)
        except TypeError:
            pass
    slice_rows = [json.loads(x) for x in open(_remap(job["eval_manifest"], mapping, tmp), encoding="utf-8")]
    t0 = time.time()
    paths = [r["audio_filepath"] for r in slice_rows]
    try:  # the fork's multilingual-aware transcribe takes the language id; upstream rejects the keyword
        hyps = model.transcribe(paths, batch_size=16, language_id=job.get("language_id", "te"))
    except TypeError:
        hyps = model.transcribe(paths, batch_size=16)
    if isinstance(hyps, tuple):
        hyps = hyps[0]
    with (out / "hyps.jsonl").open("w", encoding="utf-8") as fh:
        for r, h in zip(slice_rows, hyps, strict=True):
            fh.write(json.dumps({"id": r["id"], "hyp": _text(h)}, ensure_ascii=False) + "\n")
    meta.update({"status": "done", "decode_wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{job['arm']}: done -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
