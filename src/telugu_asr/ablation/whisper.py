"""Track V: fine-tune and decode Whisper-small on a data rung, compute-matched.

Every arm trains exactly ``steps`` optimizer steps at the same effective batch, learning-rate schedule
and seed; only the rung (and, for the one long arm, the step count) changes. There is no early
stopping and no checkpoint selection, so nothing is tuned on the test slice: the final weights are
the arm.
"""

from __future__ import annotations

import json
import logging
import math
import random
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from telugu_asr.data.manifest import Utterance

log = logging.getLogger(__name__)


class _Clips:
    """Map-style dataset: audio -> log-mel features, text -> label ids. Picklable for Windows workers."""

    def __init__(self, utts: Sequence[Utterance], model_id: str, language: str, with_labels: bool = True) -> None:
        self.rows = [(u.id, u.audio_filepath, u.text) for u in utts]
        self.model_id, self.language, self.with_labels = model_id, language, with_labels
        self._proc: Any = None

    def _processor(self) -> Any:
        if self._proc is None:
            from transformers import WhisperProcessor

            self._proc = WhisperProcessor.from_pretrained(self.model_id, language=self.language, task="transcribe")
        return self._proc

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, Any]:
        from telugu_asr.audio.io import load_audio

        uid, path, text = self.rows[i]
        proc = self._processor()
        wav = load_audio(path, 16000)
        feats = proc.feature_extractor(wav, sampling_rate=16000, return_tensors="np").input_features[0]
        item: dict[str, Any] = {"id": uid, "input_features": feats.astype(np.float32)}
        if self.with_labels:
            item["labels"] = proc.tokenizer(text).input_ids
        return item


class _Collate:
    def __init__(self, decoder_start_id: int) -> None:
        self.start = decoder_start_id

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        out: dict[str, Any] = {
            "ids": [b["id"] for b in batch],
            "input_features": torch.from_numpy(np.stack([b["input_features"] for b in batch])),
        }
        if "labels" in batch[0]:
            seqs = [b["labels"][1:] if b["labels"] and b["labels"][0] == self.start else b["labels"] for b in batch]
            width = max(len(s) for s in seqs)
            lab = torch.full((len(seqs), width), -100, dtype=torch.long)
            for k, s in enumerate(seqs):
                lab[k, : len(s)] = torch.tensor(s, dtype=torch.long)
            out["labels"] = lab
        return out


class _InfiniteSampler:
    """Reshuffled epochs, forever, from one seed: every arm sees the same stream for the same rung."""

    def __init__(self, n: int, seed: int) -> None:
        self.n, self.seed = n, seed

    def __iter__(self) -> Iterator[int]:
        epoch = 0
        while True:
            order = list(range(self.n))
            random.Random(self.seed + epoch).shuffle(order)
            yield from order
            epoch += 1


def filter_for_whisper(
    utts: Sequence[Utterance], model_id: str, language: str, max_s: float = 30.0, max_tokens: int = 440
) -> tuple[list[Utterance], dict[str, int]]:
    """Drop clips Whisper cannot take: longer than its 30 s window or with too many label tokens."""
    from transformers import WhisperTokenizer

    tok = WhisperTokenizer.from_pretrained(model_id, language=language, task="transcribe")
    keep, too_long, too_many = [], 0, 0
    for u in utts:
        if u.duration > max_s:
            too_long += 1
        elif len(tok(u.text).input_ids) > max_tokens:
            too_many += 1
        else:
            keep.append(u)
    return keep, {"dropped_duration": too_long, "dropped_tokens": too_many}


def _write_meta(out_dir: Path, meta: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def train(
    rung: Sequence[Utterance],
    out_dir: str | Path,
    tcfg: dict[str, Any],
    steps: int,
    seed: int = 13,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Fine-tune for exactly ``steps`` optimizer steps; returns the saved model directory."""
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    out = Path(out_dir)
    meta = dict(meta or {})
    model_id, language = tcfg["model_id"], tcfg["language"]
    micro, accum = int(tcfg["micro_batch"]), int(tcfg["grad_accum"])
    lr, warmup = float(tcfg["lr"]), int(tcfg["warmup_steps"])
    dtype = torch.bfloat16 if tcfg.get("precision", "bf16") == "bf16" else torch.float16
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    proc = WhisperProcessor.from_pretrained(model_id, language=language, task="transcribe")
    model: Any = WhisperForConditionalGeneration.from_pretrained(model_id)
    model = model.to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.generation_config.language = language
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    ds: Any = _Clips(rung, model_id, language)
    workers = int(tcfg.get("num_workers", 4))
    loader: Any = torch.utils.data.DataLoader(
        ds,
        batch_size=micro,
        sampler=_InfiniteSampler(len(ds), seed),
        collate_fn=_Collate(model.config.decoder_start_token_id),
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=device == "cuda",
        prefetch_factor=4 if workers > 0 else None,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(tcfg.get("weight_decay", 0.0)))

    def lr_at(step: int) -> float:  # linear warmup, then linear decay to 0 at the last step
        if step < warmup:
            return lr * (step + 1) / warmup
        return lr * max(0.0, (steps - step) / max(1, steps - warmup))

    meta.update(
        {
            "status": "running",
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "steps": steps,
            "effective_batch": micro * accum,
            "lr": lr,
            "model_id": model_id,
            "device": device,
        }
    )
    _write_meta(out, meta)
    log_f = (out / "train_log.jsonl").open("w", encoding="utf-8")
    model.train()
    it = iter(loader)
    t0 = time.time()
    running = 0.0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        loss_sum = 0.0
        for _ in range(accum):
            batch = next(it)
            feats = batch["input_features"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            with torch.autocast(device_type=device, dtype=dtype, enabled=device == "cuda"):
                loss = model(input_features=feats, labels=labels).loss / accum
            loss.backward()
            loss_sum += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        running = loss_sum if step == 0 else 0.98 * running + 0.02 * loss_sum
        if step % 25 == 0 or step == steps - 1:
            el = time.time() - t0
            row = {
                "step": step + 1,
                "loss": loss_sum,
                "loss_ema": running,
                "lr": lr_at(step),
                "elapsed_s": el,
                "eta_s": el / (step + 1) * (steps - step - 1),
            }
            log_f.write(json.dumps(row) + "\n")
            log_f.flush()
            if not math.isfinite(loss_sum):
                raise FloatingPointError(f"non-finite loss at step {step + 1}")
    log_f.close()
    model_dir = out / "model"
    model.save_pretrained(model_dir)
    proc.save_pretrained(model_dir)
    meta.update(
        {
            "train_wall_s": time.time() - t0,
            "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else None,
            "final_loss_ema": running,
            "status": "trained",
        }
    )
    _write_meta(out, meta)
    del model, opt
    if device == "cuda":
        torch.cuda.empty_cache()
    return model_dir


def decode(
    utts: Sequence[Utterance],
    model_path: str,
    out_dir: str | Path,
    tcfg: dict[str, Any],
    meta: dict[str, Any] | None = None,
    slice_name: str = "test",
    slice_sha256: str | None = None,
) -> Path:
    """Greedy decoding of ``utts`` -> ``hyps.jsonl`` (test slice; marks the arm done) or ``hyps_<slice>.jsonl``.

    The slice's hash is recorded under ``meta["slices"][slice_name]`` so analysis can check which clips were scored.
    """
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    from telugu_asr.text.normalize import normalize_for_mt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta_p = out / "meta.json"
    meta = {**(json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}), **(meta or {})}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    language = tcfg["language"]
    proc = WhisperProcessor.from_pretrained(model_path, language=language, task="transcribe")
    dtype = torch.float16 if device == "cuda" else torch.float32
    model: Any = WhisperForConditionalGeneration.from_pretrained(model_path, dtype=dtype)
    model = model.to(device).eval()
    ds: Any = _Clips(utts, model_path, language, with_labels=False)
    loader: Any = torch.utils.data.DataLoader(
        ds,
        batch_size=int(tcfg.get("decode_batch", 16)),
        collate_fn=_Collate(model.config.decoder_start_token_id),
        num_workers=min(4, int(tcfg.get("num_workers", 4))),
    )
    t0 = time.time()
    final = out / ("hyps.jsonl" if slice_name == "test" else f"hyps_{slice_name}.jsonl")
    tmp = final.with_name(final.name + ".part")
    with tmp.open("w", encoding="utf-8") as fh, torch.inference_mode():
        for batch in loader:
            feats = batch["input_features"].to(device, dtype=model.dtype)
            gen = model.generate(
                input_features=feats,
                language=language,
                task="transcribe",
                max_new_tokens=int(tcfg.get("max_new_tokens", 440)),
                num_beams=1,
            )
            for uid, text in zip(batch["ids"], proc.batch_decode(gen, skip_special_tokens=True), strict=True):
                fh.write(json.dumps({"id": uid, "hyp": normalize_for_mt(text)}, ensure_ascii=False) + "\n")
    tmp.replace(final)
    record = {
        "file": final.name,
        "n": len(utts),
        "sha256": slice_sha256,
        "decode_wall_s": time.time() - t0,
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    meta.setdefault("slices", {})[slice_name] = record
    if slice_name == "test":
        meta.update(
            {
                "status": "done",
                "decode_wall_s": record["decode_wall_s"],
                "decoded": len(utts),
                "finished": record["finished"],
            }
        )
    _write_meta(out, meta)
    return final


class Transcriber:
    """Load one arm once and transcribe arbitrary 16 kHz audio (used by the dashboard)."""

    def __init__(self, model_path: str, language: str = "telugu") -> None:
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.language = language
        self.proc = WhisperProcessor.from_pretrained(model_path, language=language, task="transcribe")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        model: Any = WhisperForConditionalGeneration.from_pretrained(model_path, dtype=dtype)
        self.model = model.to(self.device).eval()

    def __call__(self, wav: np.ndarray) -> str:
        import torch

        feats = self.proc.feature_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features
        with torch.inference_mode():
            gen = self.model.generate(
                input_features=feats.to(self.device, dtype=self.model.dtype),
                language=self.language,
                task="transcribe",
                max_new_tokens=440,
            )
        return str(self.proc.batch_decode(gen, skip_special_tokens=True)[0])
