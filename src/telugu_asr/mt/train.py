"""Fine-tuning and student training for IndicTrans2 (experiments E3 and E5).

E3 (retrofit): LoRA or full fine-tuning of IT2-Dist on conversational and ASR-noised Telugu with
SentencePiece sampling on the *source* side, so the encoder sees varied segmentations of the same
agglutinated words (Kudo 2018: +1-2 BLEU in low-resource and out-of-domain settings, measured when
training from scratch; the effect when fine-tuning a distilled model is unmeasured). Two guards
against forgetting, both from the project's adaptation precedent (arXiv 2606.29024, En->Indic):

* experience replay - ``replay_ratio`` of every batch comes from general-domain pairs;
* model soups - ``soup()`` interpolates fine-tuned and original weights after training.

IndicTrans2 reports that fine-tuning *distilled* models on seed data was "not so beneficial", so E3
is pre-registered with a no-regression criterion on FLORES (configs/mt_experiments.yaml).

E5 (retrain): ``method="full"`` on a ``make-student`` model with teacher outputs as targets
(sequence-level distillation).

The loop is deliberately small (AdamW, inverse-sqrt schedule with warmup, gradient accumulation,
clipping, dev-loss early stopping) so every choice is visible. Source batches are left-padded and
labels right-padded with -100, as IndicTransToolkit's collator does.
"""

from __future__ import annotations

import csv
import json
import math
import random
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from telugu_asr.mt.indictrans2 import repair_sinusoidal_positions
from telugu_asr.mt.it2 import (
    SamplingConfig,
    SourceEncoder,
    ensure_remote_code,
    load_processor,
    load_tokenizer,
    preprocess_sources,
    preprocess_targets,
    save_pretrained_untied,
    target_ids,
)

DEFAULT_LORA_TARGETS: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "out_proj")


@dataclass
class TrainConfig:
    model_id: str = "ai4bharat/indictrans2-indic-en-dist-200M"
    out_dir: str = "runs/E3/lora"
    train: list[str] = field(default_factory=list)  # JSONL {src, ref|tgt} or TSV src<TAB>tgt
    dev: str | None = None
    replay: str | None = None  # general-domain pairs for experience replay
    replay_ratio: float = 0.0
    src_lang: str = "tel_Telu"
    tgt_lang: str = "eng_Latn"
    method: Literal["lora", "full"] = "lora"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    lora_targets: list[str] = field(default_factory=lambda: list(DEFAULT_LORA_TARGETS))
    sampling_alpha: float = 0.1  # 0 disables SentencePiece sampling
    sampling_nbest: int = -1
    sampling_p: float = 1.0
    lr: float = 2e-4
    weight_decay: float = 0.01
    warmup_steps: int = 500
    max_steps: int = 5000
    batch_size: int = 16
    grad_accum: int = 4
    max_length: int = 256
    label_smoothing: float = 0.1
    dropout: float | None = None
    clip_norm: float = 1.0
    eval_every: int = 250
    patience: int = 5
    seed: int = 13
    device: str = "auto"
    precision: Literal["fp32", "fp16", "bf16"] = "fp32"
    max_train_examples: int | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.replay_ratio < 1.0:
            raise ValueError("replay_ratio must be in [0, 1)")
        if self.method not in ("lora", "full"):
            raise ValueError("method must be 'lora' or 'full'")
        if self.batch_size < 1 or self.grad_accum < 1 or self.max_steps < 1:
            raise ValueError("batch_size, grad_accum and max_steps must be >= 1")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainConfig:
        known = set(cls.__dataclass_fields__)
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown training options {sorted(unknown)}")
        return cls(**data)


Pair = tuple[str, str, str]  # (id, source, target)


def read_pairs(path: str | Path, limit: int | None = None) -> list[Pair]:
    """Parallel data: JSONL rows with ``src`` and ``ref`` (or ``tgt``), or TSV ``src<TAB>tgt``."""
    p = Path(path)
    pairs: list[Pair] = []
    if p.suffix == ".jsonl":
        with p.open(encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                tgt = row.get("ref", row.get("tgt"))
                if "src" not in row or tgt is None:
                    raise ValueError(f"{p}:{lineno}: rows need 'src' and 'ref' (or 'tgt')")
                pairs.append((str(row.get("id", f"{p.stem}:{lineno}")), str(row["src"]), str(tgt)))
                if limit and len(pairs) >= limit:
                    break
    else:
        with p.open(encoding="utf-8", newline="") as fh:
            for lineno, row in enumerate(csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE), start=1):
                if not row or row[0].startswith("#"):
                    continue
                if len(row) < 2:
                    raise ValueError(f"{p}:{lineno}: expected src<TAB>tgt")
                pairs.append((f"{p.stem}:{lineno}", row[0], row[1]))
                if limit and len(pairs) >= limit:
                    break
    return pairs


@dataclass
class Components:
    model: Any
    tokenizer: Any
    processor: Any


def load_components(cfg: TrainConfig, model_id: str | None = None) -> Components:
    try:
        from transformers import AutoModelForSeq2SeqLM
    except ImportError as e:  # pragma: no cover
        raise ImportError("install extras: pip install 'telugu-asr[models,train]'") from e
    mid = model_id or cfg.model_id
    kwargs: dict[str, Any] = {"trust_remote_code": True}
    if cfg.dropout is not None:
        kwargs["dropout"] = cfg.dropout
    model = AutoModelForSeq2SeqLM.from_pretrained(mid, **kwargs)
    repair_sinusoidal_positions(model)  # see mt.indictrans2.repair_sinusoidal_positions
    return Components(model, load_tokenizer(mid), load_processor(inference=False))


Example = tuple[str, list[int]]  # (processed source line with tags, target ids)


def encode_pairs(pairs: Sequence[Pair], comps: Components, cfg: TrainConfig) -> list[Example]:
    """IndicProcessor + target tokenization once; source ids are drawn per batch (sampling)."""
    keep = [p for p in pairs if p[1].strip() and p[2].strip()]
    src = preprocess_sources(comps.processor, [p[1] for p in keep], cfg.src_lang, cfg.tgt_lang)
    tgt = preprocess_targets(comps.processor, [p[2] for p in keep], cfg.tgt_lang, cfg.src_lang)
    ids = target_ids(comps.tokenizer, tgt, cfg.max_length)
    return [(s, t) for s, t in zip(src, ids, strict=True) if s and t]


def _cycle(n: int, rng: random.Random) -> Iterator[int]:
    while True:
        order = list(range(n))
        rng.shuffle(order)
        yield from order


def collate(
    examples: Sequence[Example], encoder: SourceEncoder, pad_id: int, sample: bool, device: str
) -> dict[str, Any]:
    import torch

    src = [encoder.ids(s, sample=sample) for s, _ in examples]
    width = max(len(s) for s in src)
    input_ids = [[pad_id] * (width - len(s)) + s for s in src]  # left padding, as IT2 expects
    mask = [[0] * (width - len(s)) + [1] * len(s) for s in src]
    t_width = max(len(t) for _, t in examples)
    labels = [t + [-100] * (t_width - len(t)) for _, t in examples]
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(mask, dtype=torch.long, device=device),
        "labels": torch.tensor(labels, dtype=torch.long, device=device),
    }


def inverse_sqrt(step: int, warmup: int) -> float:
    """LR multiplier: linear warmup to 1, then 1/sqrt decay (fairseq/IndicTrans2 default)."""
    step = max(step, 1)
    if warmup <= 0:
        return 1.0 / math.sqrt(step)
    return min(step / warmup, math.sqrt(warmup / step))


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:  # pragma: no cover
        return "cpu"


def _loss(model: Any, batch: dict[str, Any], smoothing: float) -> Any:
    import torch.nn.functional as F

    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"])
    logits = out.logits.float()
    return F.cross_entropy(
        logits.view(-1, logits.size(-1)), batch["labels"].view(-1), ignore_index=-100, label_smoothing=smoothing
    )


def dev_loss(
    model: Any, dev: Sequence[Example], encoder: SourceEncoder, pad_id: int, batch_size: int, device: str
) -> float:
    """Token-level cross-entropy on dev (no sampling, no smoothing)."""
    import torch
    import torch.nn.functional as F

    if not dev:
        return float("nan")
    model.eval()
    total = 0.0
    tokens = 0
    with torch.no_grad():
        for i in range(0, len(dev), batch_size):
            batch = collate(dev[i : i + batch_size], encoder, pad_id, False, device)
            out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"])
            logits = out.logits.float()
            n = int((batch["labels"] != -100).sum())
            total += float(
                F.cross_entropy(
                    logits.view(-1, logits.size(-1)), batch["labels"].view(-1), ignore_index=-100, reduction="sum"
                )
            )
            tokens += n
    model.train()
    return total / max(tokens, 1)


def _wrap_lora(model: Any, cfg: TrainConfig) -> Any:
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as e:  # pragma: no cover
        raise ImportError("LoRA needs peft: pip install 'telugu-asr[train]'") from e
    lcfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.lora_targets),
        bias="none",
        task_type="SEQ_2_SEQ_LM",
    )
    return get_peft_model(model, lcfg)


def _save(model: Any, tokenizer: Any, out: Path, cfg: TrainConfig) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if cfg.method == "lora":
        model.save_pretrained(out)  # adapter weights only
    else:
        save_pretrained_untied(model, out)
    if hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(out)
    if cfg.method == "full":
        ensure_remote_code(cfg.model_id, out)  # a full checkpoint must load with trust_remote_code
    (out / "train_config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")


def train(cfg: TrainConfig, comps: Components | None = None) -> dict[str, Any]:
    """Run training; returns a summary (also written to ``out_dir/train_summary.json``)."""
    import torch

    if not cfg.train:
        raise ValueError("no training files (cfg.train is empty)")
    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    comps = comps or load_components(cfg)
    device = _resolve_device(cfg.device)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = [p for path in cfg.train for p in read_pairs(path)]
    if cfg.max_train_examples:
        rng.shuffle(pairs)
        pairs = pairs[: cfg.max_train_examples]
    train_ex = encode_pairs(pairs, comps, cfg)
    replay_ex = encode_pairs(read_pairs(cfg.replay), comps, cfg) if cfg.replay and cfg.replay_ratio > 0 else []
    dev_ex = encode_pairs(read_pairs(cfg.dev), comps, cfg) if cfg.dev else []
    if not train_ex:
        raise ValueError("no usable training pairs after preprocessing")

    sampling = (
        SamplingConfig(cfg.sampling_alpha, cfg.sampling_nbest, cfg.sampling_p) if cfg.sampling_alpha > 0 else None
    )
    encoder = SourceEncoder(comps.tokenizer, cfg.max_length, sampling, seed=cfg.seed)
    pad_id = int(getattr(comps.tokenizer, "pad_token_id", 1))

    model = comps.model
    if cfg.method == "lora":
        model = _wrap_lora(model, cfg)
    model.to(device)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in params)
    n_total = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, betas=(0.9, 0.98), weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: inverse_sqrt(s + 1, cfg.warmup_steps))
    use_amp = device.startswith("cuda") and cfg.precision in ("fp16", "bf16")
    amp_device = "cuda" if device.startswith("cuda") else "cpu"
    amp_dtype = torch.float16 if cfg.precision == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda") if use_amp and cfg.precision == "fp16" else None

    n_replay = round(cfg.batch_size * cfg.replay_ratio) if replay_ex else 0
    main_iter = _cycle(len(train_ex), rng)
    rep_iter = _cycle(len(replay_ex), rng) if replay_ex else None

    log_path = out_dir / "train_log.jsonl"
    log_fh = log_path.open("w", encoding="utf-8")
    best = float("inf")
    best_step = 0
    bad_evals = 0
    running = 0.0
    since_eval = 0
    t0 = time.perf_counter()
    step = 0
    try:
        for step in range(1, cfg.max_steps + 1):
            opt.zero_grad(set_to_none=True)
            for _ in range(cfg.grad_accum):
                batch_ex = [train_ex[next(main_iter)] for _ in range(cfg.batch_size - n_replay)]
                if rep_iter is not None:
                    batch_ex += [replay_ex[next(rep_iter)] for _ in range(n_replay)]
                batch = collate(batch_ex, encoder, pad_id, sampling is not None, device)
                with torch.autocast(device_type=amp_device, dtype=amp_dtype, enabled=use_amp):
                    loss = _loss(model, batch, cfg.label_smoothing) / cfg.grad_accum
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                running += float(loss.detach())
            if scaler is not None:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, cfg.clip_norm)
            if scaler is not None:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            sched.step()
            since_eval += 1
            if step % cfg.eval_every == 0 or step == cfg.max_steps:
                dl = dev_loss(model, dev_ex, encoder, pad_id, cfg.batch_size, device) if dev_ex else float("nan")
                rec = {
                    "step": step,
                    "train_loss": running / max(since_eval, 1),
                    "dev_loss": dl if dev_ex else None,  # strict JSON: no NaN
                    "lr": sched.get_last_lr()[0],
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                }
                log_fh.write(json.dumps(rec) + "\n")
                log_fh.flush()
                running = 0.0
                since_eval = 0
                if dev_ex:
                    if dl < best - 1e-4:
                        best, best_step, bad_evals = dl, step, 0
                        _save(model, comps.tokenizer, out_dir / "best", cfg)
                    else:
                        bad_evals += 1
                        if bad_evals >= cfg.patience:
                            break
    finally:
        log_fh.close()
    _save(model, comps.tokenizer, out_dir / "last", cfg)
    if not dev_ex:
        best_step = step
    summary = {
        "steps": step,
        "best_step": best_step,
        "best_dev_loss": best if dev_ex else None,
        "train_examples": len(train_ex),
        "replay_examples": len(replay_ex),
        "replay_per_batch": n_replay,
        "dev_examples": len(dev_ex),
        "trainable_params": n_trainable,
        "total_params": n_total,
        "sampling": asdict(sampling) if sampling else None,
        "device": device,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def merge_lora(base_model_id: str, adapter_dir: str | Path, out_dir: str | Path) -> Path:
    """Fold a LoRA adapter into the base weights and save a plain model (for INT8 / ONNX / eval)."""
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM

    base = AutoModelForSeq2SeqLM.from_pretrained(base_model_id, trust_remote_code=True)
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    out = Path(out_dir)
    save_pretrained_untied(merged, out)
    load_tokenizer(base_model_id).save_pretrained(out)
    return out


def soup_state_dicts(base: dict[str, Any], tuned: dict[str, Any], weight: float) -> dict[str, Any]:
    """(1 - w) * base + w * tuned for floating tensors; others must be equal and are copied."""
    if not 0.0 <= weight <= 1.0:
        raise ValueError("soup weight must be in [0, 1]")
    if set(base) != set(tuned):
        raise ValueError("models have different parameter names; cannot interpolate")
    out: dict[str, Any] = {}
    for k, a in base.items():
        b = tuned[k]
        if a.shape != b.shape:
            raise ValueError(f"shape mismatch for {k}: {tuple(a.shape)} vs {tuple(b.shape)}")
        out[k] = (1.0 - weight) * a + weight * b if a.is_floating_point() else b.clone()
    return out


def soup(base_model_id: str, tuned_model_id: str, weight: float, out_dir: str | Path) -> Path:
    """Weight-space interpolation between the original and a fine-tuned (merged) model."""
    from transformers import AutoModelForSeq2SeqLM

    base = AutoModelForSeq2SeqLM.from_pretrained(base_model_id, trust_remote_code=True)
    tuned = AutoModelForSeq2SeqLM.from_pretrained(str(tuned_model_id), trust_remote_code=True)
    mixed = soup_state_dicts(base.state_dict(), tuned.state_dict(), weight)
    tuned.load_state_dict(mixed)
    out = Path(out_dir)
    save_pretrained_untied(tuned, out)
    load_tokenizer(base_model_id).save_pretrained(out)
    (out / "soup.json").write_text(
        json.dumps({"base": base_model_id, "tuned": str(tuned_model_id), "weight": weight}, indent=2), encoding="utf-8"
    )
    return out
