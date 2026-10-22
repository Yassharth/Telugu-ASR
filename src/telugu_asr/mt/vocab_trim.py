"""Vocabulary trimming for IndicTrans2 (experiment E4).

IT2-Dist-200M (indic-en) has a 122,706-row Indic source embedding table (122,706 x 512 = 62.8M
parameters, 29.7% of 211.8M). Telugu input reaches the encoder transliterated to Devanagari, so
it uses only the pieces that occur in processed Telugu text. Trimming keeps:

* the special tokens (``<s> <pad> </s> <unk>``, ids 0-3, which keep their ids),
* every language tag in the vocabulary,
* every piece observed (>= ``min_count`` times) when the trimming corpus is preprocessed and
  segmented exactly as at inference,
* optionally every all-ASCII piece (Latin, digits, punctuation): code-switched English words,
  numbers, IndicProcessor ``<ID n>`` placeholders and ``XPH<n>X`` sentinels.

Kept rows retain their relative order, so ids are remapped monotonically. The SentencePiece model
is unchanged: a piece that was not kept maps to ``<unk>`` at inference, which changes the output.
"Lossless" is therefore an empirical claim per test set; E4's pre-registered criterion is 100%
identical translations on every evaluation set, and the held-out piece coverage is reported.

For the te->hi model (indic-indic-320M) the *target* table (122,672 rows, untied output layer) can
be trimmed the same way with a Hindi target corpus, which also shrinks the per-step softmax.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from telugu_asr.mt.it2 import LANGUAGE_TAGS, SPECIAL_TOKENS, ensure_remote_code, save_pretrained_untied

SPM_SPACE = "▁"


def is_ascii_piece(piece: str) -> bool:
    body = piece.replace(SPM_SPACE, "")
    return bool(body) and body.isascii()


@dataclass(slots=True)
class TrimPlan:
    old_ids: list[int]  # kept original ids, ascending; new id = position
    vocab: dict[str, int]  # piece -> new id
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.old_ids)


def plan_trim(
    vocab: Mapping[str, int],
    observed: Mapping[str, int] | Iterable[str],
    min_count: int = 1,
    keep_ascii: bool = True,
    extra_keep: Iterable[str] = (),
) -> TrimPlan:
    """Choose the rows to keep. ``observed`` is a piece -> count mapping (or an iterable of pieces)."""
    counts = observed if isinstance(observed, Mapping) else Counter(observed)
    missing = [t for t in SPECIAL_TOKENS if t not in vocab]
    if missing:
        raise ValueError(f"vocabulary lacks special tokens {missing}")
    keep: set[str] = set(SPECIAL_TOKENS)
    keep |= {t for t in LANGUAGE_TAGS if t in vocab}
    keep |= {t for t in extra_keep if t in vocab}
    seen_ok = {p for p, c in counts.items() if c >= min_count and p in vocab}
    keep |= seen_ok
    ascii_kept = 0
    if keep_ascii:
        ascii_pieces = {p for p in vocab if is_ascii_piece(p)}
        ascii_kept = len(ascii_pieces - keep)
        keep |= ascii_pieces
    old_ids = sorted(vocab[p] for p in keep)
    if len(set(old_ids)) != len(old_ids):
        raise ValueError("vocabulary maps two pieces to one id")
    new_index = {old: new for new, old in enumerate(old_ids)}
    new_vocab = {p: new_index[vocab[p]] for p in keep}
    for t in SPECIAL_TOKENS:  # ids 0-3 must not move: config pad/bos/eos/decoder_start refer to them
        if new_vocab[t] != vocab[t]:
            raise ValueError(f"special token {t} would move from {vocab[t]} to {new_vocab[t]}")
    total_obs = sum(c for c in counts.values())
    covered = sum(c for p, c in counts.items() if p in vocab)
    stats = {
        "original_size": len(vocab),
        "kept": len(old_ids),
        "kept_fraction": len(old_ids) / len(vocab) if vocab else 0.0,
        "observed_types": len(counts),
        "observed_kept": len(seen_ok),
        "ascii_added": ascii_kept,
        "min_count": min_count,
        "observed_tokens": total_obs,
        "observed_in_vocab_rate": covered / total_obs if total_obs else 1.0,
    }
    return TrimPlan(old_ids, new_vocab, stats)


def coverage(plan: TrimPlan, pieces: Iterable[str]) -> dict[str, float]:
    """Held-out check: share of piece tokens the trimmed vocabulary still covers."""
    total = kept = 0
    for p in pieces:
        total += 1
        kept += p in plan.vocab
    return {"tokens": float(total), "covered": float(kept), "coverage": kept / total if total else 1.0}


def _new_embedding(old: Any, ids: list[int]) -> Any:
    """Row-sliced copy of an embedding module that keeps its class and attributes.

    Newer transformers code wraps embeddings in subclasses that carry e.g. an ``embed_scale``;
    rebuilding a plain ``nn.Embedding`` would silently drop it. The weight is detached for the
    copy so the full table is not duplicated.
    """
    import copy

    import torch
    from torch import nn

    index = torch.tensor(ids, dtype=torch.long, device=old.weight.device)
    weight = old.weight
    old.weight = None
    try:
        emb = copy.deepcopy(old)
    finally:
        old.weight = weight
    emb.weight = nn.Parameter(weight.detach().index_select(0, index).clone(), requires_grad=weight.requires_grad)
    emb.num_embeddings = len(ids)
    return emb


def apply_trim(model: Any, src: TrimPlan | None = None, tgt: TrimPlan | None = None) -> dict[str, int]:
    """Slice the encoder and/or decoder vocabulary of an IndicTrans2-style model in place.

    Expects ``get_encoder().embed_tokens``, ``get_decoder().embed_tokens``,
    ``get_output_embeddings()`` / ``set_output_embeddings()`` and ``config.encoder_vocab_size`` /
    ``config.decoder_vocab_size``. A tied output layer stays tied. Returns parameter counts.
    """
    import torch
    from torch import nn

    before = sum(p.numel() for p in model.parameters())
    cfg = model.config
    if src is not None:
        enc = model.get_encoder()
        if enc.embed_tokens.num_embeddings != src.stats.get("original_size", enc.embed_tokens.num_embeddings):
            raise ValueError("source plan was built for a different vocabulary size")
        enc.embed_tokens = _new_embedding(enc.embed_tokens, src.old_ids)
        cfg.encoder_vocab_size = src.size
    if tgt is not None:
        dec = model.get_decoder()
        old_emb = dec.embed_tokens
        head = model.get_output_embeddings()
        tied = head is not None and head.weight is old_emb.weight
        if old_emb.num_embeddings != tgt.stats.get("original_size", old_emb.num_embeddings):
            raise ValueError("target plan was built for a different vocabulary size")
        dec.embed_tokens = _new_embedding(old_emb, tgt.old_ids)
        if head is not None:
            new_head = nn.Linear(head.in_features, tgt.size, bias=head.bias is not None, device=head.weight.device)
            new_head = new_head.to(head.weight.dtype)
            if tied:
                new_head.weight = dec.embed_tokens.weight
            else:
                index = torch.tensor(tgt.old_ids, dtype=torch.long, device=head.weight.device)
                with torch.no_grad():
                    new_head.weight.copy_(head.weight.index_select(0, index))
                    if head.bias is not None:
                        new_head.bias.copy_(head.bias.index_select(0, index))
            model.set_output_embeddings(new_head)
        bias = getattr(model, "final_logits_bias", None)
        if isinstance(bias, torch.Tensor) and bias.shape[-1] == old_emb.num_embeddings:
            index = torch.tensor(tgt.old_ids, dtype=torch.long, device=bias.device)
            model.register_buffer("final_logits_bias", bias.index_select(-1, index))
        cfg.decoder_vocab_size = tgt.size
    after = sum(p.numel() for p in model.parameters())
    return {"params_before": before, "params_after": after}


def retarget_tokenizer(tokenizer: Any, src: TrimPlan | None = None, tgt: TrimPlan | None = None) -> None:
    """Point an ``IndicTransTokenizer`` at the trimmed vocabularies (in memory)."""
    if src is not None:
        tokenizer.src_encoder = dict(src.vocab)
        tokenizer.src_decoder = {v: k for k, v in src.vocab.items()}
    if tgt is not None:
        tokenizer.tgt_encoder = dict(tgt.vocab)
        tokenizer.tgt_decoder = {v: k for k, v in tgt.vocab.items()}
    reset = getattr(tokenizer, "_switch_to_input_mode", None)
    if callable(reset):
        reset()  # the tokenizer caches the active encoder/decoder dicts


def save_trimmed(
    model: Any,
    tokenizer: Any,
    out_dir: str | Path,
    source_model_id: str,
    src: TrimPlan | None = None,
    tgt: TrimPlan | None = None,
) -> Path:
    """Save model + tokenizer (+ remote code files) so ``from_pretrained(out_dir)`` works offline."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    retarget_tokenizer(tokenizer, src, tgt)
    save_pretrained_untied(model, out)
    tokenizer.save_pretrained(out)
    copied, missing = ensure_remote_code(source_model_id, out)
    manifest = {
        "source_model": source_model_id,
        "src": src.stats if src else None,
        "tgt": tgt.stats if tgt else None,
        "remote_code_copied": copied,
        "remote_code_missing": missing,
    }
    (out / "trim_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def verification_report(
    ids: list[str], base: list[str], trimmed: list[str], sizes: Mapping[str, float] | None = None
) -> dict[str, Any]:
    """E4 check: translations of the trimmed model must equal the original's, item by item."""
    if not (len(ids) == len(base) == len(trimmed)):
        raise ValueError("ids, base and trimmed outputs must have the same length")
    diffs = [{"id": i, "base": a, "trimmed": b} for i, a, b in zip(ids, base, trimmed, strict=True) if a != b]
    n = len(ids)
    report: dict[str, Any] = {
        "n": n,
        "identical": n - len(diffs),
        "identical_rate": (n - len(diffs)) / n if n else 1.0,
        "diffs": diffs[:50],
    }
    report.update(dict(sizes or {}))
    return report
