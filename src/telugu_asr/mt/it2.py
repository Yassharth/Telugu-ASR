"""IndicTrans2 plumbing shared by the experiment tools: preprocessing, source pieces, sampling.

IndicTrans2's tokenizer (``IndicTransTokenizer``, Hugging Face remote code) turns a preprocessed
line ``"tel_Telu eng_Latn <text>"`` into the two language tags plus
``src_spm.EncodeAsPieces(text)``, maps pieces through ``dict.SRC.json`` (unknown -> ``<unk>``)
and appends ``</s>``. Truncation keeps the tags and the ``</s>``; source padding is on the left.
``SourceEncoder`` reproduces that path so SentencePiece *sampling* (subword regularisation /
BPE-dropout, experiment E3) can be switched on without editing the remote code. With sampling off
its output equals the tokenizer's (checked in the tests against the same contract).

``<text>`` is what IndicProcessor produced: punctuation-normalised, tokenised on punctuation and
transliterated Telugu -> Devanagari. Tokenizer statistics (E1) and vocabulary trimming (E4) must
therefore look at processed text, never at Telugu script.

Heavy dependencies (sentencepiece, transformers, IndicTransToolkit) are imported lazily.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from telugu_asr.mt.indictrans2 import _load_processor

SPECIAL_TOKENS: tuple[str, ...] = ("<s>", "<pad>", "</s>", "<unk>")
# Remote-code files a saved IndicTrans2 directory needs for ``from_pretrained(trust_remote_code)``.
REMOTE_CODE_FILES: tuple[str, ...] = (
    "configuration_indictrans.py",
    "modeling_indictrans.py",
    "tokenization_indictrans.py",
)
# Language tags the IndicTrans2 tokenizer accepts (tokenization_indictrans.LANGUAGE_TAGS).
LANGUAGE_TAGS: frozenset[str] = frozenset(
    {
        "asm_Beng",
        "awa_Deva",
        "ben_Beng",
        "bho_Deva",
        "brx_Deva",
        "doi_Deva",
        "eng_Latn",
        "gom_Deva",
        "gon_Deva",
        "guj_Gujr",
        "hin_Deva",
        "hne_Deva",
        "kan_Knda",
        "kas_Arab",
        "kas_Deva",
        "kha_Latn",
        "lus_Latn",
        "mag_Deva",
        "mai_Deva",
        "mal_Mlym",
        "mar_Deva",
        "mni_Beng",
        "mni_Mtei",
        "npi_Deva",
        "ory_Orya",
        "pan_Guru",
        "san_Deva",
        "sat_Olck",
        "snd_Arab",
        "snd_Deva",
        "tam_Taml",
        "tel_Telu",
        "urd_Arab",
        "unr_Deva",
    }
)


@dataclass(slots=True, frozen=True)
class SamplingConfig:
    """SentencePiece sampling. Unigram models: ``alpha`` smooths the lattice distribution and
    ``nbest_size=-1`` samples from all segmentations (Kudo 2018). BPE models: ``alpha`` is the
    merge-dropout probability (Provilkov et al. 2020) and ``nbest_size`` is ignored. ``p`` is the
    probability that a given example is sampled at all (otherwise the 1-best segmentation)."""

    alpha: float = 0.1
    nbest_size: int = -1
    p: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.p <= 1.0:
            raise ValueError("sampling p must be in [0, 1]")
        if self.alpha < 0.0:
            raise ValueError("sampling alpha must be >= 0")


def split_tags(processed: str) -> tuple[str, str, str]:
    """``"tel_Telu eng_Latn text"`` -> (src_tag, tgt_tag, text). Raises on a malformed line."""
    parts = processed.split(" ", 2)
    if len(parts) < 2 or parts[0] not in LANGUAGE_TAGS or parts[1] not in LANGUAGE_TAGS:
        raise ValueError(f"not an IndicProcessor source line (missing language tags): {processed[:60]!r}")
    return parts[0], parts[1], parts[2] if len(parts) == 3 else ""


def spm_model_type(spm: Any) -> str:
    """'unigram' | 'bpe' | 'word' | 'char' | 'unknown' for a SentencePieceProcessor."""
    try:
        from sentencepiece import sentencepiece_model_pb2 as pb  # needs protobuf
    except Exception:  # pragma: no cover - optional
        return "unknown"
    try:
        proto = pb.ModelProto()  # type: ignore[attr-defined]  # generated protobuf module, no stubs
        proto.ParseFromString(spm.serialized_model_proto())
        return {1: "unigram", 2: "bpe", 3: "word", 4: "char"}.get(int(proto.trainer_spec.model_type), "unknown")
    except Exception:  # pragma: no cover - corrupt or foreign object
        return "unknown"


class SourceEncoder:
    """Source ids for IndicTrans2 with optional SentencePiece sampling.

    ``tokenizer`` is an ``IndicTransTokenizer`` (or anything exposing ``src_spm``,
    ``src_encoder``, ``unk_token_id`` and ``eos_token_id``).
    """

    def __init__(
        self,
        tokenizer: Any,
        max_length: int = 256,
        sampling: SamplingConfig | None = None,
        seed: int = 0,
    ) -> None:
        if max_length < 4:
            raise ValueError("max_length must leave room for two tags, one piece and </s>")
        spm = getattr(tokenizer, "src_spm", None)
        vocab = getattr(tokenizer, "src_encoder", None)
        if spm is None or vocab is None:
            raise TypeError("tokenizer has no src_spm/src_encoder: is this an IndicTrans2 tokenizer?")
        self.spm = spm
        self.vocab: dict[str, int] = vocab
        self.unk_id = int(tokenizer.unk_token_id)
        self.eos_id = int(tokenizer.eos_token_id)
        self.max_length = max_length
        self.sampling = sampling
        self._rng = random.Random(seed)

    def pieces(self, processed: str, sample: bool = False) -> list[str]:
        """Tags + SentencePiece pieces of a preprocessed source line (no ``</s>``, no truncation)."""
        src_tag, tgt_tag, text = split_tags(processed)
        return [src_tag, tgt_tag, *self.text_pieces(text, sample)]

    def text_pieces(self, text: str, sample: bool = False) -> list[str]:
        """SentencePiece pieces of processed text without tags. Empty text -> []."""
        if not text.strip():
            return []
        s = self.sampling
        if sample and s is not None and s.alpha > 0 and (s.p >= 1.0 or self._rng.random() < s.p):
            return list(
                self.spm.encode(text, out_type=str, enable_sampling=True, alpha=s.alpha, nbest_size=s.nbest_size)
            )
        return list(self.spm.encode(text, out_type=str))

    def ids(self, processed: str, sample: bool = False) -> list[int]:
        """Model input ids: tags + pieces truncated to ``max_length - 1``, then ``</s>``."""
        toks = self.pieces(processed, sample)[: self.max_length - 1]
        return [self.vocab.get(t, self.unk_id) for t in toks] + [self.eos_id]

    def is_unknown(self, piece: str) -> bool:
        return piece not in self.vocab or self.vocab[piece] == self.unk_id


def load_tokenizer(model_id: str) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as e:  # pragma: no cover
        raise ImportError("install extras: pip install 'telugu-asr[models]'") from e
    return AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)


def load_processor(inference: bool = False) -> Any:
    """IndicProcessor; ``inference=False`` for statistics/training (no placeholder queue)."""
    return _load_processor(inference=inference)


def preprocess_sources(processor: Any, texts: Sequence[str], src_lang: str, tgt_lang: str) -> list[str]:
    """IndicProcessor source lines (with tags). Empty inputs stay empty (no tags)."""
    keep = [i for i, t in enumerate(texts) if t and t.strip()]
    out = [""] * len(texts)
    if keep:
        done = processor.preprocess_batch([texts[i] for i in keep], src_lang=src_lang, tgt_lang=tgt_lang)
        for i, line in zip(keep, done, strict=True):
            out[i] = line
    return out


def preprocess_targets(processor: Any, texts: Sequence[str], tgt_lang: str, src_lang: str) -> list[str]:
    """IndicProcessor target lines (``is_target=True``: no tags; Indic targets in Devanagari)."""
    keep = [i for i, t in enumerate(texts) if t and t.strip()]
    out = [""] * len(texts)
    if keep:
        done = processor.preprocess_batch(
            [texts[i] for i in keep], src_lang=tgt_lang, tgt_lang=src_lang, is_target=True
        )
        for i, line in zip(keep, done, strict=True):
            out[i] = line
    return out


def target_ids(tokenizer: Any, processed_targets: Sequence[str], max_length: int = 256) -> list[list[int]]:
    """Label ids for processed targets (target SentencePiece + ``</s>``), as IndicTrans2 trains.

    Uses ``text_target=`` where the tokenizer supports it, else switches the remote tokenizer
    into target mode explicitly (``_switch_to_target_mode``), restoring input mode afterwards.
    """
    texts = list(processed_targets)
    if not texts:
        return []
    try:
        enc = tokenizer(text_target=texts, truncation=True, max_length=max_length, padding=False)
        return [list(x) for x in enc["input_ids"]]
    except TypeError:
        pass
    switch_in = getattr(tokenizer, "_switch_to_input_mode", None)
    switch_tgt = getattr(tokenizer, "_switch_to_target_mode", None)
    if switch_in is None or switch_tgt is None:  # pragma: no cover
        raise TypeError("tokenizer supports neither text_target= nor target mode switching")
    switch_tgt()
    try:
        enc = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
    finally:
        switch_in()
    return [list(x) for x in enc["input_ids"]]


def iter_text_lines(paths: Iterable[str], field: str = "text") -> Iterable[str]:
    """Lines of plain-text files, or ``field`` of JSONL rows (``.jsonl``). Blank lines skipped."""
    for p in paths:
        path = Path(p)
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                if path.suffix == ".jsonl":
                    row = json.loads(line)
                    value = row.get(field) if isinstance(row, dict) else None
                    if value:
                        yield str(value)
                else:
                    yield line


def save_pretrained_untied(model: Any, out_dir: str | Path) -> None:
    """``save_pretrained`` that writes a tied output layer as its own tensor.

    IndicTrans2 ties ``lm_head`` to the decoder embeddings in ``__init__`` but declares no
    ``_tied_weights_keys``; the released checkpoints store both tensors. Saving the shared tensor
    once would leave ``lm_head.weight`` "missing" on reload, and some transformers versions
    re-initialise missing weights after loading. Writing both keeps reloads exact; the tie is
    restored in memory afterwards (and by ``__init__`` on reload).
    """
    from torch import nn

    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    dec = model.get_decoder() if hasattr(model, "get_decoder") else None
    emb = getattr(dec, "embed_tokens", None)
    if head is None or emb is None or head.weight is not emb.weight:
        model.save_pretrained(out_dir)
        return
    head.weight = nn.Parameter(emb.weight.detach().clone(), requires_grad=emb.weight.requires_grad)
    try:
        model.save_pretrained(out_dir)
    finally:
        head.weight = emb.weight


def ensure_remote_code(source_model_id: str, out_dir: str | Path) -> tuple[list[str], list[str]]:
    """Copy IndicTrans2's remote-code files next to a saved model if ``save_pretrained`` did not.

    Looks in ``source_model_id`` as a local directory first, then in the Hugging Face cache.
    Returns (copied, still missing).
    """
    import shutil

    out = Path(out_dir)
    copied: list[str] = []
    missing: list[str] = []
    for name in REMOTE_CODE_FILES:
        if (out / name).exists():
            continue
        src_path: Path | None = None
        local = Path(source_model_id) / name
        if local.is_file():
            src_path = local
        else:
            try:
                from transformers.utils import cached_file

                found = cached_file(source_model_id, name)
                src_path = Path(found) if found else None
            except Exception:
                src_path = None
        if src_path is not None and src_path.is_file():
            shutil.copy2(src_path, out / name)
            copied.append(name)
        else:
            missing.append(name)
    return copied, missing
