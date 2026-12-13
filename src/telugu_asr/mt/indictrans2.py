"""IndicTrans2 via Hugging Face transformers + IndicTransToolkit.

Models (MIT): ``ai4bharat/indictrans2-indic-en-dist-200M`` (te->en, ~211M params) and
``ai4bharat/indictrans2-indic-indic-dist-320M`` (te->hi direct). The IndicProcessor performs the
script normalisation/tagging the models were trained with; skipping it changes outputs
(community INT8 builds that use NFKC-only preprocessing are not reference-equivalent).

What IndicProcessor does to Telugu source text (IndicTransToolkit 1.1.1, ``processor.pyx``):
punctuation normalisation -> numerals/URLs/e-mails wrapped as ``<ID{n}>`` placeholders (inference
mode only) -> IndicNLP normalisation (which strips ZWJ/ZWNJ) -> punctuation tokenisation ->
**transliteration from Telugu to Devanagari** (script unification) -> ``tel_Telu eng_Latn`` tags.
The encoder therefore never sees Telugu-script code points; tokenizer statistics and vocabulary
work must run on processed text (see ``telugu_asr.mt.it2``).

Placeholder maps: in inference mode every ``preprocess_batch`` call pushes one map per sentence
onto a FIFO inside the processor, and ``postprocess_batch`` pops them in order and then clears the
queue. Any extra ``preprocess_batch`` call (e.g. for token counting) would hand stale maps to the
next translation, so counting uses a second, non-inference processor that never queues maps.
"""

from __future__ import annotations

import logging
from typing import Any

from telugu_asr.config import MTConfig

log = logging.getLogger(__name__)


def _load_processor(inference: bool = True) -> Any:
    """The compiled IndicTransToolkit processor if installed, else the checked pure-Python port
    (``telugu_asr.mt.indicproc``; IndicTransToolkit is a Cython sdist and needs a C compiler)."""
    try:
        from IndicTransToolkit.processor import IndicProcessor  # >= 1.0 layout
    except ImportError:
        try:
            from IndicTransToolkit import IndicProcessor  # older layout
        except ImportError:
            try:
                from telugu_asr.mt.indicproc import IndicProcessor
            except ImportError as e:  # pragma: no cover
                raise ImportError(
                    "pip install IndicTransToolkit, or indic-nlp-library-itt + sacremoses + regex for the port"
                ) from e
    return IndicProcessor(inference=inference)


def repair_sinusoidal_positions(model: Any) -> int:
    """Recompute IndicTrans2's sinusoidal position tables when loading left them wrong.

    The tables are non-persistent buffers built in ``__init__``. With transformers 5 and older
    IndicTrans2 remote code, ``from_pretrained`` initialises on the meta device and never rebuilds
    them, which gives NaN or garbage logits (seen with the 2024 ``modeling_indictrans.py`` from
    the IndicTrans2 GitHub repo). Any module exposing ``get_embedding``, ``weights``,
    ``embedding_dim`` and ``padding_idx`` is checked against a fresh table and fixed in place.
    Returns how many tables were repaired.
    """
    import torch

    repaired = 0
    for module in model.modules():
        make = getattr(module, "get_embedding", None)
        weights = getattr(module, "weights", None)
        if not callable(make) or not isinstance(weights, torch.Tensor) or not hasattr(module, "embedding_dim"):
            continue
        expected = make(weights.shape[0], module.embedding_dim, getattr(module, "padding_idx", None))
        expected = expected.to(dtype=weights.dtype, device=weights.device)
        if weights.shape != expected.shape or not torch.allclose(weights, expected, atol=1e-5, equal_nan=False):
            module.register_buffer("weights", expected, persistent=False)
            repaired += 1
    return repaired


class IndicTrans2Translator:
    def __init__(self, cfg: MTConfig, model_id: str | None = None) -> None:
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError as e:  # pragma: no cover
            raise ImportError("install extras: pip install 'telugu-asr[models]'") from e
        self._torch = torch
        self.cfg = cfg
        self.model_id = model_id or cfg.model_ids[cfg.target]
        self.src_lang = cfg.src_lang
        self.tgt_lang = cfg.tgt_langs[cfg.target]
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id, trust_remote_code=True)
        model.eval()
        fixed = repair_sinusoidal_positions(model)
        if fixed:
            log.warning(
                "rebuilt %d sinusoidal position tables left uninitialised by loading (remote code vs transformers)",
                fixed,
            )
        if cfg.quantize_int8:
            from telugu_asr.quant.dynamic import quantize_linear_int8

            if cfg.device != "cpu":
                raise ValueError("torch dynamic INT8 runs on CPU only; set mt.device: cpu")
            model = quantize_linear_int8(model)
        self.model = model.to(cfg.device)
        self.processor = _load_processor(inference=True)  # translation: placeholders on, paired pre/post
        self._count_processor = _load_processor(inference=False)  # counting: never queues placeholder maps

    def count_tokens(self, text: str) -> int:
        """Source length the model sees (language tags + pieces + EOS). Side-effect free."""
        batch = self._count_processor.preprocess_batch([text], src_lang=self.src_lang, tgt_lang=self.tgt_lang)
        return len(self.tokenizer(batch[0], add_special_tokens=True)["input_ids"])

    def _discard_queued_maps(self, n: int) -> None:
        """Pop the ``n`` maps a failed batch left behind so the next batch stays aligned."""
        try:
            self.processor.postprocess_batch([""] * n, lang=self.tgt_lang)
        except Exception:  # pragma: no cover - best effort; re-create the processor instead
            self.processor = _load_processor(inference=True)

    def translate_batch(self, sentences: list[str]) -> list[str]:
        if not sentences:
            return []
        outputs: list[str] = [""] * len(sentences)
        idx = [i for i, s in enumerate(sentences) if s.strip()]
        bs = max(1, self.cfg.batch_size)
        for start in range(0, len(idx), bs):
            sub = idx[start : start + bs]
            batch = self.processor.preprocess_batch(
                [sentences[i] for i in sub], src_lang=self.src_lang, tgt_lang=self.tgt_lang
            )
            try:
                enc = self.tokenizer(
                    batch,
                    truncation=True,
                    max_length=self.cfg.max_input_tokens,
                    padding="longest",
                    return_tensors="pt",
                    return_attention_mask=True,
                ).to(self.cfg.device)
                with self._torch.inference_mode():
                    gen = self.model.generate(
                        **enc,
                        use_cache=True,
                        min_length=0,
                        max_new_tokens=self.cfg.max_new_tokens,
                        num_beams=self.cfg.num_beams,
                        num_return_sequences=1,
                    )
                decoded = self.tokenizer.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=True)
            except Exception:
                self._discard_queued_maps(len(sub))
                raise
            post = self.processor.postprocess_batch(decoded, lang=self.tgt_lang)
            for i, text in zip(sub, post, strict=True):
                outputs[i] = text
        return outputs
