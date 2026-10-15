"""IndicTrans2 via Hugging Face transformers + IndicTransToolkit.

Models (MIT): ``ai4bharat/indictrans2-indic-en-dist-200M`` (te->en, ~211M params) and
``ai4bharat/indictrans2-indic-indic-dist-320M`` (te->hi direct). The IndicProcessor performs the
script normalisation/tagging the models were trained with; skipping it changes outputs
(community INT8 builds that use NFKC-only preprocessing are not reference-equivalent).
"""

from __future__ import annotations

from typing import Any

from telugu_asr.config import MTConfig


def _load_processor() -> Any:
    try:
        from IndicTransToolkit.processor import IndicProcessor  # >= 1.0 layout
    except ImportError:
        try:
            from IndicTransToolkit import IndicProcessor  # older layout
        except ImportError as e:  # pragma: no cover
            raise ImportError("pip install IndicTransToolkit (or 'telugu-asr[models]')") from e
    return IndicProcessor(inference=True)


class IndicTrans2Translator:
    def __init__(self, cfg: MTConfig) -> None:
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError as e:  # pragma: no cover
            raise ImportError("install extras: pip install 'telugu-asr[models]'") from e
        self._torch = torch
        self.cfg = cfg
        model_id = cfg.model_ids[cfg.target]
        self.src_lang = cfg.src_lang
        self.tgt_lang = cfg.tgt_langs[cfg.target]
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_id, trust_remote_code=True)
        model.eval()
        if cfg.quantize_int8:
            from telugu_asr.quant.dynamic import quantize_linear_int8

            if cfg.device != "cpu":
                raise ValueError("torch dynamic INT8 runs on CPU only; set mt.device: cpu")
            model = quantize_linear_int8(model)
        self.model = model.to(cfg.device)
        self.processor = _load_processor()

    def count_tokens(self, text: str) -> int:
        batch = self.processor.preprocess_batch([text], src_lang=self.src_lang, tgt_lang=self.tgt_lang)
        return len(self.tokenizer(batch[0], add_special_tokens=True)["input_ids"])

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
            post = self.processor.postprocess_batch(decoded, lang=self.tgt_lang)
            for i, text in zip(sub, post, strict=True):
                outputs[i] = text
        return outputs
