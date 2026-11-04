"""IndicConformer backends.

* ``HFIndicConformer``  - ``ai4bharat/indic-conformer-600m-multilingual`` via transformers
  ``trust_remote_code`` (MIT, HF-gated: accept the terms and ``huggingface-cli login`` first).
  Call signature per the model card: ``model(wav[1, T], "te", "ctc" | "rnnt")``.
* ``NeMoIndicConformer`` - Telugu-only ``indicconformer_stt_te_hybrid_ctc_rnnt_large`` (size not verified)
  ``.nemo`` checkpoint, loaded with AI4Bharat's NeMo fork. This is the backend used for
  fine-tuning and for torch dynamic INT8 experiments, because its modules are plain PyTorch.

Both expose CTC and RNNT decoding of the same encoder: the decode head is a research variable
(WP2), so it is a config switch, not a code change.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from telugu_asr.audio.io import Audio
from telugu_asr.config import ASRConfig


def _as_text(item: Any) -> str:
    """Normalise the many shapes NeMo/remote code return (str, Hypothesis, list, tuple)."""
    if item is None:
        return ""
    if isinstance(item, str):
        return item
    if hasattr(item, "text"):
        return str(item.text)
    if isinstance(item, (list, tuple)) and item:
        return _as_text(item[0])
    return str(item)


class HFIndicConformer:
    def __init__(self, cfg: ASRConfig) -> None:
        try:
            import torch
            from transformers import AutoModel
        except ImportError as e:  # pragma: no cover
            raise ImportError("install extras: pip install 'telugu-asr[models]'") from e
        self._torch = torch
        self.cfg = cfg
        self.decoder: str = cfg.decoder  # ASRModel declares a mutable ``str`` attribute
        self.model = AutoModel.from_pretrained(cfg.model_id, trust_remote_code=True)
        if hasattr(self.model, "to"):
            try:
                self.model = self.model.to(cfg.device)
            except Exception:  # remote code may wrap ONNX sessions that cannot be moved
                pass

    def transcribe(self, chunks: list[Audio], sample_rate: int = 16000) -> list[str]:
        if sample_rate != 16000:
            raise ValueError("IndicConformer expects 16 kHz input")
        out: list[str] = []
        with self._torch.inference_mode():
            for wav in chunks:
                if wav.size == 0:
                    out.append("")
                    continue
                t = self._torch.from_numpy(wav).unsqueeze(0)
                out.append(_as_text(self.model(t, self.cfg.language, self.decoder)).strip())
        return out


class NeMoIndicConformer:
    def __init__(self, cfg: ASRConfig) -> None:
        if not cfg.nemo_path:
            raise ValueError("asr.nemo_path must point to the Telugu .nemo checkpoint")
        try:
            from nemo.collections.asr.models import ASRModel as NeMoASR
        except ImportError as e:  # pragma: no cover
            raise ImportError("install AI4Bharat's NeMo fork (branch nemo-v2): see docs/SETUP.md") from e
        self.cfg = cfg
        self.decoder: str = cfg.decoder
        self.model = NeMoASR.restore_from(restore_path=cfg.nemo_path, map_location=cfg.device)
        self.model.eval()
        # Hybrid CTC/RNNT models expose the active head via ``cur_decoder``.
        if hasattr(self.model, "cur_decoder"):
            self.model.cur_decoder = cfg.decoder

    def transcribe(self, chunks: list[Audio], sample_rate: int = 16000) -> list[str]:
        import soundfile as sf

        results: list[str] = [""] * len(chunks)
        with tempfile.TemporaryDirectory() as tmp:
            paths: list[str] = []
            keep: list[int] = []
            for i, wav in enumerate(chunks):
                if wav.size == 0:
                    continue
                p = Path(tmp) / f"{i}.wav"
                sf.write(str(p), wav, sample_rate, subtype="PCM_16")
                paths.append(str(p))
                keep.append(i)
            if not paths:
                return results
            kwargs: dict[str, Any] = {"batch_size": 8}
            try:  # the AI4Bharat fork takes language_id; upstream NeMo does not
                hyps = self.model.transcribe(paths, language_id=self.cfg.language, **kwargs)
            except TypeError:
                hyps = self.model.transcribe(paths, **kwargs)
            if isinstance(hyps, tuple):  # RNNT: (best_hyps, all_hyps)
                hyps = hyps[0]
            for i, h in zip(keep, hyps, strict=True):
                results[i] = _as_text(h).strip()
        return results

    @property
    def torch_module(self) -> Any:
        """Underlying nn.Module, for quantization and parameter counting."""
        return self.model
