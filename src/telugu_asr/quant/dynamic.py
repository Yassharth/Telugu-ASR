"""Post-training INT8 for CPU edge targets.

``quantize_linear_int8`` applies PyTorch dynamic quantization (weights INT8 per-channel, activations
quantized on the fly) to ``nn.Linear`` layers only. It works on any PyTorch model, including
IndicTrans2's custom architecture, and is the cheapest first measurement for WP3.

Caveats that the evaluation must check, not assume:
* Conformer convolution modules are not touched by dynamic quantization (Linear only).
* A community INT8 IndicConformer-600M build was reported at 29.39 WER vs 15.08 FP32; layer
  sensitivity matters, hence ``exclude`` and ``sensitivity_scan`` below.
* Whisper-style INT8 needed the last encoder layer's output projection and final norm kept in
  float; analogous exclusions may be needed here.
"""

from __future__ import annotations

import copy
import io
from collections.abc import Callable, Iterable

import torch
from torch import nn


def model_size_mb(model: nn.Module) -> float:
    """Serialized state_dict size in MB (what ships to the device, before compression)."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1e6


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _set_submodule(root: nn.Module, name: str, new: nn.Module) -> None:
    parent_name, _, child = name.rpartition(".")
    parent = root.get_submodule(parent_name) if parent_name else root
    setattr(parent, child, new)


def quantize_linear_int8(model: nn.Module, exclude: Iterable[str] = (), inplace: bool = False) -> nn.Module:
    """Dynamic INT8 on every nn.Linear except modules whose qualified name contains an ``exclude`` pattern."""
    target = model if inplace else copy.deepcopy(model)
    patterns = tuple(exclude)
    if not patterns:
        return torch.ao.quantization.quantize_dynamic(target, {nn.Linear}, dtype=torch.qint8, inplace=True)
    for name, mod in list(target.named_modules()):
        if isinstance(mod, nn.Linear) and not any(p in name for p in patterns):
            q = torch.ao.quantization.quantize_dynamic(nn.Sequential(mod), {nn.Linear}, dtype=torch.qint8)
            _set_submodule(target, name, q[0])
    return target


def sensitivity_scan(
    model: nn.Module,
    evaluate: Callable[[nn.Module], float],
    groups: dict[str, str],
) -> dict[str, float]:
    """Quantize one group of Linear layers at a time and record the metric (e.g. dev WER).

    ``groups`` maps a label to a name substring, e.g. {"enc_ff": "encoder.layers", "dec": "decoder"}.
    Lower-is-better metrics: the groups with the largest increase are candidates for ``exclude``.
    """
    results = {"fp32": evaluate(model)}
    for label, pattern in groups.items():
        q = copy.deepcopy(model)
        for name, mod in list(q.named_modules()):
            if isinstance(mod, nn.Linear) and pattern in name:
                _set_submodule(
                    q,
                    name,
                    torch.ao.quantization.quantize_dynamic(nn.Sequential(mod), {nn.Linear}, dtype=torch.qint8)[0],
                )
        results[label] = evaluate(q)
    return results
