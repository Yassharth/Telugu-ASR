"""Deep-encoder / shallow-decoder students for edge MT (experiment E5).

At batch size 1 on CPU, latency is dominated by sequential decoder steps; the encoder runs once in
parallel. Kasai et al. (ICLR 2021) report that a 12-layer encoder with a 1-layer decoder matched or
beat 6-6 BLEU at 2.7-2.9x the speed (batch 1, GPU, with sequence-level distillation; without
distillation the 12-1 model lost 1.4 BLEU on WMT16 En-De). IT2-Dist-200M is 18-18; an 18-2 or
18-4 student removes 14-16 decoder layers (~4.2M parameters each, about 59-67M in total).

``make_student`` copies a teacher (normally IT2-Dist-200M itself, so the encoder, embeddings and
the kept decoder layers start trained) and keeps ``decoder_layers`` of its decoder layers. The
student must then be trained, ideally on teacher outputs (sequence-level KD, ``telugu-asr
distill-data``) with ``telugu-asr mt-train --full``. Untrained, a pruned decoder translates poorly.

Layer choice ``spread`` keeps evenly spaced layers including the first and the last (the last
layer feeds the output projection it was trained with); ``bottom`` keeps the first k (the classic
"truncate" initialisation); ``top`` keeps the last k.
"""

from __future__ import annotations

import copy
from typing import Any, Literal

Strategy = Literal["spread", "bottom", "top"]


def select_layers(n_total: int, n_keep: int, strategy: Strategy = "spread") -> list[int]:
    """Indices of the layers to keep, ascending."""
    if not 1 <= n_keep <= n_total:
        raise ValueError(f"cannot keep {n_keep} of {n_total} layers")
    if strategy == "bottom":
        return list(range(n_keep))
    if strategy == "top":
        return list(range(n_total - n_keep, n_total))
    if strategy != "spread":
        raise ValueError(f"unknown strategy {strategy!r}")
    if n_keep == 1:
        return [n_total - 1]
    step = (n_total - 1) / (n_keep - 1)
    idx = sorted({round(i * step) for i in range(n_keep)})
    return idx


def _renumber(layer: Any, new_idx: int) -> None:
    """Newer attention/cache code stores ``layer_idx`` on modules; keep it consistent."""
    for module in layer.modules():
        if hasattr(module, "layer_idx"):
            module.layer_idx = new_idx


def _shrink(stack: Any, keep: list[int]) -> None:
    from torch import nn

    layers = stack.layers
    new = nn.ModuleList([layers[i] for i in keep])
    for j, layer in enumerate(new):
        _renumber(layer, j)
    stack.layers = new


def make_student(
    teacher: Any,
    decoder_layers: int,
    encoder_layers: int | None = None,
    strategy: Strategy = "spread",
    inplace: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Shallow-decoder copy of an encoder-decoder model with ``get_encoder()/get_decoder()``.

    Returns the student and a record of the kept layer indices and parameter counts.
    """
    model = teacher if inplace else copy.deepcopy(teacher)
    before = sum(p.numel() for p in model.parameters())
    dec = model.get_decoder()
    n_dec = len(dec.layers)
    keep_dec = select_layers(n_dec, decoder_layers, strategy)
    _shrink(dec, keep_dec)
    model.config.decoder_layers = len(keep_dec)
    record: dict[str, Any] = {"decoder_kept": keep_dec, "decoder_from": n_dec, "strategy": strategy}
    if encoder_layers is not None:
        enc = model.get_encoder()
        n_enc = len(enc.layers)
        keep_enc = select_layers(n_enc, encoder_layers, strategy)
        _shrink(enc, keep_enc)
        model.config.encoder_layers = len(keep_enc)
        if getattr(model.config, "num_hidden_layers", None) == n_enc:
            model.config.num_hidden_layers = len(keep_enc)
        record.update({"encoder_kept": keep_enc, "encoder_from": n_enc})
    record["params_before"] = before
    record["params_after"] = sum(p.numel() for p in model.parameters())
    return model, record
