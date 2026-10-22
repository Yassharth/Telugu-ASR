"""E5 shallow-decoder students on a tiny M2M100 (the architecture IndicTrans2's code is copied from)."""

from __future__ import annotations

from typing import Any

import pytest

from telugu_asr.mt.student import select_layers


@pytest.mark.parametrize(
    ("n", "k", "strategy", "expected"),
    [
        (18, 2, "spread", [0, 17]),
        (18, 4, "spread", [0, 6, 11, 17]),
        (18, 1, "spread", [17]),
        (6, 6, "spread", [0, 1, 2, 3, 4, 5]),
        (18, 3, "bottom", [0, 1, 2]),
        (18, 3, "top", [15, 16, 17]),
    ],
)
def test_select_layers(n: int, k: int, strategy: str, expected: list[int]) -> None:
    assert select_layers(n, k, strategy) == expected  # type: ignore[arg-type]


@pytest.mark.parametrize("k", range(1, 19))
def test_spread_always_returns_k_distinct_layers(k: int) -> None:
    idx = select_layers(18, k)
    assert len(idx) == k and len(set(idx)) == k and idx[-1] == 17


def test_select_layers_rejects_bad_counts() -> None:
    with pytest.raises(ValueError):
        select_layers(4, 5)
    with pytest.raises(ValueError):
        select_layers(4, 0)
    with pytest.raises(ValueError):
        select_layers(4, 2, "middle")  # type: ignore[arg-type]


def _tiny_m2m(dec_layers: int = 4) -> Any:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import M2M100Config, M2M100ForConditionalGeneration

    torch.manual_seed(0)
    cfg = M2M100Config(
        vocab_size=64,
        d_model=16,
        encoder_layers=3,
        decoder_layers=dec_layers,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        max_position_embeddings=64,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
        decoder_start_token_id=2,
        dropout=0.0,
    )
    return M2M100ForConditionalGeneration(cfg).eval()


def test_make_student_keeps_selected_decoder_layers_and_generates() -> None:
    from telugu_asr.mt.student import make_student

    teacher = _tiny_m2m()
    import torch

    student, rec = make_student(teacher, decoder_layers=2)
    assert rec["decoder_kept"] == [0, 3] and rec["params_after"] < rec["params_before"]
    assert len(student.get_decoder().layers) == 2 == student.config.decoder_layers
    assert len(teacher.get_decoder().layers) == 4  # teacher untouched (deep copy)
    t_last = teacher.get_decoder().layers[3].fc1.weight
    assert torch.equal(student.get_decoder().layers[1].fc1.weight, t_last)
    ids = torch.tensor([[5, 6, 7, 2]])
    out = student.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=4, num_beams=2)
    assert out.shape[0] == 1


def test_make_student_can_shrink_the_encoder_and_renumbers_layer_idx() -> None:
    from telugu_asr.mt.student import make_student

    teacher = _tiny_m2m()
    from torch import nn

    for i, layer in enumerate(teacher.get_decoder().layers):  # simulate newer cache code
        layer.self_attn.layer_idx = i
    student, rec = make_student(teacher, decoder_layers=2, encoder_layers=2, strategy="bottom", inplace=True)
    assert student is teacher and rec["encoder_kept"] == [0, 1]
    assert len(student.get_encoder().layers) == 2 == student.config.encoder_layers
    assert [lyr.self_attn.layer_idx for lyr in student.get_decoder().layers] == [0, 1]
    assert isinstance(student.get_decoder().layers, nn.ModuleList)
