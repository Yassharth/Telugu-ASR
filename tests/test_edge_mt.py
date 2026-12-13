"""Decoding loops of the edge MT (telugu_asr.edge.mt) on a toy decoder.

Agreement with transformers on the real models is measured by tools/mt_parity.py export (greedy: rule T3; beam 5:
report-only). These tests pin the loop logic without model files.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("sentencepiece")

from telugu_asr.edge.mt import Translator, _Finished

EOS, A, B = 2, 3, 4  # 2 is also the decoder start token, as in IndicTrans2


def _toy(dist: dict[int, dict[int, float]]) -> Translator:
    """A Translator whose decoder gives next-token probabilities that depend only on the token fed in."""
    tr = object.__new__(Translator)
    tr.L, tr.H, tr.D, tr.eos, tr.start = 1, 1, 1, EOS, EOS

    def step(tokens: np.ndarray, am: np.ndarray, cross: np.ndarray, past: np.ndarray) -> tuple[np.ndarray, ...]:
        logits = np.full((tokens.shape[0], 5), -30.0, dtype=np.float32)
        for i, t in enumerate(tokens[:, 0].tolist()):
            for tok, p in dist.get(t, {}).items():  # tokens without a distribution: flat, never competitive
                logits[i, tok] = math.log(p)
        present = np.zeros((*past.shape[:4], past.shape[4] + 1, past.shape[5]), dtype=np.float32)
        return logits, present

    tr._step = step  # type: ignore[method-assign]
    return tr


CROSS = np.zeros((1, 2, 1, 1, 3, 1), dtype=np.float32)
AM = np.ones((1, 3), dtype=np.int64)


def test_beam_finds_the_better_sequence_greedy_misses() -> None:
    # greedy: A (0.6) then </s> (0.4): log(0.24)/2 = -0.71; beam: B (0.4) then </s> (0.95): log(0.38)/2 = -0.48
    tr = _toy({EOS: {A: 0.6, B: 0.4}, A: {EOS: 0.4, A: 0.3, B: 0.3}, B: {EOS: 0.95, A: 0.025, B: 0.025}})
    assert tr._greedy(CROSS, AM, 10) == [A, EOS]
    assert tr._beam(CROSS, AM, 2, 10) == [B, EOS]


def test_length_limit_without_eos() -> None:
    tr = _toy({EOS: {A: 0.9, B: 0.1}, A: {A: 0.9, B: 0.1}, B: {A: 0.9, B: 0.1}})
    assert tr._greedy(CROSS, AM, 4) == [A, A, A, A]  # no </s> appended at the limit
    assert tr._beam(CROSS, AM, 3, 4) == [A, A, A, A]


def test_finished_keeps_the_best_n_and_breaks_ties_like_transformers() -> None:
    f = _Finished(2, 1.0)
    f.add([1], -2.0, 2)  # -1.0
    f.add([2], -1.0, 2)  # -0.5
    f.add([3], -3.0, 2)  # -1.5: worse than both, not kept
    assert sorted(t[0] for _, t in f.hyps) == [1, 2]
    assert f.worst == -1.0
    f.add([4], -1.0, 2)  # -0.5 again: replaces the worst; the tie goes to the later hypothesis
    assert f.best() == [4]
    assert not _Finished(2, 1.0).is_done(-0.1, 5)  # fewer than n finished: never done
    # done once the worst kept score (-0.5) is at least the best live sum over the generated length (cur_len - 1)
    assert f.is_done(-3.0, 6)  # -3.0 / 5 = -0.6
    assert not f.is_done(-2.4, 6)  # -2.4 / 5 = -0.48
