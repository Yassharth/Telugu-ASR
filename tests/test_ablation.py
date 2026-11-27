from __future__ import annotations

import numpy as np
import pytest

from telugu_asr.ablation.analysis import (
    JointBootstrap,
    _verdict,
    fit_draws,
    fit_draws_pinned,
    speaker_variance,
    stratified_weights,
)
from telugu_asr.ablation.design import build_slice, half_width_ratio, hours_of, rung_order, slice_hash, take_hours
from telugu_asr.ablation.scaling import fit_power_law, prior_from_ladder, rederive_prior
from telugu_asr.data.manifest import Utterance


def _utts(n_spk: int = 8, per: int = 5, dur: float = 10.0) -> list[Utterance]:
    out = []
    for s in range(n_spk):
        for k in range(per):
            out.append(Utterance(f"u{s}_{k}", f"/x/{s}_{k}.wav", "a b c", dur, f"s{s}", f"D{s % 4 + 1}"))
    return out


def test_slice_caps_per_speaker_and_is_deterministic() -> None:
    utts = _utts()
    a = build_slice(utts, 3, seed=1)
    assert len(a) == 8 * 3
    assert max(sum(u.speaker == s for u in a) for s in {u.speaker for u in a}) == 3
    assert [u.id for u in a] == [u.id for u in build_slice(utts, 3, seed=1)]
    assert len(build_slice(utts, 3, seed=1, exclude={"u0_0", "u0_1", "u0_2", "u0_3"})) == 3 * 7 + 1


def test_rungs_are_nested_balanced_and_spread_over_speakers() -> None:
    order = rung_order(_utts(n_spk=16, per=20), seed=3)
    small, big = take_hours(order, 0.1), take_hours(order, 0.5)
    assert {u.id for u in small} <= {u.id for u in big}
    assert hours_of(small) >= 0.1
    assert len({u.speaker for u in small}) == 16  # round-robin reaches every speaker first
    dialects = [u.dialect for u in small]
    assert max(dialects.count(d) for d in set(dialects)) - min(dialects.count(d) for d in set(dialects)) <= 1


def test_half_width_ratio() -> None:
    assert half_width_ratio(3, 14, 0.0) == pytest.approx(np.sqrt(14 / 3))
    assert half_width_ratio(3, 14, 1.0) == pytest.approx(1.0)
    assert 0.8 < half_width_ratio(3, 13.9, 0.4) < 0.9 or half_width_ratio(3, 13.9, 0.4) > 1.0


def test_power_law_recovers_known_curve() -> None:
    h = np.array([1.0, 4, 16, 64])
    y = 10 + 30 * h**-0.4
    law = fit_power_law(h, y)
    assert law.b == pytest.approx(0.4, abs=0.01)
    assert law.a == pytest.approx(10, abs=0.2)
    assert law.h_equivalent(float(law.wer(16.0))) == pytest.approx(16.0, rel=1e-3)


def test_prior_from_published_ladder() -> None:
    p = prior_from_ladder([1, 10, 20, 40], [42.6, 28.1, 25.4, 22.9], 26.9)
    assert 10 < p.h_equiv < 18
    assert p.gain(0, 64) > p.gain(64, 98) > 0


def test_fit_draws_matches_point_fit() -> None:
    h = [4.0, 16.0, 64.0]
    y = np.array([[30.0, 26.0, 23.0]])
    a, c, b = fit_draws(h, y)[0]
    law = fit_power_law(h, y[0])
    assert (a, c, b) == pytest.approx((law.a, law.c, law.b), rel=1e-6, abs=1e-6)


def test_stratified_weights_keep_group_sizes() -> None:
    groups = ["D1"] * 5 + ["D2"] * 3
    w = stratified_weights(groups, 50, seed=0)
    assert np.all(w[:, :5].sum(1) == 5) and np.all(w[:, 5:].sum(1) == 3)


def test_joint_bootstrap_paired_interval_is_narrower_than_level() -> None:
    rng = np.random.default_rng(0)
    n_spk = 40
    spk_effect = rng.normal(0, 8, n_spk)  # large shared speaker effect
    ref = np.full(n_spk, 100.0)
    e_a = np.clip(25 + spk_effect + rng.normal(0, 1, n_spk), 0, None)
    e_b = np.clip(e_a - 2 + rng.normal(0, 1, n_spk), 0, None)
    jb = JointBootstrap(
        ["a", "b"], [f"D{i % 4}" for i in range(n_spk)], np.stack([e_a, e_b]), np.stack([ref, ref]), 500
    )
    c = jb.contrast("a", "b")
    lv = jb.level("a")
    assert c["delta"] < 0 and c["ci"][1] < 0
    assert c["half_width"] < (lv["ci"][1] - lv["ci"][0]) / 2 / 3


def test_per_speaker_slice_is_stable_under_other_speakers_changes() -> None:
    utts = _utts(n_spk=10, per=8)
    full = {u.id for u in build_slice(utts, 3, seed=5)}
    without_s0 = {u.id for u in build_slice([u for u in utts if u.speaker != "s0"], 3, seed=5)}
    assert without_s0 == {i for i in full if not i.startswith("u0_")}
    old = {u.id for u in build_slice([u for u in utts if u.speaker != "s0"], 3, seed=5, scheme="global_rng")}
    assert old != {
        i for i in {u.id for u in build_slice(utts, 3, seed=5, scheme="global_rng")} if not i.startswith("u0_")
    }
    assert len(build_slice(utts, None, seed=5)) == len(utts)
    with pytest.raises(ValueError):
        build_slice(utts, 3, scheme="nope")


def test_slice_hash_ignores_order_and_sees_membership() -> None:
    assert slice_hash(["b", "a"]) == slice_hash(["a", "b"])
    assert slice_hash(["a", "b"]) != slice_hash(["a", "c"])


def _sim(tau: float, n_spk: int = 120, per: int = 15, words: int = 12, seed: int = 0) -> tuple[list[Utterance], dict]:
    rng = np.random.default_rng(seed)
    utts, hyps = [], {}
    for s in range(n_spk):
        p = float(np.clip(rng.normal(0.25, tau), 0.01, 0.99))
        for k in range(per):
            e = int(rng.binomial(words, p))
            uid = f"u{s}_{k}"
            utts.append(Utterance(uid, "/x.wav", " ".join(["a"] * words), 3.0, f"s{s}", f"D{s % 4 + 1}"))
            hyps[uid] = " ".join(["x"] * e + ["a"] * (words - e))
    return utts, hyps


def test_speaker_variance_recovers_tau_and_flags_truncation() -> None:
    utts, hyps = _sim(0.06)
    v = speaker_variance(utts, hyps, n_boot=300)
    assert 4.0 < v["tau_pts"] < 8.0 and v["tau_pts_ci"][0] < 6.0 < v["tau_pts_ci"][1]
    assert v["truncation_rate"] == 0.0 and v["deff_empirical"] > 1.5
    assert 0 < v["mean_shrinkage"] < 1
    flat = speaker_variance(*_sim(0.0), n_boot=300)
    assert flat["tau_pts"] < 2.0 and flat["truncation_rate"] > 0.2 and flat["mean_shrinkage"] > 0.8


def test_floor_pinning_is_reported() -> None:
    h = [4.0, 16.0, 64.0]
    y = np.array([[40.0, 20.0, 5.0], [30.0, 26.0, 23.0]])  # first draw wants a negative floor
    params, pinned = fit_draws_pinned(h, y)
    assert pinned.tolist() == [True, False] and params[0, 0] == 0.0
    assert fit_power_law(h, y[0]).pinned and not fit_power_law(h, y[1]).pinned


def test_rederived_prior_uses_the_real_pool_and_the_stated_exponent() -> None:
    rd = rederive_prior([1, 10, 20, 40], [42.6, 28.1, 25.4, 22.9], 26.9, [4, 16, 64], 155.89, 0.32)
    assert rd["stated_b"]["law"]["b"] == pytest.approx(0.32)
    at98 = prior_from_ladder([1, 10, 20, 40], [42.6, 28.1, 25.4, 22.9], 26.9, b=0.32).summary([4, 16, 64], 98)
    assert rd["stated_b"]["gain_full_over_64h"] > at98["gain_full_over_64h"] > 0


def test_verdicts() -> None:
    stated = {"gain_64h": 5.0}
    refit = {"gain_64h": 6.0}
    neg = {"expect": "negative"}
    assert _verdict(neg, {"ci": (-2.0, -0.5)}, stated, refit)["verdict"] == "PASS"
    assert _verdict(neg, {"ci": (0.2, 1.0)}, stated, refit)["verdict"] == "FAIL"
    assert _verdict(neg, {"ci": (-1.0, 0.5)}, stated, refit)["verdict"] == "INCONCLUSIVE"
    assert _verdict(neg, None, stated, refit)["verdict"] == "MISSING"
    pg = {"expect": "prior_gain", "prior_key": "gain_64h"}
    assert _verdict(pg, {"ci": (-5.5, -4.2)}, stated, refit)["verdict"] == "PASS"
    assert _verdict(pg, {"ci": (-3.0, -2.0)}, stated, refit)["verdict"] == "FAIL"
    nw = {"expect": "not_widened", "margin": 1.0}
    assert _verdict(nw, {"ci": (-0.5, 0.6)}, stated, refit)["verdict"] == "PASS"
    assert _verdict(nw, {"ci": (0.1, 2.0)}, stated, refit)["verdict"] == "FAIL"
    assert _verdict({"expect": "classify"}, {"ci": (-1.0, -0.1)}, stated, refit)["verdict"] == "STEP-LIMITED"
