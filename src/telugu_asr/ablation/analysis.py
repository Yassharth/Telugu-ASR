"""Score every finished arm on the slice, bootstrap them jointly, and judge the pre-registered rules.

All arms are scored on the same clips and every bootstrap draw resamples the same speakers for all
arms (stratified by dialect), so a contrast's interval reflects only the arm-to-arm difference: the
speaker effect, which dominates the interval of any single WER level, cancels.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from telugu_asr.ablation.design import half_width_ratio, slice_hash
from telugu_asr.ablation.scaling import B_GRID, fit_power_law, prior_from_ladder, rederive_prior
from telugu_asr.data.manifest import Utterance, read_hypotheses, read_manifest
from telugu_asr.eval.metrics import word_counts

ARM_ORDER = ["zs", "r4", "r16", "r64", "full", "r4_long", "r16_long", "r64_long", "full_long"]

# The descriptive contrast table (B - A), each pair reported when both arms exist: the data ladder at S, the
# 4x-steps arm against its S arm, and the data ladder at 4x S. Rules name their own contrasts.
CONTRAST_PAIRS = [
    ("zs", "r4"),
    ("r4", "r16"),
    ("r16", "r64"),
    ("r64", "full"),
    ("r4", "r4_long"),
    ("r16", "r16_long"),
    ("r64", "r64_long"),
    ("full", "full_long"),
    ("r4_long", "r16_long"),
    ("r16_long", "r64_long"),
    ("r64_long", "full_long"),
    # Track M learning-rate sweep (added 2026-12-02): each lr against the grid's 1e-4, zero-shot -> 4 h, the 4 h -> 16 h
    # ladder and 4x steps, at each swept lr
    ("r4", "r4_lr3e-5"),
    ("r4", "r4_lr1e-5"),
    ("r16", "r16_lr3e-5"),
    ("r16", "r16_lr1e-5"),
    ("zs", "r4_lr3e-5"),
    ("zs", "r4_lr1e-5"),
    ("r4_lr3e-5", "r16_lr3e-5"),
    ("r4_lr1e-5", "r16_lr1e-5"),
    ("r4_lr3e-5", "r4_long_lr3e-5"),
    ("r16_lr3e-5", "r16_long_lr3e-5"),
    ("r4_lr1e-5", "r4_long_lr1e-5"),
    ("r16_lr1e-5", "r16_long_lr1e-5"),
    # Track M extra seeds (added 2026-12-02): 64 h -> full within each seed
    ("r64_s2", "full_s2"),
    ("r64_s3", "full_s3"),
    # Track M ladder at lr 1e-5 (added 2026-12-02): against 1e-4, the data ladder at S and 4x S, and 4x steps
    ("r64", "r64_lr1e-5"),
    ("full", "full_lr1e-5"),
    ("r16_lr1e-5", "r64_lr1e-5"),
    ("r64_lr1e-5", "full_lr1e-5"),
    ("r64_lr1e-5", "r64_long_lr1e-5"),
    ("full_lr1e-5", "full_long_lr1e-5"),
    ("r4_long_lr1e-5", "r16_long_lr1e-5"),
    ("r16_long_lr1e-5", "r64_long_lr1e-5"),
    ("r64_long_lr1e-5", "full_long_lr1e-5"),
    ("zs", "full_lr1e-5"),
]


def _pairs(names: Sequence[str]) -> list[tuple[str, str]]:
    return [(a, b) for a, b in CONTRAST_PAIRS if a in names and b in names]


@dataclass(slots=True)
class Arm:
    track: str
    name: str
    label: str
    hyps_path: str
    hours: float | None
    steps: int | None
    status: str
    meta: dict[str, Any]


def discover_arms(root: str | Path, cfg: dict[str, Any]) -> list[Arm]:
    """Arms are ``<root>/<track>/<arm>/hyps.jsonl`` (+ ``meta.json``), plus configured reference arms."""
    arms: list[Arm] = []
    for track, tcfg in (cfg.get("tracks") or {}).items():
        for name, ref in (tcfg.get("reference_arms") or {}).items():
            if Path(ref["hyps"]).exists():
                arms.append(Arm(track, name, ref.get("label", name), ref["hyps"], 0.0, 0, "done", {"reference": True}))
        tdir = Path(root) / track
        if not tdir.is_dir():
            continue
        for adir in sorted(tdir.iterdir()):
            meta_p, hyp_p = adir / "meta.json", adir / "hyps.jsonl"
            meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
            status = meta.get("status", "done" if hyp_p.exists() else "pending")
            arms.append(
                Arm(
                    track,
                    adir.name,
                    meta.get("label", adir.name),
                    str(hyp_p),
                    meta.get("hours"),
                    meta.get("steps"),
                    status,
                    meta,
                )
            )
    return arms


def _speaker_matrix(
    utts: Sequence[Utterance], hyps_by_arm: dict[str, dict[str, str]]
) -> tuple[list[str], list[str], np.ndarray, np.ndarray, dict[str, Any]]:
    """Per-speaker (errors, ref words) for each arm -> E, R of shape (arms, speakers)."""
    speakers = sorted({u.speaker for u in utts})
    sidx = {s: i for i, s in enumerate(speakers)}
    dialect_of = {u.speaker: u.dialect or "unknown" for u in utts}
    names = list(hyps_by_arm)
    e = np.zeros((len(names), len(speakers)))
    r = np.zeros((len(names), len(speakers)))
    coverage: dict[str, Any] = {}
    for ai, name in enumerate(names):
        hyps = hyps_by_arm[name]
        missing = 0
        for u in utts:
            if u.id not in hyps:
                missing += 1
            c = word_counts(u.text, hyps.get(u.id, ""))
            e[ai, sidx[u.speaker]] += c.errors
            r[ai, sidx[u.speaker]] += c.ref_len
        coverage[name] = {"missing": missing, "n": len(utts)}
    return names, [dialect_of[s] for s in speakers], e, r, coverage


def stratified_weights(groups: Sequence[str], n: int, seed: int) -> np.ndarray:
    """(n, speakers) multiplicities: speakers resampled with replacement within each group."""
    rng = np.random.default_rng(seed)
    g = np.asarray(groups)
    w = np.zeros((n, len(g)))
    for grp in sorted(set(groups)):
        idx = np.flatnonzero(g == grp)
        draws = rng.integers(0, len(idx), size=(n, len(idx)))
        for k in range(len(idx)):  # bincount per row, vectorised over columns
            np.add.at(w, (np.arange(n), idx[draws[:, k]]), 1.0)
    return w


class JointBootstrap:
    """WER levels, per-dialect levels and contrasts for many arms under the same speaker draws."""

    def __init__(
        self,
        names: list[str],
        groups: list[str],
        e: np.ndarray,
        r: np.ndarray,
        n: int = 2000,
        ci: float = 0.95,
        seed: int = 13,
    ) -> None:
        self.names, self.groups, self.e, self.r = names, groups, e, r
        self.alpha = (1.0 - ci) / 2.0
        self.w = stratified_weights(groups, n, seed)
        self.dialects = sorted(set(groups))
        g = np.asarray(groups)
        self.masks = {d: g == d for d in self.dialects}
        self.draws_all = self._rates(np.ones(len(groups), dtype=bool))  # (n, arms)
        self.draws_dia = {d: self._rates(m) for d, m in self.masks.items()}
        stack = np.stack([self.draws_dia[d] for d in self.dialects])  # (D, n, arms)
        self.draws_gap = stack.max(axis=0) - stack.min(axis=0)

    def _rates(self, mask: np.ndarray) -> np.ndarray:
        w = self.w[:, mask]
        return 100.0 * (w @ self.e[:, mask].T) / np.maximum(w @ self.r[:, mask].T, 1.0)

    def _point(self, mask: np.ndarray) -> np.ndarray:
        return 100.0 * self.e[:, mask].sum(1) / np.maximum(self.r[:, mask].sum(1), 1.0)

    def _ci(self, draws: np.ndarray) -> tuple[float, float]:
        lo, hi = np.quantile(draws, [self.alpha, 1 - self.alpha])
        return float(lo), float(hi)

    def level(self, arm: str) -> dict[str, Any]:
        i = self.names.index(arm)
        all_mask = np.ones(len(self.groups), dtype=bool)
        out: dict[str, Any] = {"wer": float(self._point(all_mask)[i]), "ci": self._ci(self.draws_all[:, i])}
        out["dialects"] = {
            d: {"wer": float(self._point(m)[i]), "ci": self._ci(self.draws_dia[d][:, i])} for d, m in self.masks.items()
        }
        pts = [out["dialects"][d]["wer"] for d in self.dialects]
        out["gap"] = {"value": max(pts) - min(pts), "ci": self._ci(self.draws_gap[:, i])}
        return out

    def contrast(self, a: str, b: str, metric: str = "wer") -> dict[str, Any]:
        """B - A in points (negative = B better). ``metric``: wer | dialect_gap | a dialect code."""
        ia, ib = self.names.index(a), self.names.index(b)
        if metric == "dialect_gap":
            d = self.draws_gap[:, ib] - self.draws_gap[:, ia]
            point = self.level(b)["gap"]["value"] - self.level(a)["gap"]["value"]
        elif metric in self.draws_dia:
            d = self.draws_dia[metric][:, ib] - self.draws_dia[metric][:, ia]
            p = self._point(self.masks[metric])
            point = float(p[ib] - p[ia])
        else:
            d = self.draws_all[:, ib] - self.draws_all[:, ia]
            p = self._point(np.ones(len(self.groups), dtype=bool))
            point = float(p[ib] - p[ia])
        lo, hi = self._ci(d)
        return {
            "a": a,
            "b": b,
            "metric": metric,
            "delta": float(point),
            "ci": (lo, hi),
            "half_width": (hi - lo) / 2.0,
            "p_b_better": float(np.mean(d < 0)),
        }

    def level_draws(self, arm: str) -> np.ndarray:
        return self.draws_all[:, self.names.index(arm)]


def fit_draws_pinned(hours: Sequence[float], draws: np.ndarray, h0: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Refit the power law to every bootstrap draw -> (params (n, 3) as (a, c, b), pinned (n,) bool).

    ``pinned[i]`` is True when draw i's best fit has its floor ``a`` held at 0 because the free fit went
    negative. A high pinning rate means the extrapolation leans on that constraint, not on the data.
    """
    h = np.asarray(hours, dtype=float) + h0
    x = h[None, :] ** -B_GRID[:, None]  # (G, k)
    xm = x.mean(1, keepdims=True)
    sxx = ((x - xm) ** 2).sum(1)  # (G,)
    out = np.zeros((draws.shape[0], 3))
    pinned = np.zeros(draws.shape[0], dtype=bool)
    for i, y in enumerate(draws):
        ym = y.mean()
        c = ((x - xm) * (y - ym)).sum(1) / np.maximum(sxx, 1e-12)
        a = ym - c * xm[:, 0]
        neg = a < 0  # floor pinned at 0 where the free fit goes negative
        c = np.where(neg, (x * y).sum(1) / np.maximum((x * x).sum(1), 1e-12), c)
        a = np.where(neg, 0.0, a)
        sse = ((a[:, None] + c[:, None] * x - y) ** 2).sum(1)
        j = int(np.argmin(sse))
        out[i] = (a[j], c[j], B_GRID[j])
        pinned[i] = bool(neg[j])
    return out, pinned


def fit_draws(hours: Sequence[float], draws: np.ndarray, h0: float = 0.0) -> np.ndarray:
    """Refit the power law to every bootstrap draw; returns params (n, 3) as (a, c, b). Vectorised over b."""
    return fit_draws_pinned(hours, draws, h0)[0]


def _clip_counts(
    utts: Sequence[Utterance], hyps: dict[str, str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Per clip (errors, ref words, speaker index); clips with an empty reference are dropped."""
    speakers = sorted({u.speaker for u in utts})
    sidx = {s: i for i, s in enumerate(speakers)}
    e, n, s = [], [], []
    for u in utts:
        c = word_counts(u.text, hyps.get(u.id, ""))
        if c.ref_len > 0:
            e.append(c.errors)
            n.append(c.ref_len)
            s.append(sidx[u.speaker])
    return np.asarray(e, float), np.asarray(n, float), np.asarray(s, int), speakers


def speaker_variance(
    utts: Sequence[Utterance], hyps: dict[str, str], n_boot: int = 2000, ci: float = 0.95, seed: int = 13
) -> dict[str, Any]:
    """Between-speaker spread of WER, tau, by a positive-part moment estimator with pooled (shrunk) noise.

    Clip i of speaker s has e_i errors in n_i reference words; speaker WER p_s = E_s / N_s.
      * Within-speaker noise: one dispersion phi per word, pooled over all speakers,
        phi = sum (e_i - p_s n_i)^2 / n_i / (clips - speakers), so Var(p_s | speaker) = phi / N_s. With ~3 clips
        a per-speaker variance is too noisy to weight by; pooling is full shrinkage of it.
      * tau^2 (DerSimonian-Laird): max(0, (Q - (k - 1)) / (S1 - S2 / S1)) with w_s = N_s / phi.
      * Speaker shrinkage: the empirical-Bayes estimate pulls p_s towards the pooled WER by
        B_s = (phi / N_s) / (phi / N_s + tau^2); ``mean_shrinkage`` is the average B_s (1 = no speaker signal).
      * rho between two clips of one speaker with the mean clip length nbar: tau^2 / (tau^2 + phi / nbar).
    A speaker bootstrap (stratified by dialect when known) gives intervals and the share of draws where
    tau^2 is truncated at 0. ``deff_empirical`` is the cluster-bootstrap variance of WER over the
    clip-bootstrap variance, the precision loss from speaker clustering measured directly.
    """
    e, n, s, speakers = _clip_counts(utts, hyps)
    k = len(speakers)
    if k < 3 or len(e) <= k:
        return {"n_speakers": k, "n_clips": len(e), "note": "too few clips per speaker to separate tau from noise"}
    E, N = np.bincount(s, e, k), np.bincount(s, n, k)
    m = np.bincount(s, minlength=k).astype(float)
    p = E / np.maximum(N, 1.0)
    R = np.bincount(s, (e - p[s] * n) ** 2 / n, k)  # within-speaker squared residuals, per word
    df = m - 1.0

    def est(c: np.ndarray) -> dict[str, np.ndarray]:  # c: (draws, k) speaker multiplicities
        phi = (c @ R) / np.maximum(c @ df, 1.0)
        cn = c @ N
        pbar = (c @ E) / cn
        cochran_q = (c * N * (p[None, :] - pbar[:, None]) ** 2).sum(1) / phi
        s1 = cn / phi
        s2 = (c @ (N**2)) / phi**2
        kk = c.sum(1)
        raw = (cochran_q - (kk - 1.0)) / np.maximum(s1 - s2 / s1, 1e-12)
        tau2 = np.maximum(raw, 0.0)
        nbar = cn / (c @ m)
        v = phi[:, None] / N[None, :]
        shrink = (c * (v / (v + tau2[:, None]))).sum(1) / kk
        return {"raw": raw, "tau2": tau2, "phi": phi, "rho": tau2 / (tau2 + phi / nbar), "shrink": shrink}

    point = {key: float(val[0]) for key, val in est(np.ones((1, k))).items()}
    dialect_of = {u.speaker: u.dialect or "unknown" for u in utts}
    w = stratified_weights([dialect_of[x] for x in speakers], n_boot, seed)
    bs = est(w)
    alpha = (1.0 - ci) / 2.0

    def q(x: np.ndarray) -> list[float]:
        return [float(v) for v in np.quantile(x, [alpha, 1 - alpha])]

    # Design effect measured directly: speaker-cluster bootstrap vs clip bootstrap of the pooled WER.
    var_cluster = float(np.var(100.0 * (w @ E) / (w @ N)))
    rng = np.random.default_rng(seed + 1)
    idx = rng.integers(0, len(e), size=(n_boot, len(e)))
    var_clip = float(np.var(100.0 * e[idx].sum(1) / n[idx].sum(1)))
    deff = var_cluster / max(var_clip, 1e-12)
    m_eff = float(np.square(m).sum()) / float(m.sum())  # size-weighted clips per speaker
    return {
        "n_speakers": k,
        "n_clips": len(e),
        "clips_per_speaker": float(m.mean()),
        "tau_pts": 100.0 * float(np.sqrt(point["tau2"])),
        "tau_pts_ci": [100.0 * float(np.sqrt(x)) for x in q(bs["tau2"])],
        "tau2_raw": point["raw"],
        "tau2_truncated": bool(point["raw"] <= 0.0),
        "truncation_rate": float(np.mean(bs["raw"] <= 0.0)),
        "phi": point["phi"],
        "rho": point["rho"],
        "rho_ci": q(bs["rho"]),
        "mean_shrinkage": point["shrink"],
        "mean_shrinkage_ci": q(bs["shrink"]),
        "deff_empirical": deff,
        "rho_implied_by_deff": (deff - 1.0) / max(m_eff - 1.0, 1e-12),
        "m_eff": m_eff,
    }


def _verdict(
    rule: dict[str, Any], c: dict[str, Any] | None, prior_stated: dict[str, Any], prior_refit: dict[str, Any]
) -> dict[str, Any]:
    """``prior_stated`` / ``prior_refit``: the two predictions a prior_gain rule is judged on (stated, shown)."""
    if c is None:
        return {"verdict": "MISSING"}
    lo, hi = c["ci"]
    kind = rule.get("expect", "negative")
    if kind == "negative":
        v = "PASS" if hi < 0 else "FAIL" if lo > 0 else "INCONCLUSIVE"
        return {"verdict": v}
    if kind == "classify":
        return {
            "verdict": "STEP-LIMITED" if hi < 0 else "DATA-LIMITED",
            "note": "training 4x longer lowers WER" if hi < 0 else "4x more steps does not help",
        }
    if kind == "prior_gain":
        key = rule["prior_key"]
        stated, refit = -float(prior_stated[key]), -float(prior_refit[key])
        return {
            "verdict": "PASS" if lo <= stated <= hi else "FAIL",
            "predicted_delta_stated": stated,
            "predicted_delta_refit": refit,
            "refit_inside_ci": bool(lo <= refit <= hi),
        }
    if kind == "not_widened":
        margin = float(rule.get("margin", 1.0))
        v = "FAIL" if lo > 0 else "PASS" if hi < margin else "INCONCLUSIVE"
        return {"verdict": v, "margin": margin}
    return {"verdict": "MISSING", "note": f"unknown expect {kind!r}"}


def _icc(utts: Sequence[Utterance], hyps: dict[str, str]) -> float:
    """One-way ANOVA ICC of per-utterance WER within speaker (unbalanced-n estimator)."""
    by: dict[str, list[float]] = {}
    for u in utts:
        by.setdefault(u.speaker, []).append(word_counts(u.text, hyps.get(u.id, "")).rate)
    groups = [np.asarray(v) for v in by.values() if len(v) >= 1]
    k, n = len(groups), sum(len(g) for g in groups)
    grand = np.concatenate(groups).mean()
    ssb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ssw = sum(((g - g.mean()) ** 2).sum() for g in groups)
    msb, msw = ssb / (k - 1), ssw / max(n - k, 1)
    n0 = (n - sum(len(g) ** 2 for g in groups) / n) / (k - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw))


def design_check(cfg: dict[str, Any], slice_utts: Sequence[Utterance], boot: dict[str, Any]) -> dict[str, Any] | None:
    dc = cfg.get("design_check")
    if not dc or not all(Path(p).exists() for p in (dc["manifest"], dc["a"]["hyps"], dc["b"]["hyps"])):
        return None
    full = read_manifest(dc["manifest"])
    ha, hb = read_hypotheses(dc["a"]["hyps"]), read_hypotheses(dc["b"]["hyps"])
    n, ci, seed = int(boot["n_resamples"]), float(boot["ci"]), int(boot["seed"])
    out: dict[str, Any] = {"a": dc["a"]["label"], "b": dc["b"]["label"]}
    for tag, utts in (("slice", list(slice_utts)), ("full", full)):
        names, groups, e, r, _ = _speaker_matrix(utts, {"a": ha, "b": hb})
        jb = JointBootstrap(names, groups, e, r, n, ci, seed)
        lv = jb.level("b")
        dia_hw = {d: (v["ci"][1] - v["ci"][0]) / 2 for d, v in lv["dialects"].items()}
        con = jb.contrast("a", "b")
        con_d = {d: jb.contrast("a", "b", d)["half_width"] for d in jb.dialects}
        out[tag] = {
            "n_utts": len(utts),
            "n_speakers": len({u.speaker for u in utts}),
            "clips_per_speaker": len(utts) / len({u.speaker for u in utts}),
            "wer_b": lv["wer"],
            "abs_half_width": (lv["ci"][1] - lv["ci"][0]) / 2,
            "dialect_half_width": dia_hw,
            "dialect_half_width_mean": float(np.mean(list(dia_hw.values()))),
            "paired_delta": con["delta"],
            "paired_half_width": con["half_width"],
            "paired_dialect_half_width": con_d,
        }
    sv = speaker_variance(full, hb, n, ci, seed)
    out["speaker_variance"] = sv
    out["speaker_variance_slice"] = speaker_variance(list(slice_utts), hb, n, ci, seed)
    out["icc_rho_anova"] = _icc(full, hb)  # the earlier estimator, per-clip WER rates, unweighted: kept for comparison
    rho = float(sv["rho"])
    out["icc_rho"] = rho
    m_s, m_f = out["slice"]["clips_per_speaker"], out["full"]["clips_per_speaker"]
    out["formula"] = {
        "rho": rho,
        "half_width_ratio_slice_over_full": half_width_ratio(m_s, m_f, rho),
        "ratio_band": {str(x): half_width_ratio(m_s, m_f, x) for x in (0.2, 0.4, 0.6)},
        "empirical_ratio": out["slice"]["dialect_half_width_mean"] / out["full"]["dialect_half_width_mean"],
    }
    return out


def analyze(cfg: dict[str, Any], root: str | Path = "runs/ablation") -> dict[str, Any]:
    boot = cfg.get("bootstrap") or {}
    boot = {
        "n_resamples": int(boot.get("n_resamples", 2000)),
        "ci": float(boot.get("ci", 0.95)),
        "seed": int(boot.get("seed", 13)),
    }
    slice_utts = read_manifest(cfg["slice"]["out"])
    slice_ids = {u.id for u in slice_utts}
    # The prior is optional: the Hindi replication has no published ladder to test, so it has no prior rules.
    pr = cfg.get("prior") or {}
    rung_hours = [float(h) for h in cfg["rungs"]["hours"]]
    prior = prior_from_ladder(pr["ladder_hours"], pr["ladder_wer"], float(pr["zero_shot_wer"])) if pr else None
    prior_refit = prior.summary(rung_hours, float(pr["full_hours"])) if prior else {}
    rederived = (
        rederive_prior(
            pr["ladder_hours"],
            pr["ladder_wer"],
            float(pr["zero_shot_wer"]),
            rung_hours,
            float(pr.get("full_hours_actual", pr["full_hours"])),
            float(pr["stated"]["b"]),
        )
        if pr
        else None
    )
    h_equiv = prior.h_equiv if prior else None
    summary: dict[str, Any] = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "language": cfg.get("language", "te"),
        "slice": _slice_info(cfg["slice"], slice_utts),
        "prior": {"stated": pr["stated"], "refit": prior_refit, "rederived": rederived} if pr else {},
        "tracks": {},
        "rules": [],
        "bootstrap": boot,
    }
    rungs_meta = Path(cfg["rungs"]["out_dir"]) / "rungs.json"
    if rungs_meta.exists():
        summary["rungs"] = json.loads(rungs_meta.read_text(encoding="utf-8"))
    arms = discover_arms(root, cfg)
    summary["arms"] = [
        {
            "track": a.track,
            "name": a.name,
            "label": a.label,
            "hours": a.hours,
            "steps": a.steps,
            "status": a.status,
            "meta": a.meta,
        }
        for a in arms
    ]
    jbs: dict[str, JointBootstrap] = {}
    for track in cfg.get("tracks") or {}:
        hyps, rejected = _arm_hyps(arms, track, "test", slice_ids, summary["slice"]["sha256"])
        tsum: dict[str, Any] = {"levels": {}, "contrasts": [], "fit": None, "rejected": rejected}
        if hyps:
            names, groups, e, r, cov = _speaker_matrix(slice_utts, hyps)
            jb = JointBootstrap(names, groups, e, r, boot["n_resamples"], boot["ci"], boot["seed"])
            jbs[track] = jb
            tsum["levels"] = {n: jb.level(n) for n in names}
            tsum["coverage"] = cov
            tsum["contrasts"] = [jb.contrast(x, y) for x, y in _pairs(names)]
            steps = int(cfg["budget"]["steps"])
            tsum["fit"] = _track_fit(cfg, track, jb, arms, h_equiv, steps, "full")
            long_steps = steps * int(cfg["budget"].get("long_multiplier", 4))
            tsum["fit_long"] = _track_fit(cfg, track, jb, arms, h_equiv, long_steps, "full_long")
            tsum["speaker_variance"] = {
                n: speaker_variance(slice_utts, h, boot["n_resamples"], boot["ci"], boot["seed"])
                for n, h in hyps.items()
            }
        summary["tracks"][track] = tsum
    jbs_dev: dict[str, JointBootstrap] = {}
    dev_cfg = cfg.get("dev_slice")
    if dev_cfg and Path(dev_cfg["out"]).exists():
        dev_utts = read_manifest(dev_cfg["out"])
        dev_ids = {u.id for u in dev_utts}
        summary["dev"] = {"slice": _slice_info(dev_cfg, dev_utts), "tracks": {}}
        for track in cfg.get("tracks") or {}:
            hyps, rejected = _arm_hyps(arms, track, "dev", dev_ids, summary["dev"]["slice"]["sha256"])
            dsum: dict[str, Any] = {"levels": {}, "contrasts": [], "rejected": rejected}
            if hyps:
                names, groups, e, r, cov = _speaker_matrix(dev_utts, hyps)
                jb = JointBootstrap(names, groups, e, r, boot["n_resamples"], boot["ci"], boot["seed"])
                jbs_dev[track] = jb
                dsum["levels"] = {n: jb.level(n) for n in names}
                dsum["coverage"] = cov
                dsum["contrasts"] = [jb.contrast(x, y) for x, y in _pairs(names)]
            summary["dev"]["tracks"][track] = dsum
    for rule in cfg.get("rules") or []:
        on_dev = rule.get("slice") == "dev"
        jb_opt = (jbs_dev if on_dev else jbs).get(rule["track"])
        entry: dict[str, Any] = {k: rule[k] for k in ("id", "track", "title") if k in rule}
        entry["expect"] = rule.get("expect")
        entry["slice"] = "dev" if on_dev else "test"
        if rule.get("expect") == "endpoint":
            fit = summary["tracks"].get(rule["track"], {}).get("fit")
            entry.update(_endpoint_verdict(cfg, rule["track"], fit))
        else:
            a, b = rule["contrast"]
            c = jb_opt.contrast(a, b, rule.get("metric", "wer")) if jb_opt and {a, b} <= set(jb_opt.names) else None
            entry["contrast"] = c
            if rule.get("expect") == "prior_gain" and not pr:
                entry.update({"verdict": "MISSING", "note": "no prior in this config"})
            elif rule.get("prior_source") == "rederived" and rederived:
                entry.update(_verdict(rule, c, rederived["stated_b"], rederived["refit"]))
                entry["prior_hours"] = rederived["full_hours"]
            else:
                entry.update(_verdict(rule, c, pr.get("stated", {}), prior_refit))
        if "predict" in rule:  # a replication rule states the verdict the original result predicts
            entry["predict"] = rule["predict"]
            entry["replicates"] = None if entry["verdict"] == "MISSING" else entry["verdict"] == rule["predict"]
            if rule.get("replicates_rule"):
                entry["replicates_rule"] = rule["replicates_rule"]
        summary["rules"].append(entry)
    summary["design_check"] = design_check(cfg, slice_utts, boot)
    return summary


def _slice_info(scfg: dict[str, Any], utts: Sequence[Utterance]) -> dict[str, Any]:
    digest = slice_hash(u.id for u in utts)
    pinned = scfg.get("sha256")
    return {
        "path": scfg["out"],
        "n_utts": len(utts),
        "n_speakers": len({u.speaker for u in utts}),
        "per_dialect": {
            d: sum((u.dialect or "unknown") == d for u in utts) for d in sorted({u.dialect or "unknown" for u in utts})
        },
        "scheme": scfg.get("scheme", "per_speaker"),
        "sha256": digest,
        "pinned_sha256": pinned,
        "hash_ok": None if not pinned else digest == pinned,
    }


def _arm_hyps(
    arms: Sequence[Arm], track: str, slice_name: str, ids: set[str], digest: str
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """Hypotheses of every finished arm that covers the slice, and the arms rejected with the reason.

    An arm whose meta records a different slice hash is rejected even if its ids happen to cover the slice.
    Arms decoded before hashes were recorded are accepted on id coverage alone.
    """
    hyps: dict[str, dict[str, str]] = {}
    rejected: dict[str, str] = {}
    for a in arms:
        if a.track != track:
            continue
        path = Path(a.hyps_path) if slice_name == "test" else Path(a.hyps_path).with_name(f"hyps_{slice_name}.jsonl")
        if a.meta.get("reference") and slice_name != "test":
            continue
        if (slice_name == "test" and a.status != "done") or not path.exists():
            continue
        recorded = (a.meta.get("slices") or {}).get(slice_name, {}).get("sha256")
        if recorded and recorded != digest:
            rejected[a.name] = f"decoded on slice {recorded[:12]}, analysing {digest[:12]}"
            continue
        h = read_hypotheses(path)
        if not ids <= set(h):
            rejected[a.name] = f"{len(ids - set(h))} slice clips missing"
            continue
        hyps[a.name] = {k: v for k, v in h.items() if k in ids}
    return hyps, rejected


def _track_fit(
    cfg: dict[str, Any],
    track: str,
    jb: JointBootstrap,
    arms: list[Arm],
    prior_heq: float | None,
    steps: int,
    holdout: str,
) -> dict[str, Any] | None:
    """Power law over the ladder arms trained exactly ``steps`` steps; ``holdout`` (the full pool) is predicted, not
    fitted. Sweep and extra-seed arms share rungs and step counts with the ladder but never enter the fit."""
    from telugu_asr.ablation import LADDER_ARMS

    rung_pts = []
    held: Arm | None = None
    for a in arms:
        if a.track != track or a.name not in jb.names or not a.hours or a.steps != steps:
            continue
        if a.name not in LADDER_ARMS:
            continue
        if a.name == holdout:
            held = a
        else:
            rung_pts.append((float(a.hours), a.name))
    rung_pts.sort()
    if len(rung_pts) < 2:
        return None
    hours = [h for h, _ in rung_pts]
    names = [n for _, n in rung_pts]
    tcfg = cfg["tracks"][track]
    # zero-shot enters the fit only through the prior's h-equivalent; without a prior the fit is over the rungs alone
    include_zs = track == "M" and "zs" in jb.names and prior_heq is not None
    h0 = float(prior_heq) if include_zs and prior_heq is not None else 0.0
    if include_zs:
        hours, names = [0.0, *hours], ["zs", *names]
    y = np.array([jb.level(n)["wer"] for n in names])
    law = fit_power_law(hours, y, h0=h0)
    draws = np.stack([jb.level_draws(n) for n in names], axis=1)
    params, pinned = fit_draws_pinned(hours, draws, h0=h0)
    grid = np.unique(np.r_[np.geomspace(1, 300, 60), hours[1:] if include_zs else hours])
    curve_draws = params[:, [0]] + params[:, [1]] * (grid[None, :] + h0) ** -params[:, [2]]
    alpha = (1 - float(cfg["bootstrap"].get("ci", 0.95))) / 2
    out: dict[str, Any] = {
        "steps": steps,
        "points": [{"arm": n, "hours": h, "wer": float(w)} for n, h, w in zip(names, hours, y, strict=True)],
        "law": law.to_dict(),
        "h0": h0,
        "b_ci": [float(x) for x in np.quantile(params[:, 2], [alpha, 1 - alpha])],
        "a_ci": [float(x) for x in np.quantile(params[:, 0], [alpha, 1 - alpha])],
        "floor_pinned": bool(law.pinned),
        "floor_pin_rate": float(pinned.mean()),
        "n_params": 3,
        "n_points": len(names),
        "curve": {
            "hours": grid.tolist(),
            "wer": law.wer(grid).tolist(),
            "lo": np.quantile(curve_draws, alpha, axis=0).tolist(),
            "hi": np.quantile(curve_draws, 1 - alpha, axis=0).tolist(),
        },
    }
    ep = tcfg.get("published_endpoint")
    if ep:
        h_ep = float(ep["hours"])
        pd = params[:, 0] + params[:, 1] * (h_ep + h0) ** -params[:, 2]
        out["endpoint"] = {
            "hours": h_ep,
            "published": float(ep["wer"]),
            "band": float(ep["band"]),
            "predicted": float(law.wer(h_ep)),
            "predicted_ci": [float(x) for x in np.quantile(pd, [alpha, 1 - alpha])],
        }
    if held is not None and held.hours:
        h_h = float(held.hours)
        ph = params[:, 0] + params[:, 1] * (h_h + h0) ** -params[:, 2]
        out["holdout"] = {
            "arm": held.name,
            "hours": h_h,
            "measured": float(jb.level(held.name)["wer"]),
            "predicted": float(law.wer(h_h)),
            "predicted_ci": [float(x) for x in np.quantile(ph, [alpha, 1 - alpha])],
        }
    return out


def _endpoint_verdict(cfg: dict[str, Any], track: str, fit: dict[str, Any] | None) -> dict[str, Any]:
    if not fit or "endpoint" not in fit:
        return {"verdict": "MISSING"}
    if len(fit.get("points", [])) < 3:  # a, c, b: two rungs fit exactly and say nothing about extrapolation
        return {"verdict": "MISSING", "endpoint": fit["endpoint"], "note": "needs >= 3 trained rungs"}
    ep = fit["endpoint"]
    err = ep["predicted"] - ep["published"]
    return {"verdict": "PASS" if abs(err) <= ep["band"] else "FAIL", "endpoint": ep, "error": err}


def to_markdown(s: dict[str, Any]) -> str:
    lines = [
        "# Ablation summary",
        "",
        f"Generated {s['generated']}. Test slice: {s['slice']['n_utts']} clips, {s['slice']['n_speakers']} speakers, "
        f"sha256 {s['slice']['sha256'][:12]} (pinned match: {s['slice']['hash_ok']}).",
    ]
    if s.get("dev"):
        d = s["dev"]["slice"]
        lines.append(
            f"Dev slice: {d['n_utts']} clips, {d['n_speakers']} speakers, sha256 {d['sha256'][:12]} "
            f"(pinned match: {d['hash_ok']})."
        )
    lines += ["", "| Rule | Slice | Title | Δ (B−A) | 95% CI | Verdict |", "|---|---|---|---|---|---|"]
    for r in s["rules"]:
        c = r.get("contrast")
        d = f"{c['delta']:+.2f}" if c else "–"
        ci = f"{c['ci'][0]:+.2f} … {c['ci'][1]:+.2f}" if c else "–"
        if r.get("expect") == "endpoint" and r.get("endpoint"):
            ep = r["endpoint"]
            d, ci = (
                f"{ep['predicted']:.2f} vs {ep['published']:.2f}",
                f"{ep['predicted_ci'][0]:.1f} … {ep['predicted_ci'][1]:.1f}",
            )
        verdict = f"**{r['verdict']}**"
        if r.get("replicates") is not None:
            verdict += f" ({'replicates' if r['replicates'] else 'does not replicate'} {r.get('replicates_rule', '')})"
        lines.append(f"| {r['id']} | {r.get('slice', 'test')} | {r['title']} | {d} | {ci} | {verdict} |")
    blocks = [(f"Track {t}", ts) for t, ts in s["tracks"].items()]
    blocks += [(f"Track {t}, dev slice", ts) for t, ts in (s.get("dev") or {}).get("tracks", {}).items()]
    for title, ts in blocks:
        if not ts["levels"]:
            continue
        lines += ["", f"## {title}", "", "| Arm | WER | 95% CI | dialect gap | τ (pts) | ρ | τ² truncated |"]
        lines.append("|---|---|---|---|---|---|---|")
        sv = ts.get("speaker_variance") or {}
        for n, lv in ts["levels"].items():
            v = sv.get(n) or {}
            tau, rho, trunc = "–", "–", "–"
            if "tau_pts" in v:
                tau = f"{v['tau_pts']:.2f} ({v['tau_pts_ci'][0]:.2f}–{v['tau_pts_ci'][1]:.2f})"
                rho = f"{v['rho']:.3f} ({v['rho_ci'][0]:.3f}–{v['rho_ci'][1]:.3f})"
                trunc = f"{v['truncation_rate']:.0%} of draws"
            ci = f"{lv['ci'][0]:.2f}–{lv['ci'][1]:.2f}"
            lines.append(f"| {n} | {lv['wer']:.2f} | {ci} | {lv['gap']['value']:.2f} | {tau} | {rho} | {trunc} |")
        for fit in (ts.get("fit"), ts.get("fit_long")):
            if not fit:
                continue
            lines.append(
                f"\nFit at {fit.get('steps', '?')} steps: b = {fit['law']['b']:.2f} "
                f"({fit['b_ci'][0]:.2f}–{fit['b_ci'][1]:.2f}), floor a = "
                f"{fit['law']['a']:.2f}; {fit['n_points']} points for {fit['n_params']} parameters; floor pinned "
                f"at 0 in the point fit: {fit['floor_pinned']}, in {fit['floor_pin_rate']:.1%} of bootstrap draws."
            )
            ho = fit.get("holdout")
            if ho:
                lines.append(
                    f"Held out: {ho['arm']} ({ho['hours']:.1f} h) measured {ho['measured']:.2f}, predicted "
                    f"{ho['predicted']:.2f} ({ho['predicted_ci'][0]:.2f}–{ho['predicted_ci'][1]:.2f})."
                )
    rd = (s.get("prior") or {}).get("rederived")
    if rd:
        lines += [
            "",
            f"## Prior re-derived at {rd['full_hours']:.2f} h",
            "",
            "| Law | b | h-equivalent | gain by 64 h | 64 h → full | share of available gain at 64 h |",
            "|---|---|---|---|---|---|",
        ]
        for name, p in (("stated b", rd["stated_b"]), ("refit", rd["refit"])):
            lines.append(
                f"| {name} | {p['law']['b']:.3f} | {p['h_equiv']:.1f} h | {p['gain_64h']:.2f} | "
                f"{p['gain_full_over_64h']:.2f} | {p['share_captured_at_top_rung']:.0%} |"
            )
    dc = s.get("design_check")
    if dc and dc.get("speaker_variance"):
        v = dc["speaker_variance"]
        lines += [
            "",
            "## Speaker variance (design check, zero-shot RNNT, full test)",
            "",
            f"τ = {v['tau_pts']:.2f} WER pts ({v['tau_pts_ci'][0]:.2f}–{v['tau_pts_ci'][1]:.2f}); ρ = {v['rho']:.3f} "
            f"({v['rho_ci'][0]:.3f}–{v['rho_ci'][1]:.3f}); τ² truncated at 0 in {v['truncation_rate']:.1%} of draws; "
            f"mean shrinkage {v['mean_shrinkage']:.2f}; empirical design effect {v['deff_empirical']:.2f} "
            f"(implied ρ {v['rho_implied_by_deff']:.3f}). Earlier ANOVA estimate: {dc['icc_rho_anova']:.3f}.",
        ]
    return "\n".join(lines) + "\n"
