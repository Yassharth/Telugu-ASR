"""Score every finished arm on the slice, bootstrap them jointly, and judge the pre-registered rules.

All arms are scored on the same clips and every bootstrap draw resamples the same speakers for all
arms (stratified by dialect), so a contrast's interval reflects only the arm-to-arm difference: the
speaker effect, which dominates the interval of any single WER level, cancels.
"""

from __future__ import annotations

import itertools
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from telugu_asr.ablation.design import half_width_ratio
from telugu_asr.ablation.scaling import B_GRID, PowerLaw, fit_power_law, prior_from_ladder
from telugu_asr.data.manifest import Utterance, read_hypotheses, read_manifest
from telugu_asr.eval.metrics import word_counts

ARM_ORDER = ["zs", "r4", "r16", "r64", "r64_long", "full"]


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


def fit_draws(hours: Sequence[float], draws: np.ndarray, h0: float = 0.0) -> np.ndarray:
    """Refit the power law to every bootstrap draw; returns params (n, 3) as (a, c, b). Vectorised over b."""
    h = np.asarray(hours, dtype=float) + h0
    x = h[None, :] ** -B_GRID[:, None]  # (G, k)
    xm = x.mean(1, keepdims=True)
    sxx = ((x - xm) ** 2).sum(1)  # (G,)
    out = np.zeros((draws.shape[0], 3))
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
    return out


def _verdict(
    rule: dict[str, Any], c: dict[str, Any] | None, prior_stated: dict[str, Any], prior_refit: dict[str, Any]
) -> dict[str, Any]:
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
            "note": "training 4x longer at 64 h lowers WER" if hi < 0 else "4x more steps at 64 h does not help",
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
    rho = _icc(full, hb)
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
    pr = cfg["prior"]
    rung_hours = [float(h) for h in cfg["rungs"]["hours"]]
    prior = prior_from_ladder(pr["ladder_hours"], pr["ladder_wer"], float(pr["zero_shot_wer"]))
    prior_refit = prior.summary(rung_hours, float(pr["full_hours"]))
    summary: dict[str, Any] = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "slice": {
            "n_utts": len(slice_utts),
            "n_speakers": len({u.speaker for u in slice_utts}),
            "per_dialect": {
                d: sum(u.dialect == d for u in slice_utts) for d in sorted({u.dialect or "unknown" for u in slice_utts})
            },
        },
        "prior": {"stated": pr["stated"], "refit": prior_refit},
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
        done = [a for a in arms if a.track == track and a.status == "done" and Path(a.hyps_path).exists()]
        hyps = {}
        for a in done:
            h = read_hypotheses(a.hyps_path)
            if slice_ids <= set(h):
                hyps[a.name] = {k: v for k, v in h.items() if k in slice_ids}
        tsum: dict[str, Any] = {"levels": {}, "contrasts": [], "fit": None}
        if hyps:
            names, groups, e, r, cov = _speaker_matrix(slice_utts, hyps)
            jb = JointBootstrap(names, groups, e, r, boot["n_resamples"], boot["ci"], boot["seed"])
            jbs[track] = jb
            tsum["levels"] = {n: jb.level(n) for n in names}
            tsum["coverage"] = cov
            present = [n for n in ARM_ORDER if n in names]
            for x, y in itertools.pairwise(present):
                tsum["contrasts"].append(jb.contrast(x, y))
            tsum["fit"] = _track_fit(cfg, track, jb, arms, prior.h_equiv)
        summary["tracks"][track] = tsum
    for rule in cfg.get("rules") or []:
        jb_opt = jbs.get(rule["track"])
        entry: dict[str, Any] = {k: rule[k] for k in ("id", "track", "title") if k in rule}
        entry["expect"] = rule.get("expect")
        if rule.get("expect") == "endpoint":
            fit = summary["tracks"].get(rule["track"], {}).get("fit")
            entry.update(_endpoint_verdict(cfg, rule["track"], fit))
        else:
            a, b = rule["contrast"]
            c = jb_opt.contrast(a, b, rule.get("metric", "wer")) if jb_opt and {a, b} <= set(jb_opt.names) else None
            entry["contrast"] = c
            entry.update(_verdict(rule, c, pr["stated"], prior_refit))
        summary["rules"].append(entry)
    summary["design_check"] = design_check(cfg, slice_utts, boot)
    return summary


def _track_fit(
    cfg: dict[str, Any], track: str, jb: JointBootstrap, arms: list[Arm], prior_heq: float
) -> dict[str, Any] | None:
    budget = int(cfg["budget"]["steps"])
    rung_pts = []
    for a in arms:
        if a.track == track and a.name in jb.names and a.hours and a.steps == budget and a.name != "full":
            rung_pts.append((float(a.hours), a.name))
    rung_pts.sort()
    if len(rung_pts) < 2:
        return None
    hours = [h for h, _ in rung_pts]
    names = [n for _, n in rung_pts]
    tcfg = cfg["tracks"][track]
    include_zs = track == "M" and "zs" in jb.names
    h0 = prior_heq if include_zs else 0.0
    if include_zs:
        hours, names = [0.0, *hours], ["zs", *names]
    y = np.array([jb.level(n)["wer"] for n in names])
    law = fit_power_law(hours, y, h0=h0)
    draws = np.stack([jb.level_draws(n) for n in names], axis=1)
    params = fit_draws(hours, draws, h0=h0)
    grid = np.unique(np.r_[np.geomspace(1, 300, 60), hours[1:] if include_zs else hours])
    curve_draws = params[:, [0]] + params[:, [1]] * (grid[None, :] + h0) ** -params[:, [2]]
    alpha = (1 - float(cfg["bootstrap"].get("ci", 0.95))) / 2
    out: dict[str, Any] = {
        "points": [{"arm": n, "hours": h, "wer": float(w)} for n, h, w in zip(names, hours, y, strict=True)],
        "law": law.to_dict(),
        "h0": h0,
        "b_ci": [float(x) for x in np.quantile(params[:, 2], [alpha, 1 - alpha])],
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
            "predicted": float(PowerLaw(**law.to_dict()).wer(h_ep)),
            "predicted_ci": [float(x) for x in np.quantile(pd, [alpha, 1 - alpha])],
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
        f"Generated {s['generated']}. Slice: {s['slice']['n_utts']} clips, {s['slice']['n_speakers']} speakers.",
        "",
        "| Rule | Track | Title | Δ (B−A) | 95% CI | Verdict |",
        "|---|---|---|---|---|---|",
    ]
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
        lines.append(f"| {r['id']} | {r['track']} | {r['title']} | {d} | {ci} | **{r['verdict']}** |")
    for t, ts in s["tracks"].items():
        if not ts["levels"]:
            continue
        lines += ["", f"## Track {t}", "", "| Arm | WER | 95% CI | dialect gap |", "|---|---|---|---|"]
        for n, lv in ts["levels"].items():
            lines.append(f"| {n} | {lv['wer']:.2f} | {lv['ci'][0]:.2f}–{lv['ci'][1]:.2f} | {lv['gap']['value']:.2f} |")
    return "\n".join(lines) + "\n"
