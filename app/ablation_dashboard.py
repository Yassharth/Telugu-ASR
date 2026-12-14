"""Supervisor dashboard for the ASR fine-tuning ablation.

Run from the repo root:   .\\.venv\\Scripts\\streamlit run app/ablation_dashboard.py
Reads runs/ablation/summary.json (re-generated with the button in the sidebar or
`telugu-asr ablation analyze`), the per-arm train_log.jsonl / hyps.jsonl, and configs/ablation.yaml.
The Edge models tab reads CTC-only releases (docs/EDGE.md) from models/edge/, or from EDGE_MODELS_DIR if set.
The Report tab renders docs/REPORT.md and its figures (docs/figures/), read live from the repo.
"""

from __future__ import annotations

import importlib.util
import json
import os
import posixpath
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from telugu_asr.ablation import GRID, TRACK_ARMS  # noqa: E402
from telugu_asr.config import load_yaml  # noqa: E402
from telugu_asr.eval.metrics import word_counts  # noqa: E402

ROOT = REPO / "runs" / "ablation"
CFG_PATH = REPO / "configs" / "ablation.yaml"
ARM_LABEL = {
    "zs": "zero-shot",
    "r4": "4 h",
    "r16": "16 h",
    "r64": "64 h",
    "r64_long": "64 h × 4 steps",
    "full": "full pool",
    "full_long": "full pool × 4 steps",
    "r4_long": "4 h × 4 steps",
    "r16_long": "16 h × 4 steps",
    "zs_600m": "600M multilingual (ref)",
    "r4_lr3e-5": "4 h, lr 3e-5",
    "r16_lr3e-5": "16 h, lr 3e-5",
    "r4_lr1e-5": "4 h, lr 1e-5",
    "r16_lr1e-5": "16 h, lr 1e-5",
    "r4_long_lr3e-5": "4 h × 4 steps, lr 3e-5",
    "r16_long_lr3e-5": "16 h × 4 steps, lr 3e-5",
    "r4_long_lr1e-5": "4 h × 4 steps, lr 1e-5",
    "r16_long_lr1e-5": "16 h × 4 steps, lr 1e-5",
    "r64_s2": "64 h, seed 14",
    "full_s2": "full pool, seed 14",
    "r64_s3": "64 h, seed 15",
    "full_s3": "full pool, seed 15",
    "r64_lr1e-5": "64 h, lr 1e-5",
    "full_lr1e-5": "full pool, lr 1e-5",
    "r64_long_lr1e-5": "64 h × 4 steps, lr 1e-5",
    "full_long_lr1e-5": "full pool × 4 steps, lr 1e-5",
}
VERDICT_COLOR = {
    "PASS": "#1a7f37",
    "FAIL": "#cf222e",
    "INCONCLUSIVE": "#9a6700",
    "MISSING": "#6e7781",
    "STEP-LIMITED": "#0969da",
    "DATA-LIMITED": "#8250df",
}
DIALECT_NAME = {"D1": "D1 (Uttarandhra)", "D2": "D2 (Rayalaseema)", "D3": "D3 (Telangana)", "D4": "D4 (Coastal)"}
TRACK_COLOR = {"M": "#0969da", "V": "#bf3989"}

st.set_page_config(page_title="ASR ablation", page_icon="📈", layout="wide")
# Telugu is the main study; Hindi replicates it with its own config and output root.
LANGS = {"Telugu": ("ablation", "ablation.yaml"), "Hindi (replication)": ("ablation_hi", "ablation_hi.yaml")}
with st.sidebar:
    LANG = st.radio("Language", list(LANGS), horizontal=True, help="Telugu is the main study; Hindi replicates it.")
ROOT = REPO / "runs" / LANGS[LANG][0]
CFG_PATH = REPO / "configs" / LANGS[LANG][1]
HINDI = LANG.startswith("Hindi")
LANG_NAME = "Hindi" if HINDI else "Telugu"
if HINDI:
    DIALECT_NAME = {}  # RESPIN Hindi's D1-D5 have no names here
st.markdown(
    """<style>
    .block-container {padding-top: 1.6rem; max-width: 1400px;}
    .badge {display:inline-block; padding:2px 10px; border-radius:12px; color:white; font-weight:600; font-size:0.82rem;}
    .muted {color:#6e7781; font-size:0.9rem;}
    div[data-testid="stMetricValue"] {font-size: 1.7rem;}
    </style>""",
    unsafe_allow_html=True,
)


def badge(v: str) -> str:
    return f'<span class="badge" style="background:{VERDICT_COLOR.get(v, "#6e7781")}">{v}</span>'


def _mtime(p: Path) -> float:
    return p.stat().st_mtime if p.exists() else 0.0


@st.cache_data(show_spinner=False)
def load_summary(path: str, _mtime: float) -> dict[str, Any] | None:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_cfg(path: str, _mtime: float) -> dict[str, Any]:
    return load_yaml(path)


@st.cache_data(show_spinner=False)
def load_jsonl(path: str, _mtime: float) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_analysis() -> None:
    import os

    from telugu_asr.ablation.analysis import analyze, to_markdown

    cwd = os.getcwd()
    os.chdir(REPO)
    try:
        s = analyze(load_yaml(CFG_PATH), ROOT.relative_to(REPO).as_posix())
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT / "summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
        (ROOT / "summary.md").write_text(to_markdown(s), encoding="utf-8")
    finally:
        os.chdir(cwd)


STALE_S = 20 * 60  # a live arm rewrites train_log.jsonl every 25 steps; 20 silent minutes means its process died


def arm_status(track: str, arm: str) -> dict[str, Any]:
    d = ROOT / track / arm
    meta = d / "meta.json"
    if not meta.exists():
        return {"status": "pending"}
    try:
        m = dict(json.loads(meta.read_text(encoding="utf-8")))
    except json.JSONDecodeError:  # caught mid-write by the runner; the next refresh reads it whole
        return {"status": "updating"}
    if m.get("status") in ("running", "trained"):
        if time.time() - max(_mtime(meta), _mtime(d / "train_log.jsonl")) > STALE_S:
            m["status"] = "interrupted"
    return m


def _smi(query: str, kind: str = "gpu") -> list[list[str]]:
    import shutil
    import subprocess

    exe = shutil.which("nvidia-smi")
    if exe is None:
        return []
    flag = "--query-gpu" if kind == "gpu" else "--query-compute-apps"
    try:
        out = subprocess.run(
            [exe, f"{flag}={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [[c.strip() for c in line.split(",")] for line in out.splitlines() if line.strip()]


def _num(x: str) -> float | None:
    try:
        return float(x)
    except ValueError:  # "[N/A]" on some drivers / WDDM
        return None


def gpu_stats() -> list[dict[str, Any]]:
    """Live per-GPU readings from nvidia-smi (VRAM in GB); empty list when no NVIDIA GPU or driver."""
    rows = _smi("index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit")
    out = []
    for r in rows:
        if len(r) < 8:
            continue
        used, total = _num(r[2]), _num(r[3])
        out.append(
            {
                "index": r[0],
                "name": r[1],
                "used_gb": used / 1024 if used is not None else None,
                "total_gb": total / 1024 if total is not None else None,
                "util": _num(r[4]),
                "temp": _num(r[5]),
                "power": _num(r[6]),
                "power_limit": _num(r[7]),
            }
        )
    return out


def gpu_processes() -> pd.DataFrame:
    rows = _smi("pid,process_name,used_memory", kind="apps")
    recs = []
    for r in rows:
        if len(r) >= 3:
            mem = _num(r[2])
            recs.append(
                {
                    "pid": r[0],
                    "process": Path(r[1]).name,
                    "VRAM GB": round(mem / 1024, 2) if mem is not None else "n/a (WDDM)",
                }
            )
    return pd.DataFrame(recs)


def _fmt_gb(x: float | None) -> str:
    return "—" if x is None else f"{x:.1f}"


@st.fragment(run_every=5)
def gpu_sidebar() -> None:
    stats = gpu_stats()
    if not stats:
        st.caption("GPU: nvidia-smi not available")
        return
    for g in stats:
        st.markdown(f"**GPU {g['index']}** · {g['name']}")
        if g["used_gb"] is not None and g["total_gb"]:
            st.progress(
                min(g["used_gb"] / g["total_gb"], 1.0),
                text=f"VRAM {_fmt_gb(g['used_gb'])} / {_fmt_gb(g['total_gb'])} GB",
            )
        bits = []
        if g["util"] is not None:
            bits.append(f"{g['util']:.0f}% util")
        if g["temp"] is not None:
            bits.append(f"{g['temp']:.0f} °C")
        if g["power"] is not None:
            bits.append(f"{g['power']:.0f} W")
        st.caption(" · ".join(bits) + " · live, every 5 s")


@st.fragment(run_every=3)
def gpu_panel() -> None:
    import time as _time

    stats = gpu_stats()
    if not stats:
        st.info("No NVIDIA GPU readings (nvidia-smi not found or failed).")
        return
    hist: list[dict[str, Any]] = st.session_state.setdefault("gpu_hist", [])
    now = _time.time()
    for g in stats:
        hist.append({"t": now, "gpu": g["index"], "used_gb": g["used_gb"], "util": g["util"]})
    cutoff = now - 600
    st.session_state["gpu_hist"] = hist = [h for h in hist if h["t"] >= cutoff]
    for g in stats:
        c = st.columns(5)
        c[0].metric(
            f"VRAM used · GPU {g['index']}",
            f"{_fmt_gb(g['used_gb'])} GB",
            f"of {_fmt_gb(g['total_gb'])} GB",
            delta_color="off",
        )
        free = g["total_gb"] - g["used_gb"] if g["used_gb"] is not None and g["total_gb"] is not None else None
        c[1].metric("VRAM free", f"{_fmt_gb(free)} GB")
        c[2].metric("GPU utilisation", "—" if g["util"] is None else f"{g['util']:.0f}%")
        c[3].metric("Temperature", "—" if g["temp"] is None else f"{g['temp']:.0f} °C")
        c[4].metric(
            "Power",
            "—" if g["power"] is None else f"{g['power']:.0f} W",
            None if g["power_limit"] is None else f"limit {g['power_limit']:.0f} W",
            delta_color="off",
        )
        if g["used_gb"] is not None and g["total_gb"]:
            st.progress(min(g["used_gb"] / g["total_gb"], 1.0), text=g["name"])
        h = [x for x in hist if x["gpu"] == g["index"]]
        if len(h) > 1:
            t0 = h[0]["t"]
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=[(x["t"] - t0) / 60 for x in h],
                    y=[x["used_gb"] for x in h],
                    name="VRAM GB",
                    line=dict(color="#0969da"),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[(x["t"] - t0) / 60 for x in h],
                    y=[x["util"] for x in h],
                    name="utilisation %",
                    yaxis="y2",
                    line=dict(color="#bf3989", dash="dot"),
                )
            )
            fig.update_layout(
                height=230,
                margin=dict(l=10, r=10, t=10, b=10),
                xaxis_title="minutes (since this page opened)",
                yaxis=dict(title="VRAM GB", range=[0, g["total_gb"] or None]),
                yaxis2=dict(title="util %", overlaying="y", side="right", range=[0, 100]),
                legend=dict(orientation="h", y=1.15),
            )
            st.plotly_chart(fig, width="stretch", key=f"gpu_hist_{g['index']}")
    procs = gpu_processes()
    if not procs.empty:
        st.dataframe(procs, hide_index=True, width="stretch")
    st.caption(
        "Live from nvidia-smi every 3 s; history covers the last 10 minutes this page has been open. "
        "nvidia-smi VRAM includes PyTorch's cached blocks and the CUDA context, so it reads higher than "
        "the per-arm 'peak GPU GB' below (torch's own allocation peak). On Windows (WDDM) per-process "
        "VRAM is usually not reported."
    )


# ---------------------------------------------------------------- translation, shared by sidebar, overview and tab
TR_RUNS = REPO / "runs" / "translation"
TR_CFG_PATH = REPO / "configs" / "translation.yaml"
TGT_NAME = {"en": "English", "hi": "Hindi"}


def _tr_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _tr_stamp() -> float:
    """Newest change among the translation config and its result files: the cache key for anything derived."""
    files = [TR_CFG_PATH, *TR_RUNS.rglob("*.json"), *TR_RUNS.rglob("*.jsonl")] if TR_RUNS.exists() else [TR_CFG_PATH]
    return max((_mtime(p) for p in files if p.exists()), default=0.0)


@st.cache_data(show_spinner=False)
def translation_verdicts(_stamp: float) -> dict[str, Any] | None:
    """configs/translation.yaml with its live verdicts; 'triggered' for a trigger rule whose condition holds."""
    if not TR_CFG_PATH.exists():
        return None
    from telugu_asr.eval.prereg import check_prereg

    tcfg = load_yaml(TR_CFG_PATH)
    pr = check_prereg(tcfg, REPO)
    labels = {}
    for exp in tcfg["experiments"]:
        crit = [r for r in pr["rows"] if r["experiment"] == exp and r["kind"] != "report"]
        trig = any(r["kind"] == "trigger" and r["status"] == "PASS" for r in crit)
        labels[exp] = "triggered" if trig else pr["verdicts"][exp]
    decided = [e for e, v in labels.items() if v in ("accepted", "rejected")]
    pending = [e for e, v in labels.items() if v == "incomplete"]
    rules = [e for e, v in labels.items() if v not in ("triggered", "reported")]
    return {"cfg": tcfg, "pr": pr, "labels": labels, "decided": decided, "pending": pending, "rules": rules}


# ---------------------------------------------------------------- punctuation follow-up (P1), shown in the tab
PUNCT_CFG_PATH = REPO / "configs" / "punctuation.yaml"
PUNCT_DOC = REPO / "docs" / "PUNCTUATION.md"
PUNCT_RUNS = REPO / "runs" / "punctuation"
# (label, file pattern with {t} for the target): the rows of the tab's contrast table.
PUNCT_CONTRASTS = [
    ("IN22: oracle (human . , ?) − none", "in22/paired_oracle_vs_none_{t}.json"),
    ("IN22: full stop − none", "in22/paired_stop_vs_none_{t}.json"),
    ("IN22: Cadence-Fast − none", "in22/paired_cadence_vs_none_{t}.json"),
    ("IN22: cadence-ft − none (V1)", "in22/paired_cadence-ft_vs_none_{t}.json"),
    ("IN22: cadence-ft − Cadence-Fast (V2)", "in22/paired_cadence-ft_vs_cadence_{t}.json"),
    ("IN22: cadence-ft − full stop (V3)", "in22/paired_cadence-ft_vs_stop_{t}.json"),
    ("Dev pipeline: full stop − none (U6)", "dev/paired_asr_stop_vs_none_{t}.json"),
    ("Dev pipeline: Cadence-Fast − none", "dev/paired_asr_cadence_vs_none_{t}.json"),
    ("Dev pipeline: cadence-ft-edge − none (V4)", "dev/paired_asr_cadence-ft-edge_vs_none_{t}.json"),
    ("Dev pipeline: cadence-ft-edge − full stop (V5)", "dev/paired_asr_cadence-ft-edge_vs_stop_{t}.json"),
    ("Dev pipeline: int8 − fp32 cadence-ft (V6)", "dev/paired_asr_cadence-ft-edge_vs_cadence-ft_{t}.json"),
]


def _punct_stamp() -> float:
    files = [PUNCT_CFG_PATH, *PUNCT_RUNS.rglob("*.json")] if PUNCT_RUNS.exists() else [PUNCT_CFG_PATH]
    return max((_mtime(p) for p in files if p.exists()), default=0.0)


@st.cache_data(show_spinner=False)
def punctuation_verdicts(stamp: float) -> dict[str, Any] | None:
    """configs/punctuation.yaml with its live verdicts (stamp is hashed: a new result file refreshes it)."""
    if not PUNCT_CFG_PATH.exists():
        return None
    from telugu_asr.eval.prereg import check_prereg

    pcfg = load_yaml(PUNCT_CFG_PATH)
    pr = check_prereg(pcfg, REPO)
    return {"cfg": pcfg, "pr": pr, "labels": dict(pr["verdicts"])}


def _punct_outcome(lab: dict[str, str]) -> str | None:
    """The version 2 ship logic of configs/punctuation.yaml; None while a rule it depends on is unread."""

    def acc(*e: str) -> bool:
        return all(lab.get(x) == "accepted" for x in e)

    if acc("V1", "V4", "V5", "V6", "V7"):
        return "cadence-ft-edge ships, on by default"
    if acc("V1", "V4", "V5") and lab.get("V7") == "rejected":
        return "cadence-ft-edge ships as an optional stage, off by default"
    restorer_out = any(lab.get(x) == "rejected" for x in ("V1", "V4", "V5")) or (
        acc("V1", "V4", "V5") and lab.get("V6") == "rejected"
    )
    if not restorer_out:
        return None
    if lab.get("U6") == "accepted":
        return "the full stop ships"
    if lab.get("U6") == "rejected":
        return "nothing ships; the pipeline stays translate-te-v1, with no punctuation stage"
    return None


def _punct_contrasts() -> list[dict[str, str]]:
    def cell(path: Path) -> str:
        j = _tr_json(path)
        if not j:
            return "–"
        g = j["groups"]["ALL"]
        return f"{g['delta']:+.2f} ({g['ci_low']:+.2f} … {g['ci_high']:+.2f})"

    rows = []
    for label, pattern in PUNCT_CONTRASTS:
        cells = {f"te→{t}": cell(PUNCT_RUNS / pattern.format(t=t)) for t in ("en", "hi")}
        if any(c != "–" for c in cells.values()):
            rows.append({"Comparison": label, **cells})
    return rows


# ---------------------------------------------------------------- sidebar
cfg = load_cfg(str(CFG_PATH), _mtime(CFG_PATH))
# The arms each track runs in this language's config (Hindi: the grid and the lr 1e-5 ladder; Telugu adds its
# 3e-5 sweep and seeds).
ARMS = {t: list(cfg["tracks"][t].get("arms") or TRACK_ARMS[t]) for t in TRACK_ARMS if t in cfg["tracks"]}
st.session_state["_last_full_run"] = time.time()
with st.sidebar:
    st.header(f"{LANG_NAME} ASR · ablation")
    st.caption("Fine-tuning data ladder, read through paired contrasts on one fixed test slice.")
    if st.button("Re-run analysis", type="primary", width="stretch"):
        with st.spinner("Scoring arms and bootstrapping…"):
            run_analysis()
        st.cache_data.clear()
    if st.button("Refresh", width="stretch"):
        st.cache_data.clear()
    if st.toggle("Auto-refresh every minute", value=True, help="Re-reads arm progress and the latest analysis."):

        @st.fragment(run_every=60)
        def _auto_refresh() -> None:
            # The fragment also runs inside every full run; only its timed reruns trigger a whole-page refresh.
            if time.time() - st.session_state.get("_last_full_run", 0.0) > 55:
                st.rerun()

        _auto_refresh()
    summary = load_summary(str(ROOT / "summary.json"), _mtime(ROOT / "summary.json"))
    if summary:
        st.caption(f"Analysis generated {summary['generated']}")
    st.divider()
    st.markdown("**Tracks**")
    for t, arms in ARMS.items():
        done = sum(arm_status(t, a)["status"] == "done" for a in arms)
        st.markdown(f"**{t}** · {cfg['tracks'][t]['title']}  \n{done}/{len(arms)} arms done")
        st.progress(done / len(arms))
    tv = None if HINDI else translation_verdicts(_tr_stamp())
    if tv:
        st.divider()
        st.markdown("**Translation** · te→en, te→hi")
        n_rules = len(tv["rules"])
        waiting = f"  \nwaiting on the phone and the Pi: {', '.join(tv['pending'])}" if tv["pending"] else ""
        st.markdown(f"{len(tv['decided'])}/{n_rules} rules decided{waiting}")
        st.progress(len(tv["decided"]) / max(n_rules, 1))
    st.divider()
    gpu_sidebar()

if summary is None:
    st.warning(
        f"No analysis yet. Build the slice (`telugu-asr ablation --config {CFG_PATH.relative_to(REPO).as_posix()} "
        "slice`) and press **Re-run analysis**."
    )
    st.stop()
N_TEST = summary["slice"]["n_utts"]
N_DEV = (summary.get("dev") or {}).get("slice", {}).get("n_utts")


def _prior_panel(pr: dict[str, Any]) -> None:
    """The scaling prior's headline numbers and its re-derivation at the real pool (Telugu only)."""
    stated, refit = pr["stated"], pr["refit"]
    c = st.columns(4)
    c[0].metric("Exponent b", f"{refit['law']['b']:.2f}", f"plan states {stated['b']}", delta_color="off")
    c[1].metric(
        "Zero-shot ≈ h-equivalent", f"{refit['h_equiv']:.1f} h", f"plan states {stated['h_equiv']} h", delta_color="off"
    )
    c[2].metric(
        "Predicted gain by 64 h", f"{refit['gain_64h']:.2f} pts", f"plan states {stated['gain_64h']}", delta_color="off"
    )
    c[3].metric(
        "Full run over 64 h",
        f"{refit['gain_full_over_64h']:.2f} pts",
        f"plan states {stated['gain_full_over_64h']}",
        delta_color="off",
    )
    st.caption(
        "Prior: WER(h) = a + c·(h + h₀)^−b fitted to the published IndicWav2Vec Telugu ladder "
        "(42.6 / 28.1 / 25.4 / 22.9 at 1 / 10 / 20 / 40 h); h₀ places the zero-shot checkpoint on that curve. "
        "Refit values are computed here; 'plan states' are the values written in the plan, tested as stated."
    )
    rd = pr.get("rederived")
    if rd:
        st.markdown(f"**Prior re-derived at the real pool, {rd['full_hours']:.2f} h** (the plan's full run was 98 h)")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "law": name,
                        "b": round(p["law"]["b"], 3),
                        "h-equivalent (h)": round(p["h_equiv"], 1),
                        "gain by 64 h": round(p["gain_64h"], 2),
                        "64 h → full": round(p["gain_full_over_64h"], 2),
                        "share of available gain at 64 h": f"{p['share_captured_at_top_rung']:.0%}",
                        "floor pinned": p["law"].get("pinned", False),
                    }
                    for name, p in (("stated b = 0.32", rd["stated_b"]), ("refit", rd["refit"]))
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "At 155.89 h the prior predicts 64 h → full buys about twice the 0.74 the plan states for 98 h. "
            "M5 keeps the stated number as pre-registered; M5b tests the re-derived one."
        )


def _prior_traces(fig: Any, pr: dict[str, Any]) -> None:
    """The prior's curves (from scratch, and shifted to the zero-shot checkpoint) and its published points."""
    law = pr["refit"]["law"]
    heq = pr["refit"]["h_equiv"]
    hh = np.geomspace(0.5, 400, 200)
    fig.add_trace(
        go.Scatter(
            x=hh,
            y=law["a"] + law["c"] * hh ** -law["b"],
            name="prior: IndicWav2Vec fit (from scratch)",
            line=dict(color="#6e7781", dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=cfg["prior"]["ladder_hours"],
            y=cfg["prior"]["ladder_wer"],
            mode="markers",
            name="IndicWav2Vec published",
            marker=dict(color="#6e7781", size=9, symbol="square"),
        )
    )
    added = np.geomspace(1, 400, 200)
    fig.add_trace(
        go.Scatter(
            x=added,
            y=law["a"] + law["c"] * (added + heq) ** -law["b"],
            name=f"prior for our checkpoint (h₀ = {heq:.1f} h)",
            line=dict(color=TRACK_COLOR["M"], dash="dash"),
        )
    )


REPORT = REPO / "docs" / "REPORT.md"
GITHUB_BLOB = "https://github.com/Yassharth/Telugu-ASR/blob/main/"
_MD_HEAD = re.compile(r"^(#{1,4}) (.+)$")
_MD_IMG = re.compile(r"^!\[([^\]]*)\]\(([^)\s]+)\)\s*$")
_MD_LINK = re.compile(r"\]\((?!https?://|#)([^)\s]+)\)")


def _slug(title: str) -> str:
    """GitHub's anchor for a heading, so the report's own #links work in the dashboard too."""
    return re.sub(r"[^\w\- ]", "", title.strip().lower()).replace(" ", "-")


def _repo_link(m: re.Match[str]) -> str:
    """A link relative to docs/ becomes a link to that file on GitHub."""
    return f"]({GITHUB_BLOB}{posixpath.normpath('docs/' + m.group(1))})"


def render_report(text: str, base: Path | None = None) -> None:
    """Render a doc under docs/ (REPORT.md by default): headings keep GitHub's anchors, figures come from the doc's
    folder, repo links go to GitHub."""
    base = base or REPORT.parent
    buf: list[str] = []

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            st.markdown(_MD_LINK.sub(_repo_link, body))
        buf.clear()

    in_code = False
    for line in text.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        elif not in_code and (h := _MD_HEAD.match(line)):
            flush()
            level, title = len(h.group(1)), h.group(2)
            if level == 1:
                st.title(title, anchor=_slug(title))
            elif level == 2:
                st.header(title, anchor=_slug(title), divider="gray")
            elif level == 3:
                st.subheader(title, anchor=_slug(title))
            else:
                st.markdown(f"#### {title}")
            continue
        elif not in_code and (im := _MD_IMG.match(line)):
            flush()
            fig = base / im.group(2)
            if fig.exists():
                st.image(str(fig), caption=im.group(1), width="stretch")
            else:
                st.caption(f"Figure missing: `{im.group(2)}`. Draw it with `python tools/report_figures.py`.")
            continue
        buf.append(line)
    flush()


tabs = st.tabs(
    [
        "Overview",
        "Report",
        "Design & power",
        "Results",
        "Scaling law",
        "Training",
        "Examples",
        "Edge models",
        "Translation",
        "Method",
    ]
)

# ---------------------------------------------------------------- overview
with tabs[0]:
    st.title(f"Does more {LANG_NAME} fine-tuning data help, and where does it stop paying?")
    st.caption(
        "The whole study, both languages and the edge models, is written up in the **Report** tab (`docs/REPORT.md`)."
    )
    tsum = None if HINDI else _tr_json(TR_RUNS / "test" / "summary.json")
    if tsum and tv:
        with st.container(border=True):
            st.markdown(
                "**The whole pipeline: Telugu speech → Telugu text → English and Hindi text, offline.** The edge model "
                "from this study feeds IndicTrans2-Dist in int8; scored on FLEURS test against human references, "
                "decoded once after a pre-registered freeze. Details: **Translation** tab."
            )
            c = st.columns(4)
            for col, tgt in zip(c[:2], ("en", "hi"), strict=True):
                s_ = tsum["targets"][tgt]["systems"]
                e_, f_ = s_["edge"]["chrf"]["score"], s_["asr-full"]["chrf"]["score"]
                col.metric(
                    f"Speech → {TGT_NAME[tgt]} (chrF++)",
                    f"{e_:.1f}",
                    f"{e_ - f_:+.1f} vs the full-size cascade",
                    help=f"Full-size cascade (RNNT + IndicTrans2-Dist fp32, beam 5): {f_:.1f}. Rule T7 allows −2.0.",
                )
            bd = _tr_json(TR_RUNS / "devices" / "bench_desktop.json")
            if bd:
                c[2].metric(
                    "Desktop, 4 threads",
                    f"{1 / bd['rtf']['total']:.0f}× real time",
                    f"peak memory {bd['peak_rss_mb']:,.0f} MB",
                    delta_color="off",
                    help="VAD + ASR + both translation directions; rule T9's limit is 1,536 MB.",
                )
            c[3].metric(
                "Translation rules decided",
                f"{len(tv['decided'])} of {len(tv['rules'])}",
                f"waiting: {', '.join(tv['pending'])} (phone, Pi)" if tv["pending"] else "all decided",
                delta_color="off",
            )
    if HINDI:
        st.info(
            "**Hindi replication of the Telugu study.** Same ladder, compute budget, statistics and runners, on "
            "RESPIN Hindi. Rules HV1–HM13 were written on 2026-12-02 before any Hindi arm ran, and each states the verdict "
            "the Telugu result predicts. The Telugu split replicates if HV4 and HV7 read STEP-LIMITED (Whisper) and "
            "HM3 and HM10 read DATA-LIMITED (IndicConformer). Whisper-small already knows Hindi but not Telugu. So "
            "if Whisper turns data-limited here, the split points to Whisper's missing Telugu, not to architecture.\n\n"
            "**Learning rate.** At the registered lr 1e-4, every fine-tuned IndicConformer arm scored worse than "
            "zero-shot (dev 10.67 vs 13.0–15.0). On Telugu, 1e-4 proved too high for small data, so HM14–HM27 "
            "(added 2026-12-02 at 21:25, after eight of the nine 1e-4 arms and before any 1e-5 arm trained) re-ran "
            "the ladder at lr 1e-5. It only ties zero-shot at 2,500 steps (dev 10.65–10.79; HM14 and HM15 "
            "inconclusive) and is about 3 points worse at 4× the steps (HM19–HM22): fine-tuning on RESPIN never "
            "beats this zero-shot model."
        )
    st.markdown(
        "Compute-matched data rungs (**4 / 16 / 64 h** and the full pool) at S = "
        f"{cfg['budget']['steps']:,} steps, and arms that spend {cfg['budget']['long_multiplier']}× the steps "
        "to tell data-limited from step-limited (Track V: 64 h and full; Track M: the whole ladder). Every "
        "decision is a **paired contrast** on the same clips, so the speaker effect cancels."
    )
    rules = summary["rules"]
    counts = pd.Series([r["verdict"] for r in rules]).value_counts()
    c = st.columns(5)
    c[0].metric(
        "Eval slice",
        f"{summary['slice']['n_utts']} clips",
        f"{summary['slice']['n_speakers']} speakers",
        delta_color="off",
    )
    c[1].metric("Rules passed", int(counts.get("PASS", 0)), f"of {len(rules)}", delta_color="off")
    c[2].metric("Failed", int(counts.get("FAIL", 0)))
    c[3].metric("Inconclusive", int(counts.get("INCONCLUSIVE", 0)))
    c[4].metric("Awaiting runs", int(counts.get("MISSING", 0)))

    st.subheader("Pre-registered decision rules")
    st.caption(
        "Each rule was written before the results it judges; later rules carry their date in "
        f"`{CFG_PATH.relative_to(REPO).as_posix()}` and no earlier threshold was changed. Δ = WER(B) − WER(A), "
        f"points; negative means B is better. Test = the frozen {N_TEST}-clip slice; dev = all {N_DEV or '–'} "
        "RESPIN dev clips."
    )
    rows = []
    for r in rules:
        cc = r.get("contrast")
        if r.get("expect") == "endpoint" and r.get("endpoint"):
            ep = r["endpoint"]
            est = f"fit {ep['predicted']:.2f} vs published {ep['published']:.2f} ± {ep['band']}"
            ci = f"{ep['predicted_ci'][0]:.1f} … {ep['predicted_ci'][1]:.1f}"
        elif cc:
            est = f"{ARM_LABEL.get(cc['a'], cc['a'])} → {ARM_LABEL.get(cc['b'], cc['b'])}: {cc['delta']:+.2f}"
            ci = f"{cc['ci'][0]:+.2f} … {cc['ci'][1]:+.2f}"
        else:
            est, ci = "—", "—"
        extra = ""
        if "predicted_delta_stated" in r:
            extra = f"prior predicts {r['predicted_delta_stated']:+.2f} (stated) / {r['predicted_delta_refit']:+.2f} (refit)"
        if r.get("replicates_rule"):
            pred = f"Telugu {r['replicates_rule']}"
            if r.get("predict"):
                pred += f" predicts {r['predict']}"
                if r.get("replicates") is not None:
                    pred += ": replicates" if r["replicates"] else ": does NOT replicate"
            extra = pred
        rows.append(
            f"<tr><td><b>{r['id']}</b></td><td>{r['title']}</td><td>{r.get('slice', 'test')}</td><td>{est}</td>"
            f"<td>{ci}</td><td>{badge(r['verdict'])}</td><td class='muted'>{extra or r.get('note', '')}</td></tr>"
        )
    st.markdown(
        "<table style='width:100%'><tr><th>Rule</th><th>Question</th><th>Slice</th><th>Estimate</th><th>95% CI</th>"
        "<th>Verdict</th><th>Notes</th></tr>" + "".join(rows) + "</table>",
        unsafe_allow_html=True,
    )
    m_arms = ARMS["M"]
    m_status = {a: arm_status("M", a)["status"] for a in m_arms}
    m_done = sum(s == "done" for s in m_status.values())
    if HINDI:
        v_done = sum(arm_status("V", a)["status"] == "done" for a in ARMS["V"])
        running = [
            f"{t} {ARM_LABEL.get(a, a)}"
            for t in ("M", "V")
            for a in ARMS[t]
            if arm_status(t, a)["status"] in ("running", "trained")
        ]
        now = f" Now running: **{running[0]}**." if running else ""
        if m_done < len(m_arms) or v_done < len(ARMS["V"]):
            st.info(
                f"**Progress:** Track M (IndicConformer-hi) {m_done}/{len(m_arms)} arms, Track V (Whisper-small) "
                f"{v_done}/{len(ARMS['V'])} arms.{now} Rules read MISSING until their arms finish."
            )
    elif m_done < len(m_arms):
        running = [a for a, s in m_status.items() if s in ("running", "trained")]
        now = f" Now training **{ARM_LABEL.get(running[0], running[0])}**." if running else ""
        stopped = [a for a, s in m_status.items() if s == "interrupted"]
        if stopped:
            names = ", ".join(f"**{ARM_LABEL.get(a, a)}**" for a in stopped)
            now += f" Interrupted, awaiting a rerun: {names} (logs: `runs/ablation/run_m_<arm>.log`)."
        st.info(
            f"**Track M** (Telugu-only IndicConformer, AI4Bharat's NeMo fork in WSL): {m_done}/{len(m_arms)} arms "
            f"done.{now} The grid and its 4× S ladder are complete. Rules M10–M17 were added on 2026-12-02, after "
            "the grid's results and before these arms trained: a learning-rate sweep at 4 h and 16 h (3e-5 and "
            "1e-5, each at S and 4× S) and two more seeds of 64 h and full. The sweep found lr 1e-5 far better "
            "than 1e-4 at 4 h and 16 h, so M18–M26 (same day, before those arms trained) re-run 64 h and full at "
            "1e-5. M25 and M26 decide the Hindi learning rate. Rules read MISSING until their arms finish."
        )


def _rho_txt(v: dict | None) -> str:
    if not v or "rho" not in v:
        return "—"
    return f"{v['rho']:.3f} ({v['rho_ci'][0]:.3f}–{v['rho_ci'][1]:.3f})"


# ---------------------------------------------------------------- design
with tabs[2]:
    st.header(f"Why a {N_TEST}-clip slice, and how precise it is")
    dc = summary.get("design_check")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("The grid")
        grid_rows = []
        rung_hours = {r["name"]: r["hours"] for r in summary.get("rungs", {}).get("rungs", [])}
        for t, arms in ARMS.items():
            for a in arms:
                rung, mult = GRID[a]
                steps = int(cfg["budget"]["steps"]) * (int(cfg["budget"]["long_multiplier"]) if mult > 1 else mult)
                stt = arm_status(t, a)
                grid_rows.append(
                    {
                        "track": t,
                        "arm": ARM_LABEL.get(a, a),
                        "rung": rung or "—",
                        "hours": round(rung_hours.get(rung, 0.0), 2) if rung else 0.0,
                        "optimizer steps": steps,
                        "status": stt["status"],
                    }
                )
        st.dataframe(pd.DataFrame(grid_rows), hide_index=True, width="stretch")
        st.caption(
            f"Compute-matched: each data rung trains exactly S = {cfg['budget']['steps']} steps at effective "
            "batch 16, so a 64 h rung costs what a 4 h rung costs. Rungs are nested (4 h ⊂ 16 h ⊂ 64 h ⊂ full) "
            "and dialect-balanced."
        )
    with right:
        st.subheader("Slice by dialect")
        pdial = summary["slice"]["per_dialect"]
        fig = go.Figure(
            go.Bar(
                x=[DIALECT_NAME.get(k, k) for k in pdial],
                y=list(pdial.values()),
                marker_color="#57606a",
                text=list(pdial.values()),
                textposition="outside",
            )
        )
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="clips")
        st.plotly_chart(fig, width="stretch")

    if dc:
        st.subheader("Precision claims, checked on data we already have")
        st.caption(
            f"Two existing systems decoded on the full test set: A = {dc['a']}, B = {dc['b']}. "
            "95% half-widths from a speaker bootstrap stratified by dialect."
        )
        sl, fu = dc["slice"], dc["full"]
        table = pd.DataFrame(
            [
                {
                    "quantity": "Absolute WER, all dialects",
                    "plan claim": "±2.3",
                    "slice (measured)": f"±{sl['abs_half_width']:.2f}",
                    "full test (measured)": f"±{fu['abs_half_width']:.2f}",
                },
                {
                    "quantity": "Absolute WER, per dialect",
                    "plan claim": "±4.3 → ±3.7",
                    "slice (measured)": f"±{sl['dialect_half_width_mean']:.2f}",
                    "full test (measured)": f"±{fu['dialect_half_width_mean']:.2f}",
                },
                {
                    "quantity": "Paired contrast A→B, all dialects",
                    "plan claim": "±0.7–1.0",
                    "slice (measured)": f"±{sl['paired_half_width']:.2f}",
                    "full test (measured)": f"±{fu['paired_half_width']:.2f}",
                },
                {
                    "quantity": "Paired contrast, per dialect",
                    "plan claim": "—",
                    "slice (measured)": f"±{np.mean(list(sl['paired_dialect_half_width'].values())):.2f}",
                    "full test (measured)": f"±{np.mean(list(fu['paired_dialect_half_width'].values())):.2f}",
                },
                {
                    "quantity": "Intra-speaker correlation ρ (zero-shot model)",
                    "plan claim": "0.2–0.6",
                    "slice (measured)": _rho_txt(dc.get("speaker_variance_slice")),
                    "full test (measured)": _rho_txt(dc.get("speaker_variance")),
                },
            ]
        )
        st.dataframe(table, hide_index=True, width="stretch")
        a, b = st.columns(2)
        with a:
            st.markdown(
                "**Contrasts, not levels.** The paired interval is about a third of the absolute one: "
                f"±{sl['paired_half_width']:.2f} vs ±{sl['abs_half_width']:.2f} on the slice. That is what lets "
                f"a {N_TEST}-clip slice separate arms whose levels overlap."
            )
        with b:
            st.markdown(
                "**ρ depends on the model.** For the zero-shot model, ρ is small, so its clips are nearly "
                "independent. The fine-tuned arms (table below) sit at the low end of the plan's 0.2–0.6 range, "
                "so their clips are not independent, and their contrasts are wider than the zero-shot pair's. "
                "The rest of the test set is sealed: a contrast the slice cannot resolve is read on the dev slice, "
                "or reported as inconclusive."
            )
        sv_rows = []
        for t, ts in summary["tracks"].items():
            for arm, v in (ts.get("speaker_variance") or {}).items():
                if "tau_pts" not in v:
                    continue
                sv_rows.append(
                    {
                        "track": t,
                        "arm": ARM_LABEL.get(arm, arm),
                        "τ, WER pts (95% CI)": f"{v['tau_pts']:.2f} ({v['tau_pts_ci'][0]:.2f}–{v['tau_pts_ci'][1]:.2f})",
                        "ρ (95% CI)": _rho_txt(v),
                        "τ² truncated at 0": f"{v['truncation_rate']:.0%} of draws",
                        "mean shrinkage": f"{v['mean_shrinkage']:.2f}",
                        "design effect (measured)": f"{v['deff_empirical']:.2f}",
                    }
                )
        if sv_rows:
            st.markdown("**Speaker spread per arm, on the slice**")
            st.dataframe(pd.DataFrame(sv_rows), hide_index=True, width="stretch")
            st.caption(
                "τ: between-speaker SD of WER, a positive-part moment estimator with the within-speaker noise "
                "pooled over speakers (shrinkage). 'Truncated' is how often a bootstrap draw put τ² at 0: high "
                "values mean the slice cannot tell speaker spread from noise. Mean shrinkage is how far each "
                "speaker's WER is pulled towards the pooled WER (1 = no speaker signal). Design effect: speaker "
                "bootstrap variance over clip bootstrap variance."
            )
        st.markdown("**Design-effect calculator**")
        rho = st.slider("Assumed intra-speaker correlation ρ", 0.0, 0.8, float(round(dc["icc_rho"], 2)), 0.01)
        from telugu_asr.ablation.design import half_width_ratio

        ratio = half_width_ratio(sl["clips_per_speaker"], fu["clips_per_speaker"], rho)
        st.write(
            f"With ρ = {rho:.2f}, the slice's interval is **{ratio:.2f}×** the full test set's "
            f"(measured: {dc['formula']['empirical_ratio']:.2f}×)."
        )
        xs = np.linspace(0, 0.8, 81)
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=[half_width_ratio(sl["clips_per_speaker"], fu["clips_per_speaker"], x) for x in xs],
                name="formula",
                line=dict(color="#57606a"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[dc["icc_rho"]],
                y=[dc["formula"]["empirical_ratio"]],
                mode="markers",
                marker=dict(size=12, color="#cf222e"),
                name="measured",
            )
        )
        fig.add_vrect(x0=0.2, x1=0.6, fillcolor="#9a6700", opacity=0.08, line_width=0, annotation_text="plan's ρ range")
        fig.update_layout(
            height=300, xaxis_title="ρ", yaxis_title="slice ÷ full half-width", margin=dict(l=10, r=10, t=10, b=10)
        )
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- results
with tabs[3]:
    st.header("Word error rate per arm")
    track = st.radio(
        "Track", list(summary["tracks"]), horizontal=True, format_func=lambda t: f"{t} · {cfg['tracks'][t]['title']}"
    )
    ts = summary["tracks"][track]
    if not ts["levels"]:
        st.info("No finished arms on this track yet.")
    else:
        order = [a for a in ["zs_600m", *ARMS.get(track, [])] if a in ts["levels"]]
        lv = ts["levels"]
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=[ARM_LABEL.get(a, a) for a in order],
                y=[lv[a]["wer"] for a in order],
                mode="markers+text",
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=[lv[a]["ci"][1] - lv[a]["wer"] for a in order],
                    arrayminus=[lv[a]["wer"] - lv[a]["ci"][0] for a in order],
                ),
                text=[f"{lv[a]['wer']:.1f}" for a in order],
                textposition="middle right",
                marker=dict(size=12, color=TRACK_COLOR[track]),
                name="WER",
            )
        )
        fig.update_layout(height=360, yaxis_title="WER % (95% CI)", margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Absolute levels carry the speaker noise (wide bars). Decisions use the contrasts below.")

        st.subheader("By dialect")
        dfig = go.Figure()
        palette = ["#0969da", "#bf3989", "#1a7f37", "#9a6700"]
        dialects = sorted(next(iter(lv.values()))["dialects"])
        for i, d in enumerate(dialects):
            dfig.add_trace(
                go.Bar(
                    name=DIALECT_NAME.get(d, d),
                    x=[ARM_LABEL.get(a, a) for a in order],
                    y=[lv[a]["dialects"][d]["wer"] for a in order],
                    marker_color=palette[i % 4],
                )
            )
        dfig.update_layout(
            barmode="group",
            height=340,
            yaxis_title="WER %",
            margin=dict(l=10, r=10, t=10, b=10),
            legend=dict(orientation="h", y=1.1),
        )
        st.plotly_chart(dfig, width="stretch")
        gap = pd.DataFrame(
            [
                {
                    "arm": ARM_LABEL.get(a, a),
                    "dialect gap (max − min)": round(lv[a]["gap"]["value"], 2),
                    "95% CI": f"{lv[a]['gap']['ci'][0]:.2f} … {lv[a]['gap']['ci'][1]:.2f}",
                }
                for a in order
            ]
        )
        st.dataframe(gap, hide_index=True, width="stretch")

        st.subheader("Paired contrasts")
        st.caption(
            "The data ladder at S steps, each 4× S arm against its S arm, and the data ladder at 4× S, where both "
            "arms exist. Green: the later arm is better (CI below 0); red: worse; amber: the slice cannot tell."
        )
        cons = ts["contrasts"]
        if cons:
            labels = [f"{ARM_LABEL.get(c['a'], c['a'])} → {ARM_LABEL.get(c['b'], c['b'])}" for c in cons]
            ffig = go.Figure(
                go.Scatter(
                    x=[c["delta"] for c in cons],
                    y=labels,
                    mode="markers",
                    error_x=dict(
                        type="data",
                        symmetric=False,
                        array=[c["ci"][1] - c["delta"] for c in cons],
                        arrayminus=[c["delta"] - c["ci"][0] for c in cons],
                    ),
                    marker=dict(
                        size=12,
                        color=[
                            "#1a7f37" if c["ci"][1] < 0 else "#cf222e" if c["ci"][0] > 0 else "#9a6700" for c in cons
                        ],
                    ),
                )
            )
            ffig.add_vline(x=0, line_dash="dash", line_color="#6e7781")
            ffig.update_layout(
                height=80 + 60 * len(cons),
                xaxis_title="Δ WER points (negative = later arm better)",
                margin=dict(l=10, r=10, t=10, b=10),
            )
            st.plotly_chart(ffig, width="stretch")

# ---------------------------------------------------------------- scaling
with tabs[4]:
    st.header("Scaling law: prior, observation, validation")
    pr = summary.get("prior") or {}
    fig = go.Figure()
    if pr:
        _prior_panel(pr)
        _prior_traces(fig, pr)
    else:
        st.caption(
            f"No prior for {LANG_NAME}: there is no published ladder to test, so the fits below use the rungs alone "
            "and the zero-shot arm is not placed on the curve."
        )
    for t, ts in summary["tracks"].items():
        fit = ts.get("fit")
        if not fit:
            continue
        cv = fit["curve"]
        fig.add_trace(
            go.Scatter(
                x=cv["hours"] + cv["hours"][::-1],
                y=cv["hi"] + cv["lo"][::-1],
                fill="toself",
                fillcolor=TRACK_COLOR[t],
                opacity=0.15,
                line=dict(width=0),
                name=f"Track {t} fit, 95% band",
            )
        )
        fig.add_trace(go.Scatter(x=cv["hours"], y=cv["wer"], line=dict(color=TRACK_COLOR[t]), name=f"Track {t} fit"))
        pts = [p for p in fit["points"] if p["hours"] > 0]
        fig.add_trace(
            go.Scatter(
                x=[p["hours"] for p in pts],
                y=[p["wer"] for p in pts],
                mode="markers",
                marker=dict(size=12, color=TRACK_COLOR[t]),
                name=f"Track {t} observed",
            )
        )
        fl = ts.get("fit_long")
        if fl:
            cl = fl["curve"]
            fig.add_trace(
                go.Scatter(
                    x=cl["hours"],
                    y=cl["wer"],
                    line=dict(color=TRACK_COLOR[t], dash="dot"),
                    name=f"Track {t} fit at {fl.get('steps', 0):,} steps",
                )
            )
            lp = [p for p in fl["points"] if p["hours"] > 0]
            fig.add_trace(
                go.Scatter(
                    x=[p["hours"] for p in lp],
                    y=[p["wer"] for p in lp],
                    mode="markers",
                    marker=dict(size=11, color=TRACK_COLOR[t], symbol="diamond-open", line=dict(width=2)),
                    name=f"Track {t} observed, {fl.get('steps', 0):,} steps",
                )
            )
        for f_, sym in ((fit, "x"), (fl, "x-open")):
            ho = (f_ or {}).get("holdout")
            if ho:
                fig.add_trace(
                    go.Scatter(
                        x=[ho["hours"]],
                        y=[ho["measured"]],
                        mode="markers",
                        marker=dict(size=13, color=TRACK_COLOR[t], symbol=sym),
                        name=f"Track {t} {ARM_LABEL.get(ho['arm'], ho['arm'])} (held out of the fit)",
                    )
                )
        if fit.get("endpoint"):
            ep = fit["endpoint"]
            fig.add_trace(
                go.Scatter(
                    x=[ep["hours"]],
                    y=[ep["published"]],
                    mode="markers",
                    name="published Whisper-small RESPIN",
                    marker=dict(size=14, symbol="star", color="#cf222e"),
                    error_y=dict(type="constant", value=ep["band"], color="#cf222e"),
                )
            )
    fig.update_xaxes(type="log", title="labelled fine-tuning hours added")
    fig.update_layout(
        height=520, yaxis_title="WER %", margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.2)
    )
    st.plotly_chart(fig, width="stretch")
    v = summary["tracks"].get("V", {}).get("fit")
    if v and v.get("endpoint"):
        ep = v["endpoint"]
        ok = abs(ep["predicted"] - ep["published"]) <= ep["band"]
        st.markdown(
            f"**Track V check:** the Whisper-small ladder extrapolates to **{ep['predicted']:.2f}** WER at "
            f"{ep['hours']} h (95% band {ep['predicted_ci'][0]:.1f}–{ep['predicted_ci'][1]:.1f}); published "
            f"{ep['published']:.2f} ± {ep['band']}. {badge('PASS' if ok else 'FAIL')}",
            unsafe_allow_html=True,
        )
        st.caption(
            f"Fitted exponent b = {v['law']['b']:.2f} (95% CI {v['b_ci'][0]:.2f}–{v['b_ci'][1]:.2f}); "
            f"{v.get('n_points', '?')} points for 3 parameters; floor pinned at 0 in "
            f"{v.get('floor_pin_rate', float('nan')):.1%} of bootstrap draws. "
            f"The published figure is on the full RESPIN test set with its own scorer; ours is the {N_TEST}-clip slice "
            "with this repo's normaliser."
        )
    else:
        st.info("Track V's fit appears once at least two Whisper rungs have finished.")
    for t, ts in summary["tracks"].items():
        for key in ("fit", "fit_long"):
            f_ = ts.get(key) or {}
            ho = f_.get("holdout")
            if ho:
                st.markdown(
                    f"**Track {t}, {f_.get('steps', 0):,} steps:** the fit on {f_.get('n_points', '?')} points predicts "
                    f"**{ho['predicted']:.2f}** ({ho['predicted_ci'][0]:.1f}–{ho['predicted_ci'][1]:.1f}) for the held-out "
                    f"{ARM_LABEL.get(ho['arm'], ho['arm'])} at {ho['hours']:.1f} h; measured **{ho['measured']:.2f}**."
                )

# ---------------------------------------------------------------- training
with tabs[5]:
    st.header("Training runs")
    st.subheader("GPU, live")
    gpu_panel()
    for t in ARMS:
        arms = [a for a in ARMS[t] if (ROOT / t / a / "train_log.jsonl").exists()]
        if not arms:
            continue
        st.subheader(f"Track {t}")
        fig = go.Figure()
        for a in arms:
            p = ROOT / t / a / "train_log.jsonl"
            rows = load_jsonl(str(p), _mtime(p))
            if rows:
                fig.add_trace(
                    go.Scatter(x=[r["step"] for r in rows], y=[r["loss_ema"] for r in rows], name=ARM_LABEL.get(a, a))
                )
        fig.update_layout(
            height=340,
            xaxis_title="optimizer step",
            yaxis_title="training loss (EMA)",
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig, width="stretch")
        info = []
        for a in ARMS[t]:
            m = arm_status(t, a)
            logp = ROOT / t / a / "train_log.jsonl"
            last = load_jsonl(str(logp), _mtime(logp))[-1:] if logp.exists() else []
            info.append(
                {
                    "arm": ARM_LABEL.get(a, a),
                    "status": m["status"],
                    "hours": m.get("hours"),
                    "steps": m.get("steps"),
                    "progress": f"{last[0]['step']}/{m.get('steps')}" if last else "—",
                    "ETA": f"{last[0]['eta_s'] / 60:.0f} min" if last and m["status"] == "running" else "—",
                    "train time": f"{m['train_wall_s'] / 60:.0f} min" if m.get("train_wall_s") else "—",
                    "peak VRAM GB (torch)": round(m["peak_gpu_gb"], 1) if m.get("peak_gpu_gb") else None,
                }
            )
        st.dataframe(pd.DataFrame(info), hide_index=True, width="stretch")
    st.caption("Updates every minute while **Auto-refresh** is on (sidebar); otherwise press **Refresh**.")

# ---------------------------------------------------------------- examples
with tabs[6]:
    st.header("Listen and compare")
    slice_rows = load_jsonl(str(REPO / cfg["slice"]["out"]), _mtime(REPO / cfg["slice"]["out"]))
    hyp_sources: dict[str, dict[str, str]] = {}
    for t, arms in ARMS.items():
        for a in arms:
            p = ROOT / t / a / "hyps.jsonl"
            if p.exists() and arm_status(t, a)["status"] == "done":
                hyp_sources[f"{t} · {ARM_LABEL.get(a, a)}"] = {r["id"]: r["hyp"] for r in load_jsonl(str(p), _mtime(p))}
    for name, ref in (cfg["tracks"]["M"].get("reference_arms") or {}).items():
        p = REPO / ref["hyps"]
        if p.exists():
            hyp_sources[f"M · {ARM_LABEL.get(name, name)}"] = {
                r["id"]: r.get("hyp", "") for r in load_jsonl(str(p), _mtime(p))
            }
    f1, f2 = st.columns([1, 3])
    with f1:
        dsel = st.selectbox("Dialect", ["all", *sorted({r["dialect"] for r in slice_rows})])
        rows = [r for r in slice_rows if dsel == "all" or r["dialect"] == dsel]
        idx = st.number_input("Clip #", 0, max(len(rows) - 1, 0), 0)
    if rows:
        r = rows[int(idx)]
        with f2:
            st.markdown(
                f"`{r['id']}` · {DIALECT_NAME.get(r['dialect'], r['dialect'])} · speaker {r['speaker']} · "
                f"{r['duration']:.1f} s"
            )
            if Path(r["audio_filepath"]).exists():
                st.audio(r["audio_filepath"])
            st.markdown(f"**Reference:** {r['text']}")
            cmp = []
            for name, hyps in hyp_sources.items():
                if r["id"] in hyps:
                    cnt = word_counts(r["text"], hyps[r["id"]])
                    cmp.append({"system": name, "hypothesis": hyps[r["id"]], "WER %": round(cnt.rate, 1)})
            if cmp:
                st.dataframe(pd.DataFrame(cmp), hide_index=True, width="stretch")

    st.subheader("Transcribe your own audio")
    models = {
        f"V · {ARM_LABEL.get(a, a)}": ROOT / "V" / a / "model"
        for a in ARMS.get("V", [])
        if (ROOT / "V" / a / "model").exists()
    }
    if not models:
        st.caption("Appears once a Track V model has been trained.")
    else:
        pick = st.selectbox("Model", list(models))
        up = st.file_uploader("WAV / FLAC / MP3", type=["wav", "flac", "mp3", "ogg"])
        if up is not None:
            import io

            import soundfile as sf

            from telugu_asr.audio.io import resample, to_mono

            wav, sr = sf.read(io.BytesIO(up.read()), dtype="float32")
            wav = resample(to_mono(wav), sr, 16000)
            st.audio(wav, sample_rate=16000)

            @st.cache_resource(show_spinner="Loading model…")
            def get_model(path: str) -> Any:
                from telugu_asr.ablation.whisper import Transcriber

                return Transcriber(path, str(cfg["tracks"]["V"].get("language", "telugu")))

            with st.spinner("Transcribing…"):
                st.success(get_model(str(models[pick]))(wav))

# ---------------------------------------------------------------- edge models
EDGE_DIR = Path(os.environ.get("EDGE_MODELS_DIR") or REPO / "models" / "edge")
EDGE_FILES = ("model.int8.onnx", "tokens.txt", "features.npz")
LANG_OF = {"te": "Telugu", "hi": "Hindi"}


def edge_releases() -> dict[str, Path]:
    """Release folders under EDGE_DIR that hold an int8 model, its tokens and its feature recipe."""
    if not EDGE_DIR.is_dir():
        return {}
    return {d.name: d for d in sorted(EDGE_DIR.iterdir()) if d.is_dir() and all((d / f).exists() for f in EDGE_FILES)}


def _edge_json(d: Path, name: str) -> dict[str, Any] | None:
    p = d / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_resource(show_spinner="Loading the edge model…")
def edge_engine(path: str, int8: bool) -> Any:
    """tools/ctc_onnx.py's onnxruntime runner: NeMo-identical features in numpy, then the ONNX graph."""
    spec = importlib.util.spec_from_file_location("ctc_onnx", REPO / "tools" / "ctc_onnx.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ctc_onnx"] = mod
    spec.loader.exec_module(mod)
    return mod.OrtCTC(Path(path), int8=int8, threads=min(8, os.cpu_count() or 4))


with tabs[7]:
    st.header("Edge models: CTC only, int8")
    st.caption(
        "The IndicConformer encoder plus one language's CTC head, exported to ONNX and quantised to int8 for phones, "
        "Raspberry Pi and desktop CPUs: one forward pass, no autoregressive decoder (docs/EDGE.md)."
    )
    lang_code = str(cfg.get("language", "te"))
    sel = _edge_json(ROOT / "edge", "selection.json")
    shipped = EDGE_DIR / f"indicconformer-{lang_code}-ctc-{sel['winner']}" if sel else None
    t = _edge_json(shipped / "eval", "compare_test.json") if shipped else None
    d = _edge_json(shipped / "eval", "compare_dev.json") if shipped else None
    if t and d:
        st.subheader(f"{LANG_NAME}: what the edge model costs")
        lv = {k: (t["levels"][k], d["levels"][k]) for k in ("shelf_rnnt", "ft_rnnt", "edge")}
        names = {
            "shelf_rnnt": "Off-the-shelf (RNNT)",
            "ft_rnnt": f"Best fine-tuned (RNNT): {ARM_LABEL.get(t['best_finetuned_arm'], t['best_finetuned_arm'])}",
            "edge": f"Edge release (int8): {ARM_LABEL.get(t['shipped_arm'], t['shipped_arm'])}",
        }
        cols = st.columns(3)
        for col, k in zip(cols, lv, strict=True):
            dv = lv[k][0]["wer"] - lv["shelf_rnnt"][0]["wer"]
            col.metric(
                names[k],
                f"{lv[k][0]['wer']:.2f}% test",
                None if k == "shelf_rnnt" else f"{dv:+.2f} vs off-the-shelf",
                delta_color="inverse",
                help=f"Dev: {lv[k][1]['wer']:.2f}%. Test = the {t['clips']}-clip slice; dev = all {d['clips']} dev clips.",
            )

        def _lvs(c: dict[str, Any], k: str) -> str:
            v = c["levels"][k]
            return f"{v['wer']:.2f} ({v['ci'][0]:.1f}–{v['ci'][1]:.1f})"

        def _dfs(c: dict[str, Any], key: str, i: int) -> str:
            x = c[key][i]
            return f"{x['delta']:+.2f} ({x['ci'][0]:+.2f} … {x['ci'][1]:+.2f})"

        st.markdown("**Differences** (WER points, with 95% intervals; negative = the first model is better)")
        st.table(
            pd.DataFrame(
                [
                    {"Comparison": h["label"], "Test": _dfs(t, "headline", i), "Dev": _dfs(d, "headline", i)}
                    for i, h in enumerate(t["headline"])
                ]
            ).set_index("Comparison")
        )
        st.markdown("**Where the accuracy goes** (from off-the-shelf to the release; positive = the step costs WER)")
        st.table(
            pd.DataFrame(
                [
                    {"Step": h["label"], "Test": _dfs(t, "steps", i), "Dev": _dfs(d, "steps", i)}
                    for i, h in enumerate(t["steps"])
                ]
            ).set_index("Step")
        )
        with st.expander("Every row"):
            st.table(
                pd.DataFrame(
                    [
                        {"Model": v["label"], "Test WER (95% CI)": _lvs(t, k), "Dev WER (95% CI)": _lvs(d, k)}
                        for k, v in t["levels"].items()
                    ]
                ).set_index("Model")
            )
        st.caption(
            "The shipped arm was chosen by the rule fixed in docs/EDGE.md (lowest CTC dev WER). Best fine-tuned = the "
            "fine-tuned arm with the lowest RNNT dev WER. Descriptive comparisons under one paired speaker bootstrap, "
            "not pre-registered rules."
        )
    else:
        st.info(f"No {LANG_NAME} edge comparison yet: expects `eval/compare_test.json` in the shipped release.")

    st.subheader("Transcribe your own audio")
    releases = edge_releases()
    if not releases:
        st.info(
            f"No edge models in `{EDGE_DIR}`. Set `EDGE_MODELS_DIR` to a folder of releases, each with "
            f"{', '.join(EDGE_FILES)}."
        )
    else:

        def _label(name: str) -> str:
            exp = _edge_json(releases[name], "export.json") or {}
            c = _edge_json(releases[name] / "eval", "compare_test.json")
            lang = LANG_OF.get(str(exp.get("language", "")), "?")
            wer = f", test WER {c['levels']['edge']['wer']:.2f}%" if c else ""
            tag = " · shipped" if shipped is not None and releases[name] == shipped else ""
            if name == tr_asr:
                tag += " · used by the translation pipeline (rule T6)"
            elif not c:
                wer = " (trial: no comparison)"
            return f"{lang} · {name}{wer}{tag}"

        tr_asr = (_tr_json(EDGE_DIR / "translate-te" / "pipeline.json") or {}).get("asr", {}).get("release")

        order = sorted(releases, key=lambda n: (releases[n] != shipped, n))
        e1, e2 = st.columns([3, 1])
        pick = e1.selectbox("Edge model", order, format_func=_label, key="edge_pick")
        prec = e2.radio("Weights", ["int8", "fp32"], horizontal=True, key="edge_prec")
        rel = releases[pick]
        mfile = rel / ("model.int8.onnx" if prec == "int8" else "model.onnx")
        if not mfile.exists():
            st.warning(f"`{mfile.name}` is not in this release.")
        else:
            up = st.file_uploader(
                "Audio file: WAV, FLAC, OGG or MP3; any sample rate, mono or stereo",
                type=["wav", "flac", "ogg", "mp3"],
                key="edge_upload",
            )
            if up is not None:
                import io

                import soundfile as sf

                from telugu_asr.audio.io import resample, to_mono

                try:
                    raw, sr = sf.read(io.BytesIO(up.getvalue()), dtype="float32")
                except Exception as exc:  # shown to the user, not raised
                    st.error(f"Could not read {up.name}: {exc}")
                else:
                    eng = edge_engine(str(rel), prec == "int8")
                    wav = resample(to_mono(raw), int(sr), eng.sample_rate)
                    st.audio(wav, sample_rate=eng.sample_rate)
                    if len(wav) < eng.sample_rate // 5:
                        st.warning("The recording is shorter than 0.2 s.")
                    else:
                        t0 = time.perf_counter()
                        with st.spinner("Transcribing…"):
                            text = eng.long(wav)
                        secs, dur = time.perf_counter() - t0, len(wav) / eng.sample_rate
                        st.success(text or "(no speech recognised)")
                        m = st.columns(4)
                        m[0].metric("Audio", f"{dur:.1f} s")
                        m[1].metric("Compute", f"{secs:.2f} s")
                        m[2].metric("Real-time factor", f"{secs / dur:.3f}")
                        m[3].metric("Model file", f"{mfile.stat().st_size / 1e6:.0f} MB")
                        st.download_button(
                            "Download transcript",
                            text,
                            file_name=f"{Path(up.name).stem}.{pick}.txt",
                            mime="text/plain",
                        )
                        if dur > 30:
                            st.caption(
                                "Transcribed in 30 s chunks (the model was trained on clips under 30 s); a word "
                                "at a chunk edge can be split."
                            )

# ---------------------------------------------------------------- translation
BUNDLE = EDGE_DIR / "translate-te"
TRANSLATION_DOC = REPO / "docs" / "TRANSLATION.md"
TR_DATA = REPO / "data" / "translation"
APK = REPO / "android" / "app" / "build" / "outputs" / "apk" / "release" / "app-release.apk"
TR_SYSTEMS = {
    "gold-punct": "Reference transcript, punctuated → reference MT (the MT ceiling)",
    "gold-plain": "Reference transcript, as ASR writes it → reference MT",
    "asr-full": "Full-size ASR (RNNT, NeMo) → reference MT",
    "asr-edge": "Edge ASR (CTC int8) → reference MT",
    "edge": "Edge ASR → edge MT: the shipped pipeline",
    "whisper": "Whisper-small, translate (one model; English only)",
}
TR_SHORT = {
    "gold-punct": "MT ceiling",
    "gold-plain": "reference transcript, unpunctuated",
    "asr-full": "full-size cascade",
    "asr-edge": "edge ASR + reference MT",
    "edge": "shipped edge pipeline",
    "whisper": "Whisper-small",
}
ASR_NAME = {
    "edge_sherpa": "edge CTC int8 (sherpa-onnx, shipped)",
    "rnnt_full": "full-size RNNT",
    "release": "fine-tuned CTC head",
    "zeroshot": "zero-shot CTC head",
}
DEVICE_NAME = {"android": "Android phone", "raspberry-pi": "Raspberry Pi"}


@st.cache_resource(show_spinner="Loading the edge translator…")
def edge_translator(path: str, precision: str) -> Any:
    from telugu_asr.edge.mt import Translator

    return Translator(Path(path), precision, threads=min(8, os.cpu_count() or 4))


def _jsonl_by_id(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        rows = (json.loads(line) for line in f if line.strip())
        return {r["id"]: r for r in rows}


@st.cache_data(show_spinner="Scoring each clip…")
def translation_examples(split: str, _stamp: float) -> pd.DataFrame | None:
    """One row per FLEURS clip: each system's transcript and translations, with sentence-level scores."""
    from sacrebleu.metrics import CHRF

    d = TR_RUNS / split
    edge = _jsonl_by_id(d / f"edge_{split}.jsonl")
    man = _jsonl_by_id(TR_DATA / f"fleurs_te_{split}.jsonl")
    if not edge or not man:
        return None
    chrf = CHRF(word_order=2)
    full_te = _jsonl_by_id(d / "asr_rnnt-full.jsonl")
    refs = {t: _jsonl_by_id(TR_DATA / f"fleurs_te_{split}_{t}.jsonl") for t in TGT_NAME}
    others = ("asr-full", "gold-punct", "whisper")
    hyps = {(t, s): _jsonl_by_id(d / f"{s}_{t}.jsonl") for t in TGT_NAME for s in others}
    rows = []
    for cid, m in man.items():
        e = edge.get(cid)
        if e is None:
            continue
        wc = word_counts(m["text"], e["asr"])
        row: dict[str, Any] = {
            "id": cid,
            "audio": m["audio_filepath"],
            "duration": m["duration"],
            "te_ref": refs["en"].get(cid, {}).get("src", m["text"]),
            "te_edge": e["asr"],
            "te_full": full_te.get(cid, {}).get("hyp"),
            "wer_edge": 100 * wc.errors / max(wc.ref_len, 1),
            "ms": e.get("ms") or {},
        }
        for t in TGT_NAME:
            ref = refs[t].get(cid, {}).get("ref")
            row[f"ref_{t}"] = ref
            row[f"edge_{t}"] = e.get(f"hyp_{t}")
            for s in others:
                row[f"{s}_{t}"] = hyps[(t, s)].get(cid, {}).get("hyp")
            for s in ("edge", *others):
                h = row[f"{s}_{t}"]
                row[f"chrf_{s}_{t}"] = chrf.sentence_score(h, [ref]).score if h is not None and ref else None
            if row[f"chrf_asr-full_{t}"] is not None:
                row[f"gap_{t}"] = row[f"chrf_edge_{t}"] - row[f"chrf_asr-full_{t}"]
        rows.append(row)
    return pd.DataFrame(rows)


def _step_forest(dec: list[dict[str, Any]], xr: list[float]) -> go.Figure:
    """Each step of the decomposition as its paired Δ chrF++ with a 95% interval; one series, so one colour."""
    fig = go.Figure(
        go.Scatter(
            x=[d["delta"] for d in dec],
            y=[d["step"] for d in dec],
            mode="markers",
            marker=dict(size=10, color="#57606a"),
            error_x=dict(
                type="data",
                symmetric=False,
                array=[d["ci_high"] - d["delta"] for d in dec],
                arrayminus=[d["delta"] - d["ci_low"] for d in dec],
                color="#57606a",
                thickness=2,
                width=0,
            ),
            customdata=[
                [d["ci_low"], d["ci_high"], TR_SHORT.get(d["from"], d["from"]), TR_SHORT.get(d["to"], d["to"])]
                for d in dec
            ],
            hovertemplate="%{y}<br>%{x:+.2f} chrF++ (95% CI %{customdata[0]:+.2f} … %{customdata[1]:+.2f})"
            "<br>%{customdata[2]} → %{customdata[3]}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_dash="dash", line_color="#6e7781")
    fig.update_layout(
        height=80 + 44 * len(dec),
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="Δ chrF++ (negative = the step costs)",
        xaxis_range=xr,
        yaxis=dict(autorange="reversed"),
        showlegend=False,
    )
    return fig


def _doc_section(path: Path, heading: str) -> str | None:
    """The body of one '## heading' section of a Markdown doc."""
    if not path.exists():
        return None
    m = re.search(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", path.read_text(encoding="utf-8"), flags=re.M | re.S)
    return m.group(1).strip() if m else None


def _agreement(phone: dict[str, dict[str, Any]], desk: dict[str, dict[str, Any]]) -> str:
    common = phone.keys() & desk.keys()
    parts = [
        f"{name} {sum(phone[i].get(f) == desk[i].get(f) for i in common)}/{len(common)}"
        for f, name in (("asr", "Telugu"), ("hyp_en", "English"), ("hyp_hi", "Hindi"))
    ]
    return ", ".join(parts) + " identical"


with tabs[8]:
    st.header("Speech translation on the edge: Telugu → English and Hindi")
    st.caption(
        "Telugu speech → Telugu text (the edge CTC model) → English and Hindi text (IndicTrans2-Dist, ONNX int8), "
        "offline on a phone or a Raspberry Pi. Rules fixed in advance in `configs/translation.yaml`; design and "
        f"results in [docs/TRANSLATION.md]({GITHUB_BLOB}docs/TRANSLATION.md). Evaluated on FLEURS Telugu against "
        "human English and Hindi references."
    )
    if HINDI:
        st.info("The translation stage takes Telugu speech. Switch the dashboard to Telugu to see it.")
    elif not tv:
        st.info("No `configs/translation.yaml`.")
    else:
        st.subheader("Pre-registered rules")
        rows = []
        for exp, spec in tv["cfg"]["experiments"].items():
            crit = [r for r in tv["pr"]["rows"] if r["experiment"] == exp and r["kind"] != "report"]
            shown = "; ".join(
                f"{r['id']} {r['value']:+.3g} {r['op']} {r['threshold']:g}"
                if r["value"] is not None
                else f"{r['id']} –"
                for r in crit
            )
            rows.append({"Rule": exp, "Claim": spec["title"], "Values": shown, "Verdict": tv["labels"][exp]})
        st.dataframe(pd.DataFrame(rows).set_index("Rule"), width="stretch")
        st.caption(
            "accepted / rejected = the rule's criteria passed / failed; incomplete = its measurement does not exist "
            "yet (device rules T8, T9 need the phone and the Pi). A triggered P1 starts the punctuation follow-up."
        )

        sub = st.tabs(["Results", "Examples", "Devices & Android app", "Try it", "Punctuation", "Write-up"])

        # ------------------------------------------------ results
        with sub[0]:
            splits = {s: _tr_json(TR_RUNS / s / "summary.json") for s in ("test", "dev")}
            splits = {s: v for s, v in splits.items() if v}
            if not splits:
                st.info("No translation results yet: run `python tools/translation_report.py --split dev`.")
            else:
                split = st.radio(
                    "FLEURS split",
                    list(splits),
                    horizontal=True,
                    format_func=lambda s: {"test": "test (decoded once, after the freeze)", "dev": "dev"}[s],
                    key="tr_split",
                )
                summ = splits[split]
                decs = [d for res in summ["targets"].values() for d in res["decomposition"]]
                xr = (
                    [min(d["ci_low"] for d in decs) - 0.5, max(0.0, *(d["ci_high"] for d in decs)) + 0.5]
                    if decs
                    else [-1.0, 1.0]
                )
                cols = st.columns(2)
                for col, (tgt, res) in zip(cols, summ["targets"].items(), strict=False):
                    with col:
                        st.markdown(
                            f"**Telugu → {TGT_NAME[tgt]}** · {res['clips']} clips, {res['sentences']} sentences · "
                            "chrF++ with 95% intervals"
                        )
                        st.table(
                            pd.DataFrame(
                                [
                                    {
                                        "System": TR_SYSTEMS.get(s, s),
                                        "chrF++": f"{v['chrf']['score']:.1f} ({v['chrf']['ci_low']:.1f}–"
                                        f"{v['chrf']['ci_high']:.1f})",
                                        "BLEU": f"{v['bleu']['score']:.1f}",
                                    }
                                    for s, v in res["systems"].items()
                                ]
                            ).set_index("System")
                        )
                        if res["decomposition"]:
                            st.markdown("**Where the chrF++ goes**, from the MT ceiling to the shipped pipeline")
                            st.plotly_chart(
                                _step_forest(res["decomposition"], xr), width="stretch", key=f"tr_steps_{split}_{tgt}"
                            )
                            with st.expander("Exact values"):
                                st.table(
                                    pd.DataFrame(
                                        [
                                            {
                                                "Step": d["step"],
                                                "Δ chrF++ (95% CI)": f"{d['delta']:+.2f} ({d['ci_low']:+.2f} … "
                                                f"{d['ci_high']:+.2f})",
                                            }
                                            for d in res["decomposition"]
                                        ]
                                    ).set_index("Step")
                                )
                st.caption(
                    "Each step swaps one stage and is a paired difference on the same sentences, with a bootstrap "
                    "over sentences; the steps add up to the gap between the MT ceiling and the shipped pipeline."
                )
                w = summ.get("asr_wer") or {}
                levels = [k for k, v in w.items() if isinstance(v, dict) and "wer_ci" in v]
                if levels:
                    st.caption(
                        "ASR word error rate on this split: "
                        + " · ".join(
                            f"{ASR_NAME.get(k, k)} {w[k]['wer']:.2f}% ({w[k]['wer_ci'][0]:.2f}–{w[k]['wer_ci'][1]:.2f})"
                            for k in levels
                        )
                        + (
                            f". Edge minus full-size: {w['edge_sherpa_minus_rnnt_full']['wer']:+.2f} "
                            f"({w['edge_sherpa_minus_rnnt_full']['ci_low']:+.2f} … "
                            f"{w['edge_sherpa_minus_rnnt_full']['ci_high']:+.2f})."
                            if "edge_sherpa_minus_rnnt_full" in w
                            else ""
                        )
                    )

            cons = {t: _tr_json(TR_RUNS / "respin" / f"consistency_{t}.json") for t in TGT_NAME}
            cons = {t: c for t, c in cons.items() if c}
            if cons:
                st.subheader("Across Telugu dialects (RESPIN)")
                c0 = next(iter(cons.values()))

                def _sci(v: dict[str, Any]) -> str:
                    return f"{v['score']:.1f} ({v['ci_low']:.1f}–{v['ci_high']:.1f})"

                drows = [
                    {
                        "Dialect": DIALECT_NAME.get(g, g),
                        "Clips": str(c0["groups"][g]["n"]),
                        **{f"te→{t} chrF++": _sci(c["groups"][g]["chrf"]) for t, c in cons.items()},
                    }
                    for g in sorted(c0["groups"])
                ]
                drows.append(
                    {
                        "Dialect": "All",
                        "Clips": str(c0["n"]),
                        **{f"te→{t} chrF++": _sci(c["overall"]["chrf"]) for t, c in cons.items()},
                    }
                )
                drows.append(
                    {
                        "Dialect": "Gap, best − worst dialect",
                        "Clips": "",
                        **{
                            f"te→{t} chrF++": f"{c['gap']['chrf']:.1f} ({c['gap']['ci_low']:.1f}–{c['gap']['ci_high']:.1f})"
                            for t, c in cons.items()
                        },
                    }
                )
                st.table(pd.DataFrame(drows).set_index("Dialect"))
                st.caption(
                    "RESPIN has no translations. The pseudo-reference is the reference MT (IndicTrans2-Dist in "
                    "PyTorch, beam 5) applied to the human Telugu transcript; the score says how close the shipped "
                    "pipeline, run on the audio, comes to that. It measures robustness across dialects, not "
                    f"translation quality. {c0['n']} clips of the frozen ablation test slice; 95% intervals from a "
                    "speaker bootstrap."
                )

        # ------------------------------------------------ examples
        with sub[1]:
            ex_splits = [s for s in ("test", "dev") if (TR_RUNS / s / f"edge_{s}.jsonl").exists()]
            if not ex_splits:
                st.info("No pipeline outputs yet (`runs/translation/<split>/edge_<split>.jsonl`).")
            else:
                orders = {
                    "Edge pipeline vs full-size cascade, biggest English loss first": ("gap_en", True),
                    "Edge pipeline vs full-size cascade, biggest Hindi loss first": ("gap_hi", True),
                    "Edge ASR word error rate, worst first": ("wer_edge", False),
                    "Edge pipeline English chrF++, lowest first": ("chrf_edge_en", True),
                    "File order": (None, True),
                }
                e1, e2 = st.columns([1, 2])
                ex_split = e1.radio("FLEURS split", ex_splits, horizontal=True, key="tr_ex_split")
                order = e2.selectbox("Order", list(orders), key="tr_ex_order")
                ex = translation_examples(ex_split, _tr_stamp())
                if ex is None or ex.empty:
                    st.info("No clips to show.")
                else:
                    col, asc = orders[order]
                    view = ex if col is None or col not in ex else ex.sort_values(col, ascending=asc, kind="stable")
                    view = view.reset_index(drop=True)
                    table = pd.DataFrame(
                        {
                            "Telugu (reference)": view["te_ref"],
                            "edge ASR WER": view["wer_edge"],
                            "en: edge": view.get("chrf_edge_en"),
                            "en: full-size": view.get("chrf_asr-full_en"),
                            "hi: edge": view.get("chrf_edge_hi"),
                            "hi: full-size": view.get("chrf_asr-full_hi"),
                        }
                    )
                    num = st.column_config.NumberColumn(format="%.1f")
                    event = st.dataframe(
                        table,
                        hide_index=True,
                        width="stretch",
                        height=280,
                        on_select="rerun",
                        selection_mode="single-row",
                        key=f"tr_ex_table_{ex_split}_{list(orders).index(order)}",
                        column_config={c: num for c in table.columns if c != "Telugu (reference)"},
                    )
                    st.caption(
                        f"{len(view)} clips. Select a row to see it below. Sentence-level chrF++ is noisy: use it "
                        "to find clips, and the corpus scores under Results to compare systems."
                    )
                    picked = event.selection.rows if event is not None else []
                    r = view.iloc[picked[0] if picked else 0]
                    ms = r["ms"] or {}
                    stage = {"asr": "ASR", "mt_en": "English MT", "mt_hi": "Hindi MT"}
                    lat = ", ".join(f"{stage.get(k, k)} {v:.0f} ms" for k, v in ms.items())
                    st.markdown(f"**{r['id']}** · {r['duration']:.1f} s of audio · edge latency on the desktop: {lat}")
                    if Path(r["audio"]).exists():
                        st.audio(r["audio"])
                    st.table(
                        pd.DataFrame(
                            [
                                {"Telugu": "Reference (human)", "Text": r["te_ref"], "WER": ""},
                                {"Telugu": "Edge ASR (CTC int8)", "Text": r["te_edge"], "WER": f"{r['wer_edge']:.1f}%"},
                                {"Telugu": "Full-size ASR (RNNT)", "Text": r["te_full"] or "–", "WER": ""},
                            ]
                        ).set_index("Telugu")
                    )
                    tcols = st.columns(2)
                    for tc, tgt in zip(tcols, TGT_NAME, strict=True):
                        sys_rows = [{"System": "Reference (human)", "Text": r[f"ref_{tgt}"] or "–", "chrF++": ""}]
                        for s in ("edge", "asr-full", "gold-punct", "whisper"):
                            h = r.get(f"{s}_{tgt}")
                            if isinstance(h, str):
                                sc = r.get(f"chrf_{s}_{tgt}")
                                sys_rows.append(
                                    {
                                        "System": TR_SHORT[s][0].upper() + TR_SHORT[s][1:],
                                        "Text": h,
                                        "chrF++": "" if pd.isna(sc) else f"{sc:.1f}",
                                    }
                                )
                        tc.markdown(f"**{TGT_NAME[tgt]}**")
                        tc.table(pd.DataFrame(sys_rows).set_index("System"))

        # ------------------------------------------------ devices and the app
        with sub[2]:
            benches = [b for p in sorted((TR_RUNS / "devices").glob("bench_*.json")) if (b := _tr_json(p))]
            st.subheader("Speed and memory")
            if benches:
                st.table(
                    pd.DataFrame(
                        [
                            {
                                "Device": b["device"],
                                "RTF (all stages)": f"{b['rtf']['total']:.3f}",
                                **{k.replace("mt_", "MT "): f"{v:.3f}" for k, v in b["rtf"].items() if k != "total"},
                                "Latency p50 / p90 (s)": f"{b['latency_ms']['p50'] / 1000:.2f} / "
                                f"{b['latency_ms']['p90'] / 1000:.2f}",
                                "Peak memory (MB)": f"{b['peak_rss_mb']:,.0f}",
                                "Load (s)": f"{b['load_s']:.1f}",
                            }
                            for b in benches
                        ]
                    ).set_index("Device")
                )
                st.caption(
                    f"{benches[0]['clips']} FLEURS dev clips, {benches[0]['threads']} threads, the VAD run as a live "
                    "stream; real-time factor = compute time / audio time. Latency: from the end of a segment to "
                    "both translations. The desktop is for reference; the rules are decided on the phone and the Pi."
                )
            else:
                st.info("No benchmark yet (`runs/translation/devices/bench_*.json`).")

            st.subheader("What the phone and the Pi still need")
            by_id = {(r["experiment"], r["id"]): r for r in tv["pr"]["rows"] if r["experiment"] in ("T8", "T9")}
            selftest = _tr_json(TR_RUNS / "devices" / "selftest_android.json")
            phone_eval = _jsonl_by_id(TR_RUNS / "devices" / "eval_android.jsonl")
            desk_eval = _jsonl_by_id(TR_RUNS / "dev" / "edge_dev.jsonl")

            def _rule_cell(exp: str, dev: str, fmt: str) -> str:
                r = by_id.get((exp, dev))
                if r is None:
                    return "–"
                if r["value"] is None:
                    return "waiting for the run"
                mark = "pass" if r["status"] == "PASS" else "FAIL"
                return f"{fmt.format(r['value'])} ({mark})"

            status = []
            for dev, name in DEVICE_NAME.items():
                status.append(
                    {
                        "Device": name,
                        "T8: real-time factor ≤ 1.0": _rule_cell("T8", dev, "{:.3f}"),
                        "T9: peak memory ≤ 1,536 MB": _rule_cell("T9", dev, "{:,.0f} MB"),
                        "Golden vectors on the device": (
                            "n/a: runs the Python runner"
                            if dev != "android"
                            else f"{selftest['identical']}/{selftest['n']} prep, "
                            f"{selftest['post_identical']}/{selftest['post_n']} post identical"
                            if selftest
                            else "waiting: Self-test in the app"
                        ),
                        "Outputs vs the desktop (dev)": (
                            "–"
                            if dev != "android"
                            else _agreement(phone_eval, desk_eval)
                            if phone_eval and desk_eval
                            else "waiting: Eval dev in the app"
                        ),
                    }
                )
            st.table(pd.DataFrame(status).set_index("Device"))
            st.caption(
                "Read live from `runs/translation/devices/`: copy `bench_pi.json`, and the app's `bench_android.json`, "
                "`selftest_android.json` and `eval_android.jsonl`, there and these cells and the rules fill in. The "
                "phone's outputs can differ from the desktop's in rare near-ties, because ONNX Runtime's kernels "
                "differ by CPU."
            )

            st.subheader("The Kotlin port the app runs")
            k = _tr_json(TR_RUNS / "parity" / "kotlin.json")
            km = _tr_json(TR_RUNS / "parity" / "kotlin_mt.json")
            if k or km:
                c = st.columns(4)
                if k:
                    c[0].metric(
                        "Preprocessing (T1k)",
                        f"{k['identical']:,}/{k['n']:,}",
                        "identical to Python",
                        delta_color="off",
                        help="Normalised text, placeholders, SentencePiece pieces and ids, at every stage.",
                    )
                    c[1].metric(
                        "Postprocessing", f"{k['post_identical']:,}/{k['post_n']:,}", "identical", delta_color="off"
                    )
                if km:
                    for cc, tgt in zip(c[2:], TGT_NAME, strict=True):
                        if tgt in km:
                            m = km[tgt]
                            beams = "greedy" if m["beams"] == 1 else f"beam {m['beams']}"
                            cc.metric(
                                f"te→{tgt} MT, {beams}",
                                f"{m['identical']}/{m['n']}",
                                f"identical tokens · {m['ms_per_sentence']:.0f} ms/sentence",
                                delta_color="off",
                                help="Output token ids from ONNX Runtime Java vs the Python runner, all dev sentences.",
                            )
                st.caption(
                    "The app re-implements text processing, SentencePiece and beam search in Kotlin (Android has no "
                    "Python). Golden vectors from `tools/golden_vectors.py` must match at every stage; MT parity runs "
                    f"the int8 models through ONNX Runtime Java on the desktop JVM ({k['runtime'] if k else 'JVM'})."
                )

            st.subheader("Android app")
            bench_phone = _tr_json(TR_RUNS / "devices" / "bench_android.json")
            if APK.exists():
                built = time.strftime("%Y-%m-%d %H:%M", time.localtime(APK.stat().st_mtime))
                st.markdown(
                    f"Release APK built {built}: `{APK.relative_to(REPO).as_posix()}`, {APK.stat().st_size / 1e6:.0f} "
                    "MB, arm64-v8a, Android 8+ (API 26), signed with the debug key. "
                    + (f"Benchmarked on **{bench_phone['device']}**." if bench_phone else "**Not yet run on a phone.**")
                )
            else:
                st.info("The APK is not built on this machine; see below.")
            st.caption(
                "Load (checks every file's sha256 against pipeline.json), Record (live speech, Silero VAD, both "
                "translations, read aloud by the phone's TTS), Benchmark (T8, T9), Self-test (golden vectors) and "
                "Eval dev. Speech recognition on sherpa-onnx, translation on ONNX Runtime; all offline."
            )
            run_it = _doc_section(TRANSLATION_DOC, "Running it")
            if run_it:
                with st.expander("How to run it on a phone and on a Raspberry Pi"):
                    st.markdown(run_it)

        # ------------------------------------------------ try it
        with sub[3]:
            pipe_cfg = _tr_json(BUNDLE / "pipeline.json")
            if not pipe_cfg:
                st.info(f"No bundle at `{BUNDLE}`: build it with `python tools/build_bundle.py`.")
            else:
                st.caption(
                    f"The bundle `{pipe_cfg['name']}` ({'frozen' if pipe_cfg.get('frozen') else 'draft'}): ASR "
                    f"`{pipe_cfg['asr']['release']}`, MT "
                    + ", ".join(
                        f"{TGT_NAME[t]} {m['precision']} {'beam ' + str(m['beams']) if m['beams'] > 1 else 'greedy'}"
                        for t, m in pipe_cfg["mt"].items()
                    )
                    + ". The phone and the Pi run the same files; here the ASR runs on onnxruntime instead of "
                    "sherpa-onnx."
                )

                def _translate_all(te: str) -> None:
                    outs = st.columns(len(pipe_cfg["mt"]))
                    for col, (tgt, m) in zip(outs, pipe_cfg["mt"].items(), strict=True):
                        tr = edge_translator(str(BUNDLE / m["dir"]), m["precision"])
                        t0 = time.perf_counter()
                        text = tr.translate(te, beams=int(m["beams"]))
                        col.markdown(f"**{TGT_NAME[tgt]}** · {1000 * (time.perf_counter() - t0):.0f} ms")
                        col.success(text or "(empty)")

                mode = st.radio("Input", ["Telugu text", "Telugu audio"], horizontal=True, key="tr_mode")
                if mode == "Telugu text":
                    te = st.text_area("Telugu text", "వ్యవసాయ రుణాల కోసం రైతులు బ్యాంకుకు వెళ్లారు.", key="tr_text")
                    if te.strip():
                        _translate_all(te)
                else:
                    asr_dir = EDGE_DIR / pipe_cfg["asr"]["release"]
                    up = st.file_uploader(
                        "Audio file: WAV, FLAC, OGG or MP3; any sample rate",
                        type=["wav", "flac", "ogg", "mp3"],
                        key="tr_up",
                    )
                    if up is not None and (asr_dir / "features.npz").exists():
                        import io

                        import soundfile as sf

                        from telugu_asr.audio.io import resample, to_mono

                        try:
                            raw, sr = sf.read(io.BytesIO(up.getvalue()), dtype="float32")
                        except Exception as exc:  # shown to the user, not raised
                            st.error(f"Could not read {up.name}: {exc}")
                        else:
                            eng = edge_engine(str(asr_dir), True)
                            wav = resample(to_mono(raw), int(sr), eng.sample_rate)
                            st.audio(wav, sample_rate=eng.sample_rate)
                            t0 = time.perf_counter()
                            te = eng.long(wav)
                            st.markdown(f"**Telugu** · {1000 * (time.perf_counter() - t0):.0f} ms")
                            st.info(te or "(no speech recognised)")
                            if te:
                                _translate_all(te)

        # ------------------------------------------------ write-up
        with sub[4]:
            pv = punctuation_verdicts(_punct_stamp())
            if not pv:
                st.info("No `configs/punctuation.yaml`.")
            else:
                st.caption(
                    "The follow-up P1 started: can restoring . , ? before the edge MT recover the cost of missing "
                    f"punctuation? Rules in `configs/punctuation.yaml`, write-up in "
                    f"[docs/PUNCTUATION.md]({GITHUB_BLOB}docs/PUNCTUATION.md)."
                )
                outcome = _punct_outcome(pv["labels"])
                if outcome:
                    st.markdown(f"**Ship decision:** {outcome}.")
                else:
                    st.markdown("**Ship decision:** open; the rules it depends on are not all read yet.")
                p_rows = []
                for exp, spec in pv["cfg"]["experiments"].items():
                    crit = [r for r in pv["pr"]["rows"] if r["experiment"] == exp and r["kind"] != "report"]
                    shown = "; ".join(
                        f"{r['id']} {r['value']:+.3g} {r['op']} {r['threshold']:g}"
                        if r["value"] is not None
                        else f"{r['id']} –"
                        for r in crit
                    )
                    p_rows.append(
                        {"Rule": exp, "Claim": spec["title"], "Values": shown or "–", "Verdict": pv["labels"][exp]}
                    )
                st.dataframe(pd.DataFrame(p_rows).set_index("Rule"), width="stretch")
                st.caption(
                    "U rules: version 1, the base model (U3–U5, U7, U8 withdrawn unread). V rules: version 2, the "
                    "model fine-tuned on BPCC-Human + FLEURS train. V7 and V8 were not run: once V4 was rejected no "
                    "ship outcome depends on them."
                )
                contrasts = _punct_contrasts()
                if contrasts:
                    st.subheader("Paired chrF++ differences")
                    st.dataframe(pd.DataFrame(contrasts).set_index("Comparison"), width="stretch")
                    st.caption(
                        "Δ chrF++ with its 95% paired bootstrap interval (2,000 draws, clustered by sentence). IN22: "
                        "2,527 reference sentences translated by the reference MT. Dev pipeline: FLEURS dev edge ASR "
                        "output, edge MT as shipped (311 en, 265 hi)."
                    )
                if PUNCT_DOC.exists():
                    with st.expander("Write-up (docs/PUNCTUATION.md)"):
                        render_report(PUNCT_DOC.read_text(encoding="utf-8"), base=PUNCT_DOC.parent)

        with sub[5]:
            if not TRANSLATION_DOC.exists():
                st.warning("`docs/TRANSLATION.md` is missing.")
            else:
                d1, d2 = st.columns([1, 3], vertical_alignment="center")
                d1.download_button(
                    "Download (Markdown)",
                    TRANSLATION_DOC.read_bytes(),
                    file_name="TRANSLATION.md",
                    mime="text/markdown",
                    key="tr_doc_download",
                )
                changed = time.strftime("%Y-%m-%d %H:%M", time.localtime(TRANSLATION_DOC.stat().st_mtime))
                d2.caption(
                    f"Design, decisions and results, read live from `docs/TRANSLATION.md` (last changed {changed}) · "
                    f"[on GitHub]({GITHUB_BLOB}docs/TRANSLATION.md)."
                )
                render_report(TRANSLATION_DOC.read_text(encoding="utf-8"), base=TRANSLATION_DOC.parent)

# ---------------------------------------------------------------- report
# Before the Method tab, which stops the script early for Hindi.
with tabs[1]:
    if not REPORT.exists():
        st.warning("`docs/REPORT.md` is missing.")
    else:
        changed = time.strftime("%Y-%m-%d %H:%M", time.localtime(REPORT.stat().st_mtime))
        c1, c2 = st.columns([1, 3], vertical_alignment="center")
        c1.download_button(
            "Download report (Markdown)", REPORT.read_bytes(), file_name="REPORT.md", mime="text/markdown"
        )
        c2.caption(
            f"The full report on the whole study, both languages and the edge models. Read live from "
            f"`docs/REPORT.md` (last changed {changed}) · [on GitHub]({GITHUB_BLOB}docs/REPORT.md) · figures "
            "redrawn with `python tools/report_figures.py`."
        )
        render_report(REPORT.read_text(encoding="utf-8"))

# ---------------------------------------------------------------- method
with tabs[9]:
    st.header("Method and caveats")
    if HINDI:
        st.markdown(f"""
**What is replicated.** The Telugu study's ladder, compute budget and statistics, on RESPIN Hindi: nested 4 / 16 / 64 h
rungs and the full `train_small` pool, every rung at S = {cfg["budget"]["steps"]:,} steps and again at
{cfg["budget"]["long_multiplier"]}×S, for Whisper-small (Track V) and the Hindi-only IndicConformer (Track M). Same
learning rates, effective batch, precision and runners as Telugu.

**Pre-registration.** Every rule in `configs/ablation_hi.yaml` was written on 2026-12-02, before any Hindi arm trained or
was decoded, with all Telugu results known. Each rule names the Telugu rule it replicates and the verdict that result
predicts; the Overview shows whether each prediction held.

**Slices.** Test: {N_TEST} clips, up to 3 per Hindi test speaker, drawn with per-speaker seeding and pinned by sha256.
Dev: all {N_DEV or "–"} RESPIN Hindi dev clips. The rest of the Hindi test set is sealed, as in Telugu.

**Statistics.** The same speaker bootstrap, stratified by RESPIN Hindi's five dialects (D1–D5),
{summary["bootstrap"]["n_resamples"]} draws shared by all arms.

**Differences from Telugu.**
- No prior: there is no published Hindi ladder, so the prior rules (M4, M5, M5b) have no counterpart and the scaling fits
  use the rungs alone.
- No published Whisper endpoint, so V3 has no counterpart.
- Whisper-small knows Hindi from pre-training but not Telugu. If Whisper turns data-limited on Hindi, the Telugu split
  points to Whisper's missing Telugu rather than to architecture.
""")
        st.stop()
    st.markdown(f"""
**Eval slice.** {summary["slice"]["n_utts"]} clips: up to 3 per RESPIN test speaker (one speaker has only 1), drawn once with
seed {cfg["slice"]["seed"]} and frozen. No arm is ever selected or tuned on it: every arm keeps its final weights.

**Rungs.** Nested 4 / 16 / 64 h subsets plus the full pool, from `train_small` after `check-audio` removes silent or corrupt
clips and clips Whisper cannot take (> 30 s or > 440 label tokens). The same rungs feed both tracks. Ordering is dialect-interleaved
and speaker round-robin, so even the 4 h rung covers many speakers with a balanced dialect mix.

**Compute matching.** Every data rung trains exactly S = {cfg["budget"]["steps"]} optimizer steps (effective batch 16,
warm-up then decay, same seed and data stream). Each `_long` arm trains {cfg["budget"]["long_multiplier"]}×S on its rung: if
64 h × {cfg["budget"]["long_multiplier"]} beats 64 h, the ladder is step-limited, not data-limited (rules M3, V4). Track V found
Whisper step-limited at S, so Track M also runs the whole ladder at {cfg["budget"]["long_multiplier"]}×S (rules M7–M9, added
2026-12-01 before any M arm trained).

**Slices.** Every rule reads the frozen test slice except those marked *dev* (V5, V6, M7), which read all 1,438 RESPIN
dev clips for contrasts below the test slice's resolution. The other 1,748 test clips are sealed until a final
configuration is chosen.

**Statistics.** Speakers are resampled with replacement within each dialect, the same draws for every arm
({summary["bootstrap"]["n_resamples"]} draws), so the interval on a contrast excludes the shared speaker effect.

**Tracks.** *M* is the target: the Telugu-only IndicConformer checkpoint (NeMo). *V* is Whisper-small, ungated, run on
the same ladder to check that a 3-point ladder extrapolates correctly to the published RESPIN endpoint
({cfg["tracks"]["V"]["published_endpoint"]["wer"]} WER at {cfg["tracks"]["V"]["published_endpoint"]["hours"]} h, ± {cfg["tracks"]["V"]["published_endpoint"]["band"]}).

**Caveats.**
- IndicConformer's training data is undisclosed and RESPIN is public, so zero-shot RESPIN numbers may be optimistic and
  fine-tuning gains understated.
- The plan's "full 98 h" does not match the clean pool ({summary.get("rungs", {}).get("pool_hours", float("nan")):.1f} h); the prior is evaluated at
  {cfg["prior"]["full_hours"]} h as written, and the full arm uses the whole pool.
- The refit prior gives b = {summary["prior"]["refit"]["law"]["b"]:.2f}, not the stated {summary["prior"]["stated"]["b"]}; rules M4–M5 are judged
  against the stated numbers, with the refit prediction shown beside them. Re-derived at the real
  {cfg["prior"].get("full_hours_actual", cfg["prior"]["full_hours"])} h pool, the prior predicts 1.6–1.8 points for 64 h → full (rule M5b), not 0.74.
- A 64 h → full gain of 1–2 points is near the test slice's paired floor; it is read on the dev slice (M7) or reported
  as inconclusive, never on the sealed test clips.
- Track M's RNNT loss runs in fp32 (the rest of the model in bf16): numba, which compiles NeMo's RNNT kernels, has no bf16.
""")
