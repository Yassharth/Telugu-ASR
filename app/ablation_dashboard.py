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


def render_report(text: str) -> None:
    """Render REPORT.md: headings keep GitHub's anchors, figures come from docs/figures/, repo links go to GitHub."""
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
            fig = REPORT.parent / im.group(2)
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
            wer = f", test WER {c['levels']['edge']['wer']:.2f}%" if c else " (trial: no comparison)"
            tag = " · shipped" if shipped is not None and releases[name] == shipped else ""
            return f"{lang} · {name}{wer}{tag}"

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
TR_RUNS = REPO / "runs" / "translation"
BUNDLE = EDGE_DIR / "translate-te"
TR_SYSTEMS = {
    "gold-punct": "Reference transcript, punctuated → reference MT (the MT ceiling)",
    "gold-plain": "Reference transcript, as ASR writes it → reference MT",
    "asr-full": "Full-size ASR (RNNT, NeMo) → reference MT",
    "asr-edge": "Edge ASR (CTC int8) → reference MT",
    "edge": "Edge ASR → edge MT: the shipped pipeline",
    "whisper": "Whisper-small, translate (one model; English only)",
}
TGT_NAME = {"en": "English", "hi": "Hindi"}


@st.cache_resource(show_spinner="Loading the edge translator…")
def edge_translator(path: str, precision: str) -> Any:
    from telugu_asr.edge.mt import Translator

    return Translator(Path(path), precision, threads=min(8, os.cpu_count() or 4))


def _tr_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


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
    else:
        from telugu_asr.eval.prereg import check_prereg

        tr_cfg = load_yaml(REPO / "configs" / "translation.yaml")
        pr = check_prereg(tr_cfg, REPO)
        st.subheader("Pre-registered rules")
        rows = []
        for exp, spec in tr_cfg["experiments"].items():
            crit = [r for r in pr["rows"] if r["experiment"] == exp and r["kind"] != "report"]
            shown = "; ".join(
                f"{r['id']} {r['value']:+.3g} {r['op']} {r['threshold']:g}"
                if r["value"] is not None
                else f"{r['id']} –"
                for r in crit
            )
            verdict = pr["verdicts"][exp]
            if any(r["kind"] == "trigger" and r["status"] == "PASS" for r in crit):
                verdict = "triggered"
            rows.append({"Rule": exp, "Claim": spec["title"], "Values": shown, "Verdict": verdict})
        st.dataframe(pd.DataFrame(rows).set_index("Rule"), width="stretch")
        st.caption(
            "accepted / rejected = the rule's criteria passed / failed; incomplete = its measurement does not exist "
            "yet (device rules T8, T9 need the phone and the Pi). A triggered P1 starts the punctuation follow-up."
        )

        splits = {s: _tr_json(TR_RUNS / s / "summary.json") for s in ("test", "dev")}
        splits = {s: v for s, v in splits.items() if v}
        if splits:
            split = st.radio(
                "FLEURS split",
                list(splits),
                horizontal=True,
                format_func=lambda s: {"test": "test (decoded once, after the freeze)", "dev": "dev"}[s],
                key="tr_split",
            )
            summ = splits[split]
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
                        st.markdown("Where the chrF++ goes, step by step (paired; negative = the step costs)")
                        st.table(
                            pd.DataFrame(
                                [
                                    {
                                        "Step": d["step"],
                                        "Δ chrF++": f"{d['delta']:+.2f} ({d['ci_low']:+.2f} … {d['ci_high']:+.2f})",
                                    }
                                    for d in res["decomposition"]
                                ]
                            ).set_index("Step")
                        )
            w = summ.get("asr_wer")
            if w:
                st.caption(
                    "ASR WER on this split: "
                    + " · ".join(f"{k} {w[k]['wer']:.2f}%" for k in w if isinstance(w[k], dict) and "wer" in w[k])
                )
        else:
            st.info("No translation results yet: run `python tools/translation_report.py --split dev`.")

        benches = [b for p in sorted((TR_RUNS / "devices").glob("bench_*.json")) if (b := _tr_json(p))]
        if benches:
            st.subheader("Devices")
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
                        }
                        for b in benches
                    ]
                ).set_index("Device")
            )
            st.caption(
                "311 FLEURS dev clips, 4 threads, the VAD run as a live stream; real-time factor = compute time / "
                "audio time. Rules T8 (RTF ≤ 1.0) and T9 (peak memory ≤ 1,536 MB) are decided on the phone and the "
                "Pi; the desktop is for reference. Latency: from the end of a segment to both translations."
            )

        st.subheader("Try it")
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
                + ". The phone and the Pi run the same files; here the ASR runs on onnxruntime instead of sherpa-onnx."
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
