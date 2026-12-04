"""Draw the figures of docs/REPORT.md from the ablation's own outputs.

Reads `runs/ablation*/summary.json`, `runs/ablation*/edge/selection.json` and the edge releases'
`eval/compare_test.json` (under `models/edge/`, or `EDGE_MODELS_DIR`). None of these are committed, so the
figures can only be redrawn on a machine that ran the study. Writes PNGs to `docs/figures/`.

    pip install matplotlib
    python tools/report_figures.py
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
EDGE = Path(os.environ.get("EDGE_MODELS_DIR") or REPO / "models" / "edge")
OUT = REPO / "docs" / "figures"

# Reference palette, slots 1 and 2 (validated as a pair in both modes), plus chart ink.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "font.size": 9.5,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK2,
        "axes.titlesize": 10.5,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)

ARM = re.compile(r"(r4|r16|r64|full)(_long)?(?:_lr(\de-\d))?(?:_s\d)?")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _hours(summary: dict) -> dict[str, float]:
    rungs = {r["name"]: r["hours"] for r in summary["rungs"]["rungs"]}
    return {"r4": rungs["4h"], "r16": rungs["16h"], "r64": rungs["64h"], "full": summary["rungs"]["pool_hours"]}


def _dev(summary: dict, track: str) -> dict[str, float]:
    return {k: v["wer"] for k, v in summary["dev"]["tracks"][track]["levels"].items() if v.get("wer") is not None}


def _series(levels: dict[str, float], hours: dict[str, float], long: bool, lr: str | None) -> tuple[list, list]:
    pts = []
    for arm, wer in levels.items():
        m = ARM.fullmatch(arm)
        if not m or arm.rsplit("_", 1)[-1] in ("s2", "s3"):
            continue
        if bool(m.group(2)) == long and m.group(3) == lr:
            pts.append((hours[m.group(1)], wer))
    pts.sort()
    return [p[0] for p in pts], [p[1] for p in pts]


def _style_hours(ax, hours: dict[str, float]) -> None:
    ax.set_xscale("log")
    ticks = [hours["r4"], hours["r16"], hours["r64"], hours["full"]]
    ax.set_xticks(ticks, ["4 h", "16 h", "64 h", f"full\n{hours['full']:.0f} h"])
    ax.minorticks_off()
    ax.set_xlim(ticks[0] / 1.5, ticks[-1] * 1.9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _line(ax, x, y, color, label) -> tuple[float, float] | None:
    if not x:
        return None
    ax.plot(x, y, color=color, lw=1.8, marker="o", ms=6, mec="white", mew=1.4, label=label, zorder=3)
    return x[-1], y[-1]


def _end_labels(ax, ends: list[tuple[float, float] | None], gap: float, avoid: float | None = None) -> None:
    """Label each series' last point; push labels apart, and off the reference line at `avoid`."""
    pts = [e for e in ends if e]
    shift = [0.0] * len(pts)
    if len(pts) == 2 and abs(pts[0][1] - pts[1][1]) < gap:
        up = 0 if pts[0][1] >= pts[1][1] else 1
        shift[up], shift[1 - up] = 5.0, -5.0
    if avoid is not None:
        for i, (_, y) in enumerate(pts):
            if shift[i] == 0.0 and abs(y - avoid) < gap / 2:
                shift[i] = 7.0 if y >= avoid else -7.0
    for (x, y), s in zip(pts, shift, strict=True):
        ax.annotate(f"{y:.1f}", (x, y), xytext=(7, s), textcoords="offset points", va="center", fontsize=8.5, color=INK)


def _zero_shot(ax, wer: float, text: str) -> None:
    ax.axhline(wer, color=INK2, lw=0.9, zorder=2)
    ax.annotate(
        f"{text} {wer:.1f}",
        (0.01, wer),
        xycoords=("axes fraction", "data"),
        xytext=(0, -3),
        textcoords="offset points",
        fontsize=8.5,
        color=INK2,
        va="top",
    )


def ladder(lang: str, summary: dict, out: Path) -> None:
    hours = _hours(summary)
    m, v = _dev(summary, "M"), _dev(summary, "V")
    name = {"te": "Telugu", "hi": "Hindi"}[lang]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True)
    panels = [
        (axes[0], m, "1e-4", f"IndicConformer-{lang}, lr 1e-4", None),
        (axes[1], m, "1e-5", f"IndicConformer-{lang}, lr 1e-5", "1e-5"),
        (axes[2], v, "1e-5", "Whisper-small, lr 1e-5", None),
    ]
    lo = min(min(m.values()), min(x for k, x in v.items() if k != "zs"))
    hi = max(max(m.values()), max(x for k, x in v.items() if k != "zs"))
    for ax, levels, _, title, lr in panels:
        _style_hours(ax, hours)
        ends = [
            _line(ax, *_series(levels, hours, False, lr), BLUE, "2,500 steps"),
            _line(ax, *_series(levels, hours, True, lr), ORANGE, "10,000 steps"),
        ]
        _end_labels(ax, ends, gap=(hi - lo) * 0.05, avoid=m["zs"] if levels is m else None)
        ax.set_title(title)
    for ax in axes[:2]:
        _zero_shot(ax, m["zs"], "zero-shot")
    zs_v = v.get("zs")
    if zs_v is not None:
        axes[2].annotate(
            f"zero-shot {zs_v:.0f} (off scale)",
            (0.01, 0.03),
            xycoords="axes fraction",
            va="bottom",
            fontsize=8.5,
            color=INK2,
        )
    axes[0].set_ylabel("Dev WER (%)")
    axes[0].legend(loc="upper right", fontsize=8.5)
    axes[0].set_ylim(lo - 1.5, hi + 1.5)
    fig.suptitle(
        f"{name}: dev-slice WER by training data, step budget and learning rate",
        x=0.01,
        ha="left",
        fontsize=11.5,
        color=INK,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


EDGE_ROWS = [
    ("shelf_rnnt", "Off-the-shelf, RNNT\n(as published)"),
    ("shelf_ctc", "Off-the-shelf, CTC head"),
    ("ft_rnnt", "Best fine-tuned, RNNT"),
    ("edge", "Edge release\n(CTC, int8, sherpa-onnx)"),
]


def edge(compares: dict[str, dict], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, (lang, cmp) in zip(axes, compares.items(), strict=True):
        name = {"te": "Telugu", "hi": "Hindi"}[lang]
        lv = cmp["levels"]
        ys = list(range(len(EDGE_ROWS)))[::-1]
        for y, (key, _) in zip(ys, EDGE_ROWS, strict=True):
            w, (lo, hi) = lv[key]["wer"], lv[key]["ci"]
            c = BLUE if key == "edge" else INK2
            ax.plot([lo, hi], [y, y], color=c, lw=1.8, solid_capstyle="round", zorder=2)
            ax.plot([w], [y], "o", color=c, ms=8, mec="white", mew=1.4, zorder=3)
            ax.annotate(
                f"{w:.2f}",
                (hi, y),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color=INK,
                fontweight="bold" if key == "edge" else "normal",
            )
        ax.set_yticks(ys, [lab for _, lab in EDGE_ROWS])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        xs = [v for k, _ in EDGE_ROWS for v in lv[k]["ci"]]
        ax.set_xlim(min(xs) - 0.6, max(xs) + 1.4)
        ax.set_xlabel("Test-slice WER (%), with 95% speaker-bootstrap interval")
        h = {d["from"] + ">" + d["to"]: d for d in cmp["headline"]}
        shelf, ft = h.get("shelf_rnnt>edge"), h.get("ft_rnnt>edge")

        def fmt(d):
            return f"{d['delta']:+.2f} ({d['ci'][0]:+.2f} … {d['ci'][1]:+.2f})".replace("-", "−")

        sub = []
        if shelf:
            sub.append(f"edge − off-the-shelf {fmt(shelf)}")
        if ft:
            sub.append(f"edge − best fine-tuned {fmt(ft)}")
        ax.set_title(f"{name}\n" + "\n".join(sub), fontsize=9.5, linespacing=1.5)
    fig.suptitle(
        "Edge model vs fine-tuned vs off-the-shelf (lower is better)",
        x=0.01,
        ha="left",
        fontsize=11.5,
        color=INK,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def ctc_vs_rnnt(selections: dict[str, dict], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.9))
    for ax, (lang, sel) in zip(axes, selections.items(), strict=True):
        name = {"te": "Telugu", "hi": "Hindi"}[lang]
        arms = [a for a in sel["arms"] if a.get("rnnt_dev_wer") is not None]
        zs = next(a for a in arms if a["arm"] == "zs")
        strong = [a for a in arms if a["arm"] != "zs" and ((a["lr"] or 0) >= 1e-4 or a["steps"] > 2500)]
        gentle = [a for a in arms if a["arm"] != "zs" and a not in strong]
        allv = [a[k] for a in arms for k in ("rnnt_dev_wer", "ctc_dev_wer")]
        lo, hi = min(allv) - 0.8, max(allv) + 0.8
        ax.plot([lo, hi], [lo, hi], color=AXIS, lw=0.9, zorder=1)
        ax.annotate(
            "CTC = RNNT", (hi, hi), xytext=(-4, -12), textcoords="offset points", ha="right", fontsize=8, color=INK2
        )
        ax.axhline(zs["ctc_dev_wer"], color=INK2, lw=0.9, zorder=1)
        ax.annotate(
            f"off-the-shelf CTC head {zs['ctc_dev_wer']:.2f}",
            (0.99, zs["ctc_dev_wer"]),
            xycoords=("axes fraction", "data"),
            xytext=(0, -3),
            textcoords="offset points",
            fontsize=8,
            color=INK2,
            ha="right",
            va="top",
        )
        for grp, c, lab in (
            (gentle, BLUE, "2,500 steps at lr 1e-5 or 3e-5"),
            (strong, ORANGE, "lr 1e-4, or 10,000 steps"),
        ):
            ax.scatter(
                [a["rnnt_dev_wer"] for a in grp],
                [a["ctc_dev_wer"] for a in grp],
                s=46,
                color=c,
                edgecolors="white",
                linewidths=1.4,
                label=lab,
                zorder=3,
            )
        ax.scatter(
            [zs["rnnt_dev_wer"]],
            [zs["ctc_dev_wer"]],
            s=70,
            marker="D",
            color=INK,
            edgecolors="white",
            linewidths=1.4,
            label="off-the-shelf",
            zorder=4,
        )
        win = next(a for a in arms if a["arm"] == sel["winner"])
        if win["arm"] != "zs":
            ax.annotate(
                "shipped",
                (win["rnnt_dev_wer"], win["ctc_dev_wer"]),
                xytext=(22, -20),
                textcoords="offset points",
                fontsize=8.5,
                color=INK,
                ha="left",
                arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8},
            )
        ft = min((a for a in arms if a["arm"] != "zs"), key=lambda a: a["rnnt_dev_wer"])
        ax.annotate(
            "best RNNT",
            (ft["rnnt_dev_wer"], ft["ctc_dev_wer"]),
            xytext=(10, 8),
            textcoords="offset points",
            fontsize=8.5,
            color=INK,
            arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8},
        )
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("RNNT decoder, dev WER (%)")
        ax.set_ylabel("CTC head, dev WER (%)")
        ax.set_title(f"{name}: {len(arms)} arms")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(loc="lower right", fontsize=8.5)
    fig.suptitle(
        "Each arm's CTC head against its RNNT decoder (above the diagonal: CTC is worse)",
        x=0.01,
        ha="left",
        fontsize=11.5,
        color=INK,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    roots = {"te": RUNS / "ablation", "hi": RUNS / "ablation_hi"}
    sums = {k: _load(r / "summary.json") for k, r in roots.items()}
    sels = {k: _load(r / "edge" / "selection.json") for k, r in roots.items()}
    ladder("te", sums["te"], OUT / "ladder_te.png")
    ladder("hi", sums["hi"], OUT / "ladder_hi.png")
    cmps = {
        k: _load(EDGE / f"indicconformer-{k}-ctc-{s['winner']}" / "eval" / "compare_test.json") for k, s in sels.items()
    }
    edge(cmps, OUT / "edge_vs_shelf_vs_finetuned.png")
    ctc_vs_rnnt(sels, OUT / "ctc_vs_rnnt.png")
    for p in sorted(OUT.glob("*.png")):
        print("wrote", p.relative_to(REPO))


if __name__ == "__main__":
    main()
